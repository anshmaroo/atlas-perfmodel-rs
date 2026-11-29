// Event tracing: where each instruction spends its time, as a pipeline waterfall. Stages come from
// the plan the core commits, so the trace can't disagree with the timing. Written as a Kanata log
// for the Konata viewer: one row per dynamic instruction, overlapping stages on separate lanes.
// event tracing writter as a kanata log for konata viewer
use std::fmt::Write;

use crate::hardware::exu::{Loc, Memory, Plan};
use crate::hardware::scoreboard::InsnId;
use crate::isa::{Exu, Instruction, RegFile};

// one stage of one instruction, over cycles [start, end)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage {
    pub name: String,
    pub start: u64,
    pub end: u64,
}

// one issued instruction's stages
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traced {
    pub id: InsnId,
    pub pc: u32,
    pub insn: Instruction,
    pub stages: Vec<Stage>,
}

// The stages of an instruction fetched over [fetched, ready), issued at `at` with `plan`: fetch,
// waiting to issue, issue, each access over its window (scalar operand reads happen at issue and
// are left out), each hold, and compute, derived as running from the first operand arriving to the
// last result being written.
pub fn stages(insn: &Instruction, plan: &Plan, fetched: u64, ready: u64, at: u64) -> Vec<Stage> {
    let stage = |name: &str, start, end| Stage { name: name.to_owned(), start, end };
    let mut stages = vec![stage("fetch", fetched, ready)];
    if at > ready {
        stages.push(stage("wait", ready, at));
    }
    stages.push(stage("issue", at, at + 1));
    let (mut first_read, mut last_write) = (None::<u64>, None::<u64>);
    for a in &plan.accesses {
        let scalar = matches!(a.loc, Loc::Reg(r) if matches!(r.file, RegFile::Xrf | RegFile::Erf));
        if scalar && !a.write {
            continue;
        }
        let (start, end) = (at + u64::from(a.win.first(0)), at + u64::from(a.win.end()) + 1);
        let what = match a.loc {
            Loc::Reg(r) => match r.file {
                RegFile::Xrf => "xrf",
                RegFile::Erf => "erf",
                RegFile::Mrf => "mrf",
                RegFile::Acc(_) => "acc",
                RegFile::Wb(_) => "wbuf",
            },
            Loc::Mem { mem: Memory::Vmem, .. } => "vmem",
            Loc::Mem { mem: Memory::Dram, .. } => "dram",
        };
        stages.push(stage(&format!("{what} {}", if a.write { "write" } else { "read" }), start, end));
        if a.write {
            last_write = Some(last_write.map_or(end, |w| w.max(end)));
        } else if !scalar {
            first_read = Some(first_read.map_or(start, |r| r.min(start)));
        }
    }
    for h in &plan.holds {
        let start = at + u64::from(h.at);
        stages.push(stage(&format!("{:?}", h.res), start, start + u64::from(h.len)));
    }
    // a DMA transfer's stages are its whole window; there's no separate compute to show
    let dma = insn.spec().exu == Exu::Dma;
    if let (Some(read), Some(write), false) = (first_read, last_write, dma)
        && read + 1 < write - 1
    {
        stages.push(stage("compute", read + 1, write - 1));
    }
    stages
}

// a Kanata log of `trace`
pub fn kanata(trace: &[Traced]) -> String {
    // (cycle, order within the cycle, line): labels after starts, ends before starts on a cycle,
    // retires last
    let mut events: Vec<(u64, u8, InsnId, String)> = Vec::new();
    for t in trace {
        let id = t.id;
        let born = t.stages.iter().map(|s| s.start).min().unwrap_or(0);
        let retire = t.stages.iter().map(|s| s.end).max().unwrap_or(born + 1);
        events.push((born, 0, id, format!("I\t{id}\t{id}\t0")));
        events.push((born, 1, id, format!("L\t{id}\t0\t{:>5}: {}", t.pc, t.insn)));
        for (lane, s) in lanes(&t.stages) {
            if s.end > s.start {
                events.push((s.start, 3, id, format!("S\t{id}\t{lane}\t{}", s.name)));
                events.push((s.end, 2, id, format!("E\t{id}\t{lane}\t{}", s.name)));
            }
        }
        events.push((retire, 4, id, format!("R\t{id}\t{id}\t0")));
    }
    events.sort_by_key(|&(cycle, order, id, _)| (cycle, order, id));
    let mut log = String::from("Kanata\t0004\nC=\t0\n");
    let mut now = 0;
    for (cycle, _, _, line) in events {
        if cycle > now {
            writeln!(log, "C\t{}", cycle - now).unwrap();
            now = cycle;
        }
        writeln!(log, "{line}").unwrap();
    }
    log
}

// each stage with the lowest lane free when it starts, so overlapping stages get separate lanes
fn lanes(stages: &[Stage]) -> Vec<(usize, &Stage)> {
    let mut busy_until: Vec<u64> = Vec::new();
    let mut ordered: Vec<&Stage> = stages.iter().collect();
    ordered.sort_by_key(|s| s.start);
    (ordered.into_iter())
        .map(|s| {
            let lane = match busy_until.iter().position(|&end| end <= s.start) {
                Some(lane) => lane,
                None => {
                    busy_until.push(0);
                    busy_until.len() - 1
                }
            };
            busy_until[lane] = s.end;
            (lane, s)
        })
        .collect()
}
