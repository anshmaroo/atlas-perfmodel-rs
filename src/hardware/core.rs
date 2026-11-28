// issue stage, issues instructions in program order, at most one a cycle. the
// instruction's unit plans it, the scoreboard checks the plans, and the interlock policy decides
// whether a hazard stalls issue or is a schedule error

// no control flow handled yet. fetch is modeled (see fetch.rs): the first instruction issues
// after the front end's latency, and ecall/ebreak halt
use std::fmt;

use crate::hardware::alu::{AluConfig, ScalarUnit};
use crate::hardware::exu::{ExecutionUnit, Plan};
use crate::hardware::fetch::{FetchConfig, Fetched, InstructionFetch};
use crate::hardware::mxu::{MatrixUnit, MxuConfig};
use crate::hardware::scoreboard::{Hazard, InsnId, Scoreboard};
use crate::hardware::vpu::{VectorUnit, VpuConfig};
use crate::hardware::xlu::{CrossLaneUnit, XluConfig};
use crate::isa::{Exu, Instruction, Mxu};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interlocks {
    pub data: bool,
    pub structural: bool,
}

impl Interlocks {
    // statically scheduled: nothing waits
    pub const NONE: Self = Self { data: false, structural: false };
    pub const ALL: Self = Self { data: true, structural: true };

    pub fn stalls(&self, hazard: &Hazard) -> bool {
        match hazard {
            Hazard::Data { .. } => self.data,
            Hazard::Structural { .. } => self.structural,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreConfig {
    pub mrf_banks: u8,
    pub interlocks: Interlocks,
    pub fetch: FetchConfig,
    pub alu: AluConfig,
    pub mxu0: MxuConfig,
    pub mxu1: MxuConfig,
    pub vpu: VpuConfig,
    pub xlu: XluConfig,
}

impl CoreConfig {
    // statically scheduled
    pub fn default(rows: u32) -> Self {
        Self {
            mrf_banks: 32,
            interlocks: Interlocks::NONE,
            fetch: FetchConfig::default(),
            alu: AluConfig::default(),
            mxu0: MxuConfig::default(Mxu::Mxu0, rows),
            mxu1: MxuConfig::default(Mxu::Mxu1, rows),
            vpu: VpuConfig::default(rows),
            xlu: XluConfig::default(rows),
        }
    }
}

// one issued instruction
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Issued {
    pub id: InsnId,
    // word address
    pub pc: u32,
    pub insn: Instruction,
    // first cycle it could have issued, and the cycle it did: the difference is a stall
    pub wanted: u64,
    pub at: u64,
    // which of its unit's plans it took, e.g. read port 1 or port 0
    pub plan: usize,
    // last cycle it uses anything
    pub done: u64,
}

// a straight-line program's schedule
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub issued: Vec<Issued>,
    // cycles from reset until everything is done
    pub cycles: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    // more instructions than instruction memory holds
    ProgramTooLarge { words: usize, imem_words: u32 },
    // no unit models this instruction's execution unit yet
    NoUnit { id: InsnId, insn: Instruction },
    // every plan clashes with itself: operands the hardware can't serve (the first plan's
    // clashes)
    IllegalOperands { id: InsnId, insn: Instruction, hazards: Vec<Hazard> },
    // issued at `at` with hazards nothing waits for
    Hazards { id: InsnId, insn: Instruction, at: u64, hazards: Vec<Hazard> },
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |hazards: &[Hazard]| {
            hazards.iter().map(Hazard::to_string).collect::<Vec<_>>().join("; ")
        };
        match self {
            Self::ProgramTooLarge { words, imem_words } => {
                write!(f, "{words} instructions don't fit in a {imem_words}-word IMEM")
            }
            Self::NoUnit { id, insn } => {
                write!(f, "#{id} {insn}: no {:?} unit modeled yet", insn.spec().exu)
            }
            Self::IllegalOperands { id, insn, hazards } => {
                write!(f, "#{id} {insn}: operands clash with each other: {}", list(hazards))
            }
            Self::Hazards { id, insn, at, hazards } => {
                write!(f, "#{id} {insn} at cycle {at}: {}", list(hazards))
            }
        }
    }
}

impl std::error::Error for ScheduleError {}

pub struct Core {
    cfg: CoreConfig,
    fetch: InstructionFetch,
    alu: ScalarUnit,
    mxu0: MatrixUnit,
    mxu1: MatrixUnit,
    vpu: VectorUnit,
    xlu: CrossLaneUnit,
    sb: Scoreboard,
    // first cycle the next instruction may issue
    next_issue: u64,
    next_id: InsnId,
    halted: bool,
}

impl Core {
    pub fn new(cfg: CoreConfig) -> Self {
        Self {
            cfg,
            fetch: InstructionFetch::new(cfg.fetch),
            alu: ScalarUnit::new(cfg.alu),
            mxu0: MatrixUnit::new(Mxu::Mxu0, cfg.mxu0),
            mxu1: MatrixUnit::new(Mxu::Mxu1, cfg.mxu1),
            vpu: VectorUnit::new(cfg.vpu),
            xlu: CrossLaneUnit::new(cfg.xlu),
            sb: Scoreboard::new(cfg.mrf_banks),
            next_issue: 0,
            next_id: 0,
            halted: false,
        }
    }

    // runs a straight-line program from reset, stopping at the first error
    pub fn run(&mut self, program: &[Instruction]) -> Result<Run, ScheduleError> {
        self.load(program)?;
        let issued: Vec<_> = std::iter::from_fn(|| self.step()).collect::<Result<_, _>>()?;
        let cycles = issued.iter().map(|i| i.done + 1).max().unwrap_or(0);
        Ok(Run { issued, cycles })
    }

    // resets the machine with `program` in instruction memory, fetching from word 0
    pub fn load(&mut self, program: &[Instruction]) -> Result<(), ScheduleError> {
        let imem_words = self.cfg.fetch.imem_words;
        if program.len() > imem_words as usize {
            return Err(ScheduleError::ProgramTooLarge { words: program.len(), imem_words });
        }
        *self = Self::new(self.cfg);
        self.fetch.load(program);
        Ok(())
    }

    // fetches and issues the next instruction; None once the program has ended or halted
    pub fn step(&mut self) -> Option<Result<Issued, ScheduleError>> {
        if self.halted {
            return None;
        }
        let fetched = self.fetch.next()?;
        Some(self.issue(fetched))
    }

    fn issue(&mut self, Fetched { pc, insn, ready }: Fetched) -> Result<Issued, ScheduleError> {
        let id = self.next_id;
        let unit = self.unit(insn.spec().exu).ok_or(ScheduleError::NoUnit { id, insn })?;
        let all = unit.plan(&insn);
        let legal: Vec<usize> =
            (0..all.len()).filter(|&i| self.sb.self_conflicts(&all[i]).is_empty()).collect();
        if legal.is_empty() {
            let hazards = self.sb.self_conflicts(&all[0]);
            return Err(ScheduleError::IllegalOperands { id, insn, hazards });
        }
        let plans: Vec<Plan> = legal.iter().map(|&i| all[i].clone()).collect();

        // ecall and ebreak halt as they reach issue, without waiting out a delay
        let halts = matches!(insn, Instruction::Ecall { .. } | Instruction::Ebreak { .. });
        let wanted = if halts { ready } else { ready.max(self.next_issue) };
        let interlocks = self.cfg.interlocks;
        let (at, i) = self.sb.earliest(&plans, wanted, |h| interlocks.stalls(h));
        let hazards = self.sb.conflicts(&plans[i], at);
        if !hazards.is_empty() {
            return Err(ScheduleError::Hazards { id, insn, at, hazards });
        }
        self.sb.commit(&plans[i], at, id);
        self.sb.retire(at);
        self.fetch.issued(at);

        let delay = delay(&insn);
        self.next_issue = at + 1 + delay;
        self.next_id += 1;
        self.halted = halts;
        let done = at + u64::from(plans[i].end()).max(delay);
        Ok(Issued { id, pc, insn, wanted, at, plan: legal[i], done })
    }

    fn unit(&self, exu: Exu) -> Option<&dyn ExecutionUnit> {
        match exu {
            Exu::Scalar => Some(&self.alu),
            Exu::Vector => Some(&self.vpu),
            Exu::MatrixSystolic => Some(&self.mxu0),
            Exu::MatrixInner => Some(&self.mxu1),
            Exu::Xlu => Some(&self.xlu),
            Exu::Dma | Exu::Lsu => None,
        }
    }
}

// cycles "insn" holds issue after itself: after "delay n" issues, the next instruction waits n
// more cycles
fn delay(insn: &Instruction) -> u64 {
    match *insn {
        Instruction::Delay { imm } => u64::from(imm.zext()),
        _ => 0,
    }
}
