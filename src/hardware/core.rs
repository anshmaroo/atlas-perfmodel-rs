// issue stage 
// plan + socreboard check + interlock check
// whether a hazard stalls issue or is a schedule error is determined by interlock policy

use std::fmt;

use crate::hardware::alu::{AluConfig, ScalarUnit};
use crate::hardware::dma::{DmaConfig, DmaUnit};
use crate::hardware::exu::{ExecutionUnit, FunctionalModel, Plan, PlanError, Resource};
use crate::hardware::fetch::{FetchConfig, Fetched, InstructionFetch};
use crate::hardware::lsu::{LoadStoreUnit, LsuConfig};
use crate::hardware::mxu::{MatrixUnit, MxuConfig};
use crate::hardware::scoreboard::{Hazard, InsnId, Scoreboard};
use crate::hardware::trace::{self, Traced};
use crate::hardware::vmem::VmemConfig;
use crate::hardware::vpu::{VectorUnit, VpuConfig};
use crate::hardware::xlu::{CrossLaneUnit, XluConfig};
use crate::isa::arch_state::{Fault, HaltCause};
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreConfig {
    pub mrf_banks: u8,
    pub vmem: VmemConfig,
    pub interlocks: Interlocks,
    // record each instruction's stages for event tracing
    pub trace: bool,
    // stop before issuing anything at or past this cycle, as the reference model's --max-cycles
    pub max_cycles: Option<u64>,
    // the core clock in GHz for DRAM timing
    pub clock_ghz: f64,
    pub fetch: FetchConfig,
    pub alu: AluConfig,
    pub mxu0: MxuConfig,
    pub mxu1: MxuConfig,
    pub vpu: VpuConfig,
    pub xlu: XluConfig,
    pub lsu: LsuConfig,
    pub dma: DmaConfig,
}

impl CoreConfig {
    // statically scheduled
    pub fn default(rows: u32) -> Self {
        Self {
            mrf_banks: 32,
            vmem: VmemConfig::default(),
            interlocks: Interlocks::NONE,
            trace: false,
            max_cycles: None,
            clock_ghz: 0.5,
            fetch: FetchConfig::default(),
            alu: AluConfig::default(),
            mxu0: MxuConfig::default(Mxu::Mxu0, rows),
            mxu1: MxuConfig::default(Mxu::Mxu1, rows),
            vpu: VpuConfig::default(rows),
            xlu: XluConfig::default(rows),
            lsu: LsuConfig::default(rows),
            dma: DmaConfig::default(),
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
    // where it sent control, if it's a taken branch or a jump
    pub target: Option<u32>,
}

// a program's schedule
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub issued: Vec<Issued>,
    // cycles from reset until everything is done
    pub cycles: u64,
    pub stop: Stop,
}

impl Run { 
    pub fn into_result(self) -> Result<Run, ScheduleError> {
        match self.stop {
            Stop::Error(error) => Err(error),
            _ => Ok(self),
        }
    }
}

// why a run stopped
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    // an ecall or ebreak issued
    Halt(HaltCause),
    // the next instruction would have issued at or past `max_cycles`
    MaxCycles,
    // fetch ran past the end of the program
    End,
    // an instruction couldn't issue
    Error(ScheduleError),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    // more instructions than instruction memory holds
    ProgramTooLarge { words: usize, imem_words: u32 },
    // a branch or jump in a taken branch's delay slot, which the hardware treats as illegal
    DelaySlot { id: InsnId, insn: Instruction },
    // the functional model faulted: an access the hardware asserts on
    Fault { id: InsnId, insn: Instruction, fault: Fault },
    // its unit can't plan it: an address the hardware rejects
    Plan { id: InsnId, insn: Instruction, error: PlanError },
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
            Self::DelaySlot { id, insn } => write!(f, "#{id} {insn}: control flow in a delay slot"),
            Self::Fault { id, insn, fault } => write!(f, "#{id} {insn}: {fault}"),
            Self::Plan { id, insn, error } => write!(f, "#{id} {insn}: {error}"),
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


pub fn transfers_control(insn: &Instruction) -> bool {
    use Instruction as I;
    matches!(
        insn,
        I::Beq { .. }
            | I::Bne { .. }
            | I::Blt { .. }
            | I::Bge { .. }
            | I::Bltu { .. }
            | I::Bgeu { .. }
            | I::Jal { .. }
            | I::Jalr { .. }
    )
}

pub struct Core<F> {
    cfg: CoreConfig,
    fetch: InstructionFetch,
    alu: ScalarUnit,
    mxu0: MatrixUnit,
    mxu1: MatrixUnit,
    vpu: VectorUnit,
    xlu: CrossLaneUnit,
    lsu: LoadStoreUnit,
    dma: DmaUnit,
    sb: Scoreboard,
    // architectural state, as of the last issued instruction
    state: F,
    // first cycle the next instruction may issue
    next_issue: u64,
    next_id: InsnId,
    // why the current run stopped, once it has
    stop: Option<Stop>,
    // every issued instruction's stages, for the pipeline trace
    trace: Vec<Traced>,
}

impl<F: FunctionalModel> Core<F> {
    pub fn new(cfg: CoreConfig, state: F) -> Self {
        Self {
            cfg,
            fetch: InstructionFetch::new(cfg.fetch),
            alu: ScalarUnit::new(cfg.alu),
            mxu0: MatrixUnit::new(Mxu::Mxu0, cfg.mxu0),
            mxu1: MatrixUnit::new(Mxu::Mxu1, cfg.mxu1),
            vpu: VectorUnit::new(cfg.vpu),
            xlu: CrossLaneUnit::new(cfg.xlu),
            lsu: LoadStoreUnit::new(cfg.lsu, cfg.vmem),
            dma: DmaUnit::new(cfg.dma, cfg.vmem, cfg.clock_ghz),
            sb: Scoreboard::new(cfg.mrf_banks, cfg.vmem),
            state,
            next_issue: 0,
            next_id: 0,
            stop: None,
            trace: Vec::new(),
        }
    }

    // the stages of every instruction issued since `load`; empty unless `CoreConfig::trace`
    pub fn trace(&self) -> &[Traced] {
        &self.trace
    }

    pub fn state(&self) -> &F {
        &self.state
    }

    // to preload memory or set the PC before a run
    pub fn state_mut(&mut self) -> &mut F {
        &mut self.state
    }

    // runs "program" from the architectural state's PC until it stops, for whatever reason: an
    // error ends the run with what issued before it
    pub fn run(&mut self, program: &[Instruction]) -> Run {
        let mut issued = Vec::new();
        let stop = match self.load(program) {
            Err(error) => Stop::Error(error),
            Ok(()) => {
                while let Some(Ok(insn)) = self.step() {
                    issued.push(insn);
                }
                self.stop.clone().expect("a run stops for a reason")
            }
        };
        let cycles = issued.iter().map(|i| i.done + 1).max().unwrap_or(0);
        let cycles = self.cfg.max_cycles.map_or(cycles, |max| cycles.min(max));
        Run { issued, cycles, stop }
    }

    // restarts timing with "program" in instruction memory from word 0, fetching from the
    // architectural state's PC. Architectural state is the functional model's
    pub fn load(&mut self, program: &[Instruction]) -> Result<(), ScheduleError> {
        let imem_words = self.cfg.fetch.imem_words;
        if program.len() > imem_words as usize {
            return Err(ScheduleError::ProgramTooLarge { words: program.len(), imem_words });
        }
        self.fetch = InstructionFetch::new(self.cfg.fetch);
        self.fetch.load(program);
        self.fetch.jump(self.state.pc());
        self.sb = Scoreboard::new(self.cfg.mrf_banks, self.cfg.vmem);
        // restart the DMA's random DRAM timing so a run is reproducible
        self.dma = DmaUnit::new(self.cfg.dma, self.cfg.vmem, self.cfg.clock_ghz);
        (self.next_issue, self.next_id, self.stop) = (0, 0, None);
        self.trace.clear();
        Ok(())
    }

    // fetches and issues the next instruction; None once the run has stopped (see `Stop`)
    pub fn step(&mut self) -> Option<Result<Issued, ScheduleError>> {
        if self.stop.is_some() {
            return None;
        }
        let Some(fetched) = self.fetch.next() else {
            self.stop = Some(Stop::End);
            return None;
        };
        let issued = self.issue(fetched);
        if let Err(error) = &issued {
            self.stop = Some(Stop::Error(error.clone()));
        }
        issued.transpose()
    }

    fn issue(
        &mut self,
        Fetched { pc, insn, ready }: Fetched,
    ) -> Result<Option<Issued>, ScheduleError> {
        let id = self.next_id;
        if self.fetch.in_delay_slot() && transfers_control(&insn) {
            return Err(ScheduleError::DelaySlot { id, insn });
        }
        let all = (self.unit(insn.spec().exu).plan(&insn, &self.state))
            .map_err(|error| ScheduleError::Plan { id, insn, error })?;
        let legal: Vec<usize> =
            (0..all.len()).filter(|&i| self.sb.self_conflicts(&all[i]).is_empty()).collect();
        if legal.is_empty() {
            let hazards = self.sb.self_conflicts(&all[0]);
            return Err(ScheduleError::IllegalOperands { id, insn, hazards });
        }
        let plans: Vec<Plan> = legal.iter().map(|&i| all[i].clone()).collect();

        // ecall and ebreak halt as they reach issue, without waiting out a delay
        let halts = match insn {
            Instruction::Ecall {} => Some(HaltCause::Ecall),
            Instruction::Ebreak {} => Some(HaltCause::Ebreak),
            _ => None,
        };
        let wanted = if halts.is_some() { ready } else { ready.max(self.next_issue) };
        // dma.wait holds issue until its channel is free, whatever the interlock policy
        let fence = match insn {
            Instruction::DmaWait { ch } => self.sb.free_from(Resource::DmaChannel(ch.idx())),
            _ => 0,
        };
        let interlocks = self.cfg.interlocks;
        let (at, i) = self.sb.earliest(&plans, wanted.max(fence), |h| interlocks.stalls(h));
        if self.cfg.max_cycles.is_some_and(|max| at >= max) {
            self.stop = Some(Stop::MaxCycles);
            return Ok(None);
        }
        let hazards = self.sb.conflicts(&plans[i], at);
        if !hazards.is_empty() {
            return Err(ScheduleError::Hazards { id, insn, at, hazards });
        }
        // the functional model runs at issue so later instructions see this one's results
        let target = (self.state.execute(&insn, pc))
            .map_err(|fault| ScheduleError::Fault { id, insn, fault })?;
        assert!(target.is_none() || transfers_control(&insn), "{insn} can't redirect control");
        let plan = self.unit(insn.spec().exu).settle(&insn, plans[i].clone(), at);
        if self.cfg.trace {
            let fetched = ready.saturating_sub(u64::from(self.cfg.fetch.latency));
            let stages = trace::stages(&insn, &plan, fetched, ready, at);
            self.trace.push(Traced { id, pc, insn, stages });
        }
        self.sb.commit(&plan, at, id);
        self.sb.retire(at);
        self.fetch.issued(at, target);
        self.state.set_pc(self.fetch.pc());

        let delay = delay(&insn);
        self.next_issue = at + 1 + delay;
        self.next_id += 1;
        self.stop = halts.map(Stop::Halt);
        let done = at + u64::from(plan.end()).max(delay);
        Ok(Some(Issued { id, pc, insn, wanted, at, plan: legal[i], done, target }))
    }

    fn unit(&self, exu: Exu) -> &dyn ExecutionUnit {
        match exu {
            Exu::Scalar => &self.alu,
            Exu::Vector => &self.vpu,
            Exu::MatrixSystolic => &self.mxu0,
            Exu::MatrixInner => &self.mxu1,
            Exu::Xlu => &self.xlu,
            Exu::Lsu => &self.lsu,
            Exu::Dma => &self.dma,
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
