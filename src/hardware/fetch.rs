use crate::isa::Instruction;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchConfig {
    // cycles from an instruction's IMEM read to it being ready to issue (1: one synchronous read)
    pub latency: u32,
    // instruction memory size, in instructions
    pub imem_words: u32,
}

impl Default for FetchConfig {
    // the RTL's 128 KiB IMEM
    fn default() -> Self {
        Self { latency: 1, imem_words: 32768 }
    }
}

// an instruction on its way to issue
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fetched {
    // word address
    pub pc: u32,
    pub insn: Instruction,
    // first cycle it can issue
    pub ready: u64,
}

#[derive(Clone, Debug)]
pub struct InstructionFetch {
    cfg: FetchConfig,
    imem: Vec<Instruction>,
    pc: u32,
    ready: u64,
    // a taken branch or jump waiting out its delay slot
    redirect: Option<Redirect>,
}

#[derive(Clone, Copy, Debug)]
struct Redirect {
    target: u32,
    // the cycle the branch issued
    at: u64,
}

impl InstructionFetch {
    // empty instruction memory, fetching word 0 from cycle 0
    pub fn new(cfg: FetchConfig) -> Self {
        assert!(cfg.latency > 0, "an instruction can't issue in the cycle it's fetched");
        Self { cfg, imem: Vec::new(), pc: 0, ready: u64::from(cfg.latency), redirect: None }
    }

    // places "program" at word 0
    pub fn load(&mut self, program: &[Instruction]) {
        assert!(program.len() <= self.cfg.imem_words as usize, "program doesn't fit in IMEM");
        self.imem = program.to_vec();
    }

    // the next instruction
    pub fn next(&self) -> Option<Fetched> {
        let insn = *self.imem.get(self.pc as usize)?;
        Some(Fetched { pc: self.pc, insn, ready: self.ready })
    }

    // whether the next instruction sits in a taken branch's delay slot
    pub fn in_delay_slot(&self) -> bool {
        self.redirect.is_some()
    }

    // The fetched instruction issued at "at", sending control to word "target" if it's a taken
    // branch or jump. Fetch reads the old PC as the branch issues, so the next instruction (its
    // delay slot) is already on its way and the target follows it. The target's fetch starts the
    // cycle after the branch, so with a 1-cycle fetch a taken branch costs nothing beyond its slot.
    pub fn issued(&mut self, at: u64, target: Option<u32>) {
        let (pc, ready) = match self.redirect.take() {
            Some(r) => (r.target, (r.at + 1 + u64::from(self.cfg.latency)).max(at + 1)),
            None => (self.pc + 1, at + 1),
        };
        // the PC wraps within IMEM
        self.pc = pc % self.cfg.imem_words;
        self.ready = ready;
        self.redirect = target.map(|target| Redirect { target, at });
    }
}
