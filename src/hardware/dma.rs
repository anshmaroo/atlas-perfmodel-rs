use std::cell::Cell;

use crate::hardware::exu::{
    Access, ExecutionUnit, Loc, Memory, Plan, PlanError, Resource, ScalarRegs, Window,
};
use crate::hardware::vmem::VmemConfig;
use crate::isa::{Channel, Exu, Instruction, RegFile, RegRef, XReg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DramTiming {
    pub latency: u32,
    pub cycles_per_beat: u32,
    pub jitter: u32,
    pub seed: u64,
}

impl Default for DramTiming {
    fn default() -> Self {
        Self { latency: 46, cycles_per_beat: 23, jitter: 130, seed: 42 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaConfig {
    // bytes a beat moves; DRAM addresses and sizes are whole beats
    pub beat_bytes: u32,
    // largest transfer, in bytes
    pub max_bytes: u32,
    pub dram: DramTiming,
}

impl Default for DmaConfig {
    // the RTL: 32-byte beats, up to 4 KiB a transfer
    fn default() -> Self {
        Self { beat_bytes: 32, max_bytes: 4096, dram: DramTiming::default() }
    }
}

#[derive(Clone, Debug)]
pub struct DmaUnit {
    pub cfg: DmaConfig,
    pub vmem: VmemConfig,
    // state of the random draws, so a run is reproducible from its seed
    draws: Cell<u64>,
}

// one transfer's operands
struct Transfer {
    // a word address
    vmem: XReg,
    // the low word of a byte address
    dram: XReg,
    // bytes
    size: XReg,
    ch: Channel,
    to_vmem: bool,
}

impl DmaUnit {
    pub fn new(cfg: DmaConfig, vmem: VmemConfig) -> Self {
        assert!(cfg.dram.latency > 0, "a transfer takes at least a cycle");
        Self { cfg, vmem, draws: Cell::new(cfg.dram.seed) }
    }

    fn transfer(&self, regs: &dyn ScalarRegs, t: Transfer) -> Result<Plan, PlanError> {
        let bytes = regs.xreg(t.size);
        let beats = self.beats(bytes)?;
        let vmem = self.vmem_range(regs.xreg(t.vmem), bytes)?;
        let dram = self.dram_range(regs.dma_base(), regs.xreg(t.dram), bytes)?;
        let cycles = self.cycles(beats);
        // in use from the cycle after issue through the cycle it retires
        let length = Window { at: 1, rows: 1, stride: 0, hold: cycles - 1 };
        let (from, to) = if t.to_vmem { (dram, vmem) } else { (vmem, dram) };
        let accesses = vec![
            Access::read(xreg(t.vmem), Window::once(0)),
            Access::read(xreg(t.dram), Window::once(0)),
            Access::read(xreg(t.size), Window::once(0)),
            Access::read(from, length),
            Access::write(to, length),
        ];
        Ok(Plan::from(accesses).hold(Resource::DmaChannel(t.ch.idx()), 1, cycles))
    }

    fn beats(&self, bytes: u32) -> Result<u32, PlanError> {
        let why = if bytes == 0 {
            "is empty"
        } else if !bytes.is_multiple_of(self.cfg.beat_bytes) {
            "isn't a whole number of beats"
        } else if bytes > self.cfg.max_bytes {
            "is over the DMA's limit"
        } else {
            return Ok(bytes / self.cfg.beat_bytes);
        };
        Err(PlanError::BadSize { bytes, why })
    }

    fn vmem_range(&self, word: u32, bytes: u32) -> Result<Loc, PlanError> {
        let start = self.vmem.line_of_word(u64::from(word)) * u64::from(self.vmem.line_bytes);
        if start + u64::from(bytes) > self.vmem.bytes() {
            let why = "runs past the end of VMEM";
            return Err(PlanError::BadAddress { mem: Memory::Vmem, addr: start, why });
        }
        Ok(Loc::Mem { mem: Memory::Vmem, start, len: u64::from(bytes) })
    }

    // {dma.base, x[rs]}. DRAM itself is the environment's, so only alignment is checked
    fn dram_range(&self, base: u32, addr: u32, bytes: u32) -> Result<Loc, PlanError> {
        let start = u64::from(base) << 32 | u64::from(addr);
        if !start.is_multiple_of(u64::from(self.cfg.beat_bytes)) {
            let why = "isn't aligned to a beat";
            return Err(PlanError::BadAddress { mem: Memory::Dram, addr: start, why });
        }
        Ok(Loc::Mem { mem: Memory::Dram, start, len: u64::from(bytes) })
    }

    // a transfer's length, from the cycle after issue through the cycle it retires
    fn cycles(&self, beats: u32) -> u32 {
        let d = &self.cfg.dram;
        let jitter = (self.draw() % (u64::from(d.jitter) + 1)) as u32;
        d.latency + (beats - 1) * d.cycles_per_beat + jitter
    }

    // splitmix64
    fn draw(&self) -> u64 {
        let state = self.draws.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.draws.set(state);
        let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl ExecutionUnit for DmaUnit {
    fn plan(&self, insn: &Instruction, regs: &dyn ScalarRegs) -> Result<Vec<Plan>, PlanError> {
        assert_eq!(insn.spec().exu, Exu::Dma, "{insn} does not issue to the DMA");
        use Instruction as I;
        let plan = match *insn {
            I::DmaLoad { rd, rs1, rs2, ch } => {
                let t = Transfer { vmem: rd, dram: rs1, size: rs2, ch, to_vmem: true };
                self.transfer(regs, t)?
            }
            I::DmaStore { rd, rs1, rs2, ch } => {
                let t = Transfer { vmem: rs1, dram: rd, size: rs2, ch, to_vmem: false };
                self.transfer(regs, t)?
            }
            // writes dma.base at issue, without the engine or a channel
            I::DmaConfig { rs1, .. } => vec![Access::read(xreg(rs1), Window::once(0))].into(),
            // touches nothing: it waits at issue for its channel (see the core)
            I::DmaWait { .. } => Plan::default(),
            _ => unimplemented!("no DMA timing for {insn}"),
        };
        Ok(vec![plan])
    }
}

fn xreg(r: XReg) -> RegRef {
    RegRef { file: RegFile::Xrf, idx: r.idx() }
}
