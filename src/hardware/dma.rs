use std::cell::RefCell;

use crate::hardware::dram::{Dram, DramModel};
use crate::hardware::exu::{
    Access, ExecutionUnit, FunctionalModel, Loc, Memory, Plan, PlanError, Resource, Window,
};
use crate::hardware::vmem::VmemConfig;
use crate::isa::{Channel, Exu, Instruction, RegFile, RegRef, XReg};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DmaConfig {
    // bytes a beat moves; DRAM addresses and sizes are whole beats
    pub beat_bytes: u32,
    // largest transfer, in bytes
    pub max_bytes: u32,
    pub dram: Dram,
}

impl Default for DmaConfig {
    // the RTL: 32-byte beats, up to 4 KiB a transfer
    fn default() -> Self {
        Self { beat_bytes: 32, max_bytes: 4096, dram: Dram::default() }
    }
}

pub struct DmaUnit {
    pub cfg: DmaConfig,
    pub vmem: VmemConfig,
    // DRAM and the traffic it has served
    dram: RefCell<Box<dyn DramModel>>,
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
    pub fn new(cfg: DmaConfig, vmem: VmemConfig, clock_ghz: f64) -> Self {
        Self { cfg, vmem, dram: RefCell::new(cfg.dram.model(clock_ghz)) }
    }

    fn transfer(&self, state: &dyn FunctionalModel, t: Transfer) -> Result<Plan, PlanError> {
        let bytes = state.xreg(t.size);
        self.beats(bytes)?;
        let vmem = self.vmem_range(state.xreg(t.vmem), bytes)?;
        let dram = self.dram_range(state.dma_base(), state.xreg(t.dram), bytes)?;
        let (from, to) = if t.to_vmem { (dram, vmem) } else { (vmem, dram) };
        let accesses = vec![
            Access::read(xreg(t.vmem), Window::once(0)),
            Access::read(xreg(t.dram), Window::once(0)),
            Access::read(xreg(t.size), Window::once(0)),
            Access::read(from, Window::once(1)),
            Access::write(to, Window::once(1)),
        ];
        // a cycle long until it issues and DRAM times it (see settle)
        Ok(Plan::from(accesses).hold(Resource::DmaChannel(t.ch.idx()), 1, 1))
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

}

// adjust a transfer's plan to be "cycles" cycles after issue cycle
fn lasting(mut plan: Plan, cycles: u64) -> Plan {
    let cycles = u32::try_from(cycles).expect("a transfer shorter than 2^32 cycles");
    for data in &mut plan.accesses[3..] {
        data.win.hold = cycles - 1;
    }
    plan.holds[0].len = cycles; // DMA channel hold
    plan
}

impl ExecutionUnit for DmaUnit {
    fn plan(
        &self,
        insn: &Instruction,
        state: &dyn FunctionalModel,
    ) -> Result<Vec<Plan>, PlanError> {
        assert_eq!(insn.spec().exu, Exu::Dma, "{insn} does not issue to the DMA");
        use Instruction as I;
        let plan = match *insn {
            I::DmaLoad { rd, rs1, rs2, ch } => {
                let t = Transfer { vmem: rd, dram: rs1, size: rs2, ch, to_vmem: true };
                self.transfer(state, t)?
            }
            I::DmaStore { rd, rs1, rs2, ch } => {
                let t = Transfer { vmem: rs1, dram: rd, size: rs2, ch, to_vmem: false };
                self.transfer(state, t)?
            }
            // writes dma.base at issue, without the engine or a channel
            I::DmaConfig { rs1, .. } => vec![Access::read(xreg(rs1), Window::once(0))].into(),
            // touches nothing: it waits at issue for its channel (see the core)
            I::DmaWait { .. } => Plan::default(),
            _ => unimplemented!("no DMA timing for {insn}"),
        };
        Ok(vec![plan])
    }

    // a transfer's length depends on the DRAM traffic before it, known once it issues
    fn settle(&self, insn: &Instruction, plan: Plan, at: u64) -> Plan {
        let load = match insn {
            Instruction::DmaLoad { .. } => true,
            Instruction::DmaStore { .. } => false,
            _ => return plan,
        };
        let bytes = (plan.accesses.iter())
            .find_map(|a| match a.loc {
                Loc::Mem { mem: Memory::Dram, len, .. } => Some(len),
                _ => None,
            })
            .expect("a transfer touches DRAM");
        let beats = (bytes / u64::from(self.cfg.beat_bytes)) as u32;
        let retire = self.dram.borrow_mut().transfer(at, beats, load);
        lasting(plan, retire - at)
    }
}

fn xreg(r: XReg) -> RegRef {
    RegRef { file: RegFile::Xrf, idx: r.idx() }
}
