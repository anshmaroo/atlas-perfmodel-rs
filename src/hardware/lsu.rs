use crate::hardware::exu::{
    Access, ExecutionUnit, FunctionalModel, Loc, Memory, Plan, PlanError, Resource, Window,
};
use crate::hardware::vmem::VmemConfig;
use crate::isa::{EReg, Exu, Imm12, Instruction, MReg, RegFile, RegRef, XReg};

// the LSU's VMEM ports, one pair per path
const SCALAR: u8 = 0;
const VECTOR: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LsuConfig {
    // rows in a tensor register
    pub rows: u32,
    // cycles from issue to a scalar command reaching the LSU (the scalar core registers it)
    pub scalar_at: u32,
    // cycles from a scalar load's VMEM read to its register writeback: the line arrives, then the
    // word is extracted. A reader in the writeback cycle still sees the old value (no bypass)
    pub load_writeback: u32,
    // cycles from issue to a vload or vstore's first read (its FSM latches the command first)
    pub vector_read_at: u32,
    // cycles from a vload or vstore reading a row to writing it: an SRAM read, then a register
    pub vector_latency: u32,
}

impl LsuConfig {
    // from the RTL at `rows` rows
    pub fn default(rows: u32) -> Self {
        assert!(rows > 0, "a tensor register has at least one row");
        Self { rows, scalar_at: 1, load_writeback: 2, vector_read_at: 1, vector_latency: 2 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoadStoreUnit {
    pub cfg: LsuConfig,
    pub vmem: VmemConfig,
}

impl LoadStoreUnit {
    pub fn new(cfg: LsuConfig, vmem: VmemConfig) -> Self {
        Self { cfg, vmem }
    }

    // reads the word's line, then writes the register back
    fn load(&self, rd: RegRef, word: Loc, rs1: XReg) -> Plan {
        let c = &self.cfg;
        let writeback = c.scalar_at + c.load_writeback;
        let port = Resource::reg_write_port(rd).unwrap_or(Resource::XrfWritePort);
        let accesses = vec![
            Access::read(xreg(rs1), Window::once(0)),
            Access::read(word, Window::once(c.scalar_at))
                .via(Resource::VmemReadPort(Exu::Lsu, SCALAR)),
            Access::write(rd, Window::once(writeback)).via(port),
        ];
        let plan = Plan::from(accesses).hold(Resource::ScalarLoad, 0, writeback);
        if port == Resource::XrfWritePort {
            plan
        } else {
            // a seld's writeback still takes the scalar register file's port
            plan.hold(Resource::XrfWritePort, writeback, 1)
        }
    }

    // one masked write
    fn store(&self, word: Loc, rs2: XReg, rs1: XReg) -> Plan {
        vec![
            Access::read(xreg(rs1), Window::once(0)),
            Access::read(xreg(rs2), Window::once(0)),
            Access::write(word, Window::once(self.cfg.scalar_at))
                .via(Resource::VmemWritePort(Exu::Lsu, SCALAR)),
        ]
        .into()
    }

    // VMEM lines in, register rows out
    fn vload(&self, vd: MReg, lines: Loc, rs1: XReg) -> Plan {
        let c = &self.cfg;
        let out = c.vector_read_at + c.vector_latency;
        vec![
            Access::read(xreg(rs1), Window::once(0)),
            Access::read(lines, Window::stream(c.vector_read_at, c.rows, 1))
                .via(Resource::VmemReadPort(Exu::Lsu, VECTOR)),
            Access::write(mreg(vd), Window::stream(out, c.rows, 1))
                .via(Resource::MrfWritePort(Exu::Lsu, 0)),
        ]
        .into()
    }

    // register rows in, VMEM lines out
    fn vstore(&self, vs: MReg, lines: Loc, rs1: XReg) -> Plan {
        let c = &self.cfg;
        let out = c.vector_read_at + c.vector_latency;
        vec![
            Access::read(xreg(rs1), Window::once(0)),
            Access::read(mreg(vs), Window::stream(c.vector_read_at, c.rows, 1))
                .via(Resource::MrfReadPort(Exu::Lsu, 0)),
            Access::write(lines, Window::stream(out, c.rows, 1))
                .via(Resource::VmemWritePort(Exu::Lsu, VECTOR)),
        ]
        .into()
    }

    fn word(&self, state: &dyn FunctionalModel, rs1: XReg, imm: Imm12) -> Result<Loc, PlanError> {
        let addr = self.vmem.wrap_byte(u64::from(state.xreg(rs1).wrapping_add(imm.sext() as u32)));
        let start = addr & !3;
        if start + 4 > self.vmem.bytes() {
            let why = "is past the end of VMEM";
            return Err(PlanError::BadAddress { mem: Memory::Vmem, addr, why });
        }
        Ok(Loc::Mem { mem: Memory::Vmem, start, len: 4 })
    }

    fn lines(&self, state: &dyn FunctionalModel, rs1: XReg, imm: Imm12) -> Result<Loc, PlanError> {
        let word = u64::from(state.xreg(rs1).wrapping_add((imm.sext() << 5) as u32));
        let line_bytes = u64::from(self.vmem.line_bytes);
        let line = self.vmem.line_of_word(word);
        let (rows, addr) = (u64::from(self.cfg.rows), line * line_bytes);
        let len = rows * line_bytes;
        let why = if !line.is_multiple_of(rows) {
            Some("isn't aligned to a register")
        } else if line + rows > self.vmem.lines() {
            Some("runs past the end of VMEM")
        } else if self.vmem.bank(addr) != self.vmem.bank(addr + len - 1) {
            Some("crosses a VMEM bank")
        } else {
            None
        };
        match why {
            Some(why) => Err(PlanError::BadAddress { mem: Memory::Vmem, addr, why }),
            None => Ok(Loc::Mem { mem: Memory::Vmem, start: addr, len }),
        }
    }
}

impl ExecutionUnit for LoadStoreUnit {
    fn plan(
        &self,
        insn: &Instruction,
        state: &dyn FunctionalModel,
    ) -> Result<Vec<Plan>, PlanError> {
        assert_eq!(insn.spec().exu, Exu::Lsu, "{insn} does not issue to the LSU");
        use Instruction as I;
        let plan = match *insn {
            I::Lb { rd, imm, rs1 }
            | I::Lh { rd, imm, rs1 }
            | I::Lw { rd, imm, rs1 }
            | I::Lbu { rd, imm, rs1 }
            | I::Lhu { rd, imm, rs1 } => self.load(xreg(rd), self.word(state, rs1, imm)?, rs1),
            I::Seld { rd, imm, rs1 } => self.load(ereg(rd), self.word(state, rs1, imm)?, rs1),
            I::Sb { rs2, imm, rs1 } | I::Sh { rs2, imm, rs1 } | I::Sw { rs2, imm, rs1 } => {
                self.store(self.word(state, rs1, imm)?, rs2, rs1)
            }
            I::Vload { vd, imm, rs1 } => self.vload(vd, self.lines(state, rs1, imm)?, rs1),
            I::Vstore { vd, imm, rs1 } => self.vstore(vd, self.lines(state, rs1, imm)?, rs1),
            _ => unimplemented!("no LSU timing for {insn}"),
        };
        Ok(vec![plan])
    }
}

fn xreg(r: XReg) -> RegRef {
    RegRef { file: RegFile::Xrf, idx: r.idx() }
}

fn ereg(e: EReg) -> RegRef {
    RegRef { file: RegFile::Erf, idx: e.idx() }
}

fn mreg(r: MReg) -> RegRef {
    RegRef { file: RegFile::Mrf, idx: r.idx() }
}
