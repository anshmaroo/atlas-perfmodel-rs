
use crate::hardware::exu::{
    Access, ExecutionUnit, FunctionalModel, Plan, PlanError, Resource, Window,
};
use crate::isa::{Exu, Instruction, MReg, RegFile, RegRef};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XluConfig {
    // rows in a tensor register
    pub rows: u32,
    // cycles from issue to the first row being read (the engine latches the command first)
    pub read_at: u32,
    // cycles from an MRF read request to its data
    pub sram_latency: u32,
}

impl XluConfig {
    // from the XLU engine at `rows` rows
    pub fn default(rows: u32) -> Self {
        assert!(rows > 0, "a tensor register has at least one row");
        Self { rows, read_at: 1, sram_latency: 1 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CrossLaneUnit {
    pub cfg: XluConfig,
}

impl CrossLaneUnit {
    pub fn new(cfg: XluConfig) -> Self {
        Self { cfg }
    }

    fn transpose(&self, vd: MReg, vs: MReg) -> Plan {
        let c = &self.cfg;
        let first_in = c.read_at + c.sram_latency;
        // the buffer is registered: the whole source is there the cycle after its last row lands
        let out = first_in + c.rows;
        let accesses = vec![
            Access::read(mreg(vs), Window::stream(c.read_at, c.rows, 1))
                .via(Resource::MrfReadPort(Exu::Xlu, 0)),
            Access::write(mreg(vd), Window::stream(out, c.rows, 1))
                .via(Resource::MrfWritePort(Exu::Xlu, 0)),
        ];
        // the next tile's first row can land once this tile's last column has left
        Plan::from(accesses).hold(Resource::XluBuffer, first_in, out + c.rows - first_in)
    }
}

impl ExecutionUnit for CrossLaneUnit {
    fn plan(&self, insn: &Instruction, _: &dyn FunctionalModel) -> Result<Vec<Plan>, PlanError> {
        assert_eq!(insn.spec().exu, Exu::Xlu, "{insn} does not issue to the XLU");
        match *insn {
            Instruction::VtrposeXlu { vd, vs1 } => Ok(vec![self.transpose(vd, vs1)]),
            _ => unimplemented!("no XLU timing for {insn}"),
        }
    }
}

fn mreg(r: MReg) -> RegRef {
    RegRef { file: RegFile::Mrf, idx: r.idx() }
}
