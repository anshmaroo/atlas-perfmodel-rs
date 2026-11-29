

use crate::hardware::exu::{
    Access, ExecutionUnit, FunctionalModel, Plan, PlanError, Resource, Window,
};
use crate::isa::{Exu, Instruction};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AluConfig {
    // cycles from issue until a dependent instruction can read the result (1: back to back)
    pub latency: u32,
}

impl Default for AluConfig {
    fn default() -> Self {
        Self { latency: 1 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScalarUnit {
    pub cfg: AluConfig,
}

impl ScalarUnit {
    pub fn new(cfg: AluConfig) -> Self {
        assert!(cfg.latency > 0, "a result can't be read before its instruction issues");
        Self { cfg }
    }
}

impl ExecutionUnit for ScalarUnit {
    fn plan(&self, insn: &Instruction, _: &dyn FunctionalModel) -> Result<Vec<Plan>, PlanError> {
        assert_eq!(insn.spec().exu, Exu::Scalar, "{insn} does not issue to the scalar unit");
        
        let written = self.cfg.latency - 1;
        let reads = insn.reads().map(|r| Access::read(r, Window::once(0)));
        let writes = insn.writes().map(|r| {
            let write = Access::write(r, Window::once(written));
            Resource::reg_write_port(r).into_iter().fold(write, Access::via)
        });
        Ok(vec![reads.chain(writes).collect::<Vec<_>>().into()])
    }
}
