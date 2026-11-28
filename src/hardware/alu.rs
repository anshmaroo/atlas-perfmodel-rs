

use crate::hardware::exu::{Access, ExecutionUnit, Plan, PlanError, ScalarRegs, Window};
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
    fn plan(&self, insn: &Instruction, _: &dyn ScalarRegs) -> Result<Vec<Plan>, PlanError> {
        assert_eq!(insn.spec().exu, Exu::Scalar, "{insn} does not issue to the scalar unit");
        // fence waits for memory operations, so its timing comes with the LSU and DMA plans
        assert!(!matches!(insn, Instruction::Fence { .. }), "no scalar timing for {insn} yet");
        // read is strictly after the write it depends on so a result written in cycle
        // "latency - 1" is readable from "latency"
        let written = self.cfg.latency - 1;
        let reads = insn.reads().map(|r| Access::read(r, Window::once(0)));
        let writes = insn.writes().map(|r| Access::write(r, Window::once(written)));
        Ok(vec![reads.chain(writes).collect::<Vec<_>>().into()])
    }
}
