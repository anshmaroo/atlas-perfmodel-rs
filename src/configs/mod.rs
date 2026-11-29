use crate::hardware::core::{CoreConfig, FunctionalModel};

pub mod atlas;

// the configuration the simulator is built for: NPU_CONFIG at build time, atlas by default
// (build.rs). A new configuration adds its module above and its line here.
#[cfg(npu_config = "atlas")]
pub type Selected = atlas::Atlas;

#[cfg(npu_config = "atlas16")]
pub type Selected = atlas::Atlas16;

pub trait HardwareConfig {
    // the architectural state
    type State: FunctionalModel;

    // the timing model's configuration
    fn core() -> CoreConfig;

    // zeroed architectural state
    fn state() -> Self::State;
}
