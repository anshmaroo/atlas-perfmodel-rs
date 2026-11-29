use crate::hardware::core::CoreConfig;
use crate::hardware::exu::FunctionalModel;

pub mod atlas;
pub mod atlas16;

macro_rules! configurations {
    ($($name:tt => $config:ty),+ $(,)?) => {
        $(
            #[cfg(npu_config = $name)]
            pub type Selected = $config;
        )+

        #[cfg(not(any($(npu_config = $name),+)))]
        compile_error!(concat!("NPU_CONFIG names no configuration; there's", $(" ", $name),+));
    };
}

configurations! {
    "atlas" => atlas::Atlas,
    "atlas16" => atlas16::Atlas16,
}

pub const NAME: &str = env!("NPU_CONFIG");

pub trait HardwareConfig {
    // the architectural state
    type State: FunctionalModel;

    // the timing model's configuration
    fn core() -> CoreConfig;

    // zeroed architectural state
    fn state() -> Self::State;
}
