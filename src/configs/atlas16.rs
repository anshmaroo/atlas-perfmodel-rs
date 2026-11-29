// Atlas with 16 x 16-byte tensor registers
use super::atlas::{CLOCK_GHZ, DRAM_BASE, DRAM_BYTES, IMEM_BYTES, VMEM_BANK_BYTES, VMEM_BANKS};
use crate::configs::HardwareConfig;
use crate::hardware::core::CoreConfig;
use crate::hardware::fetch::FetchConfig;
use crate::hardware::vmem::VmemConfig;
use crate::isa::arch_state::ArchState;

const WIDTH: usize = 16;

pub struct Atlas16;

impl HardwareConfig for Atlas16 {
    type State = ArchState<WIDTH, IMEM_BYTES, { VMEM_BANKS * VMEM_BANK_BYTES }, DRAM_BYTES>;

    fn core() -> CoreConfig {
        let vmem = VmemConfig {
            line_bytes: WIDTH as u32,
            bank_bytes: VMEM_BANK_BYTES as u32,
            banks: VMEM_BANKS as u8,
        };
        let fetch = FetchConfig { imem_words: (IMEM_BYTES / 4) as u32, ..FetchConfig::default() };
        CoreConfig { clock_ghz: CLOCK_GHZ, vmem, fetch, ..CoreConfig::default(WIDTH as u32) }
    }

    fn state() -> Self::State {
        Self::State::new().with_dram_base(DRAM_BASE)
    }
}