
use crate::configs::HardwareConfig;
use crate::hardware::core::CoreConfig;
use crate::hardware::vmem::VmemConfig;
use crate::isa::arch_state::ArchState;


/* Default Atlas Config, chosen at compile time.  */

// a tensor register is WIDTH rows of WIDTH bytes, and a VMEM line is one row
const WIDTH: usize = 32;
pub(super) const IMEM_BYTES: usize = 128 << 10;
// six single-port 256 KiB SRAMs
pub(super) const VMEM_BANKS: usize = 6;
pub(super) const VMEM_BANK_BYTES: usize = 256 << 10;
// a 64 GiB DRAM window, as in the RTL simulation (stored only where written)
pub(super) const DRAM_BASE: u64 = 0x8000_0000;
pub(super) const DRAM_BYTES: usize = 64 << 30;
// SoC bus maps VMEM here
pub(super) const VMEM_BUS_BASE: Option<u64> = Some(0x2000_0000);
// DRAM's timing is in nanoseconds
pub(super) const CLOCK_GHZ: f64 = 0.5;

pub struct Atlas;

impl HardwareConfig for Atlas {
    type State = ArchState<WIDTH, IMEM_BYTES, { VMEM_BANKS * VMEM_BANK_BYTES }, DRAM_BYTES>;

    fn core() -> CoreConfig {
        let vmem = VmemConfig {
            line_bytes: WIDTH as u32,
            bank_bytes: VMEM_BANK_BYTES as u32,
            banks: VMEM_BANKS as u8,
        };
        CoreConfig { clock_ghz: CLOCK_GHZ, vmem, ..CoreConfig::default(WIDTH as u32) }
    }

    fn state() -> Self::State {
        Self::State::new().with_dram_base(DRAM_BASE).with_vmem_bus_base(VMEM_BUS_BASE)
    }
}


