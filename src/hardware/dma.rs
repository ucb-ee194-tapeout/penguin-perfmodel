use std::cell::{Cell, RefCell};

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
    // VMEM's port on the SoC bus, for bus addresses mapped to VMEM (see ArchState::bus_target)
    pub vmem_port: BusPort,
}

impl Default for DmaConfig {
    // the RTL: 32-byte beats, up to 4 KiB a transfer
    fn default() -> Self {
        let (dram, vmem_port) = (Dram::default(), BusPort::default());
        Self { beat_bytes: 32, max_bytes: 4096, dram, vmem_port }
    }
}

// A memory's one port on the SoC bus: it takes a beat every "cycles_per_beat" cycles, the
// channels' transfers taking turns, and a transfer completes "latency" cycles after its last beat.
// VMEM's port has the lowest priority at the banks, so other traffic there slows it; that isn't
// modeled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusPort {
    pub cycles_per_beat: u32,
    pub latency: u32,
}

impl Default for BusPort {
    // the RTL's VMEM port: a 32-byte request every 2 cycles, about 10 cycles there and back
    fn default() -> Self {
        Self { cycles_per_beat: 2, latency: 10 }
    }
}

pub struct DmaUnit {
    pub cfg: DmaConfig,
    pub vmem: VmemConfig,
    // DRAM and the traffic it has served
    dram: RefCell<Box<dyn DramModel>>,
    // the first cycle VMEM's bus port is free to take another transfer
    vmem_port_free: Cell<u64>,
}

// one transfer's operands
struct Transfer {
    // a word address
    vmem: XReg,
    // the low word of a bus address
    bus: XReg,
    // bytes
    size: XReg,
    ch: Channel,
    to_vmem: bool,
}

impl DmaUnit {
    pub fn new(cfg: DmaConfig, vmem: VmemConfig, clock_ghz: f64) -> Self {
        let dram = RefCell::new(cfg.dram.model(clock_ghz));
        Self { cfg, vmem, dram, vmem_port_free: Cell::new(0) }
    }

    fn transfer(&self, state: &dyn FunctionalModel, t: Transfer) -> Result<Plan, PlanError> {
        let bytes = state.xreg(t.size);
        self.beats(bytes)?;
        let vmem = self.vmem_range(state.xreg(t.vmem), bytes)?;
        let (bus, addr) = self.bus_range(state, state.xreg(t.bus), bytes)?;
        // the off-chip side goes over the SoC bus
        let w = Window::once(1);
        let (from, to) = if t.to_vmem {
            (Access::read(bus, w).via_bus(addr), Access::write(vmem, w))
        } else {
            (Access::read(vmem, w), Access::write(bus, w).via_bus(addr))
        };
        let accesses = vec![
            Access::read(xreg(t.vmem), Window::once(0)),
            Access::read(xreg(t.bus), Window::once(0)),
            Access::read(xreg(t.size), Window::once(0)),
            from,
            to,
        ];
        // a cycle long until it issues and what its bus side reaches times it (see settle)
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

    // {dma.base, x[rs]}, a physical address on the SoC bus, and what the bus maps it to. DRAM
    // itself is the environment's, so only alignment is checked
    fn bus_range(
        &self,
        state: &dyn FunctionalModel,
        x: u32,
        bytes: u32,
    ) -> Result<(Loc, u64), PlanError> {
        let address = u64::from(state.dma_base()) << 32 | u64::from(x);
        if !address.is_multiple_of(u64::from(self.cfg.beat_bytes)) {
            let why = "isn't aligned to a beat";
            return Err(PlanError::BadAddress { mem: Memory::Dram, addr: address, why });
        }
        let (mem, start) = state.bus(address, u64::from(bytes));
        Ok((Loc::Mem { mem, start, len: u64::from(bytes) }, address))
    }

    // the cycle a transfer of "beats" through VMEM's bus port, issued at "at", completes, after the
    // transfers before it
    fn vmem_port_transfer(&self, at: u64, beats: u32) -> u64 {
        let port = self.cfg.vmem_port;
        let done = at.max(self.vmem_port_free.get()) + u64::from(beats * port.cycles_per_beat);
        self.vmem_port_free.set(done);
        done + u64::from(port.latency)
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
                let t = Transfer { vmem: rd, bus: rs1, size: rs2, ch, to_vmem: true };
                self.transfer(state, t)?
            }
            I::DmaStore { rd, rs1, rs2, ch } => {
                let t = Transfer { vmem: rs1, bus: rd, size: rs2, ch, to_vmem: false };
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

    // a transfer's length depends on the traffic before it on the memory its bus side reaches,
    // known once it issues
    fn settle(&self, insn: &Instruction, plan: Plan, at: u64) -> Plan {
        let load = match insn {
            Instruction::DmaLoad { .. } => true,
            Instruction::DmaStore { .. } => false,
            _ => return plan,
        };
        let (mem, bytes) = (plan.accesses.iter())
            .find_map(|a| match a.loc {
                Loc::Mem { mem, len, .. } if a.via.contains(&Resource::Bus) => Some((mem, len)),
                _ => None,
            })
            .expect("a transfer goes over the bus");
        let beats = (bytes / u64::from(self.cfg.beat_bytes)) as u32;
        let retire = match mem {
            Memory::Dram => self.dram.borrow_mut().transfer(at, beats, load),
            Memory::Vmem => self.vmem_port_transfer(at, beats),
        };
        lasting(plan, retire - at)
    }
}

fn xreg(r: XReg) -> RegRef {
    RegRef { file: RegFile::Xrf, idx: r.idx() }
}
