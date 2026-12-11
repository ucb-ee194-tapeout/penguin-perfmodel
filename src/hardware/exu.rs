use std::fmt;

use crate::hardware::vmem::VmemConfig;
use crate::hardware::vpu::LaneBox;
use crate::isa::arch_state::Fault;
use crate::isa::{Exu, Instruction, Mxu, RegFile, RegRef, XReg};


// window in which a location is accessed
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub at: u32,
    pub rows: u32,
    // cycles between consecutive rows (1 means 1 row per cycle)
    pub stride: u32,
    // extra cycles each row stays in use (stationary operands such as weights)
    pub hold: u32,
}

impl Window {
    // a single touch: scalar operands, or anything modeled as one instant
    pub const fn once(at: u32) -> Self {
        Self { at, rows: 1, stride: 0, hold: 0 }
    }

    // rows touched one after another, stride cycles apart
    pub const fn stream(at: u32, rows: u32, stride: u32) -> Self {
        assert!(rows > 0, "a window touches at least one row");
        Self { at, rows, stride, hold: 0 }
    }

    // first cycle row r is touched
    pub const fn first(&self, r: u32) -> u32 {
        self.at + r * self.stride
    }

    // last cycle row r is touched
    pub const fn last(&self, r: u32) -> u32 {
        self.first(r) + self.hold
    }

    // last cycle any row is touched
    pub const fn end(&self) -> u32 {
        self.last(self.rows - 1)
    }
}

// resources that locations are accessed through
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Resource {
    // unit's request ports into the MRF
    MrfReadPort(Exu, u8),
    MrfWritePort(Exu, u8),
    // unit's ports into VMEM
    VmemReadPort(Exu, u8),
    VmemWritePort(Exu, u8),
    // MXU accumulator load path
    AccLoadPath(Mxu),
    // acc buffer's SRAM ports (1R1W per buffer)
    AccRead(Mxu, u8),
    AccWrite(Mxu, u8),
    // weight buffer write port
    WeightWrite(Mxu),
    // VPU lane box: takes one row a cycle, from either slot. Booked as a hold
    LaneBox(LaneBox),
    // XLU transpose buffer: one tile at a time, from its first row in to its last row out
    XluBuffer,
    // an MRF bank SRAM ports (1R1W per bank)
    MrfBankRead(u8),
    MrfBankWrite(u8),
    // a VMEM bank: one SRAM port, one read or write a cycle
    VmemBank(u8),
    // a DMA channel: one transfer at a time
    DmaChannel(u8),
    // SoC bus: not modeled 1:1 with RTL
    Bus,
    // the scalar register file's one write port, shared by issue-stage results and scalar load
    // writeback (a load's writeback takes it even when the load targets x0 or a scale register)
    XrfWritePort,
    // the scale register file's one write port, shared by seli and seld
    ErfWritePort,
    // the scalar core tracks one scalar load at a time, from issue until its writeback
    ScalarLoad,
}


impl Resource {
    // the write port a register file's writers share, if it has one
    pub fn reg_write_port(reg: RegRef) -> Option<Self> {
        match reg.file {
            // writes to x0 don't use the port
            RegFile::Xrf if reg.idx != 0 => Some(Self::XrfWritePort),
            RegFile::Erf => Some(Self::ErfWritePort),
            _ => None,
        }
    }

    pub fn mrf_bank_port(loc: Loc, write: bool, mrf_banks: u8) -> Option<Self> {
        match loc {
            Loc::Reg(RegRef { file: RegFile::Mrf, idx }) => {
                let bank = idx % mrf_banks;
                Some(if write { Self::MrfBankWrite(bank) } else { Self::MrfBankRead(bank) })
            }
            _ => None,
        }
    }

    // the bank a VMEM access lands in. An access stays in one bank (the LSU requires it)
    pub fn vmem_bank(loc: Loc, vmem: &VmemConfig) -> Option<Self> {
        match loc {
            Loc::Mem { mem: Memory::Vmem, start, .. } => Some(Self::VmemBank(vmem.bank(start))),
            _ => None,
        }
    }
}

// a location (register file or memory). tracked by rows for data hazards
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loc {
    Reg(RegRef),
    Mem { mem: Memory, start: u64, len: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Memory {
    Vmem,
    Dram,
}

impl From<RegRef> for Loc {
    fn from(reg: RegRef) -> Self {
        Self::Reg(reg)
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Vmem => "vmem",
            Self::Dram => "dram",
        })
    }
}

impl fmt::Display for Loc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Reg(reg) => reg.fmt(f),
            Self::Mem { mem, start, len } => write!(f, "{mem}[{start:#x}..{:#x}]", start + len),
        }
    }
}

// one location read or written over a window and the hardware the stream holds while it runs
// scoreboard will check the location for data hazards and hardware for data hazards

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Access {
    pub loc: Loc,
    pub write: bool,
    pub win: Window,
    pub bus_addr: Option<u64>,
    // hardware the stream holds, e.g. a unit's MRF port or a lane box
    pub via: Vec<Resource>,
    pub issue_busy_through: Option<u32>,
    pub check_issue_busy: bool,
}

impl Access {
    pub fn read(loc: impl Into<Loc>, win: Window) -> Self {
        Self { loc: loc.into(), write: false, win, bus_addr: None, via: Vec::new(),
            issue_busy_through: None, check_issue_busy: false }
    }

    pub fn write(loc: impl Into<Loc>, win: Window) -> Self {
        Self { write: true, ..Self::read(loc, win) }
    }

    pub fn busy_through(mut self, cycle: u32) -> Self {
        self.issue_busy_through = Some(cycle);
        self
    }

    pub fn check_issue_busy(mut self) -> Self {
        self.check_issue_busy = true;
        self
    }

    pub fn via_bus(mut self, addr: u64) -> Self {
        self.bus_addr = Some(addr);
        self.via(Resource::Bus)
    }

    pub fn via(mut self, res: Resource) -> Self {
        self.via.push(res);
        self
    }
}

// special case hardware holds for a given number of cycles. for example,
// lane box holding column reduction's result until it's all reduced and ready
// to write
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hold {
    pub res: Resource,
    pub at: u32,
    pub len: u32,
}

// everything an instruction takes
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub accesses: Vec<Access>,
    pub holds: Vec<Hold>,
}

impl Plan {
    pub fn hold(mut self, res: Resource, at: u32, len: u32) -> Self {
        assert!(len > 0, "a hold takes at least one cycle");
        self.holds.push(Hold { res, at, len });
        self
    }

    // last cycle anything in the plan is in use (0 for an empty plan)
    pub fn end(&self) -> u32 {
        let accesses = self.accesses.iter().map(|a| a.win.end());
        let holds = self.holds.iter().map(|h| h.at + h.len - 1);
        accesses.chain(holds).max().unwrap_or(0)
    }
}

impl From<Vec<Access>> for Plan {
    fn from(accesses: Vec<Access>) -> Self {
        Self { accesses, holds: Vec::new() }
    }
}

// architectural state the timing model uses
pub trait FunctionalModel {
    fn xreg(&self, r: XReg) -> u32;
    fn dma_base(&self) -> u32;
    fn bus(&self, address: u64, _len: u64) -> (Memory, u64) {
        (Memory::Dram, address)
    }
    fn pc(&self) -> u32;
    fn fetch(&mut self) -> Option<Instruction>;
    fn execute(&mut self, insn: &Instruction, pc: u32) -> Result<Option<u32>, Fault>;
    fn set_pc(&mut self, pc: u32);
}

// why a unit can't plan an instruction
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    // an access the hardware rejects (asserts on)
    BadAddress { mem: Memory, addr: u64, why: &'static str },
    // a transfer size the hardware rejects
    BadSize { bytes: u32, why: &'static str },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadAddress { mem, addr, why } => write!(f, "{mem} address {addr:#x} {why}"),
            Self::BadSize { bytes, why } => write!(f, "a transfer of {bytes} bytes {why}"),
        }
    }
}

pub trait ExecutionUnit {
    fn plan(&self, insn: &Instruction, state: &dyn FunctionalModel) -> Result<Vec<Plan>, PlanError>;


    // resolve a speculative plan for a unit whose timing depends on when the instruction issues
    // (DMA, depends on DRAM)
    fn settle(&self, _insn: &Instruction, plan: Plan, _at: u64) -> Plan {
        plan
    }
}
