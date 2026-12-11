use std::collections::HashMap;
use std::fmt;
use std::ops::Range;

use tch::{Device, Kind, Tensor};

use crate::hardware::exu::Memory;
// define all architectural state here
// scalar registers, scaling registers, tensor registers, buffers (accmulation, weight), DMA channels


/* TENSOR REGISTER/FILE */
// HEIGHT rows of WIDTH FP8 bytes; other views (u8, BF16) reinterpret the same bytes
#[derive(Debug)]
pub struct TensorRegister<const WIDTH: usize, const HEIGHT: usize> {
    data: Tensor,
}

impl<const WIDTH: usize, const HEIGHT: usize> Clone for TensorRegister<WIDTH, HEIGHT> {
    fn clone(&self) -> Self {
        Self { data: self.data.copy() }
    }
}

impl<const WIDTH: usize, const HEIGHT: usize> Default for TensorRegister<WIDTH, HEIGHT> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const WIDTH: usize, const HEIGHT: usize> TensorRegister<WIDTH, HEIGHT> {
    pub fn new() -> Self {
        let data = Tensor::zeros([HEIGHT as i64, WIDTH as i64], (Kind::Float8e4m3fn, Device::Cpu)); // default to CPU, possibly use GPU
        Self { data }
    }

    pub fn read(&self) -> Tensor {
        self.data.shallow_clone()
    }

    // any tensor of the register's size, in any dtype: its bytes are what's stored
    pub fn write(&mut self, data: Tensor) {
        let bytes = data.contiguous().view_dtype(Kind::Float8e4m3fn);
        assert_eq!(bytes.numel(), WIDTH * HEIGHT, "a tensor register holds {} bytes", WIDTH * HEIGHT);
        self.data = bytes.reshape([HEIGHT as i64, WIDTH as i64]);
    }
}


pub struct TensorRegfile<const REGISTER_WIDTH: usize, const REGISTER_HEIGHT: usize> {
    registers: [TensorRegister<REGISTER_WIDTH, REGISTER_HEIGHT>; 64], // fixed size 64 entries, this is an ISA rule
}

impl<const REGISTER_WIDTH: usize, const REGISTER_HEIGHT: usize> Default for TensorRegfile<REGISTER_WIDTH, REGISTER_HEIGHT> {
    fn default() -> Self {
        Self::new()
    }
}

impl <const REGISTER_WIDTH: usize, const REGISTER_HEIGHT: usize> TensorRegfile<REGISTER_WIDTH, REGISTER_HEIGHT> {
    pub fn new() -> Self {
        let registers = std::array::from_fn(|_| TensorRegister::new());
        Self { registers }
    }

    // one register as FP8: HEIGHT x WIDTH
    pub fn read(&self, reg: usize) -> Tensor {
        self.registers[reg].read()
    }

    pub fn write(&mut self, reg: usize, data: Tensor) {
        self.registers[reg].write(data)
    }

    // one register as BF16: HEIGHT x WIDTH/2
    pub fn read_bf16(&self, reg: usize) -> Tensor {
        self.read(reg).view_dtype(Kind::BFloat16)
    }

    // a bf16 tile (register pair): m[lower_reg] holds the left half of the columns and
    // m[lower_reg + 1] the right half, HEIGHT x WIDTH in all. The VPU also needs lower_reg even;
    // the MXU doesn't
    pub fn read_tile(&self, lower_reg: usize) -> Tensor {
        assert!(lower_reg < 63);
        Tensor::cat(&[self.read_bf16(lower_reg), self.read_bf16(lower_reg + 1)], 1)
    }

    // write a bf16 tile (register pair)
    pub fn write_tile(&mut self, lower_reg: usize, tile: Tensor) {
        assert!(lower_reg < 63);
        let half = (REGISTER_WIDTH / 2) as i64;
        self.write(lower_reg, tile.narrow(1, 0, half));
        self.write(lower_reg + 1, tile.narrow(1, half, half));
    }

    // a register pair in row order: m[lower_reg]'s rows, then m[lower_reg + 1]'s,
    // 2*HEIGHT x WIDTH/2 BF16
    pub fn read_rows(&self, lower_reg: usize) -> Tensor {
        assert!(lower_reg < 63);
        Tensor::cat(&[self.read_bf16(lower_reg), self.read_bf16(lower_reg + 1)], 0)
    }

    pub fn write_rows(&mut self, lower_reg: usize, rows: Tensor) {
        assert!(lower_reg < 63);
        let height = REGISTER_HEIGHT as i64;
        self.write(lower_reg, rows.narrow(0, 0, height));
        self.write(lower_reg + 1, rows.narrow(0, height, height));
    }
}

/* SCALAR/SCALING REGISTER/FILE */
type ScalarRegister = u32;

struct ScalarRegfile {
    registers: [ScalarRegister; 32]
}
impl ScalarRegfile {
    pub fn new() -> Self {
        let registers = [0 as u32; 32];
        Self {registers}
    }

    pub fn read(&self, index: usize) -> u32 {
        assert! (index < 32);
        self.registers[index]
    }

    pub fn write(&mut self, index: usize, data: u32) {
        assert! (index < 32);
        self.registers[index] = data;
    }

}

struct ScaleRegfile {
    registers: [ScalarRegister; 32]
}

impl ScaleRegfile {
    pub fn new() -> Self {
        let registers = [0 as u32; 32];
        Self {registers}
    }

    pub fn read(&self, index: usize) -> u32 {
        assert! (index < 32);
        self.registers[index]
    }

    pub fn write(&mut self, index: usize, data: u32) {
        assert! (index < 32);
        self.registers[index] = data;
    }

}


/* CSRS */
// the implemented CSR addresses; any other address reads and writes cycle
const CSR_ADDRESSES: [u32; 6] = [CSR_CYCLE, CSR_INSTRET, CSR_STATUS, CSR_ILLEGAL_PC, 0xC10, 0xC11];
pub const CSR_CYCLE: u32 = 0xC00;
pub const CSR_INSTRET: u32 = 0xC01;
// halted in bit 0, the halt cause above it; hardware driven
pub const CSR_STATUS: u32 = 0xC02;
// hardware driven
pub const CSR_ILLEGAL_PC: u32 = 0xC03;

// why the core halted, as CSR_STATUS encodes it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaltCause {
    Illegal = 1,
    Ecall = 2,
    Ebreak = 3,
}


/* FAULTS */
// an architectural access the hardware would assert on
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    // IMEM bytes [start, start + len) run past the end of IMEM
    Imem { start: u64, len: u64 },
    // VMEM bytes [start, start + len) run past the end of VMEM
    Vmem { start: u64, len: u64 },
    // bytes [address, address + len) leave the DRAM window
    Dram { address: u64, len: u64 },
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Imem { start, len } => {
                write!(f, "imem [{start:#x}..{:#x}) runs past the end of IMEM", start + len)
            }
            Self::Vmem { start, len } => {
                write!(f, "vmem [{start:#x}..{:#x}) runs past the end of VMEM", start + len)
            }
            Self::Dram { address, len } => {
                write!(f, "dram [{address:#x}..{:#x}) is outside the DRAM window", address + len)
            }
        }
    }
}

impl std::error::Error for Fault {}


/* MEMORY MAP */
pub const IMEM_BASE: u64 = 0x0002_0000;
pub const VMEM_BASE: u64 = 0x2000_0000;
pub const DRAM_BASE: u64 = 0x8000_0000;

// zeroed memory on the heap: these are too large for the stack
fn zeroed<const SIZE: usize>() -> Box<[u8; SIZE]> {
    vec![0u8; SIZE].into_boxed_slice().try_into().expect("a SIZE-byte slice")
}

const PAGE_BYTES: usize = 4096;

// Memory stored a page at a time, as pages are first written; a page never written reads as
// zero. DRAM's window is far larger than anything a program touches.
#[derive(Default)]
struct PagedMemory {
    pages: HashMap<u64, Box<[u8; PAGE_BYTES]>>,
}

impl PagedMemory {
    // `len` bytes from byte `offset`
    fn read(&self, offset: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0; len];
        for (page, within, done, n) in page_pieces(offset, len) {
            if let Some(bytes) = self.pages.get(&page) {
                out[done..done + n].copy_from_slice(&bytes[within..within + n]);
            }
        }
        out
    }

    fn write(&mut self, offset: u64, data: &[u8]) {
        for (page, within, done, n) in page_pieces(offset, data.len()) {
            let bytes = self.pages.entry(page).or_insert_with(|| Box::new([0; PAGE_BYTES]));
            bytes[within..within + n].copy_from_slice(&data[done..done + n]);
        }
    }
}

// `len` bytes from byte `offset`, split at page boundaries: each piece's page, offset within the
// page, offset within the run, and length
fn page_pieces(offset: u64, len: usize) -> impl Iterator<Item = (u64, usize, usize, usize)> {
    let mut done = 0;
    std::iter::from_fn(move || {
        (done < len).then(|| {
            let at = offset + done as u64;
            let within = (at % PAGE_BYTES as u64) as usize;
            let n = (PAGE_BYTES - within).min(len - done);
            let piece = (at / PAGE_BYTES as u64, within, done, n);
            done += n;
            piece
        })
    })
}


pub struct ArchState<const MACHINE_WIDTH: usize, const IMEM_SIZE: usize, const VMEM_SIZE: usize, const DRAM_SIZE: usize> {
    scalar_regfile: ScalarRegfile,
    scaling_regfile: ScaleRegfile,
    tensor_regfile: TensorRegfile<MACHINE_WIDTH, MACHINE_WIDTH>,
    // per MXU, per slot: one MACHINE_WIDTH x MACHINE_WIDTH FP8 weight tile
    weight_buffers: [[TensorRegister<MACHINE_WIDTH, MACHINE_WIDTH>; 2]; 2],
    // per MXU, per buffer: one MACHINE_WIDTH x MACHINE_WIDTH BF16 accumulation tile
    accumulators: [[Tensor; 2]; 2],
    // word address of the next instruction
    pc: u32,
    // the high word of DMA's DRAM addresses
    dma_base: u32,
    csrs: [u32; CSR_ADDRESSES.len()],
    halted: Option<HaltCause>,
    imem: Box<[u8; IMEM_SIZE]>,
    vmem: Box<[u8; VMEM_SIZE]>,
    // a window of DRAM_SIZE bytes from dram_base, stored only where written
    dram: PagedMemory,
    // physical address of DRAM's first byte
    dram_base: u64,
    // the physical address the SoC bus maps VMEM to, if it does
    vmem_bus_base: Option<u64>,
}

impl<const MACHINE_WIDTH: usize, const IMEM_SIZE: usize, const VMEM_SIZE: usize, const DRAM_SIZE: usize> Default
    for ArchState<MACHINE_WIDTH, IMEM_SIZE, VMEM_SIZE, DRAM_SIZE>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const MACHINE_WIDTH: usize, const IMEM_SIZE: usize, const VMEM_SIZE: usize, const DRAM_SIZE: usize>
    ArchState<MACHINE_WIDTH, IMEM_SIZE, VMEM_SIZE, DRAM_SIZE>
{
    // a tensor register's rows, and bytes a row
    pub const WIDTH: usize = MACHINE_WIDTH;

    // the same state with DRAM starting at physical address "base"
    pub fn with_dram_base(mut self, base: u64) -> Self {
        self.dram_base = base;
        self
    }

    // the same state with the SoC bus mapping VMEM to physical address "base", or not at all
    pub fn with_vmem_bus_base(mut self, base: Option<u64>) -> Self {
        self.vmem_bus_base = base;
        self
    }

    // everything zeroed
    pub fn new() -> Self {
        let width = MACHINE_WIDTH as i64;
        let accumulator = || Tensor::zeros([width, width], (Kind::BFloat16, Device::Cpu));
        Self {
            scalar_regfile: ScalarRegfile::new(),
            scaling_regfile: ScaleRegfile::new(),
            tensor_regfile: TensorRegfile::new(),
            weight_buffers: Default::default(),
            accumulators: std::array::from_fn(|_| std::array::from_fn(|_| accumulator())),
            pc: 0,
            dma_base: 0,
            csrs: [0; CSR_ADDRESSES.len()],
            halted: None,
            imem: zeroed(),
            vmem: zeroed(),
            dram: PagedMemory::default(),
            dram_base: DRAM_BASE,
            vmem_bus_base: Some(VMEM_BASE),
        }
    }

    /* scalar state */

    pub fn read_xrf(&self, rs: u8) -> u32 {
        self.scalar_regfile.read(usize::from(rs))
    }

    // x0 is hardwired to zero
    pub fn write_xrf(&mut self, rd: u8, value: u32) {
        if rd != 0 {
            self.scalar_regfile.write(usize::from(rd), value);
        }
    }

    pub fn read_erf(&self, rs: u8) -> u32 {
        self.scaling_regfile.read(usize::from(rs))
    }

    // scale registers are 8 bits
    pub fn write_erf(&mut self, rd: u8, value: u32) {
        self.scaling_regfile.write(usize::from(rd), value & 0xFF);
    }

    pub fn read_pc(&self) -> u32 {
        self.pc
    }

    // the PC addresses IMEM's words, and wraps within them
    pub fn write_pc(&mut self, pc: u32) {
        self.pc = pc % (IMEM_SIZE / 4) as u32;
    }

    pub fn read_dma_base(&self) -> u32 {
        self.dma_base
    }

    pub fn write_dma_base(&mut self, value: u32) {
        self.dma_base = value;
    }

    
    pub fn read_csr(&self, address: u32) -> u32 {
        match csr_index(address) {
            i if CSR_ADDRESSES[i] == CSR_STATUS => {
                self.halted.map_or(0, |cause| ((cause as u32) << 1) | 1)
            }
            i => self.csrs[i],
        }
    }

    // writes to the hardware-driven CSRs are dropped
    pub fn write_csr(&mut self, address: u32, value: u32) {
        let i = csr_index(address);
        if !matches!(CSR_ADDRESSES[i], CSR_STATUS | CSR_ILLEGAL_PC) {
            self.csrs[i] = value;
        }
    }

    pub fn halted(&self) -> Option<HaltCause> {
        self.halted
    }

    // an illegal instruction's PC goes in CSR_ILLEGAL_PC
    pub fn halt(&mut self, cause: HaltCause) {
        if cause == HaltCause::Illegal {
            self.csrs[csr_index(CSR_ILLEGAL_PC)] = self.pc;
        }
        self.halted = Some(cause);
    }

    /* tensor state */

    pub fn tensors(&self) -> &TensorRegfile<MACHINE_WIDTH, MACHINE_WIDTH> {
        &self.tensor_regfile
    }

    pub fn tensors_mut(&mut self) -> &mut TensorRegfile<MACHINE_WIDTH, MACHINE_WIDTH> {
        &mut self.tensor_regfile
    }

    // a weight slot as FP8: row j holds output column j's weights
    pub fn read_weights(&self, mxu: usize, slot: usize) -> Tensor {
        self.weight_buffers[mxu][slot].read()
    }

    pub fn write_weights(&mut self, mxu: usize, slot: usize, data: Tensor) {
        self.weight_buffers[mxu][slot].write(data)
    }

    // an accumulation buffer as BF16
    pub fn read_acc(&self, mxu: usize, acc: usize) -> Tensor {
        self.accumulators[mxu][acc].copy()
    }

    pub fn write_acc(&mut self, mxu: usize, acc: usize, data: Tensor) {
        let width = MACHINE_WIDTH as i64;
        assert_eq!(data.size(), [width, width], "an accumulator holds a {width} x {width} tile");
        self.accumulators[mxu][acc] = data.to_kind(Kind::BFloat16).contiguous();
    }

    /* memory */

    pub fn imem(&self) -> &[u8; IMEM_SIZE] {
        &self.imem
    }

    pub fn imem_mut(&mut self) -> &mut [u8; IMEM_SIZE] {
        &mut self.imem
    }

    // the instruction word at word address `pc`
    pub fn read_imem_word(&self, pc: u32) -> u32 {
        let at = 4 * (pc as usize % (IMEM_SIZE / 4));
        u32::from_le_bytes(self.imem[at..at + 4].try_into().expect("four bytes"))
    }

    // a program's words, little-endian, from IMEM byte offset `start`
    pub fn write_imem(&mut self, start: usize, data: &[u8]) -> Result<(), Fault> {
        let fault = Fault::Imem { start: start as u64, len: data.len() as u64 };
        let end = start.checked_add(data.len()).filter(|&end| end <= IMEM_SIZE).ok_or(fault)?;
        self.imem[start..end].copy_from_slice(data);
        Ok(())
    }

    // `len` bytes at VMEM byte offset `start`
    pub fn read_vmem(&self, start: usize, len: usize) -> Result<&[u8], Fault> {
        Ok(&self.vmem[vmem_range::<VMEM_SIZE>(start, len)?])
    }

    pub fn write_vmem(&mut self, start: usize, data: &[u8]) -> Result<(), Fault> {
        self.vmem[vmem_range::<VMEM_SIZE>(start, data.len())?].copy_from_slice(data);
        Ok(())
    }

    // `len` bytes at absolute physical address `address`, inside the DRAM window
    pub fn read_dram(&self, address: u64, len: usize) -> Result<Vec<u8>, Fault> {
        Ok(self.dram.read(dram_offset::<DRAM_SIZE>(self.dram_base, address, len)?, len))
    }

    pub fn write_dram(&mut self, address: u64, data: &[u8]) -> Result<(), Fault> {
        self.dram.write(dram_offset::<DRAM_SIZE>(self.dram_base, address, data.len())?, data);
        Ok(())
    }

    // where a bus target actually lands
    pub fn bus_target(&self, address: u64, len: u64) -> (Memory, u64) {
        let holds = |base: u64| {
            let end = address.checked_add(len);
            address >= base && end.is_some_and(|end| end <= base + VMEM_SIZE as u64)
        };
        match self.vmem_bus_base.filter(|&base| holds(base)) {
            Some(base) => (Memory::Vmem, address - base),
            None => (Memory::Dram, address),
        }
    }

    // read from bus
    pub fn read_bus(&self, address: u64, len: usize) -> Result<Vec<u8>, Fault> {
        match self.bus_target(address, len as u64) {
            (Memory::Vmem, start) => Ok(self.read_vmem(start as usize, len)?.to_vec()),
            (Memory::Dram, address) => self.read_dram(address, len),
        }
    }

    // write to bus
    pub fn write_bus(&mut self, address: u64, data: &[u8]) -> Result<(), Fault> {
        match self.bus_target(address, data.len() as u64) {
            (Memory::Vmem, start) => self.write_vmem(start as usize, data),
            (Memory::Dram, address) => self.write_dram(address, data),
        }
    }
}

fn vmem_range<const SIZE: usize>(start: usize, len: usize) -> Result<Range<usize>, Fault> {
    match start.checked_add(len) {
        Some(end) if end <= SIZE => Ok(start..end),
        _ => Err(Fault::Vmem { start: start as u64, len: len as u64 }),
    }
}

// where "len" bytes at physical address "address" start in a SIZE-byte DRAM window at "base"
fn dram_offset<const SIZE: usize>(base: u64, address: u64, len: usize) -> Result<u64, Fault> {
    let end = address.checked_add(len as u64);
    match end {
        Some(end) if address >= base && end <= base + SIZE as u64 => Ok(address - base),
        _ => Err(Fault::Dram { address, len: len as u64 }),
    }
}

fn csr_index(address: u32) -> usize {
    CSR_ADDRESSES.iter().position(|&a| a == address).unwrap_or(0)
}
