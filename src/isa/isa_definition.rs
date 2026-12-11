use tch::{Device, Kind, Tensor};

use crate::hardware::exu::{FunctionalModel, Memory};
use crate::isa::arch_state::{ArchState, Fault, HaltCause};
use crate::isa::numerics::{self, Unary};
use crate::isa::{Acc, Imm12, Instruction, MReg, MRegPair, Mxu, WBuf, XReg};

// bytes in a VMEM line
const LINE_BYTES: usize = 32;

impl<const W: usize, const I: usize, const V: usize, const D: usize> ArchState<W, I, V, D> {
    // applies `insn`, at word address `pc`; returns the word address a taken branch or jump sends
    // control to, or the fault the hardware would assert on
    pub fn exec(&mut self, insn: &Instruction, pc: u32) -> Result<Option<u32>, Fault> {
        use Instruction as In;
        match *insn {
            // ---- scalar loads and stores: VMEM through the LSU ----
            In::Lb { rd, imm, rs1 } => {
                let (addr, word) = self.load_word(rs1, imm)?;
                self.write_xrf(rd.idx(), sext(word >> (8 * (addr & 3)), 8));
            }
            In::Lh { rd, imm, rs1 } => {
                let (addr, word) = self.load_word(rs1, imm)?;
                self.write_xrf(rd.idx(), sext(word >> (8 * (addr & 2)), 16));
            }
            In::Lw { rd, imm, rs1 } => {
                let (_, word) = self.load_word(rs1, imm)?;
                self.write_xrf(rd.idx(), word);
            }
            In::Lbu { rd, imm, rs1 } => {
                let (addr, word) = self.load_word(rs1, imm)?;
                self.write_xrf(rd.idx(), (word >> (8 * (addr & 3))) & 0xFF);
            }
            In::Lhu { rd, imm, rs1 } => {
                let (addr, word) = self.load_word(rs1, imm)?;
                self.write_xrf(rd.idx(), (word >> (8 * (addr & 2))) & 0xFFFF);
            }
            // the scalar core takes the word's low byte, without shifting
            In::Seld { rd, imm, rs1 } => {
                let (_, word) = self.load_word(rs1, imm)?;
                self.write_erf(rd.idx(), word & 0xFF);
            }
            In::Sb { rs2, imm, rs1 } => self.store(rs1, rs2, imm, 1)?,
            In::Sh { rs2, imm, rs1 } => self.store(rs1, rs2, imm, 2)?,
            In::Sw { rs2, imm, rs1 } => self.store(rs1, rs2, imm, 4)?,
            In::Seli { rd, imm } => self.write_erf(rd.idx(), imm.sext() as u32),

            // ---- tensor loads and stores: a register's worth of VMEM lines ----
            In::Vload { vd, imm, rs1 } => {
                let start = self.line_address(self.x(rs1).wrapping_add((imm.sext() << 5) as u32));
                let bytes = Tensor::from_slice(self.read_vmem(start, W * W)?);
                self.tensors_mut().write(usize::from(vd.idx()), bytes);
            }
            In::Vstore { vd, imm, rs1 } => {
                let start = self.line_address(self.x(rs1).wrapping_add((imm.sext() << 5) as u32));
                let bytes = self.mreg_bytes(vd);
                self.write_vmem(start, &bytes)?;
            }

            // ---- scalar compute ----
            In::Addi { rd, rs1, imm } => self.write_xrf(rd.idx(), self.x(rs1).wrapping_add(imm12(imm))),
            In::Slti { rd, rs1, imm } => {
                self.write_xrf(rd.idx(), u32::from((self.x(rs1) as i32) < imm.sext()))
            }
            In::Sltiu { rd, rs1, imm } => {
                self.write_xrf(rd.idx(), u32::from(self.x(rs1) < imm12(imm)))
            }
            In::Xori { rd, rs1, imm } => self.write_xrf(rd.idx(), self.x(rs1) ^ imm12(imm)),
            In::Ori { rd, rs1, imm } => self.write_xrf(rd.idx(), self.x(rs1) | imm12(imm)),
            In::Andi { rd, rs1, imm } => self.write_xrf(rd.idx(), self.x(rs1) & imm12(imm)),
            In::Slli { rd, rs1, imm } => self.write_xrf(rd.idx(), self.x(rs1) << (imm.zext() & 31)),
            In::Srli { rd, rs1, imm } => self.write_xrf(rd.idx(), self.x(rs1) >> (imm.zext() & 31)),
            In::Srai { rd, rs1, imm } => {
                self.write_xrf(rd.idx(), ((self.x(rs1) as i32) >> (imm.zext() & 31)) as u32)
            }
            In::Add { rd, rs1, rs2 } => self.write_xrf(rd.idx(), self.x(rs1).wrapping_add(self.x(rs2))),
            In::Sub { rd, rs1, rs2 } => self.write_xrf(rd.idx(), self.x(rs1).wrapping_sub(self.x(rs2))),
            In::Sll { rd, rs1, rs2 } => self.write_xrf(rd.idx(), self.x(rs1) << (self.x(rs2) & 31)),
            In::Slt { rd, rs1, rs2 } => {
                self.write_xrf(rd.idx(), u32::from((self.x(rs1) as i32) < (self.x(rs2) as i32)))
            }
            In::Sltu { rd, rs1, rs2 } => self.write_xrf(rd.idx(), u32::from(self.x(rs1) < self.x(rs2))),
            In::Xor { rd, rs1, rs2 } => self.write_xrf(rd.idx(), self.x(rs1) ^ self.x(rs2)),
            In::Srl { rd, rs1, rs2 } => self.write_xrf(rd.idx(), self.x(rs1) >> (self.x(rs2) & 31)),
            In::Sra { rd, rs1, rs2 } => {
                self.write_xrf(rd.idx(), ((self.x(rs1) as i32) >> (self.x(rs2) & 31)) as u32)
            }
            In::Or { rd, rs1, rs2 } => self.write_xrf(rd.idx(), self.x(rs1) | self.x(rs2)),
            In::And { rd, rs1, rs2 } => self.write_xrf(rd.idx(), self.x(rs1) & self.x(rs2)),
            In::Lui { rd, imm } => self.write_xrf(rd.idx(), imm.zext() << 12),
            // PCs are word addresses
            In::Auipc { rd, imm } => self.write_xrf(rd.idx(), (imm.zext() << 12).wrapping_add(pc)),

            // ---- control flow: branch and jal offsets count half-instructions ----
            In::Beq { rs1, rs2, imm } => return Ok(branch(pc, imm.sext(), self.x(rs1) == self.x(rs2))),
            In::Bne { rs1, rs2, imm } => return Ok(branch(pc, imm.sext(), self.x(rs1) != self.x(rs2))),
            In::Blt { rs1, rs2, imm } => {
                return Ok(branch(pc, imm.sext(), (self.x(rs1) as i32) < (self.x(rs2) as i32)));
            }
            In::Bge { rs1, rs2, imm } => {
                return Ok(branch(pc, imm.sext(), (self.x(rs1) as i32) >= (self.x(rs2) as i32)));
            }
            In::Bltu { rs1, rs2, imm } => return Ok(branch(pc, imm.sext(), self.x(rs1) < self.x(rs2))),
            In::Bgeu { rs1, rs2, imm } => return Ok(branch(pc, imm.sext(), self.x(rs1) >= self.x(rs2))),
            In::Jal { rd, imm } => {
                self.write_xrf(rd.idx(), pc.wrapping_add(1));
                return Ok(branch(pc, imm.sext(), true));
            }
            In::Jalr { rd, rs1, imm } => {
                let target = self.x(rs1).wrapping_add(imm12(imm));
                self.write_xrf(rd.idx(), pc.wrapping_add(1));
                return Ok(Some(target));
            }

            // ---- CSRs: rd gets the old value ----
            In::Csrrw { rd, imm, rs1 } => {
                let x = self.x(rs1);
                self.csr(rd, imm, |_| x)
            }
            In::Csrrs { rd, imm, rs1 } => {
                let x = self.x(rs1);
                self.csr(rd, imm, |old| old | x)
            }
            In::Csrrc { rd, imm, rs1 } => {
                let x = self.x(rs1);
                self.csr(rd, imm, |old| old & !x)
            }
            In::Csrrwi { rd, imm, rs1 } => self.csr(rd, imm, |_| rs1.zext() & 31),
            In::Csrrsi { rd, imm, rs1 } => self.csr(rd, imm, |old| old | (rs1.zext() & 31)),
            In::Csrrci { rd, imm, rs1 } => self.csr(rd, imm, |old| old & !(rs1.zext() & 31)),
            In::Ecall {} => self.halt(HaltCause::Ecall),
            In::Ebreak {} => self.halt(HaltCause::Ebreak),
            // no effect on architectural state
            In::Fence {} | In::Delay { .. } | In::DmaWait { .. } => {}

            // ---- VPU: BF16 tiles are register pairs, m[vd] the left half of the columns ----
            In::VaddBf16 { vd, vs1, vs2 } => self.binary(vd, vs1, vs2, numerics::add),
            In::VsubBf16 { vd, vs1, vs2 } => self.binary(vd, vs1, vs2, numerics::sub),
            In::VmulBf16 { vd, vs1, vs2 } => self.binary(vd, vs1, vs2, numerics::mul),
            In::VminimumBf16 { vd, vs1, vs2 } => self.binary(vd, vs1, vs2, numerics::minimum),
            In::VmaximumBf16 { vd, vs1, vs2 } => self.binary(vd, vs1, vs2, numerics::maximum),
            In::Vmov { vd, vs1 } => self.unary(vd, vs1, Tensor::copy),
            In::VrecipBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Rcp),
            In::VexpBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Exp),
            In::Vexp2Bf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Exp2),
            In::VreluBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Relu),
            In::VsinBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Sin),
            In::VcosBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Cos),
            In::VtanhBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Tanh),
            In::Vlog2Bf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Log2),
            In::VsqrtBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Sqrt),
            In::VsquareBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Square),
            In::VcubeBf16 { vd, vs1 } => self.lane_box(vd, vs1, Unary::Cube),
            // row reductions: each row of the tile reduces to one value, written across the row
            In::VredsumRowBf16 { vd, vs1 } => {
                self.unary(vd, vs1, |x| numerics::row_sum(x).expand_as(x))
            }
            In::VredminRowBf16 { vd, vs1 } => {
                self.unary(vd, vs1, |x| numerics::amin(x, -1).expand_as(x))
            }
            In::VredmaxRowBf16 { vd, vs1 } => {
                self.unary(vd, vs1, |x| numerics::amax(x, -1).expand_as(x))
            }
            // column reductions: each lane reduces all rows of both registers, and every row of
            // both registers gets the results
            In::VredsumBf16 { vd, vs1 } => {
                self.column(vd, vs1, |x| numerics::column_sum(x).expand_as(x))
            }
            In::VredminBf16 { vd, vs1 } => self.column(vd, vs1, |x| numerics::amin(x, 0).expand_as(x)),
            In::VredmaxBf16 { vd, vs1 } => self.column(vd, vs1, |x| numerics::amax(x, 0).expand_as(x)),
            // FP8 row k holds BF16 rows 2k and 2k + 1 of the pair in register order, divided by
            // the scale
            In::VpackBf16Fp8 { vd, vs2, es1 } => {
                let rows = self.tensors().read_rows(usize::from(vs2.idx()));
                let fp8 = numerics::to_fp8(&rows, self.read_erf(es1.idx()));
                self.tensors_mut().write(usize::from(vd.idx()), fp8);
            }
            // the inverse, multiplied by the scale
            In::VunpackFp8Bf16 { vd, vs2, es1 } => {
                let fp8 = self.tensors().read(usize::from(vs2.idx()));
                let bf16 = numerics::from_fp8(&fp8, self.read_erf(es1.idx()));
                let rows = bf16.reshape([2 * W as i64, W as i64 / 2]);
                self.tensors_mut().write_rows(usize::from(vd.idx()), rows);
            }
            // the immediate is raw BF16 bits; all and row write the pair, col and one m[vd] only
            In::VliAll { vd, imm } => {
                let tile = bf16_bits([W as i64, W as i64], |t| fill(t, imm.zext()));
                self.set_tile(vd, tile);
            }
            In::VliRow { vd, imm } => {
                let tile = bf16_bits([W as i64, W as i64], |t| fill(&t.narrow(0, 0, 1), imm.zext()));
                self.set_tile(vd, tile);
            }
            In::VliCol { vd, imm } => {
                let reg = bf16_bits([W as i64, W as i64 / 2], |t| fill(&t.narrow(1, 0, 1), imm.zext()));
                self.tensors_mut().write(usize::from(vd.idx()), reg);
            }
            In::VliOne { vd, imm } => {
                let one = |t: &Tensor| fill(&t.narrow(0, 0, 1).narrow(1, 0, 1), imm.zext());
                let reg = bf16_bits([W as i64, W as i64 / 2], one);
                self.tensors_mut().write(usize::from(vd.idx()), reg);
            }

            // ---- XLU: a byte-wise transpose ----
            In::VtrposeXlu { vd, vs1 } => {
                let bytes = self.tensors().read(usize::from(vs1.idx())).view_dtype(Kind::Uint8);
                self.tensors_mut().write(usize::from(vd.idx()), bytes.transpose(0, 1));
            }

            // ---- MXUs ----
            In::VmatpushWeightMxu0 { vd, vs1 } => self.push_weights(Mxu::Mxu0, vd, vs1),
            In::VmatpushWeightMxu1 { vd, vs1 } => self.push_weights(Mxu::Mxu1, vd, vs1),
            In::VmatpushAccFp8Mxu0 { vd, vs1 } => self.push_acc_fp8(Mxu::Mxu0, vd, vs1),
            In::VmatpushAccFp8Mxu1 { vd, vs1 } => self.push_acc_fp8(Mxu::Mxu1, vd, vs1),
            In::VmatpushAccBf16Mxu0 { vd, vs1 } => self.push_acc_bf16(Mxu::Mxu0, vd, vs1),
            In::VmatpushAccBf16Mxu1 { vd, vs1 } => self.push_acc_bf16(Mxu::Mxu1, vd, vs1),
            In::VmatpopFp8AccMxu0 { vd, vs2, es1 } => self.pop_fp8(Mxu::Mxu0, vd, vs2, es1.idx()),
            In::VmatpopFp8AccMxu1 { vd, vs2, es1 } => self.pop_fp8(Mxu::Mxu1, vd, vs2, es1.idx()),
            In::VmatpopBf16AccMxu0 { vd, vs2 } => self.set_tile(vd, self.read_acc(0, acc(vs2))),
            In::VmatpopBf16AccMxu1 { vd, vs2 } => self.set_tile(vd, self.read_acc(1, acc(vs2))),
            In::VmatmulMxu0 { vd, vs1, vs2 } => self.matmul(Mxu::Mxu0, vd, vs1, vs2, false),
            In::VmatmulMxu1 { vd, vs1, vs2 } => self.matmul(Mxu::Mxu1, vd, vs1, vs2, false),
            In::VmatmulAccMxu0 { vd, vs1, vs2 } => self.matmul(Mxu::Mxu0, vd, vs1, vs2, true),
            In::VmatmulAccMxu1 { vd, vs1, vs2 } => self.matmul(Mxu::Mxu1, vd, vs1, vs2, true),

            // ---- DMA: bus address {dma.base, x[rs]} <-> the VMEM line a word address names ----
            In::DmaLoad { rd, rs1, rs2, .. } => {
                let data = self.read_bus(self.bus_address(rs1), self.x(rs2) as usize)?;
                self.write_vmem(self.line_address(self.x(rd)), &data)?;
            }
            In::DmaStore { rd, rs1, rs2, .. } => {
                let start = self.line_address(self.x(rs1));
                let data = self.read_vmem(start, self.x(rs2) as usize)?.to_vec();
                self.write_bus(self.bus_address(rd), &data)?;
            }
            In::DmaConfig { rs1, .. } => self.write_dma_base(self.x(rs1)),
        }
        Ok(None)
    }

    fn x(&self, r: XReg) -> u32 {
        self.read_xrf(r.idx())
    }

    // A scalar LSU byte address: only VMEM's address bits reach the LSU
    fn vmem_address(&self, rs1: XReg, imm: Imm12) -> usize {
        self.x(rs1).wrapping_add(imm12(imm)) as usize & low_bits(bits(V))
    }

    // the VMEM byte address of the line a word address names: the word's bits within the line
    // drop out, and bits beyond VMEM wrap
    fn line_address(&self, words: u32) -> usize {
        let offset_bits = (LINE_BYTES / 4).ilog2();
        ((words >> offset_bits) as usize & low_bits(bits(V / LINE_BYTES))) * LINE_BYTES
    }

    // DMA's off-chip address: a physical address on the SoC bus (DRAM, or VMEM where it's mapped)
    fn bus_address(&self, r: XReg) -> u64 {
        u64::from(self.read_dma_base()) << 32 | u64::from(self.x(r))
    }

    // scalar loads read the aligned word holding the byte address
    fn load_word(&self, rs1: XReg, imm: Imm12) -> Result<(usize, u32), Fault> {
        let addr = self.vmem_address(rs1, imm);
        let word = self.read_vmem(addr & !3, 4)?.try_into().expect("four bytes");
        Ok((addr, u32::from_le_bytes(word)))
    }

    // the hardware ignores bit 0 for halfwords and bits 1:0 for words
    fn store(&mut self, rs1: XReg, rs2: XReg, imm: Imm12, size: usize) -> Result<(), Fault> {
        let addr = self.vmem_address(rs1, imm) & !(size - 1);
        let bytes = self.x(rs2).to_le_bytes();
        self.write_vmem(addr, &bytes[..size])
    }

    fn csr(&mut self, rd: XReg, address: Imm12, new: impl FnOnce(u32) -> u32) {
        let old = self.read_csr(address.zext());
        let value = new(old);
        self.write_csr(address.zext(), value);
        self.write_xrf(rd.idx(), old);
    }

    fn mreg_bytes(&self, r: MReg) -> Vec<u8> {
        let bytes = self.tensors().read(usize::from(r.idx())).view_dtype(Kind::Uint8);
        Vec::<u8>::try_from(bytes.flatten(0, -1)).expect("a register's bytes")
    }

    fn tile(&self, p: MRegPair) -> Tensor {
        self.tensors().read_tile(usize::from(p.idx()))
    }

    fn set_tile(&mut self, p: MRegPair, tile: Tensor) {
        self.tensors_mut().write_tile(usize::from(p.idx()), tile.to_kind(Kind::BFloat16));
    }

    fn unary(&mut self, vd: MRegPair, vs: MRegPair, op: impl Fn(&Tensor) -> Tensor) {
        let result = op(&self.tile(vs));
        self.set_tile(vd, result);
    }

    // a lane-box op on each element
    fn lane_box(&mut self, vd: MRegPair, vs: MRegPair, op: Unary) {
        self.unary(vd, vs, |x| numerics::unary(op, x));
    }

    fn binary(
        &mut self,
        vd: MRegPair,
        vs1: MRegPair,
        vs2: MRegPair,
        op: impl Fn(&Tensor, &Tensor) -> Tensor,
    ) {
        let result = op(&self.tile(vs1), &self.tile(vs2));
        self.set_tile(vd, result);
    }

    // on the pair in register order: m[vs]'s rows, then m[vs + 1]'s
    fn column(&mut self, vd: MRegPair, vs: MRegPair, op: impl Fn(&Tensor) -> Tensor) {
        let rows = self.tensors().read_rows(usize::from(vs.idx()));
        let result = op(&rows).to_kind(Kind::BFloat16);
        self.tensors_mut().write_rows(usize::from(vd.idx()), result);
    }

    fn push_weights(&mut self, mxu: Mxu, slot: WBuf, vs: MReg) {
        let bytes = self.tensors().read(usize::from(vs.idx()));
        self.write_weights(mxu as usize, usize::from(slot.idx()), bytes);
    }

    // FP8 unpacked at unit scale
    fn push_acc_fp8(&mut self, mxu: Mxu, vd: Acc, vs: MReg) {
        let fp8 = self.tensors().read(usize::from(vs.idx()));
        self.write_acc(mxu as usize, acc(vd), numerics::from_fp8(&fp8, 127));
    }

    fn push_acc_bf16(&mut self, mxu: Mxu, vd: Acc, vs: MRegPair) {
        let tile = self.tile(vs);
        self.write_acc(mxu as usize, acc(vd), tile);
    }

    // multiplied by the scale, unlike vpack
    fn pop_fp8(&mut self, mxu: Mxu, vd: MReg, vs: Acc, scale: u8) {
        let fp8 = numerics::acc_to_fp8(&self.read_acc(mxu as usize, acc(vs)), self.read_erf(scale));
        self.tensors_mut().write(usize::from(vd.idx()), fp8);
    }

    // weight row j holds output column j's weights: acc = A @ W^T (+ acc)
    fn matmul(&mut self, mxu: Mxu, vd: Acc, vs1: MReg, vs2: WBuf, accumulate: bool) {
        let (unit, width) = (mxu as usize, W as i64);
        let a = self.tensors().read(usize::from(vs1.idx()));
        let w = self.read_weights(unit, usize::from(vs2.idx())).transpose(0, 1);
        let c = if accumulate {
            self.read_acc(unit, acc(vd))
        } else {
            Tensor::zeros([width, width], (Kind::BFloat16, Device::Cpu))
        };
        // mxu0 is the systolic array, mxu1 the inner-product trees
        let matmul = match mxu {
            Mxu::Mxu0 => numerics::systolic_matmul,
            Mxu::Mxu1 => numerics::inner_product_matmul,
        };
        self.write_acc(unit, acc(vd), matmul(&a, &w, &c));
    }
}

// a value's low `bits` bits, sign-extended
fn sext(value: u32, bits: u32) -> u32 {
    let shift = 32 - bits;
    (((value << shift) as i32) >> shift) as u32
}

fn imm12(imm: Imm12) -> u32 {
    imm.sext() as u32
}

// `offset` counts half-instructions from the branch
fn branch(pc: u32, offset: i32, taken: bool) -> Option<u32> {
    taken.then(|| pc.wrapping_add((offset >> 1) as u32))
}

fn acc(a: Acc) -> usize {
    usize::from(a.idx())
}

// bits needed to address `size` units
fn bits(size: usize) -> u32 {
    (size - 1).ilog2() + 1
}

fn low_bits(bits: u32) -> usize {
    (1 << bits) - 1
}

// a zeroed BF16 tensor whose raw bits `set` fills in
fn bf16_bits(shape: [i64; 2], set: impl Fn(&Tensor)) -> Tensor {
    let bits = Tensor::zeros(shape, (Kind::Int16, Device::Cpu));
    set(&bits);
    bits.view_dtype(Kind::BFloat16)
}

// fills a view of raw BF16 bits, in place, with `imm`'s low 16 bits
fn fill(view: &Tensor, imm: u32) {
    let _ = view.shallow_clone().fill_(i64::from(imm as u16 as i16));
}

impl<const W: usize, const I: usize, const V: usize, const D: usize> FunctionalModel
    for ArchState<W, I, V, D>
{
    fn xreg(&self, r: XReg) -> u32 {
        self.read_xrf(r.idx())
    }

    fn dma_base(&self) -> u32 {
        self.read_dma_base()
    }

    fn bus(&self, address: u64, len: u64) -> (Memory, u64) {
        self.bus_target(address, len)
    }

    fn pc(&self) -> u32 {
        self.read_pc()
    }

    fn fetch(&mut self) -> Option<Instruction> {
        let insn = Instruction::decode(self.read_imem_word(self.read_pc())).ok();
        if insn.is_none() {
            self.halt(HaltCause::Illegal);
        }
        insn
    }

    fn execute(&mut self, insn: &Instruction, pc: u32) -> Result<Option<u32>, Fault> {
        self.exec(insn, pc)
    }

    fn set_pc(&mut self, pc: u32) {
        self.write_pc(pc);
    }
}
