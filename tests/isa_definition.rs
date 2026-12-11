// ISA semantics on the architectural state, and the functional model driving the timing core.
use npu_model_rs::hardware::core::{Core, CoreConfig, Interlocks};
use npu_model_rs::hardware::core::{ScheduleError, Stop};
use npu_model_rs::hardware::exu::Memory;
use npu_model_rs::isa::arch_state::{ArchState, CSR_ILLEGAL_PC, CSR_STATUS, Fault, HaltCause};
use npu_model_rs::isa::{
    BImm, Imm12, Imm16, Imm20, Instruction as I, JImm, UImm5, acc, ch, e, m, mp, w, x,
};
use tch::{Kind, Tensor};

// 32-byte rows, 128 KiB IMEM, 1.5 MiB VMEM, 1 MiB DRAM
type State = ArchState<32, 0x2_0000, 0x18_0000, 0x10_0000>;

const ONE: i64 = 0x3f80; // BF16 1.0
const FP8_ONE: u8 = 0x38; // E4M3 1.0

fn imm(v: i64) -> Imm12 {
    Imm12::new(v).unwrap()
}

fn run(state: &mut State, program: &[I]) {
    for insn in program {
        state.exec(insn, 0).unwrap();
    }
}

// zeroed state with "program" in IMEM from word 0
fn loaded(program: &[I]) -> State {
    let mut state = State::new();
    let words: Vec<u8> = program.iter().flat_map(|insn| insn.encode().to_le_bytes()).collect();
    state.write_imem(0, &words).unwrap();
    state
}

fn floats(t: &Tensor) -> Vec<f32> {
    Vec::<f32>::try_from(t.to_kind(Kind::Float).flatten(0, -1)).unwrap()
}

fn all(t: &Tensor, value: f32) -> bool {
    floats(t).iter().all(|&v| v == value)
}

fn tile(state: &State, lo: usize) -> Tensor {
    state.tensors().read_tile(lo)
}

#[test]
fn scalar_compute() {
    let mut s = State::new();
    run(
        &mut s,
        &[
            I::Addi { rd: x(1), rs1: x(0), imm: imm(-5) },
            I::Addi { rd: x(2), rs1: x(0), imm: imm(3) },
            I::Slt { rd: x(3), rs1: x(1), rs2: x(2) },
            I::Sltu { rd: x(4), rs1: x(1), rs2: x(2) },
            I::Srai { rd: x(5), rs1: x(1), imm: UImm5::new(1).unwrap() },
            I::Lui { rd: x(6), imm: Imm20::new(0x12345).unwrap() },
            I::Add { rd: x(0), rs1: x(2), rs2: x(2) },
        ],
    );
    assert_eq!(s.read_xrf(1), -5i32 as u32);
    assert_eq!(s.read_xrf(3), 1); // -5 < 3 signed
    assert_eq!(s.read_xrf(4), 0); // but not unsigned
    assert_eq!(s.read_xrf(5), -3i32 as u32); // arithmetic shift rounds down
    assert_eq!(s.read_xrf(6), 0x1234_5000);
    assert_eq!(s.read_xrf(0), 0); // x0 stays zero
    // auipc adds the instruction's word address
    s.exec(&I::Auipc { rd: x(7), imm: Imm20::new(1).unwrap() }, 10).unwrap();
    assert_eq!(s.read_xrf(7), 0x1000 + 10);
}

#[test]
fn scalar_loads_and_stores() {
    let mut s = State::new();
    run(
        &mut s,
        &[
            I::Addi { rd: x(1), rs1: x(0), imm: imm(0x100) },
            I::Lui { rd: x(2), imm: Imm20::new(0x8badf).unwrap() },
            I::Addi { rd: x(2), rs1: x(2), imm: imm(0x00d) },
            I::Sw { rs2: x(2), imm: imm(0), rs1: x(1) },
            I::Lw { rd: x(3), imm: imm(0), rs1: x(1) },
            I::Lb { rd: x(4), imm: imm(3), rs1: x(1) },
            I::Lbu { rd: x(5), imm: imm(3), rs1: x(1) },
            I::Lhu { rd: x(6), imm: imm(0), rs1: x(1) },
            I::Sb { rs2: x(2), imm: imm(5), rs1: x(1) },
            I::Seld { rd: e(1), imm: imm(0), rs1: x(1) },
        ],
    );
    assert_eq!(s.read_xrf(3), 0x8bad_f00d);
    assert_eq!(s.read_xrf(4), 0xffff_ff8b); // sign-extended top byte
    assert_eq!(s.read_xrf(5), 0x8b);
    assert_eq!(s.read_xrf(6), 0xf00d);
    assert_eq!(s.read_vmem(0x104, 2).unwrap(), [0x00, 0x0d]); // sb writes only its byte
    assert_eq!(s.read_erf(1), 0x0d); // seld takes the word's low byte
}

#[test]
fn control_flow_targets() {
    let mut s = State::new();
    run(&mut s, &[I::Addi { rd: x(1), rs1: x(0), imm: imm(7) }]);
    // branch offsets count half-instructions: -4 is two instructions back
    let beq = |rs2| I::Beq { rs1: x(1), rs2: x(rs2), imm: BImm::new(-4).unwrap() };
    assert_eq!(s.exec(&beq(1), 10), Ok(Some(8)));
    assert_eq!(s.exec(&beq(0), 10), Ok(None));
    // jal links the next word address
    assert_eq!(s.exec(&I::Jal { rd: x(2), imm: JImm::new(8).unwrap() }, 10), Ok(Some(14)));
    assert_eq!(s.read_xrf(2), 11);
    // jalr jumps to rs1 + imm, reading rs1 before linking into it
    assert_eq!(s.exec(&I::Jalr { rd: x(1), rs1: x(1), imm: imm(3) }, 20), Ok(Some(10)));
    assert_eq!(s.read_xrf(1), 21);
}

#[test]
fn csrs_and_halting() {
    let mut s = State::new();
    run(
        &mut s,
        &[
            I::Addi { rd: x(1), rs1: x(0), imm: imm(42) },
            I::Csrrw { rd: x(0), imm: imm(0xc10), rs1: x(1) },
            I::Csrrs { rd: x(2), imm: imm(0xc10), rs1: x(0) },
        ],
    );
    assert_eq!(s.read_xrf(2), 42);
    s.exec(&I::Ecall {}, 0).unwrap();
    assert_eq!(s.halted(), Some(HaltCause::Ecall));
    // status: halted, cause ecall (2)
    assert_eq!(s.read_csr(CSR_STATUS), (2 << 1) | 1);
}

#[test]
fn vector_immediates_follow_the_tile_layout() {
    let mut s = State::new();
    let vli = |imm| Imm16::new(imm).unwrap();
    run(
        &mut s,
        &[
            I::VliRow { vd: mp(0), imm: vli(ONE) },
            I::VliCol { vd: m(4), imm: vli(ONE) },
        ],
    );
    // vli.row: the tile's first row, across both registers
    let row = tile(&s, 0);
    assert!(all(&row.narrow(0, 0, 1), 1.0) && all(&row.narrow(0, 1, 31), 0.0));
    // vli.col: m4's first column only; m5 (the right half of the pair) is untouched
    let col = s.tensors().read_bf16(4);
    assert!(all(&col.narrow(1, 0, 1), 1.0) && all(&col.narrow(1, 1, 15), 0.0));
    assert!(all(&s.tensors().read_bf16(5), 0.0));
}

#[test]
fn vector_arithmetic_and_reductions() {
    let mut s = State::new();
    let vli = |imm| Imm16::new(imm).unwrap();
    run(
        &mut s,
        &[
            I::VliAll { vd: mp(0), imm: vli(ONE) },
            I::VliAll { vd: mp(2), imm: vli(0x4000) }, // 2.0
            I::VaddBf16 { vd: mp(4), vs1: mp(0), vs2: mp(2) },
            I::VredsumRowBf16 { vd: mp(6), vs1: mp(0) },
            I::VredsumBf16 { vd: mp(8), vs1: mp(0) },
            I::VexpBf16 { vd: mp(10), vs1: mp(0) },
        ],
    );
    assert!(all(&tile(&s, 4), 3.0));
    // a row of the tile has 32 ones; a column of the pair in row order has 64
    assert!(all(&tile(&s, 6), 32.0));
    assert!(all(&tile(&s, 8), 64.0));
    // e rounded to BF16
    assert!(all(&tile(&s, 10), 2.71875));
}

#[test]
fn pack_unpack_round_trip() {
    let mut s = State::new();
    run(
        &mut s,
        &[
            I::VliAll { vd: mp(0), imm: Imm16::new(ONE).unwrap() },
            I::Seli { rd: e(1), imm: imm(127) }, // scale 2^0
            I::VpackBf16Fp8 { vd: m(4), vs2: mp(0), es1: e(1) },
            I::VunpackFp8Bf16 { vd: mp(6), vs2: m(4), es1: e(1) },
        ],
    );
    let bytes = Vec::<u8>::try_from(s.tensors().read(4).view_dtype(Kind::Uint8).flatten(0, -1));
    assert!(bytes.unwrap().iter().all(|&b| b == FP8_ONE));
    assert!(all(&tile(&s, 6), 1.0));
}

#[test]
fn transpose_and_matmul() {
    let mut s = State::new();
    // m0: bytes 0..=255 repeating; m1: FP8 identity; m2: FP8 ones
    let pattern: Vec<u8> = (0..1024).map(|i| i as u8).collect();
    let identity: Vec<u8> = (0..1024).map(|i| if i / 32 == i % 32 { FP8_ONE } else { 0 }).collect();
    s.write_vmem(0x0000, &pattern).unwrap();
    s.write_vmem(0x0400, &identity).unwrap();
    s.write_vmem(0x0800, &[FP8_ONE; 1024]).unwrap();
    let vload = |vd: i64, words: i64| I::Vload { vd: m(vd), imm: imm(words / 32), rs1: x(0) };
    run(
        &mut s,
        &[
            vload(0, 0),
            vload(1, 0x100),
            vload(2, 0x200),
            I::VtrposeXlu { vd: m(3), vs1: m(0) },
            I::Vstore { vd: m(3), imm: imm(0x300 / 32), rs1: x(0) },
            I::VmatpushWeightMxu0 { vd: w(0), vs1: m(1) },
            I::VmatmulMxu0 { vd: acc(0), vs1: m(2), vs2: w(0) },
            I::VmatmulAccMxu0 { vd: acc(0), vs1: m(2), vs2: w(0) },
            I::VmatpopBf16AccMxu0 { vd: mp(4), vs2: acc(0) },
        ],
    );
    // byte [r][c] of the transpose is byte [c][r] of the source
    let t = s.read_vmem(0xc00, 1024).unwrap();
    assert!((0..1024).all(|i| t[i] == pattern[(i % 32) * 32 + i / 32]));
    // ones @ identity, accumulated twice
    assert!(all(&tile(&s, 4), 2.0));
}

#[test]
fn dma_moves_bytes_between_dram_and_vmem() {
    let mut s = State::new();
    let data: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
    s.write_dram(0x8000_1000, &data).unwrap();
    run(
        &mut s,
        &[
            I::Lui { rd: x(2), imm: Imm20::new(0x80001).unwrap() }, // DRAM 0x8000_1000
            I::Addi { rd: x(1), rs1: x(0), imm: imm(0x200) },       // VMEM word 0x200: byte 0x800
            I::Addi { rd: x(3), rs1: x(0), imm: imm(64) },
            I::DmaConfig { rs1: x(0), ch: ch(0) },
            I::DmaLoad { rd: x(1), rs1: x(2), rs2: x(3), ch: ch(0) },
            I::Lui { rd: x(4), imm: Imm20::new(0x80002).unwrap() },
            I::DmaStore { rd: x(4), rs1: x(1), rs2: x(3), ch: ch(1) },
        ],
    );
    assert_eq!(s.read_vmem(0x800, 64).unwrap(), &data[..]);
    assert_eq!(s.read_dram(0x8000_2000, 64).unwrap(), &data[..]);
}

#[test]
fn dma_reaches_vmem_where_the_bus_maps_it() {
    // the SoC bus maps VMEM to [0x2000_0000, 0x2018_0000)
    let mut s = State::new();
    assert_eq!(s.bus_target(0x2000_0000, 0x18_0000), (Memory::Vmem, 0));
    assert_eq!(s.bus_target(0x2017_ffe0, 64), (Memory::Dram, 0x2017_ffe0));
    let data: Vec<u8> = (0..64).map(|i| (i * 5 + 1) as u8).collect();
    s.write_vmem(0x800, &data).unwrap();
    run(
        &mut s,
        &[
            I::Addi { rd: x(1), rs1: x(0), imm: imm(0x200) }, // VMEM word 0x200: byte 0x800
            I::Lui { rd: x(2), imm: Imm20::new(0x20001).unwrap() }, // bus 0x2000_1000
            I::Addi { rd: x(3), rs1: x(0), imm: imm(64) },
            I::Addi { rd: x(4), rs1: x(0), imm: imm(0x600) }, // VMEM word 0x600: byte 0x1800
            I::DmaStore { rd: x(2), rs1: x(1), rs2: x(3), ch: ch(0) },
            I::DmaLoad { rd: x(4), rs1: x(2), rs2: x(3), ch: ch(1) },
        ],
    );
    assert_eq!(s.read_vmem(0x1000, 64).unwrap(), &data[..]);
    assert_eq!(s.read_vmem(0x1800, 64).unwrap(), &data[..]);

    // VMEM's last line is on the bus; a range running past it is DRAM's, which isn't there
    run(
        &mut s,
        &[
            I::Lui { rd: x(5), imm: Imm20::new(0x20180).unwrap() },
            I::Addi { rd: x(5), rs1: x(5), imm: imm(-32) }, // bus 0x2017_ffe0
            I::Addi { rd: x(6), rs1: x(0), imm: imm(32) },
            I::DmaStore { rd: x(5), rs1: x(1), rs2: x(6), ch: ch(0) },
        ],
    );
    assert_eq!(s.read_vmem(0x17_ffe0, 32).unwrap(), &data[..32]);
    let store = I::DmaStore { rd: x(5), rs1: x(1), rs2: x(3), ch: ch(0) };
    assert_eq!(s.exec(&store, 0), Err(Fault::Dram { address: 0x2017_ffe0, len: 64 }));
    // DMA's high address word moves the same low word off the window
    run(
        &mut s,
        &[I::Addi { rd: x(7), rs1: x(0), imm: imm(1) }, I::DmaConfig { rs1: x(7), ch: ch(0) }],
    );
    let load = I::DmaLoad { rd: x(4), rs1: x(2), rs2: x(3), ch: ch(0) };
    assert_eq!(s.exec(&load, 0), Err(Fault::Dram { address: 0x1_2000_1000, len: 64 }));
    // without the mapping, it's all DRAM
    let s = State::new().with_vmem_bus_base(None);
    assert_eq!(s.bus_target(0x2000_1000, 64), (Memory::Dram, 0x2000_1000));
}

#[test]
fn dma_through_the_bus_shares_vmems_bus_port() {
    // x1, x4, x8: VMEM word addresses (bytes 0x800, 0x4000, 0x4_1000); x2, x5, x7: bus addresses
    // (VMEM bytes 0x1000, 0x3000, 0x4_0000); x3: 1 KiB, which is 32 beats
    let regs = [
        (1, 0x200),
        (2, 0x2000_1000),
        (3, 1024),
        (4, 0x1000),
        (5, 0x2000_3000),
        (6, 0x400),
        (7, 0x2004_0000),
        (8, 0x1_0400),
    ];
    let run = |interlocks, program: &[I]| {
        let mut state = loaded(program);
        for (r, value) in regs {
            state.write_xrf(r, value);
        }
        let cfg = CoreConfig { interlocks, ..CoreConfig::default(32) };
        let mut core = Core::new(cfg, state);
        let run = core.run().into_result();
        run.map(|run| run.issued.iter().map(|i| i.at).collect::<Vec<_>>())
    };
    let load = |vmem, bus, c| I::DmaLoad { rd: x(vmem), rs1: x(bus), rs2: x(3), ch: ch(c) };
    let wait = |c| I::DmaWait { ch: ch(c) };
    // 32 beats at 2 cycles each, then a 10-cycle round trip: channel 0 is busy over 2..=75
    assert_eq!(run(Interlocks::NONE, &[load(1, 2, 0), wait(0)]).unwrap(), [1, 76]);
    // the channels take turns at the one port: channel 1's beats wait for channel 0's
    let both = [load(1, 2, 0), load(4, 5, 1), wait(1)];
    assert_eq!(run(Interlocks::NONE, &both).unwrap(), [1, 2, 140]);
    // what comes over the bus claims no bank: a transfer reading bank 1 runs alongside a vload of
    // it
    let vload = |r| I::Vload { vd: m(0), imm: imm(0), rs1: x(r) };
    assert_eq!(run(Interlocks::NONE, &[vload(8), load(1, 7, 0)]).unwrap(), [1, 2]);
    // so a copy within one bank is legal; reading what it writes waits for its last write, at
    // 75, and a vload reads a cycle after it issues
    let store = I::DmaStore { rd: x(2), rs1: x(1), rs2: x(3), ch: ch(0) };
    let err = run(Interlocks::NONE, &[store, vload(6)]).unwrap_err();
    assert!(matches!(err, ScheduleError::Hazards { id: 1, .. }), "{err}");
    assert_eq!(run(Interlocks::ALL, &[store, vload(6)]).unwrap(), [1, 75]);
}

#[test]
fn functional_state_drives_the_timing_core() {
    // a VMEM round trip: the timing core reads x1 and x3 from the state to place the accesses
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(0x200) }, // VMEM word 0x200
        I::VliAll { vd: mp(0), imm: Imm16::new(ONE).unwrap() },
        I::Vstore { vd: m(0), imm: imm(0), rs1: x(1) },
        I::Slli { rd: x(3), rs1: x(1), imm: UImm5::new(2).unwrap() }, // as a byte address
        I::Lw { rd: x(4), imm: imm(0), rs1: x(3) },
    ];
    let cfg = CoreConfig { interlocks: Interlocks::ALL, ..CoreConfig::default(32) };
    let mut core = Core::new(cfg, loaded(&program));
    core.run().into_result().unwrap();
    assert_eq!(core.state().read_xrf(4), 0x3f80_3f80);

    // a counted loop: real branch outcomes steer fetch
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(3) },
        I::Addi { rd: x(1), rs1: x(1), imm: imm(-1) },
        I::Bne { rs1: x(1), rs2: x(0), imm: BImm::new(-2).unwrap() }, // back to pc 1
        I::Addi { rd: x(0), rs1: x(0), imm: imm(0) },                 // delay slot
        I::Ecall {},
    ];
    let mut core = Core::new(CoreConfig::default(32), loaded(&program));
    let run = core.run().into_result().unwrap();
    let pcs: Vec<u32> = run.issued.iter().map(|i| i.pc).collect();
    assert_eq!(pcs, [0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4]);
    assert_eq!(core.state().read_xrf(1), 0);
    assert_eq!(core.state().halted(), Some(HaltCause::Ecall));
}

#[test]
fn illegal_instructions_halt() {
    // past the end of a program, IMEM reads zero, which isn't an instruction
    let program = [I::Addi { rd: x(1), rs1: x(0), imm: imm(5) }];
    let mut core = Core::new(CoreConfig::default(32), loaded(&program));
    let run = core.run();
    assert_eq!((run.issued.len(), run.stop), (1, Stop::Halt(HaltCause::Illegal)));
    let state = core.state();
    assert_eq!((state.read_xrf(1), state.read_pc()), (5, 1));
    assert_eq!((state.read_csr(CSR_STATUS), state.read_csr(CSR_ILLEGAL_PC)), (0b11, 1));
    // a program has to fit in IMEM
    let fault = State::new().write_imem(0x1_fffc, &[0; 8]).unwrap_err();
    assert_eq!(fault.to_string(), "imem [0x1fffc..0x20004) runs past the end of IMEM");
}

#[test]
fn faults_instead_of_panics() {
    let mut s = State::new();
    // a scalar address inside the address bits but past the end of the 1.5 MiB VMEM
    run(&mut s, &[I::Lui { rd: x(1), imm: Imm20::new(0x190).unwrap() }]);
    let lw = I::Lw { rd: x(2), imm: imm(0), rs1: x(1) };
    assert_eq!(s.exec(&lw, 0), Err(Fault::Vmem { start: 0x19_0000, len: 4 }));
    // DRAM below its window
    run(&mut s, &[I::Addi { rd: x(3), rs1: x(0), imm: imm(64) }]);
    let dma = I::DmaLoad { rd: x(0), rs1: x(0), rs2: x(3), ch: ch(0) };
    let fault = s.exec(&dma, 0).unwrap_err();
    assert_eq!(fault, Fault::Dram { address: 0, len: 64 });
    assert_eq!(fault.to_string(), "dram [0x0..0x40) is outside the DRAM window");
}

#[test]
fn the_core_reports_faults() {
    // the timing model accepts this transfer; only the functional model knows DRAM's window
    let program = [
        I::Addi { rd: x(3), rs1: x(0), imm: imm(64) },
        I::DmaLoad { rd: x(0), rs1: x(0), rs2: x(3), ch: ch(0) },
    ];
    let mut core = Core::new(CoreConfig::default(32), loaded(&program));
    let err = core.run().into_result().unwrap_err();
    assert!(matches!(err, ScheduleError::Fault { id: 1, fault: Fault::Dram { .. }, .. }), "{err}");
    assert_eq!(
        err.to_string(),
        "#1 dma.load x0, x0, x3, ch0: dram [0x0..0x40) is outside the DRAM window"
    );
}

#[test]
fn dram_is_paged() {
    // a 64 GiB window costs only the pages written
    let mut s = ArchState::<32, 0x2_0000, 0x18_0000, 0x10_0000_0000>::new();
    let data: Vec<u8> = (0..6000).map(|i| i as u8).collect();
    // at 4 GiB, where the workloads keep their data, and across two page boundaries
    s.write_dram(0x1_0000_0f00, &data).unwrap();
    assert_eq!(s.read_dram(0x1_0000_0f00, 6000).unwrap(), data);
    assert_eq!(s.read_dram(0x1_0000_0f80, 4).unwrap(), &data[0x80..0x84]);
    // never written
    assert_eq!(s.read_dram(0x2_0000_0000, 16).unwrap(), [0; 16]);
    // the window's last byte, and one past it
    assert!(s.read_dram(0x10_8000_0000 - 1, 1).is_ok());
    assert!(s.read_dram(0x10_8000_0000 - 1, 2).is_err());
}
