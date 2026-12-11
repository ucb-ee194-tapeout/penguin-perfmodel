// Core tests: straight-line programs, statically scheduled and with interlocks.
use npu_model_rs::hardware::core::{
    Core, CoreConfig, Interlocks, Run, ScheduleError, Stop,
};
use npu_model_rs::hardware::exu::{FunctionalModel, Loc, Resource};
use npu_model_rs::hardware::dma::DmaConfig;
use npu_model_rs::hardware::dram::{Dram, DramTiming};
use npu_model_rs::hardware::fetch::FetchConfig;
use npu_model_rs::isa::arch_state::{Fault, HaltCause};
use npu_model_rs::hardware::scoreboard::{Dep, Hazard};
use npu_model_rs::isa::{BImm, Imm12, Instruction as I, JImm, Mxu, XReg, acc, ch, e, m, mp, w, x};

// Stands in for the functional model: a program, fixed register values, a script of taken
// branches as (pc, target) pairs, each used once, and a record of what it was asked to execute
#[derive(Clone, Default)]
struct Fixed {
    program: Vec<I>,
    x: [u32; 32],
    pc: u32,
    jumps: Vec<(u32, u32)>,
    executed: Vec<I>,
}

impl Fixed {
    fn with(regs: &[(u8, u32)]) -> Self {
        let mut fixed = Self::default();
        for &(i, value) in regs {
            fixed.x[usize::from(i)] = value;
        }
        fixed
    }
}

impl FunctionalModel for Fixed {
    fn xreg(&self, r: XReg) -> u32 {
        self.x[usize::from(r.idx())]
    }

    fn dma_base(&self) -> u32 {
        0
    }

    fn pc(&self) -> u32 {
        self.pc
    }

    // past the end of the program is illegal, as zeroed IMEM is
    fn fetch(&mut self) -> Option<I> {
        self.program.get(self.pc as usize).copied()
    }

    fn execute(&mut self, insn: &I, pc: u32) -> Result<Option<u32>, Fault> {
        self.executed.push(*insn);
        let taken = self.jumps.iter().position(|&(from, _)| from == pc);
        Ok(taken.map(|taken| self.jumps.remove(taken).1))
    }

    fn set_pc(&mut self, pc: u32) {
        self.pc = pc;
    }
}

// "program" in the stub's instruction memory, from word 0
trait Load {
    fn load(&mut self, program: &[I]) -> &mut Self;
}

impl Load for Core<Fixed> {
    fn load(&mut self, program: &[I]) -> &mut Self {
        self.state_mut().program = program.to_vec();
        self
    }
}

fn core_with(interlocks: Interlocks, state: Fixed) -> Core<Fixed> {
    Core::new(CoreConfig { interlocks, ..CoreConfig::default(32) }, state)
}

fn core(interlocks: Interlocks) -> Core<Fixed> {
    core_with(interlocks, Fixed::default())
}

fn imm(v: i64) -> Imm12 {
    Imm12::new(v).unwrap()
}

fn delay(n: u64) -> I {
    I::Delay { imm: imm(n as i64) }
}

// the cycle each instruction issued
fn issue_cycles(run: &Run) -> Vec<u64> {
    run.issued.iter().map(|i| i.at).collect()
}

// The same program for a statically scheduled machine: a delay wherever the interlocked run
// stalled. `delay n` issues in the first stalled cycle and holds the next instruction n more.
fn padded(run: &Run) -> Vec<I> {
    let mut program = Vec::new();
    for i in &run.issued {
        if i.at > i.wanted {
            program.push(delay(i.at - i.wanted - 1));
        }
        program.push(i.insn);
    }
    program
}

// load weights, multiply, and pop the result, with `pad` cycles of delay before the pop
fn mxu0_tile(pad: Option<u64>) -> Vec<I> {
    let mut program = vec![
        I::Seli { rd: e(1), imm: imm(0) },
        I::VmatpushWeightMxu0 { vd: w(0), vs1: m(0) },
        I::VmatmulMxu0 { vd: acc(0), vs1: m(2), vs2: w(0) },
    ];
    program.extend(pad.map(delay));
    program.push(I::VmatpopFp8AccMxu0 { vd: m(4), vs2: acc(0), es1: e(1) });
    program
}

#[test]
fn static_tile_runs_when_padded() {
    let run = core(Interlocks::NONE).load(&mxu0_tile(Some(62))).run().into_result().unwrap();
    // word 0 is fetched at cycle 0 and issues at 1. The matmul chains a cycle behind the weight
    // push; its accumulator rows land from 66, so the delay holds the pop until 67
    assert_eq!(issue_cycles(&run), [1, 2, 3, 4, 67]);
    // the pop writes m4 over 68..=99
    assert_eq!(run.cycles, 100);
}

#[test]
fn static_tile_one_cycle_short_is_an_error() {
    let err = core(Interlocks::NONE).load(&mxu0_tile(Some(61))).run().into_result().unwrap_err();
    assert_eq!(
        err.to_string(),
        "#4 vmatpop.fp8.acc.mxu0 m4, acc0, e1 at cycle 66: \
         RAW on mxu0.acc0 row 0 against #2: touched at 66, busy through 66 (issue >= 67)"
    );
}

#[test]
fn interlocks_stall_where_static_code_delays() {
    let stalled = core(Interlocks::ALL).load(&mxu0_tile(None)).run().into_result().unwrap();
    let pop = stalled.issued[3];
    assert_eq!((pop.wanted, pop.at), (4, 67));
    // turning the stall into a delay gives the hand-padded program back
    assert_eq!(padded(&stalled), mxu0_tile(Some(62)));
}

// vrecip reads vexp's result while it's still being written
fn vpu_chain(pad: Option<u64>) -> Vec<I> {
    let mut program = vec![I::VexpBf16 { vd: mp(0), vs1: mp(2) }];
    program.extend(pad.map(delay));
    program.push(I::VrecipBf16 { vd: mp(4), vs1: mp(0) });
    program
}

#[test]
fn vpu_chaining() {
    // vexp writes m0 row r at 3 + r, so vrecip can read it at 4 + r. It runs on slot 1, since
    // slot 0's read port is still streaming vexp's source
    let run = core(Interlocks::NONE).load(&vpu_chain(Some(1))).run().into_result().unwrap();
    assert_eq!(issue_cycles(&run), [1, 2, 4]);
    assert_eq!(run.issued[2].plan, 1);
    // back to back, vrecip reads the first row of each register before it's written
    let err = core(Interlocks::NONE).load(&vpu_chain(None)).run().into_result().unwrap_err();
    let ScheduleError::Hazards { id: 1, at: 2, hazards, .. } = err else { panic!("{err}") };
    assert_eq!(hazards.len(), 2);
    assert!(hazards.iter().all(|h| matches!(h, Hazard::Data { dep: Dep::Raw, clear_from: 4, .. })));
}

#[test]
fn data_interlocks_with_unchecked_hardware() {
    let data_only = Interlocks { data: true, structural: false };
    // the RAW stalls
    let run = core(data_only).load(&vpu_chain(None)).run().into_result().unwrap();
    assert_eq!(issue_cycles(&run), [1, 4]);
    // but nothing checks the weight buffer's one write port
    let pushes = [
        I::VmatpushWeightMxu0 { vd: w(0), vs1: m(4) },
        I::VmatpushWeightMxu0 { vd: w(1), vs1: m(6) },
    ];
    let err = core(data_only).load(&pushes).run().into_result().unwrap_err();
    let ScheduleError::Hazards { id: 1, at: 2, hazards, .. } = err else { panic!("{err}") };
    let write_port = Resource::WeightWrite(Mxu::Mxu0);
    let on_port = |h: &Hazard| matches!(h, Hazard::Structural { res, .. } if *res == write_port);
    assert!(hazards.iter().any(on_port));
    // fully interlocked, the second push waits for it
    let run = core(Interlocks::ALL).load(&pushes).run().into_result().unwrap();
    assert_eq!(issue_cycles(&run), [1, 33]);
}

#[test]
fn scalar_ops_issue_back_to_back() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        I::Add { rd: x(2), rs1: x(1), rs2: x(1) },
        I::Addi { rd: x(1), rs1: x(2), imm: imm(-1) },
        I::Seli { rd: e(1), imm: imm(3) },
        I::VpackBf16Fp8 { vd: m(0), vs2: mp(2), es1: e(1) },
    ];
    let run = core(Interlocks::NONE).load(&program).run().into_result().unwrap();
    assert_eq!(issue_cycles(&run), [1, 2, 3, 4, 5]);
}

#[test]
fn delay_holds_issue() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        delay(4),
        I::Addi { rd: x(2), rs1: x(0), imm: imm(6) },
    ];
    let run = core(Interlocks::NONE).load(&program).run().into_result().unwrap();
    // the delay issues at 2 and holds the next instruction 4 more cycles
    assert_eq!(issue_cycles(&run), [1, 2, 7]);
}

#[test]
fn fetch_latency_is_paid_once() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        I::Addi { rd: x(2), rs1: x(1), imm: imm(6) },
        I::Addi { rd: x(3), rs1: x(2), imm: imm(7) },
    ];
    let with_fetch = |fetch| CoreConfig { fetch, ..CoreConfig::default(32) };
    let slow = with_fetch(FetchConfig { latency: 3 });
    let run = Core::new(slow, Fixed::default()).load(&program).run().into_result().unwrap();
    // the front end fills once, then keeps pace with issue
    assert_eq!(issue_cycles(&run), [3, 4, 5]);
    assert_eq!(run.issued.iter().map(|i| i.pc).collect::<Vec<_>>(), [0, 1, 2]);
}

#[test]
fn ecall_halts_without_waiting_out_a_delay() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        delay(10),
        I::Ecall {},
        I::Addi { rd: x(2), rs1: x(0), imm: imm(6) },
    ];
    let run = core(Interlocks::NONE).load(&program).run().into_result().unwrap();
    // the ecall reaches issue the cycle after the delay and halts there; nothing after it runs
    assert_eq!(issue_cycles(&run), [1, 2, 3]);
}

#[test]
fn illegal_operands() {
    // m2 and m34 share bank 2: no stall lets vadd read both in the same cycle
    let vadd = I::VaddBf16 { vd: mp(0), vs1: mp(2), vs2: mp(34) };
    let err = core(Interlocks::ALL).load(&[vadd]).run().into_result().unwrap_err();
    assert!(matches!(err, ScheduleError::IllegalOperands { id: 0, .. }), "{err}");
}

// Two MXU0 tiles double-buffered across both weight slots, the first result unpacked and
// exponentiated by the VPU as it's popped
fn two_tiles() -> Vec<I> {
    vec![
        I::Seli { rd: e(1), imm: imm(0) },
        I::VmatpushWeightMxu0 { vd: w(0), vs1: m(0) },
        I::VmatmulMxu0 { vd: acc(0), vs1: m(2), vs2: w(0) },
        I::VmatpushWeightMxu0 { vd: w(1), vs1: m(6) },
        I::VmatmulMxu0 { vd: acc(1), vs1: m(8), vs2: w(1) },
        I::VmatpopFp8AccMxu0 { vd: m(10), vs2: acc(0), es1: e(1) },
        I::VunpackFp8Bf16 { vd: mp(12), vs2: m(10), es1: e(1) },
        I::VexpBf16 { vd: mp(14), vs1: mp(12) },
        I::VmatpopFp8AccMxu0 { vd: m(11), vs2: acc(1), es1: e(1) },
    ]
}

#[test]
fn interlocked_schedule_pads_into_a_valid_static_one() {
    let program = two_tiles();
    let stalled = core(Interlocks::ALL).load(&program).run().into_result().unwrap();
    for i in &stalled.issued {
        println!("{:>4} -> {:>4}  done {:>4}  {}", i.wanted, i.at, i.done, i.insn);
    }
    // unpadded, a static machine rejects it
    assert!(core(Interlocks::NONE).load(&program).run().into_result().is_err());
    // padded with the stalls as delays, it runs in exactly the same cycles
    let fixed = core(Interlocks::NONE).load(&padded(&stalled)).run().into_result().unwrap();
    let real = |run: &Run| -> Vec<u64> {
        run.issued.iter().filter(|i| !matches!(i.insn, I::Delay { .. })).map(|i| i.at).collect()
    };
    assert_eq!(real(&fixed), issue_cycles(&stalled));
    assert_eq!(fixed.cycles, stalled.cycles);
}

// word addresses: x1 and x2 each name a register's worth of VMEM in bank 0, x3 one in bank 1
fn vmem_regs() -> Fixed {
    Fixed::with(&[(1, 0x800), (2, 0xc00), (3, 0x10000)])
}

#[test]
fn vmem_ranges_conflict_where_they_overlap() {
    let store = I::Vstore { vd: m(0), imm: imm(0), rs1: x(1) };
    let load = |rs1| I::Vload { vd: m(2), imm: imm(0), rs1: x(rs1) };
    let run =
        |program: &[I]| core_with(Interlocks::NONE, vmem_regs()).load(program).run().into_result();
    // loading the lines just stored: they're ready a row at a time, but bank 0 is single-ported
    let err = run(&[store, load(1)]).unwrap_err();
    let ScheduleError::Hazards { id: 1, hazards, .. } = err else { panic!("{err}") };
    let raw = |h: &Hazard| matches!(h, Hazard::Data { dep: Dep::Raw, loc: Loc::Mem { .. }, .. });
    let bank0 = |h: &Hazard| matches!(h, Hazard::Structural { res: Resource::VmemBank(0), .. });
    assert!(hazards.iter().any(raw) && hazards.iter().any(bank0), "{hazards:?}");
    // other lines in the same bank don't overlap the data, but still wait for the bank
    let err = run(&[store, load(2)]).unwrap_err();
    let ScheduleError::Hazards { id: 1, hazards, .. } = err else { panic!("{err}") };
    assert!(hazards.iter().all(bank0), "{hazards:?}");
    // a different bank runs alongside
    assert_eq!(issue_cycles(&run(&[store, load(3)]).unwrap()), [1, 2]);
}

#[test]
fn scalar_load_use() {
    let lw = I::Lw { rd: x(4), imm: imm(0), rs1: x(1) };
    let add = I::Add { rd: x(5), rs1: x(4), rs2: x(4) };
    let run =
        |program: &[I]| core_with(Interlocks::NONE, vmem_regs()).load(program).run().into_result();
    // the load writes x4 back at T+3, and a read in that cycle still sees the old value
    let err = run(&[lw, add]).unwrap_err();
    assert!(matches!(err, ScheduleError::Hazards { id: 1, at: 2, .. }), "{err}");
    assert_eq!(issue_cycles(&run(&[lw, delay(2), add]).unwrap()), [1, 2, 5]);
}

#[test]
fn addresses_the_lsu_rejects() {
    let state = Fixed::with(&[(1, 8), (2, 0x60000), (3, 0x17_fffc)]);
    let error = |insn| {
        core_with(Interlocks::NONE, state.clone()).load(&[insn]).run().into_result().unwrap_err()
    };
    let vload = |rs1| I::Vload { vd: m(0), imm: imm(0), rs1: x(rs1) };
    // a base of word 8 is line 1, not a register boundary
    assert_eq!(
        error(vload(1)).to_string(),
        "#0 vload m0, 0(x1): vmem address 0x20 isn't aligned to a register"
    );
    // word 0x60000 is byte 0x180000, the end of the six 256 KiB banks
    assert_eq!(
        error(vload(2)).to_string(),
        "#0 vload m0, 0(x2): vmem address 0x180000 runs past the end of VMEM"
    );
    // scalar addresses are bytes: the last word is fine, the one after isn't
    let lw = |offset| I::Lw { rd: x(4), imm: imm(offset), rs1: x(3) };
    assert!(core_with(Interlocks::NONE, state.clone()).load(&[lw(0)]).run().into_result().is_ok());
    assert_eq!(
        error(lw(4)).to_string(),
        "#0 lw x4, 4(x3): vmem address 0x180000 is past the end of VMEM"
    );
}

#[test]
fn functional_model_runs_at_issue() {
    let program = mxu0_tile(Some(62));
    let mut core = core(Interlocks::NONE);
    core.load(&program).run().into_result().unwrap();
    assert_eq!(core.state().executed, program);
}

// VMEM word addresses x1 and x6, DRAM addresses x2 and x7, a 1 KiB size in x3; x4 (a size) and x5
// (a DRAM address) are bad
fn dma_regs() -> Fixed {
    let (vmem, dram) = ([(1, 0x800), (6, 0xc00)], [(2, 0x1000), (7, 0x2000)]);
    Fixed::with(&[vmem[0], dram[0], (3, 1024), (4, 33), (5, 0x1010), vmem[1], dram[1]])
}

fn dma_load(vmem: i64, dram: i64, size: i64, c: i64) -> I {
    I::DmaLoad { rd: x(vmem), rs1: x(dram), rs2: x(size), ch: ch(c) }
}

// DRAM timing without the random part: a 1 KiB transfer takes 46 + 31 * 23 = 759 cycles
fn steady_dram(interlocks: Interlocks) -> Core<Fixed> {
    let dram = DramTiming { jitter: 0, ..DramTiming::default() };
    let dma = DmaConfig { dram: Dram::Random(dram), ..DmaConfig::default() };
    Core::new(CoreConfig { interlocks, dma, ..CoreConfig::default(32) }, dma_regs())
}

#[test]
fn dma_wait_holds_issue_until_the_channel_is_free() {
    let wait = I::DmaWait { ch: ch(0) };
    let vload = I::Vload { vd: m(0), imm: imm(0), rs1: x(1) };
    // the transfer holds channel 0 over 2..=760, so the wait issues at 761 even on a static machine
    let run = steady_dram(Interlocks::NONE)
        .load(&[dma_load(1, 2, 3, 0), wait, vload]).run()
        .into_result()
        .unwrap();
    assert_eq!(issue_cycles(&run), [1, 761, 762]);
    assert_eq!(run.issued[1].wanted, 2);
    // without the wait, the vload reads lines the DMA may not have written
    let err = steady_dram(Interlocks::NONE)
        .load(&[dma_load(1, 2, 3, 0), vload]).run()
        .into_result()
        .unwrap_err();
    let ScheduleError::Hazards { id: 1, hazards, .. } = err else { panic!("{err}") };
    let raw = |h: &Hazard| matches!(h, Hazard::Data { dep: Dep::Raw, clear_from: 760, .. });
    assert!(matches!(hazards[..], [ref h] if raw(h)), "{hazards:?}");
    // a second transfer on a busy channel is illegal; on another channel it runs alongside
    let err = steady_dram(Interlocks::NONE)
        .load(&[dma_load(1, 2, 3, 0), dma_load(6, 7, 3, 0)]).run()
        .into_result();
    let busy = |h: &Hazard| matches!(h, Hazard::Structural { res: Resource::DmaChannel(0), .. });
    let Err(ScheduleError::Hazards { hazards, .. }) = err else { panic!("{err:?}") };
    assert!(hazards.iter().any(busy), "{hazards:?}");
    let run = steady_dram(Interlocks::NONE)
        .load(&[dma_load(1, 2, 3, 0), dma_load(6, 7, 3, 1)]).run()
        .into_result();
    assert_eq!(issue_cycles(&run.unwrap()), [1, 2]);
}

#[test]
fn random_dram_timing_is_reproducible() {
    let program = [dma_load(1, 2, 3, 0), I::DmaWait { ch: ch(0) }];
    let wait_at = |seed| {
        let dram = DramTiming { seed, ..DramTiming::default() };
        let dma = DmaConfig { dram: Dram::Random(dram), ..DmaConfig::default() };
        let cfg = CoreConfig { dma, ..CoreConfig::default(32) };
        let mut core = Core::new(cfg, dma_regs());
        let first = core.load(&program).run().into_result().unwrap().issued[1].at;
        // running it again, from the top, restarts the draws
        core.state_mut().set_pc(0);
        assert_eq!(core.run().into_result().unwrap().issued[1].at, first);
        first
    };
    // up to 130 cycles of refresh on top of the steady 759
    let waits: Vec<u64> = (1..=8).map(wait_at).collect();
    assert!(waits.iter().all(|&at| (761..=761 + 130).contains(&at)), "{waits:?}");
    assert!(waits.iter().any(|&at| at != waits[0]), "{waits:?}");
}

#[test]
fn transfers_the_dma_rejects() {
    let error = |insn| {
        let run = steady_dram(Interlocks::NONE).load(&[insn]).run().into_result();
        run.unwrap_err().to_string()
    };
    assert_eq!(
        error(dma_load(1, 2, 4, 0)),
        "#0 dma.load x1, x2, x4, ch0: a transfer of 33 bytes isn't a whole number of beats"
    );
    assert_eq!(
        error(dma_load(1, 5, 3, 0)),
        "#0 dma.load x1, x5, x3, ch0: dram address 0x1010 isn't aligned to a beat"
    );
}

fn addi(rd: i64) -> I {
    I::Addi { rd: x(rd), rs1: x(0), imm: imm(rd) }
}

// the scripted stub decides where branches go; their immediates don't matter here
fn jal() -> I {
    I::Jal { rd: x(0), imm: JImm::new(0).unwrap() }
}

fn beq() -> I {
    I::Beq { rs1: x(1), rs2: x(2), imm: BImm::new(0).unwrap() }
}

fn scripted(jumps: &[(u32, u32)]) -> Core<Fixed> {
    core_with(Interlocks::NONE, Fixed { jumps: jumps.to_vec(), ..Fixed::default() })
}

fn pcs(run: &Run) -> Vec<u32> {
    run.issued.iter().map(|i| i.pc).collect()
}

#[test]
fn taken_branch_runs_its_delay_slot_then_the_target() {
    let program = [addi(1), jal(), addi(2), addi(3), addi(4)];
    let run = scripted(&[(1, 4)]).load(&program).run().into_result().unwrap();
    // the delay slot (2) runs, 3 is skipped, and the target issues right behind the slot
    assert_eq!(pcs(&run), [0, 1, 2, 4]);
    assert_eq!(issue_cycles(&run), [1, 2, 3, 4]);
    assert_eq!(run.issued[1].target, Some(4));
}

#[test]
fn loops_run_until_the_branch_falls_through() {
    // pc 1 branches back to 0 twice, then falls through to the ecall
    let program = [addi(1), beq(), addi(2), I::Ecall {}, addi(3)];
    let run = scripted(&[(1, 0), (1, 0)]).load(&program).run().into_result().unwrap();
    assert_eq!(pcs(&run), [0, 1, 2, 0, 1, 2, 0, 1, 2, 3]);
    assert_eq!(issue_cycles(&run), (1..=10).collect::<Vec<_>>());
}

#[test]
fn control_flow_in_a_delay_slot_is_illegal() {
    let program = [jal(), beq(), addi(2), addi(3)];
    let err = scripted(&[(0, 3)]).load(&program).run().into_result().unwrap_err();
    assert_eq!(err.to_string(), "#1 beq x1, x2, 0: control flow in a delay slot");
    // after a branch that isn't taken, the next instruction isn't a delay slot
    assert!(scripted(&[]).load(&[beq(), beq(), addi(2)]).run().into_result().is_ok());
}

#[test]
fn a_redirect_refills_a_slower_fetch() {
    let fetch = FetchConfig { latency: 3 };
    let cfg = CoreConfig { fetch, ..CoreConfig::default(32) };
    let state = Fixed { jumps: vec![(0, 3)], ..Fixed::default() };
    let program = [jal(), addi(1), addi(2), addi(3)];
    let run = Core::new(cfg, state).load(&program).run().into_result().unwrap();
    // the jump issues at 3 and its slot at 4; the target's fetch starts at 4 and takes 3 cycles
    assert_eq!(issue_cycles(&run), [3, 4, 7]);
}

#[test]
fn runs_start_at_the_architectural_pc_and_keep_it_current() {
    let mut core = core(Interlocks::NONE);
    core.state_mut().set_pc(2);
    let run = core.load(&[addi(1), addi(2), addi(3), I::Ecall {}]).run().into_result().unwrap();
    assert_eq!((pcs(&run), run.stop), (vec![2, 3], Stop::Halt(HaltCause::Ecall)));
    assert_eq!(core.state().pc, 4);
    // a taken branch's target is the PC once its delay slot has issued; past the end of the
    // program, the PC is left on the illegal word that halted the core
    let mut core = scripted(&[(0, 3)]);
    let run = core.load(&[jal(), addi(1), addi(2), addi(3)]).run().into_result().unwrap();
    assert_eq!((pcs(&run), run.stop), (vec![0, 1, 3], Stop::Halt(HaltCause::Illegal)));
    assert_eq!(core.state().pc, 4);
}

#[test]
fn a_run_says_why_it_stopped() {
    let cfg = CoreConfig { max_cycles: Some(5), ..CoreConfig::default(32) };
    let run = Core::new(cfg, Fixed::default()).load(&[addi(1), delay(10), addi(2)]).run();
    assert_eq!((pcs(&run), run.stop), (vec![0, 1], Stop::MaxCycles));
    // an illegal word halts as it reaches issue, without waiting out a delay: past the end of
    // this program that's cycle 3, so it halts only if max_cycles comes later
    let stop = |max| {
        let cfg = CoreConfig { max_cycles: Some(max), ..CoreConfig::default(32) };
        Core::new(cfg, Fixed::default()).load(&[addi(1), delay(10)]).run().stop
    };
    assert_eq!((stop(3), stop(4)), (Stop::MaxCycles, Stop::Halt(HaltCause::Illegal)));
    // an error ends the run with everything that issued before it
    let run = core(Interlocks::NONE).load(&mxu0_tile(Some(61))).run();
    let Stop::Error(ScheduleError::Hazards { id, .. }) = run.stop else { panic!("{:?}", run.stop) };
    assert_eq!(run.issued.len(), id as usize);
}
