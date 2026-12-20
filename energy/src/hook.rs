use std::cell::RefCell;
use std::fs::File;
use std::io::Write;
use std::rc::Rc;

use npu_model_rs::configs::{HardwareConfig, Selected};
use npu_model_rs::hardware::core::IssueHook;
use npu_model_rs::hardware::exu::{Loc, Plan};
use npu_model_rs::hardware::scoreboard::InsnId;
use npu_model_rs::isa::{Exu, Instruction, RegFile};
use tch::{Kind, Tensor};

use crate::events::{self, ByUnit, Geometry, MatmulHistory, Operand, flip_statistics, mxu_index};
use crate::fit::Fit;
use crate::lane::lane_toggles;
use crate::primitives::{Activity, BottomUp};

pub type State = <Selected as HardwareConfig>::State;
const WIDTH: usize = State::WIDTH;

#[derive(Clone, Debug)]
pub struct Record {
    pub id: InsnId,
    pub pc: u32,
    pub at: u64,
    pub mnemonic: &'static str,
    pub top_down: ByUnit,
    pub primitives: Vec<f64>,
    pub inputs: Option<[f64; 4]>,
    pub outputs: Option<[f64; 4]>,
    pub lane_toggles: Option<f64>,
}

pub struct EnergyHook {
    fit: Fit,
    bottom_up: BottomUp,
    geometry: Geometry,
    history: MatmulHistory,
    last_lane_row: Option<Vec<u64>>,
    pending: Option<Record>,
    records: Rc<RefCell<Vec<Record>>>,
    operand_dumps: Vec<(String, File)>,
    mxu1_dump: Option<File>,
}

fn bytes(tensor: Tensor) -> Vec<u8> {
    Vec::<u8>::try_from(tensor.contiguous().view_dtype(Kind::Uint8).flatten(0, -1)).expect("tensor bytes")
}

fn register(state: &State, r: u8) -> Vec<u8> {
    bytes(state.tensors().read(usize::from(r)))
}

fn statistics(state: &State, operand: &Operand) -> [f64; 4] {
    let registers = |regs: &[u8]| regs.iter().map(|&r| register(state, r)).collect::<Vec<_>>();
    match operand {
        Operand::Fp8(regs) => flip_statistics(&registers(regs), WIDTH, false),
        Operand::Bf16(regs) => flip_statistics(&registers(regs), WIDTH, true),
        Operand::Acc(mxu, idx) => {
            let tile = bytes(state.read_acc(mxu_index(*mxu), usize::from(*idx)));
            flip_statistics(&[tile], WIDTH, true)
        }
    }
}

fn mxu1_operands(state: &State, insn: &Instruction) -> Option<[Vec<u8>; 3]> {
    let (vd, vs1, vs2, accumulate) = match *insn {
        Instruction::VmatmulMxu1 { vd, vs1, vs2 } => (vd, vs1, vs2, false),
        Instruction::VmatmulAccMxu1 { vd, vs1, vs2 } => (vd, vs1, vs2, true),
        _ => return None,
    };
    let activations = register(state, vs1.idx());
    let weights = bytes(state.read_weights(1, usize::from(vs2.idx())));
    let partial = if accumulate { bytes(state.read_acc(1, usize::from(vd.idx()))) } else { vec![0; 2 * WIDTH * WIDTH] };
    Some([activations, weights, partial])
}

fn written(state: &State, insn: &Instruction, plan: &Plan) -> Option<[f64; 4]> {
    let spec = insn.spec();
    if spec.exu == Exu::Vector {
        let mut regs: Vec<u8> = plan.accesses.iter()
            .filter_map(|a| match a.loc {
                Loc::Reg(r) if a.write && r.file == RegFile::Mrf => Some(r.idx),
                _ => None,
            })
            .collect();
        regs.sort_unstable();
        regs.dedup();
        if regs.is_empty() {
            return None;
        }
        let operand = if spec.mnemonic == "vpack.bf16.fp8" { Operand::Fp8(regs) } else { Operand::Bf16(regs) };
        return Some(statistics(state, &operand));
    }
    if spec.mnemonic.starts_with("vmatmul") {
        let accumulator = plan.accesses.iter().find_map(|a| match a.loc {
            Loc::Reg(r) if a.write => match r.file {
                RegFile::Acc(mxu) => Some(Operand::Acc(mxu, r.idx)),
                _ => None,
            },
            _ => None,
        });
        return accumulator.map(|operand| statistics(state, &operand));
    }
    None
}

impl EnergyHook {
    pub fn new(fit: Fit, bottom_up: BottomUp, geometry: Geometry) -> (Self, Rc<RefCell<Vec<Record>>>) {
        let records = Rc::new(RefCell::new(Vec::new()));
        let hook = Self {
            fit,
            bottom_up,
            geometry,
            history: MatmulHistory::default(),
            last_lane_row: None,
            pending: None,
            records: Rc::clone(&records),
            operand_dumps: Vec::new(),
            mxu1_dump: None,
        };
        (hook, records)
    }

    pub fn dump_operands(&mut self, mnemonic: String, file: File) {
        self.operand_dumps.push((mnemonic, file));
    }

    pub fn dump_mxu1(&mut self, file: File) {
        self.mxu1_dump = Some(file);
    }

    fn dump(&mut self, state: &State, insn: &Instruction, plan: &Plan, mxu1: Option<&[Vec<u8>; 3]>) {
        if let (Some(file), Some(operands)) = (self.mxu1_dump.as_mut(), mxu1) {
            operands.iter().for_each(|b| file.write_all(b).expect("mxu1 dump"));
        }
        let name = insn.spec().mnemonic;
        let Some((_, file)) = self.operand_dumps.iter_mut().find(|(m, _)| m == name) else { return };
        if let Some(Operand::Fp8(regs) | Operand::Bf16(regs)) = events::operand(insn, plan) {
            regs.iter().for_each(|&r| file.write_all(&register(state, r)).expect("operand dump"));
        }
    }
}

impl IssueHook<State> for EnergyHook {
    fn reset(&mut self) {
        self.history = MatmulHistory::default();
        self.last_lane_row = None;
        self.bottom_up.reset();
        self.records.borrow_mut().clear();
    }

    fn before(&mut self, id: InsnId, pc: u32, insn: &Instruction, plan: &Plan, at: u64, state: &State) {
        let mxu1 = mxu1_operands(state, insn);
        let lane = mxu1.as_ref().map(|[activations, weights, partial]| {
            let partial: Vec<u16> = partial.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            lane_toggles(activations, weights, &partial, WIDTH, &mut self.last_lane_row)
        });
        self.dump(state, insn, plan, mxu1.as_ref());

        let halts = matches!(insn, Instruction::Ecall {} | Instruction::Ebreak {});
        let read = |operand: &Operand| statistics(state, operand);
        let events = events::events(insn, plan, at, self.geometry, &mut self.history, &read, lane);
        let events = if halts { Vec::new() } else { events };
        let mut top_down = [0.0; 10];
        for event in &events {
            for (total, j) in top_down.iter_mut().zip(self.fit.joules(event)) {
                *total += j;
            }
        }
        self.pending = Some(Record {
            id,
            pc,
            at,
            mnemonic: insn.spec().mnemonic,
            top_down,
            primitives: Vec::new(),
            inputs: events.iter().find_map(|e| e.flips),
            outputs: None,
            lane_toggles: events.iter().find_map(|e| e.lane_toggles),
        });
    }

    fn after(&mut self, _: InsnId, _: u32, insn: &Instruction, plan: &Plan, _: u64, state: &State) {
        let Some(mut record) = self.pending.take() else { return };
        record.outputs = written(state, insn, plan);
        record.primitives = self.bottom_up.picojoules(&Activity {
            mnemonic: record.mnemonic,
            at: record.at,
            top_down_joules: &record.top_down,
            inputs: record.inputs,
            outputs: record.outputs,
            lane_toggles: record.lane_toggles,
        });
        self.records.borrow_mut().push(record);
    }
}
