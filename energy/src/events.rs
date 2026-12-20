use npu_model_rs::hardware::exu::{Access, Loc, Memory, Plan, Resource};
use npu_model_rs::isa::{Exu, Instruction, Mxu, RegFile};

pub const UNITS: [&str; 10] = ["scalar", "imem", "lsu", "dma", "xlu", "mreg", "vmem", "mxu0", "mxu1", "vpu"];
pub type ByUnit = [f64; 10];

pub fn unit_index(name: &str) -> Option<usize> {
    UNITS.iter().position(|unit| *unit == name)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Operand {
    Fp8(Vec<u8>),
    Bf16(Vec<u8>),
    Acc(Mxu, u8),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub kind: &'static str,
    pub mnemonic: Option<&'static str>,
    pub port: Option<&'static str>,
    pub direction: Option<&'static str>,
    pub cycles: f64,
    pub count: f64,
    pub flips: Option<[f64; 4]>,
    pub lane_toggles: Option<f64>,
}

impl Event {
    fn new(kind: &'static str) -> Self {
        Self { kind, mnemonic: None, port: None, direction: None, cycles: 0.0, count: 1.0, flips: None, lane_toggles: None }
    }

    fn of(kind: &'static str, mnemonic: &'static str) -> Self {
        Self { mnemonic: Some(mnemonic), ..Self::new(kind) }
    }

    pub fn param(&self, name: &str) -> Option<&str> {
        match name {
            "mnemonic" => self.mnemonic,
            "port" => self.port,
            "direction" => self.direction,
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub mxu_rows: u32,
    pub line_bytes: u32,
}

#[derive(Clone, Debug, Default)]
pub struct MatmulHistory {
    last_issue: [Option<u64>; 2],
}

impl MatmulHistory {
    fn busy_cycles(&mut self, mxu: Mxu, at: u64, rows: u32) -> f64 {
        let fill = match mxu {
            Mxu::Mxu0 => 2 * u64::from(rows) - 1,
            Mxu::Mxu1 => 3,
        };
        let latency = fill + u64::from(rows);
        let last = self.last_issue[mxu_index(mxu)].replace(at);
        last.map_or(latency, |last| (at - last).min(latency)) as f64
    }
}

pub fn mxu_index(mxu: Mxu) -> usize {
    match mxu {
        Mxu::Mxu0 => 0,
        Mxu::Mxu1 => 1,
    }
}

pub fn events(
    insn: &Instruction,
    plan: &Plan,
    at: u64,
    geometry: Geometry,
    history: &mut MatmulHistory,
    stats: &dyn Fn(&Operand) -> [f64; 4],
    lane_toggles: Option<f64>,
) -> Vec<Event> {
    let spec = insn.spec();
    let name = spec.mnemonic;
    let mut out = vec![Event::new("instruction_fetch"), issue(insn, name)];
    for access in &plan.accesses {
        out.extend(access_events(access, spec.exu, name, geometry.line_bytes));
    }
    let Some(mut event) = unit_event(spec.exu, name) else { return out };
    if let Some(mxu) = matrix_unit(spec.exu) {
        if name.starts_with("vmatmul") {
            event.cycles = history.busy_cycles(mxu, at, geometry.mxu_rows);
            if mxu == Mxu::Mxu1 {
                event.lane_toggles = lane_toggles;
            }
        }
    }
    if matrix_unit(spec.exu).is_some() || spec.exu == Exu::Vector {
        event.flips = operand(insn, plan).map(|o| stats(&o));
    }
    out.push(event);
    out
}

fn issue(insn: &Instruction, name: &'static str) -> Event {
    match *insn {
        Instruction::Delay { imm } => Event { cycles: f64::from(imm.zext() & 0xFFF), ..Event::of("issue", "delay") },
        _ => Event::of("issue", name),
    }
}

fn access_events(access: &Access, exu: Exu, name: &'static str, line_bytes: u32) -> Vec<Event> {
    match access.loc {
        Loc::Reg(reg) if reg.file == RegFile::Mrf => {
            let reads_twice = matches!(name, "vredsum.bf16" | "vredmin.bf16" | "vredmax.bf16");
            let rows = f64::from(access.win.rows);
            let count = if !access.write && reads_twice { 2.0 * rows } else { rows };
            let kind = if access.write { "mrf.write" } else { "mrf.read" };
            vec![Event { port: mrf_port(access), count, ..Event::new(kind) }]
        }
        Loc::Mem { mem: Memory::Vmem, len, .. } if access.bus_addr.is_none() => {
            let lines = len.div_ceil(u64::from(line_bytes)) as f64;
            let kind = if access.write { "vmem.write" } else { "vmem.read" };
            let mut out = vec![Event { port: Some(vmem_port(access, exu)), count: lines, ..Event::new(kind) }];
            if exu == Exu::Dma {
                let direction = if access.write { "read" } else { "write" };
                out.push(Event { direction: Some(direction), count: lines, ..Event::new("dma.beat") });
            }
            out
        }
        _ => Vec::new(),
    }
}

fn unit_event(exu: Exu, name: &'static str) -> Option<Event> {
    let kind = match exu {
        Exu::Scalar if name == "delay" => return None,
        Exu::Scalar => "scalar.execute",
        Exu::Lsu if name == "vload" || name == "vstore" => "lsu.vector",
        Exu::Lsu => "lsu.scalar",
        Exu::Xlu => return Some(Event::new("xlu.transpose")),
        Exu::MatrixSystolic | Exu::MatrixInner => matrix_kind(exu, name),
        Exu::Vector => "vpu.compute",
        Exu::Dma => return None,
    };
    Some(Event::of(kind, name))
}

fn matrix_unit(exu: Exu) -> Option<Mxu> {
    match exu {
        Exu::MatrixSystolic => Some(Mxu::Mxu0),
        Exu::MatrixInner => Some(Mxu::Mxu1),
        _ => None,
    }
}

fn matrix_kind(exu: Exu, name: &str) -> &'static str {
    let bf16 = name.contains("bf16");
    let kinds = if exu == Exu::MatrixSystolic {
        ["mxu0.compute", "mxu0.push_weight", "mxu0.push_bf16", "mxu0.push_fp8", "mxu0.pop_bf16", "mxu0.pop_fp8"]
    } else {
        ["mxu1.compute", "mxu1.push_weight", "mxu1.push_bf16", "mxu1.push_fp8", "mxu1.pop_bf16", "mxu1.pop_fp8"]
    };
    let index = if name.starts_with("vmatmul") {
        0
    } else if name.starts_with("vmatpush.weight") {
        1
    } else if name.starts_with("vmatpush") {
        if bf16 { 2 } else { 3 }
    } else if bf16 {
        4
    } else {
        5
    };
    kinds[index]
}

pub fn operand(insn: &Instruction, plan: &Plan) -> Option<Operand> {
    let spec = insn.spec();
    let name = spec.mnemonic;
    let mut sources = Vec::new();
    let mut accumulator = None;
    for access in plan.accesses.iter().filter(|a| !a.write) {
        if let Loc::Reg(reg) = access.loc {
            match reg.file {
                RegFile::Mrf => sources.push(reg.idx),
                RegFile::Acc(mxu) => accumulator = Some(Operand::Acc(mxu, reg.idx)),
                _ => {}
            }
        }
    }
    sources.sort_unstable();
    sources.dedup();
    match spec.exu {
        Exu::MatrixSystolic | Exu::MatrixInner if name.starts_with("vmatpop") => accumulator,
        Exu::MatrixSystolic | Exu::MatrixInner if matrix_kind(spec.exu, name).ends_with("push_bf16") => Some(Operand::Bf16(sources)),
        Exu::MatrixSystolic | Exu::MatrixInner => sources.first().map(|&r| Operand::Fp8(vec![r])),
        Exu::Vector if sources.is_empty() => None,
        Exu::Vector if name == "vunpack.fp8.bf16" => Some(Operand::Fp8(sources)),
        Exu::Vector => Some(Operand::Bf16(sources)),
        _ => None,
    }
}

fn port_name(exu: Exu) -> &'static str {
    match exu {
        Exu::Lsu => "lsu",
        Exu::MatrixSystolic => "mxu0",
        Exu::MatrixInner => "mxu1",
        Exu::Vector => "vpu",
        Exu::Xlu => "xlu",
        Exu::Dma => "dma",
        Exu::Scalar => "scalar",
    }
}

fn mrf_port(access: &Access) -> Option<&'static str> {
    access.via.iter().find_map(|resource| match *resource {
        Resource::MrfReadPort(exu, _) | Resource::MrfWritePort(exu, _) => Some(port_name(exu)),
        _ => None,
    })
}

fn vmem_port(access: &Access, exu: Exu) -> &'static str {
    let lsu_port = access.via.iter().find_map(|resource| match *resource {
        Resource::VmemReadPort(Exu::Lsu, port) | Resource::VmemWritePort(Exu::Lsu, port) => Some(port),
        _ => None,
    });
    match (exu, lsu_port) {
        (Exu::Dma, _) => "dma",
        (_, Some(0)) => "scalar",
        (_, Some(_)) => "vector",
        _ => "other",
    }
}

pub fn flip_statistics(tiles: &[Vec<u8>], rows: usize, bf16: bool) -> [f64; 4] {
    let masks: [u16; 3] = if bf16 { [0x8000, 0x7F80, 0x007F] } else { [0x80, 0x78, 0x07] };
    let mut sums = [0.0; 4];
    for tile in tiles {
        let elements: Vec<u16> = if bf16 {
            tile.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
        } else {
            tile.iter().map(|&b| u16::from(b)).collect()
        };
        let columns = elements.len() / rows;
        let pairs = ((rows - 1) * columns) as f64;
        let mut flips = [0u64; 3];
        for r in 1..rows {
            for c in 0..columns {
                let changed = elements[r * columns + c] ^ elements[(r - 1) * columns + c];
                for (count, mask) in flips.iter_mut().zip(masks) {
                    *count += u64::from((changed & mask).count_ones());
                }
            }
        }
        for (sum, count) in sums.iter_mut().zip(flips) {
            *sum += count as f64 / pairs;
        }
        if bf16 && !elements.is_empty() {
            let saturated = elements.iter().filter(|&&e| (e >> 7) & 0xFF >= 129).count();
            sums[3] += saturated as f64 / elements.len() as f64;
        }
    }
    let n = tiles.len().max(1) as f64;
    sums.map(|s| s / n)
}
