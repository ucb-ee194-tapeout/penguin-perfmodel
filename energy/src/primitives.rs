use std::collections::HashMap;

use serde_json::Value;

use crate::events::{ByUnit, unit_index};

const TOP_DOWN_UNITS: [&str; 4] = ["scalar", "imem", "dma", "xlu"];

struct Term {
    primitive: usize,
    picojoules: f64,
    data: Option<[f64; 5]>,
}

struct SharedStage {
    constant: f64,
    sources: f64,
    destinations: f64,
}

struct OpModel {
    terms: Vec<Term>,
    shared: Option<SharedStage>,
}

pub struct Primitives {
    pub names: Vec<String>,
    pub units: Vec<usize>,
    ops: HashMap<String, OpModel>,
    latency: [u64; 2],
    busy_picojoules: [Vec<(usize, f64)>; 2],
    lanes: usize,
    lane_model: [f64; 2],
    shared: usize,
    shared_input: [f64; 3],
    shared_output: [f64; 3],
    vmem_banks: usize,
    top_down: Vec<(usize, usize)>,
}

pub struct Activity<'a> {
    pub mnemonic: &'a str,
    pub at: u64,
    pub top_down_joules: &'a ByUnit,
    pub inputs: Option<[f64; 4]>,
    pub outputs: Option<[f64; 4]>,
    pub lane_toggles: Option<f64>,
}

fn unit_of(primitive: &str) -> Option<usize> {
    let unit = primitive.strip_prefix("td.").unwrap_or(primitive);
    unit_index(unit.split('.').next()?)
}

fn floats<const N: usize>(node: &Value) -> [f64; N] {
    std::array::from_fn(|i| node[i].as_f64().unwrap_or(0.0))
}

impl Primitives {
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let json: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        let names: Vec<String> = json["primitives"].as_array().ok_or("no primitives")?
            .iter().filter_map(|n| n.as_str().map(String::from)).collect();
        let index = |name: &str| names.iter().position(|n| n == name).ok_or(format!("{path}: no primitive {name}"));
        let units = names.iter().map(|n| unit_of(n).ok_or(format!("{path}: no unit for {n}"))).collect::<Result<_, _>>()?;

        let mut ops = HashMap::new();
        for (mnemonic, op) in json["ops"].as_object().ok_or("no ops")? {
            let mut terms = Vec::new();
            for (name, picojoules) in op["base"].as_object().into_iter().flatten() {
                let data = op["data"].get(name).map(floats::<5>);
                terms.push(Term { primitive: index(name)?, picojoules: picojoules.as_f64().unwrap_or(0.0), data });
            }
            let shared = op.get("shared").map(|s| SharedStage {
                constant: s["constant"].as_f64().unwrap_or(0.0),
                sources: s["sources"].as_f64().unwrap_or(1.0),
                destinations: s["destinations"].as_f64().unwrap_or(1.0),
            });
            ops.insert(mnemonic.clone(), OpModel { terms, shared });
        }

        let mut busy_picojoules = [Vec::new(), Vec::new()];
        for (m, mxu) in ["mxu0", "mxu1"].iter().enumerate() {
            for (name, rate) in json["busy"][mxu].as_object().into_iter().flatten() {
                busy_picojoules[m].push((index(name)?, rate.as_f64().unwrap_or(0.0)));
            }
        }
        let latency = ["mxu0", "mxu1"].map(|m| json["latency"][m].as_u64().unwrap_or(0));
        let lanes_json = &json["lanes"];
        let lane_model = [lanes_json["intercept"].as_f64().unwrap_or(0.0), lanes_json["per_toggle"].as_f64().unwrap_or(0.0)];
        let top_down = TOP_DOWN_UNITS.iter()
            .map(|u| Ok((unit_index(u).expect("a unit"), index(&format!("td.{u}"))?)))
            .collect::<Result<_, String>>()?;
        Ok(Self {
            ops,
            latency,
            busy_picojoules,
            lanes: index("mxu1.lanes")?,
            lane_model,
            shared: index("vpu.shared")?,
            shared_input: floats(&json["shared"]["input"]),
            shared_output: floats(&json["shared"]["output"]),
            vmem_banks: index("vmem.banks")?,
            top_down,
            units,
            names,
        })
    }

    pub fn prices(&self, mnemonic: &str) -> bool {
        self.ops.contains_key(mnemonic)
    }
}

pub struct BottomUp {
    pub table: Primitives,
    busy_until: [Option<u64>; 2],
}

impl BottomUp {
    pub fn new(table: Primitives) -> Self {
        Self { table, busy_until: [None, None] }
    }

    pub fn reset(&mut self) {
        self.busy_until = [None, None];
    }

    pub fn picojoules(&mut self, a: &Activity) -> Vec<f64> {
        let matmul = matmul_unit(a.mnemonic).map(|mxu| (mxu, self.overlapped_cycles(mxu, a.at)));
        let t = &self.table;
        let mut out = vec![0.0; t.names.len()];
        for &(unit, primitive) in &t.top_down {
            out[primitive] += a.top_down_joules[unit] * 1e12;
        }
        if a.mnemonic.starts_with("dma.") {
            out[t.vmem_banks] += a.top_down_joules[unit_index("vmem").expect("vmem")] * 1e12;
            return out;
        }
        let Some(op) = t.ops.get(a.mnemonic) else { return out };

        for term in &op.terms {
            out[term.primitive] += match (term.data, a.inputs) {
                (Some(d), Some(f)) => (d[0] + d[1] * f[0] + d[2] * f[1] + d[3] * f[2] + d[4] * f[3]).max(0.0),
                _ => term.picojoules,
            };
        }
        if let (Some(stage), Some(f), Some(o)) = (&op.shared, a.inputs, a.outputs) {
            let input: f64 = (0..3).map(|k| t.shared_input[k] * stage.sources * f[k]).sum();
            let output: f64 = (0..3).map(|k| t.shared_output[k] * stage.destinations * o[k]).sum();
            out[t.shared] = (stage.constant + input + output).max(0.0);
        }
        if let Some((mxu, overlapped)) = matmul {
            if let (1, Some(toggles)) = (mxu, a.lane_toggles) {
                out[t.lanes] = t.lane_model[0] + t.lane_model[1] * toggles;
            }
            for &(primitive, rate) in &t.busy_picojoules[mxu] {
                out[primitive] -= rate * overlapped as f64;
            }
        }
        out
    }

    fn overlapped_cycles(&mut self, mxu: usize, at: u64) -> u64 {
        let latency = self.table.latency[mxu];
        let until = self.busy_until[mxu];
        self.busy_until[mxu] = Some(until.map_or(at + latency, |u| u.max(at + latency)));
        until.map_or(0, |u| u.saturating_sub(at).min(latency))
    }
}

fn matmul_unit(mnemonic: &str) -> Option<usize> {
    match mnemonic {
        "vmatmul.mxu0" | "vmatmul.acc.mxu0" => Some(0),
        "vmatmul.mxu1" | "vmatmul.acc.mxu1" => Some(1),
        _ => None,
    }
}
