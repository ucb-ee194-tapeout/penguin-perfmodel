use std::collections::HashMap;

use serde_json::Value;

use crate::events::{ByUnit, Event, unit_index};

#[derive(Clone, Debug)]
enum Cost {
    Unit(f64),
    Split(Vec<(usize, f64)>),
}

#[derive(Clone, Debug, Default)]
struct EventModel {
    keyed_by: Option<String>,
    joules: HashMap<String, Cost>,
    joules_per_cycle: HashMap<String, Cost>,
    data: HashMap<String, [f64; 5]>,
}

#[derive(Clone, Debug)]
pub struct Fit {
    pub clock_period: f64,
    pub background_watts: ByUnit,
    events: HashMap<String, EventModel>,
    lane_models: HashMap<String, [f64; 2]>,
}

fn unit_named(name: &str) -> Option<&str> {
    match name {
        "issue" | "scalar" => Some("scalar"),
        "instruction_fetch" => Some("imem"),
        "mrf" => Some("mreg"),
        "lsu" | "dma" | "xlu" | "vmem" | "mxu0" | "mxu1" | "vpu" => Some(name),
        _ => None,
    }
}

fn unit_of(kind: &str) -> Option<usize> {
    unit_named(kind).or_else(|| unit_named(kind.split('.').next()?)).and_then(unit_index)
}

impl Fit {
    pub fn load(path: &str, tile: u32) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let json: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        let scale = f64::from(tile) / json["scaling"]["reference"].as_f64().unwrap_or(f64::from(tile));
        let curve = |node: &Value| -> f64 {
            let terms = node.as_object().into_iter().flatten();
            terms.map(|(power, k)| k.as_f64().unwrap_or(0.0) * scale.powf(power.parse().unwrap_or(0.0))).sum()
        };
        let cost = |node: &Value| -> Cost {
            let parts = node.as_object().expect("a cost is an object");
            if parts.values().all(Value::is_number) {
                Cost::Unit(curve(node))
            } else {
                Cost::Split(parts.iter().filter_map(|(unit, c)| Some((unit_index(unit)?, curve(c)))).collect())
            }
        };
        let costs = |node: &Value| -> HashMap<String, Cost> {
            node.as_object().into_iter().flatten().map(|(key, c)| (key.clone(), cost(c))).collect()
        };

        let mut background_watts = [0.0; 10];
        for (unit, c) in json["background_power_w"].as_object().into_iter().flatten() {
            if let Some(u) = unit_index(unit) {
                background_watts[u] = curve(c);
            }
        }
        let mut events = HashMap::new();
        for (kind, spec) in json["ops"].as_object().ok_or("fit has no ops")? {
            let coefficient = |d: &Value, k: &str| d[k].as_f64().unwrap_or(0.0);
            let data = spec["data"].as_object().into_iter().flatten().map(|(key, d)| {
                let terms = ["intercept", "sign", "exponent", "mantissa", "saturated"].map(|k| coefficient(d, k));
                (key.clone(), terms)
            });
            let model = EventModel {
                keyed_by: spec["by"].as_str().map(String::from),
                joules: costs(&spec["joules"]),
                joules_per_cycle: costs(&spec["joules_per_cycle"]),
                data: data.collect(),
            };
            events.insert(kind.clone(), model);
        }
        let lane_models = json["lane_toggle_model"].as_object().into_iter().flatten();
        let lane_models = lane_models
            .map(|(kind, c)| (kind.clone(), [c["intercept"].as_f64().unwrap_or(0.0), c["per_toggle"].as_f64().unwrap_or(0.0)]))
            .collect();
        let clock_period = json["clock_period_seconds"].as_f64().unwrap_or(2e-9);
        Ok(Self { clock_period, background_watts, events, lane_models })
    }

    pub fn joules(&self, event: &Event) -> ByUnit {
        let mut out = [0.0; 10];
        let Some(model) = self.events.get(event.kind) else { return out };
        let key = model.keyed_by.as_deref().and_then(|by| event.param(by)).unwrap_or("*");
        let Some(base) = model.joules.get(key).or_else(|| model.joules.get("*")) else { return out };
        let add = |cost: &Cost, scale: f64, out: &mut ByUnit| match cost {
            Cost::Unit(j) => {
                if let Some(u) = unit_of(event.kind) {
                    out[u] += j * scale;
                }
            }
            Cost::Split(parts) => {
                for &(u, j) in parts {
                    out[u] += j * scale;
                }
            }
        };
        add(base, 1.0, &mut out);
        if let Some(per_cycle) = model.joules_per_cycle.get(key) {
            add(per_cycle, event.cycles, &mut out);
        }
        if let Some(factor) = self.data_factor(event, model, key) {
            out = out.map(|j| j * factor);
        }
        out.map(|j| j * event.count)
    }

    fn data_factor(&self, event: &Event, model: &EventModel, key: &str) -> Option<f64> {
        if let (Some(toggles), Some([intercept, per_toggle])) = (event.lane_toggles, self.lane_models.get(event.kind)) {
            return Some((intercept + per_toggle * toggles).max(0.0));
        }
        let f = event.flips?;
        let d = model.data.get(key).or_else(|| model.data.get("*"))?;
        Some((d[0] + d[1] * f[0] + d[2] * f[1] + d[3] * f[2] + d[4] * f[3]).max(0.0))
    }
}
