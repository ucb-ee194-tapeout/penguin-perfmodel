// dram timing model from DMA's perspective. modeled at the "transfer" level

use std::collections::VecDeque;

pub trait DramModel {
    // the cycle a transfer issued at "at" retires, after the traffic before it; records it
    fn transfer(&mut self, at: u64, beats: u32, load: bool) -> u64;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dram {
    Random(DramTiming),
    Mess(MessConfig),
}

impl Default for Dram {
    // the reference model's default
    fn default() -> Self {
        Self::Mess(MessConfig::default())
    }
}

impl Dram {
    // the model for a core clocked at "clock_ghz"
    pub fn model(&self, clock_ghz: f64) -> Box<dyn DramModel> {
        match *self {
            Self::Random(timing) => Box::new(RandomDram { timing, draws: timing.seed }),
            Self::Mess(cfg) => Box::new(MessDram::new(cfg, clock_ghz)),
        }
    }
}

/* RANDOM: a placeholder */

// "latency" cycles for the first beat, "cycles_per_beat" for each after it, and up to "jitter"
// more at random (refresh), seeded so a run is reproducible
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DramTiming {
    pub latency: u32,
    pub cycles_per_beat: u32,
    pub jitter: u32,
    pub seed: u64,
}

impl Default for DramTiming {
    fn default() -> Self {
        Self { latency: 46, cycles_per_beat: 23, jitter: 130, seed: 42 }
    }
}

struct RandomDram {
    timing: DramTiming,
    draws: u64,
}

impl DramModel for RandomDram {
    fn transfer(&mut self, at: u64, beats: u32, _: bool) -> u64 {
        let jitter = splitmix64(&mut self.draws) % (u64::from(self.timing.jitter) + 1);
        let t = &self.timing;
        at + u64::from(t.latency + (beats - 1) * t.cycles_per_beat) + jitter
    }
}

pub fn splitmix64(draws: &mut u64) -> u64 {
    *draws = draws.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*draws ^ (*draws >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/* MESS: the Mess bandwidth-latency curves (Esmaili-Dokht et al., MICRO 2024) */
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatencyMode {
    Unloaded,
    Knee,
    Mess,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MessConfig {
    pub mode: LatencyMode,
    // smoothing of the measured bandwidth and latency (1: none)
    pub converge: f64,
    pub knee: f64,
    // beats delivered per bandwidth measurement
    pub window_beats: u32,
}

impl Default for MessConfig {
    // the reference model's
    fn default() -> Self {
        Self { mode: LatencyMode::Unloaded, converge: 1.0, knee: 0.9, window_beats: 32 }
    }
}

// The reference curves: (percent reads, [(MB/s, ns)]), measured on the EE290 VCS simulation with
// DRAMSim2 (refresh off), with a 0.5 GHz core and 32-byte beats
const CURVES: [(u32, [(f64, f64); 9]); 3] = [
    (0, [
        (326.53061224489795, 84.0), (517.1102661596958, 256.0), (597.2850678733032, 448.0),
        (626.1288380493678, 784.0), (664.2174871418075, 1314.0), (704.1965199590583, 1470.0),
        (715.3792623521224, 2918.0), (731.7464562717304, 5634.0), (738.499536894103, 9726.0),
    ]),
    (50, [
        (314.2087023488641, 88.0), (499.0825688073395, 270.0), (591.9282511210762, 450.0),
        (635.6968215158925, 792.0), (650.0787401574804, 1568.0), (651.5315315315315, 1332.0),
        (682.2631491621039, 3118.0), (702.2213523828163, 10270.0), (702.4390243902438, 5824.0),
    ]),
    (100, [
        (301.8867924528302, 92.0), (499.0825688073395, 270.0), (576.4192139737991, 450.0),
        (615.748963883955, 816.0), (640.907479617157, 1370.0), (650.0787401574804, 1568.0),
        (658.2359532575637, 3150.0), (673.5045540329859, 6172.0), (681.6109422492401, 10594.0),
    ]),
];
const BEAT_BYTES: f64 = 32.0;

// one curve in model units: (beats per cycle, cycles), by rising bandwidth
struct Curve {
    reads: u32,
    points: Vec<(f64, f64)>,
}

impl Curve {
    fn latency_at(&self, bandwidth: f64) -> f64 {
        let p = &self.points;
        if bandwidth <= p[0].0 {
            return p[0].1.max(1.0);
        }
        for w in p.windows(2) {
            let ((bw0, lat0), (bw1, lat1)) = (w[0], w[1]);
            if bandwidth <= bw1 {
                let lat = if bw1 == bw0 {
                    lat0.max(lat1)
                } else {
                    lat0 + (bandwidth - bw0) / (bw1 - bw0) * (lat1 - lat0)
                };
                return lat.max(1.0);
            }
        }
        p[p.len() - 1].1.max(1.0)
    }

    fn peak(&self) -> (f64, f64) {
        self.points[self.points.len() - 1]
    }
}

pub struct MessDram {
    cfg: MessConfig,
    curves: Vec<Curve>,
    lead_off: f64,
    // when the last beat is ready; DRAM serves beats in order, at most at the curve's peak rate
    last_ready: f64,
    // when the last beat was requested, and when each of the last IN_FLIGHT beats is delivered
    last_request: Option<u64>,
    delivered: VecDeque<u64>,
    // whether each of the last `window_beats` requested beats was a store
    recent: VecDeque<bool>,
    // beats requested but not yet counted as delivered: (delivered, requested, store)
    in_flight: VecDeque<(u64, u64, bool)>,
    // the bandwidth window being filled
    window_start: Option<u64>,
    window_beats: u32,
    window_stores: u32,
    windows_closed: bool,
    estimated_bandwidth: f64,
    estimated_latency: f64,
    overflow: f64,
    latency: f64,
}

impl MessDram {
    // curves are in MB/s and ns; a core clocked at "clock_ghz" sees them in beats and cycles
    pub fn new(cfg: MessConfig, clock_ghz: f64) -> Self {
        let scale = 1e6 / BEAT_BYTES / (clock_ghz * 1e9);
        let curves: Vec<Curve> = (CURVES.iter())
            .map(|&(reads, points)| {
                let mut points: Vec<_> =
                    points.iter().map(|&(bw, ns)| (bw * scale, ns * clock_ghz)).collect();
                points.sort_by(|a, b| a.0.total_cmp(&b.0));
                Curve { reads, points }
            })
            .collect();
        let lead_off = (curves.iter().flat_map(|c| c.points.iter().map(|p| p.1)))
            .fold(f64::INFINITY, f64::min)
            .max(1.0);
        Self {
            cfg,
            curves,
            lead_off,
            last_ready: f64::NEG_INFINITY,
            last_request: None,
            delivered: VecDeque::new(),
            recent: VecDeque::new(),
            in_flight: VecDeque::new(),
            window_start: None,
            window_beats: 0,
            window_stores: 0,
            windows_closed: false,
            estimated_bandwidth: 0.0,
            estimated_latency: 0.0,
            overflow: 0.0,
            latency: lead_off,
        }
    }

    // the curve nearest a read percentage, the lower on a tie
    fn curve(&self, reads: f64) -> &Curve {
        let distance = |c: &&Curve| ((f64::from(c.reads) - reads).abs(), c.reads);
        (self.curves.iter()).min_by(|a, b| distance(a).partial_cmp(&distance(b)).unwrap()).unwrap()
    }

    fn knee_latency(&self, curve: &Curve, bandwidth: f64) -> f64 {
        match self.cfg.mode {
            LatencyMode::Unloaded => curve.latency_at(0.0),
            _ => curve.latency_at(bandwidth.min(self.cfg.knee * curve.peak().0)),
        }
    }

    // counts beats delivered by `cycle` into bandwidth windows
    fn deliver(&mut self, cycle: u64) {
        while let Some(&(delivered, requested, store)) = self.in_flight.front() {
            if delivered > cycle {
                break;
            }
            self.in_flight.pop_front();
            self.window_start.get_or_insert(requested);
            self.window_beats += 1;
            self.window_stores += u32::from(store);
            if self.window_beats == self.cfg.window_beats {
                self.close_window(delivered);
            }
        }
    }

    fn close_window(&mut self, end: u64) {
        let span = end.saturating_sub(self.window_start.unwrap_or(end)).max(1);
        let beats = f64::from(self.window_beats);
        let reads = 100.0 * (beats - f64::from(self.window_stores)) / beats;
        let k = self.cfg.converge;
        let mut bandwidth = k * beats / span as f64 + (1.0 - k) * self.estimated_bandwidth;
        let curve = self.curve(reads);
        let (peak_bw, peak_lat) = curve.peak();
        let latency = match self.cfg.mode {
            LatencyMode::Unloaded | LatencyMode::Knee => self.knee_latency(curve, bandwidth),
            LatencyMode::Mess if bandwidth > 0.99 * peak_bw => {
                // demand past the curve: latency climbs past the peak's
                self.overflow += 0.02;
                bandwidth = k * peak_bw + (1.0 - k) * self.estimated_bandwidth;
                (1.0 + self.overflow) * peak_lat
            }
            LatencyMode::Mess => {
                let latency = curve.latency_at(bandwidth) * (1.0 + self.overflow);
                self.overflow = if self.overflow > 0.01 { self.overflow - 0.01 } else { 0.0 };
                latency
            }
        };
        let latency = k * latency + (1.0 - k) * self.estimated_latency;
        self.estimated_bandwidth = bandwidth;
        self.estimated_latency = latency;
        self.latency = self.lead_off.max(latency);
        (self.window_beats, self.window_stores, self.window_start) = (0, 0, Some(end));
        self.windows_closed = true;
    }
}

impl DramModel for MessDram {
    fn transfer(&mut self, at: u64, beats: u32, load: bool) -> u64 {
        let mut ready = 0;
        for beat in 0..beats {
            let after = match (beat, self.last_request) {
                (0, last) => (at + request_offset(load)).max(last.map_or(0, |r| r + request_offset(load))),
                (_, last) => last.expect("an earlier beat") + 1,
            };
            let free = if self.delivered.len() == IN_FLIGHT { self.delivered[0] + 1 } else { 0 };
            let requested = after.max(free);
            self.last_request = Some(requested);
            self.deliver(requested);
            self.recent.push_back(!load);
            if self.recent.len() > self.cfg.window_beats as usize {
                self.recent.pop_front();
            }
            let stores = self.recent.iter().filter(|&&s| s).count() as f64;
            let reads = 100.0 * (self.recent.len() as f64 - stores) / self.recent.len() as f64;
            let curve = self.curve(reads);
            let latency = match self.cfg.mode {
                LatencyMode::Mess => self.latency,
                _ => {
                    let smoothed = if self.windows_closed {
                        (1.0 - self.cfg.converge) * self.estimated_latency
                    } else {
                        0.0
                    };
                    self.knee_latency(curve, self.estimated_bandwidth).max(smoothed)
                }
            };
            let at_peak = self.last_ready + 1.0 / curve.peak().0;
            self.last_ready = (requested as f64 + latency.max(1.0)).max(at_peak);
            ready = (self.last_ready - 1e-9).ceil() as u64;
            self.in_flight.push_back((ready, requested, !load));
            self.delivered.push_back(ready);
            if self.delivered.len() > IN_FLIGHT {
                self.delivered.pop_front();
            }
        }
        ready
    }
}

// beats the DMA keeps outstanding
const IN_FLIGHT: usize = 64;

fn request_offset(load: bool) -> u64 {
    if load { 1 } else { 3 }
}
