// fetch timing

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FetchConfig {
    // cycles from an instruction's IMEM read to it being ready to issue (1: one synchronous read)
    pub latency: u32,
}

impl Default for FetchConfig {
    fn default() -> Self {
        Self { latency: 1 }
    }
}

#[derive(Clone, Debug)]
pub struct InstructionFetch {
    cfg: FetchConfig,
    // first cycle the next instruction can issue
    ready: u64,
    // a taken branch or jump waiting out its delay slot
    redirect: Option<Redirect>,
}

#[derive(Clone, Copy, Debug)]
struct Redirect {
    target: u32,
    // the cycle the branch issued
    at: u64,
}

impl InstructionFetch {
    // fetching from cycle 0
    pub fn new(cfg: FetchConfig) -> Self {
        assert!(cfg.latency > 0, "an instruction can't issue in the cycle it's fetched");
        Self { cfg, ready: u64::from(cfg.latency), redirect: None }
    }

    // first cycle the next instruction can issue
    pub fn ready(&self) -> u64 {
        self.ready
    }

    // whether the next instruction sits in a taken branch's delay slot
    pub fn in_delay_slot(&self) -> bool {
        self.redirect.is_some()
    }

    // the instruction at "pc" issued at "at", sending control to "target" if it's a taken branch
    // or jump; returns the next PC
    pub fn issued(&mut self, pc: u32, at: u64, target: Option<u32>) -> u32 {
        let (next, ready) = match self.redirect.take() {
            Some(r) => (r.target, (r.at + 1 + u64::from(self.cfg.latency)).max(at + 1)),
            None => (pc + 1, at + 1),
        };
        self.ready = ready;
        self.redirect = target.map(|target| Redirect { target, at });
        next
    }
}
