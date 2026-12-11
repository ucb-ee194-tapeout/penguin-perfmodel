
// tracks and "arbitrates" claimable resources. only exists as perfmodel bookkeeping mechanism
// checks, based on existing resource claims, whether a new plan will fit

// does this based on two rules, data hazards (row by row for optimal scheduling) and structural
// hazards (resources can only be claimed one at a time, no simultaneous access)


use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::hardware::exu::{Loc, Plan, Resource, Window};
use crate::hardware::vmem::VmemConfig;
use crate::isa::{Exu, RegFile};

// an issued instruction, numbered in program order
pub type InsnId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dep {
    Raw,
    War,
    Waw,
}

impl fmt::Display for Dep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Raw => "RAW",
            Self::War => "WAR",
            Self::Waw => "WAW",
        })
    }
}

// hazards describing why a plan does not fit
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hazard {
    // the new access aims to touch "row" of "loc" at "at", but earlier instruction is using it through "until".
    Data { loc: Loc, row: u32, dep: Dep, earlier: Option<InsnId>, at: u64, until: u64, clear_from: u64 },
    // "res" is already in use at "cycle"
    Structural { res: Resource, cycle: u64, holder: Option<InsnId>, clear_from: u64 },
}

impl Hazard {
    pub fn clear_from(&self) -> u64 {
        match *self {
            Self::Data { clear_from, .. } | Self::Structural { clear_from, .. } => clear_from,
        }
    }
}

impl fmt::Display for Hazard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let who = |id: Option<InsnId>| id.map_or("itself".to_owned(), |id| format!("#{id}"));
        match *self {
            Self::Data { loc, row, dep, earlier, at, until, .. } => write!(
                f,
                "{dep} on {loc} row {row} against {}: touched at {at}, busy through {until}",
                who(earlier)
            )?,
            Self::Structural { res, cycle, holder, .. } => {
                write!(f, "{res:?} taken at {cycle} by {}", who(holder))?
            }
        }
        match self.clear_from() {
            u64::MAX => Ok(()),
            clear => write!(f, " (issue >= {clear})"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Scoreboard {
    // live register accesses per register, in program order
    regs: HashMap<Loc, Vec<DataBooking>>,
    // live memory accesses, in program order, found by overlap
    mem: Vec<DataBooking>,
    // when each resource is taken
    hw: HashMap<Resource, Timeline>,
    mrf_banks: u8,
    vmem: VmemConfig,
}

// a committed access kept for later data checks
#[derive(Clone, Copy, Debug)]
struct DataBooking {
    id: InsnId,
    // issue cycle, window is relative to it
    t: u64,
    loc: Loc,
    write: bool,
    win: Window,
    issue_busy_through: Option<u32>,
}

impl Scoreboard {
    pub fn new(mrf_banks: u8, vmem: VmemConfig) -> Self {
        assert!(mrf_banks > 0, "the MRF has at least one bank");
        Self { regs: HashMap::new(), mem: Vec::new(), hw: HashMap::new(), mrf_banks, vmem }
    }

    // live accesses that might share something with "loc" 
    fn earlier(&self, loc: Loc) -> &[DataBooking] {
        match loc {
            Loc::Reg(_) => self.regs.get(&loc).map_or(&[], Vec::as_slice),
            Loc::Mem { .. } => &self.mem,
        }
    }

    // everything the proposed instruction's "plan" would clash with if issued at "t"
    // does not check for intra-plan hazards
    pub fn conflicts(&self, plan: &Plan, t: u64) -> Vec<Hazard> {
        let mut hazards = Vec::new();
        for a in &plan.accesses {
            let mreg_read = !a.write && matches!(a.loc, Loc::Reg(r) if r.file == RegFile::Mrf);
            let mreg_write = a.write && a.via.iter().any(|port| matches!(port,
                Resource::MrfWritePort(Exu::MatrixSystolic | Exu::MatrixInner | Exu::Xlu | Exu::Vector, _)));
            for b in self.earlier(a.loc) {
                let Some(dep) = dep(b.write, a.write) else { continue };
                let Some(c) = clash(b.t, (b.loc, &b.win), (a.loc, &a.win)) else { continue };
                let check_issue = a.check_issue_busy || mreg_read || (mreg_write && dep == Dep::War);
                let issue_busy = b.issue_busy_through.filter(|_| check_issue);
                let (row, at, until, clear_from) = match issue_busy {
                    Some(end) if b.t + u64::from(end) >= c.clear_from => {
                        let until = b.t + u64::from(end);
                        (0, t, until, until + 1)
                    }
                    _ => (
                        c.row,
                        t + u64::from(a.win.first(c.row)),
                        b.t + u64::from(b.win.last(c.earlier_row)),
                        c.clear_from,
                    ),
                };
                if t < clear_from {
                    hazards.push(Hazard::Data {
                        loc: a.loc,
                        row,
                        dep,
                        earlier: Some(b.id),
                        at,
                        until,
                        clear_from,
                    });
                }
            }
        }
        for (res, at, len) in hw_bookings(plan, t, self.mrf_banks, self.vmem) {
            if let Some((cycle, end, holder)) = self.hw.get(&res).and_then(|tl| tl.clash(at, len)) {
                // issued "end - at" later. booking starts after the holder's span ends
                push_structural(&mut hazards, res, cycle, Some(holder), t + (end - at));
            }
        }
        hazards
    }

    // intra-plan conflicts. for example, mrf bank conflicts or in-place overwrites
    pub fn self_conflicts(&self, plan: &Plan) -> Vec<Hazard> {
        let mut hazards = Vec::new();
        for (i, w) in plan.accesses.iter().enumerate().filter(|(_, a)| a.write) {
            // every read of what it writes and any write before this one
            let earlier = (plan.accesses.iter().enumerate()).filter(|&(j, e)| !e.write || j < i);
            for (_, e) in earlier {
                let Some(c) = clash(0, (e.loc, &e.win), (w.loc, &w.win)) else { continue };
                // an instruction takes its operands before its result lands, so it may write a
                // row in the cycle it reads it ("addi x1, x1, 1"), but not before
                let latest = if e.write { 0 } else { 1 };
                if c.clear_from > latest {
                    hazards.push(Hazard::Data {
                        loc: w.loc,
                        row: c.row,
                        dep: if e.write { Dep::Waw } else { Dep::War },
                        earlier: None,
                        at: u64::from(w.win.first(c.row)),
                        until: u64::from(e.win.last(c.earlier_row)),
                        clear_from: u64::MAX,
                    });
                }
            }
        }
        let mut taken: HashMap<Resource, Timeline> = HashMap::new();
        for (res, at, len) in hw_bookings(plan, 0, self.mrf_banks, self.vmem) {
            let tl = taken.entry(res).or_default();
            match tl.clash(at, len) {
                Some((cycle, _, _)) => push_structural(&mut hazards, res, cycle, None, u64::MAX),
                None => tl.book(at, len, 0),
            }
        }
        hazards
    }

    // the first cycle from which nothing holds `res`
    pub fn free_from(&self, res: Resource) -> u64 {
        let last = self.hw.get(&res).and_then(|tl| tl.0.last_key_value());
        last.map_or(0, |(_, &(end, _))| end)
    }

    // the first plan in preference order, that fits at "t"; else every plan's hazards
    // (this results if we're choosing one of two possible resources, like a port engine)
    pub fn first_fit(&self, plans: &[Plan], t: u64) -> Result<usize, Vec<Vec<Hazard>>> {
        let mut blocked = Vec::with_capacity(plans.len());
        for (i, plan) in plans.iter().enumerate() {
            let hazards = self.conflicts(plan, t);
            if hazards.is_empty() {
                return Ok(i);
            }
            blocked.push(hazards);
        }
        Err(blocked)
    }

    // first cycle from "from" where the instruction issues, and the plan it takes. At each cycle
    // the hardware picks the first plan whose hardware is free 
    // typical stall functions:
    //   - interlocked fully: true
    //   - statically scheduled: false
    pub fn earliest(
        &self,
        plans: &[Plan],
        from: u64,
        stall: impl Fn(&Hazard) -> bool,
    ) -> (u64, usize) {
        assert!(!plans.is_empty(), "an instruction has at least one plan");
        let mut t = from;
        loop {
            let hazards: Vec<_> = plans.iter().map(|plan| self.conflicts(plan, t)).collect();
            let free = |h: &[Hazard]| h.iter().all(|h| matches!(h, Hazard::Data { .. }));
            let i = hazards.iter().position(|h| free(h)).unwrap_or(0);
            if !hazards[i].iter().any(&stall) {
                return (t, i);
            }
            // a plan can't issue before its slowest stalling hazard clears
            t = (hazards.iter())
                .map(|h| h.iter().filter(|h| stall(h)).map(Hazard::clear_from).max().unwrap_or(t + 1))
                .min()
                .unwrap();
        }
    }

    // record "plan" as issued at "t" by "id". does NOT guarantee a fit, so conflicts and self_conflicts
    // should be called first
    pub fn commit(&mut self, plan: &Plan, t: u64, id: InsnId) {
        for a in &plan.accesses {
            let booking = DataBooking {
                id, t, loc: a.loc, write: a.write, win: a.win,
                issue_busy_through: a.issue_busy_through,
            };
            match a.loc {
                Loc::Reg(_) => self.regs.entry(a.loc).or_default().push(booking),
                Loc::Mem { .. } => self.mem.push(booking),
            }
        }
        for (res, at, len) in hw_bookings(plan, t, self.mrf_banks, self.vmem) {
            self.hw.entry(res).or_default().book(at, len, id);
        }
    }

    // remove all plans that end before "now"
    pub fn retire(&mut self, now: u64) {
        let live = |b: &DataBooking| {
            b.t + u64::from(b.win.end().max(b.issue_busy_through.unwrap_or(0))) >= now
        };
        self.regs.retain(|_, bookings| {
            bookings.retain(live);
            !bookings.is_empty()
        });
        self.mem.retain(live);
        self.hw.retain(|_, tl| {
            tl.retire(now);
            !tl.0.is_empty()
        });
    }
}

// span a resource is taken, [start, end) keyed by start and tagged with their holder 
// spans never overlap
#[derive(Clone, Debug, Default)]
struct Timeline(BTreeMap<u64, (u64, InsnId)>);

impl Timeline {
    // the first span overlapping [at, at + len): its first cycle in the range, its end, its holder
    fn clash(&self, at: u64, len: u64) -> Option<(u64, u64, InsnId)> {
        let covering = self.0.range(..=at).next_back().filter(|&(_, &(end, _))| end > at);
        covering
            .or_else(|| self.0.range(at..at + len).next())
            .map(|(&start, &(end, holder))| (start.max(at), end, holder))
    }

    fn book(&mut self, at: u64, len: u64, id: InsnId) {
        debug_assert!(self.clash(at, len).is_none(), "cycle {at} booked twice");
        // a stream's rows land back to back: grow the holder's span instead of adding one
        if let Some((_, (end, holder))) = self.0.range_mut(..at).next_back()
            && *end == at
            && *holder == id
        {
            *end += len;
        } else {
            self.0.insert(at, (at + len, id));
        }
    }

    // forget spans that end at or before "now"
    fn retire(&mut self, now: u64) {
        // spans are in order, so only the last one starting by "now" can still be running
        let keep = match self.0.range(..=now).next_back() {
            Some((&start, &(end, _))) if end > now => start,
            _ => now + 1,
        };
        self.0 = self.0.split_off(&keep);
    }
}

// every (resource, first cycle, cycles) "plan" takes when issued at "t". an access takes each
// resource it goes through, and the MRF or VMEM bank it lands in (unless it comes over the bus:
// see Resource::Bus), once per row
fn hw_bookings(
    plan: &Plan,
    t: u64,
    mrf_banks: u8,
    vmem: VmemConfig,
) -> impl Iterator<Item = (Resource, u64, u64)> {
    let streams = plan.accesses.iter().flat_map(move |a| {
        let mrf_bank = Resource::mrf_bank_port(a.loc, a.write, mrf_banks);
        let bus = a.via.contains(&Resource::Bus);
        let vmem_bank = Resource::vmem_bank(a.loc, &vmem).filter(|_| !bus);
        a.via.iter().copied().chain(mrf_bank).chain(vmem_bank).flat_map(move |res| {
            // rows back to back make one span
            let (spans, len) = if a.win.stride == 1 { (1, a.win.rows) } else { (a.win.rows, 1) };
            (0..spans).map(move |r| (res, t + u64::from(a.win.first(r)), u64::from(len)))
        })
    });
    let holds = plan.holds.iter().map(move |h| (h.res, t + u64::from(h.at), u64::from(h.len)));
    streams.chain(holds)
}

// what "later" shares with "earlier": the first issue cycle at which "later" touches every shared
// row strictly after "earlier" is done with it, and the rows that set it
struct Clash {
    clear_from: u64,
    // later's row, and the earlier row it meets
    row: u32,
    earlier_row: u32,
}

// The rows two accesses share. When rows line up one to one, later's rows lo..=hi meet earlier's
// row + shift, and both sides are linear in the row, so the end rows decide. Otherwise compare
// later's first shared row against earlier's last, which is conservative.
enum Shared {
    Aligned { lo: u32, hi: u32, shift: i64 },
    Unaligned { row: u32, earlier_row: u32 },
}

fn shared(earlier: (Loc, &Window), later: (Loc, &Window)) -> Option<Shared> {
    match (earlier.0, later.0) {
        (Loc::Reg(a), Loc::Reg(b)) => (a == b).then(|| Shared::Aligned {
            lo: 0,
            hi: earlier.1.rows.min(later.1.rows) - 1,
            shift: 0,
        }),
        (
            Loc::Mem { mem: e_mem, start: e_start, len: e_len },
            Loc::Mem { mem: l_mem, start: l_start, len: l_len },
        ) => {
            // the bytes both touch; each access splits its range evenly across its rows
            let (lo, hi) = (e_start.max(l_start), (e_start + e_len).min(l_start + l_len));
            if e_mem != l_mem || lo >= hi {
                return None;
            }
            let e_row = e_len / u64::from(earlier.1.rows);
            let l_row = l_len / u64::from(later.1.rows);
            let row = |start: u64, size: u64, byte: u64| ((byte - start) / size) as u32;
            Some(if e_row == l_row && l_start.abs_diff(e_start) % l_row == 0 {
                Shared::Aligned {
                    lo: row(l_start, l_row, lo),
                    hi: row(l_start, l_row, hi - 1),
                    shift: (l_start as i64 - e_start as i64) / l_row as i64,
                }
            } else {
                let (row, earlier_row) = (row(l_start, l_row, lo), row(e_start, e_row, hi - 1));
                Shared::Unaligned { row, earlier_row }
            })
        }
        _ => None,
    }
}

fn clash(earlier_t: u64, earlier: (Loc, &Window), later: (Loc, &Window)) -> Option<Clash> {
    let meet = |row: u32, earlier_row: u32| {
        let done = earlier_t + u64::from(earlier.1.last(earlier_row)) + 1;
        Clash { clear_from: done.saturating_sub(u64::from(later.1.first(row))), row, earlier_row }
    };
    Some(match shared(earlier, later)? {
        Shared::Aligned { lo, hi, shift } => {
            let earlier_row = |r: u32| (i64::from(r) + shift) as u32;
            let (first, last) = (meet(lo, earlier_row(lo)), meet(hi, earlier_row(hi)));
            if last.clear_from > first.clear_from { last } else { first }
        }
        Shared::Unaligned { row, earlier_row } => meet(row, earlier_row),
    })
}

fn dep(earlier_write: bool, later_write: bool) -> Option<Dep> {
    match (earlier_write, later_write) {
        (false, false) => None,
        (true, false) => Some(Dep::Raw),
        (false, true) => Some(Dep::War),
        (true, true) => Some(Dep::Waw),
    }
}

fn push_structural(
    hazards: &mut Vec<Hazard>,
    res: Resource,
    cycle: u64,
    holder: Option<InsnId>,
    clear: u64,
) {
    for h in hazards.iter_mut() {
        if let Hazard::Structural { res: r, cycle: c, holder: o, clear_from } = h
            && *r == res
            && *o == holder
        {
            *c = (*c).min(cycle);
            *clear_from = (*clear_from).max(clear);
            return;
        }
    }
    hazards.push(Hazard::Structural { res, cycle, holder, clear_from: clear });
}

