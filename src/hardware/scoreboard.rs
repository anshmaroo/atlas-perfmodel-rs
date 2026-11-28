
// tracks and "arbitrates" claimable resources. only exists as perfmodel bookkeeping mechanism
// checks, based on existing resource claims, whether a new plan will fit

// does this based on two rules, data hazards (row by row for optimal scheduling) and structural
// hazards (resources can only be claimed one at a time, no simultaneous access)


use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::hardware::exu::{Loc, Plan, Resource, Window};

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
    // live accesses per location in program order
    data: HashMap<Loc, Vec<DataBooking>>,
    // when each resource is taken
    hw: HashMap<Resource, Timeline>,
    mrf_banks: u8,
}

// a committed access kept for later data checks
#[derive(Clone, Copy, Debug)]
struct DataBooking {
    id: InsnId,
    // issue cycle, window is relative to it
    t: u64,
    write: bool,
    win: Window,
}

impl Scoreboard {
    pub fn new(mrf_banks: u8) -> Self {
        assert!(mrf_banks > 0, "the MRF has at least one bank");
        Self { data: HashMap::new(), hw: HashMap::new(), mrf_banks }
    }

    // everything the proposed instruction's "plan" would clash with if issued at "t"
    // does not check for intra-plan hazards
    pub fn conflicts(&self, plan: &Plan, t: u64) -> Vec<Hazard> {
        let mut hazards = Vec::new();
        for a in &plan.accesses {
            for b in self.data.get(&key(a.loc)).into_iter().flatten() {
                let Some(dep) = dep(b.write, a.write) else { continue };
                let (clear_from, row) = clear_from(b.t, &b.win, &a.win);
                if t < clear_from {
                    hazards.push(Hazard::Data {
                        loc: a.loc,
                        row,
                        dep,
                        earlier: Some(b.id),
                        at: t + u64::from(a.win.first(row)),
                        until: b.t + u64::from(b.win.last(row)),
                        clear_from,
                    });
                }
            }
        }
        for (res, at, len) in hw_bookings(plan, t, self.mrf_banks) {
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
            // every read of the location and any write before this one
            let earlier = (plan.accesses.iter().enumerate())
                .filter(|&(j, e)| e.loc == w.loc && (!e.write || j < i));
            for (_, e) in earlier {
                let (clear_from, row) = clear_from(0, &e.win, &w.win);
                // an instruction takes its operands before its result lands, so it may write a
                // row in the cycle it reads it ("addi x1, x1, 1"), but not before
                let latest = if e.write { 0 } else { 1 };
                if clear_from > latest {
                    hazards.push(Hazard::Data {
                        loc: w.loc,
                        row,
                        dep: if e.write { Dep::Waw } else { Dep::War },
                        earlier: None,
                        at: u64::from(w.win.first(row)),
                        until: u64::from(e.win.last(row)),
                        clear_from: u64::MAX,
                    });
                }
            }
        }
        let mut taken: HashMap<Resource, Timeline> = HashMap::new();
        for (res, at, len) in hw_bookings(plan, 0, self.mrf_banks) {
            let tl = taken.entry(res).or_default();
            match tl.clash(at, len) {
                Some((cycle, _, _)) => push_structural(&mut hazards, res, cycle, None, u64::MAX),
                None => tl.book(at, len, 0),
            }
        }
        hazards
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
    // the hardware picks the first plan whose hardware is free (alternatives differ only in
    // hardware, like which port or slot), else the first plan, and issues unless one of that
    // plan's hazards stalls. Hazards that don't stall are left for the caller.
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
            let booking = DataBooking { id, t, write: a.write, win: a.win };
            self.data.entry(key(a.loc)).or_default().push(booking);
        }
        for (res, at, len) in hw_bookings(plan, t, self.mrf_banks) {
            self.hw.entry(res).or_default().book(at, len, id);
        }
    }

    // remove all plans that end before "now"
    pub fn retire(&mut self, now: u64) {
        self.data.retain(|_, bookings| {
            bookings.retain(|b| b.t + u64::from(b.win.end()) >= now);
            !bookings.is_empty()
        });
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

// Every (resource, first cycle, cycles) "plan" takes when issued at "t"
fn hw_bookings(plan: &Plan, t: u64, mrf_banks: u8) -> impl Iterator<Item = (Resource, u64, u64)> {
    let streams = plan.accesses.iter().flat_map(move |a| {
        let bank = Resource::mrf_bank_port(a.loc, a.write, mrf_banks);
        a.via.iter().copied().chain(bank).flat_map(move |res| {
            // rows back to back make one span
            let (spans, len) = if a.win.stride == 1 { (1, a.win.rows) } else { (a.win.rows, 1) };
            (0..spans).map(move |r| (res, t + u64::from(a.win.first(r)), u64::from(len)))
        })
    });
    let holds = plan.holds.iter().map(move |h| (h.res, t + u64::from(h.at), u64::from(h.len)));
    streams.chain(holds)
}

// first issue cycle at which "later" touches every row it shares with "earlier" 
// after "earlier" is done with it, and the row that sets it
fn clear_from(earlier_t: u64, earlier: &Window, later: &Window) -> (u64, u32) {
    let need = |r: u32| {
        (earlier_t + u64::from(earlier.last(r)) + 1).saturating_sub(u64::from(later.first(r)))
    };
    let last = earlier.rows.min(later.rows) - 1;
    if need(last) > need(0) { (need(last), last) } else { (need(0), 0) }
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

// registers are looked up exactly
fn key(loc: Loc) -> Loc {
    match loc {
        Loc::Reg(_) => loc,
        Loc::Mem { .. } => unimplemented!("the scoreboard doesn't track memory ranges yet"),
    }
}
