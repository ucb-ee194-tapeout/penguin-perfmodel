// The issue stage: an instruction's unit plans it, the scoreboard checks the plans, and the
// interlock policy decides whether a hazard stalls issue or is a schedule error

use std::fmt;

use crate::hardware::alu::{AluConfig, ScalarUnit};
use crate::hardware::dma::{DmaConfig, DmaUnit};
use crate::hardware::exu::{
    ExecutionUnit, FunctionalModel, Loc, Memory, Plan, PlanError, Resource,
};
use crate::hardware::fetch::{FetchConfig, InstructionFetch};
use crate::hardware::lsu::{LoadStoreUnit, LsuConfig};
use crate::hardware::mxu::{MatrixUnit, MxuConfig};
use crate::hardware::scoreboard::{Hazard, InsnId, Scoreboard};
use crate::hardware::trace::{self, Traced};
use crate::hardware::vmem::VmemConfig;
use crate::hardware::vpu::{VectorUnit, VpuConfig};
use crate::hardware::xlu::{CrossLaneUnit, XluConfig};
use crate::isa::arch_state::{Fault, HaltCause};
use crate::isa::{Exu, Instruction, Mxu};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interlocks {
    pub data: bool,
    pub structural: bool,
}

impl Interlocks {
    // statically scheduled: nothing waits
    pub const NONE: Self = Self { data: false, structural: false };
    pub const ALL: Self = Self { data: true, structural: true };

    pub fn stalls(&self, hazard: &Hazard) -> bool {
        match hazard {
            Hazard::Data { .. } => self.data,
            Hazard::Structural { .. } => self.structural,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreConfig {
    pub mrf_banks: u8,
    pub vmem: VmemConfig,
    pub interlocks: Interlocks,
    // record each instruction's stages for event tracing
    pub trace: bool,
    // stop before issuing anything at or past this cycle, as the reference model's --max-cycles
    pub max_cycles: Option<u64>,
    // the core clock in GHz for DRAM timing
    pub clock_ghz: f64,
    pub fetch: FetchConfig,
    pub alu: AluConfig,
    pub mxu0: MxuConfig,
    pub mxu1: MxuConfig,
    pub vpu: VpuConfig,
    pub xlu: XluConfig,
    pub lsu: LsuConfig,
    pub dma: DmaConfig,
}

impl CoreConfig {
    // statically scheduled
    pub fn default(rows: u32) -> Self {
        Self {
            mrf_banks: 32,
            vmem: VmemConfig::default(),
            interlocks: Interlocks::NONE,
            trace: false,
            max_cycles: None,
            clock_ghz: 0.5,
            fetch: FetchConfig::default(),
            alu: AluConfig::default(),
            mxu0: MxuConfig::default(Mxu::Mxu0, rows),
            mxu1: MxuConfig::default(Mxu::Mxu1, rows),
            vpu: VpuConfig::default(rows),
            xlu: XluConfig::default(rows),
            lsu: LsuConfig::default(rows),
            dma: DmaConfig::default(),
        }
    }
}

// one issued instruction
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Issued {
    pub id: InsnId,
    // word address
    pub pc: u32,
    pub insn: Instruction,
    // first cycle it could have issued, and the cycle it did: the difference is a stall
    pub wanted: u64,
    pub at: u64,
    // which of its unit's plans it took, e.g. read port 1 or port 0
    pub plan: usize,
    // last cycle it uses anything
    pub done: u64,
    // where it sent control, if it's a taken branch or a jump
    pub target: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaTransfer {
    pub load: bool,
    pub mem: Memory,
    pub addr: u64,
    pub vmem: u64,
    pub bytes: u64,
    pub cycle: u64,
}

// a program's schedule
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub issued: Vec<Issued>,
    pub dma: Vec<DmaTransfer>,
    // cycles from reset until everything is done
    pub cycles: u64,
    pub stop: Stop,
}

impl Run {
    pub fn into_result(self) -> Result<Run, ScheduleError> {
        match self.stop {
            Stop::Error(error) => Err(error),
            _ => Ok(self),
        }
    }
}

// why a run stopped
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    // an ecall or ebreak issued, or the next instruction was illegal (as past the end of a
    // program, where IMEM reads zero)
    Halt(HaltCause),
    // the next instruction would have issued at or past `max_cycles`
    MaxCycles,
    // an instruction couldn't issue
    Error(ScheduleError),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    // a branch or jump in a taken branch's delay slot, which the hardware treats as illegal
    DelaySlot { id: InsnId, insn: Instruction },
    // the functional model faulted: an access the hardware asserts on
    Fault { id: InsnId, insn: Instruction, fault: Fault },
    // its unit can't plan it: an address the hardware rejects
    Plan { id: InsnId, insn: Instruction, error: PlanError },
    // every plan clashes with itself: operands the hardware can't serve (the first plan's
    // clashes)
    IllegalOperands { id: InsnId, insn: Instruction, hazards: Vec<Hazard> },
    // issued at `at` with hazards nothing waits for
    Hazards { id: InsnId, insn: Instruction, at: u64, hazards: Vec<Hazard> },
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |hazards: &[Hazard]| {
            hazards.iter().map(Hazard::to_string).collect::<Vec<_>>().join("; ")
        };
        match self {
            Self::DelaySlot { id, insn } => write!(f, "#{id} {insn}: control flow in a delay slot"),
            Self::Fault { id, insn, fault } => write!(f, "#{id} {insn}: {fault}"),
            Self::Plan { id, insn, error } => write!(f, "#{id} {insn}: {error}"),
            Self::IllegalOperands { id, insn, hazards } => {
                write!(f, "#{id} {insn}: operands clash with each other: {}", list(hazards))
            }
            Self::Hazards { id, insn, at, hazards } => {
                write!(f, "#{id} {insn} at cycle {at}: {}", list(hazards))
            }
        }
    }
}

impl std::error::Error for ScheduleError {}

pub struct Core<F> {
    cfg: CoreConfig,
    fetch: InstructionFetch,
    alu: ScalarUnit,
    mxu0: MatrixUnit,
    mxu1: MatrixUnit,
    vpu: VectorUnit,
    xlu: CrossLaneUnit,
    lsu: LoadStoreUnit,
    dma: DmaUnit,
    sb: Scoreboard,
    // architectural state, as of the last issued instruction
    state: F,
    // first cycle the next instruction may issue
    next_issue: u64,
    next_id: InsnId,
    // why the current run stopped, once it has
    stop: Option<Stop>,
    // every issued instruction's stages, for the pipeline trace
    trace: Vec<Traced>,
    transfers: Vec<DmaTransfer>,
    hook: Option<Box<dyn IssueHook<F>>>,
}

// observes each issued instruction just before and after the functional model executes it
pub trait IssueHook<F> {
    fn reset(&mut self) {}
    fn before(&mut self, _id: InsnId, _pc: u32, _insn: &Instruction, _plan: &Plan, _at: u64, _state: &F) {}
    fn after(&mut self, _id: InsnId, _pc: u32, _insn: &Instruction, _plan: &Plan, _at: u64, _state: &F) {}
}

impl<F: FunctionalModel> Core<F> {
    pub fn new(cfg: CoreConfig, state: F) -> Self {
        Self {
            cfg,
            fetch: InstructionFetch::new(cfg.fetch),
            alu: ScalarUnit::new(cfg.alu),
            mxu0: MatrixUnit::new(Mxu::Mxu0, cfg.mxu0),
            mxu1: MatrixUnit::new(Mxu::Mxu1, cfg.mxu1),
            vpu: VectorUnit::new(cfg.vpu),
            xlu: CrossLaneUnit::new(cfg.xlu),
            lsu: LoadStoreUnit::new(cfg.lsu, cfg.vmem),
            dma: DmaUnit::new(cfg.dma, cfg.vmem, cfg.clock_ghz),
            sb: Scoreboard::new(cfg.mrf_banks, cfg.vmem),
            state,
            next_issue: 0,
            next_id: 0,
            stop: None,
            trace: Vec::new(),
            transfers: Vec::new(),
            hook: None,
        }
    }

    pub fn set_hook(&mut self, hook: Box<dyn IssueHook<F>>) {
        self.hook = Some(hook);
    }

    // the stages of every instruction the last run issued; empty unless `CoreConfig::trace`
    pub fn trace(&self) -> &[Traced] {
        &self.trace
    }

    pub fn state(&self) -> &F {
        &self.state
    }

    // to load a program, preload memory or set the PC before a run
    pub fn state_mut(&mut self) -> &mut F {
        &mut self.state
    }

    // runs the program in the architectural state's IMEM from its PC until it stops, for whatever
    // reason: an error ends the run with what issued before it
    pub fn run(&mut self) -> Run {
        self.reset();
        let issued: Vec<Issued> = std::iter::from_fn(|| self.step()).collect();
        let cycles = issued.iter().map(|i| i.done + 1).max().unwrap_or(0);
        let cycles = self.cfg.max_cycles.map_or(cycles, |max| cycles.min(max));
        let stop = self.stop.take().expect("a run stops for a reason");
        Run { issued, dma: std::mem::take(&mut self.transfers), cycles, stop }
    }

    // restarts timing from cycle 0
    fn reset(&mut self) {
        self.fetch = InstructionFetch::new(self.cfg.fetch);
        self.sb = Scoreboard::new(self.cfg.mrf_banks, self.cfg.vmem);
        // restart the DMA's random DRAM timing so a run is reproducible
        self.dma = DmaUnit::new(self.cfg.dma, self.cfg.vmem, self.cfg.clock_ghz);
        (self.next_issue, self.next_id, self.stop) = (0, 0, None);
        self.trace.clear();
        if let Some(hook) = self.hook.as_mut() {
            hook.reset();
        }
    }

    // fetches and issues the next instruction
    // None once the run has stopped, with "stop" saying why
    fn step(&mut self) -> Option<Issued> {
        // nothing issues before it's ready, and an illegal word halts the core as it would issue
        if self.stop.is_some() || self.out_of_cycles(self.fetch.ready()) {
            return None;
        }
        let pc = self.state.pc();
        let Some(insn) = self.state.fetch() else {
            self.stop = Some(Stop::Halt(HaltCause::Illegal));
            return None;
        };
        self.issue(pc, insn).unwrap_or_else(|error| {
            self.stop = Some(Stop::Error(error));
            None
        })
    }

    // issues "insn", from word address "pc", as early as the interlocks allow
    fn issue(&mut self, pc: u32, insn: Instruction) -> Result<Option<Issued>, ScheduleError> {
        let (id, ready) = (self.next_id, self.fetch.ready());
        if self.fetch.in_delay_slot() && transfers_control(&insn) {
            return Err(ScheduleError::DelaySlot { id, insn });
        }
        let all = (self.unit(insn.spec().exu).plan(&insn, &self.state))
            .map_err(|error| ScheduleError::Plan { id, insn, error })?;
        let legal: Vec<usize> =
            (0..all.len()).filter(|&i| self.sb.self_conflicts(&all[i]).is_empty()).collect();
        if legal.is_empty() {
            let hazards = self.sb.self_conflicts(&all[0]);
            return Err(ScheduleError::IllegalOperands { id, insn, hazards });
        }
        let plans: Vec<Plan> = legal.iter().map(|&i| all[i].clone()).collect();

        // ecall and ebreak halt as they reach issue, without waiting out a delay
        let halt = halt(&insn);
        let wanted = if halt.is_some() { ready } else { ready.max(self.next_issue) };
        // dma.wait holds issue until its channel is free, whatever the interlock policy
        let fence = match insn {
            Instruction::DmaWait { ch } => self.sb.free_from(Resource::DmaChannel(ch.idx())),
            _ => 0,
        };
        let interlocks = self.cfg.interlocks;
        let (at, i) = self.sb.earliest(&plans, wanted.max(fence), |h| interlocks.stalls(h));
        if self.out_of_cycles(at) {
            return Ok(None);
        }
        let hazards = self.sb.conflicts(&plans[i], at);
        if !hazards.is_empty() {
            return Err(ScheduleError::Hazards { id, insn, at, hazards });
        }
        if let Some(hook) = self.hook.as_mut() {
            hook.before(id, pc, &insn, &plans[i], at, &self.state);
        }
        // the functional model runs at issue so later instructions see this one's results
        let target = (self.state.execute(&insn, pc))
            .map_err(|fault| ScheduleError::Fault { id, insn, fault })?;
        if let Some(hook) = self.hook.as_mut() {
            hook.after(id, pc, &insn, &plans[i], at, &self.state);
        }
        assert!(target.is_none() || transfers_control(&insn), "{insn} can't redirect control");
        let plan = self.unit(insn.spec().exu).settle(&insn, plans[i].clone(), at);
        if self.cfg.trace {
            let fetched = ready.saturating_sub(u64::from(self.cfg.fetch.latency));
            let stages = trace::stages(&insn, &plan, fetched, ready, at);
            self.trace.push(Traced { id, pc, insn, stages });
        }
        self.transfers.extend(transfer(&insn, &plan, at));
        self.sb.commit(&plan, at, id);
        self.sb.retire(at);
        let next = self.fetch.issued(pc, at, target);
        self.state.set_pc(next);

        let delay = delay(&insn);
        self.next_issue = at + 1 + delay;
        self.next_id += 1;
        self.stop = halt.map(Stop::Halt);
        let done = at + u64::from(plan.end()).max(delay);
        Ok(Some(Issued { id, pc, insn, wanted, at, plan: legal[i], done, target }))
    }

    // stops the run if cycle "at" is at or past `max_cycles`
    fn out_of_cycles(&mut self, at: u64) -> bool {
        let out = self.cfg.max_cycles.is_some_and(|max| at >= max);
        if out {
            self.stop = Some(Stop::MaxCycles);
        }
        out
    }

    fn unit(&self, exu: Exu) -> &dyn ExecutionUnit {
        match exu {
            Exu::Scalar => &self.alu,
            Exu::Vector => &self.vpu,
            Exu::MatrixSystolic => &self.mxu0,
            Exu::MatrixInner => &self.mxu1,
            Exu::Xlu => &self.xlu,
            Exu::Lsu => &self.lsu,
            Exu::Dma => &self.dma,
        }
    }
}

// cycles "insn" holds issue after itself: after "delay n" issues, the next instruction waits n
// more cycles
fn delay(insn: &Instruction) -> u64 {
    match *insn {
        Instruction::Delay { imm } => u64::from(imm.zext()),
        _ => 0,
    }
}

// why "insn" halts the core, if it does
fn halt(insn: &Instruction) -> Option<HaltCause> {
    match insn {
        Instruction::Ecall {} => Some(HaltCause::Ecall),
        Instruction::Ebreak {} => Some(HaltCause::Ebreak),
        _ => None,
    }
}

fn transfers_control(insn: &Instruction) -> bool {
    use Instruction as I;
    matches!(
        insn,
        I::Beq { .. }
            | I::Bne { .. }
            | I::Blt { .. }
            | I::Bge { .. }
            | I::Bltu { .. }
            | I::Bgeu { .. }
            | I::Jal { .. }
            | I::Jalr { .. }
    )
}

fn transfer(insn: &Instruction, plan: &Plan, at: u64) -> Option<DmaTransfer> {
    let load = match insn {
        Instruction::DmaLoad { .. } => true,
        Instruction::DmaStore { .. } => false,
        _ => return None,
    };
    let side = |bus: bool| {
        plan.accesses.iter().find_map(|a| match a.loc {
            Loc::Mem { mem, start, len } if a.bus_addr.is_some() == bus => {
                Some((mem, a.bus_addr.unwrap_or(start), len))
            }
            _ => None,
        })
    };
    let ((mem, addr, bytes), (_, vmem, _)) = (side(true)?, side(false)?);
    Some(DmaTransfer { load, mem, addr, vmem, bytes, cycle: at })
}
