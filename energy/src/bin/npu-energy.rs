use std::collections::BTreeMap;
use std::fmt::Write;
use std::fs::File;
use std::process::ExitCode;

use npu_energy::events::{Geometry, UNITS};
use npu_energy::fit::Fit;
use npu_energy::hook::{EnergyHook, Record, State};
use npu_energy::primitives::{BottomUp, Primitives};
use npu_model_rs::configs::{HardwareConfig, Selected};
use npu_model_rs::hardware::core::{Core, Interlocks, Stop};

const USAGE: &str = "usage: npu-energy program.bin --fit fit.json --primitives primitives.json \
                     [--trace out.csv] [--dram FILE@ADDR]... [--vmem FILE@OFFSET]... [--pc N] \
                     [--max-cycles N] [--interlocked] [--dump MNEMONIC=FILE]... [--dump-mxu1 FILE]";

#[derive(Default)]
struct Options {
    program: Option<String>,
    fit: Option<String>,
    primitives: Option<String>,
    trace: Option<String>,
    dram: Vec<(String, u64)>,
    vmem: Vec<(String, u64)>,
    pc: u32,
    max_cycles: Option<u64>,
    interlocked: bool,
    operand_dumps: Vec<(String, String)>,
    mxu1_dump: Option<String>,
}

fn number(text: &str) -> Option<u64> {
    let text = text.replace('_', "");
    match text.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

fn placed(arg: &str) -> Option<(String, u64)> {
    let (path, at) = arg.rsplit_once('@')?;
    Some((path.to_owned(), number(at)?))
}

fn parse() -> Option<Options> {
    let mut o = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--fit" => o.fit = Some(args.next()?),
            "--primitives" => o.primitives = Some(args.next()?),
            "--trace" => o.trace = Some(args.next()?),
            "--dram" => o.dram.push(placed(&args.next()?)?),
            "--vmem" => o.vmem.push(placed(&args.next()?)?),
            "--pc" => o.pc = u32::try_from(number(&args.next()?)?).ok()?,
            "--max-cycles" => o.max_cycles = Some(number(&args.next()?)?),
            "--interlocked" => o.interlocked = true,
            "--dump" => {
                let arg = args.next()?;
                let (mnemonic, path) = arg.split_once('=')?;
                o.operand_dumps.push((mnemonic.to_owned(), path.to_owned()));
            }
            "--dump-mxu1" => o.mxu1_dump = Some(args.next()?),
            flag if flag.starts_with('-') => return None,
            _ if o.program.is_none() => o.program = Some(arg),
            _ => return None,
        }
    }
    (o.program.is_some() && o.fit.is_some() && o.primitives.is_some()).then_some(o)
}

fn load_state(o: &Options, program: &str) -> Result<State, String> {
    let read = |path: &str| std::fs::read(path).map_err(|e| format!("{path}: {e}"));
    let mut state = Selected::state();
    state.write_pc(o.pc);
    state.write_imem(0, &read(program)?).map_err(|f| format!("{program}: {f}"))?;
    for (path, at) in &o.dram {
        state.write_dram(*at, &read(path)?).map_err(|f| format!("{path}: {f}"))?;
    }
    for (path, at) in &o.vmem {
        let at = usize::try_from(*at).map_err(|_| format!("{path}: VMEM offset {at:#x}"))?;
        state.write_vmem(at, &read(path)?).map_err(|f| format!("{path}: {f}"))?;
    }
    Ok(state)
}

fn trace(path: &str, names: &[String], records: &[Record]) -> Result<(), String> {
    let stats = |s: Option<[f64; 4]>| s.map_or(",,,".to_owned(), |f| f.map(|x| format!("{x:.5}")).join(","));
    let mut out = format!(
        "id,at,pc,mnemonic,{},f_sign,f_exp,f_man,f_sat,o_sign,o_exp,o_man,o_sat,lane_tog\n",
        names.join(",")
    );
    for r in records {
        let pj: Vec<String> = r.primitives.iter().map(|p| format!("{p:.4}")).collect();
        let lane = r.lane_toggles.map_or(String::new(), |t| format!("{t:.0}"));
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{},{lane}",
            r.id, r.at, r.pc, r.mnemonic, pj.join(","), stats(r.inputs), stats(r.outputs)
        );
    }
    std::fs::write(path, out).map_err(|e| format!("{path}: {e}"))
}

fn run(o: Options) -> Result<(), String> {
    let program = o.program.clone().expect("checked by parse");
    let fit = Fit::load(o.fit.as_deref().expect("checked by parse"), State::WIDTH as u32)?;
    let table = Primitives::load(o.primitives.as_deref().expect("checked by parse"))?;
    let (names, units) = (table.names.clone(), table.units.clone());

    let mut cfg = Selected::core();
    cfg.max_cycles = o.max_cycles;
    if o.interlocked {
        cfg.interlocks = Interlocks::ALL;
    }
    let geometry = Geometry { mxu_rows: cfg.mxu0.rows, line_bytes: cfg.vmem.line_bytes };
    let (clock_period, background) = (fit.clock_period, fit.background_watts);
    let (mut hook, records) = EnergyHook::new(fit, BottomUp::new(table), geometry);
    let create = |path: &str| File::create(path).map_err(|e| format!("{path}: {e}"));
    for (mnemonic, path) in &o.operand_dumps {
        hook.dump_operands(mnemonic.clone(), create(path)?);
    }
    if let Some(path) = &o.mxu1_dump {
        hook.dump_mxu1(create(path)?);
    }
    let mut core = Core::new(cfg, load_state(&o, &program)?);
    core.set_hook(Box::new(hook));
    let run = core.run();
    if let Stop::Error(e) = &run.stop {
        return Err(format!("schedule error: {e}"));
    }

    let records = records.borrow();
    let mut by_primitive = vec![0.0; names.len()];
    let mut bottom_up = [0.0; 10];
    let mut top_down = [0.0; 10];
    let mut unpriced = BTreeMap::new();
    for r in records.iter() {
        for (p, pj) in r.primitives.iter().enumerate() {
            by_primitive[p] += pj;
            bottom_up[units[p]] += pj * 1e-12;
        }
        for (u, j) in r.top_down.iter().enumerate() {
            top_down[u] += j;
        }
        let priced = r.primitives.iter().zip(&names).any(|(pj, n)| *pj != 0.0 && !n.starts_with("td."));
        if r.mnemonic.starts_with('v') && !priced {
            *unpriced.entry(r.mnemonic).or_insert(0) += 1;
        }
    }

    let seconds = run.cycles as f64 * clock_period;
    println!("{program}: {} cycles, {} instructions", run.cycles, records.len());
    println!("\n{:8} {:>14} {:>14} {:>14}", "uJ", "bottom-up", "top-down", "background");
    for (u, unit) in UNITS.iter().enumerate() {
        println!("{unit:8} {:14.4} {:14.4} {:14.4}", bottom_up[u] * 1e6, top_down[u] * 1e6, background[u] * seconds * 1e6);
    }
    let sum = |x: &[f64]| x.iter().sum::<f64>() * 1e6;
    println!("{:8} {:14.4} {:14.4} {:14.4}", "total", sum(&bottom_up), sum(&top_down), background.iter().sum::<f64>() * seconds * 1e6);
    println!("\n{:16} {:>16}", "nJ", "bottom-up");
    for (name, pj) in names.iter().zip(&by_primitive) {
        println!("{name:16} {:16.6}", pj * 1e-3);
    }
    if !unpriced.is_empty() {
        println!("\nunpriced vector instructions: {unpriced:?}");
    }
    if let Some(path) = &o.trace {
        trace(path, &names, &records)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let Some(options) = parse() else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
