//   cargo run                                built-in example program
//   cargo run -- program.bin                 raw little-endian instruction words, into IMEM at 0
//   cargo run -- [program.bin] --interlocked stall on hazards instead of reporting them
//   cargo run -- [program.bin] -o trace.log  also write a pipeline trace (Kanata, for Konata)
//   cargo run -- [program.bin] --json out.json  also write the results as JSON
//   cargo run -- [program.bin] --max-cycles N  stop before issuing at or past cycle N
//   cargo run -- [program.bin] --pc N        start at word address N instead of 0
//   cargo run -- [program.bin] --seed N      start the registers and MXU buffers at random,
//                                            seeded by N, instead of zero (x0 stays zero)
//   cargo run -- [program.bin] --dram FILE@ADDR  preload a file's bytes at a DRAM physical address
//   cargo run -- [program.bin] --vmem FILE@OFFSET  preload a file's bytes at a VMEM byte offset
//   cargo run -- [program.bin] --dump-dram FILE@ADDR:LEN  after the run, write LEN bytes of DRAM
//                                            from a physical address to a file
//   cargo run -- [program.bin] --dump-vmem FILE@OFFSET:LEN  after the run, write LEN bytes of VMEM
//                                            from a byte offset to a file
//   NPU_CONFIG=name cargo run -- ...         build for another configuration
//   cargo run --features rtl-numerics -- ... compute as the RTL does, bit for bit, not as PyTorch
//
// --dram, --vmem, --dump-dram and --dump-vmem repeat; numbers are decimal or 0x hex.

use std::fmt::Write;
use std::process::ExitCode;
use std::time::Instant;

use npu_model_rs::configs::{self, HardwareConfig, Selected};
use npu_model_rs::hardware::core::{Core, Interlocks, Run, Stop};
use npu_model_rs::hardware::dram::splitmix64;
use npu_model_rs::hardware::exu::Memory;
use npu_model_rs::isa::arch_state::HaltCause;
use npu_model_rs::isa::numerics;
use npu_model_rs::isa::{Imm12, Instruction as I, Mnemonic, acc, e, m, mp, w};
use npu_model_rs::stats::{Stats, UNITS};
use tch::{Kind, Tensor};

type State = <Selected as HardwareConfig>::State;

const USAGE: &str = "usage: npu-model-rs [program.bin] [--interlocked] [-o|--output trace.log] \
                     [--json out.json] [--max-cycles N] [--pc N] [--seed N] \
                     [--dram FILE@ADDR]... [--vmem FILE@OFFSET]... [--dump-dram FILE@ADDR:LEN]... \
                     [--dump-vmem FILE@OFFSET:LEN]...";

fn main() -> ExitCode {
    let usage = || {
        eprintln!("{USAGE}");
        ExitCode::FAILURE
    };
    let (mut interlocks, mut max_cycles, mut pc, mut seed) = (Interlocks::NONE, None, 0, None);
    let (mut trace_path, mut json_path) = (None, None);
    let (mut dram, mut vmem, mut paths) = (Vec::new(), Vec::new(), Vec::new());
    let mut dumps = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--interlocked" => interlocks = Interlocks::ALL,
            "--max-cycles" => match args.next().as_deref().and_then(number) {
                Some(n) => max_cycles = Some(n),
                None => return usage(),
            },
            "--pc" => match args.next().as_deref().and_then(number).map(u32::try_from) {
                Some(Ok(n)) => pc = n,
                _ => return usage(),
            },
            "--seed" => match args.next().as_deref().and_then(number) {
                Some(n) => seed = Some(n),
                None => return usage(),
            },
            "--dram" => match args.next().as_deref().and_then(preload) {
                Some(at) => dram.push(at),
                None => return usage(),
            },
            "--vmem" => match args.next().as_deref().and_then(preload) {
                Some(at) => vmem.push(at),
                None => return usage(),
            },
            "--dump-dram" => match args.next().and_then(|arg| dump(Memory::Dram, &arg)) {
                Some(range) => dumps.push(range),
                None => return usage(),
            },
            "--dump-vmem" => match args.next().and_then(|arg| dump(Memory::Vmem, &arg)) {
                Some(range) => dumps.push(range),
                None => return usage(),
            },
            "-o" | "--output" => match args.next() {
                Some(path) => trace_path = Some(path),
                None => return usage(),
            },
            "--json" => match args.next() {
                Some(path) => json_path = Some(path),
                None => return usage(),
            },
            flag if flag.starts_with('-') => return usage(),
            _ => paths.push(arg),
        }
    }
    if paths.len() > 1 {
        return usage();
    }
    let program = match paths.first() {
        Some(path) => match load(path) {
            Ok(program) => program,
            Err(err) => {
                eprintln!("{path}: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => example(),
    };
    let mut state = Selected::state();
    if let Some(seed) = seed {
        seed_registers(&mut state, seed);
    }
    state.write_pc(pc);
    if let Err(err) = preload_memory(&mut state, &program, &dram, &vmem) {
        eprintln!("{err}");
        return ExitCode::FAILURE;
    }

    let rule = "=".repeat(60);
    println!("{rule}\nNPU Performance Model - Simulation\n{rule}\n");
    println!("ISA loaded with {} operations", Mnemonic::COUNT);
    println!("Program loaded with {} instructions", program.len() / 4);
    println!("\nHardware configured:");
    let (config, numerics, w) = (configs::NAME, numerics::NAME, State::WIDTH);
    println!("  - Configuration: {config} (tile {w}x{w}, {numerics} numerics)");
    println!("  - Fetch width: 1 instruction/cycle (in-order)");
    let units: Vec<String> = UNITS.iter().map(|(_, ty, name)| format!("'{ty}({name})'")).collect();
    println!("  - Execution units: [{}]", units.join(", "));
    println!("  - Bypass runtime errors: False");
    let rule = "-".repeat(60);
    println!("\n{rule}\nRunning simulation...\n{rule}");

    let mut cfg = Selected::core();
    (cfg.interlocks, cfg.trace, cfg.max_cycles) = (interlocks, trace_path.is_some(), max_cycles);
    let mut core = Core::new(cfg, state);
    let start = Instant::now();
    let run = core.run();
    let wall_seconds = start.elapsed().as_secs_f64();
    let stats = run.stats();
    let mut status = ExitCode::SUCCESS;
    match &run.stop {
        Stop::Error(err) => {
            eprintln!("schedule error: {err}");
            status = ExitCode::FAILURE;
        }
        _ => report(&stats, core.state()),
    }
    if let Err(err) = dump_memory(core.state(), &dumps) {
        eprintln!("{err}");
        return ExitCode::FAILURE;
    }
    if let Some(path) = json_path {
        let name = paths.first().map_or("(built-in example)", String::as_str);
        let json = json(name, &run, &stats, core.state().read_pc(), wall_seconds);
        if let Err(err) = std::fs::write(&path, json) {
            eprintln!("{path}: {err}");
            return ExitCode::FAILURE;
        }
        println!("\nResults written to: {path}");
    }
    if let Some(path) = trace_path {
        let log = npu_model_rs::hardware::trace::kanata(core.trace());
        if let Err(err) = std::fs::write(&path, log) {
            eprintln!("{path}: {err}");
            return ExitCode::FAILURE;
        }
        println!("\nTrace written to: {path}");
        println!("Open with Konata (https://github.com/shioyadan/Konata)");
    }
    status
}

// a number, decimal or 0x hex, with optional _ separators
fn number(text: &str) -> Option<u64> {
    let text = text.replace('_', "");
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

// FILE@ADDR: a file to preload and where
fn preload(arg: &str) -> Option<(String, u64)> {
    let (path, at) = arg.rsplit_once('@')?;
    Some((path.to_owned(), number(at)?))
}

// FILE@ADDR:LEN: a file to dump a memory's bytes into, where they start, and how many
fn dump(memory: Memory, arg: &str) -> Option<(Memory, String, u64, u64)> {
    let (path, range) = arg.rsplit_once('@')?;
    let (at, len) = range.split_once(':')?;
    Some((memory, path.to_owned(), number(at)?, number(len)?))
}

fn seed_registers(state: &mut State, seed: u64) {
    let mut draws = seed;
    for rd in 1..32 {
        state.write_xrf(rd, splitmix64(&mut draws) as u32);
    }
    for rd in 0..32 {
        state.write_erf(rd, splitmix64(&mut draws) as u32);
    }
    let width = State::WIDTH as i64;
    let mut random = |kind: Kind| {
        let len = State::WIDTH * State::WIDTH * kind.elt_size_in_bytes();
        let bytes: Vec<u8> = (0..len).map(|_| splitmix64(&mut draws) as u8).collect();
        Tensor::from_slice(&bytes).view_dtype(kind).reshape([width, width])
    };
    for reg in 0..64 {
        state.tensors_mut().write(reg, random(Kind::Uint8));
    }
    for mxu in 0..2 {
        for slot in 0..2 {
            state.write_weights(mxu, slot, random(Kind::Uint8));
            state.write_acc(mxu, slot, random(Kind::BFloat16));
        }
    }
}

// the program at IMEM word 0 and each file's bytes at its DRAM physical address or VMEM byte
// offset
fn preload_memory(
    state: &mut State,
    program: &[u8],
    dram: &[(String, u64)],
    vmem: &[(String, u64)],
) -> Result<(), String> {
    state.write_imem(0, program).map_err(|fault| format!("program: {fault}"))?;
    let read = |path: &str| std::fs::read(path).map_err(|err| format!("{path}: {err}"));
    for (path, at) in dram {
        state.write_dram(*at, &read(path)?).map_err(|fault| format!("{path}: {fault}"))?;
    }
    for (path, at) in vmem {
        let at = usize::try_from(*at).map_err(|_| format!("{path}: VMEM offset {at:#x}"))?;
        state.write_vmem(at, &read(path)?).map_err(|fault| format!("{path}: {fault}"))?;
    }
    Ok(())
}

// each dump's bytes, from DRAM at a physical address or VMEM at a byte offset, into its file
fn dump_memory(state: &State, dumps: &[(Memory, String, u64, u64)]) -> Result<(), String> {
    for (memory, path, at, len) in dumps {
        let bytes = match memory {
            Memory::Dram => state.read_dram(*at, *len as usize),
            Memory::Vmem => state.read_vmem(*at as usize, *len as usize).map(<[u8]>::to_vec),
        };
        let bytes = bytes.map_err(|fault| format!("{path}: {fault}"))?;
        std::fs::write(path, bytes).map_err(|err| format!("{path}: {err}"))?;
        println!("\n{memory} [{at:#x}..{:#x}) written to: {path}", at + len);
    }
    Ok(())
}

// The reference model's summary
fn report(stats: &Stats, state: &State) {
    println!("\nSimulation Complete!");
    println!("\n{:<30} {:>15}", "Metric", "Value");
    println!("{}", "-".repeat(45));
    println!("{:<30} {:>15}", "Total Cycles", stats.cycles);
    println!("{:<30} {:>15}", "Instructions Completed", stats.instructions);
    println!("{:<30} {:>15.3}", "IPC (Instr per Cycle)", stats.ipc);
    println!("{:<30} {:>15}", "Suppressed Runtime Errors", 0);

    println!("\nExecution Unit Utilization");
    println!("{}", "-".repeat(45));
    for unit in &stats.units {
        println!("  {}:", unit.name);
        println!("    Instructions: {}", unit.instructions);
        println!("    Busy Cycles:  {}", unit.busy_cycles);
        println!("    Utilization:  {:.1}%", 100.0 * unit.utilization);
    }

    println!("\nFinal register contents");
    let xrf: Vec<u32> = (0..32).map(|r| state.read_xrf(r)).collect();
    println!("XRF: {xrf:?}");
    for reg in 0..2 {
        let bytes = state.tensors().read(reg).view_dtype(Kind::Uint8).flatten(0, -1);
        let bytes = Vec::<u8>::try_from(bytes).expect("a register's bytes");
        println!("MRF[{reg}]: {}", torch_uint8(&bytes));
    }
    println!("\n{}", "=".repeat(60));
}

// The results as JSON: the reference model's fields (as its gen_long_kernels writes them), plus
// how the run stopped, its error if any, and the final PC
fn json(program: &str, run: &Run, stats: &Stats, pc: u32, wall_seconds: f64) -> String {
    let null = || "null".to_owned();
    let (stop, halt, error) = match &run.stop {
        Stop::Halt(cause) => ("halt", quoted(halt_name(*cause)), null()),
        Stop::MaxCycles => ("max_cycles", null(), null()),
        Stop::Error(err) => ("error", null(), quoted(&err.to_string())),
    };
    let utilization: Vec<String> = (stats.units.iter())
        .map(|unit| format!("    {}: {:.4}", quoted(unit.name), unit.utilization))
        .collect();
    let dma: Vec<String> = (run.dma.iter())
        .map(|t| {
            let op = if t.load { "load" } else { "store" };
            let (mem, addr, vmem, bytes, cycle) = (t.mem, t.addr, t.vmem, t.bytes, t.cycle);
            format!(
                "    {{\"op\": \"{op}\", \"mem\": \"{mem}\", \"addr\": {addr}, \"vmem\": {vmem}, \
                 \"bytes\": {bytes}, \"cycle\": {cycle}}}"
            )
        })
        .collect();
    let dma = if dma.is_empty() { "[]".to_owned() } else { format!("[\n{}\n  ]", dma.join(",\n")) };
    let fields = [
        ("program", quoted(program)),
        ("hardware", quoted(configs::NAME)),
        ("numerics", quoted(numerics::NAME)),
        ("tile", State::WIDTH.to_string()),
        ("cycles", stats.cycles.to_string()),
        ("instructions", stats.instructions.to_string()),
        ("halt", halt),
        ("stop", quoted(stop)),
        ("error", error),
        ("pc", pc.to_string()),
        ("wall_seconds", format!("{wall_seconds:.3}")),
        ("utilization", format!("{{\n{}\n  }}", utilization.join(",\n"))),
        ("dma", dma),
    ];
    let fields: Vec<String> = fields.iter().map(|(k, v)| format!("  {}: {v}", quoted(k))).collect();
    format!("{{\n{}\n}}\n", fields.join(",\n"))
}

// the reference model's name for a halt cause
fn halt_name(cause: HaltCause) -> &'static str {
    match cause {
        HaltCause::Illegal => "illegal",
        HaltCause::Ecall => "ecall",
        HaltCause::Ebreak => "ebreak",
    }
}

// "text" as a JSON string
fn quoted(text: &str) -> String {
    let mut out = String::from('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if c.is_control() => write!(out, "\\u{:04x}", u32::from(c)).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// a flat uint8 tensor as PyTorch prints it: over 1000 elements, the first and last three
fn torch_uint8(bytes: &[u8]) -> String {
    let shown: Vec<&u8> = if bytes.len() > 1000 {
        bytes[..3].iter().chain(&bytes[bytes.len() - 3..]).collect()
    } else {
        bytes.iter().collect()
    };
    let width = shown.iter().map(|b| b.to_string().len()).max().unwrap_or(1);
    let items: Vec<String> = shown.iter().map(|b| format!("{b:>width$}")).collect();
    let body = if bytes.len() > 1000 {
        format!("{},  ..., {}", items[..3].join(", "), items[3..].join(", "))
    } else {
        items.join(", ")
    };
    format!("tensor([{body}], dtype=torch.uint8)")
}

// a program binary: instruction words, little-endian. They're decoded as they're fetched, so an
// illegal one halts the run there, as on the hardware.
fn load(path: &str) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(path).map_err(|err| err.to_string())?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{} bytes isn't a whole number of instructions", bytes.len()));
    }
    Ok(bytes)
}

fn example() -> Vec<u8> {
    let imm = |v| Imm12::new(v).unwrap();
    let delay = |n| I::Delay { imm: imm(n) };
    let program = [
        I::Seli { rd: e(1), imm: imm(0) },
        I::VmatpushWeightMxu0 { vd: w(0), vs1: m(0) },
        I::VmatmulMxu0 { vd: acc(0), vs1: m(2), vs2: w(0) },
        delay(29),
        I::VmatpushWeightMxu0 { vd: w(1), vs1: m(6) },
        I::VmatmulMxu0 { vd: acc(1), vs1: m(8), vs2: w(1) },
        delay(30),
        I::VmatpopFp8AccMxu0 { vd: m(10), vs2: acc(0), es1: e(1) },
        delay(0),
        I::VunpackFp8Bf16 { vd: mp(12), vs2: m(10), es1: e(1) },
        delay(2),
        I::VexpBf16 { vd: mp(14), vs1: mp(12) },
        delay(24),
        I::VmatpopFp8AccMxu0 { vd: m(11), vs2: acc(1), es1: e(1) },
    ];
    program.iter().flat_map(|insn| insn.encode().to_le_bytes()).collect()
}
