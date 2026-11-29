// Runs a program through the timing model and the functional model, and reports it the way the
// Python reference model does.
//
//   cargo run                                built-in example program
//   cargo run -- program.bin                 raw little-endian instruction words
//   cargo run -- [program.bin] --interlocked stall on hazards instead of reporting them
//   cargo run -- [program.bin] -o trace.log  also write a pipeline trace (Kanata, for Konata)
//   cargo run -- [program.bin] --max-cycles N  stop before issuing at or past cycle N

use std::process::ExitCode;

use npu_model_rs::hardware::core::{Core, CoreConfig, Interlocks, Run};
use npu_model_rs::isa::arch_state::ArchState;
use npu_model_rs::isa::{Exu, Imm12, Instruction as I, Mnemonic, acc, e, m, mp, w};
use tch::Kind;

// Atlas: 32-byte tensor rows, 128 KiB IMEM, 1.5 MiB VMEM, and a 64 GiB DRAM window (as in the RTL
// simulation; DRAM is stored only where written)
type Atlas = ArchState<32, 0x2_0000, 0x18_0000, 0x10_0000_0000>;

fn main() -> ExitCode {
    let usage = "usage: npu-model-rs [program.bin] [--interlocked] [-o|--output trace.log] \
                 [--max-cycles N]";
    let (mut interlocks, mut trace_path, mut paths) =
        (Interlocks::NONE, None, Vec::new());
    let mut max_cycles = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--interlocked" => interlocks = Interlocks::ALL,
            "--max-cycles" => match args.next().and_then(|n| n.parse().ok()) {
                Some(n) => max_cycles = Some(n),
                None => {
                    eprintln!("{usage}");
                    return ExitCode::FAILURE;
                }
            },
            "-o" | "--output" => match args.next() {
                Some(path) => trace_path = Some(path),
                None => {
                    eprintln!("{usage}");
                    return ExitCode::FAILURE;
                }
            },
            flag if flag.starts_with('-') => {
                eprintln!("{usage}");
                return ExitCode::FAILURE;
            }
            _ => paths.push(arg),
        }
    }
    if paths.len() > 1 {
        eprintln!("{usage}");
        return ExitCode::FAILURE;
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

    let rule = "=".repeat(60);
    println!("{rule}\nNPU Performance Model - Simulation\n{rule}\n");
    println!("ISA loaded with {} operations", Mnemonic::COUNT);
    println!("Program loaded with {} instructions", program.len());
    println!("\nHardware configured:");
    println!("  - Fetch width: 1 instruction/cycle (in-order)");
    let units: Vec<String> = UNITS.iter().map(|(_, ty, name)| format!("'{ty}({name})'")).collect();
    println!("  - Execution units: [{}]", units.join(", "));
    println!("  - Bypass runtime errors: False");
    let rule = "-".repeat(60);
    println!("\n{rule}\nRunning simulation...\n{rule}");

    let trace = trace_path.is_some();
    let cfg = CoreConfig { interlocks, trace, max_cycles, ..CoreConfig::default(32) };
    let mut core = Core::new(cfg, Atlas::new());
    let run = match core.run(&program) {
        Ok(run) => run,
        Err(err) => {
            eprintln!("schedule error: {err}");
            return ExitCode::FAILURE;
        }
    };
    report(&run, core.state());
    if let Some(path) = trace_path {
        let log = npu_model_rs::hardware::trace::kanata(core.trace());
        if let Err(err) = std::fs::write(&path, log) {
            eprintln!("{path}: {err}");
            return ExitCode::FAILURE;
        }
        println!("\nTrace written to: {path}");
        println!("Open with Konata (https://github.com/shioyadan/Konata)");
    }
    ExitCode::SUCCESS
}

// the execution units, in the reference model's order: which instructions they take, their type,
// and their name
const UNITS: [(Exu, &str, &str); 7] = [
    (Exu::Scalar, "ScalarUnit", "Scalar0"),
    (Exu::MatrixSystolic, "MatrixUnit", "Matrix0"),
    (Exu::MatrixInner, "MatrixUnit", "Matrix1"),
    (Exu::Vector, "VectorUnit", "Vector0"),
    (Exu::Xlu, "CrossLaneUnit", "XLU"),
    (Exu::Dma, "DmaUnit", "DMA0"),
    (Exu::Lsu, "LoadStoreUnit", "LSU"),
];

// The reference model's summary. It counts what the issue stage launched (not ecall or ebreak,
// which halt instead); dma.wait retires in the issue stage without reaching a unit, and a unit is
// busy while it has work in flight, except that a delay keeps the scalar unit idle.
fn report(run: &Run, state: &Atlas) {
    let launched: Vec<_> =
        (run.issued.iter()).filter(|i| !matches!(i.insn, I::Ecall {} | I::Ebreak {})).collect();
    let cycles = run.cycles;
    let ratio = |n: u64| if cycles > 0 { n as f64 / cycles as f64 } else { 0.0 };

    println!("\nSimulation Complete!");
    println!("\n{:<30} {:>15}", "Metric", "Value");
    println!("{}", "-".repeat(45));
    println!("{:<30} {:>15}", "Total Cycles", cycles);
    println!("{:<30} {:>15}", "Instructions Completed", launched.len());
    println!("{:<30} {:>15.3}", "IPC (Instr per Cycle)", ratio(launched.len() as u64));
    println!("{:<30} {:>15}", "Suppressed Runtime Errors", 0);

    println!("\nExecution Unit Utilization");
    println!("{}", "-".repeat(45));
    for (exu, _, name) in UNITS {
        let mine: Vec<_> = (launched.iter())
            .filter(|i| i.insn.spec().exu == exu && !matches!(i.insn, I::DmaWait { .. }))
            .collect();
        let mut busy: Vec<(u64, u64)> = (mine.iter())
            .filter(|i| !matches!(i.insn, I::Delay { .. }))
            .map(|i| (i.at, i.done))
            .collect();
        let busy = covered(&mut busy);
        println!("  {name}:");
        println!("    Instructions: {}", mine.len());
        println!("    Busy Cycles:  {busy}");
        println!("    Utilization:  {:.1}%", 100.0 * ratio(busy));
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

// cycles covered by inclusive [start, end] spans
fn covered(spans: &mut [(u64, u64)]) -> u64 {
    spans.sort_unstable();
    let (mut total, mut reached) = (0, 0);
    for &(start, end) in spans.iter() {
        let start = start.max(reached);
        if end + 1 > start {
            total += end + 1 - start;
            reached = end + 1;
        }
    }
    total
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

// a program binary: instruction words, little-endian
fn load(path: &str) -> Result<Vec<I>, String> {
    let bytes = std::fs::read(path).map_err(|err| err.to_string())?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{} bytes isn't a whole number of instructions", bytes.len()));
    }
    (bytes.as_chunks::<4>().0.iter().enumerate())
        .map(|(i, &word)| {
            I::decode(u32::from_le_bytes(word)).map_err(|err| format!("instruction {i}: {err}"))
        })
        .collect()
}

// Two MXU0 tiles double-buffered across both weight slots, the first result unpacked and
// exponentiated by the VPU as it's popped. Statically scheduled: the delays are the stalls an
// interlocked machine would take.
fn example() -> Vec<I> {
    let imm = |v| Imm12::new(v).unwrap();
    let delay = |n| I::Delay { imm: imm(n) };
    vec![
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
    ]
}
