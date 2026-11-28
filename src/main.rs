// Runs a straight-line program through the timing model and prints its schedule.
//
//   cargo run                                built-in example program
//   cargo run -- program.bin                 raw little-endian instruction words
//   cargo run -- [program.bin] --interlocked stall on hazards instead of reporting them

use std::process::ExitCode;

use npu_model_rs::hardware::core::{Core, CoreConfig, FunctionalModel, Interlocks};
use npu_model_rs::hardware::exu::ScalarRegs;
use npu_model_rs::isa::{Imm12, Instruction as I, XReg, acc, e, m, mp, w};

// Stands in for the functional model (isa_definition) until it exists. It executes nothing, so a
// program that forms an address from a register (any LSU instruction) can't be timed yet.
struct NoFunctionalModel;

impl ScalarRegs for NoFunctionalModel {
    fn xreg(&self, r: XReg) -> u32 {
        panic!("addressing needs {r}, and the functional model (isa_definition) isn't written yet")
    }

    fn dma_base(&self) -> u32 {
        panic!("addressing needs dma.base, and the functional model isn't written yet")
    }
}

impl FunctionalModel for NoFunctionalModel {
    fn execute(&mut self, _: &I) {}
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (flags, paths): (Vec<&String>, Vec<&String>) =
        args.iter().partition(|a| a.starts_with("--"));
    if flags.iter().any(|f| *f != "--interlocked") || paths.len() > 1 {
        eprintln!("usage: npu-model-rs [program.bin] [--interlocked]");
        return ExitCode::FAILURE;
    }
    let interlocks = if flags.is_empty() { Interlocks::NONE } else { Interlocks::ALL };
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

    let cfg = CoreConfig { interlocks, ..CoreConfig::default(32) };
    let mut core = Core::new(cfg, NoFunctionalModel);
    if let Err(err) = core.load(&program) {
        eprintln!("{err}");
        return ExitCode::FAILURE;
    }
    let mut cycles = 0;
    let (pc, ready, at, stall, done) = ("pc", "ready", "issued", "stall", "done");
    println!("{pc:>5} {ready:>6} {at:>6} {stall:>6} {done:>6}  instruction");
    while let Some(step) = core.step() {
        match step {
            Ok(i) => {
                let stall = i.at - i.wanted;
                let (pc, ready, at, done, insn) = (i.pc, i.wanted, i.at, i.done, i.insn);
                println!("{pc:>5} {ready:>6} {at:>6} {stall:>6} {done:>6}  {insn}");
                cycles = cycles.max(i.done + 1);
            }
            Err(err) => {
                eprintln!("schedule error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    println!("{cycles} cycles");
    ExitCode::SUCCESS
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
