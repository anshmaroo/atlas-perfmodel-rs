// A run's statistics, counted as the Python reference model counts them. It counts what the issue
// stage launched (not ecall or ebreak, which halt instead); dma.wait retires in the issue stage
// without reaching a unit, and a unit is busy while it has work in flight, except that a delay
// keeps the scalar unit idle.
use crate::hardware::core::Run;
use crate::isa::{Exu, Instruction as I};

// the execution units, in the reference model's order: which instructions they take, their type,
// and their name
pub const UNITS: [(Exu, &str, &str); 7] = [
    (Exu::Scalar, "ScalarUnit", "Scalar0"),
    (Exu::MatrixSystolic, "MatrixUnit", "Matrix0"),
    (Exu::MatrixInner, "MatrixUnit", "Matrix1"),
    (Exu::Vector, "VectorUnit", "Vector0"),
    (Exu::Xlu, "CrossLaneUnit", "XLU"),
    (Exu::Dma, "DmaUnit", "DMA0"),
    (Exu::Lsu, "LoadStoreUnit", "LSU"),
];

#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub cycles: u64,
    // instructions launched
    pub instructions: usize,
    pub ipc: f64,
    // in `UNITS` order
    pub units: Vec<UnitStats>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnitStats {
    pub name: &'static str,
    pub instructions: usize,
    pub busy_cycles: u64,
    pub utilization: f64,
}

impl Run {
    pub fn stats(&self) -> Stats {
        let launched: Vec<_> =
            (self.issued.iter()).filter(|i| !matches!(i.insn, I::Ecall {} | I::Ebreak {})).collect();
        let cycles = self.cycles;
        let ratio = |n: u64| if cycles > 0 { n as f64 / cycles as f64 } else { 0.0 };
        let units = (UNITS.iter())
            .map(|&(exu, _, name)| {
                let mine: Vec<_> = (launched.iter())
                    .filter(|i| i.insn.spec().exu == exu && !matches!(i.insn, I::DmaWait { .. }))
                    .collect();
                let mut busy: Vec<(u64, u64)> = (mine.iter())
                    .filter(|i| !matches!(i.insn, I::Delay { .. }))
                    .map(|i| (i.at, i.done))
                    .collect();
                let busy_cycles = covered(&mut busy);
                UnitStats {
                    name,
                    instructions: mine.len(),
                    busy_cycles,
                    utilization: ratio(busy_cycles),
                }
            })
            .collect();
        let instructions = launched.len();
        Stats { cycles, instructions, ipc: ratio(instructions as u64), units }
    }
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
