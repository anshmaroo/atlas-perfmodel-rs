// Core tests: straight-line programs, statically scheduled and with interlocks.
use npu_model_rs::hardware::core::{Core, CoreConfig, Interlocks, Run, ScheduleError};
use npu_model_rs::hardware::exu::Resource;
use npu_model_rs::hardware::fetch::FetchConfig;
use npu_model_rs::hardware::scoreboard::{Dep, Hazard};
use npu_model_rs::isa::{Imm12, Instruction as I, Mxu, acc, e, m, mp, w, x};

fn core(interlocks: Interlocks) -> Core {
    Core::new(CoreConfig { interlocks, ..CoreConfig::default(32) })
}

fn imm(v: i64) -> Imm12 {
    Imm12::new(v).unwrap()
}

fn delay(n: u64) -> I {
    I::Delay { imm: imm(n as i64) }
}

// the cycle each instruction issued
fn issue_cycles(run: &Run) -> Vec<u64> {
    run.issued.iter().map(|i| i.at).collect()
}

// The same program for a statically scheduled machine: a delay wherever the interlocked run
// stalled. `delay n` issues in the first stalled cycle and holds the next instruction n more.
fn padded(run: &Run) -> Vec<I> {
    let mut program = Vec::new();
    for i in &run.issued {
        if i.at > i.wanted {
            program.push(delay(i.at - i.wanted - 1));
        }
        program.push(i.insn);
    }
    program
}

// load weights, multiply, and pop the result, with `pad` cycles of delay before the pop
fn mxu0_tile(pad: Option<u64>) -> Vec<I> {
    let mut program = vec![
        I::Seli { rd: e(1), imm: imm(0) },
        I::VmatpushWeightMxu0 { vd: w(0), vs1: m(0) },
        I::VmatmulMxu0 { vd: acc(0), vs1: m(2), vs2: w(0) },
    ];
    program.extend(pad.map(delay));
    program.push(I::VmatpopFp8AccMxu0 { vd: m(4), vs2: acc(0), es1: e(1) });
    program
}

#[test]
fn static_tile_runs_when_padded() {
    let run = core(Interlocks::NONE).run(&mxu0_tile(Some(62))).unwrap();
    // word 0 is fetched at cycle 0 and issues at 1. The matmul chains a cycle behind the weight
    // push; its accumulator rows land from 66, so the delay holds the pop until 67
    assert_eq!(issue_cycles(&run), [1, 2, 3, 4, 67]);
    // the pop writes m4 over 68..=99
    assert_eq!(run.cycles, 100);
}

#[test]
fn static_tile_one_cycle_short_is_an_error() {
    let err = core(Interlocks::NONE).run(&mxu0_tile(Some(61))).unwrap_err();
    assert_eq!(
        err.to_string(),
        "#4 vmatpop.fp8.acc.mxu0 m4, acc0, e1 at cycle 66: \
         RAW on mxu0.acc0 row 0 against #2: touched at 66, busy through 66 (issue >= 67)"
    );
}

#[test]
fn interlocks_stall_where_static_code_delays() {
    let stalled = core(Interlocks::ALL).run(&mxu0_tile(None)).unwrap();
    let pop = stalled.issued[3];
    assert_eq!((pop.wanted, pop.at), (4, 67));
    // turning the stall into a delay gives the hand-padded program back
    assert_eq!(padded(&stalled), mxu0_tile(Some(62)));
}

// vrecip reads vexp's result while it's still being written
fn vpu_chain(pad: Option<u64>) -> Vec<I> {
    let mut program = vec![I::VexpBf16 { vd: mp(0), vs1: mp(2) }];
    program.extend(pad.map(delay));
    program.push(I::VrecipBf16 { vd: mp(4), vs1: mp(0) });
    program
}

#[test]
fn vpu_chaining() {
    // vexp writes m0 row r at 3 + r, so vrecip can read it at 4 + r. It runs on slot 1, since
    // slot 0's read port is still streaming vexp's source
    let run = core(Interlocks::NONE).run(&vpu_chain(Some(1))).unwrap();
    assert_eq!(issue_cycles(&run), [1, 2, 4]);
    assert_eq!(run.issued[2].plan, 1);
    // back to back, vrecip reads the first row of each register before it's written
    let err = core(Interlocks::NONE).run(&vpu_chain(None)).unwrap_err();
    let ScheduleError::Hazards { id: 1, at: 2, hazards, .. } = err else { panic!("{err}") };
    assert_eq!(hazards.len(), 2);
    assert!(hazards.iter().all(|h| matches!(h, Hazard::Data { dep: Dep::Raw, clear_from: 4, .. })));
}

#[test]
fn data_interlocks_with_unchecked_hardware() {
    let data_only = Interlocks { data: true, structural: false };
    // the RAW stalls
    let run = core(data_only).run(&vpu_chain(None)).unwrap();
    assert_eq!(issue_cycles(&run), [1, 4]);
    // but nothing checks the weight buffer's one write port
    let pushes = [
        I::VmatpushWeightMxu0 { vd: w(0), vs1: m(4) },
        I::VmatpushWeightMxu0 { vd: w(1), vs1: m(6) },
    ];
    let err = core(data_only).run(&pushes).unwrap_err();
    let ScheduleError::Hazards { id: 1, at: 2, hazards, .. } = err else { panic!("{err}") };
    let write_port = Resource::WeightWrite(Mxu::Mxu0);
    assert!(hazards.iter().any(|h| matches!(h, Hazard::Structural { res, .. } if *res == write_port)));
    // fully interlocked, the second push waits for it
    assert_eq!(issue_cycles(&core(Interlocks::ALL).run(&pushes).unwrap()), [1, 33]);
}

#[test]
fn scalar_ops_issue_back_to_back() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        I::Add { rd: x(2), rs1: x(1), rs2: x(1) },
        I::Addi { rd: x(1), rs1: x(2), imm: imm(-1) },
        I::Seli { rd: e(1), imm: imm(3) },
        I::VpackBf16Fp8 { vd: m(0), vs2: mp(2), es1: e(1) },
    ];
    let run = core(Interlocks::NONE).run(&program).unwrap();
    assert_eq!(issue_cycles(&run), [1, 2, 3, 4, 5]);
}

#[test]
fn delay_holds_issue() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        delay(4),
        I::Addi { rd: x(2), rs1: x(0), imm: imm(6) },
    ];
    let run = core(Interlocks::NONE).run(&program).unwrap();
    // the delay issues at 2 and holds the next instruction 4 more cycles
    assert_eq!(issue_cycles(&run), [1, 2, 7]);
}

#[test]
fn fetch_latency_is_paid_once() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        I::Addi { rd: x(2), rs1: x(1), imm: imm(6) },
        I::Addi { rd: x(3), rs1: x(2), imm: imm(7) },
    ];
    let slow = CoreConfig { fetch: FetchConfig { latency: 3, ..FetchConfig::default() }, ..CoreConfig::default(32) };
    let run = Core::new(slow).run(&program).unwrap();
    // the front end fills once, then keeps pace with issue
    assert_eq!(issue_cycles(&run), [3, 4, 5]);
    assert_eq!(run.issued.iter().map(|i| i.pc).collect::<Vec<_>>(), [0, 1, 2]);

    let tiny = CoreConfig { fetch: FetchConfig { imem_words: 2, ..FetchConfig::default() }, ..CoreConfig::default(32) };
    let err = Core::new(tiny).run(&program).unwrap_err();
    assert_eq!(err, ScheduleError::ProgramTooLarge { words: 3, imem_words: 2 });
}

#[test]
fn ecall_halts_without_waiting_out_a_delay() {
    let program = [
        I::Addi { rd: x(1), rs1: x(0), imm: imm(5) },
        delay(10),
        I::Ecall {},
        I::Addi { rd: x(2), rs1: x(0), imm: imm(6) },
    ];
    let run = core(Interlocks::NONE).run(&program).unwrap();
    // the ecall reaches issue the cycle after the delay and halts there; nothing after it runs
    assert_eq!(issue_cycles(&run), [1, 2, 3]);
}

#[test]
fn unsupported_and_illegal_instructions() {
    let err = core(Interlocks::ALL).run(&[I::VtrposeXlu { vd: m(0), vs1: m(1) }]).unwrap_err();
    assert_eq!(err.to_string(), "#0 vtrpose.xlu m0, m1: no Xlu unit modeled yet");
    // m2 and m34 share bank 2: no stall lets vadd read both in the same cycle
    let vadd = I::VaddBf16 { vd: mp(0), vs1: mp(2), vs2: mp(34) };
    let err = core(Interlocks::ALL).run(&[vadd]).unwrap_err();
    assert!(matches!(err, ScheduleError::IllegalOperands { id: 0, .. }), "{err}");
}

// Two MXU0 tiles double-buffered across both weight slots, the first result unpacked and
// exponentiated by the VPU as it's popped
fn two_tiles() -> Vec<I> {
    vec![
        I::Seli { rd: e(1), imm: imm(0) },
        I::VmatpushWeightMxu0 { vd: w(0), vs1: m(0) },
        I::VmatmulMxu0 { vd: acc(0), vs1: m(2), vs2: w(0) },
        I::VmatpushWeightMxu0 { vd: w(1), vs1: m(6) },
        I::VmatmulMxu0 { vd: acc(1), vs1: m(8), vs2: w(1) },
        I::VmatpopFp8AccMxu0 { vd: m(10), vs2: acc(0), es1: e(1) },
        I::VunpackFp8Bf16 { vd: mp(12), vs2: m(10), es1: e(1) },
        I::VexpBf16 { vd: mp(14), vs1: mp(12) },
        I::VmatpopFp8AccMxu0 { vd: m(11), vs2: acc(1), es1: e(1) },
    ]
}

#[test]
fn interlocked_schedule_pads_into_a_valid_static_one() {
    let program = two_tiles();
    let stalled = core(Interlocks::ALL).run(&program).unwrap();
    for i in &stalled.issued {
        println!("{:>4} -> {:>4}  done {:>4}  {}", i.wanted, i.at, i.done, i.insn);
    }
    // unpadded, a static machine rejects it
    assert!(core(Interlocks::NONE).run(&program).is_err());
    // padded with the stalls as delays, it runs in exactly the same cycles
    let fixed = core(Interlocks::NONE).run(&padded(&stalled)).unwrap();
    let real = |run: &Run| -> Vec<u64> {
        run.issued.iter().filter(|i| !matches!(i.insn, I::Delay { .. })).map(|i| i.at).collect()
    };
    assert_eq!(real(&fixed), issue_cycles(&stalled));
    assert_eq!(fixed.cycles, stalled.cycles);
}
