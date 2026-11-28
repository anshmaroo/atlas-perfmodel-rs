// scoreboard tests: the scalar, MXU and VPU minimum-gap tables, hazard reports, and plan sanity checks.
use std::collections::BTreeSet;

use npu_model_rs::hardware::alu::{AluConfig, ScalarUnit};
use npu_model_rs::hardware::exu::{ExecutionUnit, Loc, Plan, Resource};
use npu_model_rs::hardware::mxu::{MatrixUnit, MxuConfig};
use npu_model_rs::hardware::scoreboard::{Dep, Hazard, Scoreboard};
use npu_model_rs::hardware::vpu::{VectorUnit, VpuConfig};
use npu_model_rs::hardware::xlu::{CrossLaneUnit, XluConfig};
use npu_model_rs::isa::{
    Exu, Imm12, Imm16, Instruction as I, Mnemonic, Mxu, OperandKind, RegFile, RegRef, acc, e, m,
    mp, w, x,
};

const ROWS: u32 = 32;
const BANKS: u8 = 32;

fn plans(insn: I) -> Vec<Plan> {
    let mxu = |which| MatrixUnit::new(which, MxuConfig::default(which, ROWS));
    match insn.spec().exu {
        Exu::Scalar => ScalarUnit::new(AluConfig::default()).plan(&insn),
        Exu::MatrixSystolic => mxu(Mxu::Mxu0).plan(&insn),
        Exu::MatrixInner => mxu(Mxu::Mxu1).plan(&insn),
        Exu::Vector => VectorUnit::new(VpuConfig::default(ROWS)).plan(&insn),
        Exu::Xlu => CrossLaneUnit::new(XluConfig::default(ROWS)).plan(&insn),
        other => panic!("no unit planned for {other:?}"),
    }
}

// a scoreboard with `a` issued at cycle 0 as instruction 0
fn after(a: I) -> Scoreboard {
    let mut sb = Scoreboard::new(BANKS);
    let pa = plans(a);
    let i = sb.first_fit(&pa, 0).unwrap();
    sb.commit(&pa[i], 0, 0);
    sb
}

// fewest cycles after `a` that `b` can issue
fn min_gap(a: I, b: I) -> u64 {
    let sb = after(a);
    let pb = plans(b);
    let (gap, _) = sb.earliest(&pb, 1, |_| true);
    // the scan's skips agree with trying every cycle
    let brute = (1..).find(|&g| sb.first_fit(&pb, g).is_ok()).unwrap();
    assert_eq!(gap, brute, "{a} -> {b}: earliest skipped a fit");
    // retiring what has ended keeps whatever still blocks
    if gap > 1 {
        let mut retired = sb.clone();
        retired.retire(gap - 1);
        assert!(retired.first_fit(&pb, gap - 1).is_err(), "{a} -> {b}: retire dropped a booking");
    }
    gap
}

#[test]
fn gap_table() {
    let mm0 = |a, s, k| I::VmatmulMxu0 { vd: acc(a), vs1: m(s), vs2: w(k) };
    let mma0 = |a, s, k| I::VmatmulAccMxu0 { vd: acc(a), vs1: m(s), vs2: w(k) };
    let pw0 = |k, s| I::VmatpushWeightMxu0 { vd: w(k), vs1: m(s) };
    let pa0 = |a, s| I::VmatpushAccFp8Mxu0 { vd: acc(a), vs1: m(s) };
    let pop0 = |d, a| I::VmatpopFp8AccMxu0 { vd: m(d), vs2: acc(a), es1: e(1) };
    let mm1 = |a, s, k| I::VmatmulMxu1 { vd: acc(a), vs1: m(s), vs2: w(k) };
    let mma1 = |a, s, k| I::VmatmulAccMxu1 { vd: acc(a), vs1: m(s), vs2: w(k) };
    let pw1 = |k, s| I::VmatpushWeightMxu1 { vd: w(k), vs1: m(s) };
    let pa1 = |a, s| I::VmatpushAccFp8Mxu1 { vd: acc(a), vs1: m(s) };
    let pop1 = |d, a| I::VmatpopFp8AccMxu1 { vd: m(d), vs2: acc(a), es1: e(1) };
    let imm = Imm16::new(0).unwrap();
    let exp = |d, s| I::VexpBf16 { vd: mp(d), vs1: mp(s) };
    let exp2 = |d, s| I::Vexp2Bf16 { vd: mp(d), vs1: mp(s) };
    let rcp = |d, s| I::VrecipBf16 { vd: mp(d), vs1: mp(s) };
    let add = |d, a, b| I::VaddBf16 { vd: mp(d), vs1: mp(a), vs2: mp(b) };
    let mul = |d, a, b| I::VmulBf16 { vd: mp(d), vs1: mp(a), vs2: mp(b) };
    let vmax = |d, a, b| I::VmaximumBf16 { vd: mp(d), vs1: mp(a), vs2: mp(b) };
    let rmax = |d, s| I::VredmaxRowBf16 { vd: mp(d), vs1: mp(s) };
    let rsum = |d, s| I::VredsumRowBf16 { vd: mp(d), vs1: mp(s) };
    let csum = |d, s| I::VredsumBf16 { vd: mp(d), vs1: mp(s) };
    let cmax = |d, s| I::VredmaxBf16 { vd: mp(d), vs1: mp(s) };
    let pack = |d, s| I::VpackBf16Fp8 { vd: m(d), vs2: mp(s), es1: e(1) };
    let unpack = |d, s| I::VunpackFp8Bf16 { vd: mp(d), vs2: m(s), es1: e(1) };
    let vli_all = |d| I::VliAll { vd: mp(d), imm };
    let vli_col = |d| I::VliCol { vd: m(d), imm };
    let trpose = |d, s| I::VtrposeXlu { vd: m(d), vs1: m(s) };
    let one = Imm12::new(1).unwrap();
    let xaddi = |d, s| I::Addi { rd: x(d), rs1: x(s), imm: one };
    let xadd = |d, a, b| I::Add { rd: x(d), rs1: x(a), rs2: x(b) };
    let seli = |d| I::Seli { rd: e(d), imm: one };
    let pack_e = |d, s, k| I::VpackBf16Fp8 { vd: m(d), vs2: mp(s), es1: e(k) };
    let pop0_e = |d, a, k| I::VmatpopFp8AccMxu0 { vd: m(d), vs2: acc(a), es1: e(k) };

    // (name, A at cycle 0, B, fewest cycles between them); [RTL n] where the RTL sequencer is
    // stricter than the datapath needs
    let cases = [
        ("mxu0 matmul -> matmul, other acc", mm0(0, 0, 0), mm0(1, 2, 1), 32),
        ("mxu0 matmul -> matmul.acc, same acc", mm0(0, 0, 0), mma0(0, 2, 0), 64),
        ("mxu0 matmul -> pop, same acc", mm0(0, 0, 0), pop0(8, 0), 64),
        ("mxu0 pop -> overwrite matmul", pop0(8, 0), mm0(0, 0, 0), 1),
        ("mxu0 matmul -> weight push, same slot", mm0(0, 0, 0), pw0(0, 4), 63),
        ("mxu0 weight push -> matmul, same slot", pw0(0, 4), mm0(0, 0, 0), 1),
        ("mxu0 two reads of bank 0 (m0, m32)", mm0(0, 0, 0), pw0(1, 32), 32),
        ("mxu0 matmul -> acc push, same acc", mm0(0, 0, 0), pa0(0, 4), 94),
        ("mxu0 matmul -> overwrite matmul [RTL 64]", mm0(0, 0, 0), mm0(0, 2, 1), 32),
        ("mxu0 acc push -> acc push, other acc", pa0(0, 4), pa0(1, 6), 32),
        ("mxu0 weight push -> weight push", pw0(0, 4), pw0(1, 6), 32),
        ("mxu0 acc push -> matmul.acc, same acc", pa0(0, 4), mma0(0, 0, 0), 2),
        ("mxu1 matmul -> matmul.acc, same acc", mm1(0, 0, 0), mma1(0, 2, 0), 32),
        ("mxu1 matmul -> pop, same acc", mm1(0, 0, 0), pop1(8, 0), 4),
        ("mxu1 matmul.acc -> pop, same acc", mma1(0, 0, 0), pop1(8, 0), 32),
        ("mxu1 matmul -> weight push, same slot", mm1(0, 0, 0), pw1(0, 4), 32),
        ("mxu1 weight push -> matmul, same slot", pw1(0, 4), mm1(0, 0, 0), 32),
        ("mxu1 matmul -> acc push, same acc", mm1(0, 0, 0), pa1(0, 4), 34),
        ("mxu1 acc push -> matmul [RTL 33]", pa1(0, 4), mm1(0, 0, 0), 30),
        ("mxu1 acc push -> matmul.acc [RTL 33]", pa1(0, 4), mma1(0, 0, 0), 30),
        ("mxu1 acc push -> pop, same acc", pa1(0, 4), pop1(8, 0), 2),
        ("mxu1 pop -> pop", pop1(8, 0), pop1(10, 1), 32),
        ("vpu unary -> unary, other box", exp(0, 2), rcp(4, 6), 1),
        ("vpu unary -> unary, same box [RTL 65]", exp(0, 2), exp2(4, 6), 64),
        ("vpu unary -> binary [RTL 65]", exp(0, 2), add(4, 6, 8), 64),
        ("vpu binary -> unary [RTL 65]", add(0, 2, 4), exp(6, 8), 64),
        ("vpu binary -> vli [RTL 65]", add(0, 2, 4), vli_all(8), 1),
        ("vpu binary -> binary [RTL 65]", add(0, 2, 4), mul(6, 8, 10), 64),
        ("vpu row max -> unary [RTL 33]", rmax(0, 2), exp(4, 6), 32),
        ("vpu row sum -> unary [RTL 38]", rsum(0, 2), exp(4, 6), 37),
        ("vpu col sum -> unary", csum(0, 2), exp(4, 6), 1),
        ("vpu col sum -> binary [RTL 129]", csum(0, 2), add(4, 6, 8), 127),
        ("vpu col max -> vmaximum, same box [RTL 129]", cmax(0, 2), vmax(4, 6, 8), 127),
        ("vpu pack -> unpack of its result", pack(0, 2), unpack(4, 0), 35),
        ("vpu unpack -> unary on its result", unpack(0, 2), exp(4, 0), 4),
        ("vpu writes to bank 0 (m0, m32)", exp(0, 2), rcp(32, 6), 32),
        ("vpu vli.all -> vli.col, same box", vli_all(0), vli_col(4), 64),
        ("xlu -> xlu [RTL 66]", trpose(0, 1), trpose(2, 3), 64),
        ("xlu -> vpu reading its result", trpose(4, 1), exp(6, 4), 35),
        ("vpu -> xlu reading its result", exp(0, 2), trpose(8, 0), 2),
        ("mxu0 pop -> xlu reading its result", pop0(8, 0), trpose(10, 8), 1),
        ("xlu and vpu reading bank 4 (m4, m36)", trpose(8, 4), exp(10, 36), 33),
        ("alu -> alu reading its result", xaddi(1, 1), xadd(2, 1, 1), 1),
        ("alu -> alu overwriting its source", xadd(2, 1, 1), xaddi(1, 3), 1),
        ("seli -> vpack scaling by it", seli(1), pack_e(0, 2, 1), 1),
        ("seli -> mxu0 pop scaling by it", seli(1), pop0_e(8, 0, 1), 1),
        ("vpack -> seli overwriting its scale", pack_e(0, 2, 1), seli(1), 1),
    ];
    let mut bad = Vec::new();
    for (name, a, b, want) in cases {
        let got = min_gap(a, b);
        if got != want {
            bad.push(format!("{name}: want {want}, got {got}"));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn hazards_name_the_clash() {
    let wbuf0 = Loc::Reg(RegRef { file: RegFile::Wb(Mxu::Mxu0), idx: 0 });
    // a weight push can't overwrite column 0 until the matmul's last row has passed it
    let sb = after(I::VmatmulMxu0 { vd: acc(0), vs1: m(0), vs2: w(0) });
    let push = plans(I::VmatpushWeightMxu0 { vd: w(0), vs1: m(4) });
    assert_eq!(
        sb.conflicts(&push[0], 62),
        [Hazard::Data {
            loc: wbuf0,
            row: 0,
            dep: Dep::War,
            earlier: Some(0),
            at: 63,
            until: 63,
            clear_from: 63
        }]
    );

    // m0/m32 share bank 0 and m1/m33 bank 1: slot 1 is free, but each of its writes lands on
    // the last row of the other register's write
    let sb = after(I::VexpBf16 { vd: mp(0), vs1: mp(2) });
    let rcp = plans(I::VrecipBf16 { vd: mp(32), vs1: mp(6) });
    let bank = |b, cycle| Hazard::Structural {
        res: Resource::MrfBankWrite(b),
        cycle,
        holder: Some(0),
        clear_from: 32,
    };
    assert_eq!(sb.conflicts(&rcp[1], 31), [bank(0, 33), bank(1, 65)]);
}

#[test]
fn stall_policy_picks_what_waits() {
    // two weight pushes: no data in common, but one weight-buffer write port, and both prefer
    // MRF read port 1
    let sb = after(I::VmatpushWeightMxu0 { vd: w(0), vs1: m(4) });
    let push = plans(I::VmatpushWeightMxu0 { vd: w(1), vs1: m(6) });
    // static: issue when asked and leave every hazard to the caller
    assert_eq!(sb.earliest(&push, 1, |_| false), (1, 0));
    // interlocked on data only: nothing to wait for, so the hardware clashes are left over
    let (t, i) = sb.earliest(&push, 1, |h| matches!(h, Hazard::Data { .. }));
    assert_eq!((t, i), (1, 0));
    let port = |res, cycle| Hazard::Structural { res, cycle, holder: Some(0), clear_from: 32 };
    assert_eq!(
        sb.conflicts(&push[i], t),
        [
            port(Resource::MrfReadPort(Exu::MatrixSystolic, 1), 1),
            port(Resource::WeightWrite(Mxu::Mxu0), 2),
        ]
    );
    // fully interlocked: read port 0 is free, but the write port isn't until 32, when port 1
    // is free again too
    assert_eq!(sb.earliest(&push, 1, |_| true), (32, 0));
}

#[test]
fn alternatives_are_arbitrated_on_hardware() {
    // the weight push holds read port 1, so an acc push takes port 0 instead, even when
    // nothing waits on hazards
    let sb = after(I::VmatpushWeightMxu0 { vd: w(0), vs1: m(4) });
    let push = plans(I::VmatpushAccFp8Mxu0 { vd: acc(0), vs1: m(6) });
    assert_eq!(sb.earliest(&push, 1, |_| false), (1, 1));
    assert_eq!(sb.earliest(&push, 1, |_| true), (1, 1));
}

#[test]
fn self_conflicts() {
    let sb = Scoreboard::new(BANKS);
    // m2 and m34 share bank 2 (m3 and m35, bank 3), and a binary op reads both in lockstep
    let same_bank = plans(I::VaddBf16 { vd: mp(0), vs1: mp(2), vs2: mp(34) });
    let clashes: Vec<_> = sb.self_conflicts(&same_bank[0]);
    assert!(matches!(
        clashes[..],
        [
            Hazard::Structural { res: Resource::MrfBankRead(2), holder: None, .. },
            Hazard::Structural { res: Resource::MrfBankRead(3), holder: None, .. },
        ]
    ));
    // one register as both operands is a single read
    assert!(sb.self_conflicts(&plans(I::VmulBf16 { vd: mp(0), vs1: mp(2), vs2: mp(2) })[0]).is_empty());

    // pack into the source's high register: result row 0 lands at 3, before m3 is read at 32
    let m3 = Loc::Reg(RegRef { file: RegFile::Mrf, idx: 3 });
    let pack_hi = plans(I::VpackBf16Fp8 { vd: m(3), vs2: mp(2), es1: e(1) });
    assert_eq!(
        sb.self_conflicts(&pack_hi[0]),
        [Hazard::Data {
            loc: m3,
            row: 0,
            dep: Dep::War,
            earlier: None,
            at: 3,
            until: 32,
            clear_from: u64::MAX
        }]
    );
    // into the low register, each row is read before it's overwritten
    assert!(sb.self_conflicts(&plans(I::VpackBf16Fp8 { vd: m(2), vs2: mp(2), es1: e(1) })[0]).is_empty());
}

// every plan of every scalar, MXU and VPU instruction books exactly the registers it reads and writes,
// and doesn't clash with itself
#[test]
fn plans_match_footprints() {
    let sb = Scoreboard::new(BANKS);
    let regs = |plan: &Plan, write: bool| -> BTreeSet<RegRef> {
        (plan.accesses.iter().filter(|a| a.write == write))
            .map(|a| match a.loc {
                Loc::Reg(r) => r,
                Loc::Mem { .. } => panic!("no memory here"),
            })
            .collect()
    };
    let mut planned = 0;
    for &mn in Mnemonic::ALL {
        let planned_exu = matches!(
            mn.spec().exu,
            Exu::Scalar | Exu::MatrixSystolic | Exu::MatrixInner | Exu::Vector | Exu::Xlu
        );
        // fence waits for memory operations: its timing comes with the LSU and DMA
        if !planned_exu || mn == Mnemonic::Fence {
            continue;
        }
        // tensor operands far enough apart not to share registers or banks; everything else
        // even, as branch and jump offsets must be
        let vals: Vec<_> = (mn.spec().operands.iter().zip(0..))
            .map(|(o, i)| {
                let v = match o.kind {
                    OperandKind::MReg | OperandKind::MRegPair => 2 + 4 * i,
                    kind => (kind.range().1 - 1).min(2),
                };
                (o.name, v)
            })
            .collect();
        let insn = I::from_named(mn, &vals).unwrap();
        let alternatives = plans(insn);
        // alternatives differ only in hardware: same locations, directions and times
        let touches = |plan: &Plan| -> Vec<_> {
            plan.accesses.iter().map(|a| (a.loc, a.write, a.win)).collect()
        };
        assert!(alternatives.iter().all(|p| touches(p) == touches(&alternatives[0])), "{insn}");
        for plan in alternatives {
            assert_eq!(sb.self_conflicts(&plan), [], "{insn}");
            assert_eq!(insn.reads().collect::<BTreeSet<_>>(), regs(&plan, false), "{insn} reads");
            assert_eq!(insn.writes().collect::<BTreeSet<_>>(), regs(&plan, true), "{insn} writes");
        }
        planned += 1;
    }
    // scalar (less fence), MXU, VPU, XLU
    assert_eq!(planned, 39 + 14 + 29 + 1);
}
