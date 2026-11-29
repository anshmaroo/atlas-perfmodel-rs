// DRAM timing models, against the reference model's numbers.
use npu_model_rs::hardware::dram::{Dram, LatencyMode, MessConfig};

fn mess(mode: LatencyMode) -> Box<dyn npu_model_rs::hardware::dram::DramModel> {
    Dram::Mess(MessConfig { mode, ..MessConfig::default() }).model(0.5)
}

#[test]
fn unloaded_matches_the_reference() {
    let mut dram = mess(LatencyMode::Unloaded);
    // a lone 2-beat load: requested from T+1, back at T+47 and, paced at the read curve's peak
    // (23.47 cycles a beat), T+71 (the reference pins both)
    assert_eq!(dram.transfer(100, 2, true), 171);
    // a store's first line is read from VMEM at T+1 and sent at T+3; the write curve's lead-off
    // is 42 cycles
    let mut dram = mess(LatencyMode::Unloaded);
    assert_eq!(dram.transfer(0, 1, false), 45);
}

#[test]
fn transfers_queue_for_bandwidth() {
    let mut dram = mess(LatencyMode::Unloaded);
    let first = dram.transfer(0, 32, true);
    // on another channel a cycle later, but DRAM serves its beats behind the first's
    let second = dram.transfer(1, 32, true);
    assert_eq!((first, second), (775, 1526));
}

#[test]
fn mess_latency_climbs_under_sustained_demand() {
    let finish = |mode| {
        let mut dram = mess(mode);
        (0..8).map(|i| dram.transfer(i, 128, true)).last().unwrap()
    };
    // at the peak, Mess charges latency past the curve's top, so the queue drains later
    assert!(finish(LatencyMode::Mess) > finish(LatencyMode::Unloaded));
}
