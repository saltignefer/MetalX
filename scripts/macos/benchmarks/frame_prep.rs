//! This fixture is attached to each revision by bench-frame-prep.py.
use super::metal_retire::GuestSlots;
use super::metal_submit_plan::{ComputeStep, DeferredSlot, DispatchGrid, unique_deferred};
use std::hint::black_box;
use std::time::Instant;

fn measure(label: &str, batches: usize, mut run: impl FnMut() -> usize, expected: usize) {
    assert_eq!(run(), expected, "{label}: validation failed");
    let start = Instant::now();
    let mut sum = 0_usize;
    for _ in 0..batches {
        sum = sum.wrapping_add(black_box(run()));
    }
    let elapsed = start.elapsed().as_nanos();
    assert_eq!(sum, expected.wrapping_mul(batches));
    println!("COST {label} {} {batches} {expected}", elapsed);
}

fn descriptors(n: usize, stride: u32) {
    let inputs: Vec<_> = (0..2 * n)
        .map(|i| {
            let slot = (i % n) as u32 * stride;
            DeferredSlot {
                heap: 64,
                index: slot,
                handle: 96 + (i as u64) * 32,
                twin: None,
            }
        })
        .collect();
    let batches = (500_000 / n).max(1);
    let reference = unique_deferred(inputs.iter().copied());
    assert_eq!(reference.writes.len(), n);
    for (i, slot) in reference.writes.iter().enumerate() {
        assert_eq!(slot.handle, inputs[n + i].handle);
        assert_eq!(reference.destinations[&(slot.heap, slot.index)], i);
    }
    measure(
        &format!("plan-{n}-stride{stride}"),
        batches,
        || {
            let p = unique_deferred(black_box(&inputs).iter().copied());
            black_box(&p.writes);
            p.destinations.len()
        },
        n,
    );
    let queries: Vec<_> = (0..n).map(|i| (64, (i as u32) * stride)).collect();
    for hits in [0, 50, 100] {
        let mixed: Vec<_> = queries
            .iter()
            .enumerate()
            .map(|(i, &(h, s))| if i % 100 < hits { (h, s) } else { (h + 8, s) })
            .collect();
        let expected = (0..n).filter(|i| i % 100 < hits).count();
        measure(
            &format!("lookup-{n}-stride{stride}-hit{hits}"),
            batches,
            || {
                black_box(&mixed)
                    .iter()
                    .filter(|key| reference.destinations.contains_key(key))
                    .count()
            },
            expected,
        );
    }
}

fn buffer_ranges(remap: bool) {
    let mut slots = GuestSlots::default();
    let mut turn = 0_u32;
    const N: u32 = 512;
    let address = |slot: u32, turn: u32| {
        0x400000
            + u64::from(slot / 8) * 0x1000
            + if remap {
                u64::from(turn % 2) * 0x800000
            } else {
                0
            }
    };
    measure(
        if remap {
            "range-update-remap"
        } else {
            "range-update-same"
        },
        1000,
        || {
            turn += 1;
            for slot in 0..N {
                let lo = address(slot, turn);
                slots.update(slot, Some(((lo, lo + 512), [slot, turn])));
            }
            black_box(&slots);
            slots.key(N - 1).unwrap()[0] as usize
        },
        (N - 1) as usize,
    );
    let mut observed = slots.overlapping(address(16, turn), address(16, turn) + 512);
    observed.sort_unstable();
    assert_eq!(observed, (16..24).collect::<Vec<_>>());
    assert_eq!(slots.key(16), Some([16, turn]));
    if remap {
        assert!(
            slots
                .overlapping(address(16, turn + 1), address(16, turn + 1) + 512)
                .is_empty()
        );
    }
}

fn compute(n: usize, concurrent: bool) {
    use DispatchGrid::*;
    let sequence: Vec<_> = (0..n)
        .map(|i| match i % 17 {
            2 => Indirect,
            4 => Dropped,
            7 => Barrier,
            13 => SkinFill(i),
            _ => Direct,
        })
        .collect();
    let mut expected = Vec::new();
    let mut index = 0;
    for g in &sequence {
        match g {
            SkinFill(k) => expected.push(ComputeStep::SkinFill(*k)),
            Barrier => {}
            IndirectEarly => unreachable!("not generated"),
            Direct | Indirect | Dropped => {
                if *g == Indirect {
                    expected.push(ComputeStep::Translate(index));
                }
                if *g != Dropped {
                    expected.push(ComputeStep::Dispatch(index));
                }
                index += 1;
            }
        }
    }
    let mut steps = Vec::new();
    plan(&sequence, concurrent, &mut steps);
    assert_eq!(
        steps
            .iter()
            .copied()
            .filter(|s| *s != ComputeStep::Barrier)
            .collect::<Vec<_>>(),
        expected
    );
    let label = format!(
        "compute-{n}-{}",
        if concurrent { "concurrent" } else { "serial" }
    );
    let count = steps.len();
    println!("WORK {label} {} {count}", expected.len());
    measure(
        &label,
        500_000 / n,
        || {
            plan(black_box(&sequence), concurrent, &mut steps);
            black_box(&steps);
            steps.len()
        },
        count,
    );
}

#[test]
#[ignore = "release-mode paired timing fixture"]
fn frame_work_cost_samples() {
    println!("REV {}", env!("METALVI_BENCH_REV"));
    for (n, stride) in [(172, 1), (568, 37), (2048, 1)] {
        descriptors(n, stride);
    }
    for remap in [false, true] {
        buffer_ranges(remap);
    }
    for n in [4, 37, 128] {
        for concurrent in [false, true] {
            compute(n, concurrent);
        }
    }
}

include!("frame_bench_plan_adapter.rs");
