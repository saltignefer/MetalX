use super::SubmitMailbox;
use std::hint::black_box;
use std::time::Instant;

#[test]
#[ignore = "release-mode paired timing fixture"]
fn queue_work_cost_samples() {
    const N: usize = 8192;
    let q = SubmitMailbox::new();
    for threaded in [false, true] {
        let start = Instant::now();
        let send = || {
            for i in 0..N {
                assert!(q.push(black_box(i), threaded && i % 32 == 0));
            }
        };
        let recv = || {
            for i in 0..N {
                let (packet, closed) = q.pop(None);
                assert!(!closed);
                let (v, frame) = packet.unwrap();
                assert_eq!(v, i);
                if frame {
                    q.frame_encoded();
                }
            }
        };
        if threaded {
            std::thread::scope(|s| {
                let producer = s.spawn(send);
                recv();
                producer.join().unwrap();
            });
        } else {
            send();
            recv();
        }
        assert!(q.is_empty());
        println!(
            "COST queue-{} {} {N} {N}",
            if threaded { "contended" } else { "burst" },
            start.elapsed().as_nanos()
        );
    }

    let start = Instant::now();
    const PRODUCERS: usize = 4;
    let gate = std::sync::Barrier::new(PRODUCERS + 1);
    std::thread::scope(|writers| {
        for source in 0..PRODUCERS {
            let gate = &gate;
            let queue = &q;
            writers.spawn(move || {
                gate.wait();
                for seq in 0..N / PRODUCERS {
                    assert!(queue.push(source * N + seq, seq % 16 == 0));
                }
            });
        }
        let mut delivered = [0; PRODUCERS];
        gate.wait();
        for _ in 0..N {
            let (packet, closed) = q.pop(None);
            assert!(!closed);
            let (id, frame) = packet.unwrap();
            let source = id / N;
            assert_eq!(id % N, delivered[source]);
            delivered[source] += 1;
            if frame {
                q.frame_encoded();
            }
        }
        assert_eq!(delivered, [N / PRODUCERS; PRODUCERS]);
    });
    assert!(q.is_empty());
    println!(
        "COST queue-four-producers {} {N} {N}",
        start.elapsed().as_nanos()
    );
}
