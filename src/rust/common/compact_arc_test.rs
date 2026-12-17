// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::cmp::Ordering as CmpOrdering;
use std::collections::HashSet;
use std::marker::PhantomPinned;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use compact_alloc::CompactAllocator;
use compact_arc::CompactArc;
use googletest::{expect_eq, expect_false, expect_ne, expect_true, gtest};

struct DropCounter(Arc<AtomicUsize>);

impl Drop for DropCounter {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[gtest]
fn new_deref_clone_and_drop_run_destructor_once() {
    let drops = Arc::new(AtomicUsize::new(0));
    let a = CompactArc::new(DropCounter(Arc::clone(&drops)));
    expect_eq!(CompactArc::strong_count(&a), 1);

    let b = CompactArc::clone(&a);
    let c = CompactArc::clone(&b);
    expect_eq!(CompactArc::strong_count(&a), 3);
    expect_true!(CompactArc::ptr_eq(&a, &b));
    expect_true!(CompactArc::ptr_eq(&b, &c));
    expect_eq!(CompactArc::as_ptr(&a), CompactArc::as_ptr(&c));

    drop(a);
    expect_eq!(drops.load(Ordering::Relaxed), 0);
    expect_eq!(CompactArc::strong_count(&b), 2);

    drop(b);
    expect_eq!(drops.load(Ordering::Relaxed), 0);
    expect_eq!(CompactArc::strong_count(&c), 1);

    drop(c);
    expect_eq!(drops.load(Ordering::Relaxed), 1);
}

#[gtest]
fn get_mut_and_try_unwrap_require_unique_owner() {
    let mut a = CompactArc::new(String::from("hello"));
    expect_eq!(CompactArc::get_mut(&mut a).map(|s| s.as_str()), Some("hello"));
    CompactArc::get_mut(&mut a).expect("unique owner must return Some").push_str(" world");
    expect_eq!(&*a, "hello world");

    let mut b = CompactArc::clone(&a);
    expect_true!(CompactArc::get_mut(&mut a).is_none());
    let err = CompactArc::try_unwrap(a).expect_err("shared arc must not unwrap");
    expect_eq!(CompactArc::strong_count(&b), 2);
    // Drop the other handle on another thread to exercise cross-thread Acquire/Release handoff.
    thread::spawn(move || drop(err)).join().expect("drop thread must not panic");

    CompactArc::get_mut(&mut b)
        .expect("unique owner must return Some after cross-thread drop")
        .push('!');
    let unwrapped = CompactArc::try_unwrap(b).expect("sole owner must unwrap");
    expect_eq!(unwrapped, "hello world!");
}

#[gtest]
fn try_unwrap_moves_value_without_running_destructor_early() {
    let _ = CompactAllocator::evict_empty_pages();
    let drops = Arc::new(AtomicUsize::new(0));
    let arc = CompactArc::new(DropCounter(Arc::clone(&drops)));
    let unwrapped = CompactArc::try_unwrap(arc).ok().expect("sole owner must unwrap");
    expect_eq!(drops.load(Ordering::Relaxed), 0);
    expect_eq!(CompactAllocator::evict_empty_pages(), 1);

    drop(unwrapped);
    expect_eq!(drops.load(Ordering::Relaxed), 1);
}

#[gtest]
fn over_aligned_oversized_and_zero_sized_types_work() {
    #[repr(align(128))]
    #[derive(Debug, PartialEq, Eq)]
    struct Aligned128([u64; 16]);

    let aligned = CompactArc::new(Aligned128([7; 16]));
    expect_eq!(CompactArc::as_ptr(&aligned).addr() % 128, 0);
    expect_eq!(aligned.0, [7; 16]);

    let oversized = CompactArc::new([0xABu8; 16_384]);
    expect_true!(oversized.iter().all(|&b| b == 0xAB));

    let zst = CompactArc::new(());
    let zst2 = CompactArc::clone(&zst);
    expect_true!(CompactArc::ptr_eq(&zst, &zst2));
    drop(zst2);
    expect_eq!(CompactArc::try_unwrap(zst), Ok(()));
}

#[gtest]
fn standard_traits() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_unpin<T: Unpin>() {}
    assert_send_sync::<CompactArc<u64>>();
    assert_unpin::<CompactArc<PhantomPinned>>();

    let a = CompactArc::from(10u32);
    let b = CompactArc::new(10u32);
    let c = CompactArc::new(20u32);
    let d: CompactArc<u32> = CompactArc::default();

    expect_eq!(a, b);
    expect_false!(CompactArc::ptr_eq(&a, &b));
    expect_ne!(a, c);
    expect_true!(a < c);
    expect_eq!(a.cmp(&CompactArc::clone(&a)), CmpOrdering::Equal);
    expect_eq!(*d, 0);
    expect_eq!(a.as_ref(), &10u32);

    let mut set = HashSet::new();
    expect_true!(set.insert(CompactArc::clone(&a)));
    expect_false!(set.insert(CompactArc::clone(&b)));
    expect_true!(set.insert(CompactArc::clone(&c)));
    expect_true!(set.contains(&10u32));

    expect_eq!(format!("{a:?}"), "10");
    expect_eq!(format!("{a}"), "10");
    expect_eq!(format!("{a:p}"), format!("{:p}", CompactArc::as_ptr(&a)));
}

#[gtest]
fn covariant_over_t() {
    fn shorten<'a>(_anchor: &'a u64, arc: CompactArc<&'a u64>) -> CompactArc<&'a u64> {
        arc
    }
    static VALUE: u64 = 99;
    let arc: CompactArc<&'static u64> = CompactArc::new(&VALUE);
    let local = 1u64;
    let shortened = shorten(&local, arc);
    expect_eq!(**shortened, 99);
}

#[gtest]
#[should_panic(expected = "intentional drop panic")]
fn drop_panic_still_reclaims_page() {
    struct VerifyReclaimed;
    impl Drop for VerifyReclaimed {
        fn drop(&mut self) {
            assert!(CompactAllocator::evict_empty_pages() >= 1);
        }
    }
    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("intentional drop panic");
        }
    }

    let _ = CompactAllocator::evict_empty_pages();
    let _verify = VerifyReclaimed;
    let _arc = CompactArc::new(PanicOnDrop);
}

#[gtest]
fn concurrent_clone_read_and_drop_across_threads() {
    const THREADS: usize = 16;
    const ITERS: usize = 500;

    struct Payload {
        id: usize,
        _counter: DropCounter,
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let shared: Vec<CompactArc<Payload>> = (0..64)
        .map(|id| CompactArc::new(Payload { id, _counter: DropCounter(Arc::clone(&drops)) }))
        .collect();

    // Give each thread its own cloned batch and drop the main thread's originals before joining so
    // worker threads race on the final `1 -> 0` drop as well as concurrent clones and reads.
    let per_thread: Vec<Vec<CompactArc<Payload>>> =
        (0..THREADS).map(|_| shared.iter().map(CompactArc::clone).collect()).collect();
    drop(shared);

    thread::scope(|s| {
        for (t, batch) in per_thread.into_iter().enumerate() {
            s.spawn(move || {
                for i in 0..ITERS {
                    let idx = (t * 7 + i) % batch.len();
                    let cloned = CompactArc::clone(&batch[idx]);
                    assert_eq!(cloned.id, idx);
                    let fresh = CompactArc::new(idx);
                    assert_eq!(*fresh, idx);
                    drop(cloned);
                }
                drop(batch);
            });
        }
    });

    expect_eq!(drops.load(Ordering::Relaxed), 64);
}

#[gtest]
fn nested_compact_arc_drop_does_not_deadlock() {
    let drops = Arc::new(AtomicUsize::new(0));
    let nested = CompactArc::new(CompactArc::new(DropCounter(Arc::clone(&drops))));
    drop(nested);
    expect_eq!(drops.load(Ordering::Relaxed), 1);
}

#[gtest]
fn concurrent_try_unwrap_race_unwraps_at_most_once() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 200;

    let drops = Arc::new(AtomicUsize::new(0));
    let barrier = Barrier::new(THREADS);

    for round in 0..ROUNDS {
        let root = CompactArc::new(DropCounter(Arc::clone(&drops)));
        let clones: Vec<CompactArc<DropCounter>> =
            (0..THREADS).map(|_| CompactArc::clone(&root)).collect();
        drop(root);

        let round_unwrapped = AtomicUsize::new(0);
        thread::scope(|s| {
            for handle in clones {
                let barrier = &barrier;
                let round_unwrapped = &round_unwrapped;
                s.spawn(move || {
                    barrier.wait();
                    if let Ok(val) = CompactArc::try_unwrap(handle) {
                        round_unwrapped.fetch_add(1, Ordering::Relaxed);
                        drop(val);
                    }
                });
            }
        });

        expect_true!(round_unwrapped.load(Ordering::Relaxed) <= 1);
        expect_eq!(drops.load(Ordering::Relaxed), round + 1);
    }
}
