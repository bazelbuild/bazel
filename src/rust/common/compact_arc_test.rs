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

use std::alloc::Layout;
use std::cmp::Ordering as CmpOrdering;
use std::collections::HashSet;
use std::marker::PhantomPinned;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use compact_alloc::CompactAllocator;
use compact_arc::{CompactArc, CompactArcTarget};
use googletest::{expect_eq, expect_false, expect_ne, expect_true, gtest};

struct DropCounter(Arc<AtomicUsize>);

impl Drop for DropCounter {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[repr(C)]
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct TestBytesDst {
    len: u32,
    bytes: [u8],
}

// SAFETY: `align_of::<u32>()` matches `TestBytesDst`'s alignment, `len` is never mutated after
// initialization, and `from_ptr` only reads the initialized `len: u32` header.
unsafe impl CompactArcTarget for TestBytesDst {
    const ALIGN: usize = align_of::<u32>();

    unsafe fn from_ptr(ptr: *mut u8) -> *mut Self {
        // SAFETY: Caller guarantees `ptr` points to an initialized `TestBytesDst` aligned to `u32`.
        let len = unsafe { ptr.cast::<u32>().read() } as usize;
        ptr::slice_from_raw_parts_mut(ptr, len) as *mut Self
    }
}

impl TestBytesDst {
    fn new_arc(bytes: &[u8]) -> CompactArc<Self> {
        let (layout, bytes_offset) = Layout::new::<u32>()
            .extend(Layout::array::<u8>(bytes.len()).expect("byte array layout must not overflow"))
            .expect("TestBytesDst layout must not overflow");
        // SAFETY: `layout.size()` matches `TestBytesDst` with `bytes.len()` trailing bytes, and
        // `init` writes both `len` and `bytes` within `0..layout.size()`.
        unsafe {
            CompactArc::new_unsized(layout.size(), |data| {
                data.cast::<u32>().write(u32::try_from(bytes.len()).expect("len fits in u32"));
                ptr::copy_nonoverlapping(bytes.as_ptr(), data.add(bytes_offset), bytes.len());
            })
        }
    }
}

#[repr(C)]
struct TestDropSlice {
    len: u32,
    items: [DropCounter],
}

// SAFETY: `align_of::<DropCounter>()` matches `TestDropSlice`'s alignment, `len` is never mutated
// after initialization, and `from_ptr` only reads the initialized `len: u32` header.
unsafe impl CompactArcTarget for TestDropSlice {
    const ALIGN: usize = align_of::<DropCounter>();

    unsafe fn from_ptr(ptr: *mut u8) -> *mut Self {
        // SAFETY: Caller guarantees `ptr` points to an initialized `TestDropSlice` aligned to
        // `DropCounter` (which is at least `align_of::<u32>()`).
        let len = unsafe { ptr.cast::<u32>().read() } as usize;
        ptr::slice_from_raw_parts_mut(ptr, len) as *mut Self
    }
}

impl TestDropSlice {
    fn new_arc(items: Vec<DropCounter>) -> CompactArc<Self> {
        let len = items.len();
        let (layout, items_offset) = Layout::new::<u32>()
            .extend(
                Layout::array::<DropCounter>(len).expect("DropCounter layout must not overflow"),
            )
            .expect("TestDropSlice layout must not overflow");
        // SAFETY: `layout.size()` matches `TestDropSlice` with `len` trailing `DropCounter`s, and
        // `init` initializes `len` and all `items` without panicking.
        unsafe {
            CompactArc::new_unsized(layout.size(), |data| {
                data.cast::<u32>().write(u32::try_from(len).expect("len fits in u32"));
                let dst = data.add(items_offset).cast::<DropCounter>();
                for (i, item) in items.into_iter().enumerate() {
                    dst.add(i).write(item);
                }
            })
        }
    }
}

#[repr(C, align(64))]
struct TestAlignedDst {
    len: u32,
    words: [u64],
}

// SAFETY: `64` matches `#[repr(C, align(64))]`, `len` is never mutated after initialization, and
// `from_ptr` only reads the initialized `len: u32` header.
unsafe impl CompactArcTarget for TestAlignedDst {
    const ALIGN: usize = 64;

    unsafe fn from_ptr(ptr: *mut u8) -> *mut Self {
        // SAFETY: Caller guarantees `ptr` points to an initialized 64-byte-aligned `TestAlignedDst`.
        let len = unsafe { ptr.cast::<u32>().read() } as usize;
        ptr::slice_from_raw_parts_mut(ptr, len) as *mut Self
    }
}

impl TestAlignedDst {
    fn new_arc(words: &[u64]) -> CompactArc<Self> {
        let (layout, words_offset) = Layout::new::<u32>()
            .extend(Layout::array::<u64>(words.len()).expect("words layout must not overflow"))
            .expect("TestAlignedDst layout must not overflow");
        // SAFETY: `layout.size()` matches `TestAlignedDst` with `words.len()` trailing `u64`s, and
        // `init` writes both `len` and `words` within `0..layout.size()`.
        unsafe {
            CompactArc::new_unsized(layout.size(), |data| {
                data.cast::<u32>().write(u32::try_from(words.len()).expect("len fits in u32"));
                ptr::copy_nonoverlapping(
                    words.as_ptr(),
                    data.add(words_offset).cast::<u64>(),
                    words.len(),
                );
            })
        }
    }
}

#[repr(C)]
struct TestRefSlice<'a> {
    len: u32,
    refs: [&'a u64],
}

// SAFETY: `align_of::<&u64>()` matches `TestRefSlice`'s alignment, `len` is never mutated after
// initialization, and `from_ptr` only reads the initialized `len: u32` header.
unsafe impl<'a> CompactArcTarget for TestRefSlice<'a> {
    const ALIGN: usize = align_of::<&'a u64>();

    unsafe fn from_ptr(ptr: *mut u8) -> *mut Self {
        // SAFETY: Caller guarantees `ptr` points to an initialized `TestRefSlice` aligned to
        // `&u64` (which is at least `align_of::<u32>()`).
        let len = unsafe { ptr.cast::<u32>().read() } as usize;
        ptr::slice_from_raw_parts_mut(ptr, len) as *mut Self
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

#[gtest]
fn unsized_target_supports_compact_handle_traits_mutation_and_drop() {
    fn assert_send_sync_unpin<T: Send + Sync + Unpin>() {}
    assert_send_sync_unpin::<CompactArc<TestBytesDst>>();
    expect_eq!(size_of::<&TestBytesDst>(), 2 * size_of::<usize>());
    expect_eq!(size_of::<CompactArc<TestBytesDst>>(), 4);
    expect_eq!(align_of::<CompactArc<TestBytesDst>>(), 4);
    expect_eq!(size_of::<Option<CompactArc<TestBytesDst>>>(), 4);

    let empty = TestBytesDst::new_arc(b"");
    expect_eq!(size_of_val(&*empty), 4);
    expect_eq!(empty.len, 0);
    expect_eq!(&empty.bytes, b"");

    let mut a = TestBytesDst::new_arc(b"hello");
    expect_eq!(size_of_val(&*a), 12);
    let b = TestBytesDst::new_arc(b"hello");
    let c = TestBytesDst::new_arc(b"world");
    expect_eq!(a, b);
    expect_false!(CompactArc::ptr_eq(&a, &b));
    expect_ne!(a, c);
    expect_true!(a < c);
    expect_eq!(a.cmp(&CompactArc::clone(&a)), CmpOrdering::Equal);
    expect_eq!(format!("{a:p}"), format!("{:p}", CompactArc::as_ptr(&a)));

    let mut set = HashSet::new();
    expect_true!(set.insert(CompactArc::clone(&a)));
    expect_false!(set.insert(CompactArc::clone(&b)));
    expect_true!(set.contains(&*a));
    drop(set);

    CompactArc::get_mut(&mut a).expect("unique owner must return Some").bytes[0] = b'H';
    expect_eq!(&a.bytes, b"Hello");
    let shared = CompactArc::clone(&a);
    expect_true!(CompactArc::get_mut(&mut a).is_none());
    drop(shared);

    let drops = Arc::new(AtomicUsize::new(0));
    let slice = TestDropSlice::new_arc(vec![
        DropCounter(Arc::clone(&drops)),
        DropCounter(Arc::clone(&drops)),
        DropCounter(Arc::clone(&drops)),
    ]);
    let clone = CompactArc::clone(&slice);
    expect_eq!(slice.items.len(), 3);
    drop(slice);
    expect_eq!(drops.load(Ordering::Relaxed), 0);
    drop(clone);
    expect_eq!(drops.load(Ordering::Relaxed), 3);

    let empty_drops = TestDropSlice::new_arc(Vec::new());
    expect_eq!(empty_drops.items.len(), 0);
    drop(empty_drops);
}

#[gtest]
fn unsized_over_aligned_oversized_and_covariant_targets_work() {
    let mut aligned = TestAlignedDst::new_arc(&[11, 22, 33]);
    expect_eq!(CompactArc::as_ptr(&aligned).addr() % 64, 0);
    expect_eq!(&aligned.words, &[11, 22, 33]);
    CompactArc::get_mut(&mut aligned).expect("unique owner").words[1] = 99;
    expect_eq!(&aligned.words, &[11, 99, 33]);

    let large = TestAlignedDst::new_arc(&vec![0x55u64; 2_048]);
    expect_eq!(CompactArc::as_ptr(&large).addr() % 64, 0);
    expect_eq!(large.words.len(), 2_048);
    expect_true!(large.words.iter().all(|&w| w == 0x55));

    fn shorten<'a>(
        _anchor: &'a u64,
        arc: CompactArc<TestRefSlice<'a>>,
    ) -> CompactArc<TestRefSlice<'a>> {
        arc
    }
    static VALUES: [u64; 2] = [7, 42];
    let (layout, refs_offset) = Layout::new::<u32>()
        .extend(Layout::array::<&'static u64>(2).expect("refs layout"))
        .expect("TestRefSlice layout");
    // SAFETY: `layout.size()` matches `TestRefSlice` with 2 trailing `&'static u64` elements, and
    // `init` initializes `len` and both references within `0..layout.size()`.
    let arc: CompactArc<TestRefSlice<'static>> = unsafe {
        CompactArc::new_unsized(layout.size(), |data| {
            data.cast::<u32>().write(2);
            let dst = data.add(refs_offset).cast::<&'static u64>();
            dst.write(&VALUES[0]);
            dst.add(1).write(&VALUES[1]);
        })
    };
    let local = 1u64;
    let shortened = shorten(&local, arc);
    expect_eq!(*shortened.refs[0], 7);
    expect_eq!(*shortened.refs[1], 42);
}

#[gtest]
fn concurrent_unsized_clone_read_and_drop_across_threads() {
    const THREADS: usize = 16;
    const ITERS: usize = 300;
    const COUNT: usize = 32;

    let drops = Arc::new(AtomicUsize::new(0));
    let mut expected_drops = 0;
    let shared: Vec<CompactArc<TestDropSlice>> = (0..COUNT)
        .map(|i| {
            let len = (i % 4) + 1;
            expected_drops += len;
            TestDropSlice::new_arc((0..len).map(|_| DropCounter(Arc::clone(&drops))).collect())
        })
        .collect();

    let per_thread: Vec<Vec<CompactArc<TestDropSlice>>> =
        (0..THREADS).map(|_| shared.iter().map(CompactArc::clone).collect()).collect();
    drop(shared);

    thread::scope(|s| {
        for (t, batch) in per_thread.into_iter().enumerate() {
            s.spawn(move || {
                for i in 0..ITERS {
                    let idx = (t * 5 + i) % batch.len();
                    let cloned = CompactArc::clone(&batch[idx]);
                    assert_eq!(cloned.items.len(), (idx % 4) + 1);
                    drop(cloned);
                }
                drop(batch);
            });
        }
    });

    expect_eq!(drops.load(Ordering::Relaxed), expected_drops);
}

#[gtest]
#[should_panic(expected = "intentional init panic")]
fn new_unsized_init_panic_reclaims_page() {
    struct VerifyReclaimed;
    impl Drop for VerifyReclaimed {
        fn drop(&mut self) {
            assert!(CompactAllocator::evict_empty_pages() >= 1);
        }
    }

    let _ = CompactAllocator::evict_empty_pages();
    let _verify = VerifyReclaimed;
    // SAFETY: `init` always panics and never returns normally, so `CompactArc::new_unsized` frees
    // the raw block without constructing or dropping `TestBytesDst`.
    let _arc: CompactArc<TestBytesDst> = unsafe {
        CompactArc::new_unsized(size_of::<u32>(), |_| {
            panic!("intentional init panic");
        })
    };
}
