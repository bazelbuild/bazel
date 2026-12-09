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
use std::collections::HashSet;
use std::panic;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;

use compact_alloc::CompactAllocator;
use compact_ptr::{CompactPtr, PageTable};
use googletest::{expect_eq, expect_false, expect_true, gtest};

fn page_base(page_id: u32) -> *mut u8 {
    PageTable::global().bases()[page_id as usize].load(Ordering::Relaxed)
}

#[gtest]
fn alloc_write_read_and_dealloc_across_small_bins() {
    let sizes = [
        0usize,
        1,
        8,
        9,
        128,
        129,
        136,
        160,
        161,
        256,
        257,
        512,
        4_096,
        4_097,
        CompactAllocator::MAX_BLOCK_SIZE,
    ];

    // Allocate two blocks per size to verify non-overlap across bin and octave boundaries.
    let mut live: Vec<(CompactPtr<u8>, usize, u8)> = Vec::new();
    for (idx, &size) in sizes.iter().enumerate() {
        for copy in 0..2usize {
            let layout = Layout::from_size_align(size, 8).expect("valid layout");
            let cptr = CompactAllocator::alloc(layout);
            let ptr = cptr.as_ptr();
            expect_eq!(ptr.addr() % 8, 0);
            let fill = ((idx * 2 + copy) as u8).wrapping_mul(37).wrapping_add(1);
            if size > 0 {
                // SAFETY: `cptr` points to a freshly allocated block of at least `size` bytes.
                unsafe {
                    ptr.write_bytes(fill, size);
                }
            }
            live.push((cptr, size, fill));
        }
    }

    for &(cptr, size, fill) in &live {
        if size > 0 {
            // SAFETY: `cptr` is still live and was initialized with `fill` across `size` bytes.
            let slice = unsafe { std::slice::from_raw_parts(cptr.as_ptr(), size) };
            expect_true!(slice.iter().all(|&b| b == fill));
        }
    }

    for (cptr, _, _) in live {
        // SAFETY: Each `cptr` was returned by `CompactAllocator::alloc` and is freed once.
        unsafe {
            CompactAllocator::dealloc(cptr);
        }
    }
    let _ = CompactAllocator::evict_empty_pages();
}

#[gtest]
fn alloc_honors_alignments_up_to_64_bytes() {
    let mut live: Vec<(CompactPtr<u8>, usize, u8)> = Vec::new();
    let mut seq = 0u8;
    for &align in &[1usize, 2, 4, 8, 16, 32, 64] {
        for &size in &[1usize, align, align + 7, 4_097] {
            for _ in 0..2 {
                let layout = Layout::from_size_align(size, align).expect("valid layout");
                let cptr = CompactAllocator::alloc(layout);
                let ptr = cptr.as_ptr();
                let required = align.max(PageTable::ALIGN);
                expect_eq!(ptr.addr() % required, 0, "size={size}, align={align}, ptr={ptr:p}");
                seq = seq.wrapping_add(1);
                let fill = seq.wrapping_mul(29).wrapping_add(3);
                // SAFETY: `cptr` is a freshly allocated block of at least `size` bytes.
                unsafe {
                    ptr.write_bytes(fill, size);
                }
                live.push((cptr, size, fill));
            }
        }
    }

    for &(cptr, size, fill) in &live {
        // SAFETY: `cptr` is live and was initialized with `fill` across `size` bytes.
        let slice = unsafe { std::slice::from_raw_parts(cptr.as_ptr(), size) };
        expect_true!(slice.iter().all(|&b| b == fill));
    }

    for (cptr, _, _) in live {
        // SAFETY: Each `cptr` was allocated above and is freed once.
        unsafe {
            CompactAllocator::dealloc(cptr);
        }
    }
    let _ = CompactAllocator::evict_empty_pages();
}

#[gtest]
fn fill_multiple_pages_dealloc_reuse_and_evict() {
    let _ = CompactAllocator::evict_empty_pages();

    // 4_096-byte blocks fit 16 per 64 KiB page (`65_536 / 4_096 == 16`), so 48 blocks span 3 full
    // pages.
    let layout = Layout::from_size_align(4_096, 8).expect("valid layout");
    let mut handles: Vec<CompactPtr<u8>> =
        (0..48).map(|_| CompactAllocator::alloc(layout)).collect();
    let unique: HashSet<CompactPtr<u8>> = handles.iter().copied().collect();
    expect_eq!(unique.len(), handles.len());

    let page_ids: HashSet<u32> = handles.iter().map(|c| c.page_id()).collect();
    expect_eq!(page_ids.len(), 3);

    // Live pages must not be evicted.
    expect_eq!(CompactAllocator::evict_empty_pages(), 0);
    for &page_id in &page_ids {
        expect_false!(page_base(page_id).is_null());
    }

    // Free a subset (transitioning full pages back to non-full) and reallocate to exercise reuse.
    let freed: Vec<CompactPtr<u8>> = handles.drain(0..20).collect();
    for cptr in freed {
        // SAFETY: Each `cptr` was allocated above and is freed once.
        unsafe {
            CompactAllocator::dealloc(cptr);
        }
    }
    for _ in 0..20 {
        handles.push(CompactAllocator::alloc(layout));
    }
    let unique_after: HashSet<CompactPtr<u8>> = handles.iter().copied().collect();
    expect_eq!(unique_after.len(), 48);

    // Free everything and verify reuse stayed within the same 3 pages and `evict_empty_pages`
    // unregisters every empty page.
    let all_pages: HashSet<u32> = handles.iter().map(|c| c.page_id()).collect();
    expect_eq!(all_pages, page_ids);
    for cptr in handles {
        // SAFETY: Each `cptr` is live and freed once.
        unsafe {
            CompactAllocator::dealloc(cptr);
        }
    }
    let evicted = CompactAllocator::evict_empty_pages();
    expect_eq!(evicted, all_pages.len());
    for page_id in all_pages {
        expect_true!(page_base(page_id).is_null());
    }
    expect_eq!(CompactAllocator::evict_empty_pages(), 0);
}

#[gtest]
fn concurrent_alloc_dealloc_and_evict() {
    const PRODUCERS: usize = 4;
    const CONSUMERS: usize = 4;
    const ALLOCS_PER_PRODUCER: usize = 512;

    struct Allocation {
        cptr: CompactPtr<u8>,
        size: usize,
        tag: u8,
    }
    // SAFETY: Each `Allocation` uniquely owns its allocated block until deallocated.
    unsafe impl Send for Allocation {}

    let done = AtomicBool::new(false);
    let mut senders = Vec::with_capacity(CONSUMERS);
    let mut receivers = Vec::with_capacity(CONSUMERS);
    for _ in 0..CONSUMERS {
        let (tx, rx) = mpsc::channel::<Allocation>();
        senders.push(tx);
        receivers.push(rx);
    }

    thread::scope(|s| {
        let done_ref = &done;
        let evictor = s.spawn(move || {
            while !done_ref.load(Ordering::Relaxed) {
                let _ = CompactAllocator::evict_empty_pages();
                thread::yield_now();
            }
        });

        let consumer_handles: Vec<_> = receivers
            .into_iter()
            .map(|rx| {
                s.spawn(move || {
                    for alloc in rx {
                        // SAFETY: `alloc.cptr` is live and uniquely owned by this thread.
                        unsafe {
                            let slice = std::slice::from_raw_parts(alloc.cptr.as_ptr(), alloc.size);
                            assert!(slice.iter().all(|&b| b == alloc.tag));
                            CompactAllocator::dealloc(alloc.cptr);
                        }
                    }
                })
            })
            .collect();

        let producer_handles: Vec<_> = (0..PRODUCERS)
            .map(|t| {
                let tx = senders[t % CONSUMERS].clone();
                s.spawn(move || {
                    for i in 0..ALLOCS_PER_PRODUCER {
                        let size = match (t + i) % 4 {
                            0 => 16,
                            1 => 64,
                            2 => 512,
                            _ => 4_096,
                        };
                        let layout = Layout::from_size_align(size, 8).expect("valid layout");
                        let cptr = CompactAllocator::alloc(layout);
                        let tag = ((t * 31 + i) & 0xff) as u8;
                        // SAFETY: `cptr` points to a freshly allocated block of `size` bytes.
                        unsafe {
                            cptr.as_ptr().write_bytes(tag, size);
                        }
                        tx.send(Allocation { cptr, size, tag }).expect("consumer must be alive");
                    }
                })
            })
            .collect();
        drop(senders);

        for h in producer_handles {
            h.join().expect("producer thread must not panic");
        }
        for h in consumer_handles {
            h.join().expect("consumer thread must not panic");
        }
        done.store(true, Ordering::Relaxed);
        evictor.join().expect("evictor thread must not panic");
    });

    let _ = CompactAllocator::evict_empty_pages();
}

#[gtest]
fn dealloc_invalid_inputs_panic_without_poisoning_state() {
    let _ = CompactAllocator::evict_empty_pages();

    // Foreign `PageTable` page not owned by `CompactAllocator`.
    let mut foreign_buf = 0u64;
    let foreign_lease = PageTable::register(NonNull::from(&mut foreign_buf).cast());
    let foreign_cptr = CompactPtr::<u8>::from_lease(&foreign_lease, 0);
    let foreign_err = panic::catch_unwind(|| {
        // SAFETY: Intentionally passing a foreign `CompactPtr` to verify defensive panic.
        unsafe {
            CompactAllocator::dealloc(foreign_cptr);
        }
    });
    expect_true!(foreign_err.is_err());
    drop(foreign_lease);

    // Double-free on an empty page, then dealloc on an evicted page.
    let layout = Layout::from_size_align(32, 8).expect("valid layout");
    let cptr = CompactAllocator::alloc(layout);
    // SAFETY: `cptr` was just allocated and is freed once here.
    unsafe {
        CompactAllocator::dealloc(cptr);
    }
    let double_free_err = panic::catch_unwind(|| {
        // SAFETY: Intentionally double-freeing an empty page to verify defensive panic.
        unsafe {
            CompactAllocator::dealloc(cptr);
        }
    });
    expect_true!(double_free_err.is_err());

    expect_eq!(CompactAllocator::evict_empty_pages(), 1);
    let evicted_err = panic::catch_unwind(|| {
        // SAFETY: Intentionally passing an evicted `CompactPtr` to verify defensive panic.
        unsafe {
            CompactAllocator::dealloc(cptr);
        }
    });
    expect_true!(evicted_err.is_err());

    // Allocator must remain usable (not poisoned) after all panics above.
    let fresh = CompactAllocator::alloc(layout);
    // SAFETY: `fresh` was just allocated and is freed once.
    unsafe {
        CompactAllocator::dealloc(fresh);
    }
    expect_eq!(CompactAllocator::evict_empty_pages(), 1);
}

#[gtest]
#[should_panic(expected = "supports sizes up to")]
fn alloc_oversized_layout_panics() {
    let layout = Layout::from_size_align(CompactAllocator::MAX_BLOCK_SIZE + 8, 8).expect("valid");
    let _ = CompactAllocator::alloc(layout);
}

#[gtest]
#[should_panic(expected = "supports alignments up to")]
fn alloc_over_aligned_layout_panics() {
    let layout = Layout::from_size_align(64, CompactAllocator::MAX_ALIGN * 2).expect("valid");
    let _ = CompactAllocator::alloc(layout);
}
