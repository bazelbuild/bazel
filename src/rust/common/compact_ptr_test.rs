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

use std::collections::HashSet;
use std::ptr::{self, NonNull};
use std::sync::atomic::Ordering;
use std::sync::Barrier;
use std::thread;

use compact_ptr::{PageLease, PageTable};
use googletest::{expect_eq, expect_ne, expect_true, gtest};

fn load_base(table: &PageTable, page_id: u32) -> *mut u8 {
    table.bases()[page_id as usize].load(Ordering::Relaxed)
}

fn box_base(buf: &mut Box<u64>) -> NonNull<u8> {
    NonNull::from(&mut **buf).cast::<u8>()
}

#[gtest]
fn page_table_constants_match_expected_layout() {
    expect_true!(PageTable::ALIGN.is_power_of_two());
    expect_eq!(PageTable::MAX_PAGES, 1 << 19);
    expect_eq!(load_base(PageTable::global(), 0), ptr::null_mut());
}

#[gtest]
fn register_and_drop_lease_update_bases_table() {
    let mut buf = Box::new(0u64);
    let base = box_base(&mut buf);
    let table = PageTable::global();

    let lease = PageTable::register(base);
    let id = lease.page_id();
    expect_ne!(id, 0);
    expect_true!((id as usize) < PageTable::MAX_PAGES);
    expect_eq!(load_base(table, id), base.as_ptr());

    drop(lease);
    expect_eq!(load_base(table, id), ptr::null_mut());

    // Re-registering after drop reuses the freed ID (exercising `free_ids.pop()`).
    let lease2 = PageTable::register(base);
    expect_eq!(lease2.page_id(), id);
    expect_eq!(load_base(table, lease2.page_id()), base.as_ptr());
}

#[gtest]
fn register_reuses_freed_ids() {
    let table = PageTable::global();
    let mut bufs: Vec<Box<u64>> = (0..16).map(|_| Box::new(0u64)).collect();
    let mut first_ids: HashSet<u32> = HashSet::with_capacity(bufs.len());
    {
        let mut leases: Vec<PageLease> = Vec::with_capacity(bufs.len());
        for buf in &mut bufs {
            let lease = PageTable::register(box_base(buf));
            expect_true!(first_ids.insert(lease.page_id()));
            leases.push(lease);
        }
    }

    let mut reused_ids: HashSet<u32> = HashSet::with_capacity(bufs.len());
    let mut leases: Vec<PageLease> = Vec::with_capacity(bufs.len());
    for buf in &mut bufs {
        let base = box_base(buf);
        let lease = PageTable::register(base);
        expect_true!(reused_ids.insert(lease.page_id()));
        expect_eq!(load_base(table, lease.page_id()), base.as_ptr());
        leases.push(lease);
    }
    expect_eq!(reused_ids, first_ids);
}

#[gtest]
fn concurrent_register_and_drop_across_threads() {
    const THREADS: usize = 8;
    const PAGES_PER_THREAD: usize = 4;
    const ROUNDS: usize = 200;

    let table = PageTable::global();
    let barrier = Barrier::new(THREADS);

    // Phase 1: Register 32 pages concurrently (synchronizing thread startup before the loop so a
    // panic inside `register` cannot hang sibling threads on a post-loop barrier), then verify
    // every ID is distinct and every slot maps to its buffer while all 32 remain live.
    let mut registered_batches: Vec<Vec<(PageLease, Box<u64>)>> = Vec::with_capacity(THREADS);
    thread::scope(|s| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = &barrier;
                s.spawn(move || {
                    barrier.wait();
                    (0..PAGES_PER_THREAD)
                        .map(|_| {
                            let mut buf = Box::new(0u64);
                            let lease = PageTable::register(box_base(&mut buf));
                            (lease, buf)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();

        for h in handles {
            registered_batches.push(h.join().expect("register thread must not panic"));
        }
    });

    let mut all_ids: HashSet<u32> = HashSet::with_capacity(THREADS * PAGES_PER_THREAD);
    for batch in &mut registered_batches {
        for (lease, buf) in batch {
            let id = lease.page_id();
            expect_ne!(id, 0);
            expect_true!(all_ids.insert(id), "Duplicate live page ID {id}");
            expect_eq!(load_base(table, id), box_base(buf).as_ptr());
        }
    }
    expect_eq!(all_ids.len(), THREADS * PAGES_PER_THREAD);

    // Phase 2: Drop each lease on a different thread than the one that registered it.
    registered_batches.rotate_left(1);
    thread::scope(|s| {
        for batch in registered_batches {
            s.spawn(move || {
                for (lease, _buf) in batch {
                    let id = lease.page_id();
                    drop(lease);
                    assert!(load_base(table, id).is_null());
                }
            });
        }
    });

    // Phase 3: Contend the free list across many register/drop rounds.
    thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(move || {
                let mut buf = Box::new(0u64);
                let base = box_base(&mut buf);
                for _ in 0..ROUNDS {
                    let lease = PageTable::register(base);
                    let id = lease.page_id();
                    assert_ne!(id, 0);
                    assert_eq!(load_base(table, id), base.as_ptr());
                    drop(lease);
                }
            });
        }
    });
}

#[gtest]
#[should_panic(expected = "8-byte-aligned")]
fn register_under_aligned_base_panics() {
    let mut buf = [0u8; 16];
    let misaligned = buf
        .iter_mut()
        .map(NonNull::from)
        .find(|p| p.addr().get() & (PageTable::ALIGN - 1) != 0)
        .expect("16-byte buffer must contain an unaligned byte");
    let _lease = PageTable::register(misaligned);
}
