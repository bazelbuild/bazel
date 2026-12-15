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

use compact_ptr::{CompactPtr, PageLease, PageTable};
use googletest::{expect_eq, expect_ne, expect_true, gtest};

/// A 64 KiB heap-allocated `u64` buffer paired with its [`PageLease`].
///
/// `lease` is declared before `buf` so it drops (unregistering the slot) before `buf` is freed.
struct RegisteredPage {
    lease: PageLease,
    buf: Box<[u64]>,
}

impl RegisteredPage {
    fn new() -> Self {
        let mut buf = vec![0u64; PageTable::WORDS_PER_PAGE].into_boxed_slice();
        let base = NonNull::new(buf.as_mut_ptr().cast::<u8>()).expect("slice ptr must be non-null");
        let lease = PageTable::register(base);
        Self { lease, buf }
    }

    fn lease(&self) -> &PageLease {
        &self.lease
    }

    fn u64_base(&self) -> *mut u64 {
        self.buf.as_ptr().cast_mut()
    }
}

fn load_base(table: &PageTable, page_id: u32) -> *mut u8 {
    table.bases()[page_id as usize].load(Ordering::Relaxed)
}

fn box_base(buf: &mut Box<u64>) -> NonNull<u8> {
    NonNull::from(&mut **buf).cast::<u8>()
}

#[gtest]
fn page_table_constants_match_expected_layout() {
    expect_true!(PageTable::ALIGN.is_power_of_two());
    expect_true!(PageTable::PAGE_SIZE.is_power_of_two());
    expect_eq!(PageTable::WORDS_PER_PAGE * PageTable::ALIGN, PageTable::PAGE_SIZE);
    expect_eq!(PageTable::MAX_PAGES * PageTable::PAGE_SIZE, 32 << 30);
    expect_eq!(load_base(PageTable::global(), 0), ptr::null_mut());
}

#[gtest]
fn compact_ptr_layout_is_four_bytes_with_niche() {
    expect_eq!(size_of::<CompactPtr<u64>>(), 4);
    expect_eq!(align_of::<CompactPtr<u64>>(), 4);
    expect_eq!(size_of::<Option<CompactPtr<u64>>>(), 4);
}

#[gtest]
fn compact_ptr_is_covariant_over_t() {
    fn shorten<'a>(_anchor: &'a u64, p: CompactPtr<&'a u64>) -> CompactPtr<&'a u64> {
        p
    }
    let page = RegisteredPage::new();
    let cptr: CompactPtr<&'static u64> = CompactPtr::from_lease(page.lease(), 0);
    let local = 42u64;
    let shortened = shorten(&local, cptr);
    expect_eq!(shortened.page_id(), cptr.page_id());
    expect_eq!(shortened.byte_offset(), cptr.byte_offset());
    expect_eq!(shortened.as_ptr().addr(), cptr.as_ptr().addr());
}

#[gtest]
fn compact_ptr_cast_preserves_handle_and_address() {
    #[repr(align(64))]
    struct Aligned64 {}

    let page = RegisteredPage::new();
    let byte_ptr = CompactPtr::<u8>::from_lease(page.lease(), 64);
    let cast_u64: CompactPtr<u64> = byte_ptr.cast();
    let cast_aligned: CompactPtr<Aligned64> = byte_ptr.cast();
    expect_eq!(cast_u64.page_id(), byte_ptr.page_id());
    expect_eq!(cast_u64.byte_offset(), 64);
    expect_eq!(cast_u64.as_ptr().addr(), byte_ptr.as_ptr().addr());
    expect_eq!(cast_aligned.as_ptr().addr(), byte_ptr.as_ptr().addr());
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
fn from_lease_and_as_ptr_round_trip_across_offsets() {
    let page = RegisteredPage::new();
    let base = page.u64_base();
    let mut pairs: Vec<(CompactPtr<u64>, *mut u64)> = Vec::with_capacity(256);
    let mut seen: HashSet<CompactPtr<u64>> = HashSet::with_capacity(256);
    for i in 0..256usize {
        let byte_offset = i * PageTable::ALIGN;
        let ptr = base.wrapping_add(i);
        let cptr = CompactPtr::<u64>::from_lease(page.lease(), byte_offset);
        expect_eq!(cptr.page_id(), page.lease().page_id());
        expect_eq!(cptr.byte_offset(), byte_offset);
        expect_eq!(cptr.as_ptr(), ptr);
        expect_eq!(CompactPtr::<u64>::from_lease(page.lease(), byte_offset), cptr);
        expect_eq!(format!("{cptr:p}"), format!("{ptr:p}"));
        expect_eq!(
            format!("{cptr:?}"),
            format!(
                "CompactPtr {{ page_id: {}, byte_offset: {byte_offset} }}",
                page.lease().page_id()
            )
        );
        expect_true!(seen.insert(cptr));
        pairs.push((cptr, ptr));
    }
    for (cptr, ptr) in pairs {
        expect_eq!(cptr.as_ptr(), ptr);
    }
}

#[gtest]
fn from_lease_and_as_ptr_round_trip_across_multiple_pages() {
    let num_pages = 64;
    let pages: Vec<RegisteredPage> = (0..num_pages).map(|_| RegisteredPage::new()).collect();
    let mut handles: Vec<(CompactPtr<u64>, *mut u64)> = Vec::with_capacity(num_pages * 5);
    for page in &pages {
        let base = page.u64_base();
        for &word_offset in &[0usize, 1, 2, 4095, 8191] {
            let ptr = base.wrapping_add(word_offset);
            let cptr = CompactPtr::<u64>::from_lease(page.lease(), word_offset * PageTable::ALIGN);
            handles.push((cptr, ptr));
        }
    }

    for (cptr, ptr) in handles {
        expect_eq!(cptr.as_ptr(), ptr);
    }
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
fn concurrent_register_encode_decode_and_drop_across_threads() {
    const THREADS: usize = 8;
    const ITEMS_PER_THREAD: usize = 512;

    struct ThreadBatch {
        page: RegisteredPage,
        expected_addrs: Vec<usize>,
    }

    // Phase 1: Register, encode, and decode concurrently across threads while holding all pages
    // live.
    let mut batches: Vec<ThreadBatch> = Vec::with_capacity(THREADS);
    thread::scope(|s| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(move || {
                    let page = RegisteredPage::new();
                    let base = page.u64_base();
                    let mut expected_addrs = Vec::with_capacity(ITEMS_PER_THREAD);
                    for i in 0..ITEMS_PER_THREAD {
                        let ptr = base.wrapping_add(i);
                        let cptr =
                            CompactPtr::<u64>::from_lease(page.lease(), i * PageTable::ALIGN);
                        assert_eq!(cptr.as_ptr(), ptr);
                        expected_addrs.push(ptr.addr());
                    }
                    ThreadBatch { page, expected_addrs }
                })
            })
            .collect();

        for h in handles {
            batches.push(h.join().expect("encode thread must not panic"));
        }
    });

    // Phase 2: Re-encode, decode, verify addresses, and drop (unregister) each batch on a
    // different thread than the one that registered it.
    batches.rotate_left(1);
    thread::scope(|s| {
        for batch in batches {
            s.spawn(move || {
                let base = batch.page.u64_base();
                for (i, expected_addr) in batch.expected_addrs.iter().enumerate() {
                    let cptr =
                        CompactPtr::<u64>::from_lease(batch.page.lease(), i * PageTable::ALIGN);
                    let decoded = cptr.as_ptr();
                    assert_eq!(decoded, base.wrapping_add(i));
                    assert_eq!(decoded.addr(), *expected_addr);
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

#[gtest]
#[should_panic(expected = "8-byte-aligned byte_offset < 65536")]
fn from_lease_misaligned_offset_panics() {
    let page = RegisteredPage::new();
    let _ = CompactPtr::<u8>::from_lease(page.lease(), 12);
}

#[gtest]
#[should_panic(expected = "8-byte-aligned byte_offset < 65536")]
fn from_lease_out_of_range_offset_panics() {
    let page = RegisteredPage::new();
    let _ = CompactPtr::<u8>::from_lease(page.lease(), PageTable::PAGE_SIZE);
}

#[gtest]
fn debug_formats_after_lease_drop_without_panicking() {
    let (page_id, cptr) = {
        let page = RegisteredPage::new();
        let id = page.lease().page_id();
        (id, CompactPtr::<u64>::from_lease(page.lease(), 8))
    };
    expect_eq!(format!("{cptr:?}"), format!("CompactPtr {{ page_id: {page_id}, byte_offset: 8 }}"));
}

#[gtest]
#[should_panic(expected = "unregistered or evicted page_id")]
fn as_ptr_after_lease_drop_panics() {
    let cptr = {
        let page = RegisteredPage::new();
        CompactPtr::<u64>::from_lease(page.lease(), 8)
    };
    let _ = cptr.as_ptr();
}
