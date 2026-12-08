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

//! 32-bit page-compressed pointers.

use std::mem;
use std::num::NonZeroU32;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

/// Allocator for 19-bit page IDs in `1..PageTable::MAX_PAGES`.
struct IdPool {
    /// Next never-allocated page ID to hand out when `free_ids` is empty (starts at `1`).
    next_id: u32,
    /// Recycled page IDs returned when a [`PageLease`] is dropped, reused in LIFO order.
    free_ids: Vec<NonZeroU32>,
}

impl IdPool {
    fn new() -> Self {
        Self { next_id: 1, free_ids: Vec::new() }
    }

    fn try_alloc(&mut self) -> Option<NonZeroU32> {
        if let Some(id) = self.free_ids.pop() {
            return Some(id);
        }
        let id = self.next_id;
        if (id as usize) >= PageTable::MAX_PAGES {
            return None;
        }
        self.next_id = id + 1;
        NonZeroU32::new(id)
    }
}

/// One `bases` entry in [`PageTable`]: an [`AtomicPtr<u8>`] that code outside this module can only
/// load.
#[repr(transparent)]
pub struct Slot(AtomicPtr<u8>);

impl Slot {
    /// Loads the page base; see [`AtomicPtr::load`].
    #[must_use]
    #[inline]
    pub fn load(&self, order: Ordering) -> *mut u8 {
        self.0.load(order)
    }
}

/// Owned lease for a registered slot in [`PageTable`].
///
/// Dropping the lease clears its slot in [`PageTable`] and recycles its `page_id` for future
/// registrations. `PageLease` is neither `Copy` nor `Clone`, so only the lease owner can release
/// the slot.
#[derive(Debug)]
#[repr(transparent)]
pub struct PageLease {
    page_id: NonZeroU32,
}

const _: () = assert!(size_of::<PageLease>() == 4, "PageLease size must be 4 bytes");
const _: () = assert!(
    size_of::<Option<PageLease>>() == 4,
    "Option<PageLease> must be 4 bytes via NonZeroU32 niche optimization"
);

impl PageLease {
    /// Returns the 19-bit `page_id` (`1..PageTable::MAX_PAGES`) assigned to this lease.
    #[must_use]
    #[inline]
    pub fn page_id(&self) -> u32 {
        self.page_id.get()
    }
}

impl Drop for PageLease {
    fn drop(&mut self) {
        GLOBAL_PAGES.unregister(self.page_id);
    }
}

/// Table mapping 19-bit page IDs (`1..524_288`) to [`Self::ALIGN`]-byte-aligned base addresses.
///
/// Index `0` is permanently reserved as a null/invalid sentinel, leaving `524,287` usable slots
/// (~32 GiB of 64 KiB pages):
/// - [`Self::register`] assigns a 19-bit `page_id`, stores `bases[page_id] = page_base`, and
///   returns an owned [`PageLease`].
/// - Dropping the [`PageLease`] clears `bases[page_id]` and recycles `page_id` for future
///   registrations.
///
/// `#[repr(C)]` with `bases` first keeps `bases` at byte offset `0` so lookups index
/// `bases[page_id]` without a struct-field displacement.
///
/// # Concurrency
/// [`Self::register`] and dropping [`PageLease`] may be called from any thread. Reads of a page's
/// `bases` slot take no lock, so they only observe a registration that happens-before them:
/// - A thread other than the one that called [`Self::register`] may read `bases[page_id]` only if
///   it learned `page_id` through a synchronizing operation (for example a mutex, a channel, or a
///   `Release` store read by an `Acquire` load).
/// - Learning `page_id` through a `Relaxed` atomic does not qualify: the slot may still read as
///   null.
/// - Every read expecting to observe this registration (rather than null or a recycled page's
///   base) must in turn happen-before the matching [`PageLease`] is dropped.
#[repr(C)]
pub struct PageTable {
    bases: [Slot; Self::MAX_PAGES],
    // Lazily boxed so static initialization is all-zeroes (placing `PageTable` in `.bss`
    // instead of emitting 4 MiB into `.data`).
    ids: Mutex<Option<Box<IdPool>>>,
}

const _: () =
    assert!(mem::offset_of!(PageTable, bases) == 0, "PageTable.bases must sit at byte offset 0");

static GLOBAL_PAGES: PageTable = PageTable {
    bases: [const { Slot(AtomicPtr::new(ptr::null_mut())) }; PageTable::MAX_PAGES],
    ids: Mutex::new(None),
};

impl PageTable {
    /// Minimum byte alignment required for registered base addresses (`8` bytes).
    pub const ALIGN: usize = 8;

    /// Maximum number of slots per [`PageTable`] (`524_288`, index `0` reserved; `524,287` usable
    /// slots).
    pub const MAX_PAGES: usize = 1 << Self::PAGE_ID_BITS;

    // 19-bit page IDs leave 13 bits for 8-byte word offsets inside a 32-bit compressed pointer
    // (64 KiB pages, ~32 GiB total). 524,288 slots keep `PageTable` at 4 MiB in `.bss` (128 KiB
    // of hot `bases` per 1 GiB of live pages, fitting in L2), while 64 KiB pages evenly divide
    // 2 MiB huge pages and limit internal fragmentation; 20 bits would double table size and L2
    // pressure, and 18 bits would double page size to 128 KiB.
    const PAGE_ID_BITS: u32 = 19;

    /// Returns the process-wide [`PageTable`].
    #[must_use]
    #[inline]
    pub fn global() -> &'static PageTable {
        &GLOBAL_PAGES
    }

    /// Returns a shared reference to the read-only `bases` array for direct lock-free atomic reads.
    #[must_use]
    #[inline]
    pub fn bases(&self) -> &[Slot; Self::MAX_PAGES] {
        &self.bases
    }

    /// Registers an [`Self::ALIGN`]-byte-aligned base address `page_base` in the process-wide
    /// [`PageTable`], storing it in `bases[page_id]` with `Ordering::Relaxed`, and returns an
    /// owned [`PageLease`].
    ///
    /// This method never dereferences `page_base`. Dropping the returned [`PageLease`] clears
    /// `bases[page_id]` and recycles `page_id` for future registrations.
    ///
    /// # Panics
    /// Panics if `page_base` is not [`Self::ALIGN`]-byte aligned or if the table exhausts all
    /// `524,287` usable slots.
    #[must_use]
    pub fn register(page_base: NonNull<u8>) -> PageLease {
        let addr = page_base.addr().get();
        assert!(
            addr & (Self::ALIGN - 1) == 0,
            "PageTable::register requires {}-byte-aligned base, got {page_base:p}",
            Self::ALIGN
        );
        let table = &GLOBAL_PAGES;
        let page_id = table
            .ids
            .lock()
            .expect("PageTable ids mutex must not be poisoned")
            .get_or_insert_with(|| Box::new(IdPool::new()))
            .try_alloc();
        let page_id = page_id
            .unwrap_or_else(|| panic!("PageTable exhausted all {} pages", Self::MAX_PAGES - 1));
        assert!(
            table.bases[page_id.get() as usize].load(Ordering::Relaxed).is_null(),
            "PageTable::register: freshly allocated page ID {page_id} already has a base"
        );
        table.bases[page_id.get() as usize].0.store(page_base.as_ptr(), Ordering::Relaxed);
        PageLease { page_id }
    }

    fn unregister(&self, page_id: NonZeroU32) {
        self.bases[page_id.get() as usize].0.store(ptr::null_mut(), Ordering::Relaxed);
        self.ids
            .lock()
            .expect("PageTable ids mutex must not be poisoned")
            .as_mut()
            .expect("registered page must have an initialized IdPool")
            .free_ids
            .push(page_id);
    }
}
