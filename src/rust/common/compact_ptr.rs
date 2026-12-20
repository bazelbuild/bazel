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

use std::fmt::{self, Debug, Formatter, Pointer};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::mem;
use std::num::NonZeroU32;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

/// 4-byte non-null page-compressed pointer to `T`, backed by the process-wide [`PageTable`].
///
/// Modeled after [`NonNull<T>`]: a non-null, `Copy`, covariant, `!Send`/`!Sync` raw pointer
/// handle with niche optimization (`Option<CompactPtr<T>>` is also 4 bytes) and no lifetime
/// tracking. Dereferencing the pointer returned by [`Self::as_ptr`] is the caller's
/// responsibility.
///
/// Wraps a [`NonZeroU32`] packing a 19-bit `page_id` (`1..524_288`) and a 13-bit 8-byte word
/// offset (`0..8_192`) within a registered 64 KiB page:
/// - **Encode ([`Self::from_lease`])**: Packs `(lease.page_id() << 13) | (byte_offset >> 3)`
///   directly from an active [`PageLease`] without memory reads or locks.
/// - **Decode ([`Self::as_ptr`])**: Indexes `bases[cptr >> 13] + ((cptr & 0x1fff) << 3)` in
///   [`PageTable::global`].
#[repr(transparent)]
pub struct CompactPtr<T>(NonZeroU32, PhantomData<*const T>);

const _: () = assert!(size_of::<*mut u8>() == 8, "CompactPtr requires a 64-bit platform");
const _: () = assert!(size_of::<CompactPtr<u8>>() == 4, "CompactPtr size must be 4 bytes");
const _: () = assert!(align_of::<CompactPtr<u8>>() == 4, "CompactPtr alignment must be 4 bytes");
const _: () = assert!(
    size_of::<Option<CompactPtr<u8>>>() == 4,
    "Option<CompactPtr> must be 4 bytes via NonZeroU32 niche optimization"
);

impl<T> Copy for CompactPtr<T> {}

impl<T> Clone for CompactPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for CompactPtr<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T> Eq for CompactPtr<T> {}

impl<T> Hash for CompactPtr<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<T> Debug for CompactPtr<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompactPtr")
            .field("page_id", &self.page_id())
            .field("byte_offset", &self.byte_offset())
            .finish()
    }
}

impl<T> Pointer for CompactPtr<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Pointer::fmt(&self.as_ptr(), f)
    }
}

impl<T> CompactPtr<T> {
    /// Packs `lease`'s `page_id` and an 8-byte-aligned `byte_offset` (`0..PageTable::PAGE_SIZE`)
    /// into a 32-bit `CompactPtr`.
    ///
    /// Fails to compile if `align_of::<T>()` exceeds [`PageTable::ALIGN`].
    ///
    /// # Panics
    /// Panics if `byte_offset` is not [`PageTable::ALIGN`]-byte aligned or is `>=
    /// PageTable::PAGE_SIZE`.
    #[must_use]
    #[inline]
    pub fn from_lease(lease: &PageLease, byte_offset: usize) -> Self {
        const {
            assert!(
                align_of::<T>() <= PageTable::ALIGN,
                "CompactPtr<T> requires align_of::<T>() <= PageTable::ALIGN"
            );
        }
        assert!(
            byte_offset < PageTable::PAGE_SIZE && (byte_offset & (PageTable::ALIGN - 1)) == 0,
            "CompactPtr requires {}-byte-aligned byte_offset < {}, got {byte_offset}",
            PageTable::ALIGN,
            PageTable::PAGE_SIZE
        );
        let offset_words = (byte_offset >> PageTable::ALIGN_SHIFT) as u32;
        let raw = (lease.page_id() << PageTable::OFFSET_BITS) | offset_words;
        Self(
            NonZeroU32::new(raw).expect("non-zero page_id produces non-zero CompactPtr"),
            PhantomData,
        )
    }

    /// Returns the 19-bit `page_id` (`1..PageTable::MAX_PAGES`) encoded in this pointer.
    #[must_use]
    #[inline]
    pub fn page_id(self) -> u32 {
        self.0.get() >> PageTable::OFFSET_BITS
    }

    /// Returns the byte offset (`0..PageTable::PAGE_SIZE`) encoded in this pointer.
    #[must_use]
    #[inline]
    pub fn byte_offset(self) -> usize {
        ((self.0.get() & PageTable::OFFSET_MASK) as usize) << PageTable::ALIGN_SHIFT
    }

    /// Casts this pointer to another pointee type `U` without changing the encoded handle.
    ///
    /// Unlike [`Self::from_lease`], this does not restrict `align_of::<U>()` to
    /// [`PageTable::ALIGN`], so over-aligned allocations can still be addressed through a
    /// `CompactPtr` (just like [`NonNull::cast`]).
    #[must_use]
    #[inline]
    pub const fn cast<U>(self) -> CompactPtr<U> {
        CompactPtr(self.0, PhantomData)
    }

    /// Decodes this 32-bit `CompactPtr` back into its 64-bit `*mut T` address via
    /// [`PageTable::global`].
    ///
    /// Returns a raw pointer with the provenance of the base address registered for `page_id`,
    /// provided that registration happens-before this call (typically transitively through
    /// publishing `self`). If the [`PageLease`] was dropped and its `page_id` was recycled for
    /// another registration, this returns a pointer into the recycled registration.
    ///
    /// # Panics
    /// Panics if this handle's page slot in [`PageTable::global`] is currently empty
    /// (unregistered).
    #[must_use]
    #[inline]
    pub fn as_ptr(self) -> *mut T {
        GLOBAL_PAGES.decode(self)
    }
}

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
/// Index `0` is permanently reserved as a null/invalid sentinel, leaving `524_287` usable slots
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
    /// Minimum byte alignment required for registered base addresses and offsets (`8` bytes).
    pub const ALIGN: usize = 8;

    /// Number of [`Self::ALIGN`]-byte words addressable per registered slot (`8_192 == 1 << 13`).
    pub const WORDS_PER_PAGE: usize = 1 << Self::OFFSET_BITS;

    /// Addressable byte span per registered slot (`64 KiB` = `8_192` 8-byte words).
    pub const PAGE_SIZE: usize = Self::WORDS_PER_PAGE * Self::ALIGN;

    /// Maximum number of slots per [`PageTable`] (`524_288`, index `0` reserved; `524_287` usable
    /// slots).
    pub const MAX_PAGES: usize = 1 << Self::PAGE_ID_BITS;

    // 19-bit page IDs leave 13 bits for 8-byte word offsets inside a 32-bit compressed pointer
    // (64 KiB pages, ~32 GiB total). 524_288 slots keep `PageTable` at 4 MiB in `.bss` (128 KiB
    // of hot `bases` per 1 GiB of live pages, fitting in L2), while 64 KiB pages evenly divide
    // 2 MiB huge pages and limit internal fragmentation; 20 bits would double table size and L2
    // pressure, and 18 bits would double page size to 128 KiB.
    const ALIGN_SHIFT: u32 = Self::ALIGN.trailing_zeros();
    const OFFSET_BITS: u32 = 13;
    const OFFSET_MASK: u32 = (Self::WORDS_PER_PAGE - 1) as u32;
    const PAGE_ID_BITS: u32 = u32::BITS - Self::OFFSET_BITS;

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
    /// `524_287` usable slots.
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

    #[inline]
    fn decode<T>(&self, cptr: CompactPtr<T>) -> *mut T {
        let page_id = cptr.page_id() as usize;
        let page_base = self.bases[page_id].load(Ordering::Relaxed);
        assert!(!page_base.is_null(), "Decoded unregistered or evicted page_id {page_id}");
        page_base.wrapping_add(cptr.byte_offset()).cast::<T>()
    }
}
