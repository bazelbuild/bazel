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

//! Page-compressed memory allocator ([`CompactAllocator`]) backed by the process-wide
//! [`PageTable`].
//!
//! Allocations (`<= 8_192` bytes, `align <= 64`) are served from 64 KiB pages registered in
//! [`PageTable::global`] and segregated into 40 size-class bins (`8..=128` bytes in 8-byte steps,
//! then 4 sub-steps per power-of-two octave up to `8_192` bytes). Larger or over-aligned
//! allocations use standalone single-object pages registered in [`PageTable::global`].

use std::alloc::{self, handle_alloc_error, Layout};
use std::ptr::NonNull;
use std::sync::Mutex;

use compact_ptr::{CompactPtr, PageTable};

use self::bin::{Bin, BinId};
use self::page::{Page, PageEntry, StandalonePage};

const MIN_ALIGN: usize = PageTable::ALIGN;
const PAGE_SIZE: usize = PageTable::PAGE_SIZE;

/// Alignment of each 64 KiB page buffer (one CPU cache line). Blocks served from a page cannot
/// exceed the page buffer's own alignment, so this also caps the alignment of normal allocations.
const MAX_PAGE_ALIGN: usize = 64;

const _: () = assert!(MIN_ALIGN == 8);
const _: () = assert!(PAGE_SIZE == 65_536);

/// Owned heap buffer allocated via [`std::alloc::alloc`].
///
/// Uses a raw pointer rather than `Box` because callers hold live pointers and references into
/// this buffer through [`PageTable`]; moving a `Box` (for example, when `AllocatorState::pages`
/// grows) asserts exclusive access to its heap memory and would invalidate those outstanding
/// pointers.
struct RawBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `RawBuffer` is `!Sync`/`!Copy`, uniquely owns its heap allocation, and `Layout` is
// `Send`. Moving a `RawBuffer` across threads has no thread affinity because global
// `std::alloc::dealloc` is thread-safe from any thread. Live `CompactPtr` handles only access
// the buffer while its owning `Page` or `StandalonePage` is registered in `STATE`, and `RawBuffer`
// is only moved out of `STATE` and dropped once no live `CompactPtr` accesses remain (ensured by
// `STATE` synchronization after `used == 0` for a binned `Page`, or by `CompactAllocator::dealloc`'s
// `# Safety` contract for a `StandalonePage`, with `PageLease` dropped before `_buf` in both cases).
unsafe impl Send for RawBuffer {}

impl RawBuffer {
    fn alloc(layout: Layout) -> Self {
        assert!(layout.size() > 0, "RawBuffer requires non-zero layout size");
        // SAFETY: `layout.size() > 0` was just asserted, and `Layout` guarantees valid alignment.
        let raw = unsafe { alloc::alloc(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(layout));
        Self { ptr, layout }
    }

    fn base(&self) -> NonNull<u8> {
        self.ptr
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        // SAFETY:
        // - `self.ptr` was allocated via `alloc::alloc(self.layout)` in `RawBuffer::alloc` with
        //   `self.layout.size() > 0` and is freed exactly once when `RawBuffer` drops.
        // - No live references or concurrent/subsequent accesses into this buffer remain:
        //   `RawBuffer` is only owned by `Page::_buf` or `StandalonePage::_buf`, both drop
        //   `lease: PageLease` (unregistering their `PageTable` slot) before `_buf`, and a page is
        //   only dropped either before any block is allocated (`new` failure), in
        //   `CompactAllocator::evict_empty_pages` once `used == 0` after all prior
        //   `CompactAllocator::dealloc` calls have synchronized via `STATE`, or when
        //   `CompactAllocator::dealloc` removes a `StandalonePage` (whose `# Safety` contract
        //   guarantees no concurrent or subsequent accesses).
        unsafe {
            alloc::dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

enum DeallocError {
    UnregisteredPage { page_id: u32 },
    DoubleFreeEmptyPage { page_id: u32 },
    InvalidOffset { byte_offset: usize, stride: usize, bump_offset: u32 },
    InvalidStandaloneOffset { byte_offset: usize },
}

mod bin {
    use std::alloc::Layout;

    use compact_ptr::CompactPtr;

    use super::page::{Page, PageEntry};
    use super::{MAX_PAGE_ALIGN, MIN_ALIGN, PAGE_SIZE};

    /// Validated size-class bin index (`0..BinId::COUNT`).
    ///
    /// Keeping the inner `u8` private guarantees by construction that every `BinId` is in-bounds
    /// for `AllocatorState::bins` and maps to a fixed block size via [`Self::block_size`].
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) struct BinId(u8);

    impl BinId {
        /// Maximum small-bin block size in bytes (`8_192`), chosen so every 64 KiB page holds at
        /// least 8 blocks.
        pub(super) const MAX_BLOCK_SIZE: usize = PAGE_SIZE / 8;

        /// Largest exact-step block size in bytes (`128`); sizes `8..=128` have one bin per 8-byte
        /// step (`16` exact bins).
        const EXACT_MAX_SIZE: usize = 128;
        const EXACT_MAX_SIZE_LOG2: usize = Self::EXACT_MAX_SIZE.trailing_zeros() as usize;
        const EXACT_COUNT: usize = Self::EXACT_MAX_SIZE / MIN_ALIGN;

        /// Log-linear bins above `EXACT_MAX_SIZE` split each power-of-two octave (`(128, 256]`,
        /// ..., `(4_096, 8_192]` bytes; 6 octaves total) into `1 << SUB_BIN_BITS` (`4`) equal
        /// quarters, keeping internal rounding waste strictly below 25%.
        const SUB_BIN_BITS: usize = 2;
        const SUB_BIN_MASK: usize = (1 << Self::SUB_BIN_BITS) - 1;
        const LOG_OCTAVES: usize =
            (Self::MAX_BLOCK_SIZE.trailing_zeros() as usize) - Self::EXACT_MAX_SIZE_LOG2;

        /// Total size-class bins: `16` exact + `6 * 4` log-linear = `40`.
        pub(super) const COUNT: usize =
            Self::EXACT_COUNT + (Self::LOG_OCTAVES << Self::SUB_BIN_BITS);

        /// Precomputed block size in bytes for every bin in `0..Self::COUNT`.
        const BLOCK_SIZES: [u16; Self::COUNT] = {
            let mut sizes = [0u16; Self::COUNT];
            let mut i = 0;
            while i < Self::COUNT {
                sizes[i] = Self::compute_block_size(i) as u16;
                i += 1;
            }
            sizes
        };

        const fn compute_block_size(bin_idx: usize) -> usize {
            if bin_idx < Self::EXACT_COUNT {
                return (bin_idx + 1) * MIN_ALIGN;
            }
            let rel = bin_idx - Self::EXACT_COUNT;
            let octave = rel >> Self::SUB_BIN_BITS;
            let sub = rel & Self::SUB_BIN_MASK;
            let base = Self::EXACT_MAX_SIZE << octave;
            let step = base >> Self::SUB_BIN_BITS;
            base + (sub + 1) * step
        }

        const fn from_index(index: usize) -> Self {
            assert!(index < Self::COUNT, "BinId out of range");
            Self(index as u8)
        }

        /// Maps a small sub-page layout (`size <= Self::MAX_BLOCK_SIZE`,
        /// `align <= MAX_PAGE_ALIGN`) to its size-class [`BinId`]:
        /// - Rounds `size` up to a multiple of `align.max(8)` (minimum `align.max(8)` for
        ///   zero-sized layouts). Every bin size for `align <= 64` is a multiple of `align`.
        /// - `8..=128` bytes map 1-to-1 to exact bins `0..16`.
        /// - `136..=8_192` bytes map to log-linear bins `16..40`: `top_bit` selects the
        ///   power-of-two octave of `aligned - 1`, and the next `SUB_BIN_BITS` (`2`) bits below it
        ///   select one of 4 equal quarter-octave steps (for example, `136..=256` bytes round to
        ///   `160, 192, 224, 256` bytes).
        // TODO(b/587722734): Add large sub-page divisor bins (`9_344..32_768` bytes, `2..=7`
        // blocks per 64 KiB page) to reduce `PageTable` slot consumption for medium-large
        // allocations.
        #[inline]
        pub(super) const fn for_layout(layout: Layout) -> Self {
            let align = if layout.align() > MIN_ALIGN { layout.align() } else { MIN_ALIGN };
            let aligned =
                if layout.size() == 0 { align } else { layout.size().next_multiple_of(align) };
            if aligned <= Self::EXACT_MAX_SIZE {
                return Self::from_index(aligned / MIN_ALIGN - 1);
            }
            let s1 = aligned - 1;
            let top_bit = (usize::BITS - 1 - s1.leading_zeros()) as usize;
            let shift = top_bit - Self::SUB_BIN_BITS;
            let sub = (s1 >> shift) & Self::SUB_BIN_MASK;
            let idx = Self::EXACT_COUNT
                + ((top_bit - Self::EXACT_MAX_SIZE_LOG2) << Self::SUB_BIN_BITS)
                + sub;
            Self::from_index(idx)
        }

        #[inline]
        pub(super) const fn index(self) -> usize {
            self.0 as usize
        }

        #[inline]
        pub(super) const fn block_size(self) -> u16 {
            Self::BLOCK_SIZES[self.0 as usize]
        }
    }

    const _: () = {
        assert!(BinId::COUNT == 40);
        let mut i = 0;
        while i < BinId::COUNT {
            let id = BinId::from_index(i);
            let block_size = id.block_size() as usize;
            assert!(block_size.is_multiple_of(MIN_ALIGN));
            assert!(PAGE_SIZE / block_size >= 2);
            let Ok(layout) = Layout::from_size_align(block_size, 1) else {
                panic!("invalid bin block_size");
            };
            assert!(BinId::for_layout(layout).index() == i);
            i += 1;
        }
        let mut align = MIN_ALIGN;
        while align <= MAX_PAGE_ALIGN {
            let mut size = align;
            while size <= BinId::MAX_BLOCK_SIZE {
                let Ok(layout) = Layout::from_size_align(size, align) else {
                    panic!("invalid layout");
                };
                let block_size = BinId::for_layout(layout).block_size() as usize;
                assert!(block_size >= size);
                assert!(block_size.is_multiple_of(align));
                size += align;
            }
            align <<= 1;
        }
    };

    /// Size-class bin for one [`BinId`], tracking non-full pages with available slots.
    pub(super) struct Bin {
        /// `page_id`s of pages with at least one free slot, including empty pages awaiting reuse
        /// or eviction.
        non_full: Vec<u32>,
    }

    impl Bin {
        pub(super) const fn new() -> Self {
            Self { non_full: Vec::new() }
        }

        /// Allocates one block from the active non-full page in this bin, returning `None` if no
        /// non-full page is available.
        pub(super) fn try_alloc(
            &mut self,
            pages: &mut [Option<PageEntry>],
        ) -> Option<CompactPtr<u8>> {
            let &page_id = self.non_full.last()?;
            let page =
                pages[page_id as usize].as_mut().expect("non_full page must exist").as_binned_mut();
            let cptr = page.try_alloc_block().expect("non_full page must have a free slot");
            if !page.has_free_slot() {
                self.non_full.pop();
            }
            Some(cptr)
        }

        /// Links a newly allocated empty `page_id` (`used == 0`) into `non_full`.
        ///
        /// If this bin already has an active page at the back of `non_full`, places `page_id`
        /// immediately before it so subsequent allocations keep packing the active page while the
        /// new page stays empty (`used == 0`, ready for reuse once the active page fills or
        /// eviction via `evict_empty_pages`).
        pub(super) fn push_empty(&mut self, page_id: u32) {
            self.non_full.push(page_id);
            let len = self.non_full.len();
            if len >= 2 {
                self.non_full.swap(len - 2, len - 1);
            }
        }

        /// Re-links `page_id` into `non_full` after it transitioned from full back to non-full.
        pub(super) fn push_non_full(&mut self, page_id: u32) {
            self.non_full.push(page_id);
        }

        /// Unlinks all empty (`is_empty`) pages in this bin, moving them from `pages` into
        /// `evicted` while preserving active-at-back ordering.
        pub(super) fn drain_empty(
            &mut self,
            pages: &mut [Option<PageEntry>],
            evicted: &mut Vec<Page>,
        ) {
            self.non_full.retain(|&page_id| {
                let is_empty = pages[page_id as usize]
                    .as_ref()
                    .expect("non_full page must exist")
                    .as_binned()
                    .is_empty();
                if is_empty {
                    let page = pages[page_id as usize]
                        .take()
                        .expect("non_full page must exist")
                        .into_binned();
                    evicted.push(page);
                    false
                } else {
                    true
                }
            });
        }
    }
}

mod page {
    use std::alloc::Layout;

    use compact_ptr::{CompactPtr, PageLease, PageTable};

    use super::bin::BinId;
    use super::{DeallocError, RawBuffer, MAX_PAGE_ALIGN, MIN_ALIGN, PAGE_SIZE};

    /// Metadata for one binned 64 KiB page managed by [`super::CompactAllocator`].
    ///
    /// Keeping all fields private inside `mod page` guarantees by construction that `bin_id` (and
    /// therefore block size) is fixed for the entire lifetime of a `Page`, and every allocation
    /// and deallocation uses `self.bin_id.block_size()`.
    ///
    /// While a page has at least one free slot (`has_free_slot`), its `page_id` is listed in its
    /// [`super::Bin`]'s `non_full` vector; once full it is popped from the bin, and the first
    /// deallocation re-links it. Empty pages (`is_empty`) remain in `non_full` for reuse until
    /// [`super::CompactAllocator::evict_empty_pages`] removes them.
    pub(super) struct Page {
        /// Owned [`PageTable`] slot lease; declared before `_buf` so Rust drops the lease
        /// (unregistering the slot) before freeing the backing buffer.
        lease: PageLease,
        _buf: RawBuffer,
        /// Immutable size-class bin binding this page to a fixed block size for its lifetime.
        bin_id: BinId,
        /// Number of currently live allocations in this page.
        used: u16,
        /// Next unbumped byte offset in `0..=PAGE_SIZE` (`u32` because `65_536` exceeds
        /// `u16::MAX`).
        bump_offset: u32,
        // TODO(b/587722734): Consider an intrusive free list inside freed blocks if profiling
        // shows `free_offsets` memory overhead or global-allocator traffic matters for small bins.
        /// LIFO stack of freed byte offsets (`0..PAGE_SIZE`).
        free_offsets: Vec<u16>,
    }

    impl Page {
        /// Allocates a fresh 64 KiB buffer, registers it in [`PageTable`], and binds the page
        /// permanently to `bin_id`.
        pub(super) fn new(bin_id: BinId) -> Self {
            let layout = Layout::from_size_align(PAGE_SIZE, MAX_PAGE_ALIGN)
                .expect("page layout must be valid");
            let buf = RawBuffer::alloc(layout);
            let lease = PageTable::register(buf.base());
            Self { lease, _buf: buf, bin_id, used: 0, bump_offset: 0, free_offsets: Vec::new() }
        }

        pub(super) fn page_id(&self) -> u32 {
            self.lease.page_id()
        }

        pub(super) fn bin_id(&self) -> BinId {
            self.bin_id
        }

        pub(super) fn is_empty(&self) -> bool {
            self.used == 0
        }

        pub(super) fn has_free_slot(&self) -> bool {
            !self.free_offsets.is_empty()
                || (self.bump_offset as usize) + (self.bin_id.block_size() as usize) <= PAGE_SIZE
        }

        /// Allocates one block from this page (reusing a freed slot from `free_offsets` in LIFO
        /// order before bumping `bump_offset`), returning `None` if the page is full.
        pub(super) fn try_alloc_block(&mut self) -> Option<CompactPtr<u8>> {
            let byte_offset = if let Some(offset) = self.free_offsets.pop() {
                offset as usize
            } else {
                let offset = self.bump_offset as usize;
                let next = offset + (self.bin_id.block_size() as usize);
                if next > PAGE_SIZE {
                    return None;
                }
                self.bump_offset = next as u32;
                offset
            };

            self.used += 1;
            Some(CompactPtr::from_lease(&self.lease, byte_offset))
        }

        /// Returns the block at `byte_offset` to `free_offsets` and returns `Ok(true)` if this
        /// page transitioned from full back to non-full. Returns `Err` without mutating state if
        /// `byte_offset` or `used` violates preconditions.
        pub(super) fn dealloc_block(&mut self, byte_offset: usize) -> Result<bool, DeallocError> {
            if self.used == 0 {
                return Err(DeallocError::DoubleFreeEmptyPage { page_id: self.lease.page_id() });
            }
            let stride = self.bin_id.block_size() as usize;
            if !byte_offset.is_multiple_of(stride)
                || byte_offset + stride > self.bump_offset as usize
            {
                return Err(DeallocError::InvalidOffset {
                    byte_offset,
                    stride,
                    bump_offset: self.bump_offset,
                });
            }

            let was_full = !self.has_free_slot();
            self.free_offsets.push(byte_offset as u16);
            self.used -= 1;
            Ok(was_full)
        }
    }

    /// Standalone single-object page for oversized (`size > BinId::MAX_BLOCK_SIZE`) or
    /// over-aligned (`align > MAX_PAGE_ALIGN`) allocations. Never linked into any [`super::Bin`]
    /// and freed immediately on deallocation.
    ///
    /// Unlike binned 64 KiB [`Page`]s, a standalone slot's backing buffer is sized to the
    /// requested layout (at least 8 bytes, and potentially many MiB—not 64 KiB). Only byte
    /// offset 0 is ever encoded into a [`CompactPtr`]; bytes beyond `PAGE_SIZE` (64 KiB) are
    /// reached via pointer arithmetic on [`CompactPtr::as_ptr`].
    pub(super) struct StandalonePage {
        /// Owned [`PageTable`] slot lease; declared before `_buf` so Rust drops the lease
        /// (unregistering the slot) before freeing the backing buffer.
        lease: PageLease,
        _buf: RawBuffer,
    }

    impl StandalonePage {
        pub(super) fn new(layout: Layout) -> Self {
            let standalone_layout = Layout::from_size_align(
                layout.size().max(MIN_ALIGN),
                layout.align().max(MIN_ALIGN),
            )
            .expect("standalone allocation layout must not overflow when aligned to 8 bytes");
            let buf = RawBuffer::alloc(standalone_layout);
            let lease = PageTable::register(buf.base());
            Self { lease, _buf: buf }
        }

        pub(super) fn page_id(&self) -> u32 {
            self.lease.page_id()
        }

        /// Returns the offset-0 [`CompactPtr`] for this standalone allocation; callers access
        /// bytes past 64 KiB via pointer arithmetic on [`CompactPtr::as_ptr`].
        pub(super) fn cptr(&self) -> CompactPtr<u8> {
            CompactPtr::from_lease(&self.lease, 0)
        }
    }

    /// One live slot in `AllocatorState::pages`: either a binned 64 KiB [`Page`] or a
    /// [`StandalonePage`].
    pub(super) enum PageEntry {
        Binned(Page),
        Standalone(StandalonePage),
    }

    impl PageEntry {
        pub(super) fn as_binned(&self) -> &Page {
            match self {
                Self::Binned(page) => page,
                Self::Standalone(_) => panic!("expected binned page, found standalone page"),
            }
        }

        pub(super) fn as_binned_mut(&mut self) -> &mut Page {
            match self {
                Self::Binned(page) => page,
                Self::Standalone(_) => panic!("expected binned page, found standalone page"),
            }
        }

        pub(super) fn into_binned(self) -> Page {
            match self {
                Self::Binned(page) => page,
                Self::Standalone(_) => panic!("expected binned page, found standalone page"),
            }
        }
    }
}

/// Central allocator state separating page ownership (`pages`) from free-page indexing (`bins`):
/// - `pages` owns every live [`PageEntry`] (binned [`Page`] and [`StandalonePage`]) indexed
///   directly by `page_id`, giving O(1) lookup on [`CompactAllocator::dealloc`] without requiring
///   the caller to pass a `Layout`.
/// - `bins` stores only non-full `page_id`s per size class so [`CompactAllocator::alloc`] finds an
///   available page in O(1) without scanning full pages, and full/non-full transitions only
///   push/pop a 4-byte `page_id` instead of moving a [`Page`].
struct AllocatorState {
    /// Owned pages indexed by `page_id as usize` (`None` when unregistered).
    pages: Vec<Option<PageEntry>>,
    /// Per-size-class indexes of non-full `page_id`s.
    bins: [Bin; BinId::COUNT],
}

impl AllocatorState {
    const fn new() -> Self {
        Self { pages: Vec::new(), bins: [const { Bin::new() }; BinId::COUNT] }
    }

    fn try_alloc(&mut self, bin_id: BinId) -> Option<CompactPtr<u8>> {
        self.bins[bin_id.index()].try_alloc(&mut self.pages)
    }

    fn insert_entry(&mut self, page_id: u32, entry: PageEntry) {
        let slot = page_id as usize;
        if self.pages.len() <= slot {
            self.pages.resize_with(slot + 1, || None);
        }
        assert!(self.pages[slot].is_none(), "duplicate live PageEntry for page_id {page_id}");
        self.pages[slot] = Some(entry);
    }

    /// Registers a newly allocated empty `page` (`used == 0`) in `pages` and its bin.
    fn insert_page(&mut self, page: Page) {
        assert!(page.is_empty(), "inserted page must be empty");
        let page_id = page.page_id();
        let bin_id = page.bin_id();
        self.insert_entry(page_id, PageEntry::Binned(page));
        self.bins[bin_id.index()].push_empty(page_id);
    }

    fn insert_standalone_page(&mut self, page: StandalonePage) -> CompactPtr<u8> {
        let page_id = page.page_id();
        let cptr = page.cptr();
        self.insert_entry(page_id, PageEntry::Standalone(page));
        cptr
    }

    /// Deallocates the block at `(page_id, byte_offset)`.
    ///
    /// Returns `Ok(Some(page))` when a [`StandalonePage`] is detached; the caller must drop it
    /// after releasing `STATE`.
    fn dealloc(
        &mut self,
        page_id: u32,
        byte_offset: usize,
    ) -> Result<Option<StandalonePage>, DeallocError> {
        match self.pages.get_mut(page_id as usize).and_then(Option::as_mut) {
            None => Err(DeallocError::UnregisteredPage { page_id }),
            Some(PageEntry::Standalone(_)) => {
                if byte_offset != 0 {
                    return Err(DeallocError::InvalidStandaloneOffset { byte_offset });
                }
                let Some(PageEntry::Standalone(page)) = self.pages[page_id as usize].take() else {
                    unreachable!("matched PageEntry::Standalone above");
                };
                Ok(Some(page))
            }
            Some(PageEntry::Binned(page)) => {
                let bin_id = page.bin_id();
                if page.dealloc_block(byte_offset)? {
                    self.bins[bin_id.index()].push_non_full(page_id);
                }
                Ok(None)
            }
        }
    }
}

// TODO(b/587722734): Once profiling warrants it, shard `STATE` across a bounded pool of arenas
// (`try_lock` probing), add lock-free cross-thread free lists with a densest-first `PagePool`, and
// back Linux pages with a 2 MiB `mmap` chunk pool.
static STATE: Mutex<AllocatorState> = Mutex::new(AllocatorState::new());

/// Process-wide page-compressed memory allocator backed by [`PageTable::global`].
pub struct CompactAllocator;

impl CompactAllocator {
    /// Allocates a block satisfying `layout` (rounded up to at least 8-byte alignment) and returns
    /// its 4-byte [`CompactPtr<u8>`] handle.
    ///
    /// # Panics
    /// Panics if raising `layout` alignment to 8 bytes overflows `isize::MAX` or if
    /// [`PageTable::global`] is exhausted. Calls [`std::alloc::handle_alloc_error`] on OS
    /// allocation failure.
    #[must_use]
    pub fn alloc(layout: Layout) -> CompactPtr<u8> {
        if layout.align() > MAX_PAGE_ALIGN || layout.size() > BinId::MAX_BLOCK_SIZE {
            return Self::alloc_standalone(layout);
        }
        let bin_id = BinId::for_layout(layout);

        {
            let mut guard = STATE.lock().expect("CompactAllocator mutex must not be poisoned");
            if let Some(cptr) = guard.try_alloc(bin_id) {
                return cptr;
            }
        }

        // Allocate and register the 64 KiB page outside `STATE` so OOM or `PageTable` exhaustion
        // cannot poison `STATE` (and `PageTable`'s lock is not nested under `STATE`).
        let new_page = Page::new(bin_id);

        let mut guard = STATE.lock().expect("CompactAllocator mutex must not be poisoned");
        // Always retain `new_page` even if another thread concurrently refilled the bin:
        // `insert_page` parks it behind the active page as an empty (`used == 0`) reserve so hot
        // bins avoid repeated page alloc/free churn while cold bins remain reclaimable via
        // `evict_empty_pages`.
        guard.insert_page(new_page);
        guard.try_alloc(bin_id).expect("freshly inserted page must have free slots")
    }

    #[cold]
    #[inline(never)]
    fn alloc_standalone(layout: Layout) -> CompactPtr<u8> {
        // Allocate and register outside `STATE` so OOM or `PageTable` exhaustion cannot poison
        // `STATE` (and `PageTable`'s lock is not nested under `STATE`).
        let page = StandalonePage::new(layout);
        let mut guard = STATE.lock().expect("CompactAllocator mutex must not be poisoned");
        guard.insert_standalone_page(page)
    }

    /// Deallocates the block identified by `cptr`.
    ///
    /// # Safety
    /// - `cptr` must have been returned by [`Self::alloc`] and must not have been deallocated yet.
    /// - No references or reads/writes to the allocation may occur concurrently with or after this
    ///   call.
    /// - The allocation's publication must happen-before this call (per [`PageTable`]'s
    ///   concurrency contract).
    pub unsafe fn dealloc(cptr: CompactPtr<u8>) {
        let page_id = cptr.page_id();
        let byte_offset = cptr.byte_offset();

        // Validate and deallocate under `STATE`, but drop any freed `StandalonePage` and panic on
        // precondition errors only after releasing `STATE` so invalid `dealloc` calls cannot
        // poison the allocator mutex.
        let result = {
            let mut guard = STATE.lock().expect("CompactAllocator mutex must not be poisoned");
            guard.dealloc(page_id, byte_offset)
        };
        match result {
            Ok(standalone_to_drop) => drop(standalone_to_drop),
            Err(err) => match err {
                DeallocError::UnregisteredPage { page_id } => {
                    panic!("CompactAllocator::dealloc on unregistered page_id {page_id}")
                }
                DeallocError::DoubleFreeEmptyPage { page_id } => {
                    panic!("CompactAllocator::dealloc double-free on empty page_id {page_id}")
                }
                DeallocError::InvalidOffset { byte_offset, stride, bump_offset } => {
                    panic!(
                        "CompactAllocator::dealloc invalid offset {byte_offset} for stride \
                         {stride} (bump_offset={bump_offset})"
                    )
                }
                DeallocError::InvalidStandaloneOffset { byte_offset } => {
                    panic!(
                        "CompactAllocator::dealloc standalone block offset must be 0, got \
                         {byte_offset}"
                    )
                }
            },
        }
    }

    /// Unregisters and frees all empty 64 KiB pages, returning the number of pages evicted.
    /// Standalone pages are freed immediately on [`Self::dealloc`].
    pub fn evict_empty_pages() -> usize {
        let mut to_free: Vec<Page> = Vec::new();
        {
            let mut guard = STATE.lock().expect("CompactAllocator mutex must not be poisoned");
            let state = &mut *guard;
            for bin in &mut state.bins {
                bin.drain_empty(&mut state.pages, &mut to_free);
            }
        }

        // Drop outside `STATE` so `PageLease` unregistration and `RawBuffer` deallocation do not
        // hold the allocator lock.
        let evicted = to_free.len();
        drop(to_free);
        evicted
    }
}
