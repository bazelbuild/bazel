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

//! 4-byte atomic reference-counted smart pointer ([`CompactArc<T>`]) backed by
//! [`CompactAllocator`] and [`CompactPtr`].
//!
//! Each allocation stores a 4-byte `ref_count: AtomicU32` at byte offset `0`, optional alignment
//! padding, and the `T` payload at `data_offset::<T>()`. [`CompactArc<T>`] itself is 4 bytes
//! (`align = 4`) for both `Sized` and `?Sized` [`CompactArcTarget`] pointees, with
//! `Option<CompactArc<T>>` also 4 bytes via `NonZeroU32` niche optimization.

use std::alloc::Layout;
use std::borrow::Borrow;
use std::cmp::Ordering as CmpOrdering;
use std::fmt::{self, Debug, Display, Formatter, Pointer};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use compact_alloc::CompactAllocator;
use compact_ptr::CompactPtr;

/// Maximum reference count before `clone` panics to guarantee `AtomicU32` cannot wrap around to
/// `0` under concurrent increments (matching `std::sync::Arc`'s `MAX_REFCOUNT` threshold).
const MAX_REFCOUNT: u32 = i32::MAX as u32;

/// Pointee type stored inside a [`CompactArc<T>`].
///
/// Every `Sized` type implements `CompactArcTarget` automatically. Dynamically sized types
/// (`?Sized`) with a fixed alignment and self-describing metadata (such as a `#[repr(C)]` struct
/// with a length field and trailing slice) can implement this trait to be allocated via
/// [`CompactArc::new_unsized`].
///
/// # Safety
/// - `ALIGN` must be a power of two equal to the alignment of `Self`.
/// - [`from_ptr`](Self::from_ptr) must return a pointer with the same address and provenance as
///   `ptr` (preserving mutability) that is valid for constructing `&Self` or `&mut Self` whenever
///   `ptr` points to an initialized `Self`.
/// - Calling [`from_ptr`](Self::from_ptr) must only perform shared reads within the initialized
///   bytes of `Self` (it may be called while other threads hold `&Self` or concurrently call
///   `from_ptr`), and must never mutate memory or create `&mut` references.
/// - Any state read by [`from_ptr`](Self::from_ptr) to reconstruct pointer metadata must remain
///   immutable for the lifetime of an allocation (neither safe `&mut Self` access nor interior
///   mutability may alter the reconstructed size or metadata).
pub unsafe trait CompactArcTarget {
    /// Alignment in bytes of `Self`. Must be a power of two.
    const ALIGN: usize;

    /// Converts an untyped pointer `ptr` pointing to the start of an initialized `Self` into a
    /// (potentially wide) `*mut Self`.
    ///
    /// # Safety
    /// - `ptr` must be non-null, aligned to [`Self::ALIGN`], and point to a live, initialized,
    ///   valid value of `Self` that remains valid for shared reads for the duration of the call.
    /// - No active mutable reference (`&mut Self`) or concurrent unsynchronized writes outside
    ///   [`std::cell::UnsafeCell`] may alias `Self` for the duration of the call.
    unsafe fn from_ptr(ptr: *mut u8) -> *mut Self;
}

// SAFETY: `align_of::<T>()` is always a power of two matching `Layout::new::<T>().align()`, and
// `ptr.cast::<T>()` preserves address and provenance without reading memory.
unsafe impl<T> CompactArcTarget for T {
    const ALIGN: usize = align_of::<T>();

    #[inline]
    unsafe fn from_ptr(ptr: *mut u8) -> *mut Self {
        ptr.cast()
    }
}

/// Byte offset of the `T` payload relative to the start of a [`CompactArc<T>`] allocation
/// (immediately after `ref_count: AtomicU32` and any padding required for `T::ALIGN`).
#[inline]
const fn data_offset<T: ?Sized + CompactArcTarget>() -> usize {
    const {
        assert!(T::ALIGN.is_power_of_two(), "CompactArcTarget::ALIGN must be a power of two");
    }
    size_of::<AtomicU32>().next_multiple_of(T::ALIGN)
}

/// Reconstructs a raw pointer to the `T` payload from the base address of a [`CompactArc<T>`]
/// allocation.
///
/// # Safety
/// - `base` must be non-null and point to a live [`CompactArc<T>`] allocation whose `T` payload at
///   `data_offset::<T>()` is initialized and remains valid for shared reads for the duration of
///   the call.
/// - No active mutable reference (`&mut T`) or concurrent unsynchronized writes outside
///   [`std::cell::UnsafeCell`] may alias the payload for the duration of the call.
#[inline]
unsafe fn data_ptr<T: ?Sized + CompactArcTarget>(base: *mut u8) -> *mut T {
    // SAFETY: Caller guarantees `base` points to a live `CompactArc<T>` allocation with no
    // active `&mut T` or concurrent unsynchronized writes outside `UnsafeCell`, so
    // `base.add(data_offset::<T>())` is non-null, aligned to `T::ALIGN`, and valid for shared
    // reads of `T` for the duration of the call.
    unsafe { T::from_ptr(base.add(data_offset::<T>())) }
}

/// Owning handle to a raw [`CompactAllocator`] block that deallocates on drop unless disarmed via
/// [`AllocatedBlock::into_raw`].
struct AllocatedBlock(CompactPtr<u8>);

impl AllocatedBlock {
    fn alloc(layout: Layout) -> Self {
        Self(CompactAllocator::alloc(layout))
    }

    /// Reclaims exclusive ownership of a live [`CompactAllocator`] block.
    ///
    /// # Safety
    /// - `cptr` must have been returned by [`CompactAllocator::alloc`] and not yet deallocated.
    /// - By the time this block drops, no references or concurrent/subsequent accesses into the
    ///   allocation may remain, and the allocation's publication must happen-before the drop.
    unsafe fn from_raw(cptr: CompactPtr<u8>) -> Self {
        Self(cptr)
    }

    fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr()
    }

    fn into_raw(self) -> CompactPtr<u8> {
        let this = ManuallyDrop::new(self);
        this.0
    }
}

impl Drop for AllocatedBlock {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by `CompactAllocator::alloc` and is freed once here
        // (`into_raw` suppresses `Drop`). For `alloc`, the block never escaped so no external
        // references exist; for `from_raw`, the caller's `# Safety` contract guarantees that no
        // live references or concurrent/subsequent accesses remain and publication happened-before
        // this drop.
        unsafe {
            CompactAllocator::dealloc(self.0);
        }
    }
}

/// Drops the `T` payload in `cptr` and deallocates the backing [`CompactAllocator`] block.
///
/// Outlined cold slow path (matching `std::sync::Arc::drop_slow`) so non-final `Drop` sites stay
/// small and avoid spilling registers for `CompactAllocator::dealloc`.
///
/// # Safety
/// - `cptr` must point to a live [`CompactArc<T>`] allocation created via [`CompactAllocator::alloc`].
/// - The caller must have just performed the final `1 -> 0` `Release` decrement on `ref_count`,
///   leaving no other live [`CompactArc<T>`] handles.
/// - The `T` payload at `data_offset::<T>()` must be initialized and not yet dropped.
#[cold]
#[inline(never)]
unsafe fn drop_and_dealloc<T: ?Sized + CompactArcTarget>(cptr: CompactPtr<u8>) {
    let base = cptr.as_ptr();
    // SAFETY: `cptr` is still allocated and exclusively owned after the `1 -> 0` transition; this
    // TSan-clean `Acquire` load (matching `std::sync::Arc::drop`) synchronizes-with every prior
    // `Release` decrement on `ref_count` before dropping `T` and deallocating.
    let _ = unsafe { (*base.cast::<AtomicU32>()).load(Ordering::Acquire) };
    // SAFETY: All other handles have synchronized-with this thread via the `Acquire` load above,
    // and `_block` drops after `ptr::drop_in_place` completes (or unwinds).
    let _block = unsafe { AllocatedBlock::from_raw(cptr) };
    // SAFETY: Exclusive ownership and happens-before were established above, and the `T` payload
    // is initialized and dropped once here.
    unsafe {
        ptr::drop_in_place(data_ptr::<T>(base));
    }
}

/// 4-byte thread-safe reference-counted pointer to a `T` allocated in [`CompactAllocator`].
#[repr(transparent)]
pub struct CompactArc<T: ?Sized + CompactArcTarget> {
    ptr: CompactPtr<u8>,
    // Tells dropck that `CompactArc<T>` owns and drops `T` (`CompactPtr` only holds `*const u8`).
    phantom: PhantomData<T>,
}

const _: () = assert!(size_of::<CompactArc<u64>>() == 4);
const _: () = assert!(align_of::<CompactArc<u64>>() == 4);
const _: () = assert!(size_of::<Option<CompactArc<u64>>>() == 4);

// Moving the 4-byte handle never moves the heap-allocated `T` (matching `std::sync::Arc<T>`).
impl<T: ?Sized + CompactArcTarget> Unpin for CompactArc<T> {}

// SAFETY: `CompactArc<T>` provides shared immutable access (`&T`) across threads and drops `T` on
// whichever thread drops the last strong reference, so `T: Send + Sync` is both necessary and
// sufficient (matching `std::sync::Arc<T>`).
unsafe impl<T: ?Sized + CompactArcTarget + Send + Sync> Send for CompactArc<T> {}
// SAFETY: Sharing `&CompactArc<T>` across threads allows cloning and obtaining `&T` on any thread,
// requiring `T: Send + Sync` (matching `std::sync::Arc<T>`).
unsafe impl<T: ?Sized + CompactArcTarget + Send + Sync> Sync for CompactArc<T> {}

impl<T: ?Sized + CompactArcTarget> CompactArc<T> {
    /// Allocates a `CompactArc<T>` whose `T` payload has size `data_size` (aligned to
    /// [`CompactArcTarget::ALIGN`]), initialized in-place by `init`, with strong reference count
    /// `1`.
    ///
    /// The `data: *mut u8` pointer passed to `init` is guaranteed to be non-null, aligned to
    /// [`CompactArcTarget::ALIGN`], and valid for writes of `data_size` bytes within a single
    /// allocation. If `init` panics, the backing [`CompactAllocator`] block is freed without
    /// dropping `T`.
    ///
    /// # Safety
    /// - `data_size` must be the size in bytes of the `T` value that `init` writes at the pointer
    ///   passed to it (unpadded or rounded up to [`CompactArcTarget::ALIGN`], matching
    ///   [`std::mem::size_of_val`] after alignment padding).
    /// - When `init(data)` returns normally, `data` must point to a fully initialized, valid `T`
    ///   whose metadata can be reconstructed by [`CompactArcTarget::from_ptr`].
    /// - `init` must only access bytes within `0..data_size` of `data` (it must not read or write
    ///   the `ref_count` header preceding `data`) and must not retain `data` (or pointers derived
    ///   from it) past returning.
    ///
    /// # Panics
    /// Panics if `data_size` overflows `isize::MAX` when aligned to [`CompactArcTarget::ALIGN`] or
    /// combined with the `ref_count` header, or if [`compact_ptr::PageTable::global`] is
    /// exhausted. Calls [`std::alloc::handle_alloc_error`] on OS allocation failure.
    #[must_use]
    pub unsafe fn new_unsized(data_size: usize, init: impl FnOnce(*mut u8)) -> Self {
        let data_layout = Layout::from_size_align(data_size, T::ALIGN)
            .expect("CompactArc data layout must be valid");
        let (layout, offset) = Layout::new::<AtomicU32>()
            .extend(data_layout)
            .expect("CompactArc layout must not overflow");
        assert_eq!(offset, data_offset::<T>());
        let block = AllocatedBlock::alloc(layout.pad_to_align());
        let base = block.as_ptr();
        // SAFETY: `offset` is the byte offset reserved for `T` inside `block`, aligned to
        // `T::ALIGN` with `data_size` writable bytes. If `init` panics, `block` drops and
        // deallocates the raw memory without dropping an uninitialized `T`.
        init(unsafe { base.add(offset) });
        // SAFETY: `block` begins with a 4-byte aligned `AtomicU32` header disjoint from
        // `offset..`.
        unsafe {
            base.cast::<AtomicU32>().write(AtomicU32::new(1));
        }
        Self { ptr: block.into_raw(), phantom: PhantomData }
    }

    /// Returns the current strong reference count.
    #[must_use]
    #[inline]
    pub fn strong_count(this: &Self) -> u32 {
        this.ref_count().load(Ordering::Acquire)
    }

    /// Returns `true` if `this` and `other` point to the same allocation.
    #[must_use]
    #[inline]
    pub fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    /// Returns a raw pointer to the contained `T`.
    ///
    /// The returned pointer is valid for reads as long as at least one `CompactArc` to this
    /// allocation remains alive.
    #[must_use]
    #[inline]
    pub fn as_ptr(this: &Self) -> *const T {
        // SAFETY: `this` owns a strong reference (`ref_count >= 1`), keeping the `T` payload at
        // `data_offset::<T>()` initialized for the lifetime of `this`.
        unsafe { data_ptr::<T>(this.ptr.as_ptr()).cast_const() }
    }

    /// Returns a mutable reference to the contained `T` if there are no other `CompactArc`
    /// pointers to the same allocation.
    #[must_use]
    #[inline]
    pub fn get_mut(this: &mut Self) -> Option<&mut T> {
        let base = this.ptr.as_ptr();
        // SAFETY: `this` owns a strong reference (`ref_count >= 1`), keeping `ref_count` live.
        if unsafe { (*base.cast::<AtomicU32>()).load(Ordering::Acquire) } != 1 {
            return None;
        }
        // SAFETY: `CompactArc` has no weak pointers, so `ref_count == 1` with `Acquire` ordering
        // synchronizes-with all prior `Release` drops and guarantees this is the sole handle,
        // while `&mut Self` prevents concurrent clones for the lifetime of the returned `&mut T`.
        Some(unsafe { &mut *data_ptr::<T>(base) })
    }

    #[inline]
    fn ref_count(&self) -> &AtomicU32 {
        // SAFETY: `self` owns a strong reference (`ref_count >= 1`), keeping the `AtomicU32`
        // header at offset `0` initialized and alive for the duration of `&self`.
        unsafe { &*self.ptr.as_ptr().cast::<AtomicU32>() }
    }
}

impl<T> CompactArc<T> {
    /// Allocates `value` in [`CompactAllocator`] with strong reference count `1`.
    ///
    /// # Panics
    /// Panics if [`compact_ptr::PageTable::global`] is exhausted or if aligning the allocation to
    /// 8 bytes overflows `isize::MAX`. Calls [`std::alloc::handle_alloc_error`] on OS allocation
    /// failure.
    #[must_use]
    pub fn new(value: T) -> Self {
        // SAFETY: `size_of::<T>()` and `T::ALIGN == align_of::<T>()` match `T`, and `new_unsized`
        // passes a pointer aligned to `align_of::<T>()` with `size_of::<T>()` writable bytes so
        // `data.cast::<T>().write(value)` initializes `T` in-place.
        unsafe { Self::new_unsized(size_of::<T>(), |data| data.cast::<T>().write(value)) }
    }

    /// Returns the contained `T` if `this` is the sole remaining `CompactArc` to the allocation;
    /// otherwise returns `Err(this)`.
    #[inline]
    pub fn try_unwrap(this: Self) -> Result<T, Self> {
        let base = this.ptr.as_ptr();
        // SAFETY: `this` owns a strong reference (`ref_count >= 1`), keeping `ref_count` live.
        if unsafe { (*base.cast::<AtomicU32>()).load(Ordering::Acquire) } != 1 {
            return Err(this);
        }
        let this = ManuallyDrop::new(this);
        // SAFETY: `CompactArc` has no weak pointers, so `ref_count == 1` with `Acquire` ordering
        // established exclusive ownership with happens-before over all prior `Release` drops,
        // `ManuallyDrop` suppresses `CompactArc::drop`, and `_block` drops only after `ptr::read`
        // below completes.
        let _block = unsafe { AllocatedBlock::from_raw(this.ptr) };
        // SAFETY: Exclusive ownership was established above; `ptr::read` moves `data` out before
        // `_block` frees the backing block without running `T::drop`.
        Ok(unsafe { ptr::read(data_ptr::<T>(base)) })
    }
}

impl<T: ?Sized + CompactArcTarget> Deref for CompactArc<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: `self` owns a strong reference (`ref_count >= 1`), keeping the `T` payload at
        // `data_offset::<T>()` initialized and alive for the duration of `&self`.
        unsafe { &*data_ptr::<T>(self.ptr.as_ptr()) }
    }
}

impl<T: ?Sized + CompactArcTarget> AsRef<T> for CompactArc<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T: ?Sized + CompactArcTarget> Borrow<T> for CompactArc<T> {
    #[inline]
    fn borrow(&self) -> &T {
        self
    }
}

impl<T: ?Sized + CompactArcTarget> Clone for CompactArc<T> {
    #[inline]
    fn clone(&self) -> Self {
        let ref_count = self.ref_count();
        let prev = ref_count.fetch_add(1, Ordering::Relaxed);
        assert!(prev >= 1, "CompactArc::clone on dead ref_count");
        if prev > MAX_REFCOUNT {
            // Undo the increment before panicking so even caught panics cannot wrap `u32`.
            ref_count.fetch_sub(1, Ordering::Relaxed);
            panic!("CompactArc reference count overflow");
        }
        Self { ptr: self.ptr, phantom: PhantomData }
    }
}

impl<T: ?Sized + CompactArcTarget> Drop for CompactArc<T> {
    #[inline]
    fn drop(&mut self) {
        let prev = self.ref_count().fetch_sub(1, Ordering::Release);
        assert!(prev >= 1, "CompactArc::drop on dead ref_count");
        if prev == 1 {
            // SAFETY: `prev == 1` means this was the last strong owner.
            unsafe {
                drop_and_dealloc::<T>(self.ptr);
            }
        }
    }
}

impl<T: Default> Default for CompactArc<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> From<T> for CompactArc<T> {
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: ?Sized + CompactArcTarget + PartialEq> PartialEq for CompactArc<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: ?Sized + CompactArcTarget + Eq> Eq for CompactArc<T> {}

impl<T: ?Sized + CompactArcTarget + PartialOrd> PartialOrd for CompactArc<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        (**self).partial_cmp(&**other)
    }
}

impl<T: ?Sized + CompactArcTarget + Ord> Ord for CompactArc<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> CmpOrdering {
        if Self::ptr_eq(self, other) {
            return CmpOrdering::Equal;
        }
        (**self).cmp(&**other)
    }
}

impl<T: ?Sized + CompactArcTarget + Hash> Hash for CompactArc<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl<T: ?Sized + CompactArcTarget + Debug> Debug for CompactArc<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&**self, f)
    }
}

impl<T: ?Sized + CompactArcTarget + Display> Display for CompactArc<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&**self, f)
    }
}

impl<T: ?Sized + CompactArcTarget> Pointer for CompactArc<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Pointer::fmt(&Self::as_ptr(self), f)
    }
}
