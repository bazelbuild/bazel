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
//! Each allocation stores a `CompactArcInner<T>` with a 4-byte `ref_count: AtomicU32` at byte
//! offset `0` followed by `data: T`. [`CompactArc<T>`] itself is 4 bytes (`align = 4`), with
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

#[repr(C)]
struct CompactArcInner<T> {
    ref_count: AtomicU32,
    data: T,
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

/// Drops `(*cptr.as_ptr()).data` and deallocates the backing [`CompactAllocator`] block.
///
/// Outlined cold slow path (matching `std::sync::Arc::drop_slow`) so non-final `Drop` sites stay
/// small and avoid spilling registers for `CompactAllocator::dealloc`.
///
/// # Safety
/// - `cptr` must point to a live `CompactArcInner<T>` allocated via [`CompactAllocator::alloc`].
/// - The caller must have just performed the final `1 -> 0` `Release` decrement on `ref_count`,
///   leaving no other live [`CompactArc<T>`] handles.
/// - `(*cptr.as_ptr()).data` must be initialized and not yet dropped.
#[cold]
#[inline(never)]
unsafe fn drop_and_dealloc<T>(cptr: CompactPtr<CompactArcInner<T>>) {
    let ptr = cptr.as_ptr();
    // SAFETY: `cptr` is still allocated and exclusively owned after the `1 -> 0` transition; this
    // TSan-clean `Acquire` load (matching `std::sync::Arc::drop`) synchronizes-with every prior
    // `Release` decrement on `ref_count` before dropping `data` and deallocating.
    let _ = unsafe { (*ptr).ref_count.load(Ordering::Acquire) };
    // SAFETY: All other handles have synchronized-with this thread via the `Acquire` load above,
    // and `_block` drops after `ptr::drop_in_place` completes (or unwinds).
    let _block = unsafe { AllocatedBlock::from_raw(cptr.cast::<u8>()) };
    // SAFETY: Exclusive ownership and happens-before were established above, and `data` is
    // initialized and dropped once here.
    unsafe {
        ptr::drop_in_place(&raw mut (*ptr).data);
    }
}

/// 4-byte thread-safe reference-counted pointer to a `T` allocated in [`CompactAllocator`].
#[repr(transparent)]
pub struct CompactArc<T> {
    ptr: CompactPtr<CompactArcInner<T>>,
    // Tells dropck that `CompactArc<T>` owns and drops `T` (`CompactPtr` only holds `*const U`).
    phantom: PhantomData<CompactArcInner<T>>,
}

const _: () = assert!(size_of::<CompactArc<u64>>() == 4);
const _: () = assert!(align_of::<CompactArc<u64>>() == 4);
const _: () = assert!(size_of::<Option<CompactArc<u64>>>() == 4);

// Moving the 4-byte handle never moves the heap-allocated `T` (matching `std::sync::Arc<T>`).
impl<T> Unpin for CompactArc<T> {}

// SAFETY: `CompactArc<T>` provides shared immutable access (`&T`) across threads and drops `T` on
// whichever thread drops the last strong reference, so `T: Send + Sync` is both necessary and
// sufficient (matching `std::sync::Arc<T>`).
unsafe impl<T: Send + Sync> Send for CompactArc<T> {}
// SAFETY: Sharing `&CompactArc<T>` across threads allows cloning and obtaining `&T` on any thread,
// requiring `T: Send + Sync` (matching `std::sync::Arc<T>`).
unsafe impl<T: Send + Sync> Sync for CompactArc<T> {}

impl<T> CompactArc<T> {
    /// Allocates `value` in [`CompactAllocator`] with strong reference count `1`.
    ///
    /// # Panics
    /// Panics if [`compact_ptr::PageTable::global`] is exhausted or if aligning
    /// `CompactArcInner<T>` to 8 bytes overflows `isize::MAX`. Calls
    /// [`std::alloc::handle_alloc_error`] on OS allocation failure.
    #[must_use]
    pub fn new(value: T) -> Self {
        let block = AllocatedBlock::alloc(Layout::new::<CompactArcInner<T>>());
        // SAFETY: `block` holds a fresh allocation satisfying `Layout::new::<CompactArcInner<T>>()`.
        unsafe {
            block
                .as_ptr()
                .cast::<CompactArcInner<T>>()
                .write(CompactArcInner { ref_count: AtomicU32::new(1), data: value });
        }
        Self { ptr: block.into_raw().cast(), phantom: PhantomData }
    }

    /// Returns the current strong reference count.
    #[must_use]
    #[inline]
    pub fn strong_count(this: &Self) -> u32 {
        this.inner().ref_count.load(Ordering::Acquire)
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
        &raw const this.inner().data
    }

    /// Returns a mutable reference to the contained `T` if there are no other `CompactArc`
    /// pointers to the same allocation.
    #[must_use]
    #[inline]
    pub fn get_mut(this: &mut Self) -> Option<&mut T> {
        let ptr = this.ptr.as_ptr();
        // SAFETY: `this` owns a strong reference (`ref_count >= 1`), keeping `ref_count` live.
        if unsafe { (*ptr).ref_count.load(Ordering::Acquire) } != 1 {
            return None;
        }
        // SAFETY: `CompactArc` has no weak pointers, so `ref_count == 1` with `Acquire` ordering
        // synchronizes-with all prior `Release` drops and guarantees this is the sole handle,
        // while `&mut Self` prevents concurrent clones for the lifetime of the returned `&mut T`.
        Some(unsafe { &mut (*ptr).data })
    }

    /// Returns the contained `T` if `this` is the sole remaining `CompactArc` to the allocation;
    /// otherwise returns `Err(this)`.
    #[inline]
    pub fn try_unwrap(this: Self) -> Result<T, Self> {
        let ptr = this.ptr.as_ptr();
        // SAFETY: `this` owns a strong reference (`ref_count >= 1`), keeping `ref_count` live.
        if unsafe { (*ptr).ref_count.load(Ordering::Acquire) } != 1 {
            return Err(this);
        }
        let this = ManuallyDrop::new(this);
        // SAFETY: `CompactArc` has no weak pointers, so `ref_count == 1` with `Acquire` ordering
        // established exclusive ownership with happens-before over all prior `Release` drops,
        // `ManuallyDrop` suppresses `CompactArc::drop`, and `_block` drops only after `ptr::read`
        // below completes.
        let _block = unsafe { AllocatedBlock::from_raw(this.ptr.cast::<u8>()) };
        // SAFETY: Exclusive ownership was established above; `ptr::read` moves `data` out before
        // `_block` frees the backing block without running `T::drop`.
        Ok(unsafe { ptr::read(&raw const (*ptr).data) })
    }

    #[inline]
    fn inner(&self) -> &CompactArcInner<T> {
        // SAFETY: `self` owns a strong reference (`ref_count >= 1`), keeping `CompactArcInner<T>`
        // initialized and alive for the duration of `&self`.
        unsafe { &*self.ptr.as_ptr() }
    }
}

impl<T> Deref for CompactArc<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.inner().data
    }
}

impl<T> AsRef<T> for CompactArc<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> Borrow<T> for CompactArc<T> {
    #[inline]
    fn borrow(&self) -> &T {
        self
    }
}

impl<T> Clone for CompactArc<T> {
    #[inline]
    fn clone(&self) -> Self {
        let ref_count = &self.inner().ref_count;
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

impl<T> Drop for CompactArc<T> {
    #[inline]
    fn drop(&mut self) {
        let prev = self.inner().ref_count.fetch_sub(1, Ordering::Release);
        assert!(prev >= 1, "CompactArc::drop on dead ref_count");
        if prev == 1 {
            // SAFETY: `prev == 1` means this was the last strong owner.
            unsafe {
                drop_and_dealloc(self.ptr);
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

impl<T: PartialEq> PartialEq for CompactArc<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq> Eq for CompactArc<T> {}

impl<T: PartialOrd> PartialOrd for CompactArc<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        (**self).partial_cmp(&**other)
    }
}

impl<T: Ord> Ord for CompactArc<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> CmpOrdering {
        if Self::ptr_eq(self, other) {
            return CmpOrdering::Equal;
        }
        (**self).cmp(&**other)
    }
}

impl<T: Hash> Hash for CompactArc<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl<T: Debug> Debug for CompactArc<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&**self, f)
    }
}

impl<T: Display> Display for CompactArc<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&**self, f)
    }
}

impl<T> Pointer for CompactArc<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Pointer::fmt(&Self::as_ptr(self), f)
    }
}
