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

//! Test-only FFI entrypoint for triggering a real Rust panic from Java integration tests.

use std::slice;
use std::str;

/// Triggers an intentional Rust `panic!` with the provided UTF-8 message.
///
/// # Panics
///
/// Always panics (either with the provided message, or if `msg_len > 0` and `msg_ptr` is null,
/// `msg_len` exceeds `isize::MAX`, or the bytes are not valid UTF-8).
///
/// # Safety
///
/// * If `msg_len > 0` and `msg_ptr` is non-null, `msg_ptr` must be valid for reads of `msg_len`
///   initialized bytes within a single allocation (per [`slice::from_raw_parts`]) and must not
///   be mutated for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bazel_panic_test_helper_trigger(msg_ptr: *const u8, msg_len: u64) {
    let bytes = if msg_len == 0 {
        &[]
    } else {
        assert!(!msg_ptr.is_null(), "message pointer must not be null when len > 0");
        let len = usize::try_from(msg_len).expect("message length must fit in usize");
        assert!(len <= isize::MAX as usize, "message length must not exceed isize::MAX");
        // SAFETY: `msg_ptr` is non-null and `0 < len <= isize::MAX` (checked above); caller
        // guarantees `msg_ptr` is valid for reads of `len` initialized bytes in one allocation
        // and unmutated for this call.
        unsafe { slice::from_raw_parts(msg_ptr, len) }
    };
    let msg = str::from_utf8(bytes).expect("message must be valid UTF-8");
    panic!("{msg}");
}
