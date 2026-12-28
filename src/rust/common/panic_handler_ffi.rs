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

//! C-ABI Foreign Function Interface for [`panic_handler`].

use panic_handler::PanicHandler;
use std::path::PathBuf;
use std::slice;

/// Configures server-lifetime crash file paths and installs the fatal Rust panic hook for the
/// current server process.
///
/// # Panics
///
/// Panics if either path is empty (zero length), if a non-empty path has a null pointer or
/// length exceeding `isize::MAX`, if called more than once in the same process, or (on
/// Windows) if either path is not valid UTF-8.
///
/// # Safety
///
/// * For each `(ptr, len)` pair (`exit_file_*` and `failure_detail_file_*`), if `len > 0` and
///   `ptr` is non-null, `ptr` must be valid for reads of `len` initialized bytes within a
///   single allocation (per [`slice::from_raw_parts`]) and must not be mutated for the
///   duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bazel_panic_handler_install(
    exit_file_ptr: *const u8,
    exit_file_len: u64,
    failure_detail_file_ptr: *const u8,
    failure_detail_file_len: u64,
) {
    // SAFETY: Caller guarantees `(exit_file_ptr, exit_file_len)` is valid for reads and
    // unmutated for this call; the slice is copied into an owned `PathBuf` before returning.
    let abrupt_exit_file =
        bytes_to_path_buf(unsafe { bytes_from_raw_parts(exit_file_ptr, exit_file_len) });
    // SAFETY: Caller guarantees `(failure_detail_file_ptr, failure_detail_file_len)` is valid
    // for reads and unmutated for this call; the slice is copied into an owned `PathBuf`
    // before returning.
    let failure_detail_file = bytes_to_path_buf(unsafe {
        bytes_from_raw_parts(failure_detail_file_ptr, failure_detail_file_len)
    });
    PanicHandler { abrupt_exit_file, failure_detail_file }.install();
}

/// Borrows a byte slice from a raw `(ptr, len)` pair, returning `&[]` when `len == 0`.
///
/// # Panics
///
/// Panics if `len > 0` and `ptr` is null, or if `len` exceeds `isize::MAX`.
///
/// # Safety
///
/// * If `len > 0` and `ptr` is non-null, `ptr` must be valid for reads of `len` initialized
///   bytes within a single allocation (per [`slice::from_raw_parts`]) and must not be mutated
///   for `'a`.
unsafe fn bytes_from_raw_parts<'a>(ptr: *const u8, len: u64) -> &'a [u8] {
    if len == 0 {
        return &[];
    }
    assert!(!ptr.is_null(), "byte slice pointer must not be null when len > 0");
    let len = usize::try_from(len).expect("byte slice length must fit in usize");
    assert!(len <= isize::MAX as usize, "byte slice length must not exceed isize::MAX");
    // SAFETY: `ptr` is non-null and `0 < len <= isize::MAX` (checked above); caller guarantees
    // `ptr` is valid for reads of `len` initialized bytes in one allocation and unmutated for
    // `'a`.
    unsafe { slice::from_raw_parts(ptr, len) }
}

/// Converts the raw bytes of a Bazel internal string (see `StringEncoding.java`) into a `PathBuf`.
fn bytes_to_path_buf(bytes: &[u8]) -> PathBuf {
    bytes_to_path_buf_imp::bytes_to_path_buf(bytes)
}

#[cfg(unix)]
mod bytes_to_path_buf_imp {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::PathBuf;

    pub(super) fn bytes_to_path_buf(bytes: &[u8]) -> PathBuf {
        // On Unix, Bazel internal strings store raw OS path bytes (see `StringEncoding.java`).
        PathBuf::from(OsStr::from_bytes(bytes))
    }
}

#[cfg(windows)]
mod bytes_to_path_buf_imp {
    use std::path::PathBuf;
    use std::str;

    pub(super) fn bytes_to_path_buf(bytes: &[u8]) -> PathBuf {
        // On Windows, Bazel internal strings are UTF-8 (see `StringEncoding.java`).
        PathBuf::from(str::from_utf8(bytes).expect("path must be valid UTF-8"))
    }
}

#[cfg(not(any(unix, windows)))]
mod bytes_to_path_buf_imp {
    use std::path::PathBuf;

    pub(super) fn bytes_to_path_buf(_bytes: &[u8]) -> PathBuf {
        compile_error!("bytes_to_path_buf not implemented on this platform");
    }
}
