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

//! Shared Unix process lifecycle, timeout watchdog, scratch staging, and redirect helpers for
//! `local_exec`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, OsStr};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use crate::{CancelSlot, CancelState, LocalExecOutcome};

const DEFAULT_PATH_BYTES: &[u8] = b":/bin:/usr/bin";
const MAX_RETAINED_SCRATCH_BUF_BYTES: usize = 64 * 1024;
const MAX_RETAINED_CANDIDATE_BYTES: usize = 4 * 1024;
const MAX_RETAINED_OFFSETS: usize = 1024;

struct ChildSlotState {
    active: Option<(u32, u64)>,
    next_run_id: u64,
}

pub(crate) struct RunningProcessState {
    timed_out: AtomicBool,
    slot: Mutex<ChildSlotState>,
}

impl RunningProcessState {
    pub(crate) fn new() -> Self {
        Self {
            timed_out: AtomicBool::new(false),
            slot: Mutex::new(ChildSlotState { active: None, next_run_id: 0 }),
        }
    }

    pub(crate) fn cancel(&self) {
        let guard = self.slot.lock().expect("ChildSlot mutex should not be poisoned");
        if let Some((pid, _)) = guard.active {
            terminate_pid(pid);
        }
    }

    pub(crate) fn reset(&self) {
        let mut guard = self.slot.lock().expect("ChildSlot mutex should not be poisoned");
        self.timed_out.store(false, Ordering::SeqCst);
        guard.active = None;
    }

    fn timeout(&self, cancelled: &AtomicBool, expected_run_id: u64) {
        let guard = self.slot.lock().expect("ChildSlot mutex should not be poisoned");
        if cancelled.load(Ordering::SeqCst) {
            return;
        }
        if let Some((pid, run_id)) = guard.active
            && run_id == expected_run_id
        {
            if waitid_nowait(pid, libc::WNOHANG).unwrap_or(false) {
                return;
            }
            self.timed_out.store(true, Ordering::SeqCst);
            terminate_pid(pid);
        }
    }
}

struct ScheduledTimeout {
    state: Arc<CancelState>,
    run_id: u64,
}

/// Shared single-thread deadline scheduler avoiding an OS thread spawn per timed process.
struct DeadlineScheduler {
    deadlines: Mutex<BTreeMap<(Instant, u64), ScheduledTimeout>>,
    condvar: Condvar,
    next_seq: AtomicU64,
}

impl DeadlineScheduler {
    fn global() -> io::Result<&'static Self> {
        static INSTANCE: OnceLock<Arc<DeadlineScheduler>> = OnceLock::new();
        static INIT_LOCK: Mutex<()> = Mutex::new(());
        if let Some(sched) = INSTANCE.get() {
            return Ok(sched.as_ref());
        }
        let _init_guard = INIT_LOCK.lock().expect("INIT_LOCK mutex should not be poisoned");
        if let Some(sched) = INSTANCE.get() {
            return Ok(sched.as_ref());
        }
        let sched = Arc::new(Self {
            deadlines: Mutex::new(BTreeMap::new()),
            condvar: Condvar::new(),
            next_seq: AtomicU64::new(0),
        });
        let worker_sched = Arc::clone(&sched);
        // The worker exits only when the process exits; propagate spawn errors instead of
        // caching an unbacked scheduler.
        let _ = std::thread::Builder::new()
            .name("local-exec-watchdog".to_owned())
            .spawn(move || worker_sched.run_loop())?;
        Ok(INSTANCE.get_or_init(|| sched).as_ref())
    }

    fn schedule(
        &self,
        timeout: Duration,
        state: Arc<CancelState>,
        run_id: u64,
    ) -> io::Result<(Instant, u64)> {
        let deadline = timeout_deadline(timeout)?;
        let key = (deadline, self.next_seq.fetch_add(1, Ordering::Relaxed));
        let mut guard = self.deadlines.lock().expect("deadlines mutex should not be poisoned");
        let is_earliest = guard.first_key_value().is_none_or(|(k, _)| key < *k);
        guard.insert(key, ScheduledTimeout { state, run_id });
        if is_earliest {
            self.condvar.notify_one();
        }
        Ok(key)
    }

    fn cancel(&self, key: (Instant, u64)) {
        let mut guard = self.deadlines.lock().expect("deadlines mutex should not be poisoned");
        guard.remove(&key);
    }

    fn run_loop(&self) {
        let mut guard = self.deadlines.lock().expect("deadlines mutex should not be poisoned");
        loop {
            let Some((&(deadline, seq), _)) = guard.first_key_value() else {
                guard = self.condvar.wait(guard).expect("deadlines mutex should not be poisoned");
                continue;
            };
            let now = Instant::now();
            if now >= deadline {
                if let Some(entry) = guard.remove(&(deadline, seq)) {
                    // Drop scheduler lock before locking `slot` to avoid lock nesting.
                    drop(guard);
                    entry.state.running.timeout(&entry.state.cancelled, entry.run_id);
                    guard = self.deadlines.lock().expect("deadlines mutex should not be poisoned");
                }
            } else {
                guard = self
                    .condvar
                    .wait_timeout(guard, deadline.saturating_duration_since(now))
                    .expect("deadlines mutex should not be poisoned")
                    .0;
            }
        }
    }
}

fn timeout_deadline(timeout: Duration) -> io::Result<Instant> {
    Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "timeout overflow"))
}

pub(crate) fn ensure_scheduler_for_timeout(timeout: Duration) -> io::Result<()> {
    if !timeout.is_zero() {
        let _ = timeout_deadline(timeout)?;
        let _ = DeadlineScheduler::global()?;
    }
    Ok(())
}

fn finish_wait(
    pid_u32: u32,
    cancel_slot: &mut CancelSlot,
    reap_fn: impl FnOnce() -> io::Result<ExitStatus>,
) -> io::Result<ExitStatus> {
    // Wait for exit without reaping first so the PID stays reserved until `active` is cleared
    // and timeout/cancel observers can no longer signal it. Drop `slot` before reaping so
    // `cancel()` and the global watchdog thread can never block on `waitpid`.
    if waitid_nowait(pid_u32, 0).is_ok() {
        cancel_slot
            .state
            .running
            .slot
            .lock()
            .expect("ChildSlot mutex should not be poisoned")
            .active = None;
        return reap_fn();
    }
    // If `waitid_nowait` failed (for example under a seccomp filter rejecting `waitid`),
    // keep `slot` unlocked while `reap_fn()` waits so cancel/timeout can still signal the
    // child, clear `active` once reaped, and return the `waitpid` result.
    let reap_result = reap_fn();
    cancel_slot.state.running.slot.lock().expect("ChildSlot mutex should not be poisoned").active =
        None;
    reap_result
}

pub(crate) fn publish_and_wait(
    pid_u32: u32,
    timeout: Duration,
    cancel_slot: &mut CancelSlot,
    reap_fn: impl FnOnce() -> io::Result<ExitStatus>,
) -> io::Result<LocalExecOutcome> {
    let run_id = {
        let mut guard =
            cancel_slot.state.running.slot.lock().expect("ChildSlot mutex should not be poisoned");
        cancel_slot.state.running.timed_out.store(false, Ordering::SeqCst);
        guard.next_run_id = guard.next_run_id.wrapping_add(1);
        let run_id = guard.next_run_id;
        guard.active = Some((pid_u32, run_id));
        run_id
    };

    // Re-check after publishing `active` so a concurrent `cancel()` call
    // cannot miss the newly spawned child.
    let cancelled = cancel_slot.is_cancelled();
    if cancelled {
        terminate_pid(pid_u32);
    }

    let deadline_key = if cancelled || timeout.is_zero() {
        None
    } else {
        match DeadlineScheduler::global()
            .and_then(|sched| sched.schedule(timeout, Arc::clone(&cancel_slot.state), run_id))
        {
            Ok(key) => Some(key),
            Err(err) => {
                terminate_pid(pid_u32);
                let _ = finish_wait(pid_u32, cancel_slot, reap_fn);
                return Err(err);
            }
        }
    };

    let wait_result = finish_wait(pid_u32, cancel_slot, reap_fn);

    if let Some(key) = deadline_key
        && let Ok(sched) = DeadlineScheduler::global()
    {
        sched.cancel(key);
    }

    let status = wait_result?;
    if cancel_slot.is_cancelled() {
        Ok(LocalExecOutcome::Cancelled)
    } else if cancel_slot.state.running.timed_out.load(Ordering::SeqCst) {
        Ok(LocalExecOutcome::TimedOut(raw_exit_code(status)))
    } else {
        Ok(LocalExecOutcome::Exited(raw_exit_code(status)))
    }
}

/// Calls `waitid(P_PID, pid, ..., WEXITED | WNOWAIT | extra_flags)` without reaping `pid`,
/// retrying on `EINTR`, so concurrent callers holding `slot` cannot signal a recycled PID or race
/// `timed_out` after wait completion. Returns `Ok(true)` when a waitable child state is reported
/// (`si_signo != 0`), or `Ok(false)` when `WNOHANG` finds no exited child yet.
fn waitid_nowait(pid: u32, extra_flags: c_int) -> io::Result<bool> {
    // SAFETY: `libc::siginfo_t` is a C struct for which all-zero storage is valid; POSIX requires
    // `si_signo` to be zeroed before calling `waitid(..., WNOHANG)` so a no-state return stays 0.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: `waitid` accepts any `id_t` without Rust UB (returning `-1`/`ECHILD` if not a
        // waitable child); `info` is zeroed, aligned, writable `libc::siginfo_t` stack storage.
        let rc = unsafe {
            libc::waitid(libc::P_PID, pid, &mut info, libc::WEXITED | libc::WNOWAIT | extra_flags)
        };
        if rc == 0 {
            return Ok(info.si_signo != 0);
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Returns an empty `libc::sigset_t` initialized via `sigemptyset`.
pub(crate) fn empty_sigset() -> libc::sigset_t {
    let mut set = MaybeUninit::<libc::sigset_t>::uninit();
    // SAFETY: `set.as_mut_ptr()` is valid aligned writable storage initialized by `sigemptyset`
    // (async-signal-safe and infallible for a valid pointer on Linux/macOS).
    unsafe {
        libc::sigemptyset(set.as_mut_ptr());
        set.assume_init()
    }
}

/// Returns a `libc::sigaction` configured for `SIG_DFL` with an empty `sa_mask`.
pub(crate) fn default_sigaction() -> libc::sigaction {
    // SAFETY: `libc::sigaction` is a C struct for which all-zero storage is valid (covering
    // padding and platform-specific fields); we then set `sa_sigaction` and `sa_mask` explicitly.
    let mut dfl: libc::sigaction = unsafe { std::mem::zeroed() };
    dfl.sa_sigaction = libc::SIG_DFL;
    dfl.sa_mask = empty_sigset();
    dfl
}

pub(crate) fn ensure_sigchld_default() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let mut old = MaybeUninit::<libc::sigaction>::uninit();
        // SAFETY: `old.as_mut_ptr()` is valid aligned writable storage; when `sigaction` returns
        // `0`, `old` is initialized. Reset only when ignored or configured with `SA_NOCLDWAIT`,
        // matching OpenJDK `ProcessImpl.<clinit>`.
        let should_reset = unsafe {
            if libc::sigaction(libc::SIGCHLD, std::ptr::null(), old.as_mut_ptr()) == 0 {
                let old = old.assume_init();
                old.sa_sigaction == libc::SIG_IGN || (old.sa_flags & libc::SA_NOCLDWAIT) != 0
            } else {
                false
            }
        };
        if should_reset {
            let dfl = default_sigaction();
            // SAFETY: `libc::SIGCHLD` is valid for the target OS and `dfl` is initialized above.
            unsafe {
                let _ = libc::sigaction(libc::SIGCHLD, &dfl, std::ptr::null_mut());
            }
        }
    });
}

pub(crate) fn waitpid_eintr(pid: libc::pid_t) -> io::Result<c_int> {
    let mut status: c_int = 0;
    loop {
        // SAFETY: `waitpid` accepts any `pid_t` without Rust UB (returning `-1`/`ECHILD` if not a
        // waitable child), and `&mut status` is valid writable `c_int` stack storage.
        let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
        if rc >= 0 {
            return Ok(status);
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

pub(crate) fn dev_null_fd() -> io::Result<c_int> {
    static DEV_NULL: OnceLock<File> = OnceLock::new();
    if let Some(f) = DEV_NULL.get() {
        return Ok(f.as_raw_fd());
    }
    let f = ensure_fd_ge_3(File::open("/dev/null")?)?;
    Ok(DEV_NULL.get_or_init(|| f).as_raw_fd())
}

pub(crate) fn ensure_fd_ge_3(mut file: File) -> io::Result<File> {
    let mut kept = Vec::new();
    while file.as_raw_fd() < 3 {
        let next = file.try_clone()?;
        kept.push(file);
        file = next;
    }
    Ok(file)
}

thread_local! {
    pub(crate) static UNIX_SCRATCH: RefCell<SpawnScratch> = RefCell::new(SpawnScratch::default());
}

pub(crate) struct ScratchTrimGuard<'a>(pub(crate) &'a mut SpawnScratch);

impl Drop for ScratchTrimGuard<'_> {
    fn drop(&mut self) {
        self.0.trim_if_oversized();
    }
}

/// Reusable per-thread scratch storage for staging spawn buffers. All fields are private;
/// callers obtain a validated [`PreparedSpawn`] borrow from [`SpawnScratch::prepare_iters`].
#[derive(Default)]
pub(crate) struct SpawnScratch {
    buf: Vec<u8>,
    candidate: Vec<u8>,
    argv_offsets: Vec<usize>,
    env_offsets: Vec<usize>,
    ptrs: Vec<*mut c_char>,
    working_dir_offset: usize,
    bin_sh_offset: usize,
    prog_offset: usize,
    prog_len: usize,
    prog_has_slash: bool,
    path_offset: usize,
    path_len: usize,
    envp_start_idx: usize,
}

/// Validated borrow view over a [`SpawnScratch`] produced by [`SpawnScratch::prepare_iters`].
///
/// # Safety-usable invariant
/// Only constructible by [`SpawnScratch::prepare_iters`] after full validation:
/// - `buf` is immutably borrowed for `'a`, keeping all string pointers derived from it valid
///   and disjoint from `ptrs` and `candidate`.
/// - `bin_sh_offset`, `working_dir_offset`, and `prog_offset` each point to a NUL-terminated C
///   string inside `buf`.
/// - `prog_offset + prog_len < buf.len()` with `prog_len >= 1`, `buf[prog_offset + prog_len] == 0`,
///   and `path_offset + path_len <= buf.len()`.
/// - `ptrs` has length `>= 4` (`[bin_sh_ptr, argv[0], ..., NULL, env[0], ..., NULL]`),
///   `ptrs[0] == bin_sh_ptr()`, `envp_start_idx < ptrs.len()`, and both
///   `ptrs[1..envp_start_idx]` and `ptrs[envp_start_idx..]` are NULL-terminated arrays of
///   valid NUL-terminated C strings inside `buf`.
/// - When `!prog_has_slash`, `candidate` is resized to initialized bytes disjoint from `buf`
///   and `ptrs`.
pub(crate) struct PreparedSpawn<'a> {
    // Safety invariant: immutable backing buffer for all staged C strings and `PATH`.
    buf: &'a [u8],
    // Safety invariant: fixed-length validated pointer table (`len >= 4`, `envp_start_idx < len`).
    ptrs: &'a mut [*mut c_char],
    // Safety invariant: disjoint writable buffer for constructing candidate executable paths.
    candidate: &'a mut Vec<u8>,
    // Safety invariant: offsets/lengths are in bounds of `buf` as documented above.
    working_dir_offset: usize,
    bin_sh_offset: usize,
    prog_offset: usize,
    prog_len: usize,
    prog_has_slash: bool,
    path_offset: usize,
    path_len: usize,
    envp_start_idx: usize,
}

impl<'a> PreparedSpawn<'a> {
    /// Returns a pointer to the NUL-terminated `"/bin/sh"` string in `buf`.
    pub(crate) fn bin_sh_ptr(&self) -> *const c_char {
        self.buf[self.bin_sh_offset..].as_ptr().cast::<c_char>()
    }

    /// Returns a pointer to the NUL-terminated working directory string in `buf`.
    pub(crate) fn working_dir_ptr(&self) -> *const c_char {
        self.buf[self.working_dir_offset..].as_ptr().cast::<c_char>()
    }

    /// Returns a pointer to the NUL-terminated `argv[0]` program string in `buf`.
    pub(crate) fn prog_ptr(&self) -> *const c_char {
        self.buf[self.prog_offset..].as_ptr().cast::<c_char>()
    }

    /// Returns the non-empty `argv[0]` bytes (excluding the trailing NUL) inside `buf`.
    pub(crate) fn prog_bytes(&self) -> &'a [u8] {
        &self.buf[self.prog_offset..self.prog_offset + self.prog_len]
    }

    /// Returns whether `argv[0]` contains a `'/'` separator.
    pub(crate) fn prog_has_slash(&self) -> bool {
        self.prog_has_slash
    }

    /// Returns the staged parent `PATH` bytes inside `buf` (empty when `prog_has_slash()`).
    pub(crate) fn path_bytes(&self) -> &'a [u8] {
        &self.buf[self.path_offset..self.path_offset + self.path_len]
    }

    /// Returns the index in `ptrs` where the NULL-terminated `envp` slice begins
    /// (`< ptrs.len()`).
    pub(crate) fn envp_start_idx(&self) -> usize {
        self.envp_start_idx
    }

    /// Returns the raw base pointer of the validated `ptrs` table alongside a mutable handle
    /// to the disjoint `candidate` scratch buffer.
    ///
    /// # Safety-usable invariant
    /// The returned pointer is aligned, non-null, valid for `len >= 4` `*mut c_char` elements
    /// for the duration of this borrow, and satisfies [`PreparedSpawn`]'s `ptrs` layout
    /// invariants. Because `ptrs` is returned as a raw pointer, safe code cannot corrupt its
    /// entries.
    pub(crate) fn ptrs_ptr_and_candidate_mut(&mut self) -> (*mut *mut c_char, &mut Vec<u8>) {
        (self.ptrs.as_mut_ptr(), self.candidate)
    }
}

fn validate_env_pair_bytes(key: &[u8], value: &[u8]) -> io::Result<()> {
    // Match OpenJDK ProcessEnvironment: allow empty key "", forbid '=' in key and NUL in
    // key/value.
    if key.contains(&b'=') || key.contains(&0) || value.contains(&0) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid environment entry"));
    }
    Ok(())
}

impl SpawnScratch {
    fn trim_if_oversized(&mut self) {
        if self.buf.capacity() > MAX_RETAINED_SCRATCH_BUF_BYTES {
            self.buf.clear();
            self.buf.shrink_to(MAX_RETAINED_SCRATCH_BUF_BYTES);
        }
        if self.candidate.capacity() > MAX_RETAINED_CANDIDATE_BYTES {
            self.candidate.clear();
            self.candidate.shrink_to(MAX_RETAINED_CANDIDATE_BYTES);
        }
        if self.argv_offsets.capacity() > MAX_RETAINED_OFFSETS {
            self.argv_offsets.clear();
            self.argv_offsets.shrink_to(MAX_RETAINED_OFFSETS);
        }
        if self.env_offsets.capacity() > MAX_RETAINED_OFFSETS {
            self.env_offsets.clear();
            self.env_offsets.shrink_to(MAX_RETAINED_OFFSETS);
        }
        if self.ptrs.capacity() > MAX_RETAINED_OFFSETS * 2 {
            self.ptrs.clear();
            self.ptrs.shrink_to(MAX_RETAINED_OFFSETS * 2);
        }
    }

    fn push_cstr(
        &mut self,
        bytes: &[u8],
        error_kind: io::ErrorKind,
        what: &str,
    ) -> io::Result<usize> {
        if bytes.contains(&0) {
            return Err(io::Error::new(error_kind, what));
        }
        let off = self.buf.len();
        self.buf.extend_from_slice(bytes);
        self.buf.push(0);
        Ok(off)
    }

    fn push_env_pair(&mut self, key: &[u8], value: &[u8]) -> io::Result<usize> {
        validate_env_pair_bytes(key, value)?;
        let off = self.buf.len();
        self.buf.extend_from_slice(key);
        self.buf.push(b'=');
        self.buf.extend_from_slice(value);
        self.buf.push(0);
        Ok(off)
    }

    /// Validates `stdout_path` / `stderr_path` and validates/stages `argv`, `env`, and
    /// `working_dir`, returning a [`PreparedSpawn`] view whose safety-usable invariants hold for
    /// the returned borrow.
    pub(crate) fn prepare_iters<'a, A, E>(
        &mut self,
        argv: A,
        env: Option<E>,
        working_dir: &[u8],
        stdout_path: &[u8],
        stderr_path: &[u8],
    ) -> io::Result<PreparedSpawn<'_>>
    where
        A: Iterator<Item = &'a [u8]>,
        E: Iterator<Item = (&'a [u8], &'a [u8])>,
    {
        self.buf.clear();
        self.argv_offsets.clear();
        self.env_offsets.clear();
        self.ptrs.clear();

        if working_dir.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "working directory must not be empty",
            ));
        }
        if stdout_path.contains(&0) || stderr_path.contains(&0) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid file path"));
        }

        let wd_bytes = working_dir;
        let (argv_lb, _) = argv.size_hint();
        let env_lb = env.as_ref().map_or(32, |e| e.size_hint().0);
        let reserve = wd_bytes
            .len()
            .saturating_add(16)
            .saturating_add(argv_lb.saturating_mul(16))
            .saturating_add(env_lb.saturating_mul(64))
            .min(MAX_RETAINED_SCRATCH_BUF_BYTES);
        self.buf.reserve(reserve);

        self.bin_sh_offset = self.buf.len();
        self.buf.extend_from_slice(b"/bin/sh\0");

        self.working_dir_offset =
            self.push_cstr(wd_bytes, io::ErrorKind::InvalidData, "invalid working directory")?;

        let mut first_arg_len = 0usize;
        for bytes in argv {
            if self.argv_offsets.is_empty() {
                first_arg_len = bytes.len();
            }
            let off = self.push_cstr(
                bytes,
                io::ErrorKind::InvalidData,
                "invalid null character in command",
            )?;
            self.argv_offsets.push(off);
        }
        if self.argv_offsets.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "argv must not be empty"));
        }

        if let Some(env_iter) = env {
            for (k, v) in env_iter {
                let off = self.push_env_pair(k, v)?;
                self.env_offsets.push(off);
            }
        } else {
            for (k, v) in std::env::vars_os() {
                let off = self.push_env_pair(k.as_bytes(), v.as_bytes())?;
                self.env_offsets.push(off);
            }
        }

        if first_arg_len == 0 {
            return Err(io::Error::from_raw_os_error(libc::ENOENT));
        }

        self.prog_offset = self.argv_offsets[0];
        self.prog_len = first_arg_len;
        self.prog_has_slash =
            self.buf[self.prog_offset..self.prog_offset + self.prog_len].contains(&b'/');

        if self.prog_has_slash {
            self.path_offset = 0;
            self.path_len = 0;
        } else {
            // Match OpenJDK JDK_execvpe: search the parent process's PATH, defaulting to
            // `:/bin:/usr/bin` when unset. An empty PATH `""` yields one `.` entry.
            let inherited_path = std::env::var_os("PATH");
            let path_bytes =
                inherited_path.as_ref().map_or(DEFAULT_PATH_BYTES, |v| v.as_os_str().as_bytes());
            self.path_offset = self.buf.len();
            self.buf.extend_from_slice(path_bytes);
            self.path_len = path_bytes.len();
            let max_dir_len =
                path_bytes.split(|&b| b == b':').map(|d| d.len().max(1)).max().unwrap_or(1);
            let needed = wd_bytes.len() + 1 + max_dir_len + 1 + first_arg_len + 1;
            // Initialize candidate storage to `needed` bytes for deterministic child writes.
            self.candidate.clear();
            self.candidate.resize(needed, 0);
        }

        // Layout `ptrs`: `[bin_sh_ptr, argv[0], argv[1], ..., NULL, env[0], ..., NULL]`.
        // `ptrs[1..]` is passed to `execve`/`posix_spawn` normally; on `ENOEXEC`, `ptrs[1]` is
        // overwritten with the resolved executable path and `ptrs[0..]` is passed to `/bin/sh`.
        self.ptrs.push(self.buf[self.bin_sh_offset..].as_ptr().cast::<c_char>().cast_mut());
        for &off in &self.argv_offsets {
            self.ptrs.push(self.buf[off..].as_ptr().cast::<c_char>().cast_mut());
        }
        self.ptrs.push(std::ptr::null_mut());
        self.envp_start_idx = self.ptrs.len();
        for &off in &self.env_offsets {
            self.ptrs.push(self.buf[off..].as_ptr().cast::<c_char>().cast_mut());
        }
        self.ptrs.push(std::ptr::null_mut());
        Ok(PreparedSpawn {
            buf: &self.buf,
            ptrs: &mut self.ptrs,
            candidate: &mut self.candidate,
            working_dir_offset: self.working_dir_offset,
            bin_sh_offset: self.bin_sh_offset,
            prog_offset: self.prog_offset,
            prog_len: self.prog_len,
            prog_has_slash: self.prog_has_slash,
            path_offset: self.path_offset,
            path_len: self.path_len,
            envp_start_idx: self.envp_start_idx,
        })
    }
}

pub(crate) fn bytes_to_path(bytes: &[u8]) -> &Path {
    Path::new(OsStr::from_bytes(bytes))
}

pub(crate) fn open_redirect_pair(
    stdout_path: &[u8],
    stderr_path: &[u8],
) -> io::Result<(File, Option<File>)> {
    let stdout_file = open_redirect_file(stdout_path)?;
    if paths_refer_to_same_file(stdout_path, &stdout_file, stderr_path) {
        return Ok((stdout_file, None));
    }
    Ok((stdout_file, Some(open_redirect_file(stderr_path)?)))
}

fn paths_refer_to_same_file(stdout_path: &[u8], stdout_file: &File, stderr_path: &[u8]) -> bool {
    if stdout_path == stderr_path {
        return true;
    }
    if let (Ok(out_meta), Ok(err_meta)) =
        (stdout_file.metadata(), fs::metadata(bytes_to_path(stderr_path)))
    {
        return out_meta.dev() == err_meta.dev() && out_meta.ino() == err_meta.ino();
    }
    false
}

fn open_redirect_file(path: &[u8]) -> io::Result<File> {
    let path = bytes_to_path(path);

    // Match JavaSubprocessFactory.getRedirect: unlink existing regular files (including
    // symlinks to regular files and dangling symlinks) before opening with O_APPEND so writes
    // start from an empty file without relying on O_TRUNC alongside concurrent forks. Open with
    // O_NOFOLLOW unless preserving a special file (such as /dev/null or /dev/stdout) or falling
    // back after a failed unlink of a symlink to an existing regular file in a read-only dir.
    let mut use_nofollow = true;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.is_file() {
            let _ = fs::remove_file(path);
        } else if meta.file_type().is_symlink() {
            match fs::metadata(path) {
                Ok(t) if t.is_file() => {
                    if fs::remove_file(path).is_err() {
                        use_nofollow = false;
                    }
                }
                Ok(_) => {
                    // Symlink to special file (e.g. /dev/stdout) or directory: follow it.
                    use_nofollow = false;
                }
                Err(_) => {
                    // Dangling or unreadable symlink: unlink it and keep O_NOFOLLOW so we never
                    // create or append to the symlink target if unlinking fails.
                    let _ = fs::remove_file(path);
                }
            }
        } else {
            // Existing special file (e.g. /dev/null, FIFO) or directory: preserve it.
            use_nofollow = false;
        }
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    if use_nofollow {
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    opts.open(path).map_err(|err| {
        // Preserve the error kind for callers, except map OS `InvalidInput` to `Other` so
        // FFI does not confuse an `open()` error (whose raw OS code is dropped by wrapping)
        // with caller argument validation errors.
        let kind = match err.kind() {
            io::ErrorKind::InvalidInput => io::ErrorKind::Other,
            other => other,
        };
        io::Error::new(kind, format!("redirect \"{}\": {err}", path.display()))
    })
}

fn raw_exit_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    if let Some(signal) = status.signal() {
        return 128 + signal;
    }
    -1
}

fn terminate_pid(pid: u32) {
    let Ok(pid_c) = libc::pid_t::try_from(pid) else {
        return;
    };
    if pid_c <= 0 {
        // Never pass 0 or -1 to kill(), which targets the process group or all processes.
        return;
    }
    // SAFETY: `pid_c > 0` targets only the specific child process.
    let _ = unsafe { libc::kill(pid_c, libc::SIGTERM) };
}
