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

//! Linux 64-bit glibc `clone(CLONE_VM | CLONE_VFORK)` backend for `local_exec`.
//!
//! # Linker invariant
//! Linux binaries and shared libraries linking this crate must be linked with eager PLT binding
//! (`-Wl,-z,now`, setting `DT_BIND_NOW` / `DF_BIND_NOW` / `DF_1_NOW`) so `child_main` never enters
//! `_dl_runtime_resolve` inside the `CLONE_VM | CLONE_VFORK` child (which is not async-signal-safe
//! and can overflow the 32 KiB child stack, e.g. via AVX-512 `XSAVE`). Enforced for Bazel/Blaze
//! targets via the `:linux_bind_now` dependency in `BUILD`, and via `-C link-arg=-Wl,-z,now` in
//! `scripts/bootstrap/build_rust_ffi.sh` for Stage 1 bootstrap.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;
use std::os::unix::process::ExitStatusExt;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use crate::local_exec_unix::{
    default_sigaction, dev_null_fd, empty_sigset, ensure_fd_ge_3, ensure_scheduler_for_timeout,
    ensure_sigchld_default, open_redirect_pair, publish_and_wait, waitpid_eintr, PreparedSpawn,
    ScratchTrimGuard, UNIX_SCRATCH,
};
use crate::{CancelSlot, LocalExecOutcome};

pub(crate) fn run_linux_clone_vfork<'a, A, E>(
    argv: A,
    env: Option<E>,
    working_dir: &[u8],
    stdout_path: &[u8],
    stderr_path: &[u8],
    timeout: Duration,
    cancel_slot: &mut CancelSlot,
) -> io::Result<LocalExecOutcome>
where
    A: Iterator<Item = &'a [u8]>,
    E: Iterator<Item = (&'a [u8], &'a [u8])>,
{
    ensure_sigchld_default();
    let Some(pid) = UNIX_SCRATCH.with(|cell| -> io::Result<Option<c_int>> {
        let mut scratch = cell.borrow_mut();
        let trim_guard = ScratchTrimGuard(&mut scratch);
        // Validate and stage inputs before touching redirect files on disk.
        let mut prepared =
            trim_guard.0.prepare_iters(argv, env, working_dir, stdout_path, stderr_path)?;
        ensure_scheduler_for_timeout(timeout)?;
        if cancel_slot.is_cancelled() {
            return Ok(None);
        }
        let (stdout_file, stderr_file) = open_redirect_pair(stdout_path, stderr_path)?;
        let stdout_file = ensure_fd_ge_3(stdout_file)?;
        let stdout_fd = stdout_file.as_raw_fd();
        let stderr_file = stderr_file.map(ensure_fd_ge_3).transpose()?;
        let stderr_fd = stderr_file.as_ref().map_or(stdout_fd, AsRawFd::as_raw_fd);
        let dev_null_fd = dev_null_fd()?;
        let pid = spawn_serialized_clone_vfork(
            dev_null_fd,
            stdout_fd,
            stderr_fd,
            &mut prepared,
            cancel_slot,
        );
        drop(stdout_file);
        drop(stderr_file);
        pid
    })?
    else {
        return Ok(LocalExecOutcome::Cancelled);
    };

    let pid_u32 = u32::try_from(pid)
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| io::Error::other("clone returned non-positive child PID"))?;
    publish_and_wait(pid_u32, timeout, cancel_slot, || waitpid_eintr(pid).map(ExitStatus::from_raw))
}

#[repr(C, align(16))]
struct AlignedChildStack([u8; 32768]);

impl AlignedChildStack {
    fn new_boxed() -> Box<Self> {
        Box::new(Self([0u8; 32768]))
    }
}

fn spawn_serialized_clone_vfork(
    dev_null_fd: c_int,
    stdout_fd: c_int,
    stderr_fd: c_int,
    prepared: &mut PreparedSpawn<'_>,
    cancel_slot: &CancelSlot,
) -> io::Result<Option<c_int>> {
    #[inline(always)]
    fn is_path_search_retry_errno(err: c_int) -> bool {
        matches!(
            err,
            libc::ENOENT
                | libc::ENOTDIR
                | libc::ENODEV
                | libc::ENAMETOOLONG
                | libc::ELOOP
                | libc::ETIMEDOUT
                | libc::ESTALE
        )
    }

    struct CloneArgs<'a> {
        ptrs_base: *mut *mut c_char,
        envp_start_idx: usize,
        bin_sh_ptr: *const c_char,
        working_dir_ptr: *const c_char,
        prog_ptr: *const c_char,
        prog: &'a [u8],
        prog_has_slash: bool,
        path: &'a [u8],
        candidate: &'a mut [u8],
        dev_null_fd: c_int,
        stdout_fd: c_int,
        stderr_fd: c_int,
        open_max: c_int,
        child_errno: AtomicI32,
    }

    /// Duplicates `oldfd` onto `newfd`, retrying on `EINTR`.
    ///
    /// # Safety
    /// Must be called on a thread/child with valid, exclusively accessed TLS `errno` (such as the
    /// `CLONE_VFORK` child while the parent thread is suspended) and valid open `oldfd`.
    #[inline(always)]
    unsafe fn dup2_eintr(oldfd: c_int, newfd: c_int) -> bool {
        // SAFETY: Caller guarantees `oldfd` is a valid open FD and `*__errno_location()` points to
        // valid, aligned, unaliased TLS storage (`CLONE_VFORK` suspends the parent thread).
        unsafe {
            loop {
                if libc::dup2(oldfd, newfd) >= 0 {
                    return true;
                }
                if *libc::__errno_location() != libc::EINTR {
                    return false;
                }
            }
        }
    }

    /// Fallback FD closer when `SYS_close_range` is unavailable, kept out-of-line so the 1 KiB
    /// `getdents64` buffer does not enlarge `child_main`'s hot stack frame.
    ///
    /// # Safety
    /// Must only be called in the child process created without `CLONE_FILES` (so closing FDs does
    /// not mutate the parent's FD table), after `dup2` has installed FDs `0`, `1`, and `2`.
    #[cold]
    #[inline(never)]
    unsafe fn close_fds_fallback(open_max: c_int) {
        // SAFETY: `SYS_openat` is async-signal-safe, operates on the child's private FD table, and
        // `c"/proc/self/fd".as_ptr()` is a valid NUL-terminated C string.
        let dir_fd = unsafe {
            libc::syscall(
                libc::SYS_openat,
                libc::AT_FDCWD,
                c"/proc/self/fd".as_ptr(),
                libc::O_RDONLY,
                0 as c_int,
            ) as c_int
        };
        if dir_fd >= 0 {
            let mut buf = [0u8; 1024];
            loop {
                // SAFETY: `dir_fd` is a valid open directory FD and `buf` provides 1024 writable
                // bytes on the child's stack for async-signal-safe `SYS_getdents64`.
                let n = unsafe {
                    libc::syscall(libc::SYS_getdents64, dir_fd, buf.as_mut_ptr(), buf.len())
                };
                if n <= 0 {
                    break;
                }
                let total = n as usize;
                let mut pos = 0usize;
                while pos + 19 <= total {
                    let reclen = u16::from_ne_bytes([buf[pos + 16], buf[pos + 17]]) as usize;
                    if reclen < 19 || pos + reclen > total {
                        break;
                    }
                    let name_end =
                        (pos + 19..pos + reclen).find(|&i| buf[i] == 0).unwrap_or(pos + reclen);
                    let name = &buf[pos + 19..name_end];
                    if !name.is_empty() && name.iter().all(|b| b.is_ascii_digit()) {
                        let mut fd: i32 = 0;
                        let mut valid = true;
                        for &b in name {
                            match fd.checked_mul(10).and_then(|v| v.checked_add((b - b'0') as i32))
                            {
                                Some(v) => fd = v,
                                None => {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                        if valid && fd >= 3 && fd != dir_fd {
                            // SAFETY: Caller guarantees the child has a private FD table and
                            // `fd >= 3` preserves stdin/stdout/stderr and `dir_fd`.
                            let _ = unsafe { libc::close(fd) };
                        }
                    }
                    pos += reclen;
                }
            }
            // SAFETY: `dir_fd` was opened above in the child's private FD table and is no longer
            // used.
            let _ = unsafe { libc::close(dir_fd) };
            return;
        }
        for fd in 3..open_max {
            // SAFETY: Caller guarantees the child has a private FD table and `fd >= 3`.
            let _ = unsafe { libc::close(fd) };
        }
    }

    /// Closes all inherited file descriptors `>= 3` in the child process.
    ///
    /// # Safety
    /// Must only be called in the child process created without `CLONE_FILES` (so closing FDs does
    /// not mutate the parent's FD table), after `dup2` has installed FDs `0`, `1`, and `2`.
    #[inline(always)]
    unsafe fn close_fds_from_3(open_max: c_int) {
        // SAFETY: Child was created without `CLONE_FILES`, so its FD table is private and
        // `SYS_close_range` / `close_fds_fallback` cannot close parent FDs.
        unsafe {
            if libc::syscall(libc::SYS_close_range, 3 as c_uint, u32::MAX, 0 as c_uint) == 0 {
                return;
            }
            close_fds_fallback(open_max);
        }
    }

    /// Invokes `execve(pathname, argv_ptr, envp_ptr)`, falling back to `/bin/sh` on `ENOEXEC`.
    ///
    /// # Safety
    /// - `ptrs_base` must point to an exclusively mutable array of `>= 4` aligned `*mut c_char`
    ///   slots (`ptrs_base[0] == bin_sh_ptr`, NULL-terminated after `argv`), and `bin_sh_ptr` must
    ///   be a valid NUL-terminated C string.
    /// - `pathname` must be a valid NUL-terminated C string that remains live until `execve`
    ///   succeeds or this call returns. On `/bin/sh` `execve` failure, `ptrs_base[1]` is restored
    ///   to `orig_arg0` before returning; on `/bin/sh` `execve` success, `ptrs_base[1]` remains
    ///   set to `pathname` after `clone` returns, so the parent must never read `ptrs` after
    ///   `clone` (and `SpawnScratch::prepare_iters` clears and rebuilds it on the next call).
    /// - `argv_ptr` and `envp_ptr` must be NULL-terminated arrays of valid NUL-terminated C
    ///   strings.
    /// - `*__errno_location()` must point to valid, aligned, unaliased TLS storage (satisfied in
    ///   the `CLONE_VFORK` child while the parent thread is suspended).
    #[inline(always)]
    unsafe fn exec_with_enoexec_fallback(
        ptrs_base: *mut *mut c_char,
        bin_sh_ptr: *const c_char,
        pathname: *const c_char,
        argv_ptr: *const *const c_char,
        envp_ptr: *const *const c_char,
    ) -> c_int {
        // SAFETY: Caller guarantees `pathname`, `argv_ptr`, and `envp_ptr` are valid
        // NUL/NULL-terminated C strings/arrays and `*__errno_location()` is valid unaliased TLS.
        let err = unsafe {
            libc::execve(pathname, argv_ptr, envp_ptr);
            *libc::__errno_location()
        };
        if err == libc::ENOEXEC {
            // Overwrite `argv[0]` slot (`ptrs[1]`) with resolved script path and pass
            // `ptrs[0..]` = `["/bin/sh", pathname, argv[1..], NULL]` (matching OpenJDK).
            // SAFETY: Caller guarantees `ptrs_base` has `>= 4` aligned, exclusively mutable slots
            // with `ptrs_base[0] == bin_sh_ptr` and a NULL terminator after `argv`, so
            // `ptrs_base.add(1)` is in bounds, aligned, and unaliased. If `/bin/sh` `execve` fails,
            // `orig_arg0` is restored before returning; if it succeeds, the parent never reads
            // `ptrs` after `clone` and clears/overwrites it in `prepare_iters`.
            return unsafe {
                let orig_arg0 = ptrs_base.add(1).read();
                ptrs_base.add(1).write(pathname.cast_mut());
                libc::execve(bin_sh_ptr, ptrs_base.cast::<*const c_char>(), envp_ptr);
                let sh_err = *libc::__errno_location();
                ptrs_base.add(1).write(orig_arg0);
                sh_err
            };
        }
        err
    }

    /// Child entry point for `clone(CLONE_VM | CLONE_VFORK | SIGCHLD)`.
    ///
    /// # Safety
    /// - Must only be invoked by `clone` with `CLONE_VM | CLONE_VFORK | SIGCHLD` (without
    ///   `CLONE_FILES` or `CLONE_THREAD`) on a dedicated 16-byte-aligned 32 KiB stack, with `arg`
    ///   pointing to a live, initialized, exclusively accessible `CloneArgs<'_>` whose parent
    ///   thread stays suspended until `execve` or `_exit`.
    /// - The enclosing binary/DSO must be linked with `-Wl,-z,now` so none of the libc calls below
    ///   enter `_dl_runtime_resolve` (see the module-level linker invariant).
    #[inline(never)]
    unsafe extern "C" fn child_main(arg: *mut c_void) -> c_int {
        // SAFETY: `CLONE_VFORK` suspends the parent thread until `execve` or `_exit`, and the
        // parent does not access `ctx` (including `old_mask`, which lives outside `CloneArgs`)
        // until `clone` returns, so `arg` is valid, aligned, and exclusively accessible here.
        let ctx = unsafe { &mut *arg.cast::<CloneArgs<'_>>() };
        let fail = |errno: c_int| -> ! {
            ctx.child_errno.store(errno, Ordering::Release);
            // SAFETY: Async-signal-safe termination without running parent `atexit` handlers or
            // flushing stdio buffers.
            unsafe { libc::_exit(127) }
        };

        // SAFETY: `dev_null_fd`, `stdout_fd`, and `stderr_fd` are valid open FDs `>= 3`, and TLS
        // `errno` is exclusively accessed while the parent thread is suspended.
        let dup_ok = unsafe {
            dup2_eintr(ctx.dev_null_fd, 0)
                && dup2_eintr(ctx.stdout_fd, 1)
                && dup2_eintr(ctx.stderr_fd, 2)
        };
        if !dup_ok {
            // SAFETY: TLS `errno` is valid, aligned, and unaliased while the parent is suspended.
            fail(unsafe { *libc::__errno_location() });
        }
        // SAFETY: Child has a private FD table (no `CLONE_FILES`) and FDs 0..=2 are installed.
        unsafe { close_fds_from_3(ctx.open_max) };
        // SAFETY: `working_dir_ptr` is a valid NUL-terminated C string per `PreparedSpawn`.
        if unsafe { libc::chdir(ctx.working_dir_ptr) } < 0 {
            // SAFETY: TLS `errno` is valid, aligned, and unaliased while the parent is suspended.
            fail(unsafe { *libc::__errno_location() });
        }

        // Reset parent-caught signal handlers to SIG_DFL and unconditionally reset SIGPIPE
        // before clearing the signal mask so HotSpot's blocked SIGQUIT or inherited SIGPIPE=SIG_IGN
        // never leaks into child build actions.
        let dfl = default_sigaction();
        for sig in 1..=64 {
            let reset = if sig == libc::SIGPIPE {
                true
            } else {
                let mut sa = MaybeUninit::<libc::sigaction>::uninit();
                // SAFETY: `sig` is a valid Linux signal number and `sa.as_mut_ptr()` is valid
                // aligned writable storage; when `sigaction` returns `0`, `sa` is initialized.
                unsafe {
                    if libc::sigaction(sig, std::ptr::null(), sa.as_mut_ptr()) == 0 {
                        let sa = sa.assume_init();
                        sa.sa_sigaction != libc::SIG_DFL && sa.sa_sigaction != libc::SIG_IGN
                    } else {
                        false
                    }
                }
            };
            if reset {
                // SAFETY: `sig` is a valid Linux signal number and `dfl` is initialized above.
                let _ = unsafe { libc::sigaction(sig, &dfl, std::ptr::null_mut()) };
            }
        }
        let empty_mask = empty_sigset();
        // SAFETY: `empty_mask` is an initialized `libc::sigset_t`.
        let _ = unsafe {
            libc::sigprocmask(libc::SIG_SETMASK, &raw const empty_mask, std::ptr::null_mut())
        };

        let ptrs_base = ctx.ptrs_base;
        let bin_sh_ptr = ctx.bin_sh_ptr;
        // SAFETY: `PreparedSpawn` guarantees `ptrs_base` has `len >= 4` and
        // `envp_start_idx < len`, so both pointer offsets stay within the same allocation.
        let (argv_ptr, envp_ptr) = unsafe {
            (
                ptrs_base.add(1).cast::<*const c_char>(),
                ptrs_base.add(ctx.envp_start_idx).cast::<*const c_char>(),
            )
        };

        if ctx.prog_has_slash {
            // SAFETY: `PreparedSpawn` guarantees `ptrs_base`, `bin_sh_ptr`, `prog_ptr`, `argv_ptr`,
            // and `envp_ptr` satisfy `exec_with_enoexec_fallback`, and the parent never reads
            // `ptrs` after `clone`.
            let err = unsafe {
                exec_with_enoexec_fallback(ptrs_base, bin_sh_ptr, ctx.prog_ptr, argv_ptr, envp_ptr)
            };
            fail(err);
        }

        let path = ctx.path;
        let prog = ctx.prog;
        let cand = &mut *ctx.candidate;
        let mut saw_permission_denied = false;
        let mut last_err = libc::ENOENT;
        for raw_dir in path.split(|&b| b == b':') {
            let dir = if raw_dir.is_empty() { b"." } else { raw_dir };
            if dir.contains(&0) {
                continue;
            }
            let mut pos = 0usize;
            let need_slash = !dir.ends_with(b"/");
            let total = dir.len() + usize::from(need_slash) + prog.len() + 1;
            if total > cand.len() {
                continue;
            }
            cand[pos..pos + dir.len()].copy_from_slice(dir);
            pos += dir.len();
            if need_slash {
                cand[pos] = b'/';
                pos += 1;
            }
            cand[pos..pos + prog.len()].copy_from_slice(prog);
            pos += prog.len();
            cand[pos] = 0;

            // SAFETY: `cand` was NUL-terminated at `pos` above and stays live until the next
            // iteration or `_exit`; `ptrs_base`, `bin_sh_ptr`, `argv_ptr`, and `envp_ptr` satisfy
            // `exec_with_enoexec_fallback`, and the parent never reads `ptrs` after `clone`.
            let err = unsafe {
                exec_with_enoexec_fallback(
                    ptrs_base,
                    bin_sh_ptr,
                    cand.as_ptr().cast::<c_char>(),
                    argv_ptr,
                    envp_ptr,
                )
            };
            if err == libc::EACCES {
                saw_permission_denied = true;
                continue;
            }
            if is_path_search_retry_errno(err) {
                last_err = err;
                continue;
            }
            fail(err);
        }
        fail(if saw_permission_denied { libc::EACCES } else { last_err });
    }

    let bin_sh_ptr = prepared.bin_sh_ptr();
    let working_dir_ptr = prepared.working_dir_ptr();
    let prog_ptr = prepared.prog_ptr();
    let prog = prepared.prog_bytes();
    let prog_has_slash = prepared.prog_has_slash();
    let path = prepared.path_bytes();
    let envp_start_idx = prepared.envp_start_idx();
    let (ptrs_base, candidate) = prepared.ptrs_ptr_and_candidate_mut();
    // SAFETY: `_SC_OPEN_MAX` is a valid POSIX sysconf query; clamping bounds the worst-case
    // fallback loop.
    let raw_open_max = unsafe { libc::sysconf(libc::_SC_OPEN_MAX) };
    let open_max =
        if raw_open_max > 0 { raw_open_max.clamp(1024, 1_048_576) as c_int } else { 1024 };
    let mut ctx = CloneArgs {
        ptrs_base,
        envp_start_idx,
        bin_sh_ptr,
        working_dir_ptr,
        prog_ptr,
        prog,
        prog_has_slash,
        path,
        candidate: candidate.as_mut_slice(),
        dev_null_fd,
        stdout_fd,
        stderr_fd,
        open_max,
        child_errno: AtomicI32::new(0),
    };

    let block_mask = {
        let mut mask = MaybeUninit::<libc::sigset_t>::uninit();
        // SAFETY: `mask.as_mut_ptr()` is valid aligned writable storage initialized by `sigfillset`
        // before `sigdelset` removes valid synchronous signal numbers.
        unsafe {
            libc::sigfillset(mask.as_mut_ptr());
            let mut mask = mask.assume_init();
            for sig in [libc::SIGILL, libc::SIGABRT, libc::SIGBUS, libc::SIGFPE, libc::SIGSEGV] {
                libc::sigdelset(&mut mask, sig);
            }
            mask
        }
    };

    // Serialize Rust `clone(CLONE_VFORK)` spawns on Linux to guard exclusive access to the single
    // lazily heap-allocated 32 KiB `AlignedChildStack` (zero RSS when unused) and prevent Rust
    // spawns from overlapping each other (note: independent of `JavaSubprocessFactory.FORK_EXECUTOR`).
    static SPAWN_LOCK: Mutex<Option<Box<AlignedChildStack>>> = Mutex::new(None);
    let (pid, spawn_errno) = {
        let mut guard = SPAWN_LOCK.lock().expect("SPAWN_LOCK mutex should not be poisoned");
        if cancel_slot.is_cancelled() {
            return Ok(None);
        }
        let child_stack = guard.get_or_insert_with(AlignedChildStack::new_boxed);
        let mut old_mask = MaybeUninit::<libc::sigset_t>::uninit();
        // SAFETY: `block_mask` is initialized and `old_mask.as_mut_ptr()` is valid aligned writable
        // storage; when `pthread_sigmask` returns `0`, `old_mask` is initialized and restored
        // below.
        let mask_saved = unsafe {
            libc::pthread_sigmask(libc::SIG_BLOCK, &raw const block_mask, old_mask.as_mut_ptr())
                == 0
        };
        // SAFETY:
        // - `child_main` is kept `unsafe extern "C" fn` so safe Rust cannot call it directly.
        //   `libc::clone`'s declaration takes `extern "C" fn(*mut c_void) -> c_int` (identical ABI
        //   and representation) and is itself `unsafe`, invoking the callback strictly once with
        //   `arg = &raw mut ctx` in the child created with `CLONE_VM | CLONE_VFORK | SIGCHLD`
        //   (without `CLONE_FILES` or `CLONE_THREAD`). The parent thread is suspended until
        //   `execve` or `_exit` so `ctx` and every buffer from `PreparedSpawn` stay live and
        //   exclusively accessed (and the parent never reads `ptrs` again after `clone`).
        // - The `:linux_bind_now` dependency (and `-C link-arg=-Wl,-z,now` in bootstrap) satisfies
        //   `child_main`'s eager PLT binding requirement.
        // - `stack_top` points 1-past-the-end of `child_stack.0` (`32 KiB`, `align(16)`), giving a
        //   16-byte-aligned top of downward-growing stack within the lock-protected heap allocation.
        // - `*__errno_location()` points to valid aligned TLS storage on the parent thread.
        let (pid, spawn_errno) = unsafe {
            let stack_top = child_stack.0.as_mut_ptr().add(child_stack.0.len()).cast::<c_void>();
            let child_cb = std::mem::transmute::<
                unsafe extern "C" fn(*mut c_void) -> c_int,
                extern "C" fn(*mut c_void) -> c_int,
            >(child_main);
            let pid = libc::clone(
                child_cb,
                stack_top,
                libc::CLONE_VM | libc::CLONE_VFORK | libc::SIGCHLD,
                (&raw mut ctx).cast::<c_void>(),
            );
            let spawn_errno = if pid < 0 { *libc::__errno_location() } else { 0 };
            (pid, spawn_errno)
        };
        if mask_saved {
            // SAFETY: `old_mask` was initialized by the `pthread_sigmask` call above.
            let _ = unsafe {
                libc::pthread_sigmask(libc::SIG_SETMASK, old_mask.as_ptr(), std::ptr::null_mut())
            };
        }
        (pid, spawn_errno)
    };

    if pid < 0 {
        return Err(io::Error::from_raw_os_error(spawn_errno));
    }
    let child_errno = ctx.child_errno.load(Ordering::Acquire);
    if child_errno != 0 {
        let _ = waitpid_eintr(pid);
        return Err(io::Error::from_raw_os_error(child_errno));
    }
    Ok(Some(pid))
}
