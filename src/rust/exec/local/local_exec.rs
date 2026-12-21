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

//! Local OS subprocess execution with timeout and interrupt cancellation support.
//!
//! Arguments, environment entries, and paths are passed as raw bytes (`&[u8]`) matching Bazel's
//! internal string encoding (raw OS bytes on Unix, UTF-8 bytes when non-Unix backends are added),
//! preserving arbitrary non-UTF-8 bytes without platform-specific `OsStr` conversions at callers.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

cfg_select! {
    all(
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "powerpc64",
            target_arch = "s390x",
            target_arch = "riscv64"
        )
    ) => {
        mod local_exec_linux;
        mod local_exec_unix;

        mod imp {
            pub(crate) use crate::local_exec_linux::run_linux_clone_vfork as run_iters;
            pub(crate) use crate::local_exec_unix::RunningProcessState;

            pub(crate) fn is_supported() -> bool {
                true
            }
        }
    }
    _ => {
        mod imp {
            use std::io;
            use std::time::Duration;

            use crate::{CancelSlot, LocalExecOutcome};

            pub(crate) struct RunningProcessState;

            impl RunningProcessState {
                pub(crate) fn new() -> Self {
                    Self
                }

                pub(crate) fn cancel(&self) {}

                pub(crate) fn reset(&self) {}
            }

            pub(crate) fn is_supported() -> bool {
                false
            }

            pub(crate) fn run_iters<'a, A, E>(
                _argv: A,
                _env: Option<E>,
                _working_dir: &[u8],
                _stdout_path: &[u8],
                _stderr_path: &[u8],
                _timeout: Duration,
                _cancel_slot: &mut CancelSlot,
            ) -> io::Result<LocalExecOutcome>
            where
                A: Iterator<Item = &'a [u8]>,
                E: Iterator<Item = (&'a [u8], &'a [u8])>,
            {
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "local_exec is not supported on this platform",
                ))
            }
        }
    }
}

/// Parameters for a single local subprocess execution.
#[derive(Debug, Clone, Copy)]
pub struct LocalExecRequest<'a> {
    pub argv: &'a [&'a [u8]],
    pub env: Option<&'a [(&'a [u8], &'a [u8])]>,
    pub working_dir: &'a [u8],
    pub stdout_path: &'a [u8],
    pub stderr_path: &'a [u8],
    pub timeout: Duration,
}

/// Outcome of a completed local subprocess execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalExecOutcome {
    /// Process exited normally or by signal (`128 + signal` on Unix).
    Exited(i32),
    /// Process timed out and terminated with the given raw exit code (`128 + signal` on Unix).
    TimedOut(i32),
    /// Execution was cancelled before spawn or while running.
    Cancelled,
}

struct CancelState {
    cancelled: AtomicBool,
    running: imp::RunningProcessState,
}

/// Exclusive execution slot that tracks a single in-flight subprocess for cancellation.
///
/// Because `CancelSlot` is not `Clone` and [`run`] / [`run_iters`] take `&mut CancelSlot`, the
/// compiler prevents sharing one slot across concurrent executions. Call [`Self::token`] to obtain
/// a cloneable [`CancelToken`] that can cancel the active execution from another thread.
pub struct CancelSlot {
    state: Arc<CancelState>,
}

impl CancelSlot {
    pub fn new() -> Self {
        Self {
            state: Arc::new(CancelState {
                cancelled: AtomicBool::new(false),
                running: imp::RunningProcessState::new(),
            }),
        }
    }

    /// Returns a cloneable cancellation handle bound to this slot.
    #[must_use]
    pub fn token(&self) -> CancelToken {
        CancelToken { state: Arc::clone(&self.state) }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::SeqCst)
    }

    /// Clears cancellation state so this slot can be reused for a subsequent execution.
    ///
    /// Existing [`CancelToken`] handles obtained from this slot remain attached to it. Stale
    /// watchdog timeouts from completed runs are ignored via per-run IDs.
    pub fn reset(&mut self) {
        self.state.cancelled.store(false, Ordering::SeqCst);
        self.state.running.reset();
    }
}

impl Default for CancelSlot {
    fn default() -> Self {
        Self::new()
    }
}

/// Thread-safe cancellation handle that terminates the active subprocess in its [`CancelSlot`].
#[derive(Clone)]
pub struct CancelToken {
    state: Arc<CancelState>,
}

impl CancelToken {
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::SeqCst)
    }

    /// Marks the owning [`CancelSlot`] cancelled and sends a graceful termination signal to its
    /// active subprocess, if one is currently running.
    pub fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::SeqCst);
        self.state.running.cancel();
    }
}

/// Returns `true` when this binary has a supported native `local_exec` backend on the current host.
#[must_use]
pub fn is_supported() -> bool {
    imp::is_supported()
}

/// Executes the subprocess specified by `req`, enforcing timeout and cancellation.
///
/// If cancelled or timed out, this function sends a termination signal and waits
/// for the child process to exit before returning.
pub fn run(
    req: &LocalExecRequest<'_>,
    cancel_slot: &mut CancelSlot,
) -> io::Result<LocalExecOutcome> {
    run_iters(
        req.argv.iter().copied(),
        req.env.map(|env| env.iter().copied()),
        req.working_dir,
        req.stdout_path,
        req.stderr_path,
        req.timeout,
        cancel_slot,
    )
}

/// Zero-allocation variant of [`run`] that reads `argv` and `env` from iterators.
pub fn run_iters<'a, A, E>(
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
    if !imp::is_supported() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "local_exec is not supported on this platform",
        ));
    }
    let mut argv = argv.peekable();
    if argv.peek().is_none() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "argv must not be empty"));
    }
    if cancel_slot.is_cancelled() {
        return Ok(LocalExecOutcome::Cancelled);
    }
    imp::run_iters(argv, env, working_dir, stdout_path, stderr_path, timeout, cancel_slot)
}
