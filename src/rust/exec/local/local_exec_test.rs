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

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use googletest::matchers::eq;
use googletest::{expect_that, gtest};
use local_exec::{run, CancelSlot, LocalExecOutcome, LocalExecRequest};

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{}_{}_{}", prefix, std::process::id(), id));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_with_timeout(
    dir: &TempTestDir,
    argv: &[&[u8]],
    env: Option<&[(&[u8], &[u8])]>,
    stdout_path: &Path,
    stderr_path: &Path,
    timeout: Duration,
) -> io::Result<LocalExecOutcome> {
    let mut slot = CancelSlot::new();
    run(
        &LocalExecRequest {
            argv,
            env,
            working_dir: dir.path().as_os_str().as_encoded_bytes(),
            stdout_path: stdout_path.as_os_str().as_encoded_bytes(),
            stderr_path: stderr_path.as_os_str().as_encoded_bytes(),
            timeout,
        },
        &mut slot,
    )
}

#[gtest]
fn cancel_slot_reset_clears_cancellation_for_reuse() {
    let mut slot = CancelSlot::new();
    let token = slot.token();
    token.cancel();
    expect_that!(slot.is_cancelled(), eq(true));
    expect_that!(token.is_cancelled(), eq(true));
    slot.reset();
    expect_that!(slot.is_cancelled(), eq(false));
    expect_that!(token.is_cancelled(), eq(false));
}

#[cfg(target_os = "linux")]
mod supported_tests {
    use std::ffi::{c_int, OsStr};
    use std::fs;
    use std::io::{self, ErrorKind, Read};
    use std::mem::MaybeUninit;
    use std::os::fd::FromRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use googletest::matchers::{contains_substring, eq, not};
    use googletest::{expect_eq, expect_that, expect_true, gtest, verify_eq, Result};
    use local_exec::{
        is_supported, run, CancelSlot, CancelToken, LocalExecOutcome, LocalExecRequest,
    };

    use super::{run_with_timeout, TempTestDir};

    fn run_simple(
        dir: &TempTestDir,
        argv: &[&[u8]],
        env: Option<&[(&[u8], &[u8])]>,
        stdout_path: &Path,
        stderr_path: &Path,
    ) -> io::Result<LocalExecOutcome> {
        run_with_timeout(dir, argv, env, stdout_path, stderr_path, Duration::ZERO)
    }

    fn write_script(path: &Path, content: &str, mode: u32) {
        fs::write(path, content).expect("write script");
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).expect("chmod script");
    }

    #[gtest]
    fn run_captures_stdout_stderr_and_exit_code() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_basic");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        fs::write(&stdout_path, "stale\n").expect("write stale stdout");

        let argv: &[&[u8]] = &[b"/bin/sh", b"-c", b"echo out; echo err >&2; exit 7"];
        let outcome = run_simple(&dir, argv, None, &stdout_path, &stderr_path).expect("run");
        expect_that!(outcome, eq(LocalExecOutcome::Exited(7)));
        expect_that!(fs::read_to_string(&stdout_path).expect("read stdout"), eq("out\n"));
        expect_that!(fs::read_to_string(&stderr_path).expect("read stderr"), eq("err\n"));

        let symlink_target = dir.path().join("target.txt");
        let symlink_out = dir.path().join("link.txt");
        fs::write(&symlink_target, "stale\n").expect("write symlink target");
        symlink(&symlink_target, &symlink_out).expect("create symlink");
        let link_outcome =
            run_simple(&dir, &[b"/bin/sh", b"-c", b"echo fresh"], None, &symlink_out, &stderr_path)
                .expect("run with symlink redirect");
        expect_that!(link_outcome, eq(LocalExecOutcome::Exited(0)));
        expect_that!(fs::read_to_string(&symlink_out).expect("read symlink out"), eq("fresh\n"));
        expect_that!(fs::read_to_string(&symlink_target).expect("target untouched"), eq("stale\n"));

        let dangling_target = dir.path().join("dangling_target.txt");
        let dangling_out = dir.path().join("dangling_link.txt");
        symlink(&dangling_target, &dangling_out).expect("create dangling symlink");
        let dangling_outcome = run_simple(
            &dir,
            &[b"/bin/sh", b"-c", b"echo replaced"],
            None,
            &dangling_out,
            &stderr_path,
        )
        .expect("run with dangling symlink redirect");
        expect_that!(dangling_outcome, eq(LocalExecOutcome::Exited(0)));
        expect_that!(
            fs::symlink_metadata(&dangling_out)
                .expect("stat dangling_out")
                .file_type()
                .is_symlink(),
            eq(false)
        );
        expect_that!(
            fs::read_to_string(&dangling_out).expect("read dangling out"),
            eq("replaced\n")
        );
        expect_that!(dangling_target.exists(), eq(false));
    }

    #[gtest]
    fn run_shared_stdout_and_stderr_path_preserves_both_streams() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_shared_out");
        let combined_path = dir.path().join("combined.txt");
        fs::write(&combined_path, "stale\n").expect("write stale combined");

        let argv: &[&[u8]] = &[b"/bin/sh", b"-c", b"echo out; echo err >&2"];
        let outcome = run_simple(&dir, argv, None, &combined_path, &combined_path).expect("run");
        expect_that!(outcome, eq(LocalExecOutcome::Exited(0)));
        let combined = fs::read_to_string(&combined_path).expect("read combined");
        expect_that!(combined, contains_substring("out\n"));
        expect_that!(combined, contains_substring("err\n"));
        expect_that!(combined, not(contains_substring("stale")));

        // Different lexical spellings resolving to the same inode must share the file without
        // unlinking stdout.
        let sub_dir = dir.path().join("sub");
        fs::create_dir(&sub_dir).expect("mkdir sub");
        let alias_path = sub_dir.join("../combined.txt");
        let alias_outcome =
            run_simple(&dir, argv, None, &combined_path, &alias_path).expect("aliased stderr");
        expect_that!(alias_outcome, eq(LocalExecOutcome::Exited(0)));
        let combined_alias = fs::read_to_string(&combined_path).expect("read combined alias");
        expect_that!(combined_alias, contains_substring("out\n"));
        expect_that!(combined_alias, contains_substring("err\n"));
    }

    #[gtest]
    fn run_clears_and_applies_env_and_working_dir() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_env");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");

        let argv: &[&[u8]] =
            &[b"/bin/sh", b"-c", b"pwd; echo \"FOO=$FOO\" \"INHERITED=${TEST_TMPDIR:-unset}\""];
        let env: &[(&[u8], &[u8])] = &[(b"FOO", b"bar")];
        let outcome = run_simple(&dir, argv, Some(env), &stdout_path, &stderr_path).expect("run");
        expect_that!(outcome, eq(LocalExecOutcome::Exited(0)));
        let expected_pwd = fs::canonicalize(dir.path()).expect("canonicalize");
        let stdout = fs::read_to_string(&stdout_path).expect("read stdout");
        expect_that!(stdout, contains_substring(expected_pwd.to_string_lossy().as_ref()));
        expect_that!(stdout, contains_substring("FOO=bar INHERITED=unset"));
    }

    #[gtest]
    fn run_relative_executable_in_working_dir() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_rel");
        write_script(&dir.path().join("tool.sh"), "#!/bin/sh\necho rel_ok\n", 0o755);

        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        let outcome =
            run_simple(&dir, &[b"./tool.sh"], Some(&[]), &stdout_path, &stderr_path).expect("run");
        expect_that!(outcome, eq(LocalExecOutcome::Exited(0)));
        expect_that!(fs::read_to_string(&stdout_path).expect("read stdout"), eq("rel_ok\n"));
    }

    #[gtest]
    fn parent_path_worker() {
        if !is_supported() {
            return;
        }
        let Ok(scenario) = std::env::var("LOCAL_EXEC_PATH_SCENARIO") else {
            return;
        };
        let dir = TempTestDir::new("local_exec_path_worker");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");

        match scenario.as_str() {
            "relative_path" => {
                let exec_dir = dir.path().join("exec");
                fs::create_dir_all(&exec_dir).expect("mkdir exec");
                write_script(&exec_dir.join("mytool"), "#!/bin/sh\necho path_ok\n", 0o755);
                let out = run_simple(&dir, &[b"mytool"], Some(&[]), &stdout_path, &stderr_path)
                    .expect("run via relative parent PATH");
                expect_eq!(out, LocalExecOutcome::Exited(0));
                expect_eq!(fs::read_to_string(&stdout_path).expect("read"), "path_ok\n");
            }
            "empty_path" => {
                write_script(&dir.path().join("dottool"), "#!/bin/sh\necho dot_ok\n", 0o755);
                let out = run_simple(&dir, &[b"dottool"], Some(&[]), &stdout_path, &stderr_path)
                    .expect("empty parent PATH should resolve '.' in working_dir");
                expect_eq!(out, LocalExecOutcome::Exited(0));
                expect_eq!(fs::read_to_string(&stdout_path).expect("read"), "dot_ok\n");
            }
            "unset_path" => {
                let out = run_simple(
                    &dir,
                    &[b"sh", b"-c", b"echo unset_ok"],
                    Some(&[]),
                    &stdout_path,
                    &stderr_path,
                )
                .expect("unset parent PATH should fall back to :/bin:/usr/bin");
                expect_eq!(out, LocalExecOutcome::Exited(0));
                expect_eq!(fs::read_to_string(&stdout_path).expect("read"), "unset_ok\n");
            }
            "search_order" => {
                let out = run_simple(&dir, &[b"wtool"], Some(&[]), &stdout_path, &stderr_path)
                    .expect("wtool resolves across missing/non-exec/dir/eloop PATH entries");
                expect_eq!(out, LocalExecOutcome::Exited(0));
                expect_eq!(fs::read_to_string(&stdout_path).expect("read"), "from_abs_path\n");

                let child_only_dir = dir.path().join("child_only");
                fs::create_dir_all(&child_only_dir).expect("mkdir child_only");
                write_script(&child_only_dir.join("childtool"), "#!/bin/sh\necho nope\n", 0o755);
                let child_env: &[(&[u8], &[u8])] =
                    &[(b"PATH", child_only_dir.as_os_str().as_bytes())];
                let err =
                    run_simple(&dir, &[b"childtool"], Some(child_env), &stdout_path, &stderr_path)
                        .expect_err("child-only PATH must be ignored");
                expect_eq!(err.kind(), ErrorKind::NotFound);
            }
            "eacces" => {
                let err = run_simple(&dir, &[b"wtool"], Some(&[]), &stdout_path, &stderr_path)
                    .expect_err("non-exec wtool should fail with EACCES");
                expect_eq!(err.kind(), ErrorKind::PermissionDenied);
            }
            "enoent" => {
                let err = run_simple(&dir, &[b"wtool"], Some(&[]), &stdout_path, &stderr_path)
                    .expect_err("missing wtool should fail with ENOENT");
                expect_eq!(err.kind(), ErrorKind::NotFound);
            }
            other => panic!("unexpected scenario: {other}"),
        }
    }

    #[gtest]
    fn run_resolves_bare_executable_via_path() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_path");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");

        let outcome = run_simple(
            &dir,
            &[b"sh", b"-c", b"echo parent_ok"],
            Some(&[]),
            &stdout_path,
            &stderr_path,
        )
        .expect("sh with empty child env");
        expect_that!(outcome, eq(LocalExecOutcome::Exited(0)));
        expect_that!(fs::read_to_string(&stdout_path).expect("read stdout"), eq("parent_ok\n"));

        let exe = std::env::current_exe().expect("current_exe");
        let run_worker = |scenario: &str, parent_path: Option<&str>| {
            let mut cmd = std::process::Command::new(&exe);
            cmd.env("TESTBRIDGE_TEST_ONLY", "*parent_path_worker*")
                .env("LOCAL_EXEC_PATH_SCENARIO", scenario);
            match parent_path {
                Some(p) => {
                    cmd.env("PATH", p);
                }
                None => {
                    cmd.env_remove("PATH");
                }
            }
            let output = cmd.output().expect("spawn worker test");
            expect_true!(
                output.status.success(),
                "scenario {scenario} failed: stdout={} stderr={}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };

        run_worker("relative_path", Some("exec"));
        run_worker("empty_path", Some(""));
        run_worker("unset_path", None);

        let missing_dir = dir.path().join("missing");
        let not_exec_dir = dir.path().join("not_exec");
        let dir_entry_dir = dir.path().join("dir_entry");
        let eloop_dir = dir.path().join("eloop_dir");
        let exec_dir = dir.path().join("exec");
        fs::create_dir_all(&not_exec_dir).expect("mkdir not_exec");
        fs::create_dir_all(dir_entry_dir.join("wtool")).expect("mkdir dir_entry/wtool");
        fs::create_dir_all(&eloop_dir).expect("mkdir eloop_dir");
        symlink("wtool", eloop_dir.join("wtool")).expect("create ELOOP symlink");
        fs::create_dir_all(&exec_dir).expect("mkdir exec");
        write_script(&not_exec_dir.join("wtool"), "#!/bin/sh\necho bad\n", 0o644);
        write_script(&exec_dir.join("wtool"), "#!/bin/sh\necho from_abs_path\n", 0o755);

        let search_path = format!(
            "{}:{}:{}:{}:{}",
            missing_dir.display(),
            not_exec_dir.display(),
            dir_entry_dir.display(),
            eloop_dir.display(),
            exec_dir.display()
        );
        run_worker("search_order", Some(&search_path));
        run_worker("eacces", Some(&not_exec_dir.to_string_lossy()));
        run_worker("enoent", Some(&missing_dir.to_string_lossy()));
    }

    #[gtest]
    fn run_enoexec_falls_back_to_bin_sh_and_readonly_dir_append() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_enoexec");
        let script = dir.path().join("noshebang.sh");
        write_script(&script, "echo no_shebang:$1:$2\n", 0o755);

        let ro_dir = dir.path().join("ro");
        fs::create_dir_all(&ro_dir).expect("mkdir ro");
        let stdout_path = ro_dir.join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        write_script(&stdout_path, "prefix\n", 0o644);
        fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o555)).expect("chmod ro dir");

        let argv: &[&[u8]] = &[script.as_os_str().as_bytes(), b"first", b"second"];
        let outcome = run_simple(&dir, argv, Some(&[]), &stdout_path, &stderr_path).expect("run");
        fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o755)).expect("restore perms");

        expect_that!(outcome, eq(LocalExecOutcome::Exited(0)));
        expect_that!(
            fs::read_to_string(&stdout_path).expect("read stdout"),
            eq("prefix\nno_shebang:first:second\n")
        );
    }

    #[gtest]
    fn run_validates_env_and_nul_before_touching_redirects() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_validation");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        fs::write(&stdout_path, "untouched\n").expect("write stale");

        // Empty env key is allowed (matches OpenJDK ProcessEnvironment).
        let ok_env: &[(&[u8], &[u8])] = &[(b"", b"empty_ok")];
        let ok = run_simple(
            &dir,
            &[b"/bin/sh", b"-c", b"echo empty_key_ok"],
            Some(ok_env),
            &stdout_path,
            &stderr_path,
        )
        .expect("empty env key allowed");
        expect_that!(ok, eq(LocalExecOutcome::Exited(0)));

        fs::write(&stdout_path, "untouched\n").expect("rewrite stale");
        let bad_env_eq: &[(&[u8], &[u8])] = &[(b"A=B", b"C")];
        let err_eq = run_simple(
            &dir,
            &[b"/bin/sh", b"-c", b"true"],
            Some(bad_env_eq),
            &stdout_path,
            &stderr_path,
        )
        .expect_err("= in env key should fail");
        expect_that!(err_eq.kind(), eq(ErrorKind::InvalidInput));
        expect_that!(fs::read_to_string(&stdout_path).expect("read"), eq("untouched\n"));

        let err_nul = run_simple(&dir, &[b"/bin/echo", b"a\0b"], None, &stdout_path, &stderr_path)
            .expect_err("NUL in argv should fail");
        expect_that!(err_nul.kind(), eq(ErrorKind::InvalidData));
        expect_that!(fs::read_to_string(&stdout_path).expect("read"), eq("untouched\n"));

        let mut slot = CancelSlot::new();
        let err_stderr_nul = run(
            &LocalExecRequest {
                argv: &[b"/bin/true"],
                env: None,
                working_dir: dir.path().as_os_str().as_bytes(),
                stdout_path: stdout_path.as_os_str().as_bytes(),
                stderr_path: b"bad\0err",
                timeout: Duration::ZERO,
            },
            &mut slot,
        )
        .expect_err("NUL in stderr_path should fail before touching stdout");
        expect_that!(err_stderr_nul.kind(), eq(ErrorKind::InvalidData));
        expect_that!(fs::read_to_string(&stdout_path).expect("read"), eq("untouched\n"));
    }

    #[gtest]
    fn run_closes_fds_and_resets_sigquit_and_sigpipe() -> Result<()> {
        if !is_supported() {
            return Ok(());
        }
        let mut fds = [0 as c_int; 2];
        // SAFETY: `fds` is valid writable 2-element stack storage for `pipe`.
        verify_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0)?;
        // SAFETY: Valid pipe FDs created above; each end is uniquely owned by its `File`.
        let (mut read_end, write_end) =
            unsafe { (fs::File::from_raw_fd(fds[0]), fs::File::from_raw_fd(fds[1])) };

        let dir = TempTestDir::new("local_exec_fds_sigs");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        let started_path = dir.path().join("started");

        // SAFETY: `MaybeUninit` pointers are valid aligned writable storage; each output struct is
        // assumed initialized only when the initializing libc call succeeds. `ign_pipe` uses
        // `zeroed()` for a C struct before explicitly setting `sa_sigaction` and `sa_mask`.
        let (old_mask, old_pipe) = unsafe {
            let mut block_quit = MaybeUninit::<libc::sigset_t>::uninit();
            libc::sigemptyset(block_quit.as_mut_ptr());
            let mut block_quit = block_quit.assume_init();
            libc::sigaddset(&mut block_quit, libc::SIGQUIT);

            let mut ign_pipe: libc::sigaction = std::mem::zeroed();
            ign_pipe.sa_sigaction = libc::SIG_IGN;
            libc::sigemptyset(&mut ign_pipe.sa_mask);

            let mut old_mask = MaybeUninit::<libc::sigset_t>::uninit();
            let old_mask =
                (libc::pthread_sigmask(libc::SIG_BLOCK, &block_quit, old_mask.as_mut_ptr()) == 0)
                    .then(|| old_mask.assume_init());
            let mut old_pipe = MaybeUninit::<libc::sigaction>::uninit();
            let old_pipe = (libc::sigaction(libc::SIGPIPE, &ign_pipe, old_pipe.as_mut_ptr()) == 0)
                .then(|| old_pipe.assume_init());
            (old_mask, old_pipe)
        };
        struct SigRestore {
            old_mask: Option<libc::sigset_t>,
            old_pipe: Option<libc::sigaction>,
        }
        impl Drop for SigRestore {
            fn drop(&mut self) {
                // SAFETY: Restores the signal mask and `SIGPIPE` handler captured above.
                unsafe {
                    if let Some(old_mask) = &self.old_mask {
                        let _ = libc::pthread_sigmask(
                            libc::SIG_SETMASK,
                            old_mask,
                            std::ptr::null_mut(),
                        );
                    }
                    if let Some(old_pipe) = &self.old_pipe {
                        let _ = libc::sigaction(libc::SIGPIPE, old_pipe, std::ptr::null_mut());
                    }
                }
            }
        }
        let _restore = SigRestore { old_mask, old_pipe };

        struct CancelOnDrop(CancelToken);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }

        let script = format!("touch \"{}\"; exec sleep 30", started_path.display());
        let mut slot = CancelSlot::new();
        let token = slot.token();
        let finished = AtomicBool::new(false);
        std::thread::scope(|scope| -> Result<()> {
            let cancel_guard = CancelOnDrop(token);
            let handle = scope.spawn(|| {
                let res = run(
                    &LocalExecRequest {
                        argv: &[b"/bin/sh", b"-c", script.as_bytes()],
                        env: None,
                        working_dir: dir.path().as_os_str().as_bytes(),
                        stdout_path: stdout_path.as_os_str().as_bytes(),
                        stderr_path: stderr_path.as_os_str().as_bytes(),
                        timeout: Duration::ZERO,
                    },
                    &mut slot,
                );
                finished.store(true, Ordering::Release);
                res
            });
            let deadline = Instant::now() + Duration::from_secs(10);
            while !started_path.exists()
                && !finished.load(Ordering::Acquire)
                && Instant::now() < deadline
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            verify_eq!(started_path.exists(), true)?;
            drop(write_end);
            let mut buf = [0u8; 8];
            // Returns EOF while `sleep 30` is still running only if child did NOT inherit `write_end`.
            let n = read_end.read(&mut buf).expect("read pipe eof");
            expect_that!(n, eq(0));
            expect_that!(finished.load(Ordering::Acquire), eq(false));
            cancel_guard.0.cancel();
            expect_that!(
                handle.join().expect("join").expect("sleep outcome"),
                eq(LocalExecOutcome::Cancelled)
            );
            Ok(())
        })?;

        let pipe_outcome = run_simple(
            &dir,
            &[b"/bin/sh", b"-c", b"kill -PIPE $$"],
            None,
            &stdout_path,
            &stderr_path,
        )
        .expect("sigpipe run");
        expect_that!(pipe_outcome, eq(LocalExecOutcome::Exited(128 + 13)));

        let mask_outcome = run_simple(
            &dir,
            &[b"/bin/sh", b"-c", b"awk '/^SigBlk:/{print $2}' /proc/self/status"],
            None,
            &stdout_path,
            &stderr_path,
        )
        .expect("sigblk check");
        expect_that!(mask_outcome, eq(LocalExecOutcome::Exited(0)));
        let sigblk_hex = fs::read_to_string(&stdout_path).expect("read sigblk");
        let val = u64::from_str_radix(sigblk_hex.trim(), 16).expect("hex SigBlk");
        expect_that!(val & (1u64 << (libc::SIGQUIT - 1)), eq(0));
        Ok(())
    }

    #[gtest]
    fn run_timeout_terminates_process() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_timeout");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");

        let outcome = run_with_timeout(
            &dir,
            &[b"/bin/sh", b"-c", b"sleep 10"],
            None,
            &stdout_path,
            &stderr_path,
            Duration::from_millis(50),
        )
        .expect("run");
        expect_true!(matches!(outcome, LocalExecOutcome::TimedOut(_)));
    }

    #[gtest]
    fn run_cancel_waits_for_sigterm_handler_to_exit() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_cancel");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        let started_path = dir.path().join("started");
        let done_path = dir.path().join("done");

        let script = format!(
            "trap 'sleep 0.1; echo trapped > \"{}\"; exit 1' TERM; touch \"{}\"; while :; do sleep 0.05; done",
            done_path.display(),
            started_path.display()
        );
        let argv: &[&[u8]] = &[b"/bin/sh", b"-c", script.as_bytes()];
        let mut slot = CancelSlot::new();
        let cancel_handle = slot.token();
        let finished = Arc::new(AtomicBool::new(false));
        let cancel_finished = Arc::clone(&finished);
        let outcome = std::thread::scope(|scope| {
            let cancel_thread = scope.spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(15);
                while !started_path.exists()
                    && !cancel_finished.load(Ordering::Acquire)
                    && Instant::now() < deadline
                {
                    std::thread::sleep(Duration::from_millis(5));
                }
                cancel_handle.cancel();
            });
            let res = run(
                &LocalExecRequest {
                    argv,
                    env: None,
                    working_dir: dir.path().as_os_str().as_bytes(),
                    stdout_path: stdout_path.as_os_str().as_bytes(),
                    stderr_path: stderr_path.as_os_str().as_bytes(),
                    timeout: Duration::ZERO,
                },
                &mut slot,
            );
            finished.store(true, Ordering::Release);
            cancel_thread.join().expect("join cancel thread");
            res.expect("cancel run")
        });
        expect_that!(outcome, eq(LocalExecOutcome::Cancelled));
        expect_that!(done_path.exists(), eq(true));
    }

    #[gtest]
    fn run_working_dir_file_returns_enotdir_and_timeout_overflow_errors() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_wd_file_timeout");
        let file_wd = dir.path().join("not_a_dir");
        fs::write(&file_wd, "file").expect("write file_wd");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");

        for prog in [b"echo".as_slice(), b"/bin/echo".as_slice()] {
            let mut slot = CancelSlot::new();
            let err = run(
                &LocalExecRequest {
                    argv: &[prog],
                    env: None,
                    working_dir: file_wd.as_os_str().as_bytes(),
                    stdout_path: stdout_path.as_os_str().as_bytes(),
                    stderr_path: stderr_path.as_os_str().as_bytes(),
                    timeout: Duration::ZERO,
                },
                &mut slot,
            )
            .expect_err("file working_dir should fail with ENOTDIR");
            expect_that!(err.raw_os_error(), eq(Some(libc::ENOTDIR)));
        }

        let huge_timeout = Duration::from_secs(u64::MAX / 2);
        if Instant::now().checked_add(huge_timeout).is_none() {
            let err = run_with_timeout(
                &dir,
                &[b"/bin/echo", b"hi"],
                None,
                &stdout_path,
                &stderr_path,
                huge_timeout,
            )
            .expect_err("overflowing timeout must fail");
            expect_that!(err.kind(), eq(ErrorKind::InvalidInput));
            expect_that!(err.raw_os_error(), eq(None));
        }

        let bad_stdout = dir.path().join("missing_redirect_dir").join("stdout.txt");
        let redirect_err = run_with_timeout(
            &dir,
            &[b"/bin/true"],
            None,
            &bad_stdout,
            &stderr_path,
            Duration::ZERO,
        )
        .expect_err("missing redirect parent dir must fail");
        expect_that!(
            redirect_err.to_string(),
            contains_substring(bad_stdout.to_string_lossy().as_ref())
        );
    }

    #[gtest]
    fn run_cancel_slot_reuse_after_timeout_and_cancel() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_slot_reuse");
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        let started_path = dir.path().join("started");
        let mut slot = CancelSlot::new();
        let token = slot.token();
        let run_slot = |slot: &mut CancelSlot, argv: &[&[u8]], timeout: Duration| {
            run(
                &LocalExecRequest {
                    argv,
                    env: None,
                    working_dir: dir.path().as_os_str().as_bytes(),
                    stdout_path: stdout_path.as_os_str().as_bytes(),
                    stderr_path: stderr_path.as_os_str().as_bytes(),
                    timeout,
                },
                slot,
            )
            .expect("run")
        };

        // 1. Timeout, then reset and reuse.
        let timed_out =
            run_slot(&mut slot, &[b"/bin/sh", b"-c", b"sleep 10"], Duration::from_millis(50));
        expect_true!(matches!(timed_out, LocalExecOutcome::TimedOut(_)));
        slot.reset();
        expect_that!(
            run_slot(&mut slot, &[b"/bin/echo", b"after-timeout"], Duration::ZERO),
            eq(LocalExecOutcome::Exited(0))
        );
        expect_that!(fs::read_to_string(&stdout_path).expect("read"), eq("after-timeout\n"));

        // 2. Stale watchdog isolation: a prior short-timeout run that finishes before its deadline
        // must not terminate a subsequent run reusing the same `CancelSlot`.
        expect_that!(
            run_slot(&mut slot, &[b"/bin/echo", b"fast"], Duration::from_millis(100)),
            eq(LocalExecOutcome::Exited(0))
        );
        slot.reset();
        expect_that!(
            run_slot(&mut slot, &[b"/bin/sh", b"-c", b"sleep 0.25"], Duration::ZERO),
            eq(LocalExecOutcome::Exited(0))
        );

        // 3. Cancel an active run, then reset and reuse.
        let script = format!("touch \"{}\"; exec sleep 30", started_path.display());
        let finished = AtomicBool::new(false);
        let cancel_outcome = std::thread::scope(|scope| {
            let cancel_thread = scope.spawn(|| {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !started_path.exists()
                    && !finished.load(Ordering::Acquire)
                    && Instant::now() < deadline
                {
                    std::thread::sleep(Duration::from_millis(5));
                }
                token.cancel();
            });
            let res = run_slot(&mut slot, &[b"/bin/sh", b"-c", script.as_bytes()], Duration::ZERO);
            finished.store(true, Ordering::Release);
            cancel_thread.join().expect("join cancel thread");
            res
        });
        expect_that!(cancel_outcome, eq(LocalExecOutcome::Cancelled));
        slot.reset();
        expect_that!(
            run_slot(&mut slot, &[b"/bin/echo", b"after-cancel"], Duration::ZERO),
            eq(LocalExecOutcome::Exited(0))
        );
        expect_that!(fs::read_to_string(&stdout_path).expect("read"), eq("after-cancel\n"));
    }

    #[gtest]
    fn run_preserves_non_utf8_bytes_in_argv_env_and_paths() {
        if !is_supported() {
            return;
        }
        let dir = TempTestDir::new("local_exec_non_utf8");
        let raw_arg = b"arg_\xff_end";
        let raw_val = b"val_\xfe_end";
        let env: &[(&[u8], &[u8])] = &[(b"RAW_VAR", raw_val)];
        let stdout_path = dir.path().join("stdout.txt");
        let stderr_path = dir.path().join("stderr.txt");
        let outcome = run_simple(
            &dir,
            &[b"/bin/sh", b"-c", b"printf '%s|%s' \"$1\" \"$RAW_VAR\"", b"_", raw_arg],
            Some(env),
            &stdout_path,
            &stderr_path,
        )
        .expect("run non-utf8 argv/env");
        expect_that!(outcome, eq(LocalExecOutcome::Exited(0)));
        expect_that!(
            fs::read(&stdout_path).expect("read stdout"),
            eq(b"arg_\xff_end|val_\xfe_end".as_slice())
        );

        let raw_dir = dir.path().join(OsStr::from_bytes(b"wd_\xff"));
        fs::create_dir(&raw_dir).expect("create non-utf8 dir");
        let raw_out = raw_dir.join(OsStr::from_bytes(b"out_\xfe"));
        let raw_err = raw_dir.join(OsStr::from_bytes(b"err_\xfd"));
        let mut slot = CancelSlot::new();
        let path_outcome = run(
            &LocalExecRequest {
                argv: &[
                    b"/bin/sh",
                    b"-c",
                    b"printf '%s' \"$1\"; printf '%s' \"$RAW_VAR\" >&2",
                    b"_",
                    raw_arg,
                ],
                env: Some(env),
                working_dir: raw_dir.as_os_str().as_bytes(),
                stdout_path: raw_out.as_os_str().as_bytes(),
                stderr_path: raw_err.as_os_str().as_bytes(),
                timeout: Duration::ZERO,
            },
            &mut slot,
        )
        .expect("run non-utf8 paths");
        expect_that!(path_outcome, eq(LocalExecOutcome::Exited(0)));
        expect_that!(fs::read(&raw_out).expect("read raw stdout"), eq(raw_arg.as_slice()));
        expect_that!(fs::read(&raw_err).expect("read raw stderr"), eq(raw_val.as_slice()));
    }

    #[cfg(target_pointer_width = "64")]
    #[gtest]
    fn linked_object_sets_bind_now() {
        if !is_supported() {
            return;
        }
        const DT_NULL: i64 = 0;
        const DT_BIND_NOW: i64 = 24;
        const DT_FLAGS: i64 = 30;
        const DF_BIND_NOW: u64 = 0x8;
        const DT_FLAGS_1: i64 = 0x6fff_fffb;
        const DF_1_NOW: u64 = 0x1;

        #[repr(C)]
        struct Elf64Dyn {
            d_tag: i64,
            d_val: u64,
        }

        struct Search {
            target_addr: u64,
            found_object: bool,
            has_dynamic: bool,
            bind_now: bool,
        }

        unsafe extern "C" fn visit(
            info: *mut libc::dl_phdr_info,
            _size: libc::size_t,
            data: *mut std::ffi::c_void,
        ) -> c_int {
            // SAFETY: `dl_iterate_phdr` passes a valid non-null `dl_phdr_info` for each loaded ELF
            // object and our exclusive `Search` pointer `data` for this synchronous callback.
            let (info, search) = unsafe { (&*info, &mut *data.cast::<Search>()) };
            if info.dlpi_phdr.is_null() {
                return 0;
            }
            // SAFETY: `dlpi_phdr` is non-null and points to `dlpi_phnum` contiguous `Elf64_Phdr`
            // entries describing the loaded ELF object.
            let phdrs =
                unsafe { std::slice::from_raw_parts(info.dlpi_phdr, usize::from(info.dlpi_phnum)) };
            let contains_target = phdrs.iter().any(|phdr| {
                if phdr.p_type != libc::PT_LOAD {
                    return false;
                }
                let start = info.dlpi_addr.wrapping_add(phdr.p_vaddr);
                let end = start.wrapping_add(phdr.p_memsz);
                search.target_addr >= start && search.target_addr < end
            });
            if !contains_target {
                return 0;
            }
            search.found_object = true;
            if let Some(dyn_phdr) = phdrs.iter().find(|phdr| phdr.p_type == libc::PT_DYNAMIC) {
                search.has_dynamic = true;
                let mut dyn_ptr = info.dlpi_addr.wrapping_add(dyn_phdr.p_vaddr) as *const Elf64Dyn;
                loop {
                    // SAFETY: The `PT_DYNAMIC` segment of a loaded ELF64 object is a `DT_NULL`-
                    // terminated array of aligned `Elf64_Dyn` entries mapped at
                    // `dlpi_addr + p_vaddr`.
                    let entry = unsafe { &*dyn_ptr };
                    if entry.d_tag == DT_NULL {
                        break;
                    }
                    if entry.d_tag == DT_BIND_NOW
                        || (entry.d_tag == DT_FLAGS && (entry.d_val & DF_BIND_NOW) != 0)
                        || (entry.d_tag == DT_FLAGS_1 && (entry.d_val & DF_1_NOW) != 0)
                    {
                        search.bind_now = true;
                    }
                    // SAFETY: `entry.d_tag != DT_NULL`, so another `Elf64_Dyn` entry follows inside
                    // the `PT_DYNAMIC` segment.
                    dyn_ptr = unsafe { dyn_ptr.add(1) };
                }
            }
            1
        }

        let mut search = Search {
            target_addr: is_supported as *const () as usize as u64,
            found_object: false,
            has_dynamic: false,
            bind_now: false,
        };
        // SAFETY: `visit` reads only the `dl_phdr_info` passed by `dl_iterate_phdr` and mutates
        // `search` exclusively while `dl_iterate_phdr` executes synchronously on this thread.
        unsafe {
            libc::dl_iterate_phdr(Some(visit), (&raw mut search).cast());
        }
        expect_that!(search.found_object, eq(true));
        if search.has_dynamic {
            expect_that!(search.bind_now, eq(true));
        }
    }
}

#[gtest]
fn run_returns_unsupported_on_unsupported_targets() {
    if local_exec::is_supported() {
        return;
    }
    let dir = TempTestDir::new("local_exec_unsupported");
    let stdout_path = dir.path().join("stdout.txt");
    let stderr_path = dir.path().join("stderr.txt");
    let err =
        run_with_timeout(&dir, &[b"/bin/true"], None, &stdout_path, &stderr_path, Duration::ZERO)
            .expect_err("unsupported platform must fail");
    expect_that!(err.kind(), eq(io::ErrorKind::Unsupported));
}
