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

//! Parsing for Bazel/Blaze rc files (`.bazelrc` / `.blazerc`).
//!
//! File contents, paths, and options are handled as raw bytes (`&[u8]` /
//! `Vec<u8>`) rather than `String` so arbitrary non-UTF-8 OS paths and option
//! values are preserved verbatim, and rather than `Path` / `OsStr` so the
//! parser stays platform-independent across Unix, Windows, and virtual
//! filesystems (since `OsStr::from_bytes` is Unix-only).

use std::borrow::Cow;
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::mem;

/// A single option parsed from an rc file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RcOption {
    /// The raw option token bytes.
    pub option: Vec<u8>,
    /// Index into [`RcFile::canonical_source_paths`] identifying the file this
    /// option came from.
    pub source_index: usize,
}

/// Error returned when parsing an rc file fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// Failed to read the rc file.
    UnreadableFile(String),
}

impl ParseError {
    /// Returns the human-readable error message.
    pub fn message(&self) -> &str {
        match self {
            Self::UnreadableFile(msg) => msg,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl Error for ParseError {}

/// Context hooks required while reading rc files.
pub trait RcFileContext {
    /// Reads the raw bytes of `filename`, returning an error description on
    /// failure.
    fn read_file(&mut self, filename: &[u8]) -> Result<Vec<u8>, String>;

    /// Canonicalizes `filename` for source provenance reporting.
    fn canonicalize_path(&mut self, filename: &[u8]) -> Vec<u8>;

    /// Emits an informational diagnostic log message.
    fn log_info(&mut self, _message: &str) {}
}

/// A parsed rc file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RcFile {
    canonical_source_paths: Vec<Vec<u8>>,
    options: HashMap<Vec<u8>, Vec<RcOption>>,
}

impl RcFile {
    /// Parses a single rc file at `filename`.
    pub fn parse(filename: &[u8], context: &mut impl RcFileContext) -> Result<Self, ParseError> {
        let mut rc_file = Self::default();
        rc_file.parse_file(filename, context)?;
        Ok(rc_file)
    }

    /// Returns all canonical rc source paths included in this file (including
    /// itself), in order of encounter.
    pub fn canonical_source_paths(&self) -> &[Vec<u8>] {
        &self.canonical_source_paths
    }

    /// Returns the map from command (e.g. `b"build"`, `b"common:foo"`) to its
    /// parsed options in order of appearance.
    pub fn options(&self) -> &HashMap<Vec<u8>, Vec<RcOption>> {
        &self.options
    }

    fn parse_file(
        &mut self,
        filename: &[u8],
        context: &mut impl RcFileContext,
    ) -> Result<(), ParseError> {
        // Log before reading so `--client_debug` output records every attempted
        // file, even if parsing fails.
        let filename_display = String::from_utf8_lossy(filename);
        context.log_info(&format!("Parsing the RcFile {filename_display}"));

        let contents = context.read_file(filename).map_err(|error_msg| {
            ParseError::UnreadableFile(format!(
                "Unexpected error reading config file '{filename_display}': {error_msg}"
            ))
        })?;
        let canonical_filename = context.canonicalize_path(filename);

        let rcfile_index = self.canonical_source_paths.len();
        self.canonical_source_paths.push(canonical_filename);

        for raw_line in logical_lines(&contents) {
            let line = raw_line.trim_ascii();
            if line.is_empty() {
                continue;
            }

            let words = tokenize_line(line);
            match words.as_slice() {
                [cmd] if cmd.contains(&b':') => {
                    // Preserve empty config declarations so the server can tell
                    // they exist.
                    self.options
                        .entry(cmd.clone())
                        .or_default()
                        .push(RcOption { option: Vec::new(), source_index: rcfile_index });
                }
                [cmd, opts @ ..] if !opts.is_empty() => {
                    let entry = self.options.entry(cmd.clone()).or_default();
                    entry.extend(
                        opts.iter().map(|opt| RcOption {
                            option: opt.clone(),
                            source_index: rcfile_index,
                        }),
                    );
                }
                _ => {}
            }
        }

        Ok(())
    }
}

/// Yields logical rc-file lines, joining physical lines that end with `\`.
fn logical_lines(contents: &[u8]) -> impl Iterator<Item = Cow<'_, [u8]>> {
    let mut lines =
        contents.split(|&b| b == b'\n').map(|line| line.strip_suffix(b"\r").unwrap_or(line));
    std::iter::from_fn(move || {
        let first = lines.next()?;
        let Some(prefix) = first.strip_suffix(b"\\") else {
            return Some(Cow::Borrowed(first));
        };
        let Some(mut next) = lines.next() else {
            return Some(Cow::Borrowed(first));
        };
        let mut joined = prefix.to_vec();
        while let Some(next_prefix) = next.strip_suffix(b"\\") {
            let Some(following) = lines.next() else {
                break;
            };
            joined.extend_from_slice(next_prefix);
            next = following;
        }
        joined.extend_from_slice(next);
        Some(Cow::Owned(joined))
    })
}

/// Splits a single logical rc-file line on ASCII whitespace into tokens.
///
/// Supports single and double quotes, `\` escaping the next byte verbatim, and
/// `#` starting a comment outside quotes. Dangling escapes, unclosed quotes,
/// and empty tokens are ignored.
fn tokenize_line(line: &[u8]) -> Vec<Vec<u8>> {
    let mut words = Vec::new();
    let mut current = Vec::new();
    let mut quote = None;
    let mut bytes = line.iter().copied();

    while let Some(b) = bytes.next() {
        if b == b'\\' {
            if let Some(escaped) = bytes.next() {
                current.push(escaped);
            }
        } else if let Some(q) = quote {
            if b == q {
                quote = None;
            } else {
                current.push(b);
            }
        } else if b == b'#' {
            break;
        } else if b == b'\'' || b == b'"' {
            quote = Some(b);
        } else if b.is_ascii_whitespace() {
            if !current.is_empty() {
                words.push(mem::take(&mut current));
            }
        } else {
            current.push(b);
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}
