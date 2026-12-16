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

use std::collections::HashMap;

use googletest::matchers::{
    contains_substring, elements_are, eq, err, is_empty, pat, unordered_elements_are,
};
use googletest::{expect_that, gtest, Result};
use rc_file::{ParseError, RcFile, RcFileContext, RcOption};

#[derive(Default)]
struct FakeContext {
    files: HashMap<Vec<u8>, Vec<u8>>,
    canonical_overrides: HashMap<Vec<u8>, Vec<u8>>,
    logs: Vec<String>,
}

impl FakeContext {
    fn with_file(mut self, path: impl AsRef<[u8]>, contents: impl AsRef<[u8]>) -> Self {
        self.files.insert(path.as_ref().to_vec(), contents.as_ref().to_vec());
        self
    }

    fn with_canonical(mut self, path: impl AsRef<[u8]>, canonical: impl AsRef<[u8]>) -> Self {
        self.canonical_overrides.insert(path.as_ref().to_vec(), canonical.as_ref().to_vec());
        self
    }
}

impl RcFileContext for FakeContext {
    fn read_file(&mut self, filename: &[u8]) -> std::result::Result<Vec<u8>, String> {
        self.files.get(filename).cloned().ok_or_else(|| "No such file or directory".to_owned())
    }

    fn canonicalize_path(&mut self, filename: &[u8]) -> Vec<u8> {
        self.canonical_overrides.get(filename).cloned().unwrap_or_else(|| filename.to_vec())
    }

    fn log_info(&mut self, message: &str) {
        self.logs.push(message.to_owned());
    }
}

fn startup_options(rc: &RcFile) -> Vec<&[u8]> {
    rc.options()
        .get(b"startup".as_slice())
        .map(|opts| opts.iter().map(|o| o.option.as_slice()).collect())
        .unwrap_or_default()
}

#[gtest]
fn parse_ignores_empty_whitespace_and_comments() -> Result<()> {
    let mut context = FakeContext::default()
        .with_file("a.rc", "\n   \t\x0c\r\n# startup foo\nstartup # bar\nstartup\n");

    let rc = RcFile::parse(b"a.rc", &mut context)?;

    expect_that!(rc.canonical_source_paths(), elements_are![eq(b"a.rc")]);
    expect_that!(rc.options(), is_empty());
    Ok(())
}

#[gtest]
fn parse_logs_parsed_file() -> Result<()> {
    let mut context = FakeContext::default().with_file("a.rc", "");

    RcFile::parse(b"a.rc", &mut context)?;

    expect_that!(context.logs, elements_are![eq("Parsing the RcFile a.rc")]);
    Ok(())
}

#[gtest]
fn parse_records_canonical_source_path() -> Result<()> {
    let mut context = FakeContext::default()
        .with_file("a.rc", "startup --a\n")
        .with_canonical("a.rc", "/canonical/a.rc");

    let rc = RcFile::parse(b"a.rc", &mut context)?;

    expect_that!(rc.canonical_source_paths(), elements_are![eq(b"/canonical/a.rc")]);
    expect_that!(
        rc.options()[b"startup".as_slice()],
        elements_are![eq(&RcOption { option: b"--a".to_vec(), source_index: 0 })]
    );
    Ok(())
}

#[gtest]
fn parse_preserves_empty_config_declarations() -> Result<()> {
    let mut context = FakeContext::default().with_file("a.rc", "common:foo\nbuild:bar # comment\n");

    let rc = RcFile::parse(b"a.rc", &mut context)?;

    expect_that!(
        rc.options(),
        unordered_elements_are![
            (
                eq(b"common:foo"),
                elements_are![eq(&RcOption { option: Vec::new(), source_index: 0 })]
            ),
            (
                eq(b"build:bar"),
                elements_are![eq(&RcOption { option: Vec::new(), source_index: 0 })]
            ),
        ]
    );
    Ok(())
}

#[gtest]
fn parse_tokenizes_quotes_escapes_comments_and_continuations() -> Result<()> {
    let mut context = FakeContext::default().with_file(
        "opts.rc",
        "startup \"foo bar\" --opt=\"a b\" 'c \"d\"' \"a#b\" 'c#d'\n\
         startup \\#lit \\\"q\\\" inline#comment ignored\n\
         startup \"unclosed\n\
         startup \\\n\
         continued_lf\n\
         startup \\\r\n\
         continued_crlf\n\
         startup foo \\ bar\n\
         startup baz \\ # comment\n\
         next_cmd arg1\n\
         startup trail \\ \n\
         startup a\\\\\r\n\n\
         build b\n\
         startup dangling\\",
    );

    let rc = RcFile::parse(b"opts.rc", &mut context)?;

    expect_that!(
        startup_options(&rc),
        elements_are![
            eq(&b"foo bar".as_slice()),
            eq(&b"--opt=a b".as_slice()),
            eq(&b"c \"d\"".as_slice()),
            eq(&b"a#b".as_slice()),
            eq(&b"c#d".as_slice()),
            eq(&b"#lit".as_slice()),
            eq(&b"\"q\"".as_slice()),
            eq(&b"inline".as_slice()),
            eq(&b"unclosed".as_slice()),
            eq(&b"continued_lf".as_slice()),
            eq(&b"continued_crlf".as_slice()),
            eq(&b"foo".as_slice()),
            eq(&b" bar".as_slice()),
            eq(&b"baz".as_slice()),
            eq(&b" ".as_slice()),
            eq(&b"trail".as_slice()),
            eq(&b"a".as_slice()),
            eq(&b"dangling".as_slice()),
        ]
    );
    expect_that!(
        rc.options()[b"next_cmd".as_slice()]
            .iter()
            .map(|o| o.option.as_slice())
            .collect::<Vec<_>>(),
        elements_are![eq(&b"arg1".as_slice())]
    );
    expect_that!(
        rc.options()[b"build".as_slice()].iter().map(|o| o.option.as_slice()).collect::<Vec<_>>(),
        elements_are![eq(&b"b".as_slice())]
    );
    Ok(())
}

#[gtest]
fn parse_preserves_non_utf8_bytes_verbatim() -> Result<()> {
    let mut context = FakeContext::default()
        .with_file(b"/ws/caf\xe9.rc", b"startup --opt=\xff\xfe # \x80comment\n")
        .with_canonical(b"/ws/caf\xe9.rc", b"/canonical/caf\xe9.rc");

    let rc = RcFile::parse(b"/ws/caf\xe9.rc", &mut context)?;

    expect_that!(rc.canonical_source_paths(), elements_are![eq(b"/canonical/caf\xe9.rc")]);
    expect_that!(startup_options(&rc), elements_are![eq(&b"--opt=\xff\xfe".as_slice())]);
    Ok(())
}

#[gtest]
fn parse_missing_root_file_returns_unreadable_file() {
    let mut context = FakeContext::default();

    expect_that!(
        RcFile::parse(b"missing_root.rc", &mut context),
        err(pat!(ParseError::UnreadableFile(contains_substring("missing_root.rc"))))
    );
}
