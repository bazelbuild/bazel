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

use googletest::matchers::none;
use googletest::{expect_eq, expect_false, expect_that, expect_true, gtest, OrFail, Result};
use semver::SemVer;

#[gtest]
fn comparison_operators_match_semver_precedence() -> Result<()> {
    // Ordered by ascending SemVer 2.0.0 precedence.
    let versions = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "1.2.0",
        "1.2.3-456",
        "1.2.3-456.789",
        "1.2.3-456-789",
        "1.2.3-456a",
        "1.2.3-pre",
        "1.2.3-pre.1",
        "1.2.3-zzz",
        "1.2.3",
    ];

    let parsed: Vec<SemVer> =
        versions.iter().map(|v| SemVer::parse(v).or_fail()).collect::<Result<_>>()?;

    for (i, iv) in parsed.iter().enumerate() {
        for (j, jv) in parsed.iter().enumerate() {
            let ctx = format!("comparing '{}' with '{}'", versions[i], versions[j]);
            if i == j {
                expect_true!(iv == jv, "{ctx}");
                expect_false!(iv != jv, "{ctx}");
                expect_true!(iv <= jv, "{ctx}");
                expect_true!(iv >= jv, "{ctx}");
            } else if i < j {
                expect_true!(iv < jv, "{ctx}");
                expect_true!(iv <= jv, "{ctx}");
                expect_false!(iv >= jv, "{ctx}");
                expect_false!(iv == jv, "{ctx}");
            } else {
                expect_true!(iv > jv, "{ctx}");
                expect_true!(iv >= jv, "{ctx}");
                expect_false!(iv <= jv, "{ctx}");
                expect_false!(iv == jv, "{ctx}");
            }
        }
    }
    Ok(())
}

#[gtest]
fn next_major_version_increments_major_and_clears_minor_patch_prerelease() -> Result<()> {
    expect_eq!(
        SemVer::parse("0.0.0").or_fail()?.next_major_version(),
        Some(SemVer::parse("1.0.0").or_fail()?)
    );
    expect_eq!(
        SemVer::parse("8.0.0").or_fail()?.next_major_version(),
        Some(SemVer::parse("9.0.0").or_fail()?)
    );
    expect_eq!(
        SemVer::parse("8.2.4").or_fail()?.next_major_version(),
        Some(SemVer::parse("9.0.0").or_fail()?)
    );
    expect_eq!(
        SemVer::parse("8.2.4-beta+build.1").or_fail()?.next_major_version(),
        Some(SemVer::parse("9.0.0").or_fail()?)
    );
    expect_eq!(
        SemVer::parse("1.4294967295.0").or_fail()?.next_major_version(),
        Some(SemVer::parse("2.0.0").or_fail()?)
    );
    expect_that!(SemVer::parse("4294967295.0.0").or_fail()?.next_major_version(), none());
    Ok(())
}

#[gtest]
fn next_minor_version_increments_minor_and_clears_patch_prerelease() -> Result<()> {
    expect_eq!(
        SemVer::parse("0.0.0").or_fail()?.next_minor_version(),
        Some(SemVer::parse("0.1.0").or_fail()?)
    );
    expect_eq!(
        SemVer::parse("8.0.0").or_fail()?.next_minor_version(),
        Some(SemVer::parse("8.1.0").or_fail()?)
    );
    expect_eq!(
        SemVer::parse("8.2.4").or_fail()?.next_minor_version(),
        Some(SemVer::parse("8.3.0").or_fail()?)
    );
    expect_eq!(
        SemVer::parse("8.2.4-beta+build.1").or_fail()?.next_minor_version(),
        Some(SemVer::parse("8.3.0").or_fail()?)
    );
    expect_that!(SemVer::parse("1.4294967295.0").or_fail()?.next_minor_version(), none());
    Ok(())
}

#[gtest]
fn build_metadata_is_validated_and_ignored_in_comparison() -> Result<()> {
    let a = SemVer::parse("1.0.0+001").or_fail()?;
    let b = SemVer::parse("1.0.0+20130313144700").or_fail()?;
    let c = SemVer::parse("1.0.0+exp.sha.5114f85").or_fail()?;
    let d = SemVer::parse("1.0.0+build-1").or_fail()?;
    expect_eq!(a, b);
    expect_eq!(b, c);
    expect_eq!(c, d);

    let pre_a = SemVer::parse("1.0.0-alpha+001").or_fail()?;
    let pre_b = SemVer::parse("1.0.0-alpha+002").or_fail()?;
    expect_eq!(pre_a, pre_b);
    Ok(())
}

#[gtest]
fn prerelease_edge_cases() -> Result<()> {
    // Leading zeros are permitted in alphanumeric prerelease identifiers.
    let zero_alpha = SemVer::parse("1.0.0-01a").or_fail()?;
    let numeric = SemVer::parse("1.0.0-1").or_fail()?;
    expect_true!(numeric < zero_alpha);

    // Arbitrarily large numeric prerelease identifiers compare numerically.
    let small = SemVer::parse("1.0.0-9999999999999999999999").or_fail()?;
    let large = SemVer::parse("1.0.0-10000000000000000000000").or_fail()?;
    expect_true!(small < large);
    Ok(())
}

#[gtest]
fn parse_rejects_invalid_versions() {
    let invalid = [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        " 1.2.3",
        "1.2.3 ",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "+1.2.3",
        "-1.2.3",
        "1.2.3-",
        "1.2.3-.",
        "1.2.3-a..b",
        "1.2.3-01",
        "1.2.3-alpha.01",
        "1.2.3-alpha_1",
        "1.2.3+",
        "1.2.3+.",
        "1.2.3+a..b",
        "1.2.3+a+b",
        "1.2.3+build_1",
        "1.2.3-+build",
        "4294967296.0.0",
    ];

    for v in invalid {
        expect_that!(SemVer::parse(v), none(), "expected '{v}' to fail parsing");
    }
}
