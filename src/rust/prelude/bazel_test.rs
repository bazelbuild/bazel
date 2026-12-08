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

use googletest::{expect_eq, gtest};

mod direct_import {
    bazel::import! {
        "//src/rust/prelude:test_dep";
    }

    pub fn value() -> i32 {
        test_dep::sentinel()
    }
}

mod hyphen_default_import {
    bazel::import! {
        "//src/rust/prelude:test-hyphen-dep";
    }

    pub fn value() -> i32 {
        test_hyphen_dep::sentinel()
    }
}

mod raw_and_escaped_literals {
    bazel::import! {
        r#"//src/rust/prelude:test_dep"#;
        "\x2f\x2fsrc/rust/prelude:test-hyphen-dep";
    }

    pub fn values() -> (i32, i32) {
        (test_dep::sentinel(), test_hyphen_dep::sentinel())
    }
}

mod empty_block {
    bazel::import! {}
}

#[gtest]
fn macro_imports_direct_and_hyphenated_crates() {
    expect_eq!(direct_import::value(), 42);
    expect_eq!(hyphen_default_import::value(), 42);
    expect_eq!(raw_and_escaped_literals::values(), (42, 42));
}
