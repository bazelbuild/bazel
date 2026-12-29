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

package com.google.devtools.build.lib.bazel.bzlmod;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.skyframe.serialization.DynamicCodec;
import com.google.devtools.build.lib.skyframe.serialization.ImmutableDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping;
import com.google.devtools.common.options.OptionsParsingException;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ModuleMatcher}. */
@RunWith(JUnit4.class)
public final class ModuleMatcherTest {

  @Test
  public void emptyAndAll() throws Exception {
    assertThat(ModuleMatcher.parse("")).isSameInstanceAs(ModuleMatcher.NONE);
    assertThat(ModuleMatcher.NONE.matchesNone()).isTrue();
    assertThat(ModuleMatcher.NONE.matchesAll()).isFalse();
    assertThat(ModuleMatcher.NONE.matches("", "root", "1.0", null)).isFalse();
    assertThat(ModuleMatcher.NONE.matches("foo+", "foo", "1.0", null)).isFalse();

    assertThat(ModuleMatcher.parse("*")).isSameInstanceAs(ModuleMatcher.ALL);
    assertThat(ModuleMatcher.ALL.matchesAll()).isTrue();
    assertThat(ModuleMatcher.ALL.matchesNone()).isFalse();
    assertThat(ModuleMatcher.ALL.matches("", "root", "1.0", null)).isTrue();
    assertThat(ModuleMatcher.ALL.matches("foo+", "foo", "1.0", null)).isTrue();
    assertThat(ModuleMatcher.ALL.matches("orphan+", "", "", null)).isTrue();
  }

  @Test
  public void rootSelector_matchesOnlyMainRepo() throws Exception {
    for (String input : new String[] {"<root>", "<ROOT>", "<Root>"}) {
      ModuleMatcher matcher = ModuleMatcher.parse(input);
      assertWithMessage(input).that(matcher).isSameInstanceAs(ModuleMatcher.ROOT);
      assertWithMessage(input).that(matcher.matches("", "my_root", "1.0", null)).isTrue();
      assertWithMessage(input).that(matcher.matches("", "", "", null)).isTrue();
      // Extension-generated repo hosted by the root module is NOT the main repo.
      assertWithMessage(input)
          .that(matcher.matches("+my_ext+archive", "my_root", "1.0", null))
          .isFalse();
      assertWithMessage(input).that(matcher.matches("foo+", "foo", "1.0", null)).isFalse();
      assertWithMessage(input).that(matcher.toString()).isEqualTo("<root>");
    }
  }

  @Test
  public void moduleNameSelector_matchesAllVersionsAndExtensionRepos() throws Exception {
    ModuleMatcher matcher = ModuleMatcher.parse("rules_cc");
    assertThat(matcher.matches("rules_cc+", "rules_cc", "0.1.0", null)).isTrue();
    assertThat(matcher.matches("rules_cc+0.2.0", "rules_cc", "0.2.0", null)).isTrue();
    assertThat(matcher.matches("rules_cc+", "rules_cc", "", null)).isTrue();
    assertThat(matcher.matches("rules_cc++ext+repo", "rules_cc", "0.1.0", null)).isTrue();
    assertThat(matcher.matches("rules_java+", "rules_java", "0.1.0", null)).isFalse();
    assertThat(matcher.matches("orphan+", "", "", null)).isFalse();
  }

  @Test
  public void moduleVersionSelector_normalizesBuildMetadataAndEmptyVersion() throws Exception {
    ModuleMatcher versioned = ModuleMatcher.parse("foo@1.2.3+build.42");
    assertThat(versioned.toString()).isEqualTo("foo@1.2.3");
    assertThat(versioned.matches("foo+1.2.3", "foo", "1.2.3", null)).isTrue();
    assertThat(versioned.matches("foo+1.2.3+ext+repo", "foo", "1.2.3", null)).isTrue();
    assertThat(versioned.matches("foo+1.2.4", "foo", "1.2.4", null)).isFalse();
    assertThat(versioned.matches("foo+", "foo", "", null)).isFalse();
    assertThat(versioned.matches("bar+1.2.3", "bar", "1.2.3", null)).isFalse();

    ModuleMatcher prerelease = ModuleMatcher.parse("foo@1.0-alpha.1+meta");
    assertThat(prerelease.toString()).isEqualTo("foo@1.0-alpha.1");
    assertThat(prerelease.matches("foo+1.0-alpha.1", "foo", "1.0-alpha.1", null)).isTrue();
    assertThat(prerelease.matches("foo+1.0", "foo", "1.0", null)).isFalse();

    ModuleMatcher emptyVersion = ModuleMatcher.parse("foo@_");
    assertThat(emptyVersion.toString()).isEqualTo("foo@_");
    assertThat(emptyVersion.matches("foo+", "foo", "", null)).isTrue();
    assertThat(emptyVersion.matches("foo+1.0", "foo", "1.0", null)).isFalse();
  }

  @Test
  public void apparentRepoSelector() throws Exception {
    ModuleMatcher matcher = ModuleMatcher.parse("@my_alias");
    ImmutableMap<String, String> mapping = ImmutableMap.of("my_alias", "foo+1.0", "self", "");

    assertThat(matcher.matches("foo+1.0", "foo", "1.0", mapping::get)).isTrue();
    assertThat(matcher.matches("foo+2.0", "foo", "2.0", mapping::get)).isFalse();
    assertThat(matcher.matches("my_alias", "my_alias", "1.0", mapping::get)).isFalse();

    // Missing apparent name returns false without throwing.
    ModuleMatcher missing = ModuleMatcher.parse("@unknown");
    assertThat(missing.matches("unknown", "unknown", "", mapping::get)).isFalse();

    // Apparent name mapped to main repo ("").
    assertThat(ModuleMatcher.parse("@self").matches("", "root", "", mapping::get)).isTrue();

    // Null mapping rejected when @apparent selector is evaluated.
    assertThrows(NullPointerException.class, () -> matcher.matches("foo+1.0", "foo", "1.0", null));
  }

  @Test
  public void canonicalRepoSelector() throws Exception {
    ModuleMatcher matcher = ModuleMatcher.parse("@@foo+1.0+ext+repo,@@_builtins,@@");
    assertThat(matcher.matches("foo+1.0+ext+repo", "foo", "1.0", null)).isTrue();
    assertThat(matcher.matches("_builtins", "_builtins", "", null)).isTrue();
    assertThat(matcher.matches("", "root", "", null)).isTrue();
    assertThat(matcher.matches("foo+1.0", "foo", "1.0", null)).isFalse();
  }

  @Test
  public void orderingAndExclusions_lastMatchWins() throws Exception {
    ModuleMatcher excludeOne = ModuleMatcher.parse("*,-foo");
    assertThat(excludeOne.matches("bar+", "bar", "1.0", null)).isTrue();
    assertThat(excludeOne.matches("foo+", "foo", "1.0", null)).isFalse();
    assertThat(excludeOne.matches("foo++ext+r", "foo", "1.0", null)).isFalse();

    ModuleMatcher reincludeVersion = ModuleMatcher.parse("*,-foo,foo@1.0");
    assertThat(reincludeVersion.matches("bar+", "bar", "1.0", null)).isTrue();
    assertThat(reincludeVersion.matches("foo+1.0", "foo", "1.0", null)).isTrue();
    assertThat(reincludeVersion.matches("foo+2.0", "foo", "2.0", null)).isFalse();

    ModuleMatcher excludeVersion = ModuleMatcher.parse("foo,-foo@1.0");
    assertThat(excludeVersion.matches("foo+1.0", "foo", "1.0", null)).isFalse();
    assertThat(excludeVersion.matches("foo+2.0", "foo", "2.0", null)).isTrue();
    assertThat(excludeVersion.matches("bar+1.0", "bar", "1.0", null)).isFalse();

    ModuleMatcher excludeExtRepo = ModuleMatcher.parse("foo,-@@foo+1.0+ext+bad");
    assertThat(excludeExtRepo.matches("foo+1.0", "foo", "1.0", null)).isTrue();
    assertThat(excludeExtRepo.matches("foo+1.0+ext+good", "foo", "1.0", null)).isTrue();
    assertThat(excludeExtRepo.matches("foo+1.0+ext+bad", "foo", "1.0", null)).isFalse();

    ModuleMatcher onlyExclusion = ModuleMatcher.parse("-foo");
    assertThat(onlyExclusion.matches("foo+", "foo", "1.0", null)).isFalse();
    assertThat(onlyExclusion.matches("bar+", "bar", "1.0", null)).isFalse();

    ModuleMatcher resetThenInclude = ModuleMatcher.parse("*,-*,foo");
    assertThat(resetThenInclude.matches("foo+", "foo", "1.0", null)).isTrue();
    assertThat(resetThenInclude.matches("bar+", "bar", "1.0", null)).isFalse();
  }

  @Test
  public void predicates_matchesAllAndMatchesNone() throws Exception {
    assertThat(ModuleMatcher.parse("").matchesNone()).isTrue();
    assertThat(ModuleMatcher.parse("-foo").matchesNone()).isTrue();
    assertThat(ModuleMatcher.parse("*,-*").matchesNone()).isTrue();
    assertThat(ModuleMatcher.parse("foo,-*,-bar").matchesNone()).isTrue();
    assertThat(ModuleMatcher.parse("-*,foo").matchesNone()).isFalse();
    assertThat(ModuleMatcher.parse("*").matchesNone()).isFalse();

    assertThat(ModuleMatcher.parse("*").matchesAll()).isTrue();
    assertThat(ModuleMatcher.parse("foo,*").matchesAll()).isTrue();
    assertThat(ModuleMatcher.parse("*,foo").matchesAll()).isTrue();
    assertThat(ModuleMatcher.parse("*,-foo").matchesAll()).isFalse();
    assertThat(ModuleMatcher.parse("*,-*").matchesAll()).isFalse();
    assertThat(ModuleMatcher.parse("foo").matchesAll()).isFalse();
    assertThat(ModuleMatcher.parse("").matchesAll()).isFalse();
  }

  @Test
  public void predicates_needsMainRepoMappingAndModuleInfo() throws Exception {
    ModuleMatcher wildcard = ModuleMatcher.parse("*");
    assertThat(wildcard.needsMainRepoMapping()).isFalse();
    assertThat(wildcard.needsModuleInfo()).isFalse();

    ModuleMatcher canonicalOnly = ModuleMatcher.parse("@@foo+,<root>");
    assertThat(canonicalOnly.needsMainRepoMapping()).isFalse();
    assertThat(canonicalOnly.needsModuleInfo()).isFalse();

    ModuleMatcher moduleOnly = ModuleMatcher.parse("foo,bar@1.0");
    assertThat(moduleOnly.needsMainRepoMapping()).isFalse();
    assertThat(moduleOnly.needsModuleInfo()).isTrue();

    ModuleMatcher apparentOnly = ModuleMatcher.parse("*,-@foo");
    assertThat(apparentOnly.needsMainRepoMapping()).isTrue();
    assertThat(apparentOnly.needsModuleInfo()).isFalse();
  }

  @Test
  public void equalsHashCodeAndToStringRoundTrip() throws Exception {
    ModuleMatcher a = ModuleMatcher.parse("*,-foo,foo@1.0+build,@bar,@@baz+,<ROOT>,qux@_");
    ModuleMatcher b = ModuleMatcher.parse("*,-foo,foo@1.0,@bar,@@baz+,<root>,qux@_");
    ModuleMatcher reordered = ModuleMatcher.parse("-foo,*,foo@1.0,@bar,@@baz+,<root>,qux@_");

    assertThat(a).isEqualTo(b);
    assertThat(a.hashCode()).isEqualTo(b.hashCode());
    assertThat(a).isNotEqualTo(reordered);
    assertThat(a.toString()).isEqualTo("*,-foo,foo@1.0,@bar,@@baz+,<root>,qux@_");
    assertThat(ModuleMatcher.parse(a.toString())).isEqualTo(a);
  }

  @Test
  public void andThen() throws Exception {
    assertThat(ModuleMatcher.ROOT.andThen(ModuleMatcher.NONE)).isSameInstanceAs(ModuleMatcher.ROOT);
    ModuleMatcher withStar = ModuleMatcher.ROOT.andThen(ModuleMatcher.parse("*"));
    assertThat(withStar).isEqualTo(ModuleMatcher.parse("<root>,*"));
    assertThat(withStar.matchesAll()).isTrue();
    ModuleMatcher withRoot = ModuleMatcher.ROOT.andThen(ModuleMatcher.parse("<root>"));
    assertThat(withRoot).isEqualTo(ModuleMatcher.parse("<root>,<root>"));
    assertThat(withRoot.matches("", "my_root", "1.0", null)).isTrue();
    assertThat(withRoot.matches("foo+", "foo", "1.0", null)).isFalse();

    ModuleMatcher withFoo = ModuleMatcher.ROOT.andThen(ModuleMatcher.parse("foo"));
    assertThat(withFoo).isEqualTo(ModuleMatcher.parse("<root>,foo"));
    assertThat(withFoo.matches("", "my_root", "1.0", null)).isTrue();
    assertThat(withFoo.matches("foo+", "foo", "1.0", null)).isTrue();
    assertThat(withFoo.matches("bar+", "bar", "1.0", null)).isFalse();

    // Negations can exclude <root>.
    for (String input : new String[] {"-<root>", "-@@", "-*"}) {
      ModuleMatcher excluded = ModuleMatcher.ROOT.andThen(ModuleMatcher.parse(input));
      assertWithMessage(input).that(excluded.matches("", "my_root", "1.0", null)).isFalse();
      assertWithMessage(input).that(excluded.matches("foo+", "foo", "1.0", null)).isFalse();
    }
    assertThat(ModuleMatcher.ROOT.andThen(ModuleMatcher.parse("-*")).matchesNone()).isTrue();

    ModuleMatcher onlyFoo = ModuleMatcher.ROOT.andThen(ModuleMatcher.parse("-<root>,foo"));
    assertThat(onlyFoo.matches("", "my_root", "1.0", null)).isFalse();
    assertThat(onlyFoo.matches("foo+", "foo", "1.0", null)).isTrue();
    assertThat(onlyFoo.matches("bar+", "bar", "1.0", null)).isFalse();

    // If the root module itself is named "foo", a later "foo" re-enables it after "-<root>".
    assertThat(onlyFoo.matches("", "foo", "1.0", null)).isTrue();

    // Negating by the root module's own name excludes the main repo.
    ModuleMatcher excludeRootByName = ModuleMatcher.ROOT.andThen(ModuleMatcher.parse("-my_root"));
    assertThat(excludeRootByName.matches("", "my_root", "1.0", null)).isFalse();
    assertThat(excludeRootByName.matches("", "other_root", "1.0", null)).isTrue();
    assertThat(excludeRootByName.matches("foo+", "foo", "1.0", null)).isFalse();

    // All external repos except main repo.
    ModuleMatcher allExceptRoot = ModuleMatcher.ROOT.andThen(ModuleMatcher.parse("*,-<root>"));
    assertThat(allExceptRoot).isEqualTo(ModuleMatcher.parse("<root>,*,-<root>"));
    assertThat(allExceptRoot.matches("", "my_root", "1.0", null)).isFalse();
    assertThat(allExceptRoot.matches("foo+", "foo", "1.0", null)).isTrue();

    // General andThen composition is pure concatenation (ignoring NONE).
    assertThat(ModuleMatcher.NONE.andThen(ModuleMatcher.parse("foo")))
        .isEqualTo(ModuleMatcher.parse("foo"));
    assertThat(ModuleMatcher.parse("foo").andThen(ModuleMatcher.NONE))
        .isEqualTo(ModuleMatcher.parse("foo"));
    assertThat(ModuleMatcher.parse("foo").andThen(ModuleMatcher.parse("-<root>")))
        .isEqualTo(ModuleMatcher.parse("foo,-<root>"));
    assertThat(ModuleMatcher.parse("foo").andThen(ModuleMatcher.parse("-*,bar")))
        .isEqualTo(ModuleMatcher.parse("foo,-*,bar"));
  }

  @Test
  public void andThenList() throws Exception {
    // Concatenating non-empty matchers equals parsing their comma-joined strings.
    assertThat(
            ModuleMatcher.parse("<root>")
                .andThen(
                    ImmutableList.of(
                        ModuleMatcher.parse("foo,@bar"), ModuleMatcher.parse("@@baz+"))))
        .isEqualTo(ModuleMatcher.parse("<root>,foo,@bar,@@baz+"));

    // NONE elements and empty matcher lists are ignored.
    assertThat(ModuleMatcher.ROOT.andThen(ImmutableList.of())).isSameInstanceAs(ModuleMatcher.ROOT);
    assertThat(ModuleMatcher.NONE.andThen(ImmutableList.of(ModuleMatcher.NONE, ModuleMatcher.NONE)))
        .isSameInstanceAs(ModuleMatcher.NONE);
    assertThat(ModuleMatcher.ROOT.andThen(ImmutableList.of(ModuleMatcher.NONE)))
        .isSameInstanceAs(ModuleMatcher.ROOT);
    assertThat(ModuleMatcher.NONE.andThen(ImmutableList.of(ModuleMatcher.ALL)))
        .isSameInstanceAs(ModuleMatcher.ALL);
    assertThat(
            ModuleMatcher.ROOT.andThen(
                ImmutableList.of(
                    ModuleMatcher.NONE,
                    ModuleMatcher.parse("-<root>"),
                    ModuleMatcher.NONE,
                    ModuleMatcher.parse("foo"))))
        .isEqualTo(ModuleMatcher.parse("<root>,-<root>,foo"));
  }

  @Test
  public void converter() throws Exception {
    ModuleMatcher.Converter converter = new ModuleMatcher.Converter();
    assertThat(converter.convert("*,-foo")).isEqualTo(ModuleMatcher.parse("*,-foo"));
    assertThat(converter.getTypeDescription()).contains("comma-separated");
  }

  @Test
  public void dynamicCodecRoundTrip() throws Exception {
    ModuleMatcher original = ModuleMatcher.parse("*,-foo,foo@1.0,@bar,@@baz+,<root>,qux@_");
    DynamicCodec codec = DynamicCodec.create(ModuleMatcher.class);
    ModuleMatcher deserialized =
        (ModuleMatcher)
            RoundTripping.fromBytes(
                new ImmutableDeserializationContext(),
                codec,
                RoundTripping.toBytes(
                    new ObjectCodecs().getSerializationContextForTesting(), codec, original));
    assertThat(deserialized).isEqualTo(original);
    assertThat(deserialized.toString()).isEqualTo(original.toString());
  }

  @Test
  public void invalidSelectors_rejected() {
    assertInvalid(",", "Empty values are not allowed");
    assertInvalid("foo,,bar", "Empty values are not allowed");
    assertInvalid("foo,", "Empty values are not allowed");
    assertInvalid("-", "missing selector after '-'");
    assertInvalid("--foo", "unexpected '--' prefix");
    assertInvalid("foo@", "use _ for the empty version");
    assertInvalid("foo@1..0", "error parsing version");
    assertInvalid("foo@1.0!", "bad version");
    assertInvalid("foo@1.0@2.0", "bad version");
    assertInvalid("Foo", "invalid module name");
    assertInvalid("1foo", "invalid module name");
    assertInvalid("foo_", "invalid module name");
    assertInvalid("foo-", "invalid module name");
    assertInvalid("foo/bar", "invalid module name");
    assertInvalid("foo*", "invalid module name");
    assertInvalid(" foo", "invalid module name");
    assertInvalid("Foo@1.0", "invalid module name");
    assertInvalid("@", "invalid user-provided repo name");
    assertInvalid("@_bad", "invalid user-provided repo name");
    assertInvalid("@foo+bar", "invalid user-provided repo name");
    assertInvalid("@foo/bar", "invalid user-provided repo name");
    assertInvalid("@@.", "not allowed to be '.'");
    assertInvalid("@@..", "not allowed to be '..'");
    assertInvalid("@@foo/bar", "invalid repository name");
    assertInvalid("@@foo:bar", "invalid repository name");
  }

  @Test
  public void invalidSelectors_sanitizesControlChars() {
    for (String input :
        new String[] {
          "--\u001b[31mfoo",
          "foo@1.0\u001b[31m",
          "foo\u001b[31m",
          "@foo\u001b[31m",
          "@@foo\u001b[31m",
        }) {
      OptionsParsingException e =
          assertThrows(OptionsParsingException.class, () -> ModuleMatcher.parse(input));
      assertWithMessage(input).that(e).hasMessageThat().doesNotContain("\u001b");
      assertWithMessage(input).that(e).hasMessageThat().contains("<?>");
    }
  }

  private static void assertInvalid(String input, String expectedMessageSubstring) {
    OptionsParsingException e =
        assertThrows(OptionsParsingException.class, () -> ModuleMatcher.parse(input));
    assertThat(e).hasMessageThat().contains(expectedMessageSubstring);
  }
}
