// Copyright 2025 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.util.regex;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static java.util.stream.Collectors.joining;

import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import com.sun.management.ThreadMXBean;
import java.lang.management.ManagementFactory;
import java.util.Random;
import java.util.function.Predicate;
import java.util.regex.Pattern;
import java.util.regex.PatternSyntaxException;
import java.util.stream.IntStream;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link RegexUtil}. */
@RunWith(TestParameterInjector.class)
public class RegexUtilTest {

  @Test
  public void optimizedMatchingPredicate(
      @TestParameter({
            "",
            ".",
            "a",
            "foo",
            "foofoo",
            "coverage.dat",
            "/coverage.dat",
            "/coverage.data",
            "/coverage1dat",
            "/coverage1data",
            "foo/coverage.dat",
            "foo/coverage.data",
            "foo/coverage1dat",
            "foo/coverage1data",
            "foo/test/a/coverage.dat",
            "foo/test/.*/coverage.dat",
            "foo/test/coverage.dat\nbar",
            "foo.",
            "foo...",
            "afoob",
            "]]\n",
            "()",
            "+",
            "|",
            "foobar",
            "foo/testlogs/a/coverage.dat",
            "foo/testlogs/a/test.outputs/b",
            "foo/testlogs/a/b",
            "foo/äb",
          })
          String haystack,
      @TestParameter({
            ".*",
            ".*?foo",
            ".*+foo",
            "^foo$",
            "coverage\\.dat",
            ".*/coverage.dat",
            ".*/coverage\\.dat",
            ".*/test/.*/coverage\\.dat",
            ".*/test/.*",
            ".*coverage\\.dat.*",
            ".*/coverage.*",
            ".*.*",
            ".*foo\\.*",
            ".*foo.*.*",
            ".*foo.*?",
            ".*(foo).*",
            "$|",
            "^",
            ".]",
            ".*]",
            ".*^?^\\Q",
            "foo|/coverage.dat",
            "foo|",
            "||",
            "^foo$|.*b",
            "foo|.*?bar",
            ".*/test/.*|.*\\.dat",
            ".*/test/.*|.*/coverage.dat|foobar",
            "foo\\|bar",
            "\\c|",
            "foo[|]bar",
            "(foo|foo)bar",
            ".*(o|b)",
            ".*/testlogs/.*/(coverage\\.dat|test\\.[^/]*(/.*)?)",
            ".*((foo|bar)/test/|coverage)[.]?.*",
            ".*(foo|bar)?(foo|bar)*(foo|bar){0}.*",
            ".*(fo|foo)b?a*r{0}.*",
            "((?:.*foo|/)|.+b)a?r?",
            ".*[^]o]*(foo|]])\n",
            ".*((?i)FOO|BAR)",
            ".*(?!bar|baz)",
            ".*/ä(a|b)",
            "foo\\Q|\\E",
            ".*^|.*a",
            "\\Q.",
            ".*.",
            ".*\\\\",
            ".*()",
            ".*|",
            ".*^",
            ".*+",
            ".*(?x)foo #comment",
            ".*(?ix)foo",
            ".*(?x:foo)#bar",
          })
          String needle) {
    Pattern originalPattern = Pattern.compile(needle, Pattern.DOTALL);
    Predicate<String> optimizedMatcher = RegexUtil.asOptimizedMatchingPredicate(originalPattern);
    assertThat(optimizedMatcher.test(unicodeToInternal(haystack)))
        .isEqualTo(originalPattern.matcher(haystack).matches());
  }

  @Test
  public void optimizedMatchingPredicate_generatedPatterns() {
    String[] parts = {
      "a", "b", "ab", "/", "\\.", "\\|", "\\(", ".", ".*", "^", "$", "[ab]", "[^/]*", "[|]",
      "[^]a]", "ä", "\\w", "\\Qa|b\\E", "(", "(", "(?:", "(?!", "(?i)", ")", ")", ")", "|", "|",
      "?", "*", "+", "{0}", "{1,2}",
    };
    // Most patterns start with a wildcard, since literals are only looked for after one.
    String[] prefixes = {".*", ".*", ".+", "(.*", ""};
    String[] haystackParts = {"a", "b", "ab", "/", ".", "|", "(", "]", "A", "ä", "\n"};
    var random = new Random(42);
    for (int i = 0; i < 200_000; i++) {
      String prefix = prefixes[random.nextInt(prefixes.length)];
      Pattern pattern;
      try {
        pattern = Pattern.compile(prefix + concatRandom(random, parts, 10), Pattern.DOTALL);
      } catch (PatternSyntaxException e) {
        continue;
      }
      Predicate<String> optimizedMatcher = RegexUtil.asOptimizedMatchingPredicate(pattern);
      for (int j = 0; j < 10; j++) {
        String haystack = concatRandom(random, haystackParts, 5);
        assertWithMessage("'%s' matches '%s'", pattern, haystack)
            .that(optimizedMatcher.test(unicodeToInternal(haystack)))
            .isEqualTo(pattern.matcher(haystack).matches());
      }
    }
  }

  private static String concatRandom(Random random, String[] parts, int maxParts) {
    return random
        .ints(random.nextInt(maxParts + 1), 0, parts.length)
        .mapToObj(i -> parts[i])
        .collect(joining());
  }

  @Test
  public void alternativesWithLiterals_matchedWithoutRegexEngine(
      @TestParameter({
            ".*/testlogs/.*|.*\\.dat|foo",
            ".*/testlogs/.*/(coverage\\.dat|test\\.[^/]*(/.*)?)",
            ".*((foo|bar)_test/test.outputs(/.*)?|report[.](json|xml))",
            ".*\\.(pb|xml|dat|json)",
          })
          String needle) {
    // The regex engine allocates a Matcher for each string.
    assertThat(allocatedBytesPerMatch(needle)).isLessThan(32);
  }

  @Test
  public void alternativesWithSlowerLiteralSearch_matchedWithRegexEngine() {
    String modules = IntStream.range(0, 17).mapToObj(i -> "module" + i).collect(joining("|"));

    assertThat(allocatedBytesPerMatch(".*/bin/(" + modules + ")")).isAtLeast(32);
    assertThat(allocatedBytesPerMatch(".*(x|y)")).isAtLeast(32);
    assertThat(allocatedBytesPerMatch("(foo|bar).*")).isAtLeast(32);
  }

  private static long allocatedBytesPerMatch(String needle) {
    Predicate<String> matcher =
        RegexUtil.asOptimizedMatchingPredicate(Pattern.compile(needle, Pattern.DOTALL));
    String haystack = "bazel-out/k8-fastbuild/bin/pkg/lib.a";
    var threads = (ThreadMXBean) ManagementFactory.getThreadMXBean();
    int iterations = 10_000;

    boolean matched = matcher.test(haystack);
    long allocatedBefore = threads.getCurrentThreadAllocatedBytes();
    for (int i = 0; i < iterations; i++) {
      matched |= matcher.test(haystack);
    }
    long allocated = threads.getCurrentThreadAllocatedBytes() - allocatedBefore;

    assertThat(matched).isFalse();
    return allocated / iterations;
  }
}
