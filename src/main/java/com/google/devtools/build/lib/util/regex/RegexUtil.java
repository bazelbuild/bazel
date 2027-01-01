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

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.devtools.build.lib.util.StringEncoding.internalToUnicode;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static java.util.Arrays.stream;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import java.util.function.Predicate;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** A utility class for regex-related operations. */
public final class RegexUtil {
  // If a regex pattern matches this pattern, it matches like a literal string after unescaping
  // dots. Both `\` and `.` are disallowed unless they appear as `\.`.
  private static final Pattern LITERAL_PATTERN_WITH_DOT_UNESCAPED =
      Pattern.compile("(?:[^\\[\\](){}^$|*+?.\\\\]|\\\\\\.)*");

  // If a regex matches this pattern, it matches on the suffix of a string. We need to rule out
  // possessive and reluctant quantifiers, which are the only possible characters after the ".*"
  // prefix that make it unsafe to drop.
  private static final Pattern EXTRACT_SUFFIX_MATCH =
      Pattern.compile("(?:\\^|\\\\A)*\\.\\*(?<suffix>[^?+].*)?");

  // If a regex matches this pattern, every "|" in it separates two alternatives of the whole regex:
  // it has no groups or character classes, and "\" only appears as "\.", which rules out an escaped
  // or quoted "|".
  private static final Pattern ONLY_TOP_LEVEL_ALTERNATIONS =
      Pattern.compile("(?:[^\\[(\\\\]|\\\\\\.)*+");

  // Matches inline flags that may enable comments mode, in which "#" starts a comment that extends
  // to the end of the line and would thus swallow a "\\z" appended to the pattern.
  private static final Pattern MAY_ENABLE_COMMENTS = Pattern.compile("\\(\\?[a-zA-Z-]*x");

  // The tokens that requiredLiterals supports: the start of a group, a simple character class, a
  // counted quantifier, an escaped punctuation character and any other single character.
  private static final Pattern SIMPLE_TOKEN =
      Pattern.compile(
          "\\G(?:\\((?:\\?:|(?!\\?))|\\[\\^?+[^\\[\\]\\\\&]++]|\\{[^}]*+}"
              + "|\\\\\\p{Punct}|[^\\\\\\[(])",
          Pattern.DOTALL);

  // Matches the start of a regex that begins with ".*" or ".+", possibly within groups.
  private static final Pattern WILDCARD_PREFIX = Pattern.compile("(?:\\^|\\((?:\\?:)?)*+\\.[*+]");

  private static final ImmutableSet<String> NO_REQUIRED_LITERALS = ImmutableSet.of("");

  // Each literal is searched for separately, which is an extra cost for strings that contain one.
  // In a benchmark with file extensions, strings without a literal gained more than that with 16
  // literals, but less with 32.
  private static final int MAX_REQUIRED_LITERALS = 16;

  /**
   * Returns a {@link Predicate} that matches the input string (in internal encoding according to
   * {@link com.google.devtools.build.lib.util.StringEncoding}) against the regex pattern with the
   * same semantics as {@link Matcher#matches()}, but more optimized and as if the pattern was
   * compiled with {@link Pattern#DOTALL}.
   */
  public static Predicate<String> asOptimizedMatchingPredicate(Pattern regexPattern) {
    String pattern = regexPattern.pattern();
    // Optimize the alternatives individually. The string as a whole has to match, so it matches the
    // regex if and only if it matches one of them.
    if (pattern.contains("|") && ONLY_TOP_LEVEL_ALTERNATIONS.matcher(pattern).matches()) {
      ImmutableList<Predicate<String>> alternatives =
          stream(pattern.split("\\|", /* limit= */ -1))
              .map(a -> asOptimizedMatchingPredicate(Pattern.compile(a, regexPattern.flags())))
              .collect(toImmutableList());
      return s -> {
        for (var alternative : alternatives) {
          if (alternative.test(s)) {
            return true;
          }
        }
        return false;
      };
    }
    if (pattern.contains("|") || pattern.contains("\\Q")) {
      // Alternations make it so that appending "$" may not force a match to the end. While we could
      // wrap the pattern in "(?:" + pattern + ")$", that would no longer be amenable to the regex
      // engine's optimization pass exploited below - it only applies when the first node is a
      // literal, not a group.
      // Unmatched \Q...\E sequences can have the same effect.
      //
      // Most strings usually don't match, so rule them out with a substring search if possible.
      ImmutableList<String> literals = requiredLiterals(regexPattern).asList();
      return s -> containsAny(s, literals) && regexPattern.matcher(internalToUnicode(s)).matches();
    }
    // If the pattern matches a literal string, optimize to an equals call.
    if (LITERAL_PATTERN_WITH_DOT_UNESCAPED.matcher(pattern).matches()) {
      return unicodeToInternal(pattern.replace("\\.", "."))::equals;
    }
    // Recognize a pattern that starts with ".*" and drop it so that the engine sees the next part
    // of the pattern as the beginning and potentially optimizes the literal search.
    // We don't apply the same transformation to the end of the pattern since it is harder to
    // determine if a ".*" suffix is safe to drop due to backslash escapes.
    Matcher suffixMatch = EXTRACT_SUFFIX_MATCH.matcher(pattern);
    if (!suffixMatch.matches()) {
      return s -> regexPattern.matcher(internalToUnicode(s)).matches();
    }
    String suffixPattern = suffixMatch.group("suffix");
    // A null suffixPattern implies the regex is equivalent to ".*", which matches any input string.
    if (suffixPattern == null) {
      return s -> true;
    }
    // If the pattern matches a literal suffix, optimize to a string suffix
    // match, which is by far the fastest way to match.
    if (LITERAL_PATTERN_WITH_DOT_UNESCAPED.matcher(suffixPattern).matches()) {
      String literalSuffix = unicodeToInternal(suffixPattern.replace("\\.", "."));
      return s -> s.endsWith(literalSuffix);
    }
    // If the pattern matches a literal anywhere in the string (".*literal.*"), optimize to a
    // substring search. The part before the trailing ".*" has to be a complete literal, which
    // rules out a ".*" whose dot is escaped; the patterns are matched as if compiled with DOTALL,
    // so the trailing ".*" matches whatever follows.
    if (suffixPattern.endsWith(".*")) {
      String infixPattern = suffixPattern.substring(0, suffixPattern.length() - 2);
      if (LITERAL_PATTERN_WITH_DOT_UNESCAPED.matcher(infixPattern).matches()) {
        String literalInfix = unicodeToInternal(infixPattern.replace("\\.", "."));
        return s -> s.contains(literalInfix);
      }
    }
    // Turn the "match" pattern into an equivalent "find" pattern, since these are the only ones
    // that benefit from the Boyer-Moore optimization in the Java regex engine.
    // https://github.com/openjdk/jdk/blob/50dced88ff1aed23bb4c8fe9e4a08e6cc200b897/src/java.base/share/classes/java/util/regex/Pattern.java#L1959-L1969
    if (MAY_ENABLE_COMMENTS.matcher(suffixPattern).find()) {
      return s -> regexPattern.matcher(internalToUnicode(s)).matches();
    }
    Pattern compiled = Pattern.compile(suffixPattern + "\\z", Pattern.DOTALL);
    return s -> compiled.matcher(internalToUnicode(s)).find();
  }

  private static boolean containsAny(String s, ImmutableList<String> literals) {
    for (int i = 0; i < literals.size(); i++) {
      if (s.contains(literals.get(i))) {
        return true;
      }
    }
    return false;
  }

  /**
   * Returns ASCII strings of which every match of the regex contains at least one, or just the
   * empty string if none are known.
   *
   * <p>None are returned if the regex doesn't start with a wildcard. The regex engine usually rules
   * out a string at its first characters then, which is faster than a substring search.
   */
  private static ImmutableSet<String> requiredLiterals(Pattern regexPattern) {
    if ((regexPattern.flags() & ~Pattern.DOTALL) != 0
        || !WILDCARD_PREFIX.matcher(regexPattern.pattern()).lookingAt()) {
      return NO_REQUIRED_LITERALS;
    }
    Matcher tokens = SIMPLE_TOKEN.matcher(regexPattern.pattern());
    int end = 0;
    while (tokens.find()) {
      end = tokens.end();
    }
    return end == regexPattern.pattern().length()
        ? requiredLiterals(regexPattern.pattern(), tokens.reset())
        : NO_REQUIRED_LITERALS;
  }

  /** Handles the tokens up to the end of the current group. */
  private static ImmutableSet<String> requiredLiterals(String pattern, Matcher tokens) {
    var alternatives = ImmutableSet.<String>builder();
    ImmutableSet<String> best = NO_REQUIRED_LITERALS;
    var literal = new StringBuilder();
    while (true) {
      String token = tokens.find() ? tokens.group() : ")";
      char c = token.charAt(token.length() - 1);
      boolean isLiteral =
          c < 128 && (token.length() == 1 ? "()|.^$*+?".indexOf(c) < 0 : token.charAt(0) == '\\');
      if (isLiteral && !isOptional(pattern, tokens)) {
        literal.append(c);
        continue;
      }
      best = longer(best, ImmutableSet.of(literal.toString()));
      literal.setLength(0);
      if (token.startsWith("(")) {
        ImmutableSet<String> group = requiredLiterals(pattern, tokens);
        if (!isOptional(pattern, tokens)) {
          best = longer(best, group);
        }
      } else if (token.equals("|") || token.equals(")")) {
        alternatives.addAll(best);
        best = NO_REQUIRED_LITERALS;
        if (token.equals(")")) {
          var result = alternatives.build();
          // Most strings contain any single character.
          return minLength(result) < 2 || result.size() > MAX_REQUIRED_LITERALS
              ? NO_REQUIRED_LITERALS
              : result;
        }
      }
    }
  }

  /** Whether a quantifier that may allow zero repetitions follows the last token. */
  private static boolean isOptional(String pattern, Matcher tokens) {
    int next = tokens.hasMatch() ? tokens.end() : pattern.length();
    return next < pattern.length() && "*?{".indexOf(pattern.charAt(next)) >= 0;
  }

  private static ImmutableSet<String> longer(ImmutableSet<String> a, ImmutableSet<String> b) {
    return minLength(b) > minLength(a) ? b : a;
  }

  private static int minLength(ImmutableSet<String> literals) {
    return literals.stream().mapToInt(String::length).min().getAsInt();
  }

  private RegexUtil() {}
}
