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

package com.google.devtools.build.lib.skyframe;

import com.google.common.cache.CacheBuilder;
import com.google.common.cache.CacheLoader;
import com.google.common.cache.LoadingCache;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.io.InconsistentFilesystemException;
import com.google.devtools.build.lib.packages.BuildFileNotFoundException;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.packages.PackageFactory;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.packages.TargetDefinitionContext;
import com.google.devtools.build.lib.packages.TargetUtils;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading.Code;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import javax.annotation.Nullable;
import net.starlark.java.syntax.AssignmentStatement;
import net.starlark.java.syntax.DictExpression;
import net.starlark.java.syntax.Expression;
import net.starlark.java.syntax.FloatLiteral;
import net.starlark.java.syntax.Identifier;
import net.starlark.java.syntax.IntLiteral;
import net.starlark.java.syntax.ListExpression;
import net.starlark.java.syntax.Program;
import net.starlark.java.syntax.Resolver;
import net.starlark.java.syntax.Statement;
import net.starlark.java.syntax.StringLiteral;

/**
 * Loads, validates, and caches static {@code ALLOWED = {...}} Starlark allowlist files via {@link
 * BzlCompileValue}.
 */
final class StarlarkAllowlist {

  /** Key validation format for entries in an allowlist's {@code ALLOWED} dict. */
  enum KeyFormat {
    /**
     * Normalized paths relative to the repository root, e.g. {@code "pkg/foo.bzl"} for the main
     * repository or {@code "@@repo//pkg/foo.bzl"} for other repositories.
     */
    REPO_RELATIVE_PATH {
      @Override
      boolean isValid(String key) {
        try {
          PackageIdentifier pkgId = PackageIdentifier.parse(key);
          // PackageIdentifier.parse() accepts non-canonical forms like "//pkg/foo.bzl",
          // "@@//pkg/foo.bzl", "@ext//pkg/foo.bzl", and "pkg/foo.bzl/..." whose toString()
          // differs from key.
          return !pkgId.getPackageFragment().isEmpty() && pkgId.toString().equals(key);
        } catch (LabelSyntaxException e) {
          return false;
        }
      }

      @Override
      String description() {
        return "normalized paths relative to the repository root, e.g. \"pkg/foo.bzl\" for the main"
            + " repository or \"@@repo//pkg/foo.bzl\" for other repositories";
      }
    },

    /** Canonical target labels, e.g. {@code "//pkg:target"}. */
    CANONICAL_LABEL {
      @Override
      boolean isValid(String key) {
        try {
          Label label = Label.parseCanonical(key);
          return label.getCanonicalForm().equals(key);
        } catch (LabelSyntaxException e) {
          return false;
        }
      }

      @Override
      String description() {
        return "canonical target labels, e.g. \"//pkg:target\"";
      }
    };

    abstract boolean isValid(String key);

    abstract String description();
  }

  /**
   * Result of loading and parsing a Starlark allowlist. Exactly one of {@code allowedEntries} and
   * {@code errorMessage} is non-null.
   */
  record Result(@Nullable ImmutableSet<String> allowedEntries, @Nullable String errorMessage) {
    static Result error(String errorMessage) {
      return new Result(null, errorMessage);
    }
  }

  static final StarlarkAllowlist REPO_RELATIVE_PATHS =
      new StarlarkAllowlist(KeyFormat.REPO_RELATIVE_PATH);
  static final StarlarkAllowlist CANONICAL_LABELS =
      new StarlarkAllowlist(KeyFormat.CANONICAL_LABEL);

  private final KeyFormat keyFormat;
  private final LoadingCache<BzlCompileValue, Result> cache;

  private StarlarkAllowlist(KeyFormat keyFormat) {
    this.keyFormat = keyFormat;
    this.cache = CacheBuilder.newBuilder().weakKeys().build(CacheLoader.from(this::evaluate));
  }

  /**
   * Loads and parses the allowlist at {@code allowlistLabel} via Skyframe, returning {@code null}
   * if a Skyframe dependency is missing.
   */
  @Nullable
  Result load(Label allowlistLabel, Environment env) throws InterruptedException {
    PackageIdentifier dirId =
        PackageIdentifier.create(
            allowlistLabel.getRepository(), Label.getContainingDirectory(allowlistLabel));
    ContainingPackageLookupValue packageLookup;
    try {
      packageLookup =
          (ContainingPackageLookupValue)
              env.getValueOrThrow(
                  ContainingPackageLookupValue.key(dirId),
                  BuildFileNotFoundException.class,
                  InconsistentFilesystemException.class);
    } catch (BuildFileNotFoundException | InconsistentFilesystemException e) {
      return Result.error(
          "Failed to find containing package for allowlist '%s': %s"
              .formatted(allowlistLabel, e.getMessage()));
    }
    if (packageLookup == null) {
      return null;
    }
    if (!packageLookup.hasContainingPackage()) {
      return Result.error(
          "Failed to load allowlist file '%s': no containing package".formatted(allowlistLabel));
    }
    if (!packageLookup.getContainingPackageName().equals(allowlistLabel.getPackageIdentifier())) {
      return Result.error(
          "Failed to load allowlist file '%s': %s"
              .formatted(
                  allowlistLabel,
                  ContainingPackageLookupValue.getErrorMessageForLabelCrossingPackageBoundary(
                      packageLookup.getContainingPackageRoot(), allowlistLabel, packageLookup)));
    }

    BzlCompileValue allowlistCompileValue;
    try {
      allowlistCompileValue =
          (BzlCompileValue)
              env.getValueOrThrow(
                  BzlCompileValue.key(packageLookup.getContainingPackageRoot(), allowlistLabel),
                  BzlCompileFunction.FailedIOException.class);
    } catch (BzlCompileFunction.FailedIOException e) {
      return Result.error(
          "Failed to compile allowlist file '%s': %s".formatted(allowlistLabel, e.getMessage()));
    }
    if (allowlistCompileValue == null) {
      return null;
    }
    if (!allowlistCompileValue.lookupSuccessful()) {
      return Result.error(
          "Failed to compile allowlist file '%s': %s"
              .formatted(allowlistLabel, allowlistCompileValue.getError()));
    }

    Result parsed = cache.getUnchecked(allowlistCompileValue);
    if (parsed.errorMessage() != null) {
      return Result.error(
          "Allowlist file '%s': %s".formatted(allowlistLabel, parsed.errorMessage()));
    }
    return parsed;
  }

  /**
   * Validates any rules in {@code builder} tagged with {@link
   * TargetUtils#OVERSIZED_TRANSITIVE_CLOSURE_TAG} against the configured oversized transitive
   * closure allowlist.
   *
   * <p>If a Skyframe dependency is missing, callers must check {@link Environment#valuesMissing()}
   * and restart.
   */
  static void checkOversizedTransitiveClosureAllowlist(
      PackageFactory packageFactory, TargetDefinitionContext builder, Environment env)
      throws InterruptedException {
    Optional<Label> allowlistOpt =
        packageFactory.getRuleClassProvider().getOversizedTransitiveClosureAllowlist();
    if (allowlistOpt.isEmpty()) {
      return;
    }
    List<Rule> taggedRules = new ArrayList<>();
    for (Target target : builder.getTargets()) {
      if (target instanceof Rule rule && TargetUtils.hasOversizedTransitiveClosureTag(rule)) {
        taggedRules.add(rule);
      }
    }
    if (taggedRules.isEmpty()) {
      return;
    }

    Label allowlistLabel = allowlistOpt.get();
    Result allowlistContent = CANONICAL_LABELS.load(allowlistLabel, env);
    if (allowlistContent == null) {
      return;
    }
    builder.addExtraStarlarkFileLoad(allowlistLabel);
    if (allowlistContent.errorMessage() != null) {
      for (Rule rule : taggedRules) {
        builder
            .getLocalEventHandler()
            .handle(
                Package.error(
                    rule.getLocation(), allowlistContent.errorMessage(), Code.STARLARK_EVAL_ERROR));
      }
      builder.setContainsErrors();
      return;
    }

    for (Rule rule : taggedRules) {
      if (!allowlistContent.allowedEntries().contains(rule.getLabel().getCanonicalForm())) {
        builder
            .getLocalEventHandler()
            .handle(
                Package.error(
                    rule.getLocation(),
                    "Target '%s' has '%s' in tags, but is not on the allowlist '%s'"
                        .formatted(
                            rule.getLabel().getCanonicalForm(),
                            TargetUtils.OVERSIZED_TRANSITIVE_CLOSURE_TAG,
                            allowlistLabel),
                    Code.STARLARK_EVAL_ERROR));
        builder.setContainsErrors();
      }
    }
  }

  /**
   * If {@code stmt} is a plain assignment {@code <symbol> = <rhs>}, returns {@code <rhs>};
   * otherwise returns {@code null}.
   */
  @Nullable
  static Expression getSimpleAssignmentRhsMaybe(Statement stmt, String symbol) {
    if (stmt instanceof AssignmentStatement assignment
        && !assignment.isAugmented()
        && assignment.getLHS() instanceof Identifier id
        && id.getName().equals(symbol)) {
      return assignment.getRHS();
    }
    return null;
  }

  private Result evaluate(BzlCompileValue allowlistCompileValue) {
    Program program = allowlistCompileValue.getProgram();
    if (!program.getLoads().isEmpty()) {
      return Result.error("cannot contain load statements.");
    }

    Resolver.Function rfn = program.getResolvedFunction();
    List<Statement> stmts = rfn.getBody();
    if (rfn.getDocumentation() != null) {
      stmts = stmts.subList(1, stmts.size());
    }
    Expression allowedRhs =
        stmts.size() == 1 ? getSimpleAssignmentRhsMaybe(stmts.getFirst(), "ALLOWED") : null;
    if (allowedRhs == null) {
      return Result.error("must only define a single top-level 'ALLOWED' symbol.");
    }
    if (!(allowedRhs instanceof DictExpression dictExpr)) {
      return Result.error("'ALLOWED' must be a dict with string keys.");
    }

    Set<String> allowed = new HashSet<>();
    for (DictExpression.Entry entry : dictExpr.getEntries()) {
      if (!(entry.getKey() instanceof StringLiteral keyLiteral)) {
        return Result.error("all keys in 'ALLOWED' must be string literals.");
      }
      String key = keyLiteral.getValue();
      if (!keyFormat.isValid(key)) {
        return Result.error(
            String.format(
                "invalid key \"%s\" in 'ALLOWED' at %s. Keys must be %s.",
                key, keyLiteral.getStartLocation(), keyFormat.description()));
      }
      if (!allowed.add(key)) {
        return Result.error(
            "duplicate key \"%s\" in 'ALLOWED' at %s."
                .formatted(key, keyLiteral.getStartLocation()));
      }
      if (!isLiteralValue(entry.getValue())) {
        return Result.error(
            "values in 'ALLOWED' must only contain literals (key \"%s\" at %s)."
                .formatted(key, entry.getValue().getStartLocation()));
      }
    }
    return new Result(ImmutableSet.copyOf(allowed), null);
  }

  private static boolean isLiteralValue(Expression expr) {
    return switch (expr) {
      case StringLiteral _ -> true;
      case IntLiteral _ -> true;
      case FloatLiteral _ -> true;
      case Identifier id ->
          id.getName().equals("True")
              || id.getName().equals("False")
              || id.getName().equals("None");
      case ListExpression list ->
          list.getElements().stream().allMatch(StarlarkAllowlist::isLiteralValue);
      case DictExpression dict ->
          dict.getEntries().stream()
              .allMatch(e -> isLiteralValue(e.getKey()) && isLiteralValue(e.getValue()));
      default -> false;
    };
  }
}
