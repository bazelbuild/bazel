// Copyright 2014 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.packages;

import static com.google.common.base.Preconditions.checkArgument;
import static java.util.Comparator.naturalOrder;

import com.google.common.base.Joiner;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Iterators;
import com.google.common.collect.Maps;
import com.google.common.collect.UnmodifiableIterator;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.LabelValidator;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.io.FileSymlinkException;
import com.google.devtools.build.lib.packages.Globber.BadGlobException;
import com.google.devtools.build.lib.packages.TargetRecorder.NameConflictException;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading.Code;
import com.google.devtools.build.lib.starlarkbuildapi.StarlarkNativeModuleApi;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.vfs.DetailedIOException;
import java.io.IOException;
import java.util.AbstractMap;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Set;
import java.util.concurrent.Semaphore;
import java.util.logging.Level;
import javax.annotation.Nullable;
import net.starlark.java.annot.Param;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.eval.Dict;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Mutability;
import net.starlark.java.eval.NoneType;
import net.starlark.java.eval.Printer;
import net.starlark.java.eval.Sequence;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkIndexable;
import net.starlark.java.eval.StarlarkInt;
import net.starlark.java.eval.StarlarkIterable;
import net.starlark.java.eval.StarlarkList;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.StarlarkThread;
import net.starlark.java.eval.StarlarkValue;
import net.starlark.java.eval.Tuple;
import net.starlark.java.syntax.Location;

/** The Starlark native module. */
public class StarlarkNativeModule implements StarlarkNativeModuleApi {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /**
   * This map contains all the (non-rule) functions of the native module (keyed by their symbol
   * name). These native module bindings should be added (without the 'native' module namespace) to
   * the global Starlark environment for BUILD files.
   *
   * <p>For example, the function "glob" is available under both a global symbol name {@code glob()}
   * as well as under the native module namepsace {@code native.glob()}. An entry of this map is
   * thus ("glob" : glob function).
   */
  public static final ImmutableMap<String, Object> BINDINGS_FOR_BUILD_FILES = initializeBindings();

  private static ImmutableMap<String, Object> initializeBindings() {
    ImmutableMap.Builder<String, Object> bindings = ImmutableMap.builder();
    Starlark.addMethods(bindings, new StarlarkNativeModule());
    return bindings.buildOrThrow();
  }

  @Override
  public Sequence<?> glob(
      Sequence<?> include,
      Sequence<?> exclude,
      StarlarkInt excludeDirs,
      Object allowEmptyArgument,
      StarlarkThread thread)
      throws EvalException, InterruptedException {
    Package.AbstractBuilder pkgBuilder =
        Package.AbstractBuilder.fromOrFailAllowBuildOnly(thread, "glob()");

    List<String> includes = Types.STRING_LIST.convert(include, "'glob' argument");
    List<String> excludes = Types.STRING_LIST.convert(exclude, "'glob' argument");
    Globber.Operation op =
        excludeDirs.signum() != 0 ? Globber.Operation.FILES : Globber.Operation.FILES_AND_DIRS;

    boolean allowEmpty;
    if (allowEmptyArgument == Starlark.UNBOUND) {
      allowEmpty =
          !thread.getSemantics().getBool(BuildLanguageOptions.INCOMPATIBLE_DISALLOW_EMPTY_GLOB);
    } else if (allowEmptyArgument instanceof Boolean) {
      allowEmpty = (Boolean) allowEmptyArgument;
    } else {
      throw Starlark.errorf(
          "expected boolean for argument `allow_empty`, got `%s`", allowEmptyArgument);
    }

    List<String> matches = runGlobOperation(pkgBuilder, thread, includes, excludes, op, allowEmpty);

    ArrayList<String> result = new ArrayList<>(matches.size());
    for (String match : matches) {
      if (match.charAt(0) == '@') {
        // Add explicit colon to disambiguate from external repository.
        match = ":" + match;
      }
      result.add(match);
    }
    result.sort(naturalOrder());

    return StarlarkList.copyOf(thread.mutability(), result);
  }

  /**
   * WARNING -- HACK: We're using this marker type to signify that we're in module extension eval,
   * and native.existing_rule[s] should just return nothing. We can't check for
   * ModuleExtensionEvalStarlarkThreadContext because that would cause a cyclic dependency. The
   * proper way to implement this would be to create a distinct no-op "StarlarkNativeModule" object
   * that's only used for bzlmod, but that requires a big refactor that we're not going to have time
   * for before Bazel 5.0.
   */
  // TODO(wyv): Do the proper fix described above.
  public static class ExistingRulesShouldBeNoOp {}

  // TODO(https://github.com/bazelbuild/bazel/issues/13605): implement StarlarkMapping (after we've
  // added such an interface) to allow `dict(native.existing_rule(x))`.
  @StarlarkBuiltin(name = "dict_like_view", documented = false)
  private static sealed interface DictLikeView
      extends StarlarkIndexable, StarlarkIterable<String>, Map<String, Object>
      permits ExistingRuleView, ExistingRulesView {
    @Override
    public default boolean isImmutable() {
      return true;
    }

    // java.util.Map accessor.
    // For absent keys, Java callers will see null and Starlark callers will see None.
    @Override
    @StarlarkMethod(
        name = "get",
        doc = "Behaves the same as <a href=\"dict.html#get\"><code>dict.get</code></a>.",
        parameters = {
          @Param(name = "key", doc = "The key to look for."),
          @Param(
              name = "default",
              defaultValue = "None",
              named = true,
              doc = "The default value to use (instead of None) if the key is not found.")
        },
        allowReturnNones = true)
    @Nullable
    public Object getOrDefault(Object key, @Nullable Object defaultValue);

    @StarlarkMethod(
        name = "keys",
        doc =
            "Behaves like <a href=\"dict.html#keys\"><code>dict.keys</code></a>, but the returned"
                + " value is an immutable sequence.")
    public default StarlarkIterable<String> keys() {
      // TODO(https://github.com/bazelbuild/starlark/issues/203): return a sequence view which
      // supports efficient membership lookup (`"foo" in existing_rule("bar").keys()`), and
      // materializes into a list (to allow len() or lookup by integer index) only if needed. Note
      // that materialization into a list would need to be thread-safe (assuming it's possible for
      // the sequence view to be used from multiple starlark threads). For now, we return an
      // immutable list, so that migration to a sequence view is less likely to cause breakage.
      return StarlarkList.immutableCopyOf(this);
    }

    @StarlarkMethod(
        name = "values",
        doc =
            "Behaves like <a href=\"dict.html#values\"><code>dict.values</code></a>, but the"
                + " returned value is an immutable sequence.")
    // This method is named starlarkValues to avoid collision with Map#values
    // (StarlarkAnnotations.getStarlarkMethod does not support overloading).
    public default StarlarkIterable<Object> starlarkValues() {
      // TODO(https://github.com/bazelbuild/starlark/issues/203): return a sequence view; see keys()
      // for implementation concerns.
      ArrayList<Object> valueList = new ArrayList<>();
      for (String key : this) {
        valueList.add(Preconditions.checkNotNull(get(key)));
      }
      return StarlarkList.immutableCopyOf(valueList);
    }

    @StarlarkMethod(
        name = "items",
        doc =
            "Behaves like <a href=\"dict.html#items\"><code>dict.items</code></a>, but the returned"
                + " value is an immutable sequence.")
    public default StarlarkIterable<Tuple> items() {
      // TODO(https://github.com/bazelbuild/starlark/issues/203): return a sequence view; see keys()
      // for implementation concerns.
      ArrayList<Tuple> itemsList = new ArrayList<>();
      for (String key : this) {
        itemsList.add(Tuple.pair(key, Preconditions.checkNotNull(get(key))));
      }
      return StarlarkList.immutableCopyOf(itemsList);
    }

    @Override
    public default Object getIndex(StarlarkSemantics semantics, Object key) throws EvalException {
      Object val = get(key);
      if (val != null) {
        return val;
      }
      throw Starlark.errorf("key %s not found in view", Starlark.repr(key, semantics));
    }

    @Override
    public default boolean containsKey(StarlarkSemantics semantics, Object key)
        throws EvalException {
      // If we make DictLikeView non-sealed, we'd want to call Starlark.checkHashable here to catch
      // self-referential keys.
      return containsKey(key);
    }

    // java.util.Map accessors

    @Nullable
    @Override
    public default Object get(Object key) {
      return getOrDefault(key, null);
    }

    @Override
    public default boolean isEmpty() {
      return !iterator().hasNext();
    }

    @Override
    public default Set<String> keySet() {
      return ImmutableSet.copyOf(keys());
    }

    @Override
    public default Collection<Object> values() {
      return StarlarkList.immutableCopyOf(starlarkValues());
    }

    @Override
    public default Set<Map.Entry<String, Object>> entrySet() {
      ImmutableSet.Builder<Map.Entry<String, Object>> entries = new ImmutableSet.Builder<>();
      for (Tuple keyValuePair : items()) {
        entries.add(
            new AbstractMap.SimpleEntry<String, Object>(
                (String) keyValuePair.get(0), keyValuePair.get(1)));
      }
      return entries.build();
    }

    @Override
    public default boolean containsValue(@Nullable Object value) {
      for (String key : this) {
        if (Preconditions.checkNotNull(get(key)).equals(value)) {
          return true;
        }
      }
      return false;
    }

    // disallow java.util.Map mutators

    /**
     * @deprecated Not supported: immutable view.
     */
    @Deprecated
    @Override
    public default void clear() {
      throw new UnsupportedOperationException();
    }

    /**
     * @deprecated Not supported: immutable view.
     */
    @Nullable
    @Deprecated
    @Override
    public default Object put(String key, Object value) {
      throw new UnsupportedOperationException();
    }

    /**
     * @deprecated Not supported: immutable view.
     */
    @Deprecated
    @Override
    public default void putAll(Map<? extends String, ?> map) {
      throw new UnsupportedOperationException();
    }

    /**
     * @deprecated Not supported: immutable view.
     */
    @Nullable
    @Deprecated
    @Override
    public default Object remove(Object key) {
      throw new UnsupportedOperationException();
    }
  }

  // Note: Attribute values that are not representable in Starlark are treated as if they are absent
  // in the view.
  private static final class ExistingRuleView implements DictLikeView {
    private final Rule rule;

    ExistingRuleView(Rule rule) {
      this.rule = rule;
    }

    @Override
    public void repr(Printer printer, StarlarkSemantics semantics) {
      printer.append("<native.ExistingRuleView for target '").append(rule.getName()).append("'>");
    }

    /**
     * Returns the starlark representation of our rule's attribute value if the attribute is
     * exportable and the value can be represented in starlark; otherwise, returns null.
     */
    @Nullable
    private Object starlarkifyAttribute(String attributeName) {
      if (!isPotentiallyExportableAttribute(attributeName)) {
        return null;
      }
      return starlarkifyValue(
          null /* immutable */,
          rule.getAttr(attributeName),
          rule.getPackageoid().getPackageIdentifier());
    }

    @Override
    @Nullable // Starlark callers get None where Java callers would expect null.
    public Object getOrDefault(Object key, @Nullable Object defaultValue) {
      if (!(key instanceof String)) {
        return defaultValue;
      }
      String attributeName = (String) key;
      switch (attributeName) {
        case "name" -> {
          return rule.getName();
        }
        case "kind" -> {
          return rule.getRuleClass();
        }
        default -> {
          Object value = starlarkifyAttribute(attributeName);
          if (value != null) {
            return value;
          }
        }
      }
      return defaultValue;
    }

    @Override
    public Iterator<String> iterator() {
      return Iterators.concat(
          ImmutableList.of("name", "kind").iterator(),
          // Compared to using stream().map(...).filter(...).iterator(), this bespoke iterator
          // reduces loading time by 15% for a 4000-target package making heavy use of
          // `native.existing_rules`.
          new UnmodifiableIterator<String>() {
            private final Iterator<Attribute> attributes = rule.getAttributes().iterator();
            @Nullable private String nextRelevantAttributeName;

            private boolean isRelevant(String attributeName) {
              return switch (attributeName) {
                // pseudo-names handled specially
                case "name", "kind" -> false;
                default -> starlarkifyAttribute(attributeName) != null;
              };
            }

            private void findNextRelevantName() {
              if (nextRelevantAttributeName == null) {
                while (attributes.hasNext()) {
                  String attributeName = attributes.next().getName();
                  if (isRelevant(attributeName)) {
                    nextRelevantAttributeName = attributeName;
                    break;
                  }
                }
              }
            }

            @Override
            public boolean hasNext() {
              findNextRelevantName();
              return nextRelevantAttributeName != null;
            }

            @Override
            public String next() {
              findNextRelevantName();
              if (nextRelevantAttributeName != null) {
                String attributeName = nextRelevantAttributeName;
                nextRelevantAttributeName = null;
                return attributeName;
              } else {
                throw new NoSuchElementException();
              }
            }
          });
    }

    @Override
    public boolean containsKey(Object key) {
      return get(key) != null;
    }

    // Necessarily O(n), since we need to scan which attributes are exportable/starlakifiable. We
    // could cache the result, but the complexity of doing so does not seem to be worth (currently,
    // this method is not expected to be called).
    @Override
    public int size() {
      return Iterables.size(this);
    }
  }

  @Override
  public Object existingRule(String name, StarlarkThread thread) throws EvalException {
    if (thread.getThreadLocal(ExistingRulesShouldBeNoOp.class) != null) {
      return Starlark.NONE;
    }
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFailDisallowNonFinalizerMacros(thread, "existing_rule()");
    if (targetDefinitionContext instanceof PackagePiece.ForBuildFile.Builder) {
      // TODO(https://github.com/bazelbuild/bazel/issues/25539): Figure out what to do if we
      // encounter native.existing_rule() under PackagePiece.ForBuildFile.Builder.
      throw Starlark.errorf(
          "under lazy macro expansion, existing_rule() is supported only in finalizer macros");
    }
    @Nullable Rule rule = targetDefinitionContext.getNonFinalizerInstantiatedRule(name);
    if (rule != null) {
      return new ExistingRuleView(rule);
    } else {
      return Starlark.NONE;
    }
  }

  private static final class ExistingRulesView implements DictLikeView {
    // We take a lightweight snapshot of the rules existing in a Package.Builder to avoid exposing
    // any rules added to Package.Builder after the existing_rules() call which created this view.
    private final Map<String, Rule> rulesSnapshotView;

    ExistingRulesView(Map<String, Rule> rulesSnapshotView) {
      this.rulesSnapshotView = rulesSnapshotView;
    }

    @Override
    public void repr(Printer printer, StarlarkSemantics semantics) {
      printer.append("<native.ExistingRulesView object>");
    }

    @Override
    @Nullable // Starlark callers get None where Java callers would expect null.
    public Object getOrDefault(Object key, @Nullable Object defaultValue) {
      if (!(key instanceof String)) {
        return defaultValue;
      }
      Rule rule = rulesSnapshotView.get(key);
      if (rule != null) {
        return new ExistingRuleView(rule);
      } else {
        return defaultValue;
      }
    }

    @Override
    public Iterator<String> iterator() {
      return rulesSnapshotView.keySet().iterator();
    }

    @Override
    public boolean containsKey(Object key) {
      if (!(key instanceof String)) {
        return false;
      }
      return rulesSnapshotView.containsKey(key);
    }

    @Override
    public int size() {
      return rulesSnapshotView.size();
    }
  }

  private static boolean getOmitMacroInternals(Object rawOmitMacroInternals, StarlarkThread thread)
      throws EvalException {
    return switch (rawOmitMacroInternals) {
      case Boolean b -> b;
      case Starlark.UnboundMarker unbound ->
          thread
              .getSemantics()
              .getBool(
                  BuildLanguageOptions.INCOMPATIBLE_EXISTING_RULES_DEFAULT_OMIT_MACRO_INTERNALS);
      default -> {
        throw Starlark.errorf(
            "expected bool for omit_macro_internals, got %s", Starlark.type(rawOmitMacroInternals));
      }
    };
  }

  /*
    If necessary, we could allow filtering by tag (anytag, alltags), name (regexp?), kind ?
    For now, we ignore this, since users can implement it in Starlark.
  */
  @Override
  public Object existingRules(Object rawOmitMacroInternals, StarlarkThread thread)
      throws EvalException {
    if (thread.getThreadLocal(ExistingRulesShouldBeNoOp.class) != null) {
      return Dict.empty();
    }
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFailDisallowNonFinalizerMacros(thread, "existing_rules()");
    if (targetDefinitionContext instanceof PackagePiece.ForBuildFile.Builder) {
      // TODO(https://github.com/bazelbuild/bazel/issues/25539): figure out what to do if we
      // encounter native.existing_rules() under PackagePiece.ForBuildFile.Builder.
      throw Starlark.errorf(
          "under lazy macro expansion, existing_rules() is supported only in finalizer macros");
    }
    boolean omitMacroInternals = getOmitMacroInternals(rawOmitMacroInternals, thread);
    Map<String, Rule> rulesSnapshotView = targetDefinitionContext.getRulesSnapshotView();
    if (omitMacroInternals) {
      rulesSnapshotView =
          Maps.filterValues(
              rulesSnapshotView, rule -> !isMacroInternal(rule, targetDefinitionContext));
    }
    return new ExistingRulesView(rulesSnapshotView);
  }

  private static boolean isDeclaredInSymbolicMacro(
      Rule rule, TargetDefinitionContext targetDefinitionContext) {
    if (targetDefinitionContext.getTarget(rule.getName()) != null) {
      // Rule declared in the package (or package piece) which we're currently evaluating. Note we
      // cannot call rule.getDeclaringMacro() because the package's targetsToDeclaringMacro map has
      // not been set yet.
      return targetDefinitionContext.getTargetDeclaringMacro(rule.getName()) != null;
    } else {
      return rule.getDeclaringMacro() != null;
    }
  }

  /**
   * Returns true if {@code rule} was declared in a symbolic macro but is neither
   * //visibility:public nor explicitly lists the current package in its visibility declaration
   * (indicating that it's not part of its declaring macro's public API).
   */
  private static boolean isMacroInternal(
      Rule rule, TargetDefinitionContext targetDefinitionContext) {
    checkArgument(
        rule.getLabel()
            .getPackageIdentifier()
            .equals(targetDefinitionContext.getPackageIdentifier()));

    if (!isDeclaredInSymbolicMacro(rule, targetDefinitionContext)) {
      return false;
    }
    @Nullable RuleVisibility visibility = rule.getRawVisibility();
    if (visibility == null) {
      // For a rule declared in a macro, null is private/empty visibility.
      return true;
    } else if (visibility.equals(RuleVisibility.PUBLIC)) {
      return false;
    } else {
      Label currentPkg =
          Label.createUnvalidated(targetDefinitionContext.getPackageIdentifier(), "__pkg__");
      return !visibility.getDeclaredLabels().contains(currentPkg);
    }
  }

  @Override
  public NoneType packageGroup(
      String name, Sequence<?> packagesO, Sequence<?> includesO, StarlarkThread thread)
      throws EvalException {
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFail(thread, "package_group()");

    List<String> packages =
        Types.STRING_LIST.convert(packagesO, "'package_group.packages argument'");
    List<Label> includes =
        BuildType.LABEL_LIST.convert(
            includesO,
            "'package_group.includes argument'",
            targetDefinitionContext.getLabelConverter());

    Location loc = thread.getCallerLocation();
    try {
      targetDefinitionContext.addPackageGroup(
          name,
          packages,
          includes,
          /* allowPublicPrivate= */ thread
              .getSemantics()
              .getBool(BuildLanguageOptions.INCOMPATIBLE_PACKAGE_GROUP_HAS_PUBLIC_SYNTAX),
          /* repoRootMeansCurrentRepo= */ thread
              .getSemantics()
              .getBool(BuildLanguageOptions.INCOMPATIBLE_FIX_PACKAGE_GROUP_REPOROOT_SYNTAX),
          // TODO(#19922): addPackageGroup should access the builder's own eventHandler directly.
          targetDefinitionContext.getLocalEventHandler(),
          loc);
      return Starlark.NONE;
    } catch (LabelSyntaxException e) {
      throw Starlark.errorf("package group has invalid name: %s: %s", name, e.getMessage());
    } catch (NameConflictException e) {
      throw new EvalException(e);
    }
  }

  @Override
  public NoneType exportsFiles(
      Sequence<?> srcs, Object visibilityO, Object licensesO, StarlarkThread thread)
      throws EvalException {
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFail(thread, "exports_files()");
    List<String> files = Types.STRING_LIST.convert(srcs, "'exports_files' operand");

    RuleVisibility visibility =
        Starlark.isNullOrNone(visibilityO)
            ? RuleVisibility.PUBLIC
            : RuleVisibility.parse(
                BuildType.LABEL_LIST.convert(
                    visibilityO,
                    "'exports_files' operand",
                    targetDefinitionContext.getLabelConverter()));
    MacroInstance currentMacro = targetDefinitionContext.currentMacro();
    if (currentMacro != null) {
      visibility = visibility.concatWithPackage(currentMacro.getDefinitionPackage());
    }

    // TODO(bazel-team): is licenses plural or singular?
    License license = BuildType.LICENSE.convertOptional(licensesO, "'exports_files' operand");

    Location loc = thread.getCallerLocation();
    for (String file : files) {
      String errorMessage = LabelValidator.validateTargetName(file);
      if (errorMessage != null) {
        throw Starlark.errorf("%s", errorMessage);
      }
      try {
        InputFile inputFile = targetDefinitionContext.createInputFile(file, loc);
        if (inputFile.isVisibilitySpecified() && !inputFile.getVisibility().equals(visibility)) {
          throw Starlark.errorf(
              "visibility for exported file '%s' declared twice", inputFile.getName());
        }
        if (license != null && inputFile.isLicenseSpecified()) {
          throw Starlark.errorf(
              "licenses for exported file '%s' declared twice", inputFile.getName());
        }

        targetDefinitionContext.setVisibilityAndLicense(
            inputFile, visibility, license != null && license.isSpecified());
      } catch (NameConflictException e) {
        throw Starlark.errorf("%s", e.getMessage());
      }
    }
    return Starlark.NONE;
  }

  @Override
  public String packageName(StarlarkThread thread) throws EvalException {
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFail(thread, "package_name()");
    return targetDefinitionContext.getPackageIdentifier().getPackageFragment().getPathString();
  }

  @Override
  public List<Label> packageDefaultVisibility(StarlarkThread thread) throws EvalException {
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFail(thread, "package_default_visibility()");
    return targetDefinitionContext
        .getPartialPackageArgs()
        .defaultVisibility()
        // Add the package itself to the returned value. This matches the semantics that anything
        // that implicitly uses the default_visibility is also visible to the package.
        .concatWithPackage(targetDefinitionContext.getPackageIdentifier())
        .getDeclaredLabels();
  }

  @Override
  public String repositoryName(StarlarkThread thread) throws EvalException {
    // for legacy reasons, this is prefixed with a single '@'.
    TargetDefinitionContext.fromOrFail(thread, "repository_name()");
    return '@' + repoName(thread);
  }

  @Override
  public String repoName(StarlarkThread thread) throws EvalException {
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFail(thread, "repo_name()");
    return targetDefinitionContext.getPackageIdentifier().getRepository().getName();
  }

  @Override
  public Label packageRelativeLabel(Object input, StarlarkThread thread) throws EvalException {
    // In an initializer, BazelStarlarkContext isn't available, just the label converter.
    LabelConverter labelConverter = thread.getThreadLocal(LabelConverter.class);
    if (labelConverter == null) {
      TargetDefinitionContext targetDefinitionContext =
          TargetDefinitionContext.fromOrFail(thread, "package_relative_label()");
      labelConverter = targetDefinitionContext.getLabelConverter();
    }
    if (input instanceof Label inputLabel) {
      return inputLabel;
    }
    try {
      return labelConverter.convert((String) input);
    } catch (LabelSyntaxException e) {
      throw Starlark.errorf("invalid label in native.package_relative_label: %s", e.getMessage());
    }
  }

  @Override
  public String moduleName(StarlarkThread thread) throws EvalException {
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFail(thread, "module_name()");
    return targetDefinitionContext.getAssociatedModuleName();
  }

  @Override
  public String moduleVersion(StarlarkThread thread) throws EvalException {
    TargetDefinitionContext targetDefinitionContext =
        TargetDefinitionContext.fromOrFail(thread, "module_version()");
    return targetDefinitionContext.getAssociatedModuleVersion();
  }

  /**
   * Returns true if the given attribute of a rule class is generally allowed to be exposed via
   * {@code native.existing_rule()} and {@code native.existing_rules()}.
   *
   * <p>This method makes no attempt to validate that the attribute exists in the rule class.
   *
   * <p>Even if this method returns true, the attribute may still be suppressed if it has a
   * prohibited value (e.g. is of a bad type, or is a select() that cannot be processed).
   */
  private static boolean isPotentiallyExportableAttribute(String attributeName) {
    if (attributeName.isEmpty() || !Character.isAlphabetic(attributeName.charAt(0))) {
      // Do not expose hidden or implicit attributes.
      return false;
    }
    return true;
  }

  /**
   * Converts a target attribute value to a Starlark value for return in {@code
   * native.existing_rule()} or {@code native.existing_rules()}.
   *
   * <p>Any dict values in the result have mutability {@code mu}.
   *
   * <p>Any label values in the result which are inside {@code pkg} (the current package) are
   * rewritten using ":foo" shorthand.
   *
   * @return the value, or null if we don't want to export it to the user.
   */
  @Nullable
  public static Object starlarkifyValue(
      Mutability mu, @Nullable Object val, PackageIdentifier packageIdentifier) {
    // easy cases
    if (val == null) {
      return null;
    }
    if (val.getClass().isAnonymousClass()) {
      // Computed defaults. They will be represented as
      // "deprecation": com.google.devtools.build.lib.analysis.BaseRuleClasses$2@6960884a,
      // Filter them until we invent something more clever.
      return null;
    }

    return switch (val) {
      case Boolean b -> b;
      case String s -> s;
      case StarlarkInt i -> i;
      case TriState triState ->
          switch (triState) {
            case AUTO -> StarlarkInt.of(-1);
            case YES -> StarlarkInt.of(1);
            case NO -> StarlarkInt.of(0);
          };
      case Label l when l.getPackageIdentifier().equals(packageIdentifier) -> ":" + l.getName();
      case Label l when l.getRepository().equals(packageIdentifier.getRepository()) ->
          "//" + l.getPackageFragment().getPathString() + ":" + l.getName();
      case Label l -> l.getUnambiguousCanonicalForm();
      case List<?> list -> {
        List<Object> l = new ArrayList<>();
        for (Object o : list) {
          Object elt = starlarkifyValue(mu, o, packageIdentifier);
          if (elt == null) {
            continue;
          }
          l.add(elt);
        }

        yield Tuple.copyOf(l);
      }
      case Map<?, ?> map -> {
        Dict.Builder<Object, Object> m = Dict.builder();
        for (Map.Entry<?, ?> e : map.entrySet()) {
          Object key = starlarkifyValue(mu, e.getKey(), packageIdentifier);
          Object mapVal = starlarkifyValue(mu, e.getValue(), packageIdentifier);

          if (key == null || mapVal == null) {
            continue;
          }

          m.put(key, mapVal);
        }
        yield m.build(mu);
      }
      case BuildType.SelectorList<?> selectorList -> {
        List<Object> selectors = new ArrayList<>();
        for (BuildType.Selector<?> selector : selectorList.getSelectors()) {
          var m = ImmutableMap.builderWithExpectedSize(selector.getNumEntries());
          selector.forEach(
              (label, rawValue) -> {
                // BuildType.Selector constructor transforms `None` values of selector branches into
                // Java nulls if the selector original type's default value is null. We need to
                // reverse this transformation.
                Object mapVal =
                    rawValue == null && selector.getOriginalType().getDefaultValue() == null
                        ? Starlark.NONE
                        : starlarkifyValue(mu, rawValue, packageIdentifier);
                if (mapVal != null) {
                  // Preserve labels in select keys as such instead of prettifying them to strings -
                  // selects can't be inspected directly (ignoring their string representation) and
                  // the conversion risks resolving the label in a different context.
                  m.put(label, mapVal);
                }
              });
          var selectorDict = m.buildKeepingLast();
          if (!selectorDict.isEmpty()) {
            selectors.add(new SelectorValue(selectorDict, selector.getNoMatchError()));
          }
        }
        if (selectors.isEmpty()) {
          yield null;
        }
        try {
          yield SelectorList.of(selectors);
        } catch (EvalException e) {
          yield null;
        }
      }
      // License is deprecated as a Starlark type, so omit this type from Starlark values
      // to avoid exposing these objects, even though they are technically StarlarkValue.
      case License license -> null;
      case StarlarkValue starlarkValue -> starlarkValue;
      // Cannot represent as a Starlark value.
      default -> null;
    };
  }

  @Override
  public Sequence<?> subpackages(
      Sequence<?> include, Sequence<?> exclude, boolean allowEmpty, StarlarkThread thread)
      throws EvalException, InterruptedException {
    Package.AbstractBuilder pkgBuilder =
        Package.AbstractBuilder.fromOrFailAllowBuildOnly(thread, "subpackages()");

    List<String> includes = Types.STRING_LIST.convert(include, "'subpackages' argument");
    List<String> excludes = Types.STRING_LIST.convert(exclude, "'subpackages' argument");

    List<String> matches =
        runGlobOperation(
            pkgBuilder, thread, includes, excludes, Globber.Operation.SUBPACKAGES, allowEmpty);
    if (!matches.isEmpty()) {
      try {
        matches.sort(naturalOrder());
      } catch (UnsupportedOperationException e) {
        matches = ImmutableList.sortedCopyOf(naturalOrder(), matches);
      }
    }
    return StarlarkList.copyOf(thread.mutability(), matches);
  }

  private List<String> runGlobOperation(
      Package.AbstractBuilder pkgBuilder,
      StarlarkThread thread,
      List<String> includes,
      List<String> excludes,
      Globber.Operation operation,
      boolean allowEmpty)
      throws EvalException, InterruptedException {
    Semaphore cpuSemaphore = pkgBuilder.getCpuBoundSemaphore();
    try {
      if (cpuSemaphore != null) {
        // Throwing exceptions inside the try block before this release could lead to the semaphore
        // being acquired more times than it is released.
        cpuSemaphore.release();
      }
      Globber.Token globToken =
          pkgBuilder.getGlobber().runAsync(includes, excludes, operation, allowEmpty);
      return pkgBuilder.getGlobber().fetchUnsorted(globToken);
    } catch (IOException e) {
      String errorMessage =
          String.format(
              "error globbing [%s]%s op=%s: %s",
              Joiner.on(", ").join(includes),
              excludes.isEmpty() ? "" : " - [" + Joiner.on(", ").join(excludes) + "]",
              operation,
              e.getMessage());
      Location loc = thread.getCallerLocation();
      Event error =
          switch (e) {
            case DetailedIOException detailed ->
                Package.errorWithDetailedExitCode(
                    loc, errorMessage, detailed.getDetailedExitCode());
            case FileSymlinkException symlink ->
                Package.error(loc, errorMessage, Code.EVAL_GLOBS_SYMLINK_ERROR);
            // If there are other IOExceptions that can result from user error, they should be
            // tested for here. Currently, FileNotFoundException is not one of those, because globs
            // only encounter that error in the presence of an inconsistent filesystem.
            default -> Package.error(loc, errorMessage, Code.GLOB_IO_EXCEPTION);
          };
      DetailedExitCode detailedExitCode = error.getProperty(DetailedExitCode.class);
      Level logLevel =
          detailedExitCode != null && !detailedExitCode.getExitCode().isInfrastructureFailure()
              ? Level.INFO
              : Level.WARNING;
      logger.at(logLevel).withCause(e).log(
          "Exception processing includes=%s, excludes=%s)", includes, excludes);
      pkgBuilder.getLocalEventHandler().handle(error);
      pkgBuilder.setIOException(e, errorMessage, detailedExitCode);
      return ImmutableList.of();
    } catch (BadGlobException e) {
      throw new EvalException(e);
    } finally {
      if (cpuSemaphore != null) {
        cpuSemaphore.acquire();
      }
    }
  }
}
