// Copyright 2021 The Bazel Authors. All rights reserved.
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

import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableTable;
import com.google.devtools.build.docgen.annot.DocCategory;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.bazel.repository.downloader.DownloadManager;
import com.google.devtools.build.lib.bazel.repository.starlark.StarlarkBaseExternalContext;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput;
import com.google.devtools.build.lib.runtime.ProcessWrapper;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import java.util.Optional;
import javax.annotation.Nullable;
import net.starlark.java.annot.Param;
import net.starlark.java.annot.ParamType;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.eval.Dict;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.NoneType;
import net.starlark.java.eval.Sequence;
import net.starlark.java.eval.StarlarkList;
import net.starlark.java.eval.StarlarkSemantics;

/** The Starlark object passed to the implementation function of module extensions. */
@StarlarkBuiltin(
    name = "module_ctx",
    category = DocCategory.BUILTIN,
    doc =
        "The context of the module extension containing helper functions and information about"
            + " pertinent tags across the dependency graph. You get a module_ctx object as an"
            + " argument to the <code>implementation</code> function when you create a module"
            + " extension.")
public class ModuleExtensionContext extends StarlarkBaseExternalContext {
  private final ModuleExtensionId extensionId;
  private final StarlarkList<StarlarkBazelModule> modules;
  @Nullable private final StarlarkBazelModule definingModule;
  private final Facts facts;
  private final boolean rootModuleHasNonDevDependency;

  protected ModuleExtensionContext(
      Path workingDirectory,
      BlazeDirectories directories,
      Environment env,
      ImmutableMap<String, String> repoEnv,
      ImmutableMap<String, String> nonstrictRepoEnv,
      DownloadManager downloadManager,
      double timeoutScaling,
      @Nullable ProcessWrapper processWrapper,
      StarlarkSemantics starlarkSemantics,
      @Nullable RepositoryRemoteExecutor remoteExecutor,
      ModuleExtensionId extensionId,
      StarlarkList<StarlarkBazelModule> modules,
      @Nullable StarlarkBazelModule definingModule,
      Facts facts,
      boolean rootModuleHasNonDevDependency,
      ImmutableMap<String, Optional<String>> staticEnvVars,
      ImmutableTable<RepositoryName, String, RepositoryName> staticRepoMappingEntries) {
    super(
        workingDirectory,
        directories,
        env,
        repoEnv,
        nonstrictRepoEnv,
        downloadManager,
        timeoutScaling,
        processWrapper,
        starlarkSemantics,
        ModuleExtensionEvaluationProgress.moduleExtensionEvaluationContextString(extensionId),
        remoteExecutor,
        /* allowWatchingPathsOutsideWorkspace= */ false);
    this.extensionId = extensionId;
    this.modules = modules;
    this.definingModule = definingModule;
    this.facts = facts;
    this.rootModuleHasNonDevDependency = rootModuleHasNonDevDependency;
    // Record inputs to the extension that are known prior to evaluation.
    RepoRecordedInput.EnvVar.wrap(staticEnvVars)
        .forEach((input, value) -> recordInputWithValue(input, value.orElse(null)));
    repoMappingRecorder.record(staticRepoMappingEntries);
  }

  @Override
  protected boolean shouldDeleteWorkingDirectoryOnClose(boolean successful) {
    // The contents of the working directory are purely ephemeral, only the repos instantiated by
    // the extension are considered its results.
    return true;
  }

  @Override
  public boolean isRemotable() {
    // Maybe we can some day support remote execution, but not today.
    return false;
  }

  @Override
  protected ImmutableMap<String, String> getRemoteExecProperties() {
    return ImmutableMap.of();
  }

  @StarlarkMethod(
      name = "modules",
      structField = true,
      doc =
          "A list of all the Bazel modules in the external dependency graph that use this module "
              + "extension, each of which is a <a href=\"../builtins/bazel_module.html\">"
              + "bazel_module</a> object that exposes all the tags it specified for this extension."
              + " The iteration order of this dictionary is guaranteed to be the same as"
              + " breadth-first search starting from the root module.")
  public StarlarkList<StarlarkBazelModule> getModules() {
    return modules;
  }

  @StarlarkMethod(
      name = "root_module",
      structField = true,
      allowReturnNones = true,
      doc =
          """
          The <a href="../builtins/bazel_module.html">bazel_module</a> object for the root \
          module if it uses this module extension, or <code>None</code> otherwise. If not \
          <code>None</code>, this is the same object as the first element of \
          <a href="#modules"><code>modules</code></a>.
          """)
  @Nullable
  public StarlarkBazelModule getRootModule() {
    if (modules.isEmpty() || !modules.get(0).isRoot()) {
      return null;
    }
    return modules.get(0);
  }

  @StarlarkMethod(
      name = "defining_module",
      structField = true,
      allowReturnNones = true,
      doc =
          """
          The <a href="../builtins/bazel_module.html">bazel_module</a> object for the module \
          whose repository contains the <code>.bzl</code> file that defines this module \
          extension, or <code>None</code> if that module does not itself use the extension. \
          The module is identified by its repository, not by its name, so this also works \
          when the extension is used under a different apparent name or with \
          <code>multiple_version_override</code>.
          """)
  @Nullable
  public StarlarkBazelModule getDefiningModule() {
    return definingModule;
  }

  @StarlarkMethod(
      name = "facts",
      structField = true,
      doc =
          """
          The JSON-like dict returned by a previous execution of this extension in the `facts`
          parameter of [`extension_metadata`](../builtins/module_ctx#extension_metadata) or else
          `{}`.
          This is useful for extensions that want to preserve universally true facts such as the
          hashes of artifacts in an immutable repository.
          Note that the returned value may have been created by a different version of the
          extension, which may have used a different schema.
          """)
  public Facts getFacts() {
    return facts;
  }

  @StarlarkMethod(
      name = "is_dev_dependency",
      doc =
          "Returns whether the given tag was specified on the result of a <a "
              + "href=\"../globals/module.html#use_extension\">use_extension</a> call with "
              + "<code>devDependency = True</code>.",
      parameters = {
        @Param(
            name = "tag",
            doc =
                "A tag obtained from <a"
                    + " href=\"../builtins/bazel_module.html#tags\">bazel_module.tags</a>.",
            allowedTypes = {@ParamType(type = TypeCheckedTag.class)})
      })
  public boolean isDevDependency(TypeCheckedTag tag) {
    return tag.isDevDependency();
  }

  @StarlarkMethod(
      name = "tag_sort_key",
      doc =
          """
          Returns an opaque <code>sort_key</code> object for the given tag, which can be compared \
          with other <code>sort_key</code> objects to determine the relative order of tags, even \
          across tag classes. Tags are ordered by their position within a module file and by the \
          BFS ordering of modules in the dependency graph. This can be used with \
          <code>sorted()</code> to recover the original order of tags: \
          <code>sorted(tags, key=lambda tag: module_ctx.tag_sort_key(tag))</code>
          """,
      parameters = {
        @Param(
            name = "tag",
            doc =
                "A tag obtained from <a"
                    + " href=\"../builtins/bazel_module.html#tags\">bazel_module.tags</a>.",
            allowedTypes = {@ParamType(type = TypeCheckedTag.class)})
      })
  public Object getTagSortKey(TypeCheckedTag tag) {
    return tag.getSortKey();
  }

  @StarlarkMethod(
      name = "is_isolated",
      doc =
          "Whether this particular usage of the extension had <code>isolate = True</code> "
              + "specified and is thus isolated from all other usages."
              + "<p>This field is currently experimental and only available with the flag "
              + "<code>--experimental_isolated_extension_usages</code>.",
      structField = true,
      enableOnlyWithFlag = "-experimental_isolated_extension_usages")
  public boolean isIsolated() {
    return extensionId.isolationKey().isPresent();
  }

  @StarlarkMethod(
      name = "root_module_has_non_dev_dependency",
      doc = "Whether the root module uses this extension as a non-dev dependency.",
      structField = true)
  public boolean rootModuleHasNonDevDependency() {
    return rootModuleHasNonDevDependency;
  }

  @StarlarkMethod(
      name = "extension_metadata",
      doc =
          "Constructs an opaque object that can be returned from the module extension's"
              + " implementation function to provide metadata about the repositories generated by"
              + " the extension to Bazel.",
      parameters = {
        @Param(
            name = "root_module_direct_deps",
            doc =
                "The repositories that the extension considers to be direct dependencies of the"
                    + " root module. Can be specified as either a list of repository names or a"
                    + " dict mapping module-local names to extension-exported names.<p>When"
                    + " specified as a <b>list</b> (e.g., <code>[\"foo\", \"bar\"]</code>), the"
                    + " repository names are used as-is in both the extension and the module.<p>"
                    + " When specified as a <b>dict</b> (e.g., <code>{\"my_foo\": \"ext_foo\"}"
                    + "</code>), the keys are the names used in the root module's"
                    + " <code>use_repo</code> calls, and the values are the names of the"
                    + " repositories created by the extension. This allows the root module to"
                    + " import repositories under different names than those created by the"
                    + " extension. Dict values may contain <code>{name}</code> and"
                    + " <code>{version}</code>, which expand to the root module's name and"
                    + " normalized version. If the root module doesn't specify a name or"
                    + " version, the corresponding placeholder expands to an empty string."
                    + " For example, <code>{\"foo\": \"{name}_foo\"}</code>"
                    + " imports the repository with the module name as a prefix."
                    + " <code>bazel mod tidy</code> preserves these placeholders in"
                    + " <code>use_repo</code>. Values must be unique after expansion."
                    + " A key that differs from its value"
                    + " must be a valid Starlark identifier that is not a keyword, since"
                    + " <code>bazel mod tidy</code> passes it to <code>use_repo</code> as a"
                    + " keyword argument.<p>Existing <code>use_repo</code> imports are matched by"
                    + " the name of the repository created by the extension: if the root module"
                    + " already imports a repository under a different name than the key,"
                    + " <code>bazel mod tidy</code> keeps that import as-is rather than renaming"
                    + " it.<p>If the root module imports additional repositories or does"
                    + " not import all of these repositories via <a"
                    + " href=\"../globals/module.html#use_repo\"><code>use_repo</code></a>, Bazel"
                    + " will print a warning when the extension is evaluated, instructing the user"
                    + " to run <code>bazel mod tidy</code> to fix the <code>use_repo</code> calls"
                    + " automatically.<p>If one of <code>root_module_direct_deps</code> and"
                    + " <code>root_module_direct_dev_deps</code> is specified, the other has to be"
                    + " as well. The repositories specified by these two parameters must be"
                    + " disjoint (neither module-local names nor extension-exported names can"
                    + " overlap).<p>Exactly one of <code>root_module_direct_deps</code> and"
                    + " <code>root_module_direct_dev_deps</code> can be set to the special value"
                    + " <code>\"all\"</code>, which is treated as if a list with the names of"
                    + " all repositories generated by the extension was specified as the value. The"
                    + " other one must then be an empty list or dict.",
            positional = false,
            named = true,
            defaultValue = "None",
            allowedTypes = {
              @ParamType(type = Sequence.class, generic1 = String.class),
              @ParamType(type = Dict.class, generic1 = String.class),
              @ParamType(type = String.class),
              @ParamType(type = NoneType.class)
            }),
        @Param(
            name = "root_module_direct_dev_deps",
            doc =
                "The repositories that the extension considers to be direct dev dependencies of"
                    + " the root module. Can be specified as either a list of repository names or a"
                    + " dict mapping module-local names to extension-exported names.<p>When"
                    + " specified as a <b>list</b> (e.g., <code>[\"foo\", \"bar\"]</code>), the"
                    + " repository names are used as-is in both the extension and the module.<p>"
                    + " When specified as a <b>dict</b> (e.g., <code>{\"my_foo\": \"ext_foo\"}"
                    + "</code>), the keys are the names used in the root module's"
                    + " <code>use_repo</code> calls, and the values are the names of the"
                    + " repositories created by the extension. This allows the root module to"
                    + " import repositories under different names than those created by the"
                    + " extension. Dict values may contain <code>{name}</code> and"
                    + " <code>{version}</code>, which expand to the root module's name and"
                    + " normalized version. If the root module doesn't specify a name or"
                    + " version, the corresponding placeholder expands to an empty string."
                    + " For example, <code>{\"foo\": \"{name}_foo\"}</code>"
                    + " imports the repository with the module name as a prefix."
                    + " <code>bazel mod tidy</code> preserves these placeholders in"
                    + " <code>use_repo</code>. Values must be unique after expansion."
                    + " A key that differs from its value"
                    + " must be a valid Starlark identifier that is not a keyword, since"
                    + " <code>bazel mod tidy</code> passes it to <code>use_repo</code> as a"
                    + " keyword argument.<p>Existing <code>use_repo</code> imports are matched by"
                    + " the name of the repository created by the extension: if the root module"
                    + " already imports a repository under a different name than the key,"
                    + " <code>bazel mod tidy</code> keeps that import as-is rather than renaming"
                    + " it.<p>If the root module imports additional repositories or does"
                    + " not import all of these repositories via <a"
                    + " href=\"../globals/module.html#use_repo\"><code>use_repo</code></a> on an"
                    + " extension proxy created with <code><a"
                    + " href=\"../globals/module.html#use_extension\">use_extension</a>(...,"
                    + " dev_dependency = True)</code>, Bazel will print a warning when the"
                    + " extension is evaluated, instructing the user to run"
                    + " <code>bazel mod tidy</code> to fix the <code>use_repo</code> calls"
                    + " automatically.<p>If one of <code>root_module_direct_deps</code> and"
                    + " <code>root_module_direct_dev_deps</code> is specified, the other has to be"
                    + " as well. The repositories specified by these two parameters must be"
                    + " disjoint (neither module-local names nor extension-exported names can"
                    + " overlap).<p>Exactly one of <code>root_module_direct_deps</code> and"
                    + " <code>root_module_direct_dev_deps</code> can be set to the special value"
                    + " <code>\"all\"</code>, which is treated as if a list with the names of"
                    + " all repositories generated by the extension was specified as the value. The"
                    + " other one must then be an empty list or dict.",
            positional = false,
            named = true,
            defaultValue = "None",
            allowedTypes = {
              @ParamType(type = Sequence.class, generic1 = String.class),
              @ParamType(type = Dict.class, generic1 = String.class),
              @ParamType(type = String.class),
              @ParamType(type = NoneType.class)
            }),
        @Param(
            name = "reproducible",
            doc =
                "States that this module extension ensures complete reproducibility, which means "
                    + "that given the same usages, tags, and watched inputs, it will always "
                    + "instantiate the same set of repository rules with the same attributes. "
                    + "Note that the repository rules themselves do not have to be reproducible."
                    + "<p>A reproducible module extension does not result in an entry in the "
                    + "<code>MODULE.bazel.lock</code> file.",
            positional = false,
            named = true,
            defaultValue = "False",
            allowedTypes = {
              @ParamType(type = Boolean.class),
            }),
        @Param(
            name = "facts",
            doc =
                """
                A JSON-like dict that is made available to future executions of this extension via
                the `module_ctx.facts` property.
                This is useful for extensions that want to preserve universally true facts such as
                the hashes of artifacts in an immutable repository.

                Bazel may shallowly merge multiple facts dicts returned by different versions of the
                extension in order to resolve merge conflicts on the MODULE.bazel.lock file, as if
                by applying the `dict.update()` method or the `|` operator in Starlark. Extensions
                should use facts for key-value storage only and ensure that the key uniquely
                determines the value, although perhaps only via additional information and network
                access. An extension can opt out of this merging by providing a dict with a single,
                fixed top-level key and an arbitrary value.

                Note that the value provided here may be read back by a different version of the
                extension, so either include a version number or use a schema that is unlikely to
                result in ambiguities.
                """,
            positional = false,
            named = true,
            defaultValue = "{}",
            allowedTypes = {
              @ParamType(type = Dict.class, generic1 = String.class),
            }),
      })
  public ModuleExtensionMetadata extensionMetadata(
      Object rootModuleDirectDepsUnchecked,
      Object rootModuleDirectDevDepsUnchecked,
      boolean reproducible,
      Object facts)
      throws EvalException {
    return ModuleExtensionMetadata.create(
        rootModuleDirectDepsUnchecked,
        rootModuleDirectDevDepsUnchecked,
        reproducible,
        Dict.cast(facts, String.class, Object.class, "facts"));
  }
}
