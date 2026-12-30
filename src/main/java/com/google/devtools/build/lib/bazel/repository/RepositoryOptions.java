// Copyright 2016 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.bazel.repository;

import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.cmdline.RepositoryNameValidator;
import com.google.devtools.build.lib.util.OptionsUtils;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.common.options.BoolOrEnumConverter;
import com.google.devtools.common.options.Converter;
import com.google.devtools.common.options.Converters;
import com.google.devtools.common.options.Converters.ByteSizeConverter;
import com.google.devtools.common.options.Converters.DurationConverter;
import com.google.devtools.common.options.EnumConverter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionMetadataTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.OptionsParsingException;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import net.starlark.java.eval.EvalException;

/** Command-line options for repositories. */
@OptionsClass
public abstract class RepositoryOptions extends OptionsBase {

  @Option(
      name = "repository_cache",
      oldName = "experimental_repository_cache",
      defaultValue = "null",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      converter = OptionsUtils.PathFragmentConverter.class,
      help =
          """
          Specifies the cache location of the downloaded values obtained
          during the fetching of external repositories. An empty string
          as argument requests the cache to be disabled,
          otherwise the default of `{--output_user_root}/cache/repos/v1` is used.
          """)
  public abstract PathFragment getRepositoryCache();

  @Option(
      name = "repo_contents_cache",
      oldName = "repository_contents_cache",
      oldNameWarning = false,
      defaultValue = "null",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      converter = OptionsUtils.PathFragmentConverter.class,
      help =
          """
          Specifies the location of the repo contents cache, which contains fetched repo
          directories shareable across workspaces. An empty string as argument requests the repo
          contents cache to be disabled, otherwise the default of `{--repository_cache}/contents`
          is used. Note that this means setting `--repository_cache=` would by default disable the
          repo contents cache as well, unless `--repo_contents_cache={some_path}` is also set.
          """)
  public abstract PathFragment getRepoContentsCache();

  @Option(
      name = "repo_contents_cache_gc_max_age",
      defaultValue = "14d",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      converter = DurationConverter.class,
      help =
          """
          Specifies the amount of time an entry in the repo contents cache can stay unused before
          it's garbage collected. If set to zero, only duplicate entries will be garbage collected.
          """)
  public abstract Duration getRepoContentsCacheGcMaxAge();

  @Option(
      name = "repo_contents_cache_gc_max_size",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      converter = ByteSizeConverter.class,
      help =
          """
          Specifies the maximum size of the repo contents cache. The least recently used entries are
          garbage collected until the cache is at most this size, at the end of each command that
          added an entry and whenever the cache is garbage collected after
          --repo_contents_cache_gc_idle_delay. Entries that repos in this output base link, and
          those that a running command or a program started by `bazel run` uses, are kept, and so
          are entries that can't be moved, for example because a file in them is open on Windows.
          The cache can then stay larger. If this server added an entry, the size is checked again
          after each of its commands. A warning is printed if linked entries are the reason. The
          size is the total apparent size of the files in the entries, so each name of a hard-linked
          file, as tar archives can contain, counts in full, but contents that entries share count
          once. Entries of Bazel versions that use the previous layout of the cache count too,
          except while a command uses them. The limit has no effect with --batch. If set to zero,
          the size is not limited.
          """)
  public abstract long getRepoContentsCacheGcMaxSize();

  @Option(
      name = "repo_contents_cache_gc_idle_delay",
      defaultValue = "5m",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      converter = DurationConverter.class,
      help =
          """
          Specifies the amount of time the server must remain idle before garbage collection happens
          to the repo contents cache.
          """)
  public abstract Duration getRepoContentsCacheGcIdleDelay();

  @Option(
      name = "experimental_repo_contents_cache_read_only",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      metadataTags = {OptionMetadataTag.EXPERIMENTAL},
      help =
          """
          If set, the directories and files of repos added to the repo contents cache are made
          read-only, so that writes through `external/<repo>` fail instead of changing the cached
          repo for every workspace that uses the cache. Copies of their files are read-only as
          well, so actions that copy a source file of such a repo and then modify the copy fail.
          File permissions don't restrict root, so processes running as root, as in many CI
          containers, can still write to them. Files with more than one hard link stay writable,
          since the other links share their permissions. Repos from the remote repo contents cache
          aren't made read-only. Has no effect if the cache is on a filesystem without Unix file
          permissions, as on Windows, where repos then use the same cache entries as without this
          flag. Read-only and writable copies of a repo are separate cache entries, so workspaces
          that don't set this flag keep getting writable repos. After a change of the flag, a cached
          repo is switched to an entry that matches it, which is fetched if there is none, the next
          time Bazel checks the repo, for example after a server restart. Garbage collection makes
          read-only entries with identical contents share one copy. To delete the cache by hand,
          run `chmod -R u+w` on it before `rm -rf`.
          """)
  public abstract boolean getRepoContentsCacheReadOnly();

  @Option(
      name = "registry",
      defaultValue = "null",
      allowMultiple = true,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.CHANGES_INPUTS},
      help =
          "Specifies the registries to use to locate Bazel module dependencies. The order is"
              + " important: modules will be looked up in earlier registries first, and only fall"
              + " back to later registries when they're missing from the earlier ones.")
  public abstract List<String> getRegistries();

  @Option(
      name = "watch_registry",
      defaultValue = "null",
      allowMultiple = true,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.CHANGES_INPUTS},
      help =
          "Watches a local file:// registry for changes, so that edits to its files are picked up"
              + " without a shutdown, at the cost of some overhead on every command. The registry"
              + " must also be passed with --registry, e.g."
              + " --registry=file:///path/to/registry --watch_registry=file:///path/to/registry.")
  public abstract List<String> getWatchedRegistries();

  @Option(
      name = "module_mirrors",
      defaultValue = "null",
      converter = Converters.StringToStringListConverter.class,
      allowMultiple = true,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          """
          Specifies URLs under which the source URLs of Bazel modules can be found, in addition
          to and taking precedence over any registry-provided mirror URLs. This flag can be
          specified per-registry using the syntax
          `--module_mirrors=<registry>=<mirror1>[,<mirror2>,...]` (e.g.,
          `--module_mirrors=https://bcr.bazel.build=https://mirror.example.com`). It can also
          be specified as a comma-separated list of mirror URLs that applies to all registries that
          don't have an explicit list (e.g., `--module_mirrors=https://mirror1,https://mirror2`).
          Set this to an empty value to disable the use of any mirrors not specified by the
          registries. Later uses of this flag override earlier ones with the same (or no) registry.
          The default set of mirrors may change over time, but all downloads from mirrors are
          verified by hashes stored in the registry (and thus pinned by the lockfile).
          """)
  public abstract List<Map.Entry<String, List<String>>> getModuleMirrors();

  @Option(
      name = "allow_yanked_versions",
      defaultValue = "null",
      allowMultiple = true,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          """
          Specified the module versions in the form of
          `{module1}@{version1},module2@{version2}` that will be allowed in the resolved
          dependency graph even if they are declared yanked in the registry where they come
          from (if they are not coming from a [`NonRegistryOverride`]).
          Otherwise, yanked versions will cause the resolution to fail. You can also define allowed
          yanked versions with the `BZLMOD_ALLOW_YANKED_VERSIONS` environment variable. You can
          disable this check by using the keyword `all` (not recommended).

          [`NonRegistryOverride`]: https://github.com/bazelbuild/bazel/blob/master/src/main/java/com/google/devtools/build/lib/bazel/bzlmod/NonRegistryOverride.java
          """)
  public abstract List<String> getAllowedYankedVersions();

  @Option(
      name = "experimental_repository_cache_hardlinks",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      help =
          "If set, the repository cache will hardlink the file in case of a"
              + " cache hit, rather than copying. This is intended to save disk space.")
  public abstract boolean getUseHardlinks();

  @Option(
      name = "repository_disable_download",
      oldName = "experimental_repository_disable_download",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      help =
          """
          If set, downloading using `ctx.download{,_and_extract}` is not allowed during repository
          fetching. Note that network access is not completely disabled; ctx.execute could
          still run an arbitrary executable that accesses the Internet.
          """)
  public abstract boolean getDisableDownload();

  @Option(
      name = "experimental_repository_downloader_retries",
      defaultValue = "5",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.UNKNOWN},
      metadataTags = {OptionMetadataTag.EXPERIMENTAL},
      help =
          "The maximum number of attempts to retry a download error. If set to 0, retries are"
              + " disabled.")
  public abstract int getRepositoryDownloaderRetries();

  @Option(
      name = "distdir",
      oldName = "experimental_distdir",
      defaultValue = "null",
      allowMultiple = true,
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      converter = OptionsUtils.PathFragmentConverter.class,
      help =
          "Additional places to search for archives before accessing the network "
              + "to download them.")
  public abstract List<PathFragment> getExperimentalDistdir();

  @Option(
      name = "override_repository",
      defaultValue = "null",
      allowMultiple = true,
      converter = RepositoryOverrideConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          """
          Override a repository with a local path in the form of `{repository name}={path}`,
          where the repository name can be either a canonical name or an apparent name from the
          point of view of the main repository.

          Note that if this is flag is used to override a module's repository, changes to the
          MODULE.bazel file will not be effective if the module is obtained from a registry. Use
          `--override_module` instead to for that purpose.

          If the given path is an absolute path, it will be used as it is. If the given path is a
          relative path, it is relative to the current working directory. If the given path starts
          with `%workspace%`, it is relative to the workspace root, which is the output of `bazel
          info workspace`. If the given path is empty, then remove any previous overrides.
          """)
  public abstract List<RepositoryOverride> getRepositoryOverrides();

  @Option(
      name = "inject_repository",
      defaultValue = "null",
      allowMultiple = true,
      converter = RepositoryInjectionConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          """
          Adds a new repository with a local path in the form of `{repository name}={path}`. This
          only takes effect with `--enable_bzlmod` and is equivalent to adding a
          corresponding `local_repository` to the root module's `MODULE.bazel` file via
          `use_repo_rule`. If the given path is an absolute path, it will be used as it is.
          If the given path is a relative path, it is relative to the current working
          directory. If the given path starts with `%workspace%`, it is relative to the
          workspace root, which is the output of `bazel info workspace`. If the given path
          is empty, then remove any previous injections.
          """)
  public abstract List<RepositoryInjection> getRepositoryInjections();

  @Option(
      name = "override_module",
      defaultValue = "null",
      allowMultiple = true,
      converter = ModuleOverrideConverter.class,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          """
          Override a module with a local path in the form of `{module name}={path}`. If the given
          path is an absolute path, it will be used as it is. If the given path is a
          relative path, it is relative to the current working directory. If the given path
          starts with `%workspace%`, it is relative to the workspace root, which is the
          output of `bazel info workspace`. If the given path is empty, then remove any
          previous overrides.
          """)
  public abstract List<ModuleNameAndPath> getModuleOverrides();

  @Option(
      name = "inject_module",
      defaultValue = "null",
      allowMultiple = true,
      converter = ModuleInjectionConverter.class,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          """
          Adds a new module with a local path in the form of `{module name}={path}`. This is
          equivalent to adding a `bazel_dep` on the module (with a repository name equal to the
          module name) together with a corresponding `local_path_override` to the root module's
          `MODULE.bazel` file, except that the override still applies when `--ignore_dev_dependency`
          is set (overrides in `MODULE.bazel` are normally ignored in that case). If the given path
          is an absolute path, it will be used as it is. If the given path is a relative path, it is
          relative to the current working directory. If the given path starts with `%workspace%`, it
          is relative to the workspace root, which is the output of `bazel info workspace`. If the
          given path is empty, then remove any previous injections. Use `--override_module` instead
          to override a module that is already in the dependency graph.
          """)
  public abstract List<ModuleNameAndPath> getModuleInjections();

  @Option(
      name = "experimental_scale_timeouts",
      defaultValue = "1.0",
      documentationCategory = OptionDocumentationCategory.BAZEL_CLIENT_OPTIONS,
      effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
      metadataTags = {OptionMetadataTag.EXPERIMENTAL},
      help =
          "Scale all timeouts in Starlark repository rules by this factor."
              + " In this way, external repositories can be made working on machines"
              + " that are slower than the rule author expected, without changing the"
              + " source code")
  public abstract double getExperimentalScaleTimeouts();

  @Option(
      name = "downloader_config",
      oldName = "experimental_downloader_config",
      allowMultiple = true,
      defaultValue = "null",
      documentationCategory = OptionDocumentationCategory.REMOTE,
      effectTags = {OptionEffectTag.UNKNOWN},
      converter = OptionsUtils.PathFragmentConverter.class,
      help =
          """
          Specify a file to configure the remote downloader with.

          This file consists of directives, one per line, that adjust how the
          Bazel downloader acts. The directives are: `allow`, `block`, `rewrite`,
          and `all_blocked_message`. The directives are applied in the order
          `rewrite, allow, block`.

          Comments are allowed and must be on their own line (no trailing comments)
          and preceded by a `#`. Example: `# evil.com is known to host malicious code`

          The `allow` and `block` directives take a host name as an argument. For
          example: `block mvnrepository.com.example` or `allow github.com.example`. The given host
          and all subdomains will be allowed or blocked. Do not include the URL
          scheme (`http://` or `https://`). You can block all hosts with the `*`
          wildcard: `block *`.

          The `rewrite` directive takes two regex patterns: the first to match a URL
          and the second to substitute matched URLs with. For example, `rewrite
          github.com.example/bazel-contrib/rules_python/releases/download/(.*)/(.*)
          mycorp.example/rules_python_mirror/$1/$2` will cause the downloader
          to access `mycorp.example/rules_python_mirror` whenever attempting
          to download rules_python from example.com. The substitute URL supports
          back-references starting from `$1`. It is possible for multiple
          `rewrite` directives for the same matched URL to be provided, and in
          this case multiple URLs will be returned and tried sequentially. Do not
          include the URL scheme (`http://` or `https://`) in the patterns.

          The `all_blocked_message` directive allows you to customize the message
          that is shown when the rewriter is configured to block all URLs for
          a particular resource. This directive can only be given once, and the
          message must exist on a single line. Example: `all_blocked_message
          Hey, I think the downloader config is wrong. Bummer!`.

          Note that it is not possible to directly block a particular path for
          a given host while still allowing other paths on the host. This can be
          worked around by rewrite the path to a blocked host:

          ```
          block dummy_host.invalid
          rewrite example.com/bar/.* dummy_host.invalid
          ```

          An example config may look like:

          ```
          all_blocked_message See example.com/blocked-bazel-fetches for more information.
          block mvnrepository.com.example
          block maven-central.storage.googleapis.com.example

          # See internal doc id1234 for why gitblit is blocked
          block gitblit.github.com.example
          rewrite repo.maven.apache.org.example/maven2/(.*) artifacts.mycorp.example/libs-release/$1

          # Use our GCS bucket for rules_python
          rewrite github.com.example/bazel-contrib/rules_python/releases/download/(.*)/(.*) mycorp.example/rules_python_mirror/$1/$2
          ```

          See also: [Insulating Builds from the Internet]

          [Insulating Builds from the Internet]: https://bazel.build/external/faq#how-do-i-insulate-my-builds-from-the-internet
          """)
  public abstract List<PathFragment> getDownloaderConfigs();

  @Option(
      name = "ignore_dev_dependency",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          """
          If true, Bazel ignores `bazel_dep`, `use_extension`, and `include` declared as
          `dev_dependency` in the `MODULE.bazel` of the root module. Note that these dev
          dependencies are always ignored in the `MODULE.bazel` if it is not the root module,
          regardless of the value of this flag.
          """)
  public abstract boolean getIgnoreDevDependency();

  @Option(
      name = "check_direct_dependencies",
      defaultValue = "warning",
      converter = CheckDirectDepsMode.Converter.class,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          "Check if the direct `bazel_dep` dependencies declared in the root module are the same"
              + " versions you get in the resolved dependency graph. Valid values are `off` to"
              + " disable the check, `warning` to print a warning when mismatch detected or `error`"
              + " to escalate it to a resolution failure.")
  public abstract CheckDirectDepsMode getCheckDirectDependencies();

  @Option(
      name = "experimental_check_external_repository_files",
      defaultValue = "true",
      documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Check for modifications to files in external repositories. Consider setting "
              + "this flag to false if you don't expect these files to change outside of bazel "
              + "since it will speed up subsequent runs as they won't have to check a "
              + "previous run's cache.")
  public abstract boolean getCheckExternalRepositoryFiles();

  @Option(
      name = "check_bazel_compatibility",
      defaultValue = "error",
      converter = BazelCompatibilityMode.Converter.class,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          "Check bazel version compatibility of Bazel modules. Valid values are `error` to escalate"
              + " it to a resolution failure, `off` to disable the check, or `warning` to print a"
              + " warning when mismatch detected.")
  public abstract BazelCompatibilityMode getBazelCompatibilityMode();

  @Option(
      name = "incompatible_require_repo_extension_metadata",
      defaultValue = "false",
      converter = RequireRepoExtensionMetadataMode.Converter.class,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      metadataTags = {OptionMetadataTag.INCOMPATIBLE_CHANGE},
      help =
          "Require repository rules and module extensions to return explicit metadata. Valid values"
              + " are `false` to disable the check, `all` to require metadata everywhere, or `root`"
              + " to require metadata only for repo rules and extensions defined in the root"
              + " module.")
  public abstract RequireRepoExtensionMetadataMode getRequireRepoExtensionMetadata();

  @Option(
      name = "lockfile_mode",
      converter = LockfileMode.Converter.class,
      defaultValue = "update",
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          "Specifies how and whether or not to use the lockfile. Valid values are `update` to"
              + " use the lockfile and update it if there are changes, `refresh` to additionally"
              + " refresh mutable information (yanked versions and previously missing modules)"
              + " from remote registries from time to time, `error` to use the lockfile but throw"
              + " an error if needed information is not up-to-date (superfluous entries that the"
              + " current resolution does not consult are ignored, not reported), or `off` to"
              + " neither read from or write to the lockfile.")
  public abstract LockfileMode getLockfileMode();

  @Option(
      name = "vendor_dir",
      defaultValue = "null",
      converter = OptionsUtils.PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.BZLMOD,
      effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
      help =
          "Specifies the directory that should hold the external repositories in vendor mode, "
              + "whether for the purpose of fetching them into it or using them while building. "
              + "The path can be specified as either an absolute path or a path relative to the "
              + "workspace directory.")
  public abstract PathFragment getVendorDirectory();

  /** An enum for specifying different modes for checking direct dependency accuracy. */
  public enum CheckDirectDepsMode {
    OFF, // Don't check direct dependency accuracy.
    WARNING, // Print warning when mismatch.
    ERROR; // Throw an error when mismatch.

    /** Converts to {@link CheckDirectDepsMode}. */
    public static class Converter extends EnumConverter<CheckDirectDepsMode> {
      public Converter() {
        super(CheckDirectDepsMode.class, "direct deps check mode");
      }
    }
  }

  /** An enum for specifying different modes for bazel compatibility check. */
  public enum BazelCompatibilityMode {
    ERROR, // Check and throw an error when mismatched.
    WARNING, // Print warning when mismatched.
    OFF; // Don't check bazel version compatibility.

    /** Converts to {@link BazelCompatibilityMode}. */
    public static class Converter extends EnumConverter<BazelCompatibilityMode> {
      public Converter() {
        super(BazelCompatibilityMode.class, "Bazel compatibility check mode");
      }
    }
  }

  /** An enum for specifying when repo and extension metadata is required. */
  public enum RequireRepoExtensionMetadataMode {
    FALSE, // Don't require metadata.
    ALL, // Require metadata everywhere.
    ROOT; // Require metadata for repo rules and extensions defined in the root module.

    @Override
    public String toString() {
      return switch (this) {
        case FALSE -> "false";
        case ALL -> "all";
        case ROOT -> "root";
      };
    }

    /** Converts to {@link RequireRepoExtensionMetadataMode}. */
    public static class Converter extends BoolOrEnumConverter<RequireRepoExtensionMetadataMode> {
      public Converter() {
        super(
            RequireRepoExtensionMetadataMode.class,
            "repo extension metadata mode",
            RequireRepoExtensionMetadataMode.ALL,
            RequireRepoExtensionMetadataMode.FALSE);
      }
    }
  }

  /** An enum for specifying how to use the lockfile. */
  public enum LockfileMode {
    OFF, // Don't use the lockfile at all.
    UPDATE, // Update the lockfile wh
    REFRESH,
    ERROR; // Throw an error when it mismatc

    /** Converts to {@link LockfileMode}. */
    public static class Converter extends EnumConverter<LockfileMode> {
      public Converter() {
        super(LockfileMode.class, "Lockfile mode");
      }
    }
  }

  /**
   * Converts from an equals-separated pair of strings into RepositoryName->PathFragment mapping.
   */
  public static class RepositoryOverrideConverter
      extends Converter.Contextless<RepositoryOverride> {

    @Override
    public RepositoryOverride convert(String input) throws OptionsParsingException {
      String[] pieces = input.split("=", 2);
      if (pieces.length != 2) {
        throw new OptionsParsingException(
            "Repository overrides must be of the form 'repository-name=path'", input);
      }
      OptionsUtils.PathFragmentConverter pathConverter = new OptionsUtils.PathFragmentConverter();
      PathFragment path = pathConverter.convert(pieces[1]);
      try {
        if (RepositoryName.isApparent(pieces[0])) {
          RepositoryName.validateUserProvidedRepoName(pieces[0]);
        } else {
          var unused = RepositoryName.create(pieces[0]);
        }
        return new RepositoryOverride(pieces[0], path);
      } catch (LabelSyntaxException | EvalException e) {
        throw new OptionsParsingException("Invalid repository name given to override", input, e);
      }
    }

    @Override
    public String getTypeDescription() {
      return "an equals-separated mapping of repository name to path";
    }
  }

  /**
   * Converts from an equals-separated pair of strings into RepositoryName->PathFragment mapping.
   */
  public static class RepositoryInjectionConverter
      extends Converter.Contextless<RepositoryInjection> {

    @Override
    public RepositoryInjection convert(String input) throws OptionsParsingException {
      String[] pieces = input.split("=", 2);
      if (pieces.length != 2) {
        throw new OptionsParsingException(
            "Repository injections must be of the form 'repository-name=path'", input);
      }
      OptionsUtils.PathFragmentConverter pathConverter = new OptionsUtils.PathFragmentConverter();
      PathFragment path = pathConverter.convert(pieces[1]);
      try {
        RepositoryName.validateUserProvidedRepoName(pieces[0]);
        return new RepositoryInjection(pieces[0], path);
      } catch (EvalException e) {
        throw new OptionsParsingException("Invalid repository name given to inject", input, e);
      }
    }

    @Override
    public String getTypeDescription() {
      return "an equals-separated mapping of repository name to path";
    }
  }

  /** Converts from an equals-separated pair of strings into ModuleName->PathFragment mapping. */
  public static class ModuleOverrideConverter extends Converter.Contextless<ModuleNameAndPath> {

    @Override
    public ModuleNameAndPath convert(String input) throws OptionsParsingException {
      return parseModuleNameAndPath(input, "Module overrides");
    }

    @Override
    public String getTypeDescription() {
      return "an equals-separated mapping of module name to path";
    }
  }

  /**
   * Converts from an equals-separated pair of strings into ModuleName->PathFragment mapping, for
   * modules injected into the root module.
   */
  public static class ModuleInjectionConverter extends Converter.Contextless<ModuleNameAndPath> {

    @Override
    public ModuleNameAndPath convert(String input) throws OptionsParsingException {
      return parseModuleNameAndPath(input, "Module injections");
    }

    @Override
    public String getTypeDescription() {
      return "an equals-separated mapping of module name to path";
    }
  }

  /**
   * Parses {@code input} of the form {@code module-name=path}, using {@code kind} (e.g. "Module
   * overrides") to describe the flag in error messages.
   */
  private static ModuleNameAndPath parseModuleNameAndPath(String input, String kind)
      throws OptionsParsingException {
    String[] pieces = input.split("=", 2);
    if (pieces.length != 2) {
      throw new OptionsParsingException(kind + " must be of the form 'module-name=path'", input);
    }

    String error = RepositoryNameValidator.validateModuleName(pieces[0]);
    if (error != null) {
      throw new OptionsParsingException(
          String.format("invalid module name '%s': %s", pieces[0], error));
    }

    OptionsUtils.PathFragmentConverter pathConverter = new OptionsUtils.PathFragmentConverter();
    PathFragment path = pathConverter.convert(pieces[1]);
    return new ModuleNameAndPath(pieces[0], path);
  }

  /** A repository override, represented by a name and an absolute path to a repository. */
  public record RepositoryOverride(String repositoryName, PathFragment path) {}

  /**
   * A repository injected into the scope of the root module, represented by a name and an absolute
   * path to a repository.
   */
  public record RepositoryInjection(String apparentName, PathFragment path) {}

  /** A module name and a local path to it, as given to --override_module or --inject_module. */
  public record ModuleNameAndPath(String moduleName, PathFragment path) {}
}
