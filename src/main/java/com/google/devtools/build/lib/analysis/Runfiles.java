// Copyright 2018 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.analysis;

import static com.google.devtools.build.lib.actions.ActionKeyContext.describeNestedSetFingerprint;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Interner;
import com.google.common.collect.Iterables;
import com.google.common.collect.Maps;
import com.google.common.collect.Streams;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.CommandLineItem;
import com.google.devtools.build.lib.actions.RunfilesLayout;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.collect.nestedset.Depset;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.concurrent.BlazeInterners;
import com.google.devtools.build.lib.concurrent.ThreadSafety.Immutable;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.SerializationConstant;
import com.google.devtools.build.lib.starlarkbuildapi.RunfilesApi;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.util.ArrayDeque;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.UUID;
import javax.annotation.Nullable;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Printer;
import net.starlark.java.eval.Sequence;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.StarlarkThread;

/**
 * An object that encapsulates runfiles. Conceptually, the runfiles are a map of paths to files,
 * forming a symlink tree.
 *
 * <p>In order to reduce memory consumption, this map is not explicitly stored here, but instead as
 * a combination of three parts: artifacts placed at their output-dir-relative paths, source tree
 * symlinks and root symlinks (outside of the source tree).
 */
@Immutable
public final class Runfiles implements RunfilesApi {

  private static class DummyEmptyFilesSupplier implements EmptyFilesSupplier {
    private static final UUID GUID = UUID.fromString("36437db7-820b-4386-85b4-f7205a2018ae");

    private DummyEmptyFilesSupplier() {}

    @Override
    public Iterable<PathFragment> getExtraPaths(Set<PathFragment> manifestPaths) {
      return ImmutableList.of();
    }

    @Override
    public void fingerprint(Fingerprint fp) {
      fp.addUUID(GUID);
    }
  }

  @SerializationConstant @VisibleForSerialization
  static final EmptyFilesSupplier DUMMY_EMPTY_FILES_SUPPLIER = new DummyEmptyFilesSupplier();

  // It is important to declare this *after* the DUMMY_SYMLINK_EXPANDER to avoid NPEs
  public static final Runfiles EMPTY = new Builder().build();

  private static final PathFragment REPO_MAPPING_PATH_FRAGMENT =
      PathFragment.create("_repo_mapping");

  private static final PathFragment WORKSPACE =
      PathFragment.create(LabelConstants.MAIN_REPO_DIR_NAME);

  private static final CommandLineItem.ExceptionlessMapFn<SymlinkEntry>
      SYMLINK_ENTRY_ABSOLUTE_PATH_MAP_FN =
          (symlink, args) -> {
            args.accept(symlink.getPathString());
            args.accept(symlink.getArtifact().getPath().getPathString());
          };

  private static final CommandLineItem.ExceptionlessMapFn<SymlinkEntry>
      SYMLINK_ENTRY_EXEC_PATH_MAP_FN =
          (symlink, args) -> {
            args.accept(symlink.getPathString());
            args.accept(symlink.getArtifact().getExecPathString());
          };

  private static final CommandLineItem.ExceptionlessMapFn<Artifact>
      RUNFILES_AND_ABSOLUTE_PATH_MAP_FN =
          (artifact, args) -> {
            args.accept(artifact.getRunfilesPathString());
            args.accept(artifact.getPath().getPathString());
          };

  private static final CommandLineItem.ExceptionlessMapFn<Artifact> RUNFILES_AND_EXEC_PATH_MAP_FN =
      (artifact, args) -> {
        args.accept(artifact.getRunfilesPathString());
        args.accept(artifact.getExecPathString());
      };

  private static final Interner<PathFragment> workspacePathInterner =
      BlazeInterners.newWeakInterner();

  /**
   * The artifacts that should be present in the runfiles directory.
   *
   * <p>This collection may not include any runfiles trees. These artifacts will be placed at a
   * location that corresponds to the output-dir-relative path of each artifact. It's possible for
   * several artifacts to have the same output-dir-relative path, in which case the last one will
   * win.
   */
  private final NestedSet<Artifact> artifacts;

  /**
   * A map of symlinks that should be present in the runfiles directory. In general, the symlink can
   * be determined from the artifact by using the output-dir-relative path, so this should only be
   * used for cases where that isn't possible.
   *
   * <p>This may include runfiles symlinks from the root of the runfiles tree.
   */
  private final NestedSet<SymlinkEntry> symlinks;

  /**
   * A map of symlinks that should be present above the runfiles directory. These are useful for
   * certain rule types like AppEngine apps which have root level config files outside of the
   * regular source tree.
   */
  private final NestedSet<SymlinkEntry> rootSymlinks;

  /**
   * A nested set of all artifacts that this Runfiles entry contains symlinks to, including those at
   * their non-canonical locations which are in {@code symlinks} and {@code rootSymlinks}.
   *
   * <p>Computed on first access, possibly during the analysis of another target, so it is created
   * without an owner and is not serialized (see {@link NestedSetBuilder#buildUnowned}).
   */
  private transient NestedSet<Artifact> allArtifacts;

  /**
   * Interface used for adding empty files to the runfiles at the last minute. Mainly to support
   * python-related rules adding __init__.py files.
   */
  public interface EmptyFilesSupplier {
    /** Calculate additional empty files to add based on the existing manifest paths. */
    Iterable<PathFragment> getExtraPaths(Set<PathFragment> manifestPaths);

    void fingerprint(Fingerprint fingerprint);
  }

  /** Generates extra (empty file) inputs. */
  private final EmptyFilesSupplier emptyFilesSupplier;

  /**
   * Behavior upon finding a conflict between two runfile entries. A conflict means that two
   * different artifacts have the same runfiles path specified.  For example, adding artifact
   * "a.foo" at path "bar" when there is already an artifact "b.foo" at path "bar".  The policies
   * are ordered from least strict to most strict.
   *
   * <p>Note that conflicts are found relatively late, when the manifest file is created, not when
   * the symlinks are added to runfiles.
   */
  public enum ConflictPolicy {
    WARN,
    ERROR,
  }

  /** Policy for this Runfiles tree */
  private ConflictPolicy conflictPolicy;

  private Runfiles(
      NestedSet<Artifact> artifacts,
      NestedSet<SymlinkEntry> symlinks,
      NestedSet<SymlinkEntry> rootSymlinks,
      EmptyFilesSupplier emptyFilesSupplier,
      ConflictPolicy conflictPolicy) {
    this.artifacts = Preconditions.checkNotNull(artifacts);
    this.symlinks = Preconditions.checkNotNull(symlinks);
    this.rootSymlinks = Preconditions.checkNotNull(rootSymlinks);
    this.emptyFilesSupplier = Preconditions.checkNotNull(emptyFilesSupplier);
    this.conflictPolicy = conflictPolicy;
  }

  @Override
  public boolean isImmutable() {
    return true; // immutable and Starlark-hashable
  }

  /** Returns the collection of runfiles as artifacts. */
  @Override
  public Depset /*<Artifact>*/ getArtifactsForStarlark() {
    return Depset.of(Artifact.class, artifacts);
  }

  public NestedSet<Artifact> getArtifacts() {
    return artifacts;
  }

  /** Returns the symlinks. */
  @Override
  public Depset /*<SymlinkEntry>*/ getSymlinksForStarlark() {
    return Depset.of(SymlinkEntry.class, symlinks);
  }

  public NestedSet<SymlinkEntry> getSymlinks() {
    return symlinks;
  }

  @Override
  public Depset /*<String>*/ getEmptyFilenamesForStarlark() {
    return Depset.of(
        String.class,
        NestedSetBuilder.wrap(
            Order.STABLE_ORDER,
            Iterables.transform(getEmptyFilenames(), PathFragment::getPathString)));
  }

  public Iterable<PathFragment> getEmptyFilenames() {
    if (emptyFilesSupplier == DUMMY_EMPTY_FILES_SUPPLIER) {
      return ImmutableList.of();
    }
    Set<PathFragment> manifestKeys =
        Streams.concat(
                symlinks.toList().stream().map(SymlinkEntry::getPath),
                artifacts.toList().stream().map(Artifact::getRunfilesPath))
            .collect(ImmutableSet.toImmutableSet());
    return emptyFilesSupplier.getExtraPaths(manifestKeys);
  }

  /**
   * Returns the symlinks as a map from {@link PathFragment} to {@link Artifact}.
   *
   * <p>Any errors during the conversion are ignored.
   *
   * @param repoMappingManifest repository mapping manifest to add as a root symlink. This manifest
   *     has to be added automatically for every executable and is thus not part of the Runfiles
   *     advertised by a configured target.
   * @return {@code Map<PathFragment, Artifact>} path fragment to artifact, of normal source tree
   *     entries and elements that live outside the source tree. Null values represent empty input
   *     files.
   */
  public SortedMap<PathFragment, Artifact> getRunfilesInputs(
      @Nullable Artifact repoMappingManifest) {
    return getRunfilesInputs(RunfilesConflictReceiver.NO_OP, repoMappingManifest, null);
  }

  public SortedMap<PathFragment, Artifact> getRunfilesInputs(
      @Nullable Artifact repoMappingManifest, @Nullable ArtifactRoot originatingTargetRoot) {
    return getRunfilesInputs(
        RunfilesConflictReceiver.NO_OP, repoMappingManifest, originatingTargetRoot);
  }

  SortedMap<PathFragment, Artifact> getRunfilesInputs(
      RunfilesConflictReceiver receiver, @Nullable Artifact repoMappingManifest) {
    return getRunfilesInputs(receiver, repoMappingManifest, null);
  }

  /**
   * Returns the symlinks as a map from PathFragment to Artifact.
   *
   * @param receiver called for each conflict
   * @param repoMappingManifest repository mapping manifest to add as a root symlink. This manifest
   *     has to be added automatically for every executable and is thus not part of the Runfiles
   *     advertised by a configured target.
   * @param originatingTargetRoot the root of the originating target configuration, if available.
   *     This is used to match runfiles to the configuration of the depending rule in the event of
   *     conflicts. The configuration of the depending target is preferred.
   * @return Map<PathFragment, Artifact> path fragment to artifact, of normal source tree entries
   *     and elements that live outside the source tree. Null values represent empty input files.
   */
  SortedMap<PathFragment, Artifact> getRunfilesInputs(
      RunfilesConflictReceiver receiver,
      @Nullable Artifact repoMappingManifest,
      @Nullable ArtifactRoot originatingTargetRoot) {
    return resolve(receiver, repoMappingManifest, originatingTargetRoot, /* materialize= */ true)
        .root;
  }

  RunfilesLayout getLayout(
      RunfilesConflictReceiver receiver,
      @Nullable Artifact repoMappingManifest,
      @Nullable ArtifactRoot originatingTargetRoot) {
    var manifest =
        resolve(receiver, repoMappingManifest, originatingTargetRoot, /* materialize= */ false);
    return new RunfilesLayout(manifest.workspace, manifest.root);
  }

  @FunctionalInterface
  private interface Put {
    @CanIgnoreReturnValue
    @Nullable
    Artifact put(PathFragment path, @Nullable Artifact value);
  }

  private static final PathFragment UP = LabelConstants.EXTERNAL_RUNFILES_PATH_PREFIX;
  private static final String PREFIX = WORKSPACE.getPathString() + "/";
  // On Windows, stripping '../' can change how the next segment is interpreted as a drive.
  private static final boolean SPLIT_EXTERNAL_PATHS = OS.getCurrent() != OS.WINDOWS;

  // While resolving links, workspace stores the original paths in the main repo, and root
  // stores the external paths without their common "../" prefix. A raw path can only
  // obscure paths in its own map. Once resolved, the maps partition the final sorted
  // manifest at "_main/". We need to join the two only for materialization.
  private static final class Manifest {
    final TreeMap<PathFragment, Artifact> root = new TreeMap<>();
    final TreeMap<PathFragment, Artifact> workspace = new TreeMap<>();
    boolean needOriginalOrder = !SPLIT_EXTERNAL_PATHS;
    boolean sawWorkspace;

    @Nullable
    Artifact putExternal(PathFragment path, @Nullable Artifact file) {
      // Aliases like ../_main/foo -> _main/foo can compete with main-repo links.
      needOriginalOrder |= path.startsWith(WORKSPACE);
      return root.put(path, file);
    }

    @Nullable
    Artifact put(PathFragment path, @Nullable Artifact file) {
      if (SPLIT_EXTERNAL_PATHS && path.startsWith(UP)) {
        return putExternal(path.subFragment(1), file);
      }
      needOriginalOrder |= path.isEmpty() || path.isAbsolute();
      return workspace.put(path, file);
    }

    @Nullable
    Artifact putRoot(PathFragment path, @Nullable Artifact file) {
      return SPLIT_EXTERNAL_PATHS && path.getPathString().startsWith(PREFIX)
          ? workspace.put(path.subFragment(1), file)
          : root.put(path, file);
    }

    @Nullable
    Artifact get(PathFragment path) {
      return SPLIT_EXTERNAL_PATHS && path.startsWith(UP)
          ? root.get(path.subFragment(1))
          : workspace.get(path);
    }

    // Report in the original namespace. Only called for paths with a known obscurer.
    void report(RunfilesConflictReceiver receiver, PathFragment path) {
      var prefix = path;
      while (prefix.isMultiSegment()) {
        prefix = prefix.getParentDirectory();
        var ancestor = get(prefix);
        if (ancestor != null) {
          var expected = get(path).getExecPath();
          if (!ancestor.getExecPath().getRelative(path.relativeTo(prefix)).equals(expected)) {
            receiver.prefixConflict(
                "runfiles symlink "
                    + path
                    + " -> "
                    + expected
                    + " obscured by "
                    + prefix
                    + " -> "
                    + ancestor.getExecPath());
          }
          return;
        }
      }
      throw new IllegalStateException("no prefix of " + path);
    }

    // If two raw names translate to the same final path, replay in the original hash
    // order so that the same artifact wins.
    void restore(Map<PathFragment, Artifact> retained) {
      workspace.clear();
      root.clear();
      retained.forEach(
          (p, a) -> {
            if (p.startsWith(UP)) {
              var external = p.subFragment(1);
              sawWorkspace |= external.startsWith(WORKSPACE);
              putRoot(external, a);
            } else {
              sawWorkspace = true;
              if (SPLIT_EXTERNAL_PATHS && !p.isEmpty() && !p.isAbsolute()) {
                workspace.put(p, a);
              } else {
                putRoot(workspacePathInterner.intern(WORKSPACE.getRelative(p)), a);
              }
            }
          });
    }

    void materialize() {
      for (var it = workspace.entrySet().iterator(); it.hasNext(); ) {
        var pair = it.next();
        root.put(workspacePathInterner.intern(WORKSPACE.getRelative(pair.getKey())), pair.getValue());
        it.remove();
      }
    }
  }

  private static Set<PathFragment> obscured(
      SortedMap<PathFragment, Artifact> inputs, boolean external) {
    // In string order, "a", "a-b", "a/c", keep "a" pending past "a-b".
    var pending = new ArrayDeque<String>();
    Set<PathFragment> obscured = new HashSet<>();
    for (var p : inputs.keySet()) {
      var s = p.getPathString();
      if (!external && s.length() == p.getDriveStrLength()) {
        continue;
      }
      while (!pending.isEmpty() && !s.startsWith(pending.peek())) {
        pending.pop();
      }
      if (!pending.isEmpty()
          && (pending.peek().isEmpty() || s.charAt(pending.peek().length()) == '/')
          // A drive-relative path like "C:" is not an ancestor of "C:/child".
          && pending.peek().length() >= p.getDriveStrLength()) {
        obscured.add(p);
      } else {
        pending.push(s);
      }
    }
    return obscured;
  }

  private void resolveNonRootLinks(Manifest result, RunfilesConflictReceiver receiver) {
    var main = obscured(result.workspace, false);
    var external = obscured(result.root, true);

    boolean report =
        (receiver != RunfilesConflictReceiver.NO_OP && !(main.isEmpty() && external.isEmpty()));
    Map<PathFragment, Artifact> retained =
        result.needOriginalOrder || emptyFilesSupplier != DUMMY_EMPTY_FILES_SUPPLIER
            ? Maps.newHashMapWithExpectedSize(result.root.size() + result.workspace.size())
            : null;
    // Diagnostics follow input order. Empty-file suppliers see the filtered original paths.
    if (report || retained != null) {
      Set<PathFragment> reported = new HashSet<>();
      addInputs(
          (p, unused) -> {
            boolean hidden =
                SPLIT_EXTERNAL_PATHS && p.startsWith(UP)
                    ? external.contains(p.subFragment(1))
                    : main.contains(p);
            if (hidden) {
              if (report && reported.add(p)) {
                result.report(receiver, p);
              }
            } else if (retained != null) {
              retained.put(p, result.get(p));
            }
            return null;
          },
          /* putExternal= */ null,
          RunfilesConflictReceiver.NO_OP,
          /* originatingTargetRoot= */ null);
    }
    main.forEach(result.workspace::remove);
    external.forEach(result.root::remove);
    if (retained != null) {
      for (var path : emptyFilesSupplier.getExtraPaths(retained.keySet())) {
        retained.put(path, null);
        if (!result.needOriginalOrder) {
          // An extra path can itself introduce an alias.
          result.put(path, null);
        }
      }
      if (result.needOriginalOrder) {
        result.restore(retained);
      }
    }
    result.sawWorkspace |= !result.workspace.isEmpty();
  }

  private Manifest resolve(
      RunfilesConflictReceiver receiver,
      @Nullable Artifact repoMappingManifest,
      @Nullable ArtifactRoot originatingTargetRoot,
      boolean materialize) {
    var result = new Manifest();
    addInputs(
        result::put,
        SPLIT_EXTERNAL_PATHS ? result::putExternal : null,
        receiver,
        originatingTargetRoot);
    resolveNonRootLinks(result, receiver);

    // Root symlinks and repo mappings take precedence and are not filtered for obscuring.
    if (materialize || morePrefixedLinksThan(result.workspace.size())) {
      result.materialize();
    }
    Put put = result.workspace.isEmpty() ? result.root::put : result::putRoot;
    for (var link : rootSymlinks.toList()) {
      result.sawWorkspace |= link.getPath().startsWith(WORKSPACE);
      checkAndPut(put, receiver, link.getPath(), link.getArtifact(), originatingTargetRoot);
    }
    if (repoMappingManifest != null) {
      checkAndPut(
          put, receiver, REPO_MAPPING_PATH_FRAGMENT, repoMappingManifest, originatingTargetRoot);
    }
    if (!result.sawWorkspace) {
      // Ensure tools can chdir to the workspace even when all their files are external.
      put.put(WORKSPACE.getRelative(".runfile"), null);
    }
    return result;
  }

  // When most entries are root symlinks, hash their existing full names rather than stripping
  // the workspace prefix from many of them to avoid adding it to a few ordinary files.
  private boolean morePrefixedLinksThan(int relative) {
    var roots = rootSymlinks.toList();
    if (relative != 0 && roots.size() > relative) {
      for (var link : roots) {
        if (link.getPath().getPathString().startsWith(PREFIX) && --relative < 0) {
          return true;
        }
      }
    }
    return false;
  }

  private void addInputs(
      Put put,
      @Nullable Put putExternal,
      RunfilesConflictReceiver receiver,
      @Nullable ArtifactRoot originatingTargetRoot) {
    for (SymlinkEntry entry : symlinks.toList()) {
      checkAndPut(put, receiver, entry.getPath(), entry.getArtifact(), originatingTargetRoot);
    }
    for (Artifact artifact : artifacts.toList()) {
      if (putExternal != null) {
        PathFragment external = artifact.getExternalRlocationPath();
        if (external != null) {
          checkAndPut(putExternal, receiver, external, artifact, originatingTargetRoot);
          continue;
        }
      }
      checkAndPut(put, receiver, artifact.getRunfilesPath(), artifact, originatingTargetRoot);
    }
  }

  /** Returns the root symlinks. */
  @Override
  public Depset /*<SymlinkEntry>*/ getRootSymlinksForStarlark() {
    return Depset.of(SymlinkEntry.class, rootSymlinks);
  }

  public NestedSet<SymlinkEntry> getRootSymlinks() {
    return rootSymlinks;
  }

  /**
   * Returns the manifest expander specified for this runfiles tree.
   */
  private EmptyFilesSupplier getEmptyFilesProvider() {
    return emptyFilesSupplier;
  }

  /**
   * Returns the unified map of path fragments to artifacts, taking into account artifacts and
   * symlinks. The returned set is guaranteed to be a (not necessarily strict) superset of the
   * actual runfiles tree created at execution time.
   */
  public NestedSet<Artifact> getAllArtifacts() {
    if (isEmpty()) {
      return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
    }

    if (allArtifacts == null) {
      allArtifacts =
          NestedSetBuilder.<Artifact>stableOrder()
              .addTransitive(artifacts)
              .addAll(Iterables.transform(symlinks.toList(), SymlinkEntry::getArtifact))
              .addAll(Iterables.transform(rootSymlinks.toList(), SymlinkEntry::getArtifact))
              .buildUnowned();
    }

    return allArtifacts;
  }

  /**
   * Returns if there are no runfiles.
   */
  public boolean isEmpty() {
    return artifacts.isEmpty() && symlinks.isEmpty() && rootSymlinks.isEmpty();
  }

  /** Returns currently policy for conflicting symlink entries. */
  ConflictPolicy getConflictPolicy() {
    return this.conflictPolicy;
  }

  /** Set whether we should warn about conflicting symlink entries. */
  @CanIgnoreReturnValue
  public Runfiles setConflictPolicy(ConflictPolicy conflictPolicy) {
    this.conflictPolicy = conflictPolicy;
    return this;
  }

  /** Informed of conflicts in the runfiles tree. */
  interface RunfilesConflictReceiver {

    /** Called when a runfiles tree artifact is detected inside another runfiles tree. */
    void nestedRunfilesTree(Artifact runfilesTree);

    /** Called when one runfiles entry is a prefix of another. */
    void prefixConflict(String message);

    RunfilesConflictReceiver NO_OP =
        new RunfilesConflictReceiver() {
          @Override
          public void nestedRunfilesTree(Artifact runfilesTree) {}

          @Override
          public void prefixConflict(String message) {}
        };
  }

  private static void checkAndPut(
      Put map,
      RunfilesConflictReceiver receiver,
      PathFragment path,
      @Nullable Artifact artifact,
      @Nullable ArtifactRoot originatingTargetRoot) {
    if (artifact != null && artifact.isRunfilesTree()) {
      receiver.nestedRunfilesTree(artifact);
    } else {
      Artifact existing = map.put(path, artifact);
      if (existing != null && originatingTargetRoot != null && artifact != null) {
        // Found multiple artifacts at the same path. This means the same artifact in multiple
        // configurations, so prefer the one that is in the same configuration as the overall target
        // if possible. Using the artifact root is an indirect way to match configurations.
        boolean existingMatches = existing.getRoot().equals(originatingTargetRoot);
        boolean newMatches = artifact.getRoot().equals(originatingTargetRoot);
        if (!newMatches && existingMatches) {
          map.put(path, existing); // keep the existing artifact
        }
      }
    }
  }

  /** Builder for Runfiles objects. */
  public static final class Builder {

    /**
     * This must be COMPILE_ORDER because {@link #getRunfilesInputs(RunfilesConflictReceiver,
     * Artifact)} overwrites earlier entries with later ones, so we want a post-order iteration.
     */
    private final NestedSetBuilder<Artifact> artifactsBuilder = NestedSetBuilder.compileOrder();

    private final NestedSetBuilder<SymlinkEntry> symlinksBuilder = NestedSetBuilder.stableOrder();
    private final NestedSetBuilder<SymlinkEntry> rootSymlinksBuilder =
        NestedSetBuilder.stableOrder();
    private EmptyFilesSupplier emptyFilesSupplier = DUMMY_EMPTY_FILES_SUPPLIER;

    /** Build the Runfiles object with this policy */
    private ConflictPolicy conflictPolicy = ConflictPolicy.WARN;

    /** Creates a builder. */
    public Builder() {}

    /**
     * Builds a new Runfiles object.
     */
    public Runfiles build() {
      return new Runfiles(
          artifactsBuilder.build(),
          symlinksBuilder.build(),
          rootSymlinksBuilder.build(),
          emptyFilesSupplier,
          conflictPolicy);
    }

    /** Adds an artifact to the internal collection of artifacts. */
    @CanIgnoreReturnValue
    public Builder addArtifact(Artifact artifact) {
      Preconditions.checkNotNull(artifact);
      Preconditions.checkArgument(
          !artifact.isRunfilesTree(), "unexpected runfiles tree artifact: %s", artifact);
      artifactsBuilder.add(artifact);
      return this;
    }

    /** Adds several artifacts to the internal collection. */
    @CanIgnoreReturnValue
    public Builder addArtifacts(Iterable<Artifact> artifacts) {
      for (Artifact artifact : artifacts) {
        addArtifact(artifact);
      }
      return this;
    }

    /** Adds a nested set to the internal collection. */
    @CanIgnoreReturnValue
    public Builder addTransitiveArtifacts(NestedSet<Artifact> artifacts) {
      artifactsBuilder.addTransitive(artifacts);
      return this;
    }

    /** Adds a symlink. */
    @CanIgnoreReturnValue
    public Builder addSymlink(PathFragment link, Artifact target) {
      symlinksBuilder.add(new SymlinkEntry(link, target));
      return this;
    }

    /** Adds several symlinks. Neither keys nor values may be null. */
    @CanIgnoreReturnValue
    Builder addSymlinks(Map<PathFragment, Artifact> symlinks) {
      for (Map.Entry<PathFragment, Artifact> symlink : symlinks.entrySet()) {
        symlinksBuilder.add(new SymlinkEntry(symlink.getKey(), symlink.getValue()));
      }
      return this;
    }

    /** Adds several symlinks as a NestedSet. */
    @CanIgnoreReturnValue
    public Builder addSymlinks(NestedSet<SymlinkEntry> symlinks) {
      symlinksBuilder.addTransitive(symlinks);
      return this;
    }

    /** Adds a root symlink. */
    @CanIgnoreReturnValue
    public Builder addRootSymlink(PathFragment link, Artifact target) {
      rootSymlinksBuilder.add(new SymlinkEntry(link, target));
      return this;
    }

    /** Adds several root symlinks. Neither keys nor values may be null. */
    @CanIgnoreReturnValue
    public Builder addRootSymlinks(Map<PathFragment, Artifact> symlinks) {
      for (Map.Entry<PathFragment, Artifact> symlink : symlinks.entrySet()) {
        rootSymlinksBuilder.add(new SymlinkEntry(symlink.getKey(), symlink.getValue()));
      }
      return this;
    }

    /** Adds several root symlinks as a NestedSet. */
    @CanIgnoreReturnValue
    public Builder addRootSymlinks(NestedSet<SymlinkEntry> symlinks) {
      rootSymlinksBuilder.addTransitive(symlinks);
      return this;
    }
    /**
     * Specify a function that can create additional manifest entries based on the input entries,
     * see {@link EmptyFilesSupplier} for more details.
     */
    @CanIgnoreReturnValue
    public Builder setEmptyFilesSupplier(EmptyFilesSupplier supplier) {
      emptyFilesSupplier = Preconditions.checkNotNull(supplier);
      return this;
    }

    /** Adds the other {@link Runfiles} object transitively. */
    @CanIgnoreReturnValue
    public Builder merge(Runfiles runfiles) {
      // Propagate the most strict conflict checking from merged-in runfiles.
      if (conflictPolicy == ConflictPolicy.WARN) {
        conflictPolicy = runfiles.conflictPolicy;
      }
      if (runfiles.isEmpty()) {
        return this;
      }
      artifactsBuilder.addTransitive(runfiles.getArtifacts());
      symlinksBuilder.addTransitive(runfiles.getSymlinks());
      rootSymlinksBuilder.addTransitive(runfiles.getRootSymlinks());
      if (emptyFilesSupplier == DUMMY_EMPTY_FILES_SUPPLIER) {
        emptyFilesSupplier = runfiles.getEmptyFilesProvider();
      } else {
        EmptyFilesSupplier otherSupplier = runfiles.getEmptyFilesProvider();
        Preconditions.checkState(
            (otherSupplier == DUMMY_EMPTY_FILES_SUPPLIER)
                || emptyFilesSupplier.equals(otherSupplier));
      }
      return this;
    }
  }

  private static void verifyNestedSetDepthLimitHelper(
      NestedSet<?> nestedSet, String name, int limit) throws EvalException {
    if (nestedSet.getApproxDepth() > limit) {
      throw Starlark.errorf(
          "%s depset depth %d exceeds limit (%d)", name, nestedSet.getApproxDepth(), limit);
    }
  }

  /**
   * Checks that the depth of a Runfiles object's nested sets (artifacts, symlinks, root symlinks,
   * etc.) does not exceed Starlark's depset depth limit, as specified by {@code
   * --nested_set_depth_limit}.
   *
   * @param semantics Starlark semantics providing {@code --nested_set_depth_limit}
   * @return this object, in the fluent style
   * @throws EvalException if a nested set in the Runfiles object exceeds the depth limit
   */
  @CanIgnoreReturnValue
  private Runfiles verifyNestedSetDepthLimit(StarlarkSemantics semantics) throws EvalException {
    int limit = semantics.get(BuildLanguageOptions.NESTED_SET_DEPTH_LIMIT);
    verifyNestedSetDepthLimitHelper(artifacts, "artifacts", limit);
    verifyNestedSetDepthLimitHelper(symlinks, "symlinks", limit);
    verifyNestedSetDepthLimitHelper(rootSymlinks, "root symlinks", limit);
    return this;
  }

  @Override
  public Runfiles merge(RunfilesApi other, StarlarkThread thread) throws EvalException {
    Runfiles o = (Runfiles) other;
    if (isEmpty()) {
      return o;
    } else if (o.isEmpty()) {
      return this;
    }
    return new Runfiles.Builder()
        .merge(this)
        .merge(o)
        .build()
        .verifyNestedSetDepthLimit(thread.getSemantics());
  }

  @Override
  public Runfiles mergeAll(Sequence<?> sequence, StarlarkThread thread) throws EvalException {
    Builder builder = null;
    // When merging exactly one non-empty Runfiles object, we want to return that object and avoid a
    // Builder. This is a memory optimization and provides identical behavior for `x.merge_all([y])`
    // and `x.merge(y)` in Starlark.
    Runfiles uniqueNonEmptyMergee = null;
    if (!this.isEmpty()) {
      builder = new Builder().merge(this);
      uniqueNonEmptyMergee = this;
    }

    Sequence<Runfiles> runfilesSequence = Sequence.cast(sequence, Runfiles.class, "param");
    for (Runfiles runfiles : runfilesSequence) {
      if (!runfiles.isEmpty()) {
        if (builder == null) {
          builder = new Builder();
          uniqueNonEmptyMergee = runfiles;
        } else {
          uniqueNonEmptyMergee = null;
        }
        builder.merge(runfiles);
      }
    }

    if (uniqueNonEmptyMergee != null) {
      return uniqueNonEmptyMergee;
    } else if (builder != null) {
      return builder.build().verifyNestedSetDepthLimit(thread.getSemantics());
    } else {
      return EMPTY;
    }
  }

  /** Fingerprint this {@link Runfiles} tree, including the absolute paths of artifacts. */
  public void fingerprint(
      ActionKeyContext actionKeyContext, Fingerprint fp, boolean digestAbsolutePaths) {
    fingerprint(actionKeyContext, fp, digestAbsolutePaths, null);
  }

  /**
   * Fingerprint this {@link Runfiles} tree, including the absolute paths of artifacts.
   *
   * @param originatingTargetRoot the root of the originating target configuration, if available.
   *     This is used to match runfiles to the configuration of the depending rule in the event of
   *     conflicts.
   */
  public void fingerprint(
      ActionKeyContext actionKeyContext,
      Fingerprint fp,
      boolean digestAbsolutePaths,
      @Nullable ArtifactRoot originatingTargetRoot) {
    fp.addInt(conflictPolicy.ordinal());
    if (originatingTargetRoot != null) {
      fp.addString(originatingTargetRoot.getExecPathString());
    }

    actionKeyContext.addNestedSetToFingerprint(
        digestAbsolutePaths ? SYMLINK_ENTRY_ABSOLUTE_PATH_MAP_FN : SYMLINK_ENTRY_EXEC_PATH_MAP_FN,
        fp,
        symlinks);
    actionKeyContext.addNestedSetToFingerprint(
        digestAbsolutePaths ? SYMLINK_ENTRY_ABSOLUTE_PATH_MAP_FN : SYMLINK_ENTRY_EXEC_PATH_MAP_FN,
        fp,
        rootSymlinks);
    actionKeyContext.addNestedSetToFingerprint(
        digestAbsolutePaths ? RUNFILES_AND_ABSOLUTE_PATH_MAP_FN : RUNFILES_AND_EXEC_PATH_MAP_FN,
        fp,
        artifacts);

    emptyFilesSupplier.fingerprint(fp);
  }

  /** Describes the inputs {@link #fingerprint} uses to aid describeKey() descriptions. */
  String describeFingerprint(boolean digestAbsolutePaths) {
    return describeFingerprint(digestAbsolutePaths, null);
  }

  String describeFingerprint(
      boolean digestAbsolutePaths, @Nullable ArtifactRoot originatingTargetRoot) {
    return String.format("conflictPolicy: %s\n", conflictPolicy)
        + String.format(
            "originatingTargetRoot: %s\n",
            originatingTargetRoot == null ? "null" : originatingTargetRoot.getExecPathString())
        + String.format(
            "symlinks: %s\n",
            describeNestedSetFingerprint(
                digestAbsolutePaths
                    ? SYMLINK_ENTRY_ABSOLUTE_PATH_MAP_FN
                    : SYMLINK_ENTRY_EXEC_PATH_MAP_FN,
                symlinks))
        + String.format(
            "rootSymlinks: %s\n",
            describeNestedSetFingerprint(
                digestAbsolutePaths
                    ? SYMLINK_ENTRY_ABSOLUTE_PATH_MAP_FN
                    : SYMLINK_ENTRY_EXEC_PATH_MAP_FN,
                rootSymlinks))
        + String.format(
            "artifacts: %s\n",
            describeNestedSetFingerprint(
                digestAbsolutePaths
                    ? RUNFILES_AND_ABSOLUTE_PATH_MAP_FN
                    : RUNFILES_AND_EXEC_PATH_MAP_FN,
                artifacts))
        + String.format("emptyFilesSupplier: %s\n", emptyFilesSupplier.getClass().getName());
  }

  @Override
  public void debugPrint(Printer printer, StarlarkThread thread) {
    printer.append("Runfiles(empty_files = ");
    printer.debugPrint(getEmptyFilenamesForStarlark(), thread);
    printer.append(", files = ");
    printer.debugPrint(getArtifactsForStarlark(), thread);
    printer.append(", root_symlinks = ");
    printer.debugPrint(getRootSymlinksForStarlark(), thread);
    printer.append(", symlinks = ");
    printer.debugPrint(getSymlinksForStarlark(), thread);
    printer.append(")");
  }
}
