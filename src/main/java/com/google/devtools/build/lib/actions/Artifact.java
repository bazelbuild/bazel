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

package com.google.devtools.build.lib.actions;

import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Function;
import com.google.common.base.Joiner;
import com.google.common.base.MoreObjects;
import com.google.common.base.Preconditions;
import com.google.common.collect.Collections2;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Iterables;
import com.google.common.collect.Lists;
import com.google.common.collect.Streams;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.collect.nestedset.Depset;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.concurrent.ThreadSafety;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.serialization.SerializationDependencyProvider;
import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.SerializationConstant;
import com.google.devtools.build.lib.starlarkbuildapi.FileApi;
import com.google.devtools.build.lib.starlarkbuildapi.FileRootApi;
import com.google.devtools.build.lib.util.FileType;
import com.google.devtools.build.lib.util.FileTypeSet;
import com.google.devtools.build.lib.util.HashCodes;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.PathStrippable;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.skyframe.ExecutionPhaseSkyKey;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.function.UnaryOperator;
import javax.annotation.Nullable;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Printer;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.Structure;
import net.starlark.java.lib.MapWrapperStructure;
import net.starlark.java.lib.StarlarkEncodable;

/**
 * An Artifact represents a file used by the build system, whether it's a source file or a derived
 * (output) file. Not all Artifacts have a corresponding FileTarget object in the <code>
 * build.lib.packages</code> API: for example, low-level intermediaries internal to a given rule,
 * such as a Java class files or C++ object files. However all FileTargets have a corresponding
 * Artifact.
 *
 * <p>In any given call to SkyframeExecutor#buildArtifacts(), no two Artifacts in the action graph
 * may refer to the same path.
 *
 * <p>Artifacts generally fall into two classifications, source and derived, but there exist a few
 * other cases that are fuzzy and difficult to classify. The following cases exist:
 *
 * <ul>
 *   <li>Well-formed source Artifacts will have null generating Actions and a root that is
 *       orthogonal to execRoot. (With the root coming from the package path.)
 *   <li>Well-formed derived Artifacts will have non-null generating Actions, and a root that is
 *       below execRoot.
 *   <li>Symlinked include source Artifacts under the output/include tree will appear to be derived
 *       artifacts with null generating Actions.
 *   <li>Some derived Artifacts, mostly in the genfiles tree and mostly discovered during include
 *       validation, will also have null generating Actions.
 * </ul>
 *
 * <p>See {@link ArtifactRoot} for a detailed example on root, execRoot, and related paths.
 *
 * <p>In the usual case, an Artifact represents a single file. However, an Artifact may also
 * represent the following:
 *
 * <ul>
 *   <li>A TreeArtifact, which is a directory containing a tree of unknown {@link Artifact}s. In the
 *       future, Actions will be able to examine these files as inputs and declare them as outputs
 *       at execution time, but this is not yet implemented. This is used for Actions where the
 *       inputs and/or outputs might not be discoverable except during Action execution.
 *   <li>A directory of unknown contents, but not a TreeArtifact. This is a legacy facility and
 *       should not be used by any new rule implementations. In particular, the file system cache
 *       integrity checks fail for directories.
 *   <li>A runfiles tree.
 *   <li>A 'constant metadata' Artifact. These represent real files, changes to which are ignored by
 *       the build system. They are useful for files which change frequently but do not affect the
 *       result of a build, such as timestamp files.
 *   <li>A 'Fileset' Artifact. This is a legacy type of Artifact and should not be used by new rule
 *       implementations.
 *   <li>A 'symlink' Artifact. While a symlink can also be represented by a regular Artifact, using
 *       a symlink Artifact would result in deriving the Artifact's SkyValue from the symlinks
 *       themselves (lstat, not stat), and not following the symlinks like in regular Artifacts. The
 *       underlying symlink can be unresolved, otherwise known as a dangling symlink.
 * </ul>
 *
 * <p>While Artifact implements {@link SkyKey} for memory-saving purposes, Skyframe requests
 * involving artifacts should always go through {@link Artifact#key} since ordinary derived
 * artifacts should not be requested directly from Skyframe.
 */
public abstract sealed class Artifact
    implements FileType.HasFileType,
        ActionInput,
        FileApi,
        Comparable<Artifact>,
        CommandLineItem,
        ExecutionPhaseSkyKey,
        StarlarkEncodable
    permits SourceArtifact, DerivedArtifact {

  public static final Depset.ElementType TYPE = Depset.ElementType.of(Artifact.class);

  private static final PathFragment MAIN_REPO_DIR_NAME_FRAGMENT =
      PathFragment.create(LabelConstants.MAIN_REPO_DIR_NAME);

  /** Compares artifact according to their exec paths. Sorts null values first. */
  @SerializationConstant
  @SuppressWarnings("ReferenceEquality") // "a == b" is an optimization
  public static final Comparator<Artifact> EXEC_PATH_COMPARATOR =
      (a, b) -> {
        if (a == b) {
          return 0;
        } else if (a == null) {
          return -1;
        } else if (b == null) {
          return 1;
        } else {
          return a.execPathKey().compareTo(b.execPathKey());
        }
      };

  /**
   * {@link com.google.devtools.build.lib.skyframe.ArtifactFunction} does direct filesystem access
   * without declaring Skyframe dependencies if the artifact is a source directory. However, that
   * filesystem access is not invalidated on incremental builds, and we have no plans to fix it,
   * since general consumption of source directories in this way is unsound. Therefore no new bugs
   * are created by declaring {@link com.google.devtools.build.lib.skyframe.ArtifactFunction} to be
   * hermetic.
   *
   * <p>TODO(janakr): Avoid this issue entirely by giving {@link SourceArtifact} its own {@code
   * SkyFunction}. Then we can just declare that function to be non-hermetic. That will also save
   * memory since we can make mandatory source artifacts their own SkyKeys!
   */
  public static final SkyFunctionName ARTIFACT = SkyFunctionName.createHermetic("ARTIFACT");

  /**
   * Returns a {@link SkyKey} that, when built, will produce this artifact. For source artifacts and
   * generated artifacts that may aggregate other artifacts, returns the artifact itself. For normal
   * generated artifacts, returns the key of the generating action.
   *
   * <p>Callers should use this method (or the related ones below) in preference to directly
   * requesting an {@link Artifact} to be built by Skyframe, since ordinary derived artifacts should
   * never be directly built by Skyframe.
   */
  @ThreadSafety.ThreadSafe
  public static SkyKey key(Artifact artifact) {
    if (artifact.isTreeArtifact() || !artifact.hasKnownGeneratingAction()) {
      return artifact;
    }

    return ((DerivedArtifact) artifact).getGeneratingActionKey();
  }

  public RootedPath getRootedPath() {
    return RootedPath.toRootedPath(root.getRoot(), getPath());
  }

  public static <T extends Artifact> Iterable<SkyKey> keys(Iterable<T> artifacts) {
    return artifacts instanceof Collection<T> collection
        ? keys(collection)
        : Iterables.transform(artifacts, Artifact::key);
  }

  public static <T extends Artifact> Collection<SkyKey> keys(Collection<T> artifacts) {
    return artifacts instanceof List<T> list
        ? keys(list)
        // Use Collections2 instead of Iterables#transform to ensure O(1) size().
        : Collections2.transform(artifacts, Artifact::key);
  }

  public static <T extends Artifact> List<SkyKey> keys(List<T> artifacts) {
    return Lists.transform(artifacts, Artifact::key);
  }

  @Override
  public int compareTo(Artifact o) {
    return EXEC_PATH_COMPARATOR.compare(this, o);
  }

  private final ArtifactRoot root;

  private final int execPathHash;
  // A full PathFragment, or a name relative to storedPathPrefix(). Tree files store only
  // their name within the parent tree. A consumer needing a full path owns that allocation.
  // Other derived artifacts may store a root-relative name until the first full-path request.
  private volatile Object execPath;

  private static final VarHandle PATH;

  static {
    try {
      PATH = MethodHandles.lookup().findVarHandle(Artifact.class, "execPath", Object.class);
    } catch (ReflectiveOperationException e) {
      throw new ExceptionInInitializerError(e);
    }
  }

  private Artifact(ArtifactRoot root, Object path, int execPathHash) {
    Preconditions.checkNotNull(root);
    this.execPathHash = execPathHash;
    this.root = root;
    this.execPath = path;
  }

  @Override
  public boolean isAcyclic() {
    return true;
  }

  /** An artifact corresponding to a file in the output tree, generated by an {@link Action}. */
  public static sealed class DerivedArtifact extends Artifact implements PathStrippable
      permits TreeArtifact,
          FilesetArtifact,
          RunfilesArtifact,
          UnresolvedSymlinkArtifact,
          ConstantMetadataArtifact,
          TreeFileArtifact,
          ArchivedTreeArtifact {

    /**
     * An {@link ActionLookupKey} until {@link #setGeneratingActionKey} is set, at which point it is
     * an {@link ActionLookupData}, whose {@link ActionLookupData#getActionLookupKey} will be the
     * same as the original value of owner.
     *
     * <p>We overload this field in order to save memory.
     */
    private Object owner;

    /** Standard factory method for derived artifacts. */
    public static DerivedArtifact create(
        ArtifactRoot root, PathFragment execPath, ActionLookupKey owner) {
      return new DerivedArtifact(root, execPath, owner);
    }

    @VisibleForSerialization
    DerivedArtifact(ArtifactRoot root, PathFragment execPath, Object owner) {
      this(root, execPath, owner, null);
    }

    DerivedArtifact(
        ArtifactRoot root,
        PathFragment execPath,
        Object owner,
        @Nullable PathFragment uncachedRelativePath) {
      this(root, execPath, owner, uncachedRelativePath, /* parent= */ null);
    }

    DerivedArtifact(
        ArtifactRoot root,
        PathFragment execPath,
        Object owner,
        @Nullable PathFragment relative,
        @Nullable TreeArtifact parent) {
      super(root, storedPath(root, execPath, relative, parent), execPath.hashCode());
      Preconditions.checkState(
          !root.getExecPath().isEmpty(), "Derived root has no exec path: %s, %s", root, execPath);
      this.owner = Preconditions.checkNotNull(owner);
    }

    private static Object storedPath(
        ArtifactRoot root,
        PathFragment full,
        @Nullable PathFragment relative,
        @Nullable TreeArtifact parent) {
      if (relative != null && !relative.isEmpty() && !full.isAbsolute()) {
        // Both strings must round-trip through createAlreadyNormalized as relative paths.
        // For example, relativeTo("pkg") can produce a relative fragment "C:/file" on Windows.
        String name = relative.getPathString();
        String path = full.getPathString();
        String prefix = parent != null ? parent.childrenPathPrefix() : root.execPathPrefix();
        if (!PathFragment.isAbsolute(name)
            && !PathFragment.isAbsolute(path)
            && path.length() == prefix.length() + name.length()
            && path.startsWith(prefix)
            && path.endsWith(name)) {
          return name;
        }
      }
      return full;
    }

    /**
     * Called when a configured target's actions are being collected. {@code generatingActionKey}
     * must have the same owner as this artifact's current {@link #getArtifactOwner}.
     */
    @VisibleForTesting
    public final void setGeneratingActionKey(ActionLookupData generatingActionKey) {
      Preconditions.checkState(
          this.owner instanceof ActionLookupKey,
          "Already set generating action key: %s (%s %s)",
          this,
          this.owner,
          generatingActionKey);
      Preconditions.checkState(
          Preconditions.checkNotNull(generatingActionKey, this).getActionLookupKey().equals(owner),
          "Owner of generating action key not same as artifact's owner: %s (%s %s)",
          this,
          this.owner,
          generatingActionKey);
      this.owner = generatingActionKey;
    }

    @VisibleForTesting
    public final boolean hasGeneratingActionKey() {
      return this.owner instanceof ActionLookupData;
    }

    /** Can only be called once {@link #setGeneratingActionKey} is called. */
    public final ActionLookupData getGeneratingActionKey() {
      Preconditions.checkState(owner instanceof ActionLookupData, "Bad owner: %s %s", this, owner);
      return (ActionLookupData) owner;
    }

    @Override
    public final ActionLookupKey getArtifactOwner() {
      // A reader may see either side of setGeneratingActionKey.
      Object current = owner;
      if (current instanceof ActionLookupKey key) {
        return key;
      }
      if (current instanceof ActionLookupData data) {
        return data.getActionLookupKey();
      }
      throw new IllegalStateException("Bad owner: " + current);
    }

    @Override
    public final Label getOwnerLabel() {
      return getArtifactOwner().getLabel();
    }

    @Override
    public final String toDebugString() {
      if (hasGeneratingActionKey()) {
        return super.toDetailString() + " (" + owner + ")";
      }
      return super.toDebugString();
    }

    @Override
    public final PathFragment getRootRelativePath() {
      Object current = super.execPath;
      if (current instanceof String relative) {
        var name = PathFragment.createAlreadyNormalized(relative);
        return this instanceof TreeFileArtifact child
            ? child.parent.getRootRelativePath().getRelative(name)
            : name;
      }
      return ((PathFragment) current).relativeTo(getRoot().getExecPath());
    }

    @Override
    final boolean ownersEqual(Artifact other) {
      DerivedArtifact that = (DerivedArtifact) other;
      if (!(this.owner instanceof ActionLookupData) || !(that.owner instanceof ActionLookupData)) {
        // Happens when at least one of these artifacts hasn't had its generating action key set
        // yet, so its configured target is still being analyzed. Tolerate.
        return this.getArtifactOwner().equals(that.getArtifactOwner());
      }
      return this.owner.equals(that.owner);
    }

    @Override
    public String expand(UnaryOperator<PathFragment> stripPaths) {
      return stripPaths.apply(getExecPath()).getPathString();
    }
  }

  /** Supplies {@link SourceArtifact} instances and allows for interning of derived artifacts. */
  public interface ArtifactSerializationContext {

    SourceArtifact getSourceArtifact(PathFragment execPath, ArtifactRoot root, ArtifactOwner owner);

    /**
     * Whether to include the generating action key when serializing the given derived artifact in
     * the given context.
     *
     * <p>If {@code false} is returned, {@link #getOmittedGeneratingActionKey} should be overridden
     * to provide the generating action key upon deserialization.
     */
    default boolean includeGeneratingActionKey(
        DerivedArtifact artifact, SerializationDependencyProvider context) {
      return true;
    }

    /**
     * Returns the generating action key to use when one was not serialized.
     *
     * <p>Only called if {@link #includeGeneratingActionKey} returned {@code false} at serialization
     * time.
     */
    default ActionLookupData getOmittedGeneratingActionKey(
        SerializationDependencyProvider context) {
      throw new UnsupportedOperationException();
    }

    default DerivedArtifact intern(
        DerivedArtifact original, SerializationDependencyProvider context) {
      return original;
    }
  }

  public final Path getPath() {
    return root.getRoot().getRelative(getRootRelativePath());
  }

  public boolean hasParent() {
    return getParent() != null;
  }

  /**
   * Returns the parent Artifact containing this Artifact, or null if the Artifact does not have a
   * parent.
   */
  @Nullable
  public Artifact getParent() {
    return null;
  }

  /**
   * Returns the directory name of this artifact, similar to dirname(1).
   *
   * <p>The directory name is always a relative path to the execution directory.
   */
  public final String getDirname() {
    return getDirname(getExecPath());
  }

  private static String getDirname(PathFragment execPath) {
    PathFragment parent = execPath.getParentDirectory();
    return (parent == null) ? "/" : parent.getSafePathString();
  }

  @Override
  public final String getDirnameForStarlark(StarlarkSemantics semantics) {
    return getDirname(PathMapper.loadFrom(semantics).map(getExecPath()));
  }

  /** Returns the base file name of this artifact, similar to basename(1). */
  @Override
  public final String getFilename() {
    return pathTail().getBaseName();
  }

  @Override
  public final String getExtension() {
    return pathTail().getFileExtension();
  }

  /**
   * Checks whether this artifact is of the supplied file type.
   *
   * <p>Prefer this method to pulling out strings from the Artifact and passing to {@link
   * FileType#apply(String)} manually. This method has been optimized to generate a minimum of
   * garbage.
   */
  public boolean isFileType(FileType fileType) {
    return fileType.matches(this);
  }

  /** Checks whether this artifact is of one of the types in the supplied set. */
  final boolean isFileType(FileTypeSet fileTypeSet) {
    return fileTypeSet.matches(filePathForFileTypeMatcher());
  }

  @Override
  public final String filePathForFileTypeMatcher() {
    return getExecPath().filePathForFileTypeMatcher();
  }

  @Override
  public final String expandToCommandLine() {
    return getExecPathString();
  }

  /** Returns the artifact's owning label. May be null. */
  @Nullable
  public final Label getOwner() {
    return getOwnerLabel();
  }

  /**
   * Gets the {@code ActionLookupKey} of the {@code ConfiguredTarget} that owns this artifact, if it
   * was set. Otherwise, this should be a dummy value -- either {@link ArtifactOwner#NULL_OWNER} or
   * a dummy owner set in tests. Such a dummy value should only occur for source artifacts if
   * created without specifying the owner, or for special derived artifacts, such as build info
   * artifacts.
   */
  public abstract ArtifactOwner getArtifactOwner();

  /**
   * Returns the root beneath which this Artifact resides, if any. This may be one of the
   * package-path entries (for source Artifacts), or one of the bin, genfiles or includes dirs (for
   * derived Artifacts). It will always be an ancestor of getPath().
   */
  public final ArtifactRoot getRoot() {
    return root;
  }

  @Override
  public final FileRootApi getRootForStarlark(StarlarkSemantics semantics) {
    return PathMapper.loadFrom(semantics).mapRoot(this);
  }

  // A snapshot of the path for conflict checks. A relative output and a materialized path must
  // compare equal even if their artifact roots differ.
  record ExecPathKey(String prefix, String name, int hash) implements Comparable<ExecPathKey> {
    int length() {
      return prefix.length() + name.length();
    }

    char charAt(int i) {
      return charAt(prefix, name, i);
    }

    private static char charAt(String prefix, String name, int i) {
      return i < prefix.length() ? prefix.charAt(i) : name.charAt(i - prefix.length());
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof ExecPathKey other && length() == other.length() && compareTo(other) == 0;
    }

    @Override
    public int hashCode() {
      return hash;
    }

    @Override
    public int compareTo(ExecPathKey other) {
      return compare(prefix, name, other.prefix, other.name);
    }

    // Passing the strings lets the JIT eliminate both temporary ExecPathKey instances
    // even when it doesn't inline this comparison.
    @SuppressWarnings("ReferenceEquality") // The artifact roots can share a prefix instance.
    private static int compare(String prefix, String name, String otherPrefix, String otherName) {
      if (prefix == otherPrefix) {
        return name.compareTo(otherName);
      }
      if (prefix.length() == otherPrefix.length()) {
        int cmp = prefix.compareTo(otherPrefix);
        return cmp != 0 ? cmp : name.compareTo(otherName);
      }
      int length = prefix.length() + name.length();
      int otherLength = otherPrefix.length() + otherName.length();
      int commonLength = Math.min(length, otherLength);
      for (int i = 0; i < commonLength; i++) {
        int cmp = Character.compare(charAt(prefix, name, i), charAt(otherPrefix, otherName, i));
        if (cmp != 0) {
          return cmp;
        }
      }
      return Integer.compare(length, otherLength);
    }
  }

  private String storedPathPrefix() {
    return this instanceof TreeFileArtifact child
        ? child.parent.childrenPathPrefix()
        : root.execPathPrefix();
  }

  final ExecPathKey execPathKey() {
    Object current = execPath;
    // A single construction site lets the JIT eliminate short-lived lookup keys.
    String prefix;
    String name;
    if (current instanceof String relative) {
      prefix = storedPathPrefix();
      name = relative;
    } else {
      prefix = "";
      name = ((PathFragment) current).getPathString();
    }
    return new ExecPathKey(prefix, name, execPathHash);
  }

  /** Returns {@code getExecPath().hashCode()} without materializing the full path. */
  public final int getExecPathHashCode() {
    return execPathHash;
  }

  final boolean hasAbsoluteExecPath() {
    return execPath instanceof PathFragment p && p.isAbsolute();
  }

  private PathFragment pathTail() {
    Object current = execPath;
    return current instanceof String relative
        ? PathFragment.createAlreadyNormalized(relative)
        : (PathFragment) current;
  }

  @Override
  public final PathFragment getExecPath() {
    Object current = execPath;
    if (current instanceof PathFragment full) {
      return full;
    }
    PathFragment full = PathFragment.createAlreadyNormalized(storedPathPrefix() + (String) current);
    if (this instanceof TreeFileArtifact) {
      return full;
    }
    // Preserve the same path instance for all readers, including the execution interner.
    while (!PATH.compareAndSet(this, current, full)) {
      // A configuration sharing this output's name can replace one String with an equal String.
      current = execPath;
      if (current instanceof PathFragment existing) {
        return existing;
      }
    }
    return full;
  }

  final void shareRelativeNameIfEqual(Artifact other) {
    if (execPath instanceof String name
        && other.execPath instanceof String shared
        && name.equals(shared)) {
      // Leave any full path that a concurrent getExecPath() has already cached.
      PATH.compareAndSet(this, name, shared);
    }
  }

  @Override
  public String getExecPathStringForStarlark(StarlarkSemantics semantics) {
    return PathMapper.loadFrom(semantics).getMappedExecPathString(this);
  }

  /**
   * Returns the relative path to this artifact relative to its root. It makes no guarantees as to
   * the semantic meaning or the completeness of the returned path value. In other words, no
   * assumptions should be made in terms of where the root portion of the path ends, and the
   * returned value almost always needs to be used in conjunction with its root.
   *
   * <p>{#link Artifact#getOutputDirRelativePath()} is more versatile for general use cases.
   */
  public abstract PathFragment getRootRelativePath();

  /**
   * Returns the path to this artifact relative to an output directory, e.g. the bin directory. Note
   * that this is available on every Artifact type, including source artifacts. As a matter of fact,
   * one of its most common use cases is to construct a derived artifact's output path out of a
   * sibling source artifact's by replacing the basename in its output-dir-relative path.
   */
  public PathFragment getOutputDirRelativePath() {
    return getRootRelativePath();
  }

  /**
   * Returns the path to this artifact relative to its repository root. As a result, the returned
   * path always starts with a corresponding package name, if exists.
   */
  public PathFragment getRepositoryRelativePath() {
    PathFragment relativePath = getRootRelativePath();
    // External derived artifacts are prefixed with "external/<repo name>".
    if (!root.isSourceRoot() && relativePath.startsWith(LabelConstants.EXTERNAL_PATH_PREFIX)) {
      relativePath = relativePath.subFragment(2);
    }
    return relativePath;
  }

  /** Returns this.getExecPath().getPathString(). */
  @Override
  public final String getExecPathString() {
    return getExecPath().getPathString();
  }

  public final String getRootRelativePathString() {
    return getRootRelativePath().getPathString();
  }

  @Override
  public boolean isSymlink() {
    return false;
  }

  /**
   * Returns the path of this Artifact relative to its parent Artifact, or null if the Artifact does
   * not have a parent.
   */
  @Nullable
  public PathFragment getParentRelativePath() {
    return null;
  }

  @Override
  public String getTreeRelativePathString() throws EvalException {
    throw Starlark.errorf(
        "tree_relative_path not allowed for files that are not tree artifact files.");
  }

  /**
   * Returns true iff this is a source Artifact as determined by its path and root relationships.
   * Note that this will report all Artifacts in the output tree, including in the include symlink
   * tree, as non-source.
   *
   * <p>An {@link Artifact} is a {@link SourceArtifact} iff this returns true, and a {@link
   * DerivedArtifact} otherwise.
   */
  @Override
  public final boolean isSourceArtifact() {
    return root.isSourceRoot();
  }

  /**
   * Returns true iff this artifact has a generating action, and that generating action is known.
   */
  public boolean hasKnownGeneratingAction() {
    return !isSourceArtifact();
  }

  /**
   * Returns true iff this artifact represents a runfiles tree.
   *
   * <p>If true, this artifact is necessarily a {@link RunfilesArtifact}.
   */
  public boolean isRunfilesTree() {
    return false;
  }

  /**
   * Returns true iff this is a TreeArtifact representing a directory tree containing Artifacts.
   *
   * <p>If true, this artifact is necessarily a {@link TreeArtifact}.
   */
  public boolean isTreeArtifact() {
    return false;
  }

  /**
   * Returns {@code true} if this is a {@link TreeFileArtifact} that was created by an action which
   * declared an output directory, as opposed to an action that was generated by an action template
   * expansion.
   *
   * <p>Such artifacts should always be stored within a {@link
   * com.google.devtools.build.lib.skyframe.TreeArtifactValue} representing the declared directory
   * and all children, not individually like other derived artifacts.
   */
  public boolean isChildOfDeclaredDirectory() {
    return false;
  }

  /**
   * Returns whether the artifact represents a Fileset.
   *
   * <p>If true, this artifact is necessarily a {@link FilesetArtifact}.
   */
  public boolean isFileset() {
    return false;
  }

  /** The disjunction of {@link #isTreeArtifact} and {@link #isFileset}. */
  @Override
  public boolean isDirectory() {
    return isTreeArtifact() || isFileset();
  }

  /**
   * Returns true iff metadata cache must return constant metadata for the given artifact.
   *
   * <p>If true, this artifact is necessarily a {@link ConstantMetadataArtifact}.
   */
  public boolean isConstantMetadata() {
    return false;
  }

  /**
   * For targets in external repositories, this returns the path the artifact live at in the
   * runfiles tree. For local targets, it returns the rootRelativePath.
   */
  public final PathFragment getRunfilesPath() {
    if (root.isSourceRoot() && root.isExternal()) {
      // Keep the repository segment instead of stripping and rebuilding it.
      return LabelConstants.EXTERNAL_RUNFILES_PATH_PREFIX.getRelative(getExecPath().subFragment(1));
    }
    PathFragment relativePath = getRootRelativePath();
    if (!root.isSourceRoot() && relativePath.startsWith(LabelConstants.EXTERNAL_PATH_PREFIX)) {
      // Root-relative paths of external derived artifacts are already prefixed with
      // "external/<repo name>". Just replace "external" with "..".
      relativePath = relativePath.relativeTo(LabelConstants.EXTERNAL_PATH_PREFIX);
      relativePath = LabelConstants.EXTERNAL_RUNFILES_PATH_PREFIX.getRelative(relativePath);
    }
    return relativePath;
  }

  @Override
  public final String getRunfilesPathString() {
    return getRunfilesPath().getPathString();
  }

  /**
   * Returns the path of this artifact relative to the root of a runfiles tree, which is the path
   * runfiles libraries accept.
   */
  public final PathFragment getRlocationPath() {
    PathFragment runfilesPath = getRunfilesPath();
    return runfilesPath.startsWith(LabelConstants.EXTERNAL_RUNFILES_PATH_PREFIX)
        ? runfilesPath.relativeTo(LabelConstants.EXTERNAL_RUNFILES_PATH_PREFIX)
        : MAIN_REPO_DIR_NAME_FRAGMENT.getRelative(runfilesPath);
  }

  @Override
  public final String getRlocationPathString() {
    return getRlocationPath().getPathString();
  }

  public final String prettyPrint() {
    // toDetailString would probably be more useful to users, but lots of tests rely on the
    // current values.
    return getRootRelativePath().toString();
  }

  @SuppressWarnings("EqualsGetClass") // Distinct classes of Artifact are never equal.
  @Override
  public final boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    if (!(other instanceof Artifact that)) {
      return false;
    }
    if (!getClass().equals(other.getClass())) {
      return false;
    }
    return equalsWithoutOwner(that) && ownersEqual(that);
  }

  private int hashCodeWithoutOwner() {
    return HashCodes.hashInts(execPathHash, root.hashCode());
  }

  final boolean equalsWithoutOwner(Artifact other) {
    return execPathHash == other.execPathHash
        && root.equals(other.root)
        && execPathKey().equals(other.execPathKey());
  }

  abstract boolean ownersEqual(Artifact other);

  @Override
  public final int hashCode() {
    // Include the owner to distinguish the common case of aspects producing the same path.
    return this instanceof DerivedArtifact derived
        ? HashCodes.hashInts(execPathHash, derived.getArtifactOwner().hashCode())
        : execPathHash;
  }

  @Override
  public final String toString() {
    return "File:" + toDetailString();
  }

  @Override
  public Structure objectForEncoding(StarlarkSemantics semantics) {
    return new MapWrapperStructure(
        ImmutableMap.of(
            "path",
            getExecPathStringForStarlark(semantics),
            "root",
            getRootForStarlark(semantics).getExecPathString(),
            "short_path",
            getRunfilesPathString()));
  }

  /** Returns a string representing the complete artifact path information. */
  public final String toDetailString() {
    if (isSourceArtifact()) {
      // Source Artifact: relPath == execPath, & real path is not under execRoot
      return "[" + root + "]" + getRootRelativePathString();
    } else {
      // Derived Artifact: path and root are under execRoot
      //
      // TODO(blaze-team): this is misleading because execution_root isn't unique. Dig the
      // workspace name out and print that also.
      return "[[<execution_root>]" + root.getExecPath() + "]" + getRootRelativePathString();
    }
  }

  public String toDebugString() {
    if (getOwner() == null || getOwner().toPathFragment().equals(getExecPath())) {
      return toDetailString();
    }
    return toDetailString() + " (" + getArtifactOwner() + ")";
  }

  @Override
  public final SkyFunctionName functionName() {
    return ARTIFACT;
  }

  /** {@link Artifact#isSourceArtifact() is true.
   *
   * <p>Source artifacts have the property that unlike for output artifacts, direct file system
   * access for their contents should be safe, even in a distributed context.
   *
   * TODO(shahan): move {@link Artifact#getPath} to this subclass.
   */
  public static final class SourceArtifact extends Artifact {
    private final ArtifactOwner owner;

    @VisibleForTesting
    public SourceArtifact(ArtifactRoot root, PathFragment execPath, ArtifactOwner owner) {
      super(root, execPath, execPath.hashCode());
      this.owner = owner;
    }

    /**
     * Source artifacts do not consider their owners in equality checks, since their owners are
     * purely cosmetic.
     */
    @Override
    boolean ownersEqual(Artifact other) {
      return true;
    }

    @Override
    public PathFragment getRootRelativePath() {
      return getRoot().isExternal() ? getExecPath().subFragment(2) : getExecPath();
    }

    @Override
    public PathFragment getOutputDirRelativePath() {
      return getExecPath();
    }

    @Override
    public PathFragment getRepositoryRelativePath() {
      return getRootRelativePath();
    }

    @Override
    public ArtifactOwner getArtifactOwner() {
      return owner;
    }

    @Override
    public Label getOwnerLabel() {
      return owner.getLabel();
    }

    boolean differentOwnerOrRoot(ArtifactOwner owner, ArtifactRoot root) {
      return !this.owner.equals(owner) || !this.getRoot().equals(root);
    }
  }

  /** A derived artifact representing a directory tree containing multiple files and directories. */
  public static final class TreeArtifact extends DerivedArtifact {
    @Nullable private transient volatile String childrenPathPrefix;

    private String childrenPathPrefix() {
      String prefix = childrenPathPrefix;
      if (prefix == null) {
        prefix = getExecPathString() + PathFragment.SEPARATOR_CHAR;
        childrenPathPrefix = prefix;
      }
      return prefix;
    }

    @VisibleForTesting
    public static TreeArtifact create(
        ArtifactRoot root, PathFragment execPath, ActionLookupKey owner) {
      return new TreeArtifact(root, execPath, owner);
    }

    @VisibleForSerialization
    TreeArtifact(ArtifactRoot root, PathFragment execPath, Object owner) {
      super(root, execPath, owner);
    }

    @Override
    public boolean isTreeArtifact() {
      return true;
    }
  }

  /** Google-specific legacy artifact type representing the output directory of a Fileset. */
  public static final class FilesetArtifact extends DerivedArtifact {
    public static FilesetArtifact create(
        ArtifactRoot root, PathFragment execPath, ActionLookupKey owner) {
      return new FilesetArtifact(root, execPath, owner);
    }

    @VisibleForSerialization
    FilesetArtifact(ArtifactRoot root, PathFragment execPath, Object owner) {
      super(root, execPath, owner);
    }

    @Override
    public boolean isFileset() {
      return true;
    }
  }

  /** A derived artifact representing a runfiles tree. */
  public static final class RunfilesArtifact extends DerivedArtifact {
    public static RunfilesArtifact create(
        ArtifactRoot root, PathFragment execPath, ActionLookupKey owner) {
      return new RunfilesArtifact(root, execPath, owner);
    }

    @VisibleForSerialization
    RunfilesArtifact(ArtifactRoot root, PathFragment execPath, Object owner) {
      super(root, execPath, owner);
    }

    @Override
    public boolean isRunfilesTree() {
      return true;
    }
  }

  /**
   * A derived artifact representing a symlink that is not chased and can be dangling. All we care
   * about is the return value of {@code readlink()}.
   */
  public static final class UnresolvedSymlinkArtifact extends DerivedArtifact {
    public static UnresolvedSymlinkArtifact create(
        ArtifactRoot root, PathFragment execPath, ActionLookupKey owner) {
      return new UnresolvedSymlinkArtifact(root, execPath, owner);
    }

    @VisibleForSerialization
    UnresolvedSymlinkArtifact(ArtifactRoot root, PathFragment execPath, Object owner) {
      super(root, execPath, owner);
    }

    @Override
    public boolean isSymlink() {
      return true;
    }
  }

  /** A derived artifact for workspace status information with constant metadata. */
  public static final class ConstantMetadataArtifact extends DerivedArtifact {
    public static ConstantMetadataArtifact create(
        ArtifactRoot root, PathFragment execPath, ActionLookupKey owner) {
      return new ConstantMetadataArtifact(root, execPath, owner);
    }

    @VisibleForSerialization
    ConstantMetadataArtifact(ArtifactRoot root, PathFragment execPath, Object owner) {
      super(root, execPath, owner);
    }

    @Override
    public boolean isConstantMetadata() {
      return true;
    }

    @Override
    public boolean valueIsShareable() {
      return false;
    }
  }

  /**
   * Artifact representing a single-file archive with the filesystem tree belonging to a {@linkplain
   * TreeArtifact tree artifact}.
   *
   * <p>The archive is equivalent to the entire tree artifact -- it contains all of the {@linkplain
   * TreeFileArtifact children} (and nothing else) of the tree artifact with their filesystem
   * structure, relative to the {@linkplain TreeArtifact#getExecPath() tree artifact directory}.
   */
  public static final class ArchivedTreeArtifact extends DerivedArtifact {
    private static final PathFragment DEFAULT_DERIVED_TREE_ROOT =
        PathFragment.create(":archived_tree_artifacts");

    private final TreeArtifact treeArtifact;

    private ArchivedTreeArtifact(
        TreeArtifact treeArtifact,
        ArtifactRoot root,
        PathFragment execPath,
        Object generatingActionKey) {
      super(root, execPath, generatingActionKey);
      this.treeArtifact = treeArtifact;
    }

    @Override
    public TreeArtifact getParent() {
      return treeArtifact;
    }

    /**
     * Creates an {@link ArchivedTreeArtifact} for a given tree artifact at the path inferred from
     * the provided tree.
     *
     * <p>Returned artifact is stored in a permanent location, therefore can be shared across
     * actions and builds.
     *
     * <p>Example: for a tree artifact of {@code bazel-out/k8-fastbuild/bin/directory} returns an
     * {@linkplain ArchivedTreeArtifact artifact} of: {@code
     * bazel-out/:archived_tree_artifacts/k8-fastbuild/bin/directory.zip}.
     */
    public static ArchivedTreeArtifact createForTree(TreeArtifact treeArtifact) {
      return createWithCustomDerivedTreeRoot(
          treeArtifact,
          DEFAULT_DERIVED_TREE_ROOT,
          treeArtifact.getRootRelativePath().replaceName(treeArtifact.getFilename() + ".zip"));
    }

    /**
     * Creates an {@link ArchivedTreeArtifact} for a given tree artifact within provided derived
     * tree directory.
     *
     * <p>Example: for a tree artifact with root of {@code bazel-out/k8-fastbuild/bin} returns an
     * {@linkplain ArchivedTreeArtifact artifact} of: {@code
     * bazel-out/{derivedTreeRoot}/k8-fastbuild/bin/{rootRelativePath}} with root of: {@code
     * bazel-out/{derivedTreeRoot}/k8-fastbuild/bin}.
     *
     * <p>Such artifacts should only be used as outputs of intermediate spawns. Action execution
     * results must come from {@link #createForTree}.
     */
    public static ArchivedTreeArtifact createWithCustomDerivedTreeRoot(
        TreeArtifact treeArtifact, PathFragment derivedTreeRoot, PathFragment rootRelativePath) {
      ArtifactRoot treeRoot = treeArtifact.getRoot();
      PathFragment archiveRoot = embedDerivedTreeRoot(treeRoot.getExecPath(), derivedTreeRoot);
      return new ArchivedTreeArtifact(
          treeArtifact,
          ArtifactRoot.asDerivedRoot(getExecRoot(treeRoot), RootType.OUTPUT, archiveRoot),
          archiveRoot.getRelative(rootRelativePath),
          treeArtifact.getGeneratingActionKey());
    }

    /**
     * Returns an exec path within the archived artifacts directory tree corresponding to the
     * provided one.
     *
     * <p>Example: {@code bazel-out/k8-fastbuild/bin ->
     * bazel-out/{customDerivedTreeRoot}/k8-fastbuild/bin}.
     */
    public static PathFragment getExecPathWithinArchivedArtifactsTree(PathFragment execPath) {
      return embedDerivedTreeRoot(execPath, DEFAULT_DERIVED_TREE_ROOT);
    }

    /**
     * Translates provided output {@code execPath} to one under provided derived tree root.
     *
     * <p>Example: {@code bazel-out/k8-fastbuild/bin ->
     * bazel-out/{derivedTreeRoot}/k8-fastbuild/bin}.
     */
    private static PathFragment embedDerivedTreeRoot(
        PathFragment execPath, PathFragment derivedTreeRoot) {
      return execPath
          .subFragment(0, 1)
          .getRelative(derivedTreeRoot)
          .getRelative(execPath.subFragment(1));
    }

    private static Path getExecRoot(ArtifactRoot artifactRoot) {
      // /output_base/execroot/bazel-out/k8-fastbuild/bin
      Path rootPath = artifactRoot.getRoot().asPath();
      String rootPathStr = rootPath.getPathString();
      String execPathStr = artifactRoot.getExecPath().getPathString();
      // /output_base/execroot
      int endIndex =
          execPathStr.isEmpty()
              ? rootPathStr.length()
              : Math.max(
                  rootPath.asFragment().getDriveStrLength(),
                  rootPathStr.length() - execPathStr.length() - 1);
      PathFragment execRootPath =
          PathFragment.createAlreadyNormalized(rootPathStr.substring(0, endIndex));
      return rootPath.getFileSystem().getPath(execRootPath);
    }
  }

  /**
   * An artifact that represents a concrete file created at execution time under its associated
   * parent TreeArtifact.
   *
   * <p>TreeFileArtifacts should be only created during execution time inside some special actions
   * to support action inputs and outputs that are unpredictable at analysis time. TreeFileArtifacts
   * should not be created directly by any rules at analysis time.
   *
   * <p>There are two types of TreeFileArtifacts:
   *
   * <ol>
   *   <li>Outputs under a directory created by an action using {@code declare_directory}. In this
   *       case, a single action creates both the parent and all of the children. Instances should
   *       be created by calling {@link #createTreeOutput}. {@link #isChildOfDeclaredDirectory} will
   *       return {@code true}.
   *   <li>Outputs of an action template expansion. In this case, the parent directory is not
   *       actually produced by any action, but rather serves as a placeholder for dependant actions
   *       to declare a dep on during analysis, before the children are known. The children are
   *       created by various actions (from the template expansion). Instances should be created by
   *       calling {@link #createTemplateExpansionOutput}. {@link #isChildOfDeclaredDirectory} will
   *       return {@code false}.
   * </ol>
   */
  public static final class TreeFileArtifact extends DerivedArtifact {
    private final TreeArtifact parent;

    /**
     * Creates a {@link TreeFileArtifact} representing a child of the given parent tree artifact.
     *
     * <p>The child should already have been created by the parent's generating action. For this
     * reason, {@link DerivedArtifact#hasGeneratingActionKey} on the parent must be {@code true}
     * when this is called. The child is set with the same generating action.
     */
    public static TreeFileArtifact createTreeOutput(
        TreeArtifact parent, PathFragment parentRelativePath) {
      Preconditions.checkArgument(
          parent.hasGeneratingActionKey(),
          "%s has no generating action key (parent owner: %s, parent relative path: %s)",
          parent,
          parent.getArtifactOwner(),
          parentRelativePath);
      ActionLookupData generatingActionKey = parent.getGeneratingActionKey();
      Preconditions.checkArgument(
          !isActionTemplateExpansionKey(generatingActionKey.getActionLookupKey()),
          "%s owned by action template expansion %s (parent relative path: %s)",
          parent,
          generatingActionKey.getActionLookupKey(),
          parentRelativePath);
      return new TreeFileArtifact(parent, parentRelativePath, generatingActionKey);
    }

    /**
     * Convenience method for {@link #createTreeOutput(TreeArtifact, PathFragment)} with a string
     * relative path.
     */
    public static TreeFileArtifact createTreeOutput(
        TreeArtifact parent, String parentRelativePath) {
      return createTreeOutput(parent, PathFragment.create(parentRelativePath));
    }

    /**
     * Creates a {@link TreeFileArtifact} representing the output of an action generated dynamically
     * by an {@link ActionTemplate} during the execution phase.
     *
     * <p>The returned artifact does not yet have a generating action set.
     */
    public static TreeFileArtifact createTemplateExpansionOutput(
        TreeArtifact parent, PathFragment parentRelativePath, ActionLookupKey owner) {
      Preconditions.checkArgument(
          isActionTemplateExpansionKey(owner),
          "Template expansion outputs must be owned by an action template expansion key, but %s is"
              + " owned by %s (parent relative path: %s)",
          parent,
          owner,
          parentRelativePath);
      return new TreeFileArtifact(parent, parentRelativePath, owner);
    }

    /**
     * Convenience method for {@link #createTemplateExpansionOutput(TreeArtifact, PathFragment,
     * ActionLookupKey)} with a string relative path.
     */
    public static TreeFileArtifact createTemplateExpansionOutput(
        TreeArtifact parent, String parentRelativePath, ActionLookupKey owner) {
      return createTemplateExpansionOutput(parent, PathFragment.create(parentRelativePath), owner);
    }

    /** Orders children by exec path without materializing the prefix shared by siblings. */
    public static int compareExecPaths(TreeFileArtifact a, TreeFileArtifact b) {
      return a.execPathKey().compareTo(b.execPathKey());
    }

    /** Returns a child's index in exec-path order, or a negative value if absent. */
    public static int indexOfExecPath(List<TreeFileArtifact> children, PathFragment path) {
      if (children.isEmpty()) {
        return -1;
      }
      // Split the lookup key like the first child. Sibling comparisons can then skip the
      // entire prefix. The comparison does not require the children to have a common parent.
      String name = path.getPathString();
      String prefix = children.getFirst().execPathKey().prefix();
      if (!name.startsWith(prefix)) {
        prefix = "";
      }
      var key = new ExecPathKey(prefix, name.substring(prefix.length()), path.hashCode());
      return Collections.binarySearch(Lists.transform(children, Artifact::execPathKey), key);
    }

    @VisibleForSerialization
    TreeFileArtifact(TreeArtifact parent, PathFragment parentRelativePath, Object owner) {
      super(
          parent.getRoot(),
          parent.getExecPath().getRelative(parentRelativePath),
          owner,
          parentRelativePath,
          parent);
      Preconditions.checkArgument(
          !parentRelativePath.containsUplevelReferences() && !parentRelativePath.isAbsolute(),
          "%s is not a proper normalized relative path",
          parentRelativePath);
      this.parent = parent;
    }

    @Override
    public TreeArtifact getParent() {
      return parent;
    }

    @Override
    public PathFragment getParentRelativePath() {
      // getTreeRelativePathString is computed from two PathFragments, so we know it's normalized.
      return PathFragment.createAlreadyNormalized(getTreeRelativePathString());
    }

    @Override
    public String getTreeRelativePathString() {
      if (((Artifact) this).execPath instanceof String relative) {
        return relative;
      }
      return getExecPath().relativeTo(parent.getExecPath()).getPathString();
    }

    @Override
    public boolean isChildOfDeclaredDirectory() {
      return !isActionTemplateExpansionKey(getArtifactOwner());
    }

    private static boolean isActionTemplateExpansionKey(ActionLookupKey key) {
      return SkyFunctions.ACTION_TEMPLATE_EXPANSION.equals(key.functionName());
    }
  }

  // ---------------------------------------------------------------------------
  // Static methods to assist in working with Artifacts

  /** Formatter for execPath PathFragment output. */
  public static final Function<Artifact, String> ROOT_RELATIVE_PATH_STRING =
      artifact -> artifact.getRootRelativePath().getPathString();

  /**
   * Lazily converts artifacts into root-relative path strings. Runfiles trees are ignored by this
   * method.
   */
  public static Iterable<String> toRootRelativePaths(NestedSet<Artifact> artifacts) {
    return toRootRelativePaths(artifacts.toList());
  }

  /**
   * Lazily converts artifacts into root-relative path strings. Runfiles trees are ignored by this
   * method.
   */
  public static Iterable<String> toRootRelativePaths(Iterable<Artifact> artifacts) {
    return Iterables.transform(
        Iterables.filter(artifacts, a -> !a.isRunfilesTree()),
        artifact -> artifact.getRootRelativePath().getPathString());
  }

  /**
   * Lazily converts artifacts into execution-time path strings. Runfiles trees are ignored by this
   * * method.
   */
  public static Iterable<String> toExecPaths(Iterable<Artifact> artifacts) {
    return Iterables.transform(
        Iterables.filter(artifacts, a -> !a.isRunfilesTree()), ActionInput::getExecPathString);
  }

  /**
   * Converts a collection of artifacts into execution-time path strings, and returns those as an
   * immutable list. Runfiles trees are ignored by this method.
   *
   * <p>Avoid this method in production code - it flattens the given nested set unconditionally.
   */
  @VisibleForTesting
  public static List<String> asExecPaths(NestedSet<Artifact> artifacts) {
    return asExecPaths(artifacts.toList());
  }

  /**
   * Converts a collection of artifacts into execution-time path strings, and returns those as an
   * immutable list. Runfiles trees are ignored by this method.
   */
  public static List<String> asExecPaths(Iterable<Artifact> artifacts) {
    return ImmutableList.copyOf(toExecPaths(artifacts));
  }

  /**
   * Renders a collection of artifacts as execution-time paths and joins them into a single string.
   * Runfiles trees are ignored by this method.
   */
  public static String joinExecPaths(String delimiter, Iterable<Artifact> artifacts) {
    return Joiner.on(delimiter).join(toExecPaths(artifacts));
  }

  /**
   * Convenience method to filter the files to build for a certain filetype.
   *
   * @param artifacts the files to filter
   * @param allowedType the allowed filetype
   * @return all members of filesToBuild that are of one of the allowed filetypes
   */
  public static List<Artifact> filterFiles(Iterable<Artifact> artifacts, FileType allowedType) {
    List<Artifact> filesToBuild = new ArrayList<>();
    for (Artifact artifact : artifacts) {
      if (allowedType.apply(artifact.getFilename())) {
        filesToBuild.add(artifact);
      }
    }
    return filesToBuild;
  }

  /** Converts artifacts into their exec paths. Returns an immutable list. */
  public static List<PathFragment> asPathFragments(Iterable<? extends Artifact> artifacts) {
    return Streams.stream(artifacts).map(Artifact::getExecPath).collect(toImmutableList());
  }

  /** Returns the exec paths of the input artifacts in alphabetical order. */
  public static ImmutableList<PathFragment> asSortedPathFragments(Iterable<Artifact> input) {
    return Streams.stream(input).map(Artifact::getExecPath).sorted().collect(toImmutableList());
  }

  @Override
  public boolean isImmutable() {
    return true;
  }

  @Override
  public void repr(Printer printer, StarlarkSemantics semantics) {
    if (isSourceArtifact()) {
      printer.append("<source file " + getRootRelativePathString() + ">");
    } else {
      printer.append("<generated file " + getRootRelativePathString() + ">");
    }
  }

  /**
   * A utility class that compares {@link Artifact}s without taking their owners into account.
   * Should only be used for detecting action conflicts and merging shared action data.
   */
  public static final class OwnerlessArtifactWrapper {
    private final Artifact artifact;
    private final int hashCode;

    public OwnerlessArtifactWrapper(Artifact artifact) {
      this.artifact = artifact;
      this.hashCode = artifact.hashCodeWithoutOwner();
    }

    @Override
    public int hashCode() {
      return hashCode;
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof OwnerlessArtifactWrapper ownerlessArtifactWrapper
          && this.artifact.equalsWithoutOwner(ownerlessArtifactWrapper.artifact);
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this).add("artifact", artifact.toDebugString()).toString();
    }
  }
}
