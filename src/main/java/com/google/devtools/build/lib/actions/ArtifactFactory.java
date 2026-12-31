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

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.Artifact.ConstantMetadataArtifact;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.Artifact.FilesetArtifact;
import com.google.devtools.build.lib.actions.Artifact.RunfilesArtifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.UnresolvedSymlinkArtifact;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.util.Pair;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentSkipListMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.BiFunction;
import java.util.function.UnaryOperator;
import javax.annotation.Nullable;

/** A cache of Artifacts, keyed by Path. */
@ThreadSafe
public class ArtifactFactory implements ArtifactResolver {

  private final Path execRootParent;
  private final Path externalSourceBase;
  private final PathFragment derivedPathPrefix;

  /** Cache of source artifacts. */
  private final SourceArtifactCache sourceArtifactCache = new SourceArtifactCache();

  private volatile UnaryOperator<PathFragment> execPathCanonicalizer = UnaryOperator.identity();

  /**
   * Map of package names to source root paths so that we can create source artifact paths given
   * execPaths in the symlink forest.
   */
  private PackageRoots.PackageRootLookup packageRoots;

  private static class SourceArtifactCache {

    private record Entry(SourceArtifact artifact, int buildId) {
      boolean isInvalid(int currentBuildId) {
        return buildId != currentBuildId;
      }
    }

    /**
     * The main Path to source artifact cache. There will always be exactly one canonical artifact
     * for a given source path.
     *
     * <p>Exact-case lookups use this {@link ConcurrentHashMap} directly in O(1) time without
     * case-insensitive comparator overhead or skiplist node allocations.
     */
    private final ConcurrentHashMap<PathFragment, Entry> pathToSourceArtifact =
        new ConcurrentHashMap<>();

    private final Object caseInsensitiveIndexLock = new Object();

    /**
     * Secondary case-insensitive index, lazily initialized on the first case-insensitive lookup.
     *
     * <p>Published in two stages to guarantee linearizability with concurrent writers:
     *
     * <ol>
     *   <li>Writers check {@link #caseInsensitiveIndexForWrites} after updating {@link
     *       #pathToSourceArtifact}.
     *   <li>Initializers publish {@link #caseInsensitiveIndexForWrites} before backfilling existing
     *       keys from {@link #pathToSourceArtifact}, and only publish {@link
     *       #caseInsensitiveIndexForReads} once the backfill is complete.
     * </ol>
     *
     * <p>Values are either a single exact {@link PathFragment} or a {@link CopyOnWriteArrayList} of
     * exact {@link PathFragment}s when multiple distinct casings share the same case-insensitive
     * key. The primary {@link #pathToSourceArtifact} map remains the single source of truth for
     * {@link Entry} instances and build-id validity.
     */
    @Nullable
    private volatile ConcurrentSkipListMap<
            PathFragment, Object /* PathFragment | CopyOnWriteArrayList<PathFragment> */>
        caseInsensitiveIndexForWrites;

    @Nullable
    private volatile ConcurrentSkipListMap<
            PathFragment, Object /* PathFragment | CopyOnWriteArrayList<PathFragment> */>
        caseInsensitiveIndexForReads;

    /** Id of current build. Has to be increased every time before analysis starts. */
    private int buildId = -1;

    @Nullable
    private Entry getEntry(PathFragment execPath) {
      return pathToSourceArtifact.get(execPath);
    }

    private Entry computeEntry(
        PathFragment execPath, BiFunction<PathFragment, Entry, Entry> computeFunction) {
      Entry result = pathToSourceArtifact.compute(execPath, computeFunction);
      if (result != null) {
        ConcurrentSkipListMap<PathFragment, Object> index = caseInsensitiveIndexForWrites;
        if (index != null) {
          indexPath(index, result.artifact().getExecPath());
        }
      }
      return result;
    }

    private ConcurrentSkipListMap<PathFragment, Object> getOrInitCaseInsensitiveIndex() {
      ConcurrentSkipListMap<PathFragment, Object> index = caseInsensitiveIndexForReads;
      if (index != null) {
        return index;
      }
      synchronized (caseInsensitiveIndexLock) {
        index = caseInsensitiveIndexForReads;
        if (index != null) {
          return index;
        }
        ConcurrentSkipListMap<PathFragment, Object> newIndex =
            new ConcurrentSkipListMap<>(PathFragment::compareToIgnoringCase);
        // Publish for writers before scanning pathToSourceArtifact so any concurrent insertion
        // that misses the backfill scan will observe newIndex and index its own key.
        caseInsensitiveIndexForWrites = newIndex;
        for (PathFragment existingPath : pathToSourceArtifact.keySet()) {
          indexPath(newIndex, existingPath);
        }
        caseInsensitiveIndexForReads = newIndex;
        return newIndex;
      }
    }

    @SuppressWarnings("unchecked")
    private static void indexPath(
        ConcurrentSkipListMap<PathFragment, Object> index, PathFragment execPath) {
      // Fast path: avoid compute() overhead when this exact path is already indexed.
      Object existing = index.get(execPath);
      if (existing instanceof PathFragment existingPath) {
        if (existingPath.equals(execPath)) {
          return;
        }
      } else if (existing instanceof CopyOnWriteArrayList<?> existingPaths) {
        if (existingPaths.contains(execPath)) {
          return;
        }
      }

      index.compute(
          execPath,
          (key, current) ->
              switch (current) {
                case null -> execPath;
                case PathFragment existingPath ->
                    existingPath.equals(execPath)
                        ? existingPath
                        : new CopyOnWriteArrayList<>(new PathFragment[] {existingPath, execPath});
                case CopyOnWriteArrayList<?> rawPaths -> {
                  var paths = (CopyOnWriteArrayList<PathFragment>) rawPaths;
                  paths.addIfAbsent(execPath);
                  yield paths;
                }
                default ->
                    throw new IllegalStateException(
                        "Unexpected index object type: %s, value: %s"
                            .formatted(current.getClass(), current));
              });
    }

    boolean hasCaseInsensitiveIndex() {
      return caseInsensitiveIndexForReads != null;
    }

    /** Returns artifact if it present in the cache, otherwise null. */
    @Nullable
    @ThreadSafe
    SourceArtifact getArtifact(PathFragment execPath) {
      Entry cacheEntry = getEntry(execPath);
      return cacheEntry == null ? null : cacheEntry.artifact();
    }

    /**
     * Returns artifact if it is present in the cache and has been verified to be valid for this
     * build, otherwise null. Note that if the artifact's package is not part of the current build,
     * our differing methods of validating source roots (via {@link PackageRootResolver} and via
     * {@link #findSourceRoot}) may disagree. In that case, the artifact will be valid, but unusable
     * by any action (since no action has properly declared it as an input).
     */
    @Nullable
    @ThreadSafe
    SourceArtifact getArtifactIfValid(PathFragment execPath) {
      Entry cacheEntry = getEntry(execPath);
      return (cacheEntry == null || cacheEntry.isInvalid(buildId)) ? null : cacheEntry.artifact();
    }

    /**
     * Returns all entries with case-insensitively equivalent exec paths. The returned list contains
     * the raw cache entries, which may or may not be valid for the current build.
     */
    @SuppressWarnings("unchecked")
    @ThreadSafe
    private ImmutableList<Entry> getEntriesWithAsciiCaseInsensitivePath(PathFragment execPath) {
      Object indexObject = getOrInitCaseInsensitiveIndex().get(execPath);
      return switch (indexObject) {
        case null -> ImmutableList.of();
        case PathFragment exactPath -> {
          Entry entry = pathToSourceArtifact.get(exactPath);
          yield entry == null ? ImmutableList.of() : ImmutableList.of(entry);
        }
        case CopyOnWriteArrayList<?> exactPaths -> {
          var entries = ImmutableList.<Entry>builderWithExpectedSize(exactPaths.size());
          for (PathFragment exactPath : (CopyOnWriteArrayList<PathFragment>) exactPaths) {
            Entry entry = pathToSourceArtifact.get(exactPath);
            if (entry != null) {
              entries.add(entry);
            }
          }
          yield entries.build();
        }
        default ->
            throw new IllegalStateException(
                "Unexpected index object type: %s, value: %s"
                    .formatted(indexObject.getClass(), indexObject));
      };
    }

    /**
     * Returns a list of artifacts with case-insensitively equivalent exec paths that are present in
     * the cache and have been verified to be valid for this build. Note that if the artifacts'
     * packages are not part of the current build, our differing methods of validating source roots
     * (via {@link PackageRootResolver} and via {@link #findSourceRoot}) may disagree. In that case,
     * the artifacts will be valid, but unusable by any action (since no action has properly
     * declared them as inputs).
     */
    @ThreadSafe
    private ImmutableList<SourceArtifact> getValidArtifactsWithAsciiCaseInsensitivePath(
        PathFragment execPath) {
      return getEntriesWithAsciiCaseInsensitivePath(execPath).stream()
          .filter(entry -> !entry.isInvalid(buildId))
          .map(Entry::artifact)
          .collect(ImmutableList.toImmutableList());
    }

    /**
     * Returns a list of all artifacts with case-insensitively equivalent exec paths that are
     * present in the cache, regardless of whether they have been verified to be valid for this
     * build. This is used to find stale artifacts from previous builds that can be revalidated
     * using their original (correct-casing) exec paths.
     */
    @ThreadSafe
    ImmutableList<SourceArtifact> getAllArtifactsWithAsciiCaseInsensitivePath(
        PathFragment execPath) {
      return getEntriesWithAsciiCaseInsensitivePath(execPath).stream()
          .map(Entry::artifact)
          .collect(ImmutableList.toImmutableList());
    }

    void newBuild() {
      buildId++;
    }

    void clear() {
      synchronized (caseInsensitiveIndexLock) {
        caseInsensitiveIndexForReads = null;
        caseInsensitiveIndexForWrites = null;
        pathToSourceArtifact.clear();
        buildId = -1;
      }
    }
  }

  /**
   * Constructs a new artifact factory that will use a given execution root when creating artifacts.
   *
   * @param execRootParent the execution root's parent path. This will be [output_base]/execroot.
   */
  public ArtifactFactory(Path execRootParent, String derivedPathPrefix) {
    this.execRootParent = execRootParent;
    this.externalSourceBase =
        execRootParent
            .getParentDirectory()
            .getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION);
    this.derivedPathPrefix = PathFragment.create(derivedPathPrefix);
  }

  /** Clear the cache. */
  public synchronized void clear() {
    packageRoots = null;
    sourceArtifactCache.clear();
  }

  @VisibleForTesting
  boolean hasCaseInsensitiveIndex() {
    return sourceArtifactCache.hasCaseInsensitiveIndex();
  }

  /**
   * Set the set of known packages and their corresponding source artifact roots. Must be called
   * exactly once after construction or clear().
   *
   * @param packageRoots provider of a source root given a package identifier.
   */
  public synchronized void setPackageRoots(PackageRoots.PackageRootLookup packageRoots) {
    this.packageRoots = packageRoots;
  }

  public synchronized void noteAnalysisStarting() {
    sourceArtifactCache.newBuild();
  }

  /**
   * Sets the function that new artifacts pass their exec paths through, which may return an equal
   * path fragment that is retained elsewhere anyway, such as by the action cache.
   */
  public void setExecPathCanonicalizer(UnaryOperator<PathFragment> execPathCanonicalizer) {
    this.execPathCanonicalizer = execPathCanonicalizer;
  }

  private PathFragment execPath(ArtifactRoot root, PathFragment rootRelativePath) {
    return execPathCanonicalizer.apply(root.getExecPath().getRelative(rootRelativePath));
  }

  @Override
  public SourceArtifact getSourceArtifact(PathFragment execPath, Root root) {
    return getSourceArtifact(execPath, root, ArtifactOwner.NULL_OWNER);
  }

  @Override
  public SourceArtifact getSourceArtifact(PathFragment execPath, Root root, ArtifactOwner owner) {
    // TODO(jungjw): Come up with a more reliable way to distinguish external source roots.
    ArtifactRoot artifactRoot =
        root.asPath() != null && root.asPath().startsWith(externalSourceBase)
            ? ArtifactRoot.asExternalSourceRoot(root)
            : ArtifactRoot.asSourceRoot(root);
    return getSourceArtifact(execPath, artifactRoot, owner);
  }

  public SourceArtifact getSourceArtifact(
      PathFragment execPath, ArtifactRoot root, ArtifactOwner owner) {
    Preconditions.checkArgument(
        execPath.isAbsolute() == root.getRoot().isAbsolute(), "%s %s %s", execPath, root, owner);
    Preconditions.checkNotNull(owner, "%s %s", execPath, root);
    return getArtifact(root, execPath, owner);
  }

  private void validatePath(PathFragment rootRelativePath, ArtifactRoot root) {
    Preconditions.checkArgument(!root.isSourceRoot());
    Preconditions.checkArgument(
        rootRelativePath.isAbsolute() == root.getRoot().isAbsolute(), rootRelativePath);
    Preconditions.checkArgument(!rootRelativePath.containsUplevelReferences(), rootRelativePath);
    Preconditions.checkArgument(
        root.getRoot().asPath().startsWith(execRootParent),
        "%s must start with %s, root = %s, root fs = %s, execRootParent fs = %s",
        root.getRoot(),
        execRootParent,
        root,
        root.getRoot().asPath().getFileSystem(),
        execRootParent.getFileSystem());
    Preconditions.checkArgument(
        !root.getRoot().asPath().equals(execRootParent),
        "%s %s %s",
        root.getRoot(),
        execRootParent,
        root);
    // TODO(bazel-team): this should only accept roots from derivedRoots.
    // Preconditions.checkArgument(derivedRoots.contains(root), "%s not in %s", root, derivedRoots);
  }

  /**
   * Returns an artifact for a tool at the given root-relative path under the given root, creating
   * it if not found. This method only works for normalized, relative paths.
   *
   * <p>The root must be below the execRootParent, and the execPath of the resulting Artifact is
   * computed as {@code root.getRelative(rootRelativePath).relativeTo(root.execRoot)}.
   */
  // TODO(bazel-team): Don't allow root == execRootParent.
  public DerivedArtifact getDerivedArtifact(
      PathFragment rootRelativePath, ArtifactRoot root, ArtifactOwner owner) {
    validatePath(rootRelativePath, root);
    return DerivedArtifact.create(root, execPath(root, rootRelativePath), (ActionLookupKey) owner);
  }

  /**
   * Returns an artifact that represents the output directory of a Fileset at the given
   * root-relative path under the given root, creating it if not found. This method only works for
   * normalized, relative paths.
   *
   * <p>The root must be below the execRootParent, and the execPath of the resulting Artifact is
   * computed as {@code root.getRelative(rootRelativePath).relativeTo(root.execRoot)}.
   */
  public FilesetArtifact getFilesetArtifact(
      PathFragment rootRelativePath, ArtifactRoot root, ArtifactOwner owner) {
    validatePath(rootRelativePath, root);
    return FilesetArtifact.create(root, execPath(root, rootRelativePath), (ActionLookupKey) owner);
  }

  public RunfilesArtifact getRunfilesArtifact(
      PathFragment rootRelativePath, ArtifactRoot root, ArtifactOwner owner) {
    validatePath(rootRelativePath, root);
    return RunfilesArtifact.create(root, execPath(root, rootRelativePath), (ActionLookupKey) owner);
  }

  /**
   * Returns an artifact that represents a TreeArtifact; that is, a directory containing some tree
   * of ArtifactFiles unknown at analysis time.
   *
   * <p>The root must be below the execRootParent, and the execPath of the resulting Artifact is
   * computed as {@code root.getRelative(rootRelativePath).relativeTo(root.execRoot)}.
   */
  public TreeArtifact getTreeArtifact(
      PathFragment rootRelativePath, ArtifactRoot root, ArtifactOwner owner) {
    validatePath(rootRelativePath, root);
    return TreeArtifact.create(root, execPath(root, rootRelativePath), (ActionLookupKey) owner);
  }

  /**
   * Returns an artifact that represents an unresolved symlink; that is, an artifact whose value is
   * a symlink and is never dereferenced.
   *
   * <p>The root must be below the execRootParent, and the execPath of the resulting Artifact is
   * computed as {@code root.getRelative(rootRelativePath).relativeTo(root.execRoot)}.
   */
  public UnresolvedSymlinkArtifact getSymlinkArtifact(
      PathFragment rootRelativePath, ArtifactRoot root, ArtifactOwner owner) {
    validatePath(rootRelativePath, root);
    return UnresolvedSymlinkArtifact.create(
        root, execPath(root, rootRelativePath), (ActionLookupKey) owner);
  }

  public ConstantMetadataArtifact getConstantMetadataArtifact(
      PathFragment rootRelativePath, ArtifactRoot root, ArtifactOwner owner) {
    validatePath(rootRelativePath, root);
    return ConstantMetadataArtifact.create(
        root, execPath(root, rootRelativePath), (ActionLookupKey) owner);
  }

  /**
   * Returns the Artifact for the specified path, creating one if not found and setting the <code>
   * root</code> and <code>execPath</code> to the specified values.
   */
  private SourceArtifact getArtifact(
      ArtifactRoot root, PathFragment execPath, ArtifactOwner owner) {
    Preconditions.checkNotNull(root);
    Preconditions.checkNotNull(execPath);
    Preconditions.checkArgument(root.isSourceRoot(), "%s %s %s", execPath, root, owner);

    // Double-checked locking to avoid locking cost when possible.
    SourceArtifact firstArtifact = sourceArtifactCache.getArtifact(execPath);
    if (firstArtifact != null && !firstArtifact.differentOwnerOrRoot(owner, root)) {
      return firstArtifact;
    }
    // The cache retains its key, so it has to be canonical as well.
    PathFragment canonicalExecPath = execPathCanonicalizer.apply(execPath);
    SourceArtifactCache.Entry newEntry =
        sourceArtifactCache.computeEntry(
            canonicalExecPath,
            (k, entry) -> {
              if (entry == null
                  || entry.artifact() == null
                  || entry.artifact().differentOwnerOrRoot(owner, root)) {
                // There really should be a safety net that makes it impossible to create two
                // Artifacts with the same exec path but a different Owner, but we also need to
                // reuse Artifacts from previous builds.
                return new SourceArtifactCache.Entry(
                    new SourceArtifact(root, canonicalExecPath, owner),
                    sourceArtifactCache.buildId);
              }
              return entry;
            });
    return newEntry.artifact();
  }

  private static boolean isDefinitelyNotSourceExecPath(PathFragment execPath) {
    // Source exec paths cannot escape the source root.
    return execPath.containsUplevelReferences();
  }

  /**
   * Returns an {@link Artifact} with exec path formed by composing {@code baseExecPath} and {@code
   * relativePath} (via {@code baseExecPath.getRelative(relativePath)} if baseExecPath is not null).
   * That Artifact will have root determined by the package roots of this factory if it lives in a
   * subpackage distinct from that of baseExecPath, and {@code baseRoot} otherwise.
   *
   * <p>Thread-safety: does only reads until the call to #createArtifactIfNotValid. That may perform
   * mutations, but is thread-safe. There is the potential for a race in which one thread observes
   * no matching artifact in {@link #sourceArtifactCache} initially, but when it goes to create it,
   * does find it there, but that is a benign race.
   */
  @Nullable
  @ThreadSafe
  public SourceArtifact resolveSourceArtifactWithAncestor(
      PathFragment relativePath,
      PathFragment baseExecPath,
      ArtifactRoot baseRoot,
      RepositoryName repositoryName) {
    Preconditions.checkState(
        (baseExecPath == null) == (baseRoot == null),
        "%s %s %s",
        relativePath,
        baseExecPath,
        baseRoot);
    Preconditions.checkState(
        !relativePath.isEmpty(), "%s %s %s", relativePath, baseExecPath, baseRoot);
    PathFragment execPath =
        baseExecPath != null ? baseExecPath.getRelative(relativePath) : relativePath;

    if (isDefinitelyNotSourceExecPath(execPath)) {
      return null;
    }

    // Don't create an artifact if it's derived.
    if (isDerivedArtifact(execPath)) {
      return null;
    }
    SourceArtifact artifact = sourceArtifactCache.getArtifactIfValid(execPath);
    if (artifact != null) {
      return artifact;
    }
    Root sourceRoot =
        findSourceRoot(
            execPath, baseExecPath, baseRoot == null ? null : baseRoot.getRoot(), repositoryName);
    return createArtifactIfNotValid(sourceRoot, execPath);
  }

  /**
   * Probe the known packages to find the longest package prefix up until the base, or until the
   * root directory if our execPath doesn't start with baseExecPath due to uplevel references.
   */
  @Nullable
  private Root findSourceRoot(
      PathFragment execPath,
      @Nullable PathFragment baseExecPath,
      @Nullable Root baseRoot,
      RepositoryName repositoryName) {
    PathFragment dir = execPath.getParentDirectory();
    if (dir == null) {
      return null;
    }

    Pair<RepositoryName, PathFragment> repo = RepositoryName.fromPathFragment(dir);
    if (repo != null) {
      repositoryName = repo.getFirst();
      dir = repo.getSecond();
    }

    while (dir != null && !dir.equals(baseExecPath)) {
      Root sourceRoot =
          packageRoots.getRootForPackage(PackageIdentifier.create(repositoryName, dir));
      if (sourceRoot != null) {
        return sourceRoot;
      }
      dir = dir.getParentDirectory();
    }

    return dir != null && dir.equals(baseExecPath) ? baseRoot : null;
  }

  @Override
  public SourceArtifact resolveSourceArtifact(
      PathFragment execPath, RepositoryName repositoryName) {
    return resolveSourceArtifactWithAncestor(execPath, null, null, repositoryName);
  }

  @Override
  public ImmutableList<SourceArtifact> resolveSourceArtifactsAsciiCaseInsensitively(
      PathFragment execPath, RepositoryName repositoryName) {
    if (isDefinitelyNotSourceExecPath(execPath)) {
      return ImmutableList.of();
    }

    // Don't create an artifact if it's derived.
    if (isDerivedArtifact(execPath)) {
      return ImmutableList.of();
    }
    var artifacts = sourceArtifactCache.getValidArtifactsWithAsciiCaseInsensitivePath(execPath);
    if (!artifacts.isEmpty()) {
      return artifacts;
    }
    // The case-insensitive cache may have artifacts from a previous build that aren't valid yet.
    // Try to revalidate them using their original (correct-casing) exec paths before falling back
    // to creating a new artifact with the queried (potentially wrong-casing) exec path.
    var staleArtifacts = sourceArtifactCache.getAllArtifactsWithAsciiCaseInsensitivePath(execPath);
    if (!staleArtifacts.isEmpty()) {
      var revalidated = ImmutableList.<SourceArtifact>builder();
      for (SourceArtifact stale : staleArtifacts) {
        Root sourceRoot =
            findSourceRoot(
                stale.getExecPath(),
                /* baseExecPath= */ null,
                /* baseRoot= */ null,
                repositoryName);
        SourceArtifact valid = createArtifactIfNotValid(sourceRoot, stale.getExecPath());
        if (valid != null) {
          revalidated.add(valid);
        }
      }
      var result = revalidated.build();
      if (!result.isEmpty()) {
        return result;
      }
    }
    Root sourceRoot =
        findSourceRoot(execPath, /* baseExecPath= */ null, /* baseRoot= */ null, repositoryName);
    SourceArtifact newArtifact = createArtifactIfNotValid(sourceRoot, execPath);
    if (newArtifact == null) {
      return ImmutableList.of();
    }
    return ImmutableList.of(newArtifact);
  }

  @Nullable
  @Override
  public Map<PathFragment, SourceArtifact> resolveSourceArtifacts(
      Iterable<PathFragment> execPaths, PackageRootResolver resolver)
      throws PackageRootResolver.PackageRootException, InterruptedException {
    Map<PathFragment, SourceArtifact> result =
        execPaths instanceof Collection<?> c ? HashMap.newHashMap(c.size()) : new HashMap<>();
    ArrayList<PathFragment> unresolvedPaths = new ArrayList<>();

    for (PathFragment execPath : execPaths) {
      if (isDefinitelyNotSourceExecPath(execPath)) {
        result.put(execPath, null);
        continue;
      }
      if (isDerivedArtifact(execPath)) {
        result.put(execPath, null);
      } else {
        // First try a quick map lookup to see if the artifact already exists.
        SourceArtifact a = sourceArtifactCache.getArtifactIfValid(execPath);
        if (a != null) {
          result.put(execPath, a);
        } else {
          // Remember this path, maybe we can resolve it with the help of PackageRootResolver.
          unresolvedPaths.add(execPath);
        }
      }
    }
    Map<PathFragment, Root> sourceRoots = resolver.findPackageRootsForFiles(unresolvedPaths);
    // We are missing some dependencies. We need to rerun this method later.
    if (sourceRoots == null) {
      return null;
    }
    for (PathFragment path : unresolvedPaths) {
      result.put(path, createArtifactIfNotValid(sourceRoots.get(path), path));
    }
    return result;
  }

  @Override
  public Path getPathFromSourceExecPath(Path execRoot, PathFragment execPath) {
    Preconditions.checkState(
        !execPath.startsWith(derivedPathPrefix), "%s is derived: %s", execPath, derivedPathPrefix);

    Pair<RepositoryName, PathFragment> repo = RepositoryName.fromPathFragment(execPath);
    RepositoryName repositoryName = RepositoryName.MAIN;
    PathFragment repositoryRelativePath = execPath;
    if (repo != null) {
      repositoryName = repo.getFirst();
      repositoryRelativePath = repo.getSecond();
    }

    Root sourceRoot =
        packageRoots.getRootForPackage(
            PackageIdentifier.create(repositoryName, repositoryRelativePath));
    if (sourceRoot == null) {
      sourceRoot =
          findSourceRoot(
              execPath, /* baseExecPath= */ null, /* baseRoot= */ null, RepositoryName.MAIN);
    }

    if (sourceRoot != null) {
      return sourceRoot.getRelative(repositoryRelativePath);
    }
    return execRoot.getRelative(execPath);
  }

  @Nullable
  @ThreadSafe
  private SourceArtifact createArtifactIfNotValid(Root sourceRoot, PathFragment execPath) {
    if (sourceRoot == null) {
      return null; // not a path that we can find...
    }
    SourceArtifact artifact = sourceArtifactCache.getArtifact(execPath);
    if (artifact != null && sourceRoot.equals(artifact.getRoot().getRoot())) {
      // Source root of existing artifact hasn't changed so we should mark corresponding entry in
      // the cache as valid.
      var unused =
          sourceArtifactCache.computeEntry(
              execPath,
              (k, cacheEntry) -> {
                SourceArtifact validArtifact = cacheEntry.artifact();
                if (cacheEntry.isInvalid(sourceArtifactCache.buildId)) {
                  // Wasn't previously known to be valid.
                  return new SourceArtifactCache.Entry(validArtifact, sourceArtifactCache.buildId);
                }
                Preconditions.checkState(
                    artifact.equals(validArtifact),
                    "Mismatched artifacts: %s %s",
                    artifact,
                    validArtifact);
                return cacheEntry;
              });
      return artifact;
    } else {
      // Must be a new artifact or artifact in the cache is stale, so create a new one.
      return getSourceArtifact(execPath, sourceRoot, ArtifactOwner.NULL_OWNER);
    }
  }

  @Override
  public boolean isDerivedArtifact(PathFragment execPath) {
    return execPath.startsWith(derivedPathPrefix);
  }
}
