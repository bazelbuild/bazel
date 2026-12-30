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

package com.google.devtools.build.buildjar.javac;

import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Sets;
import com.google.protobuf.ByteString;
import com.sun.management.UnixOperatingSystemMXBean;
import com.sun.tools.javac.file.BaseFileManager;
import com.sun.tools.javac.file.CacheFSInfo;
import com.sun.tools.javac.file.FSInfo;
import com.sun.tools.javac.file.JavacFileManager;
import com.sun.tools.javac.file.PathFileObject;
import com.sun.tools.javac.main.Option;
import com.sun.tools.javac.util.Context;
import com.sun.tools.javac.util.Log;
import java.io.IOException;
import java.io.InputStream;
import java.io.PrintWriter;
import java.io.Writer;
import java.lang.management.ManagementFactory;
import java.net.URI;
import java.nio.channels.SeekableByteChannel;
import java.nio.file.AccessMode;
import java.nio.file.CopyOption;
import java.nio.file.DirectoryStream;
import java.nio.file.FileStore;
import java.nio.file.FileSystem;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.OpenOption;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.FileAttribute;
import java.nio.file.attribute.FileAttributeView;
import java.nio.file.attribute.FileTime;
import java.nio.file.spi.FileSystemProvider;
import java.util.ArrayList;
import java.util.Collection;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.zip.ZipFile;
import javax.annotation.Nullable;
import javax.tools.FileObject;
import javax.tools.JavaFileObject;
import javax.tools.StandardLocation;

/**
 * Keeps the class path jars of a persistent worker open and indexed across compilations.
 *
 * <p>javac reads the manifest of every jar on the class path, opens it and walks it to index its
 * packages, for every compilation. With a long class path and few sources, that is most of the
 * compilation. This cache keeps, for each jar, a {@link JavacFileManager} whose class path is only
 * that jar, so javac's own index of the jar stays open, and the files that javac listed in it. A
 * compilation's file manager answers its class path lookups with a {@link Session}, which asks
 * those file managers in class path order, and rebinds the files they find to the compilation's
 * file manager. So the compilation gets the same files, in the same order, and reads them the same
 * way as without the cache. The compilation's {@link CompilationFSInfo} reads the manifest class
 * paths of the jars from the cache too.
 *
 * <p>What the cache knows of a jar is reused only for the same path, the same content digest from
 * the work request, and the same file: its file key, size and modification time must not have
 * changed. An entry is also for one multi-release setting. Entries that compilations no longer use
 * are closed, least recently used first, while there are more than {@link #MAX_ENTRIES_PROPERTY} of
 * them, while their estimated heap is more than a quarter of the worker's maximum heap, and to make
 * room for the jars that javac opens itself. What the cache knows of manifests keeps at most a
 * sixteenth of that estimate.
 *
 * <p>The cache opens jars read-only, as compilations share them, and javac reads the class path
 * itself when a jar's file system can be written to, like with a zip file system that doesn't
 * support read-only access.
 *
 * <p>A read of a jar on an interrupted thread closes the jar for all the compilations that share
 * it, and those that read it at that time can fail. When a session ends, it retires the jars that
 * it handed out files of and that can't be read anymore, and all of its jars if it ends on an
 * interrupted thread, so later compilations open them again. A compilation that lost a jar this way
 * runs again without the cache, see {@link Session#lostJars}.
 */
final class ClasspathJarCache {

  /** Disables the cache with {@code -D<property>=false}. */
  static final String ENABLED_PROPERTY =
      "com.google.devtools.build.buildjar.javac.classpath_jar_cache";

  /**
   * The number of jars to keep open when no compilation uses them. Each open jar keeps a file open,
   * so the default is half of the files the worker can open.
   */
  static final String MAX_ENTRIES_PROPERTY =
      "com.google.devtools.build.buildjar.javac.classpath_jar_cache_max_entries";

  /** The cache of the worker, or null if disabled. */
  @Nullable
  static final ClasspathJarCache INSTANCE =
      enabled()
          ? new ClasspathJarCache(
              Integer.getInteger(MAX_ENTRIES_PROPERTY, defaultMaxEntries()),
              Runtime.getRuntime().maxMemory() / 4)
          : null;

  /**
   * The estimated heap that an open jar keeps, for its file manager and zip file system, and for
   * each file in it, in their indexes and listings.
   */
  @VisibleForTesting static final long ENTRY_WEIGHT = 16 * 1024;

  private static final long FILE_WEIGHT = 300;

  /** The estimated heap of a listing of a jar, and of each file in it. */
  @VisibleForTesting static final long LISTING_WEIGHT = 128;

  @VisibleForTesting static final long LISTED_FILE_WEIGHT = 8;

  /** The estimated heap of whether a jar's manifest class path is empty. */
  @VisibleForTesting static final long MANIFEST_WEIGHT = 256;

  /**
   * What the cache knows of manifests keeps at most this part of the estimated heap, so that jars
   * in use that are more than all of it don't evict their manifests too.
   */
  @VisibleForTesting static final int MANIFEST_SHARE = 16;

  private static boolean enabled() {
    // On Windows, a jar that is open can't be deleted or replaced, as Bazel does with its outputs.
    return Boolean.parseBoolean(System.getProperty(ENABLED_PROPERTY, "true"))
        && !System.getProperty("os.name", "").startsWith("Windows");
  }

  private static int defaultMaxEntries() {
    if (ManagementFactory.getOperatingSystemMXBean() instanceof UnixOperatingSystemMXBean os) {
      return (int) Math.min(Integer.MAX_VALUE, os.getMaxFileDescriptorCount() / 2);
    }
    return 1000;
  }

  private final int maxEntries;

  private final long maxWeight;

  /** The entries. Guarded by this. */
  private final Map<Key, Entry> entries = new HashMap<>();

  /**
   * The estimated heap of the entries, and of what the cache knows of manifests. Guarded by this.
   */
  private long weight;

  /**
   * The jars that the compilations in progress open themselves, which the limit of entries makes
   * room for. Guarded by this.
   */
  private int reservedFiles;

  /** The entries that no session uses, least recently used first. Guarded by this. */
  private final LinkedHashSet<Entry> unused = new LinkedHashSet<>();

  /**
   * Whether the manifest class paths of the jars are empty, least recently used first, each with
   * {@link #MANIFEST_WEIGHT} of estimated heap. Guarded by this.
   */
  private final LinkedHashMap<Path, JarManifest> jarManifests =
      new LinkedHashMap<>(16, 0.75f, true);

  /** The number of entries opened. Guarded by this. */
  private int opened;

  /** The number of times a compilation got an entry that was already open. Guarded by this. */
  private int reused;

  @VisibleForTesting
  ClasspathJarCache(int maxEntries) {
    this(maxEntries, Long.MAX_VALUE);
  }

  @VisibleForTesting
  ClasspathJarCache(int maxEntries, long maxWeight) {
    this.maxEntries = Math.max(0, maxEntries);
    this.maxWeight = Math.max(0, maxWeight);
  }

  /**
   * Makes a compilation use the cache, with a {@link CompilationFSInfo} for its context.
   *
   * @param digests the content digests of the work request's inputs, by path
   */
  void preRegister(Context context, ImmutableMap<String, ByteString> digests) {
    context.put(
        FSInfo.class,
        (Context.Factory<FSInfo>)
            c -> {
              FSInfo fsInfo = new CompilationFSInfo(digests);
              c.put(FSInfo.class, fsInfo);
              return fsInfo;
            });
  }

  /**
   * The file system information of a compilation that uses the cache, which reads the manifest
   * class paths of the jars from the cache, and opens the compilation's {@link Session}.
   */
  final class CompilationFSInfo extends CacheFSInfo {
    private final ImmutableMap<String, ByteString> digests;

    /**
     * The jars that the compilation opened itself, which javac keeps open until its file manager
     * closes, see {@link #makeRoom}. Guarded by the cache.
     */
    private final Set<Path> ownJars = new HashSet<>();

    /**
     * While javac sets up the class path, the jars on it if they are distinct files without
     * manifest class paths, otherwise null.
     */
    @Nullable private Set<Path> distinctJars;

    private CompilationFSInfo(ImmutableMap<String, ByteString> digests) {
      this.digests = digests;
    }

    /**
     * Starts javac's setup of the class path. javac resolves the real path of each entry to drop
     * the duplicates, which takes a system call for each directory of each jar. When the jars are
     * distinct files without manifest class paths, there are none, and their absolute paths do.
     */
    void startClassPath(@Nullable Collection<? extends Path> classPath) {
      distinctJars = null;
      if (classPath == null) {
        return;
      }
      Set<Object> fileKeys = new HashSet<>();
      Set<Path> jars = new HashSet<>();
      try {
        for (Path path : classPath) {
          FileIdentity identity = identity(path);
          if (digest(path) == null
              || identity == null
              || identity.fileKey() == null
              || !fileKeys.add(identity.fileKey())
              || !getJarClassPath(path).isEmpty()) {
            return;
          }
          jars.add(path);
        }
      } catch (IOException e) {
        // javac reports it.
        return;
      }
      distinctJars = jars;
    }

    void endClassPath() {
      distinctJars = null;
    }

    /** Returns whether javac resolved the real path of the file. */
    @VisibleForTesting
    boolean resolvedRealPath(Path file) {
      return canonicalPathCache.containsKey(file);
    }

    @Override
    public Path getCanonicalFile(Path file) {
      Set<Path> jars = distinctJars;
      if (jars != null && jars.contains(file)) {
        // Not cached, so that javac gets the real path for anything else.
        return file.toAbsolutePath();
      }
      return super.getCanonicalFile(file);
    }

    @Override
    public List<Path> getJarClassPath(Path file) throws IOException {
      ByteString digest = digest(file);
      FileIdentity identity = identity(file);
      if (digest == null || identity == null) {
        return super.getJarClassPath(file);
      }
      JarManifest manifest = manifest(file, digest, identity);
      if (manifest != null && manifest.emptyClassPath()) {
        return ImmutableList.of();
      }
      // A manifest class path can have many jars, so only whether it's empty stays cached.
      List<Path> paths = super.getJarClassPath(file);
      remember(file, new JarManifest(digest, identity, paths.isEmpty()));
      return paths;
    }

    /**
     * Returns a session that answers the class path lookups of the compilation, or null if javac
     * should read the class path itself: the class path is empty, or has an entry that isn't a
     * regular {@code .jar} file, that the work request has no digest for, that has a manifest class
     * path, that is also on another location of the compilation, or that can't be opened.
     *
     * @param fileManager the compilation's file manager, which the session binds the files it finds
     *     to
     * @param otherLocations the paths of the compilation's other locations that javac reads jars
     *     from, like the platform class path, where javac shares a jar with the class path
     * @param multiRelease the compilation's multi-release setting, see {@link Option#MULTIRELEASE}
     */
    @Nullable
    Session open(
        BaseFileManager fileManager,
        Collection<? extends Path> classPath,
        Iterable<? extends Path> otherLocations,
        @Nullable String multiRelease) {
      Session session = tryOpen(fileManager, classPath, otherLocations, multiRelease);
      if (session == null) {
        // javac opens the jars itself, so make room for them by closing unused ones.
        makeRoom(classPath);
      }
      return session;
    }

    @Nullable
    private Session tryOpen(
        BaseFileManager fileManager,
        Collection<? extends Path> classPath,
        Iterable<? extends Path> otherLocations,
        @Nullable String multiRelease) {
      List<Path> paths = new ArrayList<>();
      List<ByteString> pathDigests = new ArrayList<>();
      List<FileIdentity> identities = new ArrayList<>();
      for (Path path : classPath) {
        ByteString digest = digest(path);
        FileIdentity identity = identity(path);
        if (digest == null || identity == null || !path.toString().endsWith(".jar")) {
          return null;
        }
        JarManifest manifest = manifest(path, digest, identity);
        if (manifest != null && !manifest.emptyClassPath()) {
          // javac adds the jars of its manifest class path to its class path.
          return null;
        }
        paths.add(path);
        pathDigests.add(digest);
        identities.add(identity);
      }
      if (paths.isEmpty() || onOtherLocations(identities, otherLocations)) {
        return null;
      }
      List<Key> keys = new ArrayList<>(paths.size());
      for (Path path : paths) {
        keys.add(new Key(path, multiRelease));
      }
      Entry[] acquired = new Entry[paths.size()];
      Session session = null;
      try {
        // The cached jars first, so that opening the others doesn't evict them.
        synchronized (ClasspathJarCache.this) {
          for (int i = 0; i < paths.size(); i++) {
            Entry entry = entries.get(keys.get(i));
            if (entry != null && entry.matches(pathDigests.get(i), identities.get(i))) {
              use(entry);
              reused++;
              acquired[i] = entry;
            }
          }
        }
        for (int i = 0; i < paths.size(); i++) {
          if (acquired[i] == null) {
            acquired[i] = acquire(keys.get(i), pathDigests.get(i), identities.get(i));
          }
          if (!acquired[i].shareable()) {
            return null;
          }
        }
        session =
            new Session(fileManager, ImmutableList.copyOf(paths), ImmutableList.copyOf(acquired));
        return session;
      } catch (IOException | RuntimeException e) {
        // javac reads the class path itself then, and reports the problem.
        return null;
      } finally {
        if (session == null) {
          for (Entry entry : acquired) {
            if (entry != null) {
              // An entry that compilations can't share is of no use.
              release(entry, /* retire= */ !entry.shareable());
            }
          }
        }
      }
    }

    /**
     * Returns whether a jar is also on another location, which javac would share it with: the same
     * file, by file key.
     */
    private boolean onOtherLocations(
        List<FileIdentity> identities, Iterable<? extends Path> otherLocations) {
      Set<Object> others = new HashSet<>();
      for (Path path : otherLocations) {
        Optional<BasicFileAttributes> attributes = getAttributes(path);
        if (attributes.isPresent() && attributes.get().isRegularFile()) {
          if (attributes.get().fileKey() == null) {
            // No way to tell.
            return true;
          }
          others.add(attributes.get().fileKey());
        }
      }
      for (FileIdentity identity : identities) {
        if (identity.fileKey() == null ? !others.isEmpty() : others.contains(identity.fileKey())) {
          return true;
        }
      }
      return false;
    }

    /**
     * Closes unused jars so that javac can open the given jars itself, and keeps room for them, and
     * for those it opened before, until {@link #releaseRoom}.
     */
    void makeRoom(Collection<? extends Path> jars) {
      reserve(this, jars);
    }

    /** Releases the room that the compilation made, once javac closed the jars it opened. */
    void releaseRoom() {
      release(this);
    }

    @Nullable
    private ByteString digest(Path path) {
      ByteString digest = digests.get(path.toString());
      return digest == null || digest.isEmpty() ? null : digest;
    }

    /** Returns the identity of a regular file, from the attributes that the compilation read. */
    @Nullable
    private FileIdentity identity(Path path) {
      return getAttributes(path)
          .filter(BasicFileAttributes::isRegularFile)
          .map(FileIdentity::of)
          .orElse(null);
    }
  }

  private Entry acquire(Key key, ByteString digest, FileIdentity identity) throws IOException {
    synchronized (this) {
      Entry entry = entries.get(key);
      if (entry != null && entry.matches(digest, identity)) {
        use(entry);
        reused++;
        return entry;
      }
    }
    // Open outside the lock, so other compilations can keep using the cache meanwhile.
    Entry opened = new Entry(key, digest, identity);
    synchronized (this) {
      Entry existing = entries.get(key);
      if (existing != null && existing.matches(digest, identity)) {
        // Another compilation opened the same jar meanwhile.
        opened.close();
        use(existing);
        reused++;
        return existing;
      }
      if (existing != null) {
        // The jar changed since the entry was opened.
        retire(existing);
      }
      entries.put(key, opened);
      opened.countedWeight = opened.weight();
      weight += opened.countedWeight;
      this.opened++;
      use(opened);
      evictUnused();
      return opened;
    }
  }

  /** Returns what the cache knows of a jar's manifest, if it's for the same digest and file. */
  @Nullable
  private synchronized JarManifest manifest(Path jar, ByteString digest, FileIdentity identity) {
    JarManifest manifest = jarManifests.get(jar);
    return manifest != null && manifest.matches(digest, identity) ? manifest : null;
  }

  private synchronized void remember(Path jar, JarManifest manifest) {
    if (jarManifests.put(jar, manifest) == null) {
      weight += MANIFEST_WEIGHT;
    }
    // The oldest manifests beyond their share, before any jars, as they're cheaper to read again.
    Iterator<Path> eldest = jarManifests.keySet().iterator();
    long manifestLimit = Math.min(maxEntries, maxWeight / MANIFEST_SHARE / MANIFEST_WEIGHT);
    while (jarManifests.size() > manifestLimit) {
      eldest.next();
      eldest.remove();
      weight -= MANIFEST_WEIGHT;
    }
    evictUnused();
  }

  /** Guarded by this. */
  private void use(Entry entry) {
    if (entry.references++ == 0) {
      unused.remove(entry);
    }
  }

  private void release(Entry entry) {
    release(entry, /* retire= */ false);
  }

  private synchronized void release(Entry entry, boolean retire) {
    if (retire) {
      retire(entry);
    } else if (!entry.retired) {
      // Count the listings since the entry was last counted.
      long entryWeight = entry.weight();
      weight += entryWeight - entry.countedWeight;
      entry.countedWeight = entryWeight;
    }
    if (--entry.references == 0) {
      if (entry.retired) {
        entry.close();
      } else {
        unused.add(entry);
      }
    }
    evictUnused();
  }

  /** Removes an entry from the cache, and closes it once no session uses it. Guarded by this. */
  private void retire(Entry entry) {
    if (!entry.retired) {
      entry.retired = true;
      if (entries.remove(entry.key, entry)) {
        weight -= entry.countedWeight;
      }
      unused.remove(entry);
      if (entry.references == 0) {
        entry.close();
      }
    }
  }

  /** Adds jars that a compilation opens itself to its room, and closes unused entries for them. */
  private synchronized void reserve(
      CompilationFSInfo compilation, Collection<? extends Path> jars) {
    int before = compilation.ownJars.size();
    compilation.ownJars.addAll(jars);
    reservedFiles += compilation.ownJars.size() - before;
    evictUnused();
  }

  private synchronized void release(CompilationFSInfo compilation) {
    reservedFiles -= compilation.ownJars.size();
    compilation.ownJars.clear();
  }

  /**
   * Closes the least recently used entries that no session uses, while there are too many with the
   * jars that compilations open themselves, or the estimated heap is too much. Guarded by this.
   */
  private void evictUnused() {
    Iterator<Entry> iterator = unused.iterator();
    while ((entries.size() + reservedFiles > maxEntries || weight > maxWeight)
        && iterator.hasNext()) {
      Entry entry = iterator.next();
      iterator.remove();
      entry.retired = true;
      if (entries.remove(entry.key, entry)) {
        weight -= entry.countedWeight;
      }
      entry.close();
    }
  }

  @VisibleForTesting
  synchronized int size() {
    return entries.size();
  }

  @VisibleForTesting
  synchronized int opened() {
    return opened;
  }

  @VisibleForTesting
  synchronized int reused() {
    return reused;
  }

  @VisibleForTesting
  synchronized int manifests() {
    return jarManifests.size();
  }

  @VisibleForTesting
  synchronized long weight() {
    return weight;
  }

  /** The class path jars of one compilation, in class path order. */
  final class Session implements AutoCloseable {
    private final BaseFileManager fileManager;
    private final ImmutableList<Path> paths;
    private final ImmutableList<Entry> entries;

    /** The indexes of the jars with files in or under each directory, in class path order. */
    private final Map<String, List<Integer>> jarsByDirectory = new HashMap<>();

    /**
     * Whether the session handed out files of each jar, which are the only ones whose reads could
     * have closed it. Writes are guarded by this.
     */
    private final boolean[] handedOut;

    private boolean closed;

    /** Whether another thread closed a jar that the session handed out files of. */
    private boolean lostJars;

    private Session(
        BaseFileManager fileManager, ImmutableList<Path> paths, ImmutableList<Entry> entries) {
      this.fileManager = fileManager;
      this.paths = paths;
      this.entries = entries;
      this.handedOut = new boolean[entries.size()];
      for (int i = 0; i < entries.size(); i++) {
        for (String directory : entries.get(i).directories) {
          jarsByDirectory.computeIfAbsent(directory, d -> new ArrayList<>()).add(i);
        }
      }
    }

    /** Lists the class path like {@link JavacFileManager#list} does. */
    Iterable<JavaFileObject> list(
        String packageName, Set<JavaFileObject.Kind> kinds, boolean recurse) throws IOException {
      ImmutableList.Builder<JavaFileObject> results = ImmutableList.builder();
      String directory = packageName.replace('.', '/');
      for (int i : jarsByDirectory.getOrDefault(directory, ImmutableList.of())) {
        for (PathFileObject file : entries.get(i).list(packageName, kinds, recurse)) {
          results.add(rebind(file, i));
        }
      }
      return results.build();
    }

    /** Finds a class like {@link JavacFileManager#getJavaFileForInput} does. */
    @Nullable
    JavaFileObject getJavaFileForInput(String className, JavaFileObject.Kind kind)
        throws IOException {
      for (int i = 0; i < entries.size(); i++) {
        JavaFileObject file = entries.get(i).getJavaFileForInput(className, kind);
        if (file != null) {
          return rebind(file, i);
        }
      }
      return null;
    }

    /** Finds a file like {@link JavacFileManager#getFileForInput} does. */
    @Nullable
    FileObject getFileForInput(String packageName, String relativeName) throws IOException {
      for (int i = 0; i < entries.size(); i++) {
        FileObject file = entries.get(i).getFileForInput(packageName, relativeName);
        if (file != null) {
          return rebind(file, i);
        }
      }
      return null;
    }

    /**
     * Returns a file object of the compilation's file manager for a file of the jar at the given
     * index, like the one javac creates when it reads the jar itself.
     */
    private JavaFileObject rebind(FileObject file, int index) {
      if (!handedOut[index]) {
        synchronized (this) {
          handedOut[index] = true;
        }
      }
      return PathFileObject.forJarPath(
          fileManager, ((PathFileObject) file).getPath(), paths.get(index));
    }

    /**
     * Ends the session, and retires the jars that it handed out files of and that can't be read
     * anymore, as a read on an interrupted thread closes the jar it reads for all sessions. On an
     * interrupted thread, where reading would close them too, retires all of them.
     */
    @Override
    public synchronized void close() {
      if (!closed) {
        closed = true;
        boolean interrupted = Thread.currentThread().isInterrupted();
        for (int i = 0; i < entries.size(); i++) {
          Entry entry = entries.get(i);
          boolean unreadable =
              !interrupted && (!entry.open() || (handedOut[i] && !entry.readable()));
          lostJars |= unreadable;
          release(entry, interrupted || unreadable);
        }
      }
    }

    /**
     * Returns whether a read on another thread, which was interrupted, closed a jar that the
     * session handed out files of, so the compilation could have failed to read it. Only valid
     * after the session is closed.
     */
    synchronized boolean lostJars() {
      return lostJars;
    }
  }

  /** What an entry is for: a jar, and how javac reads multi-release jars. */
  private record Key(Path path, @Nullable String multiRelease) {}

  /** What identifies a file, to detect a file replaced or modified in place. */
  record FileIdentity(@Nullable Object fileKey, long size, FileTime lastModifiedTime) {
    static FileIdentity of(BasicFileAttributes attributes) {
      return new FileIdentity(
          attributes.fileKey(), attributes.size(), attributes.lastModifiedTime());
    }
  }

  /** Whether a jar's manifest class path is empty, see {@link FSInfo#getJarClassPath}. */
  private record JarManifest(ByteString digest, FileIdentity identity, boolean emptyClassPath) {
    boolean matches(ByteString digest, FileIdentity identity) {
      return this.digest.equals(digest) && this.identity.equals(identity);
    }
  }

  /** A listing of a jar, see {@link JavacFileManager#list}. */
  private record Listing(
      String packageName, ImmutableSet<JavaFileObject.Kind> kinds, boolean recurse) {}

  /** A jar, with the javac file manager that reads it. */
  private static final class Entry {
    private final Key key;
    private final ByteString digest;
    private final FileIdentity identity;
    private final JavacFileManager fileManager;

    /** False if javac added the jars of the jar's manifest class path to the file manager. */
    private final boolean singleJar;

    /** Whether the jar's file system is read-only, so that compilations can share it. */
    private final boolean readOnly;

    /**
     * The directories with files in or under them, like {@code ""}, {@code "com"} and {@code
     * "com/example"}, where a listing can find something.
     */
    private final ImmutableSet<String> directories;

    /** A file of the jar, to check that the jar can still be read, or null if it has none. */
    @Nullable private final Path probe;

    /** The estimated heap of the entry when it opened, see {@link #ENTRY_WEIGHT}. */
    private final long weight;

    /** The files of each listing so far. */
    private final Map<Listing, ImmutableList<PathFileObject>> listings = new ConcurrentHashMap<>();

    /** The file objects of the listings, one for each file. Guarded by this. */
    private final Map<Path, PathFileObject> listedFiles = new HashMap<>();

    /** The estimated heap of the listings, beyond the file objects they share. */
    private final AtomicLong listingWeight = new AtomicLong();

    /** The weight that the cache counts for the entry. Guarded by the cache. */
    private long countedWeight;

    /** The sessions that use the entry. Guarded by the cache. */
    private int references;

    /**
     * Whether the entry is out of the cache, and closes when no session uses it. Guarded by the
     * cache.
     */
    private boolean retired;

    Entry(Key key, ByteString digest, FileIdentity identity) throws IOException {
      this.key = key;
      this.digest = digest;
      this.identity = identity;
      Context context = new Context();
      // The compilation reads the jar's manifest too, and reports the problems.
      Log.instance(context).setWriters(new PrintWriter(Writer.nullWriter()));
      context.put(FSInfo.class, new ReadOnlyJarFSInfo());
      this.fileManager = new JavacFileManager(context, false, UTF_8);
      try {
        if (key.multiRelease() != null) {
          fileManager.handleOption(Option.MULTIRELEASE, key.multiRelease());
        }
        fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, ImmutableList.of(key.path()));
        this.singleJar =
            ImmutableList.copyOf(fileManager.getLocationAsPaths(StandardLocation.CLASS_PATH))
                .equals(ImmutableList.of(key.path()));
        Set<String> directories = new HashSet<>();
        Path probe = null;
        long files = 0;
        if (singleJar) {
          // The zip file system keeps all its entries, also those javac doesn't list.
          try (ZipFile zip = new ZipFile(key.path().toFile())) {
            files = zip.size();
          }
          for (JavaFileObject file :
              fileManager.list(
                  StandardLocation.CLASS_PATH,
                  "",
                  EnumSet.allOf(JavaFileObject.Kind.class),
                  /* recurse= */ true)) {
            // Like /com/example/Foo.class, whose directories are com/example, com and the root.
            Path path = ((PathFileObject) file).getPath();
            for (Path directory = path.getParent();
                directory != null
                    && directories.add(directory.getRoot().relativize(directory).toString());
                directory = directory.getParent()) {}
            if (probe == null) {
              probe = path;
            }
          }
        }
        this.directories = ImmutableSet.copyOf(directories);
        this.probe = probe;
        this.readOnly = probe == null || probe.getFileSystem().isReadOnly();
        this.weight = ENTRY_WEIGHT + FILE_WEIGHT * files;
      } catch (IOException | RuntimeException e) {
        close();
        throw e;
      }
    }

    boolean matches(ByteString digest, FileIdentity identity) {
      return this.digest.equals(digest) && this.identity.equals(identity);
    }

    /** Returns whether compilations can share the entry. */
    boolean shareable() {
      return singleJar && readOnly;
    }

    /** Returns the estimated heap of the entry and its listings. */
    long weight() {
      return weight + listingWeight.get();
    }

    /**
     * Returns whether the jar's file system is open. Lookups only use its index in memory, so they
     * fail only when it's closed, like by a plugin that closed the file system of a file.
     */
    boolean open() {
      return probe == null || probe.getFileSystem().isOpen();
    }

    /** Returns whether the jar can still be read. */
    boolean readable() {
      if (probe == null) {
        return true;
      }
      try (InputStream in = Files.newInputStream(probe)) {
        in.read();
        return true;
      } catch (IOException | RuntimeException e) {
        return false;
      }
    }

    ImmutableList<PathFileObject> list(
        String packageName, Set<JavaFileObject.Kind> kinds, boolean recurse) throws IOException {
      Listing listing = new Listing(packageName, Sets.immutableEnumSet(kinds), recurse);
      ImmutableList<PathFileObject> files = listings.get(listing);
      if (files == null) {
        // Javac's file manager indexes the directories it lists in maps that aren't thread safe.
        synchronized (this) {
          files = listings.get(listing);
          if (files == null) {
            ImmutableList.Builder<PathFileObject> builder = ImmutableList.builder();
            for (JavaFileObject file :
                fileManager.list(StandardLocation.CLASS_PATH, packageName, kinds, recurse)) {
              PathFileObject listed = (PathFileObject) file;
              // Listings of other kinds or with recursion share the file objects.
              builder.add(listedFiles.computeIfAbsent(listed.getPath(), path -> listed));
            }
            files = builder.build();
            listings.put(listing, files);
            listingWeight.addAndGet(LISTING_WEIGHT + LISTED_FILE_WEIGHT * files.size());
          }
        }
      }
      return files;
    }

    @Nullable
    JavaFileObject getJavaFileForInput(String className, JavaFileObject.Kind kind)
        throws IOException {
      return fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, className, kind);
    }

    @Nullable
    FileObject getFileForInput(String packageName, String relativeName) throws IOException {
      return fileManager.getFileForInput(StandardLocation.CLASS_PATH, packageName, relativeName);
    }

    void close() {
      try {
        fileManager.close();
      } catch (IOException e) {
        // The jar was only read.
      }
    }
  }

  /** Opens jars read-only, as compilations share them. */
  private static final class ReadOnlyJarFSInfo extends CacheFSInfo {
    @Override
    @Nullable
    public FileSystemProvider getJarFSProvider() {
      FileSystemProvider provider = super.getJarFSProvider();
      return provider == null ? null : new ReadOnlyJarFileSystemProvider(provider);
    }
  }

  /**
   * The zip file system provider, which opens jars with read-only access. The zip file systems of
   * JDK 21 and earlier don't support it, and are read-only only if the jar is.
   */
  private static final class ReadOnlyJarFileSystemProvider extends FileSystemProvider {
    private final FileSystemProvider delegate;

    ReadOnlyJarFileSystemProvider(FileSystemProvider delegate) {
      this.delegate = delegate;
    }

    @Override
    public FileSystem newFileSystem(Path path, Map<String, ?> env) throws IOException {
      Map<String, Object> readOnly = new HashMap<>(env);
      readOnly.put("accessMode", "readOnly");
      return delegate.newFileSystem(path, readOnly);
    }

    @Override
    public String getScheme() {
      return delegate.getScheme();
    }

    @Override
    public FileSystem newFileSystem(URI uri, Map<String, ?> env) throws IOException {
      return delegate.newFileSystem(uri, env);
    }

    @Override
    public FileSystem getFileSystem(URI uri) {
      return delegate.getFileSystem(uri);
    }

    @Override
    public Path getPath(URI uri) {
      return delegate.getPath(uri);
    }

    @Override
    public SeekableByteChannel newByteChannel(
        Path path, Set<? extends OpenOption> options, FileAttribute<?>... attrs)
        throws IOException {
      return delegate.newByteChannel(path, options, attrs);
    }

    @Override
    public DirectoryStream<Path> newDirectoryStream(
        Path dir, DirectoryStream.Filter<? super Path> filter) throws IOException {
      return delegate.newDirectoryStream(dir, filter);
    }

    @Override
    public void createDirectory(Path dir, FileAttribute<?>... attrs) throws IOException {
      delegate.createDirectory(dir, attrs);
    }

    @Override
    public void delete(Path path) throws IOException {
      delegate.delete(path);
    }

    @Override
    public void copy(Path source, Path target, CopyOption... options) throws IOException {
      delegate.copy(source, target, options);
    }

    @Override
    public void move(Path source, Path target, CopyOption... options) throws IOException {
      delegate.move(source, target, options);
    }

    @Override
    public boolean isSameFile(Path path, Path path2) throws IOException {
      return delegate.isSameFile(path, path2);
    }

    @Override
    public boolean isHidden(Path path) throws IOException {
      return delegate.isHidden(path);
    }

    @Override
    public FileStore getFileStore(Path path) throws IOException {
      return delegate.getFileStore(path);
    }

    @Override
    public void checkAccess(Path path, AccessMode... modes) throws IOException {
      delegate.checkAccess(path, modes);
    }

    @Override
    public <V extends FileAttributeView> V getFileAttributeView(
        Path path, Class<V> type, LinkOption... options) {
      return delegate.getFileAttributeView(path, type, options);
    }

    @Override
    public <A extends BasicFileAttributes> A readAttributes(
        Path path, Class<A> type, LinkOption... options) throws IOException {
      return delegate.readAttributes(path, type, options);
    }

    @Override
    public Map<String, Object> readAttributes(Path path, String attributes, LinkOption... options)
        throws IOException {
      return delegate.readAttributes(path, attributes, options);
    }

    @Override
    public void setAttribute(Path path, String attribute, Object value, LinkOption... options)
        throws IOException {
      delegate.setAttribute(path, attribute, value, options);
    }
  }
}
