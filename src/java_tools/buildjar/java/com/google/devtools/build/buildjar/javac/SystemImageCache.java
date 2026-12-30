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

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.buildjar.javac.ClasspathJarCache.FileIdentity;
import com.google.protobuf.ByteString;
import com.sun.tools.javac.file.Locations;
import java.io.IOException;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.net.URI;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.Map;
import javax.annotation.Nullable;
import javax.tools.JavaFileManager.Location;
import javax.tools.StandardLocation;

/**
 * Keeps the system images of a persistent worker open across compilations.
 *
 * <p>For a system image other than the one of its own runtime, like the image of the Java runtime
 * that Bazel compiles for, javac opens a new jrt file system for every compilation, which loads the
 * image's {@code jrt-fs.jar} in a new class loader. This cache keeps the jrt file system of each
 * image open. Before javac lists the system modules of a compilation, {@link #listModules} has it
 * list them in that file system, as javac does when it opens the image itself. So the compilation
 * has module locations of its own, which javac changes and reads as without the cache, and shares
 * the file system only, which is read only, like javac shares the jrt file system of its own
 * runtime's image across compilations.
 *
 * <p>javac has no API for that, so the cache sets the directory of the modules in javac's handler
 * of the system modules, and is off if it can't, like without {@code
 * --add-opens=jdk.compiler/com.sun.tools.javac.file=ALL-UNNAMED}.
 *
 * <p>An image is reused only for the same path, the same content digests of its {@code lib/modules}
 * and {@code lib/jrt-fs.jar} from the work request, and the same files. Images that compilations no
 * longer use are closed, least recently used first, while there are more than {@link
 * #MAX_UNUSED_IMAGES} of them. A compilation that ends on an interrupted thread retires its image,
 * as a read on an interrupted thread can close the image for all compilations, and so does a closed
 * file system, like by a plugin that closes the file system of a path it found.
 */
final class SystemImageCache {

  /** Disables the cache with {@code -D<property>=false}. */
  static final String ENABLED_PROPERTY =
      "com.google.devtools.build.buildjar.javac.system_image_cache";

  /** The images to keep open when no compilation uses them, each for a Java runtime. */
  private static final int MAX_UNUSED_IMAGES = 4;

  /** What the cache sets in javac's handler of the system modules, or null if it can't. */
  @Nullable private static final SystemModulesHandler HANDLER = SystemModulesHandler.find();

  /** The cache of the worker, or null if disabled. */
  @Nullable
  static final SystemImageCache INSTANCE =
      enabled() && HANDLER != null ? new SystemImageCache(MAX_UNUSED_IMAGES) : null;

  private static boolean enabled() {
    // On Windows, a file that is open can't be deleted or replaced, as Bazel does with its inputs.
    // Without memory mapping, a read on an interrupted thread closes an image for all compilations.
    return Boolean.parseBoolean(System.getProperty(ENABLED_PROPERTY, "true"))
        && Boolean.parseBoolean(System.getProperty("jdk.image.map.all", "true"))
        && !System.getProperty("os.name", "").startsWith("Windows");
  }

  private final int maxUnused;

  /** The images by path. Guarded by this. */
  private final Map<Path, Image> images = new HashMap<>();

  /** The images that no compilation uses, least recently used first. Guarded by this. */
  private final LinkedHashSet<Image> unused = new LinkedHashSet<>();

  /** The number of images opened. Guarded by this. */
  private int opened;

  /** The number of times a compilation got an image that was already open. Guarded by this. */
  private int reused;

  @VisibleForTesting
  SystemImageCache(int maxUnused) {
    this.maxUnused = Math.max(0, maxUnused);
  }

  /**
   * Returns the image at the given path for a compilation, which releases it when it ends, or null
   * if the compilation should open it itself: it's the image of javac's runtime, the work request
   * has no digests for its files, or it can't be opened, which javac reports then.
   *
   * @param digests the content digests of the work request's inputs, by path
   */
  @Nullable
  Image acquire(Path system, ImmutableMap<String, ByteString> digests) {
    ImageFiles files = ImageFiles.of(system, digests);
    if (files == null || currentRuntime(system)) {
      return null;
    }
    synchronized (this) {
      Image image = images.get(system);
      if (image != null && image.reusable(files)) {
        use(image);
        reused++;
        return image;
      }
    }
    // Open outside the lock, so other compilations can keep using the cache meanwhile.
    Image opened;
    try {
      opened = new Image(system, files);
    } catch (IOException | RuntimeException e) {
      return null;
    }
    synchronized (this) {
      Image existing = images.get(system);
      if (existing != null && existing.reusable(files)) {
        // Another compilation opened the same image meanwhile.
        opened.close();
        use(existing);
        reused++;
        return existing;
      }
      if (existing != null) {
        // The image changed since it was opened, or its file system was closed.
        retire(existing);
      }
      images.put(system, opened);
      this.opened++;
      use(opened);
      return opened;
    }
  }

  /**
   * Returns whether javac uses the jrt file system of its own runtime for the image, which it
   * shares.
   */
  private static boolean currentRuntime(Path system) {
    try {
      return Files.isSameFile(system, Path.of(System.getProperty("java.home")));
    } catch (IOException e) {
      return false;
    }
  }

  /**
   * Ends a compilation's use of an image.
   *
   * @param retire whether to remove the image from the cache, so later compilations open it again
   * @return whether the image's file system was closed while the compilation used it, like by a
   *     plugin that closed the file system of a path it found
   */
  synchronized boolean release(Image image, boolean retire) {
    boolean closed = !image.fileSystem.isOpen();
    if (retire || closed) {
      retire(image);
    }
    if (--image.references == 0) {
      if (image.retired) {
        image.close();
      } else {
        unused.add(image);
        evictUnused();
      }
    }
    return closed;
  }

  /**
   * Makes javac list the system modules of a compilation in the jrt file system of the image at the
   * given path, if it hasn't listed them yet, so that the compilation doesn't open the image
   * itself.
   *
   * @param locations the locations of the compilation's file manager, whose system modules are the
   *     image
   * @param digests the content digests of the work request's inputs, by path
   * @return the image, which the compilation uses until it ends, or null if javac lists the modules
   *     itself, see {@link #acquire}
   */
  @Nullable
  Image listModules(Locations locations, Path system, ImmutableMap<String, ByteString> digests) {
    Object handler = HANDLER == null ? null : HANDLER.unlisted(locations);
    if (handler == null) {
      return null;
    }
    Image image = acquire(system, digests);
    if (image != null && !HANDLER.setModules(handler, image.modules)) {
      release(image, /* retire= */ false);
      return null;
    }
    return image;
  }

  /** Guarded by this. */
  private void use(Image image) {
    if (image.references++ == 0) {
      unused.remove(image);
    }
  }

  /**
   * Removes an image from the cache, and closes it once no compilation uses it. Guarded by this.
   */
  private void retire(Image image) {
    if (!image.retired) {
      image.retired = true;
      images.remove(image.system, image);
      if (unused.remove(image)) {
        image.close();
      }
    }
  }

  /** Closes the least recently used images that no compilation uses beyond the limit. */
  private void evictUnused() {
    Iterator<Image> iterator = unused.iterator();
    while (unused.size() > maxUnused) {
      Image image = iterator.next();
      iterator.remove();
      image.retired = true;
      images.remove(image.system, image);
      image.close();
    }
  }

  @VisibleForTesting
  synchronized int size() {
    return images.size();
  }

  @VisibleForTesting
  synchronized int opened() {
    return opened;
  }

  @VisibleForTesting
  synchronized int reused() {
    return reused;
  }

  /**
   * The fields of javac's handler of the system modules that it lists the modules with: the
   * directory of the modules in the image's jrt file system, which it sets when it opens the image,
   * and the module table, which is null until it lists them.
   */
  private record SystemModulesHandler(Method getHandler, Field modules, Field moduleTable) {

    @Nullable
    static SystemModulesHandler find() {
      try {
        Method getHandler = Locations.class.getDeclaredMethod("getHandler", Location.class);
        Class<?> handler =
            Class.forName(Locations.class.getName() + "$SystemModulesLocationHandler");
        Field modules = handler.getDeclaredField("modules");
        Field moduleTable = handler.getDeclaredField("moduleTable");
        if (modules.getType() != Path.class) {
          return null;
        }
        getHandler.setAccessible(true);
        modules.setAccessible(true);
        moduleTable.setAccessible(true);
        return new SystemModulesHandler(getHandler, modules, moduleTable);
      } catch (ReflectiveOperationException | RuntimeException e) {
        // Another javac, or javac's internals aren't open to JavaBuilder.
        return null;
      }
    }

    /** javac's handler of the system modules, or null if it listed them already. */
    @Nullable
    Object unlisted(Locations locations) {
      try {
        Object handler = getHandler.invoke(locations, StandardLocation.SYSTEM_MODULES);
        return modules.getDeclaringClass().isInstance(handler) && moduleTable.get(handler) == null
            ? handler
            : null;
      } catch (ReflectiveOperationException | RuntimeException e) {
        return null;
      }
    }

    /** Sets the directory of the modules that javac lists the modules in. */
    boolean setModules(Object handler, Path modules) {
      try {
        this.modules.set(handler, modules);
        return true;
      } catch (ReflectiveOperationException | RuntimeException e) {
        return false;
      }
    }
  }

  /** What identifies the files of an image. */
  private record ImageFiles(
      ByteString modulesDigest, FileIdentity modules, ByteString jrtFsDigest, FileIdentity jrtFs) {

    /** Returns the files of the image, or null if the work request has no digests for them. */
    @Nullable
    static ImageFiles of(Path system, ImmutableMap<String, ByteString> digests) {
      Path modules = system.resolve("lib").resolve("modules");
      Path jrtFs = system.resolve("lib").resolve("jrt-fs.jar");
      ByteString modulesDigest = digests.get(modules.toString());
      ByteString jrtFsDigest = digests.get(jrtFs.toString());
      if (modulesDigest == null
          || modulesDigest.isEmpty()
          || jrtFsDigest == null
          || jrtFsDigest.isEmpty()) {
        return null;
      }
      FileIdentity modulesIdentity = identity(modules);
      FileIdentity jrtFsIdentity = identity(jrtFs);
      return modulesIdentity == null || jrtFsIdentity == null
          ? null
          : new ImageFiles(modulesDigest, modulesIdentity, jrtFsDigest, jrtFsIdentity);
    }

    @Nullable
    private static FileIdentity identity(Path path) {
      try {
        BasicFileAttributes attributes = Files.readAttributes(path, BasicFileAttributes.class);
        return attributes.isRegularFile() ? FileIdentity.of(attributes) : null;
      } catch (IOException e) {
        return null;
      }
    }
  }

  /** A system image, with its jrt file system. */
  static final class Image {
    private final Path system;
    private final ImageFiles files;
    private final FileSystem fileSystem;

    /** The directory of the modules in the file system. */
    private final Path modules;

    /** The compilations that use the image. Guarded by the cache. */
    private int references;

    /**
     * Whether the image is out of the cache, and closes when no compilation uses it. Guarded by the
     * cache.
     */
    private boolean retired;

    private boolean closed;

    private Image(Path system, ImageFiles files) throws IOException {
      this.system = system;
      this.files = files;
      // As javac opens the image of another runtime.
      this.fileSystem =
          FileSystems.newFileSystem(
              URI.create("jrt:/"), ImmutableMap.of("java.home", system.toString()));
      this.modules = fileSystem.getPath("/modules");
    }

    Path system() {
      return system;
    }

    /** Returns whether a compilation of the given files can use the image. */
    private boolean reusable(ImageFiles files) {
      return this.files.equals(files) && fileSystem.isOpen();
    }

    @VisibleForTesting
    Path modules() {
      return modules;
    }

    @VisibleForTesting
    synchronized boolean closed() {
      return closed;
    }

    private synchronized void close() {
      if (!closed) {
        closed = true;
        try {
          fileSystem.close();
        } catch (IOException e) {
          // The image was only read.
        }
      }
    }
  }
}
