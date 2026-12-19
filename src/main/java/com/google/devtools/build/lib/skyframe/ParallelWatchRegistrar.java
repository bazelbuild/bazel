// Copyright 2026 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe;

import java.io.IOException;
import java.nio.file.DirectoryIteratorException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.NoSuchFileException;
import java.nio.file.NotDirectoryException;
import java.nio.file.Path;
import java.nio.file.WatchKey;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinTask;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Predicate;

/**
 * Registers an initial directory tree without mutating the watcher's directory map concurrently.
 */
final class ParallelWatchRegistrar {
  record Registration(WatchKey key, Path path) {}

  @FunctionalInterface
  interface DirectoryRegistrar {
    WatchKey register(Path path) throws IOException;
  }

  private static final int PARALLELISM =
      Math.min(32, Math.max(4, Runtime.getRuntime().availableProcessors()));

  private final Path root;
  private final Predicate<Path> isIgnored;
  private final DirectoryRegistrar registerDirectory;
  private final ConcurrentLinkedQueue<Registration> registrations = new ConcurrentLinkedQueue<>();
  private final AtomicReference<IOException> failure = new AtomicReference<>();

  private ParallelWatchRegistrar(
      Path root, Predicate<Path> isIgnored, DirectoryRegistrar registerDirectory) {
    this.root = root;
    this.isIgnored = isIgnored;
    this.registerDirectory = registerDirectory;
  }

  static List<Registration> register(
      Path root, Predicate<Path> isIgnored, DirectoryRegistrar registerDirectory)
      throws IOException {
    if (!Files.readAttributes(root, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS)
        .isDirectory()) {
      return List.of();
    }
    var registrar = new ParallelWatchRegistrar(root, isIgnored, registerDirectory);
    // Wait for every worker even on failure, before the caller can close the watch service.
    try (var pool = new ForkJoinPool(PARALLELISM)) {
      pool.invoke(ForkJoinTask.adapt(() -> registrar.visit(root)));
    }
    IOException failure = registrar.failure.get();
    if (failure != null) {
      throw failure;
    }
    return new ArrayList<>(registrar.registrations);
  }

  private void visit(Path directory) {
    if (failure.get() != null || isIgnored.test(directory)) {
      return;
    }
    WatchKey key;
    try {
      // Watch the parent before listing it so concurrently created children cannot be missed.
      key = registerDirectory.register(directory);
    } catch (NoSuchFileException | NotDirectoryException e) {
      if (directory.equals(root)) {
        failure.compareAndSet(null, e);
      }
      return;
    } catch (IOException e) {
      failure.compareAndSet(null, e);
      return;
    }
    registrations.add(new Registration(key, directory));

    List<ForkJoinTask<?>> children = new ArrayList<>();
    try (DirectoryStream<Path> entries = Files.newDirectoryStream(directory)) {
      for (Path child : entries) {
        if (failure.get() != null) {
          break;
        }
        BasicFileAttributes attributes;
        try {
          attributes =
              Files.readAttributes(child, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
        } catch (NoSuchFileException e) {
          continue;
        } catch (IOException e) {
          if (!isIgnored.test(child)) {
            failure.compareAndSet(null, e);
          }
          continue;
        }
        if (attributes.isDirectory()) {
          children.add(ForkJoinTask.adapt(() -> visit(child)).fork());
        }
      }
    } catch (NoSuchFileException | NotDirectoryException e) {
      if (directory.equals(root)) {
        failure.compareAndSet(null, e);
      }
    } catch (DirectoryIteratorException e) {
      failure.compareAndSet(null, e.getCause());
    } catch (IOException e) {
      failure.compareAndSet(null, e);
    }
    for (ForkJoinTask<?> child : children) {
      child.join();
    }
  }
}
