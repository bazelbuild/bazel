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

import static com.google.common.truth.Truth.assertThat;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.NotDirectoryException;
import java.nio.file.Path;
import java.nio.file.WatchKey;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests the traversal and failure semantics of parallel watch registration. */
@RunWith(JUnit4.class)
public final class ParallelWatchRegistrarTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  @Test
  public void register_skipsIgnoredDirectoriesAndDoesNotFollowSymlinks() throws Exception {
    Path root = temporaryFolder.newFolder("root").toPath();
    Path nested = Files.createDirectories(root.resolve("nested/child"));
    Path unicode = Files.createDirectory(root.resolve("unicodé"));
    Path ignored = Files.createDirectories(root.resolve("ignored/child")).getParent();
    Files.writeString(root.resolve("file"), "contents");
    Path outside = temporaryFolder.newFolder("outside").toPath();
    Files.createDirectory(outside.resolve("child"));
    Files.createSymbolicLink(root.resolve("link"), outside);
    Files.createSymbolicLink(root.resolve("broken"), root.resolve("missing"));

    var registrations =
        ParallelWatchRegistrar.register(
            root, path -> path.startsWith(ignored), path -> mock(WatchKey.class));

    assertThat(registrations.stream().map(ParallelWatchRegistrar.Registration::path).toList())
        .containsExactly(root, nested.getParent(), nested, unicode);
    for (var registration : registrations) {
      assertThat(registration.key()).isNotNull();
    }
  }

  @Test
  public void register_visitsSiblingDirectoriesConcurrentlyAfterTheirParent() throws Exception {
    Path root = temporaryFolder.newFolder("root").toPath();
    Files.createDirectories(root.resolve("first/child"));
    Files.createDirectories(root.resolve("second/child"));
    var registered = ConcurrentHashMap.<Path>newKeySet();
    var siblingsStarted = new CountDownLatch(2);

    var registrations =
        ParallelWatchRegistrar.register(
            root,
            path -> false,
            path -> {
              if (!path.equals(root)) {
                assertThat(registered).contains(path.getParent());
              }
              if (path.getParent().equals(root)) {
                siblingsStarted.countDown();
                await(siblingsStarted);
              }
              assertThat(registered.add(path)).isTrue();
              return mock(WatchKey.class);
            });

    assertThat(registered).hasSize(5);
    assertThat(registrations).hasSize(5);
  }

  @Test
  public void register_findsChildrenCreatedDuringRegistration() throws Exception {
    Path root = temporaryFolder.newFolder("root").toPath();
    Path created = root.resolve("created");
    Path grandchild = created.resolve("grandchild");

    var registrations =
        ParallelWatchRegistrar.register(
            root,
            path -> false,
            path -> {
              if (path.equals(root)) {
                Files.createDirectory(created);
              } else if (path.equals(created)) {
                Files.createDirectory(grandchild);
              }
              return mock(WatchKey.class);
            });

    assertThat(registrations.stream().map(ParallelWatchRegistrar.Registration::path).toList())
        .containsExactly(root, created, grandchild);
  }

  @Test
  public void register_skipsDirectoriesThatVanishOrBecomeFiles() throws Exception {
    Path root = temporaryFolder.newFolder("root").toPath();
    Path vanished = Files.createDirectory(root.resolve("vanished"));
    Path replaced = Files.createDirectory(root.resolve("replaced"));
    Path surviving = Files.createDirectory(root.resolve("surviving"));

    var registrations =
        ParallelWatchRegistrar.register(
            root,
            path -> false,
            path -> {
              if (path.equals(vanished)) {
                Files.delete(path);
                throw new NoSuchFileException(path.toString());
              }
              if (path.equals(replaced)) {
                Files.delete(path);
                Files.writeString(path, "contents");
                throw new NotDirectoryException(path.toString());
              }
              return mock(WatchKey.class);
            });

    assertThat(registrations.stream().map(ParallelWatchRegistrar.Registration::path).toList())
        .containsExactly(root, surviving);
  }

  @Test
  public void register_reportsInaccessibleRoot() throws Exception {
    Path root = temporaryFolder.newFolder("root").toPath();
    var failure = new NoSuchFileException(root.toString());

    assertThat(
            assertThrows(
                NoSuchFileException.class,
                () ->
                    ParallelWatchRegistrar.register(
                        root,
                        path -> false,
                        path -> {
                          Files.delete(path);
                          throw failure;
                        })))
        .isSameInstanceAs(failure);
    assertThrows(
        NoSuchFileException.class,
        () -> ParallelWatchRegistrar.register(root, path -> false, path -> mock(WatchKey.class)));
  }

  @Test
  public void register_doesNotTraverseSymlinkRoot() throws Exception {
    Path root = temporaryFolder.newFolder("root").toPath();
    Path link = root.resolve("link");
    Files.createSymbolicLink(link, temporaryFolder.newFolder("outside").toPath());
    var calls = new AtomicInteger();

    assertThat(
            ParallelWatchRegistrar.register(
                link,
                path -> false,
                path -> {
                  calls.incrementAndGet();
                  return mock(WatchKey.class);
                }))
        .isEmpty();
    assertThat(calls.get()).isEqualTo(0);
  }

  @Test
  public void register_reportsWatchFailureAfterWorkersFinish() throws Exception {
    Path root = temporaryFolder.newFolder("root").toPath();
    Path failing = Files.createDirectory(root.resolve("failing"));
    Files.createDirectory(root.resolve("other"));
    var started = new CountDownLatch(2);
    var active = new AtomicInteger();
    var completed = new AtomicInteger();
    var failure = new IOException("watch limit reached");

    var thrown =
        assertThrows(
            IOException.class,
            () ->
                ParallelWatchRegistrar.register(
                    root,
                    path -> false,
                    path -> {
                      if (path.equals(root)) {
                        return mock(WatchKey.class);
                      }
                      active.incrementAndGet();
                      try {
                        started.countDown();
                        await(started);
                        if (path.equals(failing)) {
                          throw failure;
                        }
                        return mock(WatchKey.class);
                      } finally {
                        active.decrementAndGet();
                        completed.incrementAndGet();
                      }
                    }));

    assertThat(thrown).isSameInstanceAs(failure);
    assertThat(active.get()).isEqualTo(0);
    assertThat(completed.get()).isEqualTo(2);
  }

  private static void await(CountDownLatch latch) throws IOException {
    try {
      assertThat(latch.await(30, SECONDS)).isTrue();
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IOException(e);
    }
  }
}
