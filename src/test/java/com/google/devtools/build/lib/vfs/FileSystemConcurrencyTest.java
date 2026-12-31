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
package com.google.devtools.build.lib.vfs;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.util.FileSystems;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for overlapping {@link FileSystem} operations. */
@RunWith(JUnit4.class)
public class FileSystemConcurrencyTest {
  Path workingDir;

  @Before
  public final void initializeFileSystem() throws Exception  {
    FileSystem testFS = FileSystems.getNativeFileSystem();

    // Resolve symbolic links in the temp dir:
    workingDir = testFS.getPath(new File(TestUtils.tmpDir()).getCanonicalPath());
  }

  @Test
  public void getDigest_nestedReadCannotOverwriteOuterBuffer() throws Exception {
    var fs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public InputStream getInputStream(PathFragment path) {
            byte depth = (byte) path.segmentCount();
            return new ByteArrayInputStream(new byte[] {depth}) {
              @Override
              public int read(byte[] buffer) throws IOException {
                int count = super.read(buffer);
                PathFragment parent = path.getParentDirectory();
                if (count > 0 && parent != null) {
                  getDigest(parent);
                  assertThat(buffer[0]).isEqualTo(depth);
                }
                return count;
              }
            };
          }
        };
    // Nested reads on one thread all start at the same slot and exhaust the nearby slots.
    byte[] actual = fs.getDigest(PathFragment.create("/a/b/c/d/e"));
    assertThat(actual)
        .isEqualTo(DigestHashFunction.SHA256.getHashFunction().hashBytes(new byte[] {5}).asBytes());
  }

  @Test
  public void testConcurrentSymlinkModifications() throws Exception {
    Path xFile = workingDir.getRelative("file");
    FileSystemUtils.createEmptyFile(xFile);

    Path xLinkToFile = workingDir.getRelative("link");

    AtomicBoolean run = new AtomicBoolean(true);
    TestThread createThread =
        new TestThread(
            () -> {
              while (run.get()) {
                // Note: replacing this lstat() with a stat() causes it to fail with EINVAL on macOS
                // under the race condition, which appears to be a kernel bug.
                if (!xLinkToFile.exists(Symlinks.NOFOLLOW)) {
                  xLinkToFile.createSymbolicLink(xFile);
                }
              }
            });
    TestThread deleteThread =
        new TestThread(
            () -> {
              while (run.get()) {
                if (xLinkToFile.exists(Symlinks.NOFOLLOW)) {
                  xLinkToFile.delete();
                }
              }
            });
    createThread.start();
    deleteThread.start();
    Thread.sleep(1000);
    run.set(false);
    createThread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    deleteThread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
  }

}
