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
package com.google.devtools.build.lib.vfs;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import java.io.IOException;
import java.io.InputStream;
import java.util.Collection;
import org.junit.Test;
import org.junit.function.ThrowingRunnable;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for the default read-only behavior of {@link FileSystem}. */
@RunWith(JUnit4.class)
public final class FileSystemReadonlyTest {
  private static final PathFragment PATH = PathFragment.create("/some/path");
  private static final String EXPECTED_MESSAGE =
      "FileSystemReadonlyTest$MinimalReadonlyFileSystem does not support mutating operations";

  private final MinimalReadonlyFileSystem fs = new MinimalReadonlyFileSystem();

  @Test
  public void capabilities_returnFalseByDefault() {
    assertThat(fs.supportsModifications(PATH)).isFalse();
    assertThat(fs.supportsSymbolicLinksNatively(PATH)).isFalse();
    assertThat(fs.supportsHardLinksNatively(PATH)).isFalse();
  }

  @Test
  public void mutatingOperations_throwIoExceptionWithoutReadingFilesystem() {
    ImmutableList<ThrowingRunnable> mutatingOperations =
        ImmutableList.of(
            () -> fs.createDirectory(PATH),
            () -> fs.createDirectoryAndParents(PATH),
            () -> fs.delete(PATH),
            () -> fs.deleteTree(PATH),
            () -> fs.deleteTreesBelow(PATH),
            () -> fs.setLastModifiedTimeNanos(PATH, 0L),
            () -> fs.createSymbolicLink(PATH, PATH, SymlinkTargetType.UNSPECIFIED),
            () -> fs.setReadable(PATH, true),
            () -> fs.setWritable(PATH, true),
            () -> fs.setExecutable(PATH, true),
            () -> fs.chmod(PATH, 0755),
            () -> fs.getOutputStream(PATH, false, false),
            () -> fs.createReadWriteByteChannel(PATH),
            () -> fs.renameTo(PATH, PATH),
            () -> fs.createHardLink(PATH, PATH),
            () -> fs.createFSDependentHardLink(PATH, PATH),
            () -> fs.createTempDirectory(PATH, "prefix"));

    for (ThrowingRunnable operation : mutatingOperations) {
      assertThat(assertThrows(IOException.class, operation))
          .hasMessageThat()
          .isEqualTo(EXPECTED_MESSAGE);
    }
  }

  private static final class MinimalReadonlyFileSystem extends FileSystem {
    MinimalReadonlyFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public boolean mayBeCaseOrNormalizationInsensitive() {
      return false;
    }

    @Override
    public long getFileSize(PathFragment path, boolean followSymlinks) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public long getLastModifiedTimeNanos(PathFragment path, boolean followSymlinks) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public FileStatus stat(PathFragment path, boolean followSymlinks) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public PathFragment readSymbolicLink(PathFragment path) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public Collection<String> getDirectoryEntries(PathFragment path) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public boolean isReadable(PathFragment path) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public boolean isWritable(PathFragment path) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public boolean isExecutable(PathFragment path) {
      throw new AssertionError("Unexpected read call");
    }

    @Override
    public InputStream getInputStream(PathFragment path) {
      throw new AssertionError("Unexpected read call");
    }
  }
}
