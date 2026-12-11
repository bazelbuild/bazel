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
package com.google.devtools.build.lib.remote.common;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public class LazyFileOutputStreamTest {
  private final Path path = new InMemoryFileSystem(DigestHashFunction.SHA256).getPath("/out");

  @Test
  public void write_opensFileLazily() throws IOException {
    LazyFileOutputStream out = new LazyFileOutputStream(path);
    assertThat(path.exists()).isFalse();

    out.write(new byte[] {'a', 'b'});
    out.close();

    assertThat(FileSystemUtils.readContent(path)).isEqualTo(new byte[] {'a', 'b'});
  }

  @Test
  public void writeAfterCloseBeforeFirstWrite_throwsAndDoesNotOpenFile() throws IOException {
    LazyFileOutputStream out = new LazyFileOutputStream(path);
    // A canceled download closes the stream before it received any data.
    out.close();

    // A write from the still running download must not open a file that nothing closes.
    assertThrows(IOException.class, () -> out.write(new byte[] {'a'}));
    assertThrows(IOException.class, () -> out.write('a'));
    assertThrows(IOException.class, out::syncIfPossible);
    assertThat(path.exists()).isFalse();
  }

  @Test
  public void closeWhileFileIsBeingOpened_closesTheOpenedFile() throws Exception {
    BlockingOpenFileSystem fs = new BlockingOpenFileSystem();
    LazyFileOutputStream out = new LazyFileOutputStream(fs.getPath("/out"));

    // The download thread starts to open the file and is stopped inside getOutputStream.
    Thread download =
        new Thread(
            () -> {
              try {
                out.write('a');
              } catch (IOException e) {
                // The stream was closed first; nothing was opened.
              }
            });
    download.start();
    fs.opening.await();

    // The cancellation closes the stream meanwhile. It either finishes or waits for the write.
    Thread cancel =
        new Thread(
            () -> {
              try {
                out.close();
              } catch (IOException e) {
                throw new IllegalStateException(e);
              }
            });
    cancel.start();
    while (cancel.isAlive() && cancel.getState() != Thread.State.BLOCKED) {
      Thread.onSpinWait();
    }

    fs.proceed.countDown();
    download.join();
    cancel.join();

    assertThat(fs.opened.get()).isTrue();
    assertThat(fs.openedStreamClosed.get()).isTrue();
  }

  /** Stops in {@link #getOutputStream} until {@link #proceed} is released. */
  private static final class BlockingOpenFileSystem extends InMemoryFileSystem {
    final CountDownLatch opening = new CountDownLatch(1);
    final CountDownLatch proceed = new CountDownLatch(1);
    final AtomicBoolean opened = new AtomicBoolean();
    final AtomicBoolean openedStreamClosed = new AtomicBoolean();

    BlockingOpenFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public OutputStream getOutputStream(PathFragment path, boolean append, boolean internal)
        throws IOException {
      opening.countDown();
      try {
        proceed.await();
      } catch (InterruptedException e) {
        throw new IllegalStateException(e);
      }
      opened.set(true);
      return new FilterOutputStream(super.getOutputStream(path, append, internal)) {
        @Override
        public void close() throws IOException {
          openedStreamClosed.set(true);
          super.close();
        }
      };
    }
  }
}
