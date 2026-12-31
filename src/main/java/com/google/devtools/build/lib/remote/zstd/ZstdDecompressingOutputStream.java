// Copyright 2021 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote.zstd;

import com.github.luben.zstd.RecyclingBufferPool;
import com.github.luben.zstd.ZstdInputStreamNoFinalizer;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Queue;
import java.util.concurrent.ArrayBlockingQueue;

/** An {@link OutputStream} that decompresses zstd data as it is written. */
public final class ZstdDecompressingOutputStream extends OutputStream {
  // Keep at most 1 MiB of idle buffers for transferring decompressed bytes to the destination.
  private static final Queue<byte[]> transferBuffers = new ArrayBlockingQueue<>(64);

  private final OutputStream out;
  private InputStream inner;
  private final ZstdInputStreamNoFinalizer zis;

  public ZstdDecompressingOutputStream(OutputStream out) throws IOException {
    this.out = out;
    zis =
        new ZstdInputStreamNoFinalizer(
                new InputStream() {
                  @Override
                  public int read() throws IOException {
                    return inner.read();
                  }

                  @Override
                  public int read(byte[] b, int off, int len) throws IOException {
                    return inner.read(b, off, len);
                  }
                },
                RecyclingBufferPool.INSTANCE)
            .setContinuous(true);
  }

  @Override
  public void write(int b) throws IOException {
    write(new byte[] {(byte) b}, 0, 1);
  }

  @Override
  public void write(byte[] b, int off, int len) throws IOException {
    writeFrom(new ByteArrayInputStream(b, off, len));
  }

  /**
   * Reads a compressed chunk without closing or retaining {@code input}. A zstd frame may span
   * multiple chunks.
   */
  public void writeFrom(InputStream input) throws IOException {
    byte[] buffer = transferBuffers.poll();
    if (buffer == null) {
      buffer = new byte[16 * 1024];
    }
    try {
      inner = input;
      int read;
      while ((read = zis.read(buffer)) != -1) {
        out.write(buffer, 0, read);
      }
    } finally {
      inner = null;
      transferBuffers.offer(buffer);
    }
  }

  @Override
  public void close() throws IOException {
    closeShallow();
    out.close();
  }

  /**
   * Free resources related to decompression without closing the underlying {@link OutputStream}.
   */
  public void closeShallow() throws IOException {
    zis.close();
  }
}
