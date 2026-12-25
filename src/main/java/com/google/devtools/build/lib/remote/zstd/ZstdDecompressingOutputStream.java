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

import com.github.luben.zstd.ZstdDecompressCtx;
import com.github.luben.zstd.ZstdException;
import com.github.luben.zstd.ZstdIOException;
import com.github.luben.zstd.ZstdInputStreamNoFinalizer;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.util.Objects;
import java.util.concurrent.ArrayBlockingQueue;
import javax.annotation.Nullable;

/** An {@link OutputStream} that use zstd to decompress the content. */
public final class ZstdDecompressingOutputStream extends OutputStream {
  private static final int SRC_BUFFER_SIZE = (int) ZstdInputStreamNoFinalizer.recommendedDInSize();
  private static final int DST_BUFFER_SIZE = (int) ZstdInputStreamNoFinalizer.recommendedDOutSize();

  // A decompression context allocates its window buffer when it starts a frame and keeps it for
  // later frames, so reusing contexts avoids allocating and freeing native memory per download.
  private static final ArrayBlockingQueue<Decompressor> idleDecompressors =
      new ArrayBlockingQueue<>(Runtime.getRuntime().availableProcessors());

  private static final class Decompressor {
    private final ZstdDecompressCtx ctx = new ZstdDecompressCtx();
    private final ByteBuffer src = ByteBuffer.allocateDirect(SRC_BUFFER_SIZE);
    private final ByteBuffer dst = ByteBuffer.allocateDirect(DST_BUFFER_SIZE);
    private final byte[] transfer = new byte[DST_BUFFER_SIZE];
  }

  private final OutputStream out;
  @Nullable private Decompressor decompressor;
  private boolean closed;

  public ZstdDecompressingOutputStream(OutputStream out) {
    this.out = out;
  }

  @Override
  public void write(int b) throws IOException {
    write(new byte[] {(byte) b}, 0, 1);
  }

  @Override
  public synchronized void write(byte[] b, int off, int len) throws IOException {
    Objects.checkFromIndexSize(off, len, b.length);
    if (closed) {
      throw new IOException("Stream closed");
    }
    if (decompressor == null) {
      decompressor = idleDecompressors.poll();
      if (decompressor == null) {
        decompressor = new Decompressor();
      }
    }
    while (len > 0) {
      int n = Math.min(len, SRC_BUFFER_SIZE);
      decompressor.src.clear();
      decompressor.src.put(b, off, n).flip();
      off += n;
      len -= n;
      decompress(decompressor);
    }
  }

  private void decompress(Decompressor d) throws IOException {
    boolean dstFull;
    do {
      d.dst.clear();
      try {
        d.ctx.decompressDirectByteBufferStream(d.dst, d.src);
      } catch (ZstdException e) {
        throw new ZstdIOException(e.getErrorCode(), e.getMessage());
      }
      int produced = d.dst.position();
      d.dst.flip().get(d.transfer, 0, produced);
      out.write(d.transfer, 0, produced);
      // The context may still hold decompressed data if it filled the buffer.
      dstFull = produced == DST_BUFFER_SIZE;
    } while (d.src.hasRemaining() || dstFull);
  }

  @Override
  public void close() throws IOException {
    closeShallow();
    out.close();
  }

  /**
   * Free resources related to decompression without closing the underlying {@link OutputStream}.
   */
  public synchronized void closeShallow() {
    closed = true;
    if (decompressor == null) {
      return;
    }
    decompressor.ctx.reset();
    if (!idleDecompressors.offer(decompressor)) {
      decompressor.ctx.close();
    }
    decompressor = null;
  }
}
