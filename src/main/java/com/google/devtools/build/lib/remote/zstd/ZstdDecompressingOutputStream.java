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

import com.github.luben.zstd.BufferPool;
import com.github.luben.zstd.RecyclingBufferPool;
import com.github.luben.zstd.ZstdBufferDecompressingStreamNoFinalizer;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import javax.annotation.Nullable;

/**
 * An {@link OutputStream} that use zstd to decompress the content.
 *
 * <p>A stream is created for every compressed blob that is downloaded, before any of its data
 * arrives, so there can be many thousands at once. It therefore holds no buffers between writes:
 * the decompressor reads each written chunk in place, its native state is created on the first
 * write, and the output buffer is borrowed from a shared pool for the duration of a write.
 */
public final class ZstdDecompressingOutputStream extends OutputStream {
  private static final BufferPool OUTPUT_BUFFERS = RecyclingBufferPool.INSTANCE;
  private static final int OUTPUT_BUFFER_SIZE =
      ZstdBufferDecompressingStreamNoFinalizer.recommendedTargetBufferSize();

  /** A decompressor whose input can be replaced once it has been consumed. */
  private static final class Decompressor extends ZstdBufferDecompressingStreamNoFinalizer {
    Decompressor() {
      super(ByteBuffer.allocate(0));
    }

    void setInput(ByteBuffer input) {
      source = input;
    }

    boolean hasInput() {
      return source.hasRemaining();
    }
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
  public void write(byte[] b) throws IOException {
    write(b, 0, b.length);
  }

  @Override
  public void write(byte[] b, int off, int len) throws IOException {
    if (closed) {
      throw new IOException("Stream closed");
    }
    if (len == 0) {
      return;
    }
    if (decompressor != null && !decompressor.hasRemaining()) {
      // The previous frame ended exactly at the end of the previous write, after which the
      // decompressor reports the end of the stream. The content may continue with another frame.
      decompressor.close();
      decompressor = null;
    }
    if (decompressor == null) {
      decompressor = new Decompressor();
    }
    decompressor.setInput(ByteBuffer.wrap(b, off, len));
    ByteBuffer output = OUTPUT_BUFFERS.get(OUTPUT_BUFFER_SIZE);
    try {
      int produced;
      do {
        output.clear();
        produced = decompressor.read(output);
        // Once it has all of the content, the underlying stream may not even accept an empty write.
        if (produced > 0) {
          out.write(output.array(), output.arrayOffset(), produced);
        }
        // Output that doesn't fit into the buffer stays in the decompressor until the next read,
        // so read until it neither consumes input nor produces output.
      } while (produced > 0 || decompressor.hasInput());
    } finally {
      OUTPUT_BUFFERS.release(output);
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
    closed = true;
    if (decompressor != null) {
      decompressor.close();
      decompressor = null;
    }
  }
}
