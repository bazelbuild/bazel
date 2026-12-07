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
package com.google.devtools.build.lib.remote.zstd;

import com.github.luben.zstd.RecyclingBufferPool;
import com.github.luben.zstd.ZstdInputStreamNoFinalizer;
import com.github.luben.zstd.ZstdOutputStreamNoFinalizer;
import io.grpc.Codec;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/**
 * A gRPC {@link Codec} for the {@code zstd} message encoding.
 *
 * <p>This is gRPC's transport-level per-message compression, which is independent of the
 * compression of individual blobs offered by the remote execution API. It also covers data that
 * the latter can't express as compressed, such as output files and stdout/stderr inlined into an
 * {@code ActionResult}.
 *
 * <p>gRPC closes the streams returned by this class after every message, which releases the native
 * resources held by them.
 */
public final class ZstdGrpcCodec implements Codec {
  public static final ZstdGrpcCodec INSTANCE = new ZstdGrpcCodec();

  private ZstdGrpcCodec() {}

  @Override
  public String getMessageEncoding() {
    return "zstd";
  }

  @Override
  public OutputStream compress(OutputStream os) throws IOException {
    return new ZstdOutputStreamNoFinalizer(os, RecyclingBufferPool.INSTANCE);
  }

  @Override
  public InputStream decompress(InputStream is) throws IOException {
    return new ZstdInputStreamNoFinalizer(is, RecyclingBufferPool.INSTANCE);
  }
}
