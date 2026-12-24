// Copyright 2018 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote;

import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.devtools.build.lib.remote.util.Futures.getFromFuture;

import build.bazel.remote.execution.v2.ServerCapabilities;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.remote.ChannelConnectionWithServerCapabilitiesFactory.ChannelConnectionWithServerCapabilities;
import com.google.devtools.build.lib.remote.grpc.DynamicConnectionPool;
import com.google.devtools.build.lib.remote.util.RxFutures;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.errorprone.annotations.CheckReturnValue;
import io.grpc.Channel;
import io.netty.util.AbstractReferenceCounted;
import io.netty.util.ReferenceCounted;
import io.reactivex.rxjava3.core.Single;
import java.io.IOException;
import javax.annotation.Nullable;

/**
 * A wrapper around a {@link DynamicConnectionPool} exposing {@link Channel} and a reference count.
 * When instantiated the reference count is 1. {@link DynamicConnectionPool#close()} will be called
 * on the wrapped channel when the reference count reaches 0.
 *
 * <p>See {@link ReferenceCounted} for more information about reference counting.
 */
public class ReferenceCountedChannel implements ReferenceCounted {
  private final DynamicConnectionPool<ChannelConnectionWithServerCapabilities>
      dynamicConnectionPool;
  private final AbstractReferenceCounted referenceCounted =
      new AbstractReferenceCounted() {
        @Override
        protected void deallocate() {
          try {
            dynamicConnectionPool.close();
          } catch (IOException e) {
            throw new AssertionError(e.getMessage(), e);
          }
        }

        @Override
        public ReferenceCounted touch(Object o) {
          return this;
        }
      };

  public ReferenceCountedChannel(ChannelConnectionWithServerCapabilitiesFactory connectionFactory) {
    this(connectionFactory, /* maxConnections= */ 0);
  }

  public ReferenceCountedChannel(
      ChannelConnectionWithServerCapabilitiesFactory connectionFactory, int maxConnections) {
    this.dynamicConnectionPool =
        new DynamicConnectionPool<>(
            Single.defer(connectionFactory::create),
            connectionFactory.maxConcurrency(),
            maxConnections);
  }

  /**
   * Lazily caches the server capabilities retrieved on first access.
   *
   * <p>Acquiring a connection from {@link DynamicConnectionPool} to query capabilities on every
   * {@link #getServerCapabilities()} call causes connection pool exhaustion and contention when
   * multiple concurrent Skyframe action threads evaluate cache eligibility (e.g. via {@code
   * CombinedCache.remoteActionCacheSupportsUpdate()}).
   */
  @Nullable private volatile ServerCapabilities cachedServerCapabilities;

  /**
   * Returns the {@link ServerCapabilities} of the remote server.
   *
   * <p>Uses double-checked locking to lazily fetch and memoize the capabilities from the underlying
   * connection pool at most once per channel lifetime, ensuring subsequent calls across threads are
   * non-blocking volatile reads.
   */
  public ServerCapabilities getServerCapabilities() throws IOException {
    ServerCapabilities caps = cachedServerCapabilities;
    if (caps == null) {
      synchronized (this) {
        caps = cachedServerCapabilities;
        if (caps == null) {
          try (var s = Profiler.instance().profile("getServerCapabilities")) {
            caps = getFromFuture(serverCapabilities());
            cachedServerCapabilities = caps;
          } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException(e);
          }
        }
      }
    }
    return caps;
  }

  public ListenableFuture<ServerCapabilities> serverCapabilities() {
    return dynamicConnectionPool.withConnection(
        conn -> RxFutures.toListenableFuture(conn.getServerCapabilities()));
  }

  public boolean isShutdown() {
    return dynamicConnectionPool.isClosed();
  }

  /** An interruptible I/O operation. */
  @FunctionalInterface
  public interface IOFunction<T, R> {
    R apply(T t) throws IOException, InterruptedException;
  }

  @CheckReturnValue
  public <T> ListenableFuture<T> withChannelFuture(
      IOFunction<Channel, ? extends ListenableFuture<T>> source) {
    return dynamicConnectionPool.withConnection(conn -> source.apply(conn.getChannel()));
  }

  public <T> T withChannelBlocking(IOFunction<Channel, T> source)
      throws IOException, InterruptedException {
    // Run on the caller's thread so an interrupt reaches the blocking RPC.
    var ready = SettableFuture.<Channel>create();
    var reservation =
        dynamicConnectionPool.<Channel>withConnection(
            conn -> {
              ready.set(conn.getChannel());
              return SettableFuture.create(); // Hold the permit until the caller's finally.
            });
    // Also wake the caller if setup failed before a channel became ready.
    reservation.addListener(() -> ready.setFuture(reservation), directExecutor());
    try {
      return source.apply(getFromFuture(ready));
    } finally {
      reservation.cancel(/* mayInterruptIfRunning= */ false);
    }
  }

  @Override
  public int refCnt() {
    return referenceCounted.refCnt();
  }

  @CanIgnoreReturnValue
  @Override
  public ReferenceCountedChannel retain() {
    referenceCounted.retain();
    return this;
  }

  @CanIgnoreReturnValue
  @Override
  public ReferenceCountedChannel retain(int increment) {
    referenceCounted.retain(increment);
    return this;
  }

  @CanIgnoreReturnValue
  @Override
  public ReferenceCounted touch() {
    referenceCounted.touch();
    return this;
  }

  @CanIgnoreReturnValue
  @Override
  public ReferenceCounted touch(Object hint) {
    referenceCounted.touch(hint);
    return this;
  }

  @Override
  public boolean release() {
    return referenceCounted.release();
  }

  @Override
  public boolean release(int decrement) {
    return referenceCounted.release(decrement);
  }
}
