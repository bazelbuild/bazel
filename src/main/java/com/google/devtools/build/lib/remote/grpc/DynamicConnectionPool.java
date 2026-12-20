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
package com.google.devtools.build.lib.remote.grpc;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;

import com.google.common.io.Closer;
import com.google.common.util.concurrent.AsyncFunction;
import com.google.common.util.concurrent.ListenableFuture;
import io.reactivex.rxjava3.core.Single;
import java.io.Closeable;
import java.io.IOException;
import java.util.ArrayList;
import javax.annotation.Nullable;
import javax.annotation.concurrent.GuardedBy;

/** Opens connections on demand and schedules operations round-robin among them. */
public final class DynamicConnectionPool<C extends Connection> implements Closeable {
  private final Single<? extends C> connect;
  private final int maxConcurrencyPerConnection;
  private final int maxConnections;

  @Nullable // Detached at close.
  @GuardedBy("this")
  private ArrayList<PooledConnection<C>> connections;

  @GuardedBy("this")
  private int indexTicker;

  public DynamicConnectionPool(
      Single<? extends C> connect, int maxConcurrencyPerConnection, int maxConnections) {
    checkArgument(maxConcurrencyPerConnection > 0, "Connection must support at least one RPC");
    this.connect = connect;
    this.maxConcurrencyPerConnection = maxConcurrencyPerConnection;
    this.maxConnections = maxConnections;
    this.connections = new ArrayList<>();
  }

  public synchronized boolean isClosed() {
    return connections == null;
  }

  @Override
  public void close() throws IOException {
    try (Closer closer = Closer.create()) {
      synchronized (this) {
        if (connections != null) {
          connections.forEach(closer::register);
          connections = null;
        }
      }
    }
  }

  @GuardedBy("this")
  private PooledConnection<C> nextConnection() {
    int index = Math.abs(indexTicker % connections.size());
    indexTicker += 1;
    return connections.get(index);
  }

  @Nullable
  @GuardedBy("this")
  private PooledConnection<C> reserveAvailable() {
    for (int tried = 0; tried < connections.size(); tried++) {
      var connection = nextConnection();
      if (connection.permits.tryAcquire()) {
        return connection;
      }
    }
    return null;
  }

  /**
   * Holds a permit while invoking the operation and until its future completes. Cancelling the
   * result cancels the queued request or the active RPC.
   */
  public <T> ListenableFuture<T> withConnection(AsyncFunction<C, T> operation) {
    PooledConnection<C> connection;
    ListenableFuture<Void> permit;
    synchronized (this) {
      if (connections == null) {
        return immediateFailedFuture(new IllegalStateException("closed"));
      }
      connection = reserveAvailable();
      if (connection != null) {
        permit = immediateVoidFuture();
      } else {
        if (maxConnections <= 0 || connections.size() < maxConnections) {
          connection = new PooledConnection<>(connect, maxConcurrencyPerConnection);
          connections.add(connection);
        } else {
          connection = nextConnection();
        }
        permit = connection.permits.acquire();
      }
    }
    // Never connect or invoke the operation while holding the pool lock.
    return connection.start(permit, operation);
  }
}
