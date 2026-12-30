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

import com.google.common.annotations.VisibleForTesting;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import io.grpc.CallOptions;
import io.grpc.ClientCall;
import io.grpc.ForwardingClientCall.SimpleForwardingClientCall;
import io.grpc.ForwardingClientCallListener.SimpleForwardingClientCallListener;
import io.grpc.Metadata;
import io.grpc.MethodDescriptor;
import io.grpc.Status;
import io.netty.channel.unix.Errors;
import io.reactivex.rxjava3.core.Single;
import io.reactivex.rxjava3.core.SingleObserver;
import io.reactivex.rxjava3.disposables.Disposable;
import io.reactivex.rxjava3.disposables.SerialDisposable;
import io.reactivex.rxjava3.functions.Action;
import io.reactivex.rxjava3.subjects.AsyncSubject;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Predicate;
import javax.annotation.Nullable;
import javax.annotation.concurrent.GuardedBy;

/**
 * A {@link ConnectionPool} that creates one connection using provided {@link ConnectionFactory} and
 * shares the connection upto {@code maxConcurrency}.
 *
 * <p>This is useful if underlying connection maintains a connection pool internally. (such as
 * {@code Channel} in gRPC)
 *
 * <p>Connections must be closed with {@link Connection#close()} in order to be reused later.
 */
@ThreadSafe
public class SharedConnectionFactory implements ConnectionPool {
  private final TokenBucket<Integer> tokenBucket;
  private final ConnectionFactory factory;
  private final Predicate<Throwable> fatalErrorPredicate;

  @Nullable
  @GuardedBy("this")
  private AsyncSubject<Connection> connectionAsyncSubject = null;

  /**
   * Connections that aren't reused after a fatal error. Other calls may still use them, so they are
   * only closed together with this factory.
   */
  @GuardedBy("this")
  private final List<Connection> brokenConnections = new ArrayList<>();

  @GuardedBy("this")
  private boolean closed = false;

  private final AtomicReference<Disposable> connectionCreationDisposable =
      new AtomicReference<>(null);

  public SharedConnectionFactory(ConnectionFactory factory, int maxConcurrency) {
    this(factory, maxConcurrency, SharedConnectionFactory::isFatalError);
  }

  @VisibleForTesting
  SharedConnectionFactory(
      ConnectionFactory factory, int maxConcurrency, Predicate<Throwable> fatalErrorPredicate) {
    this.factory = factory;

    List<Integer> initialTokens = new ArrayList<>(maxConcurrency);
    for (int i = 0; i < maxConcurrency; ++i) {
      initialTokens.add(i);
    }
    this.tokenBucket = new TokenBucket<>(initialTokens);
    this.fatalErrorPredicate = fatalErrorPredicate;
  }

  @Override
  public void close() throws IOException {
    tokenBucket.close();

    List<Connection> connections = new ArrayList<>();
    synchronized (this) {
      closed = true;

      Disposable d = connectionCreationDisposable.getAndSet(null);
      if (d != null) {
        // Even if it already counts as disposed. That is also the case while a new connection is on
        // its way to connectionAsyncSubject, which no longer takes it below.
        d.dispose();
      }

      connections.addAll(brokenConnections);
      brokenConnections.clear();

      if (connectionAsyncSubject != null) {
        Connection connection = connectionAsyncSubject.getValue();
        if (connection != null) {
          connections.add(connection);
        }

        // If it still has observers, it means the subject hasn't completed. Complete it now.
        if (connectionAsyncSubject.hasObservers()) {
          connectionAsyncSubject.onError(new IllegalStateException("closed"));
        }
      }
    }

    // Closing waits for the channel to terminate, and a call that fails because of that may need
    // the lock in stopReusing().
    for (Connection connection : connections) {
      connection.close();
    }
  }

  private AsyncSubject<Connection> createUnderlyingConnectionIfNot() {
    synchronized (this) {
      if (closed) {
        // Nobody would close a connection created now.
        AsyncSubject<Connection> closedSubject = AsyncSubject.create();
        closedSubject.onError(new IllegalStateException("closed"));
        return closedSubject;
      }

      if (connectionAsyncSubject == null || connectionAsyncSubject.hasThrowable()) {
        connectionAsyncSubject =
            factory
                .create()
                .doOnSubscribe(connectionCreationDisposable::set)
                .toObservable()
                .subscribeWith(AsyncSubject.create());
      }

      return connectionAsyncSubject;
    }
  }

  private Single<? extends Connection> acquireConnection() {
    return Single.fromObservable(createUnderlyingConnectionIfNot());
  }

  /**
   * Reuses the underlying {@link Connection} and wait for it to be released if is exceeding {@code
   * maxConcurrency}.
   */
  @Override
  public Single<SharedConnection> create() {
    return new Single<>() {
      @Override
      protected void subscribeActual(SingleObserver<? super SharedConnection> observer) {
        tokenBucket.acquireToken().subscribe(new ConnectionCreation(observer));
      }
    };
  }

  /**
   * Creates a connection with the token it receives. Unlike {@code flatMap(this::createWithToken)},
   * it subscribes to the creation even if it has been disposed in the meantime, so that the
   * subscription, which is disposed right away, returns the token.
   */
  private final class ConnectionCreation implements SingleObserver<Integer> {
    private final SingleObserver<? super SharedConnection> downstream;
    private final SerialDisposable disposable = new SerialDisposable();

    ConnectionCreation(SingleObserver<? super SharedConnection> downstream) {
      this.downstream = downstream;
    }

    @Override
    public void onSubscribe(Disposable d) {
      disposable.replace(d);
      downstream.onSubscribe(disposable);
    }

    @Override
    public void onSuccess(Integer token) {
      createWithToken(token)
          .subscribe(
              new SingleObserver<SharedConnection>() {
                @Override
                public void onSubscribe(Disposable d) {
                  disposable.replace(d);
                }

                @Override
                public void onSuccess(SharedConnection connection) {
                  downstream.onSuccess(connection);
                }

                @Override
                public void onError(Throwable e) {
                  downstream.onError(e);
                }
              });
    }

    @Override
    public void onError(Throwable e) {
      downstream.onError(e);
    }
  }

  /**
   * Non-blocking variant of {@link #create()} that eagerly reserves a permit, returning {@code
   * null} if the connection is at capacity. The returned {@link Single} must be subscribed, or the
   * reserved permit leaks.
   */
  @Nullable
  Single<SharedConnection> tryCreate() {
    Integer token = tokenBucket.tryAcquireToken();
    if (token == null) {
      return null;
    }
    return Single.defer(() -> createWithToken(token));
  }

  private Single<SharedConnection> createWithToken(int token) {
    return acquireConnection()
        .doOnError(ignored -> tokenBucket.addToken(token))
        .doOnDispose(() -> tokenBucket.addToken(token))
        .map(
            conn ->
                new SharedConnection(
                    conn,
                    /* onClose= */ () -> tokenBucket.addToken(token),
                    fatalErrorPredicate,
                    /* onFatalError= */ () -> stopReusing(conn)));
  }

  private synchronized void stopReusing(Connection connection) {
    // Another call may already have reported this connection, and a new one may be in use.
    if (connectionAsyncSubject != null && connectionAsyncSubject.getValue() == connection) {
      connectionAsyncSubject = null;
      brokenConnections.add(connection);
    }
  }

  /** Returns current number of available connections. */
  public int numAvailableConnections() {
    return tokenBucket.size();
  }

  /** A {@link Connection} which wraps an underlying connection and is shared between consumers. */
  public static class SharedConnection implements Connection {
    private final Connection connection;
    private final Action onClose;
    private final Predicate<Throwable> fatalErrorPredicate;
    private final Runnable onFatalError;

    public SharedConnection(
        Connection connection,
        Action onClose,
        Predicate<Throwable> fatalErrorPredicate,
        Runnable onFatalError) {
      this.connection = connection;
      this.onClose = onClose;
      this.fatalErrorPredicate = fatalErrorPredicate;
      this.onFatalError = onFatalError;
    }

    @Override
    public <ReqT, RespT> ClientCall<ReqT, RespT> call(
        MethodDescriptor<ReqT, RespT> method, CallOptions options) {
      return new SimpleForwardingClientCall<>(connection.call(method, options)) {
        @Override
        public void start(Listener<RespT> responseListener, Metadata headers) {
          super.start(
              new SimpleForwardingClientCallListener<>(responseListener) {
                @Override
                public void onClose(Status status, Metadata trailers) {
                  if (fatalErrorPredicate.test(status.getCause())) {
                    onFatalError.run();
                  }
                  super.onClose(status, trailers);
                }
              },
              headers);
        }
      };
    }

    @Override
    public void close() throws IOException {
      try {
        onClose.run();
      } catch (Throwable t) {
        throw new IOException(t);
      }
    }

    /** Returns the underlying connection this shared connection built on */
    public Connection getUnderlyingConnection() {
      return connection;
    }
  }

  private static boolean isFatalError(@Nullable Throwable t) {
    // A low-level netty error indicates that the connection is fundamentally broken
    // and should not be reused for retries.
    return t instanceof Errors.NativeIoException;
  }
}
