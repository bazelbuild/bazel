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

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import io.reactivex.rxjava3.annotations.NonNull;
import io.reactivex.rxjava3.core.Observer;
import io.reactivex.rxjava3.core.Single;
import io.reactivex.rxjava3.core.SingleObserver;
import io.reactivex.rxjava3.disposables.Disposable;
import io.reactivex.rxjava3.subjects.BehaviorSubject;
import io.reactivex.rxjava3.subjects.Subject;
import java.io.Closeable;
import java.io.IOException;
import java.util.Collection;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.concurrent.ConcurrentLinkedDeque;
import javax.annotation.Nullable;
import javax.annotation.concurrent.GuardedBy;

/** A container for tokens which is used for rate limiting. */
@ThreadSafe
public class TokenBucket<T> implements Closeable {
  private final ConcurrentLinkedDeque<T> tokens;
  // Serialized, as tokens are added from the callbacks of concurrently closing connections.
  private final Subject<T> tokenSubject;

  private final Object offersLock = new Object();

  // At most one of offers and waiting has elements: whichever comes second takes or hands over the
  // token.
  @GuardedBy("offersLock")
  private final Set<Lease> offers = new LinkedHashSet<>();

  @GuardedBy("offersLock")
  private final Set<Acquisition> waiting = new LinkedHashSet<>();

  public TokenBucket() {
    this(ImmutableList.of());
  }

  public TokenBucket(Collection<T> initialTokens) {
    tokens = new ConcurrentLinkedDeque<>(initialTokens);
    tokenSubject = BehaviorSubject.<T>create().toSerialized();
    if (!tokens.isEmpty()) {
      tokenSubject.onNext(tokens.getFirst());
    }
  }

  /** Add a token to the bucket. */
  public void addToken(T token) {
    tokens.addLast(token);
    tokenSubject.onNext(token);
  }

  /** Returns current number of tokens in the bucket. */
  public int size() {
    return tokens.size();
  }

  @Nullable
  public T tryAcquireToken() {
    return tokens.pollFirst();
  }

  /** Returns the lease for a token acquired from this bucket. */
  public Lease lease(T token) {
    return new Lease(token);
  }

  /**
   * Takes a token that its holder has offered, or returns {@code null} if there is none. The caller
   * must call {@link Lease#revoke} before it uses the token.
   */
  @Nullable
  public Lease tryTakeOffer() {
    synchronized (offersLock) {
      var iterator = offers.iterator();
      if (!iterator.hasNext()) {
        return null;
      }
      Lease lease = iterator.next();
      iterator.remove();
      lease.ended = true;
      return lease;
    }
  }

  /**
   * The right to use a token, which ends when the holder returns the token or, after it has offered
   * the token, when an acquisition takes it.
   */
  public final class Lease {
    private final T token;

    // Guarded by offersLock. GuardedBy doesn't support the access to another lease in tryTakeOffer.
    private boolean ended = false;

    // Written before the lease is published in offers and not changed afterwards.
    @Nullable private Runnable onTaken;

    private Lease(T token) {
      this.token = token;
    }

    /**
     * Allows an acquisition that finds no free token to take this one. May be called once.
     *
     * @param onTaken stops the use of the token. Called at most once, possibly before this method
     *     returns, and without holding a lock
     */
    public void offer(Runnable onTaken) {
      while (true) {
        Acquisition acquisition;
        synchronized (offersLock) {
          if (ended) {
            return;
          }
          this.onTaken = onTaken;
          var iterator = waiting.iterator();
          if (!iterator.hasNext()) {
            offers.add(this);
            return;
          }
          acquisition = iterator.next();
          iterator.remove();
        }
        if (acquisition.take(this)) {
          return;
        }
      }
    }

    /** Returns the token to the bucket, unless the lease has already ended. */
    public void end() {
      synchronized (offersLock) {
        if (ended) {
          return;
        }
        ended = true;
        offers.remove(this);
      }
      addToken(token);
    }

    /** Makes the previous holder stop using the token, and returns it. */
    T revoke() {
      onTaken.run();
      return token;
    }
  }

  /**
   * Returns a cold {@link Single} which will start the token acquisition process upon subscription.
   * If the bucket is empty, it takes an offered token, or waits for one that is added or offered.
   */
  public Single<T> acquireToken() {
    return new Single<T>() {
      @Override
      protected void subscribeActual(SingleObserver<? super T> observer) {
        var acquisition = new Acquisition(observer);
        observer.onSubscribe(acquisition);
        tokenSubject.subscribe(acquisition);
        acquisition.takeOfferOrWait();
      }
    };
  }

  /**
   * A pending acquisition of a token, which decides under its own lock whether a token it takes
   * from the bucket is delivered: an emitter would silently discard a token delivered after the
   * downstream has been disposed.
   */
  private final class Acquisition implements Observer<T>, Disposable {
    private final SingleObserver<? super T> downstream;
    private final Object lock = new Object();

    @GuardedBy("lock")
    private boolean disposed;

    @GuardedBy("lock")
    private boolean done;

    @Nullable private volatile Disposable upstream;

    Acquisition(SingleObserver<? super T> downstream) {
      this.downstream = downstream;
    }

    @Override
    public void onSubscribe(@NonNull Disposable d) {
      upstream = d;
      synchronized (lock) {
        if (disposed || done) {
          d.dispose();
        }
      }
    }

    void takeOfferOrWait() {
      Lease offer;
      synchronized (lock) {
        if (disposed || done) {
          return;
        }
        synchronized (offersLock) {
          offer = tryTakeOffer();
          if (offer == null) {
            waiting.add(this);
            return;
          }
        }
        done = true;
      }
      disposeUpstream();
      downstream.onSuccess(offer.revoke());
    }

    /**
     * Takes the token of a lease whose holder has just removed this acquisition from {@code
     * waiting}. Returns false if this acquisition doesn't need a token anymore.
     */
    boolean take(Lease lease) {
      boolean taken;
      synchronized (lock) {
        if (disposed || done) {
          return false;
        }
        synchronized (offersLock) {
          taken = !lease.ended;
          lease.ended = true;
        }
        done = taken;
      }
      if (taken) {
        disposeUpstream();
        downstream.onSuccess(lease.revoke());
      } else {
        // The holder has returned the token in the meantime, possibly to another acquisition.
        takeOfferOrWait();
      }
      return true;
    }

    private void stopWaiting() {
      synchronized (offersLock) {
        waiting.remove(this);
      }
    }

    @Override
    public void onNext(@NonNull T ignored) {
      T token;
      synchronized (lock) {
        if (disposed || done) {
          return;
        }
        token = tokens.pollFirst();
        if (token == null) {
          return;
        }
        done = true;
        stopWaiting();
      }
      disposeUpstream();
      downstream.onSuccess(token);
    }

    @Override
    public void onError(@NonNull Throwable e) {
      synchronized (lock) {
        if (disposed || done) {
          return;
        }
        done = true;
        stopWaiting();
      }
      downstream.onError(new IllegalStateException(e));
    }

    @Override
    public void onComplete() {
      synchronized (lock) {
        if (disposed || done) {
          return;
        }
        done = true;
        stopWaiting();
      }
      downstream.onError(new IllegalStateException("closed"));
    }

    @Override
    public void dispose() {
      synchronized (lock) {
        disposed = true;
        stopWaiting();
      }
      disposeUpstream();
    }

    @Override
    public boolean isDisposed() {
      synchronized (lock) {
        return disposed;
      }
    }

    private void disposeUpstream() {
      Disposable d = upstream;
      if (d != null) {
        d.dispose();
      }
    }
  }

  /**
   * Closes the bucket and release all the tokens.
   *
   * <p>Subscriptions after closed to the Single returned by {@link TokenBucket#acquireToken()} will
   * emit error.
   */
  @Override
  public void close() throws IOException {
    tokens.clear();
    synchronized (offersLock) {
      offers.clear();
    }
    tokenSubject.onComplete();
  }
}
