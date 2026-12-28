// Copyright 2014 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.concurrent;

import static com.google.devtools.build.lib.concurrent.NamedForkJoinPool.newNamedPool;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.base.Throwables;
import com.google.common.collect.Sets;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.MoreExecutors;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.devtools.build.lib.concurrent.ErrorClassifier.ErrorClassification;
import com.google.devtools.build.lib.concurrent.QuiescingTask.PriorityTier;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinTask;
import java.util.concurrent.PriorityBlockingQueue;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReadWriteLock;
import java.util.concurrent.locks.ReentrantLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/** A {@link QuiescingExecutor} implementation that wraps an {@link ExecutorService}. */
public class AbstractQueueVisitor implements QuiescingExecutor {
  /**
   * The most severe unhandled exception thrown by a worker thread, according to {@link
   * #errorClassifier}. This exception gets propagated to the calling thread of {@link
   * #awaitQuiescence} . We use the most severe error for the sake of not masking e.g. crashes in
   * worker threads after the first critical error that can occur due to race conditions in client
   * code.
   *
   * <p>Field updates happen only in blocks that are synchronized on the {@link
   * AbstractQueueVisitor} object.
   *
   * <p>If {@link AbstractQueueVisitor} clients don't like the semantics of storing and propagating
   * the most severe error, then they should be provide an {@link ErrorClassifier} that does the
   * right thing (e.g. to cause the _first_ error to be propagated, you'd want to provide an {@link
   * ErrorClassifier} that gives all errors the exact same {@link ErrorClassification}).
   *
   * <p>Note that this is not a performance-critical path.
   */
  private volatile Throwable unhandled = null;

  /**
   * An uncaught exception when submitting a job to the {@link ExecutorService} is catastrophic, and
   * usually indicates a lack of stack space on which to allocate a native thread. The {@link
   * ExecutorService} may reach an inconsistent state in such circumstances, so we avoid blocking on
   * its termination when this field is non-{@code null}.
   */
  private volatile Throwable catastrophe;

  private final Lock zeroRemainingTasksLock = new ReentrantLock();

  /**
   * A condition object for the condition {@code remainingTasks.get() == 0 || jobsMustBeStopped}.
   */
  private final Condition zeroRemainingTasksCondition = zeroRemainingTasksLock.newCondition();

  /** The number of {@link Runnable}s {@link #execute}-d that have not finished evaluation. */
  private final AtomicLong remainingTasks = new AtomicLong(0);

  /**
   * A thread that wants to add or remove a future from {@code outstandingFutures} must first obtain
   * the <em>read</em> lock and then check the {@code threadInterrupted} flag. The thread that
   * cancels all futures must first set the {@code threadInterrupted} flag, and then obtain the
   * <em>write</em> lock. Only once both have happened is the main thread allowed to iterate over
   * the {@code outstandingFutures}. This allows concurrent future registration, but ensures that
   * canceling only happens when there are no concurrent modifications to the set since that
   * requires iterating over all elements.
   *
   * <p>On a fail-fast abort, {@code cancelAllFutures} runs without {@code threadInterrupted} being
   * set. It then sets {@code futuresCancelled} under the <em>write</em> lock, and threads holding
   * the <em>read</em> lock must check that flag as well.
   */
  private final ReadWriteLock outstandingFuturesLock = new ReentrantReadWriteLock();

  private final Set<ListenableFuture<?>> outstandingFutures = Sets.newConcurrentHashSet();

  /**
   * Set (under the <em>write</em> lock of {@link #outstandingFuturesLock}) once {@link
   * #cancelAllFutures} has committed to the set of {@link #outstandingFutures} to cancel. Only ever
   * transitions from {@code false} to {@code true}.
   *
   * <p>A future registered after the sweep would never be cancelled. If nothing else completes it
   * (e.g. because it waits for work that {@link #blockNewActions} now skips), {@link
   * #remainingTasks} never reaches zero and {@link #awaitTermination} hangs. This happens on a
   * fail-fast abort, which, unlike an interrupt, does not set {@link #threadInterrupted}, so tasks
   * still running after the sweep can register futures. {@link #dependOnFuture} therefore cancels
   * any future registered once this is set.
   */
  private boolean futuresCancelled = false;

  /**
   * Flag used to record when all threads were killed by failed action execution. Only ever
   * transitions from {@code false} to {@code true}.
   *
   * <p>Except for {@link #mustJobsBeStopped}, may only be accessed in a block that is synchronized
   * on {@link #zeroRemainingTasks}.
   */
  private volatile boolean jobsMustBeStopped = false;

  /** Map from thread to number of jobs executing in the thread. Used for interrupt handling. */
  private final ConcurrentHashMap<Thread, AtomicInteger> jobs = new ConcurrentHashMap<>();

  private final ExecutorService executorService;

  /**
   * Whether submitted {@link QuiescingTask}s are dequeued according to {@link
   * QuiescingTask#compareTo} rather than FIFO or work-stealing order.
   */
  private final boolean ordersTasksByPriority;

  /**
   * Flag used to record when the main thread (the thread which called {@link #awaitQuiescence}) is
   * interrupted.
   *
   * <p>When this is {@code true}, adding tasks to the {@link ExecutorService} will fail quietly as
   * a part of the process of shutting down the worker threads.
   */
  private volatile boolean threadInterrupted;

  /**
   * Latches used to signal when the visitor has been interrupted or seen an exception. Used only
   * for testing.
   */
  private final CountDownLatch interruptedLatch = new CountDownLatch(1);

  private final CountDownLatch exceptionLatch = new CountDownLatch(1);

  /** If {@code true}, don't run new actions after an uncaught exception. */
  private final ExceptionHandlingMode exceptionHandlingMode;

  /** If {@code true}, shut down the {@link ExecutorService} on completion. */
  private final ExecutorOwnership executorOwnership;

  private final ErrorClassifier errorClassifier;

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /**
   * Default function for constructing {@link ThreadPoolExecutor}s. The {@link ThreadPoolExecutor}s
   * this creates have the same value for {@code corePoolSize} and {@code maximumPoolSize} because
   * that results in a fixed-size thread pool, and the current use cases for {@link
   * AbstractQueueVisitor} don't require any more sophisticated thread pool size management.
   *
   * <p>If client use cases change, they may invoke one of the {@link
   * AbstractQueueVisitor#AbstractQueueVisitor} constructors that accepts a pre-constructed {@link
   * ThreadPoolExecutor}.
   */
  private static ExecutorService createExecutorService(
      int parallelism,
      long keepAliveTime,
      TimeUnit units,
      BlockingQueue<Runnable> workQueue,
      String poolName) {

    return new ThreadPoolExecutor(
        /*corePoolSize=*/ parallelism,
        /*maximumPoolSize=*/ parallelism,
        keepAliveTime,
        units,
        workQueue,
        new ThreadFactoryBuilder()
            .setNameFormat(Preconditions.checkNotNull(poolName) + " %d")
            .build());
  }

  public static ExecutorService createExecutorService(int parallelism, String poolName) {
    return NamedForkJoinPool.newNamedPool(poolName, parallelism);
  }

  /**
   * Creates a fixed-size {@link ThreadPoolExecutor} backed by a {@link PriorityBlockingQueue}.
   *
   * <p>The returned executor only accepts {@link Comparable} {@link Runnable}s (such as {@link
   * QuiescingTask}) submitted via {@link ExecutorService#execute(Runnable)}. Calling {@code
   * submit()} wraps tasks in a non-{@link Comparable} {@link java.util.concurrent.FutureTask} and
   * will fail with {@link ClassCastException}.
   */
  public static ExecutorService createPriorityExecutorService(int parallelism, String poolName) {
    return createExecutorService(
        parallelism,
        /* keepAliveTime= */ 1L,
        /* units= */ TimeUnit.SECONDS,
        /* workQueue= */ new PriorityBlockingQueue<>(),
        poolName);
  }

  public static AbstractQueueVisitor createWithExecutorService(
      ExecutorService executorService,
      ExceptionHandlingMode exceptionHandlingMode,
      ErrorClassifier errorClassifier) {
    if (executorService instanceof ForkJoinPool) {
      return ForkJoinQuiescingExecutor.newBuilder()
          .withOwnershipOf((ForkJoinPool) executorService)
          .setErrorClassifier(errorClassifier)
          .build();
    }
    return new AbstractQueueVisitor(
        executorService, ExecutorOwnership.PRIVATE, exceptionHandlingMode, errorClassifier);
  }

  public static AbstractQueueVisitor create(
      String name, int parallelism, ErrorClassifier errorClassifier) {
    return createWithExecutorService(
        newNamedPool(name, parallelism),
        ExceptionHandlingMode.KEEP_GOING, // Not actually used.
        errorClassifier);
  }

  /**
   * Create the {@link AbstractQueueVisitor}.
   *
   * @param parallelism a measure of parallelism for the {@link ExecutorService}, such as {@code
   *     parallelism} in {@link java.util.concurrent.ForkJoinPool}, or both {@code corePoolSize} and
   *     {@code maximumPoolSize} in {@link ThreadPoolExecutor}.
   * @param keepAliveTime the keep-alive time for the {@link ExecutorService}, if applicable.
   * @param units the time units of keepAliveTime.
   * @param exceptionHandlingMode what to do when a task throws an uncaught exception.
   * @param poolName sets the name of threads spawned by the {@link ExecutorService}. If {@code
   *     null}, default thread naming will be used.
   * @param errorClassifier an error classifier used to determine whether to log and/or stop jobs.
   */
  public AbstractQueueVisitor(
      int parallelism,
      long keepAliveTime,
      TimeUnit units,
      ExceptionHandlingMode exceptionHandlingMode,
      String poolName,
      ErrorClassifier errorClassifier) {
    this(
        createExecutorService(parallelism, keepAliveTime, units, new BlockingStack<>(), poolName),
        ExecutorOwnership.PRIVATE,
        exceptionHandlingMode,
        errorClassifier);
  }

  /**
   * Whether this {@link AbstractQueueVisitor} will own the {@link ExecutorService} it is running
   * tasks on.
   */
  protected enum ExecutorOwnership {
    /**
     * Shut down the executor once the visitation is done (after {@link #awaitQuiescence}.
     *
     * <p>Callers must not shut down the {@link ExecutorService} while queue visitors use it.
     */
    PRIVATE,

    /** Keep the executor running after the visitation is done. */
    SHARED
  }

  /** What to do if a task throws an uncaught exception. */
  public enum ExceptionHandlingMode {
    /** Don't run new tasks after one throws an uncaught exception. */
    FAIL_FAST,

    /** Keep running new tasks when one throws an uncaught exception. */
    KEEP_GOING,
  }
  /**
   * Create the AbstractQueueVisitor.
   *
   * @param executorService the {@link ExecutorService} to use.
   * @param executorOwnership whether the {@link AbstractQueueVisitor} being created owns the {@link
   *     ExecutorService} it uses.
   * @param exceptionHandlingMode what to do when a task throws an uncaught exception.
   * @param errorClassifier an error classifier used to determine whether to log and/or stop jobs.
   */
  protected AbstractQueueVisitor(
      ExecutorService executorService,
      ExecutorOwnership executorOwnership,
      ExceptionHandlingMode exceptionHandlingMode,
      ErrorClassifier errorClassifier) {
    this.exceptionHandlingMode = exceptionHandlingMode;
    this.executorOwnership = executorOwnership;
    this.executorService = Preconditions.checkNotNull(executorService);
    this.ordersTasksByPriority = ordersTasksByPriority(this.executorService);
    this.errorClassifier = Preconditions.checkNotNull(errorClassifier);
  }

  /**
   * Returns whether this visitor's primary executor dequeues submitted {@link QuiescingTask}s in
   * priority order via {@link QuiescingTask#compareTo}.
   */
  public final boolean ordersTasksByPriority() {
    return ordersTasksByPriority;
  }

  /**
   * Returns whether {@code executorService} is a {@link ThreadPoolExecutor} backed by a {@link
   * PriorityBlockingQueue}, meaning submitted {@link QuiescingTask}s are dequeued according to
   * {@link QuiescingTask#compareTo}.
   */
  static boolean ordersTasksByPriority(ExecutorService executorService) {
    return executorService instanceof ThreadPoolExecutor threadPoolExecutor
        && threadPoolExecutor.getQueue() instanceof PriorityBlockingQueue;
  }

  @Override
  public final void awaitQuiescence(boolean interruptWorkers) throws InterruptedException {
    if (catastrophe != null) {
      Throwables.throwIfUnchecked(catastrophe);
    }
    try {
      zeroRemainingTasksLock.lock();
      try {
        while (remainingTasks.get() != 0 && !jobsMustBeStopped) {
          zeroRemainingTasksCondition.await();
        }
      } finally {
        zeroRemainingTasksLock.unlock();
      }
    } catch (InterruptedException e) {
      // Mark the visitor, so that it's known to be interrupted, and
      // then break out of here, stop the worker threads and return ASAP,
      // sending the interruption to the parent thread.
      setInterrupted();
    }

    awaitTermination(interruptWorkers);
  }

  @Override
  public final void awaitQuiescenceWithoutShutdown(boolean interruptWorkers)
      throws InterruptedException {
    if (catastrophe != null) {
      Throwables.throwIfUnchecked(catastrophe);
    }
    zeroRemainingTasksLock.lock();
    try {
      while (remainingTasks.get() != 0 && !jobsMustBeStopped) {
        zeroRemainingTasksCondition.await();
      }
    } finally {
      try {
        if (remainingTasks.get() == 0) {
          jobs.clear();
        }
      } finally {
        zeroRemainingTasksLock.unlock();
      }
    }
  }

  /**
   * Schedules a {@linkplain Runnable runnable} to be executed in a worker thread.
   *
   * <p>The {@linkplain Runnable runnable} is not guaranteed to be executed since it is possible
   * that the thread where the {@linkplain Runnable runnable} is scheduled blocks new actions or has
   * already been interrupted. For more details, see:
   *
   * <ul>
   *   <li>{@link QuiescingTask#exec()} returns without executing the action when {@link
   *       #blockNewActions()} returns true,
   *   <li>{@link #recordError} swallows {@link RejectedExecutionException} thrown by the
   *       interrupted thread.
   * </ul>
   */
  @Override
  public final void execute(Runnable runnable) {
    execute(wrapRunnable(runnable));
  }

  @Override
  public void execute(QuiescingTask task) {
    incrementRemainingTasks();
    executeQuiescingTask(task, executorService);
  }

  protected final QuiescingTask wrapRunnable(Runnable runnable) {
    if (runnable instanceof QuiescingTask task) {
      return task;
    }
    return new RunnableQuiescingTask(this, runnable);
  }

  void incrementRemainingTasks() {
    long tasks = remainingTasks.incrementAndGet();
    Preconditions.checkState(
        tasks > 0,
        "Incrementing remaining tasks counter resulted in impossible non-positive number.");
  }

  private static final class RunnableQuiescingTask extends QuiescingTask {
    private final Runnable runnable;

    private RunnableQuiescingTask(AbstractQueueVisitor visitor, Runnable runnable) {
      super(visitor);
      this.runnable = Preconditions.checkNotNull(runnable);
    }

    @Override
    public PriorityTier priorityTier() {
      // Raw Runnables submitted to a priority visitor (e.g. helper tasks spawned mid-evaluation)
      // carry no graph depth and assist already-running work, so run them in IN_PROGRESS (highest
      // priority).
      return PriorityTier.IN_PROGRESS;
    }

    @Override
    public void runCore() {
      runnable.run();
    }
  }

  protected void executeQuiescingTask(QuiescingTask task, ExecutorService executorService) {
    try {
      if (executorService instanceof ForkJoinPool forkJoinPool) {
        if (forkJoinPool.equals(ForkJoinTask.getPool())) {
          task.fork();
        } else {
          forkJoinPool.execute((ForkJoinTask<?>) task);
        }
      } else {
        executorService.execute(task);
      }
    } catch (Throwable e) {
      if (!task.hasRun()) {
        recordError(e, task);
      }
    }
  }

  synchronized void maybeSaveUnhandledThrowable(Throwable e, boolean markToStopJobs) {
    boolean critical = false;
    ErrorClassification errorClassification = errorClassifier.classify(e);
    switch (errorClassification) {
      case AS_CRITICAL_AS_POSSIBLE, CRITICAL_AND_LOG -> {
        critical = true;
        logger.atWarning().withCause(e).log("Found critical error in queue visitor");
      }
      case CRITICAL -> critical = true;
      default -> {}
    }
    if (unhandled == null
        || errorClassification.compareTo(errorClassifier.classify(unhandled)) > 0) {
      // Save the most severe error.
      unhandled = e;
      exceptionLatch.countDown();
    }
    if (markToStopJobs) {
      zeroRemainingTasksLock.lock();
      try {
        if (critical && !jobsMustBeStopped) {
          jobsMustBeStopped = true;
          // This introduces a benign race, but it's the best we can do. When we have multiple
          // errors of the same severity that is at least CRITICAL, we'll end up saving (above) and
          // propagating (in 'awaitQuiescence') the most severe one we see, but the set of errors we
          // see is non-deterministic and is at the mercy of how quickly the calling thread of
          // 'awaitQuiescence' can do its thing after this 'notify' call.
          zeroRemainingTasksCondition.signal();
        }
      } finally {
        zeroRemainingTasksLock.unlock();
      }
    }
  }

  private void recordError(Throwable e, QuiescingTask task) {
    try {
      if (e instanceof RejectedExecutionException && threadInterrupted) {
        return;
      }
      catastrophe = e;
      maybeSaveUnhandledThrowable(e, /* markToStopJobs= */ false);
    } finally {
      task.decrementRemainingTasksOnce();
    }
  }

  void addJob(Thread thread) {
    // Fast-path get() avoids monitor lock contention on hash collision bins in computeIfAbsent.
    AtomicInteger count = jobs.get(thread);
    if (count == null) {
      count = jobs.computeIfAbsent(thread, k -> new AtomicInteger());
    }
    count.incrementAndGet();
  }

  void removeJob(Thread thread) {
    jobs.get(thread).decrementAndGet();
  }

  /** Set an internal flag to show that an interrupt was detected. */
  protected final void setInterrupted() {
    threadInterrupted = true;
  }

  void decrementRemainingTasks() {
    // This decrement statement may result in remainingTasks.get() == 0, so it must be checked
    // and the zeroRemainingTasks condition object notified if that condition is obtained.
    long tasks = remainingTasks.decrementAndGet();
    Preconditions.checkState(
        tasks >= 0, "Decrementing remaining tasks counter resulted in impossible negative number.");
    if (tasks == 0) {
      zeroRemainingTasksLock.lock();
      try {
        zeroRemainingTasksCondition.signal();
      } finally {
        zeroRemainingTasksLock.unlock();
      }
    }
  }

  /** If this returns true, don't enqueue new actions. */
  protected boolean blockNewActions() {
    return isInterrupted()
        || (unhandled != null && exceptionHandlingMode == ExceptionHandlingMode.FAIL_FAST);
  }

  @VisibleForTesting
  @Override
  public final CountDownLatch getExceptionLatchForTestingOnly() {
    return exceptionLatch;
  }

  @VisibleForTesting
  @Override
  public final CountDownLatch getInterruptionLatchForTestingOnly() {
    return interruptedLatch;
  }

  /** Get the value of the interrupted flag. */
  @ThreadSafety.ThreadSafe
  protected final boolean isInterrupted() {
    return threadInterrupted;
  }

  /**
   * Get number of jobs remaining. Note that this can increase in value if running tasks submit
   * further jobs.
   */
  public final long getTaskCount() {
    return remainingTasks.get();
  }

  protected ExecutorService getExecutorService() {
    return executorService;
  }

  @Override
  public void dependOnFuture(ListenableFuture<?> future) throws InterruptedException {
    outstandingFuturesLock.readLock().lock();
    try {
      if (threadInterrupted) {
        future.cancel(/*mayInterruptIfRunning=*/ true);
        throw new InterruptedException();
      }
      remainingTasks.incrementAndGet();
      if (futuresCancelled) {
        // The sweep in cancelAllFutures has already run, so nothing else would cancel this future.
        // Still count it and let the listener below uncount it, so that the caller sees the same
        // behavior as for a future that is cancelled by the sweep.
        future.addListener(this::decrementRemainingTasks, MoreExecutors.directExecutor());
        future.cancel(/* mayInterruptIfRunning= */ true);
        return;
      }
      outstandingFutures.add(future);
      future.addListener(() -> markFutureDone(future), MoreExecutors.directExecutor());
    } finally {
      outstandingFuturesLock.readLock().unlock();
    }
  }

  private void markFutureDone(ListenableFuture<?> future) {
    decrementRemainingTasks();
    outstandingFuturesLock.readLock().lock();
    try {
      if (threadInterrupted || futuresCancelled) {
        // Since futures get worked on asynchronously, there is an inherent race between this method
        // being called and the future getting canceled. If we get here, the other thread either
        // already attempted to cancel the future, or is just about to do so. In either case, no
        // need to throw or do anything with outstandingFutures here.
        return;
      }
      outstandingFutures.remove(future);
    } finally {
      outstandingFuturesLock.readLock().unlock();
    }
  }

  /**
   * Whether all running and pending jobs will be stopped or cancelled. Also newly submitted tasks
   * will be rejected if this is true.
   *
   * <p>This function returns the CURRENT state of whether jobs should be stopped. If the value is
   * false right now, it may be changed to true by another thread later.
   */
  protected final boolean mustJobsBeStopped() {
    return jobsMustBeStopped;
  }

  /**
   * Waits for the task queue to drain. Then if {@code ownExecutorService} is true, shuts down the
   * {@link ExecutorService} and waits for it to terminate. Throws (the same) unchecked exception if
   * any worker thread failed unexpectedly.
   */
  protected final void awaitTermination(boolean interruptWorkers) throws InterruptedException {
    reallyAwaitTermination(interruptWorkers);

    if (isInterrupted()) {
      // Set interrupted bit on current thread so that callers can see that it was interrupted. Note
      // that if the thread was interrupted while awaiting termination, we might not hit this
      // code path, but then the current thread's interrupt bit is already set, so we are fine.
      Thread.currentThread().interrupt();
    }
    // Throw the first unhandled (worker thread) exception in the main thread. We throw an unchecked
    // exception instead of InterruptedException if both are present because an unchecked exception
    // may indicate a catastrophic failure that should shut down the program. The caller can
    // check the interrupted bit if they will handle the unchecked exception without crashing.
    Throwables.propagateIfPossible(unhandled);

    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
  }

  private void reallyAwaitTermination(boolean interruptWorkers) {
    // TODO(bazel-team): verify that interrupt() is safe for every use of
    // AbstractQueueVisitor and remove the interruptWorkers flag.
    if (interruptWorkers && !jobs.isEmpty()) {
      interruptInFlightTasks();
    }
    if (interruptWorkers) {
      // If the computation is done, this does nothing because there are no outstanding futures. Do
      // not predicate on outstandingFutures.isEmpty() here: in the case of an interrupt, there may
      // still be threads concurrently adding futures to the set, and we need to make sure that
      // those are canceled correctly.
      cancelAllFutures();
    }

    if (isInterrupted()) {
      interruptedLatch.countDown();
    }

    Throwables.propagateIfPossible(catastrophe);
    zeroRemainingTasksLock.lock();
    try {
      while (remainingTasks.get() != 0) {
        try {
          zeroRemainingTasksCondition.await();
        } catch (InterruptedException e) {
          setInterrupted();
        }
      }
    } finally {
      try {
        if (remainingTasks.get() == 0) {
          jobs.clear();
        }
      } finally {
        zeroRemainingTasksLock.unlock();
      }
    }

    if (executorOwnership == ExecutorOwnership.PRIVATE) {
      shutdownExecutorService(catastrophe);
    }
  }

  protected void shutdownExecutorService(Throwable catastrophe) {
      executorService.shutdown();
      for (; ; ) {
        try {
          Throwables.propagateIfPossible(catastrophe);
          executorService.awaitTermination(Integer.MAX_VALUE, TimeUnit.SECONDS);
          break;
        } catch (InterruptedException e) {
          setInterrupted();
        }
      }
  }

  private void interruptInFlightTasks() {
    Thread thisThread = Thread.currentThread();
    for (Map.Entry<Thread, AtomicInteger> entry : jobs.entrySet()) {
      Thread thread = entry.getKey();
      if (entry.getValue().get() > 0 && thisThread != thread) {
        thread.interrupt();
      }
    }
  }

  private void cancelAllFutures() {
    // Nobody else can modify outstandingFutures while this thread is holding the write lock.
    outstandingFuturesLock.writeLock().lock();
    try {
      futuresCancelled = true;
      for (ListenableFuture<?> future : outstandingFutures) {
        future.cancel(/*mayInterruptIfRunning=*/ true);
      }
      outstandingFutures.clear();
    } finally {
      outstandingFuturesLock.writeLock().unlock();
    }
  }
}
