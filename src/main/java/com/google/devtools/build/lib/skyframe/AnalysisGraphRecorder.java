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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.base.Preconditions.checkState;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.collect.ObjectToIntMap;
import com.google.devtools.build.lib.concurrent.ForkJoinUtil;
import com.google.devtools.build.lib.skyframe.TransitiveClosureCounter.Counts;
import com.google.devtools.build.skyframe.GroupedDeps;
import com.google.devtools.build.skyframe.SkyKey;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinTask;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;

/**
 * Records the analysis graph (the nodes for which {@link TransitiveClosureCounter#isRelevant}
 * holds, plus the edges between them) in a compact in-memory form as nodes finish evaluating, and
 * computes transitive analysis node and action counts per root from it. Used when Skyframe does not
 * keep the edges of the graph itself.
 *
 * <p>{@link #record} must be called for a node before it is marked done (see {@link
 * com.google.devtools.build.skyframe.EvaluationProgressReceiver#committing}), so that it is called
 * for the dependencies of a node before the node itself. Analysis threads only copy the relevant
 * direct dependency keys of each node and hand it to a background encoder thread through a
 * concurrent queue, in the order of the calls. The encoder thread owns the key to ID map and
 * assigns IDs in that order, so every edge points from a higher to a lower ID and the IDs are a
 * topological order. Dependencies that were never recorded (e.g. because they failed) are dropped.
 *
 * <p>Nodes are either encoded independently, as a list of the indices of their direct deps in a
 * delta-encoded list or as a reference to a previous node in the same block, a bitmask that tells
 * which of the referenced node's deps are reused, and a delta-encoded list of the new deps.
 *
 * <p>Each node's record is: action count + 1 (varint), then either {@code 0, degree, gaps} or
 * {@code ref, copy bitmask over the referenced node's dep list, residual count, residual gaps},
 * where {@code ref} names one of the previous {@link #LOOKBACK_WINDOW} nodes in the same block of
 * {@link #BLOCK_SIZE} nodes. Gaps are varints of the differences between dep IDs starting from the
 * node's own ID. A record that references another one has a chain depth of one more than the
 * referenced record, and no record has a chain depth of more than {@link #MAX_CHAIN_LENGTH}, so
 * that the dependencies of a single node can be decoded quickly.
 *
 * <p>Deps are always listed in descending order so that gaps are as small as possible.
 *
 * <p>For example, take node 100 with 3 actions and the deps 90, 95 and 97. Without a reference, its
 * record is:
 *
 * <pre>
 *   4        action count + 1
 *   0        no reference
 *   3        number of deps
 *   2 1 4    gaps: 100-97-1=2, 97-95-1=1, 95-90-1=4
 * </pre>
 *
 * <p>If node 101 then has 2 actions and the deps 90, 95, 98 and 100, it can reference node 100 at
 * distance 1: it shares 90 and 95 (bits 0 and 1 of node 100's dep list 90, 95, 97) and only needs
 * to list 98 and 100:
 *
 * <pre>
 *   3        action count + 1
 *   1        reference: node 101 - 1 = 100
 *   0b011    bitmask over node 100's deps, one bit per dep, 8 per byte: copy 90 and 95, not 97
 *   2        number of residual deps
 *   0 1      gaps: 101-100-1=0, 100-98-1=1
 * </pre>
 *
 * <p>This is 6 bytes instead of the 7 bytes of the record without a reference ({@code 3, 0, 4, 0,
 * 1, 2, 4}). Nodes that are not rules have an action count of -1, so their records start with 0.
 *
 * <p>The transitive counts are computed by {@link TransitiveClosureCounter} directly on the encoded
 * form.
 */
public final class AnalysisGraphRecorder {
  // The number of previous records a record can reference.
  private static final int LOOKBACK_WINDOW = 64;
  // The maximum number of records that decoding a single record can require decoding in addition.
  private static final int MAX_CHAIN_LENGTH = 8;
  // The number of records (not bytes) per block. Records only reference records in the same block,
  // so blocks can be decoded independently and in parallel; counting records rather than bytes
  // makes finding the block of a node a division.
  private static final int BLOCK_SIZE = 4096;
  // The encoder thread is woken up once per this many recorded nodes, so that wakeups are rare.
  private static final int WAKEUP_BATCH = 1024;
  private static final SkyKey[] NO_KEYS = new SkyKey[0];
  // The initial size of the encoder's scratch arrays; enough for the dep lists of almost all nodes.
  private static final int INITIAL_SCRATCH_SIZE = 1 << 10;
  // The maximum length of the varint encoding of a non-negative int: 7 bits per byte.
  private static final int MAX_INT_VARINT_BYTES = 5;

  /** A node waiting to be encoded. */
  private static final class Pending {
    final SkyKey key;
    final int actions;
    final SkyKey[] deps;

    Pending(SkyKey key, int actions, SkyKey[] deps) {
      this.key = key;
      this.actions = actions;
      this.deps = deps;
    }
  }

  // Put in the queue by stopEncoder(). The encoder thread exits when it takes it from the queue, so
  // it encodes exactly the nodes that were recorded before it.
  private static final Pending POISON_PILL = new Pending(null, -1, NO_KEYS);

  // Nodes waiting to be encoded, in the order in which they were recorded.
  private final ConcurrentLinkedQueue<Pending> pending = new ConcurrentLinkedQueue<>();
  private final AtomicInteger recordedNodes = new AtomicInteger();
  // One permit per wakeup of the encoder thread. Unlike with wait/notify, a permit released while
  // the encoder is busy is not lost: its next acquire() returns immediately.
  private final Semaphore wakeups = new Semaphore(0);
  private final Encoder encoder = new Encoder();
  private final Thread encoderThread;

  public AnalysisGraphRecorder() {
    encoderThread = new Thread(encoder, "analysis-graph-recorder");
    encoderThread.setDaemon(true);
    encoderThread.start();
  }

  /**
   * Records a node that is about to be marked done. {@code actions} is -1 for non-rule nodes. Must
   * be called after the calls for all of the node's dependencies have returned.
   */
  public void record(SkyKey key, int actions, GroupedDeps directDeps) {
    // Configured targets and aspects can still be committed after recording finished at the end of
    // analysis, in evaluations that re-enable analysis:
    //
    // - with Skymeld, the one that reports action conflicts if the main evaluation found any (see
    //   SkyframeBuildView#handleActionConflicts);
    // - those of SkyframeExecutor#evaluateSkyKeys and #evaluateSkyKeysWithExecution (e.g. the one
    //   that builds the coverage report).
    //
    // These nodes end up behind the poison pill in the queue, so they are never encoded, and so not
    // counted.
    SkyKey[] deps = NO_KEYS;
    int n = 0;
    for (SkyKey dep : directDeps.getAllElementsAsIterable()) {
      if (!TransitiveClosureCounter.isRelevant(dep)) {
        continue;
      }
      if (n == deps.length) {
        deps = Arrays.copyOf(deps, Math.max(8, 2 * n));
      }
      deps[n++] = dep;
    }
    if (n != deps.length) {
      deps = Arrays.copyOf(deps, n);
    }
    // The queue keeps the order of the calls, so the deps of a node, whose calls returned before
    // this one, are always ahead of it.
    pending.add(new Pending(key, actions, deps));
    // Wake the encoder thread up only once per batch, because waking it up is expensive.
    if (recordedNodes.incrementAndGet() % WAKEUP_BATCH == 0) {
      wakeups.release();
    }
  }

  /** Makes the encoder thread encode the remaining nodes and exit. */
  private void stopEncoder() {
    // Calling this more than once is harmless: the encoder thread stops at the first poison pill.
    pending.add(POISON_PILL);
    wakeups.release();
  }

  /**
   * Stops accepting nodes and waits until everything recorded so far is encoded, at which point the
   * encoder thread has exited. Called at the end of the analysis phase; idempotent. If interrupted,
   * returns early; the encoder thread still exits once it has encoded the nodes that were already
   * recorded.
   */
  public void finishRecording() {
    stopEncoder();
    try {
      encoderThread.join();
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
    }
  }

  /**
   * Runs on the encoder thread: takes nodes from the queue in order, assigns them IDs and encodes
   * them. Its state is only accessed by the encoder thread, and by others after it has exited.
   */
  private final class Encoder implements Runnable {
    // Only needed to look up IDs by key, so released by count() once it has the IDs of the roots.
    // Accessed without locking: like the rest of the encoder's state, it is confined to the encoder
    // thread, and count() only reads it after joining that thread.
    private ObjectToIntMap<SkyKey> ids = new ObjectToIntMap<>();
    private int encodedNodes = 0;
    private final ArrayList<byte[]> blocks = new ArrayList<>();
    // The dep lists of the last LOOKBACK_WINDOW nodes, which records can reference.
    private final int[][] window = new int[LOOKBACK_WINDOW][];
    // The block being encoded.
    private byte[] buf = new byte[1 << 17];
    private int bufLen = 0;
    // Scratch space, grown independently of each other as needed.
    private int[] depIds = new int[INITIAL_SCRATCH_SIZE];
    private int[] residual = new int[INITIAL_SCRATCH_SIZE];
    private boolean[] copied = new boolean[INITIAL_SCRATCH_SIZE];
    // The chain depths of the last LOOKBACK_WINDOW nodes.
    private final int[] depth = new int[LOOKBACK_WINDOW];

    @Override
    public void run() {
      while (true) {
        Pending p = pending.poll();
        if (p == POISON_PILL) {
          flushBlock();
          break;
        }
        if (p != null) {
          encode(p);
          continue;
        }
        wakeups.acquireUninterruptibly();
      }
    }

    /** Assigns the next ID to {@code p} and encodes it. All of its recorded deps have IDs. */
    private void encode(Pending p) {
      // Skyframe commits a node at most once per build without incremental state, unless the node
      // is deleted and re-evaluated, which only happens once the analysis cache is discarded,
      // after recording has finished.
      checkState(ids.getUnsynchronized(p.key) < 0, "%s was recorded twice", p.key);
      if (depIds.length < p.deps.length) {
        depIds = new int[2 * p.deps.length];
      }
      int n = 0;
      for (SkyKey dep : p.deps) {
        int id = ids.getUnsynchronized(dep);
        // Dependencies that were never recorded (e.g. because they failed) are dropped.
        if (id >= 0) {
          depIds[n++] = id;
        }
      }
      // Skyframe guarantees that the direct deps of a node have no duplicates (see GroupedDeps),
      // which the gap encoding relies on.
      Arrays.sort(depIds, 0, n);
      int[] deps = Arrays.copyOf(depIds, n);
      int id = encodedNodes;
      encode(id, p.actions, deps);
      if (id % BLOCK_SIZE == BLOCK_SIZE - 1) {
        flushBlock();
      }
      encodedNodes = id + 1;
      ids.putUnsynchronized(p.key, id);
    }

    /**
     * Appends the record of node {@code id} with the given action count and sorted {@code deps} to
     * the current block (see the class comment for the format).
     *
     * <p>Nodes next to each other often have very similar dep lists (e.g. the configured targets of
     * a package, or a target and its aspects), so a record can instead reference the dep list of
     * one of the previous {@link #LOOKBACK_WINDOW} records in the same block: it then stores which
     * of the referenced deps it shares as a bitmask and only lists the remaining ("residual") deps.
     * This method computes the encoded size of every candidate and writes the smallest.
     *
     * <p>The class Javadoc has more details about the encoding.
     */
    private void encode(int id, int actions, int[] deps) {
      // Room for the action count and a record without a reference: the action count, the "no
      // reference" byte, the number of deps and one gap per dep, each varint at most
      // MAX_INT_VARINT_BYTES long. The other case reserves its own room below.
      ensure(1 + MAX_INT_VARINT_BYTES * (deps.length + 2));
      putVarint(actions + 1);
      if (residual.length < deps.length) {
        residual = new int[deps.length * 2];
      }
      // The size of the record without a reference: one byte for "no reference" (0), the number of
      // deps and the gaps between them.
      long best = 1 + varintLen(deps.length) + gapsLen(id, deps, deps.length);
      int bestRef = 0;
      int blockStart = id - id % BLOCK_SIZE;

      // Try every previous record in the lookback window and the same block as a reference.
      for (int r = Math.max(blockStart, id - LOOKBACK_WINDOW); r < id; r++) {
        int[] refDeps = window[r % LOOKBACK_WINDOW]; // The raw deps of the candidate ref'd record.
        if (refDeps.length == 0) {
          // The candidate has no deps, so it can't be used as a reference.
          continue;
        }

        if (depth[r % LOOKBACK_WINDOW] >= MAX_CHAIN_LENGTH) {
          // Records whose chains are already as long as allowed cannot be referenced, so that
          // decoding a record never needs more than MAX_CHAIN_LENGTH other records.
          continue;
        }

        int residualCount = diff(deps, refDeps);
        if (residualCount == deps.length) {
          continue; // nothing in common, doesn't make sense to use the candidate as reference
        }
        // The size of the record with a reference to r: one byte for the distance to r, one bit
        // per dep of r saying whether it is shared, then the number of residual deps and their
        // gaps.
        long cost =
            1
                + bitmaskBytes(refDeps.length)
                + varintLen(residualCount)
                + gapsLen(id, residual, residualCount);
        if (cost < best) {
          best = cost;
          bestRef = id - r;
        }
      }

      // Now that we know which reference is best, record the node.
      // A record that references another one has a chain one longer than the referenced one.
      int chainDepth = bestRef == 0 ? 0 : depth[(id - bestRef) % LOOKBACK_WINDOW] + 1;
      if (bestRef == 0) {
        // No reference: 0, the number of deps, then the gaps between them.
        buf[bufLen++] = 0;
        putVarint(deps.length);
        putGaps(id, deps, deps.length);
      } else {
        // Reference: the distance to the referenced record, the bitmask of the shared deps, then
        // the number of residual deps and their gaps. diff() is called again because `copied` and
        // `residual` hold the result for the last candidate, not necessarily for the best one.
        int[] refDeps = window[(id - bestRef) % LOOKBACK_WINDOW];
        int residualCount = diff(deps, refDeps);
        // Room for the distance byte, the bitmask, the number of residual deps and one gap per
        // residual dep, each varint at most MAX_INT_VARINT_BYTES long. The bitmask can be longer
        // than the room reserved above, because the referenced dep list can be much longer than
        // this one.
        ensure(1 + bitmaskBytes(refDeps.length) + MAX_INT_VARINT_BYTES * (residualCount + 1));
        buf[bufLen++] = (byte) bestRef;

        // Encode whether each dep in the referenced record is copied from the referenced record,
        // bit by bit: the outer loop is for each byte, the inner for each bit in it.
        for (int k = 0; k < refDeps.length; k += 8) {
          int m = 0;
          for (int b = 0; b < 8 && k + b < refDeps.length; b++) {
            if (copied[k + b]) {
              m |= 1 << b;
            }
          }
          buf[bufLen++] = (byte) m;
        }
        putVarint(residualCount);
        putGaps(id, residual, residualCount);
      }
      // Make this node available as a reference to the next ones. Only done now, because the record
      // LOOKBACK_WINDOW nodes back, which this one can reference, is in the same slot.
      depth[id % LOOKBACK_WINDOW] = chainDepth;
      window[id % LOOKBACK_WINDOW] = deps;
    }

    /**
     * Compares the dep list of the node being encoded with that of a candidate referenced record.
     *
     * <p>Sets {@code copied[j]} for each {@code j < refDeps.length} to whether {@code refDeps[j]}
     * is also in {@code deps} (that is, whether the referencing record can copy it from the
     * referenced one instead of storing it) and stores the deps that are not in {@code refDeps} in
     * {@code residual[0 .. residualCount)}, in ascending order.
     *
     * <p>Both lists are sorted, so this is a single merge-like pass over both of them.
     *
     * @param deps the sorted dep IDs of the node being encoded
     * @param refDeps the sorted dep IDs of the candidate referenced record
     * @return the number of residual deps, i.e. those that are in {@code deps} but not in {@code
     *     refDeps}
     */
    private int diff(int[] deps, int[] refDeps) {
      if (copied.length < refDeps.length) {
        copied = new boolean[refDeps.length * 2];
      }
      Arrays.fill(copied, 0, refDeps.length, false);
      int j = 0;
      int residualCount = 0;
      for (int dep : deps) {
        // Skip the deps of the referenced record that are smaller than `dep`, so not in `deps`.
        while (j < refDeps.length && refDeps[j] < dep) {
          j++;
        }
        if (j < refDeps.length && refDeps[j] == dep) {
          copied[j++] = true;
        } else {
          residual[residualCount++] = dep;
        }
      }
      return residualCount;
    }

    private void flushBlock() {
      if (bufLen == 0) {
        return;
      }
      blocks.add(Arrays.copyOf(buf, bufLen));
      bufLen = 0;
    }

    private void ensure(int extra) {
      if (bufLen + extra > buf.length) {
        buf = Arrays.copyOf(buf, Math.max(buf.length * 2, bufLen + extra));
      }
    }

    /** Appends {@code v} as a varint (see {@link #getVarint}). */
    private void putVarint(long v) {
      while (v >= 0x80) {
        buf[bufLen++] = (byte) ((v & 0x7f) | 0x80);
        v >>>= 7;
      }
      buf[bufLen++] = (byte) v;
    }

    /**
     * Appends the gap encoding of the dep IDs {@code sortedDeps[0 .. count)} of node {@code id}.
     *
     * <p>Deps always have lower IDs than the node itself and are sorted in ascending order, so the
     * list is written from its end: first the distance from {@code id} to its largest dep, then the
     * distance from each dep to the next smaller one, each minus one (it is never zero because
     * there are no duplicates) and as a varint. Since deps are usually close to the node in the
     * topological order, most gaps fit in one byte. {@link #readGaps} is the inverse.
     */
    private void putGaps(int id, int[] sortedDeps, int count) {
      int prev = id;
      for (int j = count - 1; j >= 0; j--) {
        putVarint(prev - sortedDeps[j] - 1);
        prev = sortedDeps[j];
      }
    }
  }

  /**
   * Waits for the encoder, then computes transitive analysis node and action counts for each of
   * {@code roots} that was recorded, in passes over ranges of roots so that the bitmasks never
   * exceed {@code maxMaskBytes}.
   */
  public ImmutableMap<SkyKey, Counts> count(Collection<? extends SkyKey> roots, long maxMaskBytes)
      throws InterruptedException {
    stopEncoder();
    encoderThread.join();
    // The encoder thread has exited, so its state can be read here.
    checkState(encoder.ids != null, "count() was already called");
    int n = encoder.encodedNodes;
    ArrayList<SkyKey> rootKeys = new ArrayList<>(roots.size());
    ArrayList<Integer> rootIdList = new ArrayList<>(roots.size());
    for (SkyKey root : roots) {
      int id = encoder.ids.getUnsynchronized(root);
      if (id >= 0 && id < n) {
        rootKeys.add(root);
        rootIdList.add(id);
      }
    }
    // Nothing else needs the key map, so let it be garbage collected before counting allocates.
    encoder.ids = null;
    int numRoots = rootKeys.size();
    if (numRoots == 0) {
      // Don't bother starting a pool if there is nothing to count.
      return ImmutableMap.of();
    }
    int[] rootIds = rootIdList.stream().mapToInt(Integer::intValue).toArray();
    long[] totals =
        ForkJoinUtil.withPool(
            "analysis-graph-counter",
            pool -> {
              RecordedGraph graph = new RecordedGraph(encoder.blocks, n, pool);
              return TransitiveClosureCounter.count(graph, rootIds, pool, maxMaskBytes);
            });
    ImmutableMap.Builder<SkyKey, Counts> result = ImmutableMap.builderWithExpectedSize(numRoots);
    for (int i = 0; i < numRoots; i++) {
      result.put(rootKeys.get(i), new Counts(totals[i], totals[numRoots + i]));
    }
    return result.buildKeepingLast();
  }

  /**
   * Random access to the recorded graph for {@link TransitiveClosureCounter}. Building it decodes
   * every block once, in parallel, to find where each record starts and to compute the in-degrees.
   * Reading a node decodes its record and the at most {@link #MAX_CHAIN_LENGTH} records its record
   * references directly or indirectly.
   */
  private static final class RecordedGraph implements TransitiveClosureCounter.Graph {
    private static final VarHandle INT_ARRAY = MethodHandles.arrayElementVarHandle(int[].class);

    private final List<byte[]> blocks;

    /** The offset of the record of each node in its block. */
    final int[] offsets;

    final int[] indegrees;

    RecordedGraph(List<byte[]> blocks, int nodeCount, ForkJoinPool pool)
        throws InterruptedException {
      this.blocks = blocks;
      this.offsets = new int[nodeCount];
      this.indegrees = new int[nodeCount];
      ThreadLocal<BlockDecoder> decoders = ThreadLocal.withInitial(BlockDecoder::new);
      // Wrapping the parallel stream in a task submitted to `pool` runs it in `pool`.
      ForkJoinUtil.run(
          pool,
          ForkJoinTask.adapt(() ->
              IntStream.range(0, blocks.size())
                  .parallel()
                  .forEach(b -> {
                    BlockDecoder decoder = decoders.get();
                    decoder.decode(blocks.get(b), b * BLOCK_SIZE, offsets);
                    for (int e = 0; e < decoder.start[decoder.count]; e++) {
                      INT_ARRAY.getAndAdd(indegrees, decoder.deps[e], 1);
                    }
                  })));
    }

    @Override
    public int nodeCount() {
      return offsets.length;
    }

    @Override
    public int indegree(int id) {
      return indegrees[id];
    }

    @Override
    public void read(int id, TransitiveClosureCounter.NodeView out) {
      // TransitiveClosureCounter creates the NodeViews, so the first read() with each of them
      // (that is, once per thread and pass) allocates the scratch space.
      if (out.scratch == null) {
        out.scratch = new Scratch();
      }
      Scratch scratch = (Scratch) out.scratch;
      out.size = decodeRecord(blocks.get(id / BLOCK_SIZE), id, 0, scratch);
      out.actions = scratch.actions;
      out.deps = scratch.lists[0];
    }

    /**
     * Decodes the dependencies of node {@code id}, whose record is in {@code in}, into {@code
     * scratch.lists[level]} in ascending order and returns their number. At level 0, also stores
     * the action count in {@code scratch.actions}.
     */
    private int decodeRecord(byte[] in, int id, int level, Scratch scratch) {
      int[] pos = scratch.pos[level];
      pos[0] = offsets[id];
      int actions = (int) getVarint(in, pos) - 1;
      if (level == 0) {
        scratch.actions = actions;
      }
      int ref = Byte.toUnsignedInt(in[pos[0]++]);
      if (ref == 0) {
        // This dep list doesn't reference any other. Simply decode it as a list of varint gaps.
        int degree = (int) getVarint(in, pos);
        int[] out = scratch.ensure(level, degree);
        readGaps(id, in, pos, out, 0, degree);
        return degree;
      }
      // Decode the referenced record first, then this one on top of it. Since the referenced record
      // can potentially reference another, this is a recursive call.
      int refLength = decodeRecord(in, id - ref, level + 1, scratch);
      int[] out = scratch.ensure(level, refLength);
      int copiedCount = readSharedDeps(in, pos, scratch.lists[level + 1], 0, refLength, out, 0);

      // Now decode the residual deps of this record and merge it with the copied deps.
      int residualCount = (int) getVarint(in, pos);
      out = scratch.ensure(level, copiedCount + residualCount);
      readResidualDepsAndMerge(in, pos, id, residualCount, out, 0, copiedCount);
      return copiedCount + residualCount;
    }
  }

  /**
   * Per-thread scratch space of {@link RecordedGraph#read}.
   *
   * <p>This is solely used to avoid allocating arrays in each call to {@link
   * RecordedGraph#decodeRecord}. Otherwise, no state is shared between such calls.
   *
   * <p>Decoding a record that references another one requires decoding the referenced record first,
   * which can in turn reference another one, up to {@link #MAX_CHAIN_LENGTH} records deep. The
   * record at level 0 is the one being read, the record at level {@code i + 1} is the one
   * referenced by the record at level {@code i}. Each level needs its own dep list and read
   * position, because the record at level {@code i} is only decoded partially (up to the reference)
   * when the decoding of the record at level {@code i + 1} starts.
   */
  private static final class Scratch {
    // lists[level] holds the decoded, sorted dep IDs of the record at that level (only the first
    // as many entries as decodeRecord() returned for it are valid).
    final int[][] lists = new int[MAX_CHAIN_LENGTH + 1][];
    // pos[level][0] is the read position in the block of the record at that level; a one-element
    // array so that getVarint() can advance it.
    final int[][] pos = new int[MAX_CHAIN_LENGTH + 1][1];
    int actions;

    Scratch() {
      for (int i = 0; i <= MAX_CHAIN_LENGTH; i++) {
        lists[i] = new int[64];
      }
    }

    /** Ensures that {@code lists[level]} can hold {@code size} ints, keeping its contents. */
    int[] ensure(int level, int size) {
      if (lists[level].length < size) {
        lists[level] = Arrays.copyOf(lists[level], Math.max(size, 2 * lists[level].length));
      }
      return lists[level];
    }
  }

  /**
   * Decodes all records of one block, in order, to find the byte offset of each record (so that
   * {@link RecordedGraph#read} can decode any single one later) and the dep IDs of each record (to
   * compute the in-degrees).
   *
   * <p>Records are decoded in order, so the dep list of a referenced record is always already
   * decoded when a record that references it is.
   */
  private static final class BlockDecoder {
    // The number of records in the decoded block.
    int count;
    // The dep IDs of the i-th record of the block are deps[start[i] .. start[i + 1]). These are
    // indices into `deps`, not byte offsets into the block.
    final int[] start = new int[BLOCK_SIZE + 1];
    // The dep IDs of all records of the block, each record's in ascending order.
    int[] deps = new int[1 << 16];

    /**
     * Decodes {@code in}, storing the offset of each record in {@code offsets} by node ID.
     *
     * <p>In contrast to {@link RecordedGraph#decodeRecord}, keeps the dep ID list of every record
     * of the block until the whole block is decoded, because a dep ID list is likely to be
     * referenced by one of the next records soon.
     */
    void decode(byte[] in, int blockStart, int[] offsets) {
      // The read position in `in`; a one-element array so that getVarint() can advance it.
      int[] pos = {0};
      count = 0;
      int e = 0;
      while (pos[0] < in.length) {
        int id = blockStart + count;
        offsets[id] = pos[0];
        long unusedActions = getVarint(in, pos); // Not needed here.
        start[count] = e;
        int ref = Byte.toUnsignedInt(in[pos[0]++]);
        if (ref == 0) {
          // This dep list doesn't reference any other. Decode the dep ID list directly as a gap
          // list.
          int degree = (int) getVarint(in, pos);
          ensure(e + degree);
          readGaps(id, in, pos, deps, e, degree);
          e += degree;
        } else {
          int refIndex = count - ref;
          int refStart = start[refIndex];
          int refLength = start[refIndex + 1] - refStart;
          // At most refLength deps are copied. The referenced deps are before `e`, so copying them
          // to `e` and after doesn't overwrite them.
          ensure(e + refLength);
          int copiedCount = readSharedDeps(in, pos, deps, refStart, refLength, deps, e);
          int residualCount = (int) getVarint(in, pos);
          ensure(e + copiedCount + residualCount);
          readResidualDepsAndMerge(in, pos, id, residualCount, deps, e, copiedCount);
          e += copiedCount + residualCount;
        }
        count++;
        start[count] = e;
      }
    }

    /** Ensures that {@link #deps} can hold {@code size} ints, keeping its contents. */
    private void ensure(int size) {
      if (deps.length < size) {
        deps = Arrays.copyOf(deps, Math.max(size, deps.length * 2));
      }
    }
  }

  // The following methods decode the parts of a record (see the class comment for the format).
  // They are shared by RecordedGraph, which decodes single records, and BlockDecoder, which decodes
  // whole blocks. They read from `in` at `pos[0]` and advance it.

  /**
   * Reads {@code count} gaps written by {@link Encoder#putGaps} for node {@code id} and stores the
   * resulting dep IDs in ascending order in {@code out[off .. off + count)}.
   *
   * <p>The gaps are the distances from {@code id} to its largest dep and from each dep to the next
   * smaller one, minus one, so the list is filled from its end by subtracting each gap plus one
   * from the previous ID.
   */
  private static void readGaps(int id, byte[] in, int[] pos, int[] out, int off, int count) {
    int prev = id;
    for (int j = count - 1; j >= 0; j--) {
      prev = prev - (int) getVarint(in, pos) - 1;
      out[off + j] = prev;
    }
  }

  /**
   * Reads the bitmask of a record that references another one, which tells which deps of the
   * referenced dep list {@code refDeps[refOff .. refOff + refLength)} this record shares, one bit
   * per referenced dep, and stores the shared deps in ascending order in {@code out[outOff ..)}.
   *
   * <p>{@code out} must have room for {@code refLength} deps at {@code outOff}. It can be the same
   * array as {@code refDeps} if {@code outOff >= refOff + refLength}.
   *
   * @return the number of shared deps
   */
  private static int readSharedDeps(
      byte[] in, int[] pos, int[] refDeps, int refOff, int refLength, int[] out, int outOff) {
    int copiedCount = 0;
    for (int k = 0; k < refLength; k += 8) {
      int m = Byte.toUnsignedInt(in[pos[0]++]);
      for (int bit = 0; bit < 8 && k + bit < refLength; bit++) {
        if ((m & (1 << bit)) != 0) {
          out[outOff + copiedCount++] = refDeps[refOff + k + bit];
        }
      }
    }
    return copiedCount;
  }

  /**
   * Reads the {@code residualCount} residual deps of node {@code id} (the ones that are not shared
   * with the referenced record) and merges them into the {@code copiedCount} shared deps in {@code
   * out[outOff ..)} that {@link #readSharedDeps} stored, so that {@code out[outOff .. outOff +
   * copiedCount + residualCount)} is the whole dep list of the node in ascending order.
   *
   * <p>{@link Encoder#putGaps} writes the gaps starting from the largest dep, so the residual deps
   * are decoded in descending order, which is the order in which the merge, which runs from the
   * back so that the shared deps are never overwritten before they are read, needs them. So they
   * are decoded one at a time, without a scratch array.
   *
   * <p>{@code out} must have room for {@code copiedCount + residualCount} deps at {@code outOff}.
   */
  private static void readResidualDepsAndMerge(
      byte[] in, int[] pos, int id, int residualCount, int[] out, int outOff, int copiedCount) {
    // The last shared dep not yet moved.
    int i = outOff + copiedCount - 1;
    // Where the next largest dep goes. k - i is the number of residual deps not yet read, so k > i
    // until the last one is written, after which the remaining shared deps are already in place.
    int k = outOff + copiedCount + residualCount - 1;
    int prev = id;
    for (int j = residualCount; j > 0; j--) {
      int residualDep = prev - (int) getVarint(in, pos) - 1;
      prev = residualDep;
      while (i >= outOff && out[i] > residualDep) {
        out[k--] = out[i--];
      }
      out[k--] = residualDep;
    }
  }

  /**
   * Reads a varint from {@code in} at {@code pos[0]} and advances {@code pos[0]} past it.
   *
   * <p>A varint stores a non-negative number in as few bytes as possible, 7 bits per byte starting
   * with the least significant ones (the same as in protocol buffers). The high bit of each byte is
   * set if more bytes follow, so numbers below 128 take one byte.
   */
  private static long getVarint(byte[] in, int[] pos) {
    long v = 0;
    int shift = 0;
    while (true) {
      int b = Byte.toUnsignedInt(in[pos[0]++]);
      v |= (long) (b & 0x7f) << shift;
      if (b < 0x80) {
        return v;
      }
      shift += 7;
    }
  }

  /**
   * Returns the number of bytes {@link Encoder#putVarint} writes for {@code v}, that is, one byte
   * per started 7 bits of {@code v}, without writing anything.
   */
  private static int varintLen(long v) {
    int len = 1;
    while (v >= 0x80) {
      v >>>= 7;
      len++;
    }
    return len;
  }

  /**
   * Returns the number of bytes {@link Encoder#putGaps} writes for the dep IDs {@code sortedDeps[0
   * .. count)} of node {@code id}, without writing anything. Used to choose the smallest encoding
   * of a record.
   */
  private static long gapsLen(int id, int[] sortedDeps, int count) {
    long bytes = 0;
    int prev = id;
    for (int j = count - 1; j >= 0; j--) {
      bytes += varintLen(prev - sortedDeps[j] - 1);
      prev = sortedDeps[j];
    }
    return bytes;
  }

  /** Returns the number of bytes of a bitmask with one bit per each of {@code bits} items. */
  private static int bitmaskBytes(int bits) {
    return (bits + 7) / 8;
  }
}
