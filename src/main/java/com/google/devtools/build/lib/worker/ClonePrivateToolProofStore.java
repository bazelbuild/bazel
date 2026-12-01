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

package com.google.devtools.build.lib.worker;

import static java.util.Objects.requireNonNull;

import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools.WarmToolProof;
import com.google.devtools.build.lib.vfs.Path;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;

/** Server-lifetime, exec-root-bound receipts for clone-private worker tools. */
public final class ClonePrivateToolProofStore {
  private static final int MAX_ENTRIES = 16;
  private static final int MAX_PENDING = 16;

  private record Identity(Label target, String cohort) {}

  /** Selection comes from the verified proof, never from a worker key. */
  public record Receipt(WarmToolProof proof, String selectionKey) {}

  private record Pending(Identity identity, WarmToolProof proof) {}

  /** An in-flight registration, closed after the resource manager has finished borrowing. */
  public static class Registration implements AutoCloseable {
    private final ClonePrivateToolProofStore store;
    private final Thread thread;
    private final Pending receipt;

    private Registration(ClonePrivateToolProofStore store, Thread thread, Pending receipt) {
      this.store = store;
      this.thread = thread;
      this.receipt = receipt;
    }

    @Override
    public void close() {
      synchronized (store) {
        if (store.pending.get(thread) == receipt) {
          store.pending.remove(thread);
        }
      }
    }
  }

  private final Path execRoot;
  private final Map<Identity, WarmToolProof> proofs =
      new LinkedHashMap<>(MAX_ENTRIES, 0.75f, true);
  // Resource acquisition may borrow on another thread. Bound the in-flight handoffs even if a
  // caller fails to close its registration; an evicted receipt can only cause a closed failure.
  private final Map<Thread, Pending> pending = new LinkedHashMap<>();

  /** The registering runner must supply proofs captured against this server's exec root. */
  public ClonePrivateToolProofStore(Path execRoot) {
    this.execRoot = requireNonNull(execRoot);
  }

  public boolean matchesExecRoot(Path root) {
    return execRoot.equals(root);
  }

  /** Replaces the most recent proof for a configured target; does not retain action metadata. */
  public synchronized Registration register(Label target, String cohort, WarmToolProof proof) {
    requireNonNull(target);
    if (cohort == null || cohort.isEmpty()) {
      throw new IllegalArgumentException("Missing clone-private cohort");
    }
    requireNonNull(proof);
    if (!proof.matchesExecRoot(execRoot)) {
      throw new IllegalArgumentException("Clone-private tool proof belongs to another exec root");
    }
    Identity identity = new Identity(target, cohort);
    proofs.put(identity, proof);
    if (proofs.size() > MAX_ENTRIES) {
      proofs.remove(proofs.keySet().iterator().next());
    }
    Thread thread = Thread.currentThread();
    Pending receipt = new Pending(identity, proof);
    pending.remove(thread);
    if (pending.size() == MAX_PENDING) {
      pending.remove(pending.keySet().iterator().next());
    }
    pending.put(thread, receipt);
    return new Registration(this, thread, receipt);
  }

  /** Returns only the registered proof for this exact key manifest and server exec root. */
  public synchronized Receipt resolve(WorkerKey key) {
    if (key == null
        || !key.isClonePrivate()
        || !execRoot.equals(key.getExecRoot())
        || key.getClonePrivateTools() == null) {
      return null;
    }
    Identity identity = new Identity(key.getClonePrivateTarget(), key.getClonePrivateCohort());
    WarmToolProof proof = proofs.get(identity);
    Pending own = pending.get(Thread.currentThread());
    if (matches(own, identity, key)) {
      pending.remove(Thread.currentThread());
      return new Receipt(own.proof(), own.proof().selectionKey());
    }
    if (proof != null
        && proof.matchesExecRoot(execRoot)
        && proof.snapshot().sameManifest(key.getClonePrivateTools())) {
      return new Receipt(proof, proof.selectionKey());
    }
    Iterator<Pending> it = pending.values().iterator();
    while (it.hasNext()) {
      Pending candidate = it.next();
      if (matches(candidate, identity, key)) {
        it.remove();
        return new Receipt(candidate.proof(), candidate.proof().selectionKey());
      }
    }
    return null;
  }

  private boolean matches(Pending pending, Identity identity, WorkerKey key) {
    return pending != null
        && pending.identity().equals(identity)
        && pending.proof().matchesExecRoot(execRoot)
        && pending.proof().snapshot().sameManifest(key.getClonePrivateTools());
  }

  /** Drops all receipts, for example when the server's worker pool is torn down. */
  public synchronized void clear() {
    proofs.clear();
    pending.clear();
  }

  synchronized int pendingCountForTesting() {
    return pending.size();
  }
}
