// Copyright 2023 The Bazel Authors. All rights reserved.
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

import static java.util.concurrent.TimeUnit.SECONDS;

import build.bazel.remote.execution.v2.ServerCapabilities;
import com.google.devtools.build.lib.remote.grpc.Connection;
import io.grpc.ManagedChannel;
import io.reactivex.rxjava3.core.Single;

/** Creates a channel on subscription and transfers ownership on success. */
public interface ChannelConnectionWithServerCapabilitiesFactory {
  /** Failed or cancelled creation must close any resources that were not delivered. */
  Single<? extends ChannelConnectionWithServerCapabilities> create();

  /** Maximum concurrent calls on each channel. */
  int maxConcurrency();

  /** A pooled channel and access to its server capabilities. */
  class ChannelConnectionWithServerCapabilities implements Connection {
    private final ManagedChannel channel;
    private final Single<ServerCapabilities> serverCapabilities;

    public ChannelConnectionWithServerCapabilities(
        ManagedChannel channel, Single<ServerCapabilities> serverCapabilities) {
      this.channel = channel;
      this.serverCapabilities = serverCapabilities;
    }

    public ManagedChannel getChannel() {
      return channel;
    }

    public Single<ServerCapabilities> getServerCapabilities() {
      return serverCapabilities;
    }

    @Override
    public void discard() {
      // shutdown() can leave the channel open after a GO_AWAY frame (b/183340374).
      channel.shutdownNow();
    }

    @Override
    public void close() {
      // Finish closing before restoring cancellation, including interrupts received while waiting.
      boolean wasInterrupted = Thread.interrupted();
      try {
        discard();
        while (true) {
          try {
            channel.awaitTermination(Integer.MAX_VALUE, SECONDS);
            break;
          } catch (InterruptedException e) {
            wasInterrupted = true;
          }
        }
      } finally {
        if (wasInterrupted) {
          Thread.currentThread().interrupt();
        }
      }
    }
  }
}
