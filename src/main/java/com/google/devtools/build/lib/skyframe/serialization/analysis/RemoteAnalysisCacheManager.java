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

package com.google.devtools.build.lib.skyframe.serialization.analysis;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.skyframe.serialization.SkycacheMetadataParams;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.TopLevelTargetsMatchStatus;
import com.google.devtools.build.skyframe.InMemoryGraph;
import com.google.devtools.build.skyframe.SkyKey;
import java.util.Collection;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.TimeoutException;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import javax.annotation.Nullable;

/** A collection of dependencies and minor bits of functionality for remote analysis caching. */
// Non-final for mockability
public class RemoteAnalysisCacheManager implements SkycacheCoordinator {
  private final RemoteAnalysisCacheMode mode;

  private final Future<? extends RemoteAnalysisCacheClient> analysisCacheClient;
  private final Future<? extends AnalysisCacheInvalidator> analysisCacheInvalidator;

  private final Collection<Label> topLevelTargets;

  private final ExtendedEventHandler eventHandler;

  private final SkycacheMetadataParams skycacheMetadataParams;

  private boolean bailedOut;

  private final boolean minimizeMemory;
  private final boolean keepGoing;

  private final SettablePlatformConfigurationProvider platformConfigurationProvider;

  private final RemoteAnalysisCachingServerState currentInvocationState;

  /** Formats a metadata query result into a user-facing message, or returns null for none. */
  @Nullable
  private final BiFunction<TopLevelTargetsMatchStatus, String, String>
      metadataQueryMessageFormatter;

  /**
   * Bundles the three Skycache dependency views for a build invocation:
   *
   * <ul>
   *   <li>{@code skycacheCoordinator}: manages build-level Skycache setup, metadata lookup,
   *       invalidation, and memory minimization.
   *   <li>{@code readerDeps}: provides cache retrieval dependencies to SkyFunctions during analysis
   *       and execution.
   *   <li>{@code writerDeps}: provides serialization and upload dependencies for writing frontier
   *       values and build metadata.
   * </ul>
   *
   * <p>{@code readerDeps} and {@code writerDeps} remain separate interfaces even though {@link
   * SkycacheDeps} currently backs both, keeping reader and writer responsibilities decoupled at
   * call sites.
   */
  public record AnalysisDeps(
      SkycacheCoordinator skycacheCoordinator,
      SkycacheReaderDepsProvider readerDeps,
      SkycacheWriterDepsProvider writerDeps) {}

  public static RemoteAnalysisCacheManager createDisabled() {
    return new RemoteAnalysisCacheManager();
  }

  private RemoteAnalysisCacheManager() {
    this.mode = RemoteAnalysisCacheMode.OFF;
    this.analysisCacheClient = null;
    this.analysisCacheInvalidator = null;
    this.topLevelTargets = ImmutableList.of();
    this.minimizeMemory = false;
    this.keepGoing = false;
    this.eventHandler = null;
    this.skycacheMetadataParams = null;
    this.platformConfigurationProvider = null;
    this.currentInvocationState = RemoteAnalysisCachingServerState.initializeEmpty();
    this.metadataQueryMessageFormatter = null;
  }

  RemoteAnalysisCacheManager(
      RemoteAnalysisCacheMode mode,
      ExtendedEventHandler eventHandler,
      SkycacheMetadataParams skycacheMetadataParams,
      Future<? extends RemoteAnalysisCacheClient> analysisCacheClient,
      Future<? extends AnalysisCacheInvalidator> analysisCacheInvalidator,
      Collection<Label> topLevelTargets,
      boolean minimizeMemory,
      SettablePlatformConfigurationProvider platformConfigurationProvider,
      @Nullable
          BiFunction<TopLevelTargetsMatchStatus, String, String> metadataQueryMessageFormatter) {
    this(
        mode,
        eventHandler,
        skycacheMetadataParams,
        analysisCacheClient,
        analysisCacheInvalidator,
        topLevelTargets,
        minimizeMemory,
        /* keepGoing= */ false,
        platformConfigurationProvider,
        RemoteAnalysisCachingServerState.initializeEmpty(),
        metadataQueryMessageFormatter);
  }

  RemoteAnalysisCacheManager(
      RemoteAnalysisCacheMode mode,
      ExtendedEventHandler eventHandler,
      SkycacheMetadataParams skycacheMetadataParams,
      Future<? extends RemoteAnalysisCacheClient> analysisCacheClient,
      Future<? extends AnalysisCacheInvalidator> analysisCacheInvalidator,
      Collection<Label> topLevelTargets,
      boolean minimizeMemory,
      boolean keepGoing,
      SettablePlatformConfigurationProvider platformConfigurationProvider,
      RemoteAnalysisCachingServerState currentInvocationState,
      @Nullable
          BiFunction<TopLevelTargetsMatchStatus, String, String> metadataQueryMessageFormatter) {
    this.mode = mode;
    this.analysisCacheClient = analysisCacheClient;
    this.analysisCacheInvalidator = analysisCacheInvalidator;
    this.topLevelTargets = topLevelTargets;
    this.minimizeMemory = minimizeMemory;
    this.keepGoing = keepGoing;
    this.eventHandler = eventHandler;
    this.skycacheMetadataParams = skycacheMetadataParams;
    this.platformConfigurationProvider = platformConfigurationProvider;
    this.currentInvocationState = Preconditions.checkNotNull(currentInvocationState);
    this.metadataQueryMessageFormatter = metadataQueryMessageFormatter;
  }

  @Override
  public RemoteAnalysisCacheMode mode() {
    return mode;
  }

  @Override
  public void queryMetadataAndMaybeBailout() throws InterruptedException {
    Preconditions.checkState(mode == RemoteAnalysisCacheMode.DOWNLOAD);
    if (skycacheMetadataParams == null) {
      return;
    }
    if (skycacheMetadataParams.getTargets().isEmpty()) {
      eventHandler.handle(
          Event.warn("Skycache: Not querying Skycache metadata because invocation has no targets"));
    } else {
      try {
        RemoteAnalysisCacheClient client =
            SkycacheDeps.resolveWithTimeout(analysisCacheClient, "analysis cache client");
        if (client == null) {
          bailedOut = true;
          eventHandler.handle(
              Event.warn(
                  "Skycache: Failed to initialize analysis cache client for metadata query."
                      + " Skipping query."));
          return;
        }
        LookupTopLevelTargetsResult result =
            client.lookupTopLevelTargets(
                skycacheMetadataParams.getEvaluatingVersion(),
                skycacheMetadataParams.getConfigurationHash(),
                skycacheMetadataParams.getUseFakeStampData(),
                skycacheMetadataParams.getBazelVersion());

        TopLevelTargetsMatchStatus matchStatus = result.status();
        if (matchStatus != TopLevelTargetsMatchStatus.MATCH_STATUS_MATCH) {
          bailedOut = true;
        }
        if (metadataQueryMessageFormatter != null) {
          String text = metadataQueryMessageFormatter.apply(matchStatus, result.statusMessage());
          if (text != null) {
            eventHandler.handle(
                matchStatus == TopLevelTargetsMatchStatus.MATCH_STATUS_MATCH
                    ? Event.info(text)
                    : Event.warn(text));
          }
        }
      } catch (ExecutionException | TimeoutException e) {
        bailedOut = true;
        eventHandler.handle(
            Event.warn(
                "Skycache: Error with metadata store: "
                    + e.getMessage()
                    + ". Bailing out to local evaluation."));
      }
    }
  }

  private void checkEnabled() {
    Preconditions.checkState(
        mode != RemoteAnalysisCacheMode.OFF, "Remote analysis cache is disabled");
  }

  @Override
  public Set<SkyKey> lookupKeysToInvalidate(
      Supplier<ImmutableSet<SkyKey>> keysToLookupSupplier,
      RemoteAnalysisCachingServerState remoteAnalysisCachingState)
      throws InterruptedException {
    checkEnabled();
    AnalysisCacheInvalidator invalidator =
        SkycacheDeps.resolveWithTimeout(analysisCacheInvalidator, "analysis cache invalidator");
    if (invalidator == null) {
      // We need to know which keys to invalidate but we don't have an invalidator, presumably
      // because the backend services couldn't be contacted. Play if safe and invalidate every
      // value retrieved from the remote cache.
      return keysToLookupSupplier.get();
    }
    return invalidator.lookupKeysToInvalidate(keysToLookupSupplier, remoteAnalysisCachingState);
  }

  @Override
  public RemoteAnalysisCachingServerState currentInvocationState() {
    return currentInvocationState;
  }

  @Override
  public boolean bailedOut() {
    checkEnabled();
    return bailedOut;
  }

  @Override
  public void computeSelectionAndMinimizeMemory(InMemoryGraph graph) {
    checkEnabled();
    FrontierSerializer.computeSelectionAndMinimizeMemory(graph, topLevelTargets, keepGoing);
  }

  @Override
  public boolean shouldMinimizeMemory() {
    checkEnabled();
    return minimizeMemory;
  }

  /** Returns the provider, or null when remote analysis caching is disabled. */
  @Override
  @Nullable
  public SettablePlatformConfigurationProvider getPlatformConfigurationProvider() {
    return platformConfigurationProvider;
  }
}
