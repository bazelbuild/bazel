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
package com.google.devtools.build.lib.skyframe.actiongraph.v2;

import static com.google.devtools.build.lib.skyframe.actiongraph.v2.AqueryOutputHandler.OutputType.BINARY;
import static com.google.devtools.build.lib.skyframe.actiongraph.v2.AqueryOutputHandler.OutputType.DELIMITED_BINARY;
import static com.google.devtools.build.lib.skyframe.actiongraph.v2.AqueryOutputHandler.OutputType.TEXT;

import com.google.common.base.Preconditions;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.Action;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.ActionGraphContainer;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.Artifact;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.AspectDescriptor;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.Configuration;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.DepSetOfFiles;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.PathFragment;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.RuleClass;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.Target;
import com.google.devtools.build.lib.skyframe.actiongraph.v2.PrintTask.ProtoPrintTask;
import com.google.devtools.build.lib.skyframe.actiongraph.v2.PrintTask.StreamedProtoPrintTask;
import com.google.devtools.build.lib.skyframe.actiongraph.v2.PrintTask.TextProtoPrintTask;
import com.google.protobuf.CodedOutputStream;
import com.google.protobuf.Message;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.concurrent.Callable;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;
import javax.annotation.Nullable;

/** Manages the various streamed output channels of aquery. This does not support JSON format. */
public class StreamedConsumingOutputHandler implements AqueryConsumingOutputHandler {

  public static final PrintTask POISON_PILL = ProtoPrintTask.create(null, 0);
  private final OutputType outputType;
  private final OutputStream outputStream;
  private final CodedOutputStream codedOutputStream;
  @Nullable private final Writer writer;

  private final ReentrantLock lock = new ReentrantLock();
  private final Condition notEmpty = lock.newCondition();
  private final Condition notFull = lock.newCondition();
  private final Condition exited = lock.newCondition();
  private final Deque<PrintTask> queue = new ArrayDeque<>();
  private final int maxQueueSize;
  private boolean readyToExit = false;

  @SuppressWarnings("DefaultCharset")
  public StreamedConsumingOutputHandler(
      OutputType outputType,
      OutputStream outputStream,
      CodedOutputStream codedOutputStream,
      int maxQueueSize) {
    this.outputType = outputType;
    Preconditions.checkArgument(
        outputType == BINARY || outputType == DELIMITED_BINARY || outputType == TEXT,
        "Only proto, streamed_proto and textproto outputs should be streamed.");
    Preconditions.checkArgument(maxQueueSize > 0, "maxQueueSize must be positive");
    this.outputStream = outputStream;
    this.codedOutputStream = codedOutputStream;
    // This code intentionally uses the platform default encoding.
    this.writer =
        outputType == TEXT ? new BufferedWriter(new OutputStreamWriter(outputStream)) : null;
    this.maxQueueSize = maxQueueSize;
  }

  @Override
  public void outputArtifact(Artifact message) {
    addTaskToQueue(message, ActionGraphContainer.ARTIFACTS_FIELD_NUMBER, "artifacts");
  }

  @Override
  public void outputAction(Action message) {
    addTaskToQueue(message, ActionGraphContainer.ACTIONS_FIELD_NUMBER, "actions");
  }

  @Override
  public void outputTarget(Target message) {
    addTaskToQueue(message, ActionGraphContainer.TARGETS_FIELD_NUMBER, "targets");
  }

  @Override
  public void outputDepSetOfFiles(DepSetOfFiles message) {
    addTaskToQueue(message, ActionGraphContainer.DEP_SET_OF_FILES_FIELD_NUMBER, "dep_set_of_files");
  }

  @Override
  public void outputConfiguration(Configuration message) {
    addTaskToQueue(message, ActionGraphContainer.CONFIGURATION_FIELD_NUMBER, "configuration");
  }

  @Override
  public void outputAspectDescriptor(AspectDescriptor message) {
    addTaskToQueue(
        message, ActionGraphContainer.ASPECT_DESCRIPTORS_FIELD_NUMBER, "aspect_descriptors");
  }

  @Override
  public void outputRuleClass(RuleClass message) {
    addTaskToQueue(message, ActionGraphContainer.RULE_CLASSES_FIELD_NUMBER, "rule_classes");
  }

  @Override
  public void outputPathFragment(PathFragment message) {
    addTaskToQueue(message, ActionGraphContainer.PATH_FRAGMENTS_FIELD_NUMBER, "path_fragments");
  }

  @Override
  public Callable<Void> startConsumer() {
    return new AqueryOutputTaskConsumer();
  }

  @Override
  public void stopConsumer(boolean discardRemainingTasks) throws InterruptedException {
    lock.lock();
    try {
      if (discardRemainingTasks) {
        queue.clear();
        notFull.signalAll();
      }
      enqueueTask(POISON_PILL);
      while (!readyToExit) {
        exited.await();
      }
    } finally {
      lock.unlock();
    }
  }

  /** Construct the printing task and put it in the queue. */
  void addTaskToQueue(Message message, int fieldNumber, String messageLabel) {
    PrintTask task =
        switch (outputType) {
          case BINARY -> ProtoPrintTask.create(message, fieldNumber);
          case DELIMITED_BINARY -> StreamedProtoPrintTask.create(message, fieldNumber);
          case TEXT -> TextProtoPrintTask.create(message, messageLabel);
          default -> throw new IllegalStateException("Unknown outputType: " + outputType);
        };
    lock.lock();
    try {
      enqueueTask(task);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
    } finally {
      lock.unlock();
    }
  }

  private void enqueueTask(PrintTask task) throws InterruptedException {
    while (queue.size() >= maxQueueSize && !readyToExit) {
      notFull.await();
    }
    if (!readyToExit) {
      queue.addLast(task);
      notEmpty.signal();
    }
  }

  @Override
  public void close() throws IOException {
    switch (outputType) {
      case BINARY -> codedOutputStream.flush();
      case DELIMITED_BINARY -> outputStream.flush();
      case TEXT -> writer.flush();
      default -> throw new IllegalStateException("Unknown outputType: " + outputType);
    }
  }

  // Only runs on 1 single thread.
  private class AqueryOutputTaskConsumer implements Callable<Void> {
    @Override
    public Void call() throws InterruptedException, IOException {
      try {
        while (true) {
          PrintTask nextTask;
          lock.lock();
          try {
            while (queue.isEmpty()) {
              notEmpty.await();
            }
            nextTask = queue.removeFirst();
            notFull.signal();
          } finally {
            lock.unlock();
          }

          if (nextTask.equals(POISON_PILL)) {
            return null;
          }
          switch (outputType) {
            case BINARY -> ProtoPrintTask.print(codedOutputStream, (ProtoPrintTask) nextTask);
            case DELIMITED_BINARY ->
                StreamedProtoPrintTask.print(outputStream, (StreamedProtoPrintTask) nextTask);
            case TEXT -> TextProtoPrintTask.print(writer, (TextProtoPrintTask) nextTask);
            default ->
                throw new IllegalStateException("Unknown outputType " + outputType.formatName());
          }
        }
      } finally {
        lock.lock();
        try {
          readyToExit = true;
          notFull.signalAll();
          exited.signalAll();
        } finally {
          lock.unlock();
        }
      }
    }
  }
}
