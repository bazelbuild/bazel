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
package com.google.devtools.build.lib.util;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.StandardSystemProperty;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.bugreport.BugReporter;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.lang.management.MemoryUsage;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import javax.annotation.Nullable;
import javax.management.ObjectName;

/**
 * A helper class to offset some items from the final heap metrics.
 *
 * <p>Context: b/311665999.
 */
public final class HeapOffsetHelper {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private HeapOffsetHelper() {}

  static boolean isWorkaroundNeeded() {
    // Verify we're using OpenJDK 21+.
    return StandardSystemProperty.JAVA_VM_NAME.value().contains("OpenJDK")
        && Runtime.version().feature() >= 21;
  }

  /**
   * Triggers a full GC via {@code GC.class_histogram} and returns post-GC used heap bytes minus
   * internal JVM filler bytes from the same full GC cycle. TODO(b/311665999) Remove this ASAP.
   *
   * <p>Sums {@link MemoryPoolMXBean#getCollectionUsage()} across all heap memory pools immediately
   * after {@code gcClassHistogram} completes and subtracts the histogram's filler bytes. Reading
   * {@code getCollectionUsage()} captures the JVM's post-GC snapshot from the safepoint before the
   * histogram {@link String} is allocated (so even a humongous histogram string is excluded) while
   * preserving G1 {@code ContinuesHumongous} region-tail occupancy across collectors. Falls back to
   * {@code Total - fillerBytes} when no heap pool reports {@code getCollectionUsage()}.
   *
   * <p>Returns {@code -1} if the OpenJDK 21+ workaround is not applicable, {@code
   * internalJvmObjectPattern} is {@code null}, or histogram collection/parsing fails (including a
   * missing {@code Total} line).
   */
  public static long getUsedHeapBytesAfterGc(
      @Nullable Pattern internalJvmObjectPattern, BugReporter bugReporter) {
    if (!isWorkaroundNeeded() || internalJvmObjectPattern == null) {
      return -1L;
    }

    String histogram = invokeGcClassHistogram();
    if (histogram == null) {
      return -1L;
    }
    long postGcHeapUsedBytes = getLastCollectionHeapUsedBytes();

    return parseUsedHeapBytes(
        histogram, postGcHeapUsedBytes, internalJvmObjectPattern, bugReporter);
  }

  @VisibleForTesting
  @SuppressWarnings("StringSplitter")
  static long parseUsedHeapBytes(
      String histogram,
      long postGcHeapUsedBytes,
      Pattern internalJvmObjectPattern,
      BugReporter bugReporter) {
    long totalBytes = -1L;
    long fillerBytes = 0L;
    boolean foundInternal = false;
    boolean parseSuccess = true;
    try {
      for (String line : histogram.split("\n")) {
        String trimmed = line.trim();
        if (trimmed.startsWith("Total")) {
          String[] parts = trimmed.split("\\s+");
          if (parts.length >= 3 && parts[0].equals("Total")) {
            totalBytes = Long.parseLong(parts[2]);
            continue;
          }
        }
        Matcher m = internalJvmObjectPattern.matcher(line);
        // [<num>, <#instances>, <#bytes>, <class name>]
        if (m.find()) {
          foundInternal = true;
          fillerBytes += Long.parseLong(trimmed.split("\\s+")[2]);
        }
      }
    } catch (RuntimeException e) {
      parseSuccess = false;
      logger.atWarning().withCause(e).log(
          "Failed to parse heap bytes from gcClassHistogram output");
    }

    if (!parseSuccess || totalBytes < 0) {
      if (parseSuccess) {
        logger.atWarning().log("Missing Total line in gcClassHistogram output");
      }
      return -1L;
    }

    logIfMissingFillerArray(bugReporter, foundInternal, histogram);

    long baseHeapBytes = postGcHeapUsedBytes >= 0 ? postGcHeapUsedBytes : totalBytes;
    long usedBytes = Math.max(0L, baseHeapBytes - fillerBytes);
    logger.atInfo().log(
        "Measured %d used heap bytes after GC (base=%d, collectionUsage=%d, total=%d, filler=%d).",
        usedBytes, baseHeapBytes, postGcHeapUsedBytes, totalBytes, fillerBytes);
    return usedBytes;
  }

  private static long getLastCollectionHeapUsedBytes() {
    long totalUsed = 0L;
    boolean foundPool = false;
    for (MemoryPoolMXBean pool : ManagementFactory.getMemoryPoolMXBeans()) {
      if (pool.getType() == MemoryType.HEAP) {
        MemoryUsage usage = pool.getCollectionUsage();
        if (usage != null) {
          totalUsed += usage.getUsed();
          foundPool = true;
        }
      }
    }
    return foundPool ? totalUsed : -1L;
  }

  @Nullable
  private static String invokeGcClassHistogram() {
    try {
      return (String)
          ManagementFactory.getPlatformMBeanServer()
              .invoke(
                  new ObjectName("com.sun.management:type=DiagnosticCommand"),
                  "gcClassHistogram",
                  new Object[] {null},
                  new String[] {"[Ljava.lang.String;"});
    } catch (Exception e) {
      // Swallow all exceptions.
      logger.atWarning().withCause(e).log(
          "Failed to obtain the size of jdk.internal.vm.FillerArray");
      return null;
    }
  }

  /**
   * Logs a non-fatal bug report if the filler-array type wasn't found.
   *
   * <p>Note that this can happen if we're issuing command fast enough for the filler array to not
   * be present yet, as can happen in tests. The default bug reporter crashes in tests, so logging
   * is skipped when a test uses it. A test that passes its own bug reporter still gets the report.
   */
  @SuppressWarnings("ReferenceEquality") // The default bug reporter is a singleton.
  private static void logIfMissingFillerArray(
      BugReporter bugReporter, boolean foundInternal, String histogram) {
    if (TestType.isInTest() && bugReporter == BugReporter.defaultInstance()) {
      return;
    }

    if (!foundInternal) {
      bugReporter.logUnexpected(
          "Unable to identify JDK 21+ G1 GC internal 'filler' array. Reported Blaze JVM memory"
              + " metrics are volatile See b/311665999.  vm.name=%s, feature=%d histogram=%s",
          StandardSystemProperty.JAVA_VM_NAME.value(), Runtime.version().feature(), histogram);
    }
  }
}
