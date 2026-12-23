// Copyright 2016 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.remote.worker;

import static com.google.devtools.build.lib.util.StringEncoding.platformToInternal;

import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.util.ResourceConverter;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.common.options.Converter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.OptionsParsingException;
import java.util.List;

/** Options for remote worker. */
@OptionsClass
public abstract class RemoteWorkerOptions extends OptionsBase {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private static final class PathFragmentConverter extends Converter.Contextless<PathFragment> {
    @Override
    public PathFragment convert(String value) {
      return PathFragment.create(platformToInternal(value));
    }

    @Override
    public String getTypeDescription() {
      return "a path";
    }
  }

  @Option(
      name = "listen_port",
      defaultValue = "8080",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "Listening port for gRPC. Use 0 to have the OS assign a free port.")
  public abstract int getListenPort();

  @Option(
      name = "grpc_port_file",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "When ready, write the bound gRPC port and a trailing newline to this absolute path.")
  public abstract PathFragment getGrpcPortFile();

  @Option(
      name = "work_path",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "A directory for the build worker to do work.")
  public abstract PathFragment getWorkPath();

  @Option(
      name = "cas_path",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "A directory for the build worker to store it's files in. If left unset, and if no "
              + "other store is set, the worker falls back to an in-memory store.")
  public abstract PathFragment getCasPath();

  @Option(
      name = "debug",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Turn this on for debugging remote job failures. There will be extra messages and the "
              + "work directory will be preserved in the case of failure.")
  public abstract boolean getDebug();

  @Option(
      name = "legacy_api",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "Restrict worker to RemoteApi version 2.0 capabilities")
  public abstract boolean getLegacyApi();

  @Option(
      name = "pid_file",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "File for writing the process id for this worker when it is fully started.")
  public abstract PathFragment getPidFile();

  @Option(
      name = "sandboxing",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "If supported on this platform, use sandboxing for increased hermeticity.")
  public abstract boolean getSandboxing();

  @Option(
      name = "sandboxing_writable_path",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      allowMultiple = true,
      help = "When using sandboxing, allow running actions to write to this path.")
  public abstract List<PathFragment> getSandboxingWritablePaths();

  @Option(
      name = "sandboxing_tmpfs_dir",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      allowMultiple = true,
      help = "When using sandboxing, mount an empty tmpfs onto this path for each running action.")
  public abstract List<PathFragment> getSandboxingTmpfsDirs();

  @Option(
      name = "sandboxing_block_network",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "When using sandboxing, block network access for running actions.")
  public abstract boolean getSandboxingBlockNetwork();

  @Option(
      name = "jobs",
      defaultValue = "auto",
      converter = JobsConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "The maximum number of concurrent jobs to run. Takes "
              + ResourceConverter.FLAG_SYNTAX
              + ". \"auto\" means to use a reasonable value"
              + " derived from the machine's hardware profile (e.g. the number of processors)."
              + " Values less than 1 or above "
              + MAX_JOBS
              + " are not allowed.")
  public abstract int getJobs();

  @Option(
      name = "http_listen_port",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Starts an embedded HTTP REST server on the given port. The server will simply store PUT "
              + "requests in memory and return them again on GET requests. This is useful for "
              + "testing only.")
  public abstract int getHttpListenPort();

  @Option(
      name = "http_port_file",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Start the HTTP cache and write its bound port followed by a newline to this absolute"
              + " path. If --http_listen_port is 0, the OS assigns a free port.")
  public abstract PathFragment getHttpPortFile();

  @Option(
      name = "tls_certificate",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "Specify the TLS server certificate to use.")
  public abstract PathFragment getTlsCertificate();

  @Option(
      name = "tls_private_key",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help = "Specify the TLS private key to be used.")
  public abstract PathFragment getTlsPrivateKey();

  @Option(
      name = "tls_ca_certificate",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "Specify a CA certificate to use for authenticating clients; setting this implicitly "
              + "requires client authentication (aka mTLS).")
  public abstract PathFragment getTlsCaCertificate();

  @Option(
      name = "live_output_streams",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "If true, advertises the stdout and stderr of executing actions as stream names in"
              + " ExecuteOperationMetadata, which clients can read with ByteStream.Read while the"
              + " actions run.")
  public abstract boolean getLiveOutputStreams();

  @Option(
      name = "expected_authorization_token",
      defaultValue = "null",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "The authorization token expected to be present in every request. This is useful for"
              + " testing only.")
  public abstract String getExpectedAuthorizationToken();

  @Option(
      name = "unavailable",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "If true, all gRPC services, except Capabilities, return UNAVAILABLE. This is useful for"
              + " testing only.")
  public abstract boolean getUnavailable();

  @Option(
      name = "error_on_duplicate_downloads",
      defaultValue = "false",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "If true, each individual digest is allowed to be downloaded at most once per tool"
              + " invocation id. This is useful for testing only.")
  public abstract boolean getErrorOnDuplicateDownloads();

  @Option(
      name = "action_cache_integrity_check",
      defaultValue = "true",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "If false, action results are served without checking that the blobs they reference"
              + " are present in the CAS. This emulates remote caches that do not perform"
              + " integrity checks and is useful for testing only.")
  public abstract boolean getActionCacheIntegrityCheck();

  @Option(
      name = "failure_count",
      defaultValue = "0",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "If positive, the first N calls to --failure_method return UNAVAILABLE (re-armed each"
              + " time --failure_marker_file appears). This is useful for testing only, e.g. to"
              + " drive the remote failure circuit breaker.")
  public abstract int getFailureCount();

  @Option(
      name = "failure_method",
      defaultValue = "google.bytestream.ByteStream/Read",
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "The fully-qualified gRPC method (service/method) that --failure_count applies to. This"
              + " is useful for testing only.")
  public abstract String getFailureMethod();

  @Option(
      name = "failure_marker_file",
      defaultValue = "null",
      converter = PathFragmentConverter.class,
      documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
      effectTags = {OptionEffectTag.UNKNOWN},
      help =
          "If set, --failure_count only injects failures while this file exists, and the failure"
              + " budget re-arms each time the file (re)appears. This lets a test arm failures for"
              + " a specific build. This is useful for testing only.")
  public abstract PathFragment getFailureMarkerFile();

  private static final int MAX_JOBS = 16384;

  /**
   * Converter for jobs. Takes {@value FLAG_SYNTAX}. Values must be between 1 and {@value MAX_JOBS}.
   * Values higher than {@value MAX_JOBS} will be set to {@value MAX_JOBS}.
   */
  public static class JobsConverter extends ResourceConverter.IntegerConverter {
    public JobsConverter() {
      super(/* auto= */ HOST_CPUS_SUPPLIER, /* minValue= */ 1, /* maxValue= */ MAX_JOBS);
    }

    @Override
    public Integer checkAndLimit(Integer value) throws OptionsParsingException {
      if (value < minValue) {
        throw new OptionsParsingException(
            String.format("Value '(%d)' must be at least %d.", value, minValue));
      }
      if (value > maxValue) {
        logger.atWarning().log(
            "Flag remoteWorker \"jobs\" ('%d') was set too high. "
                + "This is a result of passing large values to --jobs. "
                + "Using '%d' jobs",
            value, maxValue);
        value = maxValue;
      }
      return value;
    }
  }
}
