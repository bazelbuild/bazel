// Copyright 2025 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.repository.starlark;

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.common.base.Ascii;
import com.google.common.base.CharMatcher;
import com.google.common.base.Splitter;
import com.google.common.base.Strings;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.Maps;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.Futures;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.authandtls.BasicHttpAuthenticationEncoder;
import com.google.devtools.build.lib.bazel.debug.WorkspaceRuleEvent;
import com.google.devtools.build.lib.bazel.repository.RepositoryFunctionException;
import com.google.devtools.build.lib.bazel.repository.RepositoryUtils;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache.KeyType;
import com.google.devtools.build.lib.bazel.repository.decompressor.DecompressorDescriptor;
import com.google.devtools.build.lib.bazel.repository.decompressor.DecompressorValue;
import com.google.devtools.build.lib.bazel.repository.downloader.Checksum;
import com.google.devtools.build.lib.bazel.repository.downloader.DownloadManager;
import com.google.devtools.build.lib.bazel.repository.downloader.HttpUtils;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.ExtendedEventHandler.FetchProgress;
import com.google.devtools.build.lib.packages.StarlarkInfo;
import com.google.devtools.build.lib.packages.StructImpl;
import com.google.devtools.build.lib.packages.StructProvider;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.remote.LazyMaterializer;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput.MaybeValue;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput.RepoCacheFriendlyPath;
import com.google.devtools.build.lib.runtime.ProcessWrapper;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor.ExecutionResult;
import com.google.devtools.build.lib.unsafe.StringUnsafe;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.OsUtils;
import com.google.devtools.build.lib.util.io.OutErr;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSymlinkLoopException;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import com.google.devtools.build.skyframe.SkyFunctionException.Transience;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.errorprone.annotations.ForOverride;
import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.net.URI;
import java.net.URISyntaxException;
import java.nio.file.InvalidPathException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import javax.annotation.Nullable;
import net.starlark.java.annot.Param;
import net.starlark.java.annot.ParamType;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.eval.Dict;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.NoneType;
import net.starlark.java.eval.Printer;
import net.starlark.java.eval.Sequence;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkInt;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.StarlarkThread;
import net.starlark.java.eval.StarlarkValue;
import net.starlark.java.eval.Tuple;
import net.starlark.java.syntax.Location;

/** A common base class for Starlark "ctx" objects related to external dependencies. */
@StarlarkBuiltin(name = "starlark_base_external_context", documented = false)
public abstract class StarlarkBaseExternalContext implements AutoCloseable, StarlarkValue {

  /**
   * An asynchronous task run as part of fetching the repository.
   *
   * <p>The main property of such tasks is that they should under no circumstances keep running
   * after fetching the repository is finished, whether successfully or not. To this end, the {@link
   * #cancel()} method must cancel all such work; {@link StarlarkBaseExternalContext#close()} then
   * waits for any threads still executing cancelled work to finish.
   */
  private interface AsyncTask {
    /** Returns a user-friendly description of the task. */
    String getDescription();

    /** Returns where the task was started from. */
    Location getLocation();

    /**
     * Cancels the task, if not done yet. Returns false if the task was still in progress.
     *
     * <p>Note that the task may still be running after this method returns. {@link
     * StarlarkBaseExternalContext#close()} waits for it to finish.
     *
     * <p>No means of error reporting is provided. Any errors should be reported by other means. The
     * only possible error reported as a consequence of calling this method is one that tells the
     * user that they didn't wait for an async task they should have waited for.
     */
    boolean cancel();
  }

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /** Max. length of command line args added as a profiler description. */
  private static final int MAX_PROFILE_ARGS_LEN = 512;

  protected final Path workingDirectory;
  protected final BlazeDirectories directories;
  protected final Environment env;
  protected final ImmutableMap<String, String> repoEnv;
  protected final ImmutableMap<String, String> nonstrictRepoEnv;
  private final StarlarkOS osObject;
  protected final DownloadManager downloadManager;
  protected final double timeoutScaling;
  @Nullable private final ProcessWrapper processWrapper;
  protected final StarlarkSemantics starlarkSemantics;
  protected final String identifyingStringForLogging;
  protected final Label.RepoMappingRecorder repoMappingRecorder;
  private final LinkedHashMap<RepoRecordedInput, String> recordedInputs = new LinkedHashMap<>();
  private final Set<RepoRecordedInput> inputsChangedDuringEvaluation = new HashSet<>();
  private final RepositoryRemoteExecutor remoteExecutor;
  private final List<AsyncTask> asyncTasks;
  private final boolean allowWatchingPathsOutsideWorkspace;
  private final ExecutorService executorService;

  private boolean wasSuccessful = false;

  protected StarlarkBaseExternalContext(
      Path workingDirectory,
      BlazeDirectories directories,
      Environment env,
      ImmutableMap<String, String> repoEnv,
      ImmutableMap<String, String> nonstrictRepoEnv,
      DownloadManager downloadManager,
      double timeoutScaling,
      @Nullable ProcessWrapper processWrapper,
      StarlarkSemantics starlarkSemantics,
      String identifyingStringForLogging,
      @Nullable RepositoryRemoteExecutor remoteExecutor,
      boolean allowWatchingPathsOutsideWorkspace) {
    this.workingDirectory = workingDirectory;
    this.directories = directories;
    this.env = env;
    this.repoEnv = repoEnv;
    this.nonstrictRepoEnv = nonstrictRepoEnv;
    this.osObject = new StarlarkOS(this.repoEnv);
    this.downloadManager = downloadManager;
    this.timeoutScaling = timeoutScaling;
    this.processWrapper = processWrapper;
    this.starlarkSemantics = starlarkSemantics;
    this.identifyingStringForLogging = identifyingStringForLogging;
    this.remoteExecutor = remoteExecutor;
    this.asyncTasks = new ArrayList<>();
    this.allowWatchingPathsOutsideWorkspace = allowWatchingPathsOutsideWorkspace;
    this.executorService =
        Executors.newThreadPerTaskExecutor(
            Thread.ofVirtual()
                .name("downloads[" + identifyingStringForLogging + "]-", 0)
                .factory());
    // This is used by the `Label()` constructor in Starlark, to record any attempts to resolve
    // apparent repo names to canonical repo names. See #20721 for why this is necessary.
    this.repoMappingRecorder =
        (fromRepo, apparentRepoName, canonicalRepoName) ->
            recordInputWithValue(
                new RepoRecordedInput.RecordedRepoMapping(fromRepo, apparentRepoName),
                canonicalRepoName.isVisible() ? canonicalRepoName.getName() : null);
  }

  /**
   * Mark the evaluation using this context as otherwise successful. This is used to determine how
   * to clean up resources in {@link #close()}.
   */
  public final void markSuccessful() {
    wasSuccessful = true;
  }

  @Override
  public final void close() throws EvalException, IOException, InterruptedException {
    // Cancel all pending async tasks.
    boolean hadPendingItems = cancelPendingAsyncTasks();
    // Wait for all (cancelled) async tasks to complete before cleaning up the working directory.
    // This is necessary because downloads may still be in progress and could end up writing to the
    // working directory during deletion, which would cause an error.
    executorService.close();

    if (shouldDeleteWorkingDirectoryOnClose(wasSuccessful)) {
      if (OS.getCurrent() == OS.WINDOWS) {
        // On Windows, an executable that just ran from the working directory can stay locked for a
        // moment after its process exited, so a single delete attempt can fail.
        deleteTreeWithRetries(workingDirectory);
      } else {
        workingDirectory.deleteTree();
      }
    }
    if (hadPendingItems && wasSuccessful) {
      throw Starlark.errorf(
          "Pending asynchronous work after %s finished execution", identifyingStringForLogging);
    }
  }

  public void storeRepoMappingRecorderInThread(StarlarkThread thread) {
    repoMappingRecorder.storeInThread(thread);
  }

  /**
   * Records the given value for the given input and returns the recorded value, which is the value
   * observed first if the input has already been recorded.
   */
  @CanIgnoreReturnValue
  @Nullable
  protected String recordInputWithValue(RepoRecordedInput input, @Nullable String value) {
    // Don't use putIfAbsent as null is a legitimate value.
    if (!recordedInputs.containsKey(input)) {
      recordedInputs.put(input, value);
      return value;
    }
    String recordedValue = recordedInputs.get(input);
    if (!Objects.equals(recordedValue, value) && inputsChangedDuringEvaluation.add(input)) {
      env.getListener()
          .handle(
              Event.warn(
                  """
                  %s during the evaluation of %s, which will cause it to be re-evaluated the next \
                  time Bazel is run. Report this issue to its maintainers.\
                  """
                      .formatted(
                          input.describeChange(recordedValue, value),
                          identifyingStringForLogging)));
    }
    return recordedValue;
  }

  @CanIgnoreReturnValue
  @Nullable
  protected String getValueAndRecordInput(RepoRecordedInput input)
      throws InterruptedException, NeedsSkyframeRestartException, IOException {
    return recordInput(input, input.getValue(env, directories));
  }

  @CanIgnoreReturnValue
  @Nullable
  private String recordInput(RepoRecordedInput input, MaybeValue maybeValue)
      throws NeedsSkyframeRestartException, IOException {
    if (env.valuesMissing()) {
      throw new NeedsSkyframeRestartException();
    }
    return switch (maybeValue) {
      case MaybeValue.Invalid(String reason) -> throw new IOException(reason);
      case MaybeValue.Valid(String value) -> recordInputWithValue(input, value);
    };
  }

  private boolean cancelPendingAsyncTasks() {
    boolean hadPendingItems = false;
    for (AsyncTask task : asyncTasks) {
      if (!task.cancel()) {
        hadPendingItems = true;
        if (wasSuccessful) {
          env.getListener()
              .handle(
                  Event.error(
                      task.getLocation(),
                      String.format(
                          "Work pending after %s finished execution: %s",
                          identifyingStringForLogging, task.getDescription())));
        }
      }
    }

    return hadPendingItems;
  }

  // There is no unregister(). We don't have that many futures in each repository and it just
  // introduces the failure mode of erroneously unregistering async work that's not done.
  private void registerAsyncTask(AsyncTask task) {
    asyncTasks.add(task);
  }

  @ForOverride
  protected abstract boolean shouldDeleteWorkingDirectoryOnClose(boolean successful);

  /** Returns all recorded inputs in the order they were recorded. */
  public ImmutableList<RepoRecordedInput.WithValue> getRecordedInputs() {
    return recordedInputs.entrySet().stream()
        .map(e -> new RepoRecordedInput.WithValue(e.getKey(), e.getValue()))
        .collect(toImmutableList());
  }

  protected void checkInOutputDirectory(String operation, StarlarkPath path)
      throws RepositoryFunctionException {
    checkInOutputDirectory(operation, path, /* checkLeaf= */ false);
  }

  protected void checkInOutputDirectory(String operation, StarlarkPath path, boolean checkLeaf)
      throws RepositoryFunctionException {
    Path target = path.getPath();
    if (!target.startsWith(workingDirectory)) {
      throw outsideOutputDirectoryException(operation, path);
    }
    try {
      if (!workingDirectory.exists(Symlinks.NOFOLLOW)) {
        return;
      }
      Path canonicalRoot = workingDirectory.resolveSymbolicLinks();
      PathFragment rel = target.relativeTo(workingDirectory);
      if (rel.isEmpty()) {
        return;
      }
      PathFragment pathToCheck = checkLeaf ? rel : rel.getParentDirectory();
      if (pathToCheck != null && !pathToCheck.isEmpty()) {
        checkPathWithinRoot(canonicalRoot, pathToCheck, operation, path);
      }
    } catch (FileSymlinkLoopException e) {
      throw new RepositoryFunctionException(
          Starlark.errorf(
              "Cannot %s due to symlink loop for path %s: %s", operation, path, e.getMessage()),
          Transience.PERSISTENT);
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  private void checkPathWithinRoot(
      Path canonicalRoot, PathFragment rel, String operation, StarlarkPath originalPath)
      throws IOException, RepositoryFunctionException {
    Deque<String> remaining = new ArrayDeque<>(rel.splitToListOfSegments());
    Path current = canonicalRoot;
    int symlinksFollowed = 0;
    int missingDepth = 0;
    boolean ignoreCase = workingDirectory.getFileSystem().mayBeCaseOrNormalizationInsensitive();
    while (!remaining.isEmpty()) {
      String segment = remaining.removeFirst();
      if (segment.isEmpty() || segment.equals(".")) {
        continue;
      }
      if (segment.equals("..")) {
        if (missingDepth > 0) {
          missingDepth--;
        } else if (current.equals(canonicalRoot)) {
          throw outsideOutputDirectoryException(operation, originalPath);
        }
        current = current.getParentDirectory();
        continue;
      }
      current = current.getChild(segment);
      if (missingDepth > 0) {
        missingDepth++;
        continue;
      }
      if (current.isSymbolicLink()) {
        if (++symlinksFollowed > FileSystem.MAX_SYMLINKS) {
          throw new FileSymlinkLoopException(originalPath + " (Too many levels of symbolic links)");
        }
        String rawTarget = current.readSymbolicLinkRaw();
        List<String> nextSegments;
        if (isRawAbsolute(rawTarget)) {
          nextSegments = stripRawRootPrefix(rawTarget, workingDirectory, ignoreCase);
          if (nextSegments == null) {
            nextSegments = stripRawRootPrefix(rawTarget, canonicalRoot, ignoreCase);
          }
          if (nextSegments == null) {
            throw outsideOutputDirectoryException(operation, originalPath);
          }
          current = canonicalRoot;
        } else {
          current = current.getParentDirectory();
          nextSegments = splitRawSegments(rawTarget);
        }
        for (int i = nextSegments.size() - 1; i >= 0; i--) {
          remaining.addFirst(nextSegments.get(i));
        }
        continue;
      }
      if (!remaining.isEmpty() && !current.isDirectory(Symlinks.NOFOLLOW)) {
        // Track depth below non-existent or non-directory components so subsequent ".."
        // segments can still climb back into existing directories (or escape canonicalRoot).
        missingDepth = 1;
      }
    }
  }

  private static boolean isRawAbsolute(String rawTarget) {
    if (rawTarget.startsWith("/")) {
      return true;
    }
    if (File.separatorChar == '\\') {
      return rawTarget.startsWith("\\")
          || (rawTarget.length() >= 2
              && Character.isLetter(rawTarget.charAt(0))
              && rawTarget.charAt(1) == ':');
    }
    return false;
  }

  private static List<String> splitRawSegments(String rawPath) {
    Splitter splitter =
        File.separatorChar == '\\' ? Splitter.on(CharMatcher.anyOf("/\\")) : Splitter.on('/');
    return splitter.omitEmptyStrings().splitToList(rawPath);
  }

  @Nullable
  private static List<String> stripRawRootPrefix(String rawTarget, Path root, boolean ignoreCase) {
    String normalizedSeparators =
        File.separatorChar == '\\' ? rawTarget.replace('\\', '/') : rawTarget;
    String drive = root.asFragment().getDriveStr();
    if (!normalizedSeparators.regionMatches(ignoreCase, 0, drive, 0, drive.length())) {
      return null;
    }
    List<String> rawSegments = splitRawSegments(normalizedSeparators.substring(drive.length()));
    ImmutableList<String> rootSegments = root.asFragment().splitToListOfSegments();
    int rawIdx = 0;
    for (String rootSeg : rootSegments) {
      while (rawIdx < rawSegments.size() && rawSegments.get(rawIdx).equals(".")) {
        rawIdx++;
      }
      if (rawIdx >= rawSegments.size()) {
        return null;
      }
      String rawSeg = rawSegments.get(rawIdx++);
      if (ignoreCase ? !rawSeg.equalsIgnoreCase(rootSeg) : !rawSeg.equals(rootSeg)) {
        return null;
      }
    }
    return rawSegments.subList(rawIdx, rawSegments.size());
  }

  private static RepositoryFunctionException outsideOutputDirectoryException(
      String operation, StarlarkPath path) {
    return new RepositoryFunctionException(
        Starlark.errorf(
            "Cannot %s outside of the repository directory for path %s", operation, path),
        Transience.PERSISTENT);
  }

  /**
   * From an authentication dict extract a map of headers.
   *
   * <p>Given a dict as provided as "auth" argument, compute a map specifying for each URI provided
   * which additional headers (as usual, represented as a map from Strings to Strings) should
   * additionally be added to the request. For some form of authentication, in particular basic
   * authentication, adding those headers is enough; for other forms of authentication other
   * measures might be necessary.
   */
  private static ImmutableMap<URI, Map<String, List<String>>> getAuthHeaders(
      Map<String, Dict<?, ?>> auth) throws EvalException {
    ImmutableMap.Builder<URI, Map<String, List<String>>> headers = new ImmutableMap.Builder<>();
    for (Map.Entry<String, Dict<?, ?>> entry : auth.entrySet()) {
      try {
        URI url = HttpUtils.parseUrl(entry.getKey());
        Dict<?, ?> authMap = entry.getValue();
        if (authMap.containsKey("type")) {
          if (Objects.equals(authMap.get("type"), "basic")) {
            if (!authMap.containsKey("login") || !authMap.containsKey("password")) {
              throw Starlark.errorf(
                  "Found request to do basic auth for %s without 'login' and 'password' being"
                      + " provided.",
                  entry.getKey());
            }
            headers.put(
                url,
                ImmutableMap.of(
                    "Authorization",
                    ImmutableList.of(
                        BasicHttpAuthenticationEncoder.encode(
                            String.valueOf(authMap.get("login")),
                            String.valueOf(authMap.get("password"))))));
          } else if (Objects.equals(authMap.get("type"), "pattern")) {
            if (!authMap.containsKey("pattern")) {
              throw Starlark.errorf(
                  "Found request to do pattern auth for %s without a pattern being provided",
                  entry.getKey());
            }

            String result = (String) authMap.get("pattern");

            for (String component : Arrays.asList("password", "login")) {
              String demarcatedComponent = "<" + component + ">";

              if (result.contains(demarcatedComponent)) {
                if (!authMap.containsKey(component)) {
                  throw Starlark.errorf(
                      "Auth pattern contains %s but it was not provided in auth dict.",
                      demarcatedComponent);
                }
              } else {
                // component isn't in the pattern, ignore it
                continue;
              }

              result = result.replaceAll(demarcatedComponent, (String) authMap.get(component));
            }

            headers.put(url, ImmutableMap.of("Authorization", ImmutableList.of(result)));
          }
        }
      } catch (URISyntaxException e) {
        throw new EvalException(e);
      }
    }
    return headers.buildOrThrow();
  }

  private static Map<String, Dict<?, ?>> getAuthContents(Dict<?, ?> x, String what)
      throws EvalException {
    // Dict.cast returns Dict<String, raw Dict>.
    @SuppressWarnings({"unchecked", "rawtypes"})
    Map<String, Dict<?, ?>> res = (Map) Dict.cast(x, String.class, Dict.class, what);
    return res;
  }

  private static ImmutableMap<String, List<String>> getHeaderContents(Dict<?, ?> x, String what)
      throws EvalException {
    Dict<String, Object> headersUnchecked =
        (Dict<String, Object>) Dict.cast(x, String.class, Object.class, what);
    ImmutableMap.Builder<String, List<String>> headers = new ImmutableMap.Builder<>();

    for (Map.Entry<String, Object> entry : headersUnchecked.entrySet()) {
      ImmutableList<String> headerValue;
      Object valueUnchecked = entry.getValue();
      if (valueUnchecked instanceof Sequence) {
        headerValue =
            Sequence.cast(valueUnchecked, String.class, "header values").getImmutableList();
      } else if (valueUnchecked instanceof String) {
        headerValue = ImmutableList.of(valueUnchecked.toString());
      } else {
        throw new EvalException(
            String.format(
                "%s argument must be a dict whose keys are string and whose values are either"
                    + " string or sequence of string",
                what));
      }
      headers.put(entry.getKey(), headerValue);
    }
    return headers.buildOrThrow();
  }

  private static ImmutableList<String> checkAllUrls(Iterable<?> urlList) throws EvalException {
    ImmutableList.Builder<String> result = ImmutableList.builder();

    for (Object o : urlList) {
      if (o instanceof String s) {
        result.add(s);
      } else {
        throw Starlark.errorf(
            "Expected a string or sequence of strings for 'url' argument, but got '%s' item in the"
                + " sequence",
            Starlark.type(o));
      }
    }

    return result.build();
  }

  /** Returns true if the URL targets localhost (127.0.0.1, ::1, or localhost). */
  private static boolean isLocalhostUrl(URI url) {
    String host = url.getHost();
    if (host == null) {
      return false;
    }
    // URI.getHost() may return IPv6 literals with or without brackets depending on JDK version.
    return Ascii.equalsIgnoreCase(host, "localhost")
        || host.equals("127.0.0.1")
        || host.equals("::1")
        || host.equals("[::1]");
  }

  private static ImmutableList<URI> getUrls(
      Object urlOrList, boolean ensureNonEmpty, boolean checksumGiven)
      throws RepositoryFunctionException, EvalException {
    ImmutableList<String> urlStrings;
    if (urlOrList instanceof String string) {
      urlStrings = ImmutableList.of(string);
    } else {
      urlStrings = checkAllUrls((Iterable<?>) urlOrList);
    }
    if (ensureNonEmpty && urlStrings.isEmpty()) {
      throw new RepositoryFunctionException(new IOException("urls not set"), Transience.PERSISTENT);
    }
    ImmutableList.Builder<URI> urls = ImmutableList.builder();
    for (String urlString : urlStrings) {
      URI url;
      try {
        url = HttpUtils.parseUrl(urlString);
      } catch (URISyntaxException e) {
        throw new RepositoryFunctionException(
            new IOException("Bad URL: " + urlString, e), Transience.PERSISTENT);
      }
      if (!HttpUtils.isUrlSupportedByDownloader(url)) {
        throw new RepositoryFunctionException(
            new IOException("Unsupported protocol: " + url.getScheme()), Transience.PERSISTENT);
      }
      if (!checksumGiven) {
        if (!Ascii.equalsIgnoreCase("http", url.getScheme()) || isLocalhostUrl(url)) {
          urls.add(url);
        }
      } else {
        urls.add(url);
      }
    }
    ImmutableList<URI> urlsResult = urls.build();
    if (ensureNonEmpty && urlsResult.isEmpty()) {
      throw new RepositoryFunctionException(
          new IOException(
              "No URLs left after removing plain http URLs due to missing checksum."
                  + " Please provide either a checksum or an https download location."),
          Transience.PERSISTENT);
    }
    return urlsResult;
  }

  private void warnAboutChecksumError(List<URI> urls, String errorMessage) {
    // Inform the user immediately, even though the file will still be downloaded.
    // This cannot be done by a regular error event, as all regular events are recorded
    // and only shown once the execution of the repository rule is finished.
    // So we have to provide the information as update on the progress
    String url = urls.isEmpty() ? "(unknown)" : urls.get(0).toString();
    reportProgress("Will fail after download of " + url + ". " + errorMessage);
  }

  private Optional<Checksum> validateChecksum(String sha256, String integrity, List<URI> urls)
      throws RepositoryFunctionException, EvalException {
    if (!sha256.isEmpty()) {
      if (!integrity.isEmpty()) {
        throw Starlark.errorf("Expected either 'sha256' or 'integrity', but not both");
      }
      try {
        return Optional.of(Checksum.fromString(KeyType.SHA256, sha256));
      } catch (Checksum.InvalidChecksumException e) {
        warnAboutChecksumError(urls, e.getMessage());
        throw new RepositoryFunctionException(
            Starlark.errorf(
                "Checksum error in %s: %s", identifyingStringForLogging, e.getMessage()),
            Transience.PERSISTENT);
      }
    }

    if (integrity.isEmpty()) {
      return Optional.empty();
    }

    try {
      return Optional.of(Checksum.fromSubresourceIntegrity(integrity));
    } catch (Checksum.InvalidChecksumException e) {
      warnAboutChecksumError(urls, e.getMessage());
      throw new RepositoryFunctionException(
          Starlark.errorf("Checksum error in %s: %s", identifyingStringForLogging, e.getMessage()),
          Transience.PERSISTENT);
    }
  }

  private Checksum calculateChecksum(Optional<Checksum> originalChecksum, Path path)
      throws IOException, InterruptedException {
    if (originalChecksum.isPresent()) {
      // The checksum is checked on download, so if we got here, the user provided checksum is good
      return originalChecksum.get();
    }
    try {
      return Checksum.fromString(KeyType.SHA256, DownloadCache.getChecksum(KeyType.SHA256, path));
    } catch (Checksum.InvalidChecksumException e) {
      throw new IllegalStateException(
          "Unexpected invalid checksum from internal computation of SHA-256 checksum on "
              + path.getPathString(),
          e);
    }
  }

  private StructImpl calculateDownloadResult(Optional<Checksum> checksum, Path downloadedPath)
      throws InterruptedException, RepositoryFunctionException {
    Checksum finalChecksum;
    long size;
    try {
      finalChecksum = calculateChecksum(checksum, downloadedPath);
      size = downloadedPath.getFileSize();
    } catch (IOException e) {
      throw new RepositoryFunctionException(
          new IOException(
              "Couldn't hash downloaded file (" + downloadedPath.getPathString() + ")", e),
          Transience.PERSISTENT);
    }

    ImmutableMap.Builder<String, Object> out = ImmutableMap.builder();
    out.put("success", true);
    out.put("integrity", finalChecksum.toSubresourceIntegrity());

    // For compatibility with older Bazel versions that don't support non-SHA256 checksums.
    if (finalChecksum.getKeyType() == KeyType.SHA256) {
      out.put("sha256", finalChecksum.toString());
    }
    out.put("size_bytes", StarlarkInt.of(size));
    return StarlarkInfo.create(StructProvider.STRUCT, out.buildOrThrow());
  }

  @StarlarkBuiltin(name = "pending_download", documented = false)
  private class PendingDownload implements StarlarkValue, AsyncTask {
    private final boolean executable;
    private final boolean allowFail;
    private final StarlarkPath outputPath;
    private final Optional<Checksum> checksum;
    private final RepositoryFunctionException checksumValidation;
    private final Future<Path> future;
    private final Location location;

    private PendingDownload(
        boolean executable,
        boolean allowFail,
        StarlarkPath outputPath,
        Optional<Checksum> checksum,
        RepositoryFunctionException checksumValidation,
        Future<Path> future,
        Location location) {
      this.executable = executable;
      this.allowFail = allowFail;
      this.outputPath = outputPath;
      this.checksum = checksum;
      this.checksumValidation = checksumValidation;
      this.future = future;
      this.location = location;
    }

    @Override
    public String getDescription() {
      return String.format("downloading to '%s'", outputPath);
    }

    @Override
    public Location getLocation() {
      return location;
    }

    @Override
    public boolean cancel() {
      return !future.cancel(true);
    }

    @StarlarkMethod(
        name = "wait",
        doc =
            """
            Blocks until the completion of the download and returns or throws as blocking \
            <code>download()</code> call would.
            """)
    public StructImpl await() throws InterruptedException, RepositoryFunctionException {
      return completeDownload(this);
    }

    @Override
    public void repr(Printer printer, StarlarkSemantics semantics) {
      printer.append(String.format("<pending download to '%s'>", outputPath));
    }

    @Override
    public void debugPrint(Printer printer, StarlarkThread thread) {
      printer.append(
          String.format("<pending download (state: %s) to '%s'>", future.state(), outputPath));
    }
  }

  private StructImpl completeDownload(PendingDownload pendingDownload)
      throws RepositoryFunctionException, InterruptedException {
    Path downloadedPath;
    try {
      downloadedPath = downloadManager.finalizeDownload(pendingDownload.future);
      if (pendingDownload.executable) {
        pendingDownload.outputPath.getPath().setExecutable(true);
      }
    } catch (IOException e) {
      if (pendingDownload.allowFail) {
        ImmutableMap<String, Object> struct =
            ImmutableMap.of("success", false, "error", e.toString());
        return StarlarkInfo.create(StructProvider.STRUCT, struct);
      } else {
        throw new RepositoryFunctionException(e, Transience.TRANSIENT);
      }
    } catch (InvalidPathException e) {
      throw new RepositoryFunctionException(
          Starlark.errorf(
              "Could not create output path %s: %s", pendingDownload.outputPath, e.getMessage()),
          Transience.PERSISTENT);
    }
    if (pendingDownload.checksumValidation != null) {
      throw pendingDownload.checksumValidation;
    }

    return calculateDownloadResult(pendingDownload.checksum, downloadedPath);
  }

  @StarlarkMethod(
      name = "download",
      doc =
"""
Downloads a file to the output path for the provided url and returns a struct \
containing <code>success</code>, a flag which is <code>true</code> if the \
download completed successfully, and if successful, a hash of the file \
with the fields <code>sha256</code> and <code>integrity</code>, as well as \
<code>size_bytes</code>, which contains the size of the downloaded file in bytes as an integer. If the value \
of the <code>success</code> field is false, the <code>error</code> field will be set \
with a message indicating why the download failed. The message in the <code>error</code> \
field is for debugging purposes only and should not be relied upon as a stable API (the \
format of the string can change between patch versions of Bazel). \
When <code>sha256</code> or <code>integrity</code> is user specified, setting an explicit \
<code>canonical_id</code> is highly recommended. e.g. \
<a href='/rules/lib/repo/cache#get_default_canonical_id'><code>get_default_canonical_id</code></a>
""",
      useStarlarkThread = true,
      parameters = {
        @Param(
            name = "url",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Iterable.class, generic1 = String.class),
            },
            named = true,
            doc = "List of mirror URLs referencing the same file."),
        @Param(
            name = "output",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            defaultValue = "''",
            named = true,
            doc = "path to the output file, relative to the repository directory."),
        @Param(
            name = "sha256",
            defaultValue = "''",
            named = true,
            doc =
                """
                The expected SHA-256 hash of the file downloaded. \
                This must match the SHA-256 hash of the file downloaded. It is a security \
                risk to omit the SHA-256 as remote files can change. At best omitting this \
                field will make your build non-hermetic. It is optional to make development \
                easier but should be set before shipping. \
                If provided, the repository cache will first be checked for a file with the \
                given hash; a download will only be attempted if the file was not found in \
                the cache. After a successful download, the file will be added to the cache.
                """),
        @Param(
            name = "executable",
            defaultValue = "False",
            named = true,
            doc = "Set the executable flag on the created file, false by default."),
        @Param(
            name = "allow_fail",
            defaultValue = "False",
            named = true,
            doc =
                """
                If set, indicate the error in the return value \
                instead of raising an error for failed downloads. A failed download may \
                leave a partially downloaded file at the output path, or a file that \
                doesn't match <code>sha256</code> or <code>integrity</code>, so check \
                <code>success</code> before using the file.
                """),
        @Param(
            name = "canonical_id",
            defaultValue = "''",
            named = true,
            doc =
                """
                If set, restrict cache hits to those cases where the file was added to the cache \
                with the same canonical id. By default caching uses the checksum \
                (<code>sha256</code> or <code>integrity</code>).
                """),
        @Param(
            name = "auth",
            defaultValue = "{}",
            named = true,
            doc = "An optional dict specifying authentication information for some of the URLs."),
        @Param(
            name = "headers",
            defaultValue = "{}",
            named = true,
            doc = "An optional dict specifying http headers for all URLs."),
        @Param(
            name = "integrity",
            defaultValue = "''",
            named = true,
            positional = false,
            doc =
                """
                Expected checksum of the file downloaded, in Subresource Integrity format. \
                This must match the checksum of the file downloaded. It is a security \
                risk to omit the checksum as remote files can change. At best omitting this \
                field will make your build non-hermetic. It is optional to make development \
                easier but should be set before shipping. \
                If provided, the repository cache will first be checked for a file with the \
                given checksum; a download will only be attempted if the file was not found in \
                the cache. After a successful download, the file will be added to the cache.
                """),
        @Param(
            name = "block",
            defaultValue = "True",
            named = true,
            positional = false,
            doc =
                """
                If set to false, the call returns immediately and instead of the regular return \
                value, it returns a token with one single method, wait(), which blocks \
                until the download is finished and returns the usual return value or \
                throws as usual.
                """)
      })
  public Object download(
      Object url,
      Object output,
      String sha256,
      Boolean executable,
      Boolean allowFail,
      String canonicalId,
      Dict<?, ?> authUnchecked, // <String, Dict> expected
      Dict<?, ?> headersUnchecked, // <String, List<String> | String> expected
      String integrity,
      Boolean block,
      StarlarkThread thread)
      throws RepositoryFunctionException, EvalException, InterruptedException {
    PendingDownload download = null;
    ImmutableMap<URI, Map<String, List<String>>> authHeaders =
        getAuthHeaders(getAuthContents(authUnchecked, "auth"));

    ImmutableMap<String, List<String>> headers = getHeaderContents(headersUnchecked, "headers");

    ImmutableList<URI> urls =
        getUrls(
            url,
            /* ensureNonEmpty= */ !allowFail,
            /* checksumGiven= */ !Strings.isNullOrEmpty(sha256)
                || !Strings.isNullOrEmpty(integrity));
    Optional<Checksum> checksum = null;
    RepositoryFunctionException checksumValidation = null;
    try {
      checksum = validateChecksum(sha256, integrity, urls);
    } catch (RepositoryFunctionException e) {
      checksum = Optional.<Checksum>empty();
      checksumValidation = e;
    }

    StarlarkPath outputPath = getPath(output, thread);
    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newDownloadEvent(
            urls,
            output.toString(),
            sha256,
            integrity,
            executable,
            identifyingStringForLogging,
            thread.getCallerLocation());
    env.getListener().post(w);

    try {
      checkInOutputDirectory("write", outputPath, /* checkLeaf= */ true);
      makeDirectories(outputPath.getPath());
      if (outputPath.getPath().isSymbolicLink()) {
        outputPath.getPath().delete();
      }
    } catch (IOException e) {
      download =
          new PendingDownload(
              executable,
              allowFail,
              outputPath,
              checksum,
              checksumValidation,
              Futures.immediateFailedFuture(e),
              thread.getCallerLocation());
    }
    if (download == null) {
      Future<Path> downloadFuture =
          downloadManager.startDownload(
              executorService,
              urls,
              headers,
              authHeaders,
              checksum,
              canonicalId,
              Optional.<String>empty(),
              outputPath.getPath(),
              nonstrictRepoEnv,
              identifyingStringForLogging,
              // The repo rule may modify the file after the download, so we cannot guarantee that
              // hardlinking is safe.
              /* mayHardlink= */ false);
      download =
          new PendingDownload(
              executable,
              allowFail,
              outputPath,
              checksum,
              checksumValidation,
              downloadFuture,
              thread.getCallerLocation());
      registerAsyncTask(download);
    }
    if (!block) {
      return download;
    } else {
      return completeDownload(download);
    }
  }

  // Do not manually edit. To get a ready-to-copy-and-paste string of updated decompression formats,
  // run the test in StarlarkBaseExternalContextTest.
  static final String SUPPORTED_DECOMPRESSION_FORMATS =
"""
"zip", "jar", "war", "aar", "nupkg", "whl", "tar", "tar.gz", "tgz", "gz", \
"tar.xz", "txz", "xz", "tar.zst", "tzst", "zst", "tar.bz2", "tbz", "bz2", "ar", \
"deb", "7z", "tar.br" or "br"\
""";

  @StarlarkMethod(
      name = "download_and_extract",
      doc =
"""
Downloads a file to the output path for the provided url, extracts it, and returns a \
struct containing <code>success</code>, a flag which is <code>true</code> if the \
download completed successfully, and if successful, a hash of the file with the \
fields <code>sha256</code> and <code>integrity</code>, as well as the <code>size_bytes</code> \
of the downloaded file in bytes as an integer. If the value \
of the <code>success</code> field is false, the <code>error</code> field will be set \
with a message indicating why the download failed. The message in the <code>error</code> \
field is for debugging purposes only and should not be relied upon as a stable API (the \
format of the string can change between patch versions of Bazel). \
When <code>sha256</code> or <code>integrity</code> is user specified, setting an explicit \
<code>canonical_id</code> is highly recommended. e.g. \
<a href='/rules/lib/repo/cache#get_default_canonical_id'><code>get_default_canonical_id</code></a>
""",
      useStarlarkThread = true,
      parameters = {
        @Param(
            name = "url",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Iterable.class, generic1 = String.class),
            },
            named = true,
            doc = "List of mirror URLs referencing the same file."),
        @Param(
            name = "output",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            defaultValue = "''",
            named = true,
            doc =
                """
                Path to the directory where the archive will be unpacked, \
                relative to the repository directory.
                """),
        @Param(
            name = "sha256",
            defaultValue = "''",
            named = true,
            doc =
                """
                The expected SHA-256 hash of the file downloaded. \
                This must match the SHA-256 hash of the file downloaded. It is a security \
                risk to omit the SHA-256 as remote files can change. At best omitting this \
                field will make your build non-hermetic. It is optional to make development \
                easier but should be set before shipping. \
                If provided, the repository cache will first be checked for a file with the \
                given hash; a download will only be attempted if the file was not found in \
                the cache. After a successful download, the file will be added to the \
                cache.
                """),
        @Param(
            name = "type",
            defaultValue = "''",
            named = true,
            doc =
                // Since this is an annotation label, the SUPPORTED_DECOMPRESSION_FORMATS string
                // must be a compile time constant (we can't call a method to get it).
                """
                The archive type of the downloaded file. By default, the archive type is \
                determined from the file extension of the URL. If the file has no \
                extension, you can explicitly specify either \
                """
                    + SUPPORTED_DECOMPRESSION_FORMATS
                    + " here."),
        @Param(
            name = "strip_prefix",
            defaultValue = "''",
            named = true,
            doc =
                """
                A directory prefix to strip from the extracted files. Many archives contain a
                top-level directory that contains all files in the archive. Instead of needing to
                specify this prefix over and over in the <code>build_file</code>, this field can
                be used to strip it from extracted files.

                <p>For compatibility, this parameter may also be used under the deprecated name
                <code>stripPrefix</code>. Only one of <code>strip_prefix</code> or
                <code>strip_components</code> can be used.
                """),
        @Param(
            name = "allow_fail",
            defaultValue = "False",
            named = true,
            doc =
                """
                If set, indicate the error in the return value \
                instead of raising an error for failed downloads.
                """),
        @Param(
            name = "canonical_id",
            defaultValue = "''",
            named = true,
            doc =
                """
                If set, restrict cache hits to those cases where the file was added to the cache \
                with the same canonical id. By default caching uses the checksum
                (<code>sha256</code> or <code>integrity</code>).
                """),
        @Param(
            name = "auth",
            defaultValue = "{}",
            named = true,
            doc = "An optional dict specifying authentication information for some of the URLs."),
        @Param(
            name = "headers",
            defaultValue = "{}",
            named = true,
            doc = "An optional dict specifying http headers for all URLs."),
        @Param(
            name = "integrity",
            defaultValue = "''",
            named = true,
            positional = false,
            doc =
                """
                Expected checksum of the file downloaded, in Subresource Integrity format. \
                This must match the checksum of the file downloaded. It is a security \
                risk to omit the checksum as remote files can change. At best omitting this \
                field will make your build non-hermetic. It is optional to make development \
                easier but should be set before shipping. \
                If provided, the repository cache will first be checked for a file with the \
                given checksum; a download will only be attempted if the file was not found in \
                the cache. After a successful download, the file will be added to the cache. \
                """),
        @Param(
            name = "rename_files",
            defaultValue = "{}",
            named = true,
            positional = false,
            doc =
"""
An optional dict specifying files to rename during the extraction. Archive entries \
with names exactly matching a key will be renamed to the value, prior to \
any directory prefix adjustment. This can be used to extract archives that \
contain non-Unicode filenames, or which have files that would extract to \
the same path on case-insensitive filesystems.
"""),
        @Param(
            name = "stripPrefix",
            documented = false,
            positional = false,
            named = true,
            defaultValue = "''"),
        @Param(
            name = "strip_components",
            positional = false,
            named = true,
            defaultValue = "0",
            doc =
"""
Strip the given number of leading components from file paths on extraction. Only one of
<code>strip_components</code> or <code>strip_prefix</code> can be used.
"""),
      })
  public StructImpl downloadAndExtract(
      Object url,
      Object output,
      String sha256,
      String type,
      String stripPrefix,
      Boolean allowFail,
      String canonicalId,
      Dict<?, ?> authUnchecked, // <String, Dict> expected
      Dict<?, ?> headersUnchecked, // <String, List<String> | String> expected
      String integrity,
      Dict<?, ?> renameFiles, // <String, String> expected
      String oldStripPrefix,
      StarlarkInt stripComponentsI,
      StarlarkThread thread)
      throws RepositoryFunctionException, InterruptedException, EvalException {
    stripPrefix = renamedStripPrefix("download_and_extract", stripPrefix, oldStripPrefix);
    int stripComponents = Starlark.toInt(stripComponentsI, "strip_components");
    validateStripping("download_and_extract", stripPrefix, stripComponents);
    ImmutableMap<URI, Map<String, List<String>>> authHeaders =
        getAuthHeaders(getAuthContents(authUnchecked, "auth"));

    ImmutableMap<String, List<String>> headers = getHeaderContents(headersUnchecked, "headers");

    ImmutableList<URI> urls =
        getUrls(
            url,
            /* ensureNonEmpty= */ !allowFail,
            /* checksumGiven= */ !Strings.isNullOrEmpty(sha256)
                || !Strings.isNullOrEmpty(integrity));
    Optional<Checksum> checksum;
    RepositoryFunctionException checksumValidation = null;
    try {
      checksum = validateChecksum(sha256, integrity, urls);
    } catch (RepositoryFunctionException e) {
      checksum = Optional.empty();
      checksumValidation = e;
    }

    Map<String, String> renameFilesMap =
        Dict.cast(renameFiles, String.class, String.class, "rename_files");

    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newDownloadAndExtractEvent(
            urls,
            output.toString(),
            sha256,
            integrity,
            type,
            stripPrefix,
            renameFilesMap,
            identifyingStringForLogging,
            thread.getCallerLocation());

    StarlarkPath outputPath = getPath(output, thread);
    checkInOutputDirectory("write", outputPath, /* checkLeaf= */ true);
    createDirectory(outputPath.getPath());

    Path downloadedPath;
    Path downloadDirectory = null;
    try {
      // Download to temp directory inside the outputDirectory and delete it after extraction
      downloadDirectory = outputPath.getPath().createTempDirectory("temp");

      Future<Path> pendingDownload =
          downloadManager.startDownload(
              executorService,
              urls,
              headers,
              authHeaders,
              checksum,
              canonicalId,
              Optional.of(type),
              downloadDirectory,
              nonstrictRepoEnv,
              identifyingStringForLogging,
              // The archive is not going to be modified and not accessible to the user, so its safe
              // to hardlink.
              /* mayHardlink= */ true);
      // Ensure that the download is cancelled if the repo rule is restarted as it runs in its own
      // executor.
      PendingDownload pendingTask =
          new PendingDownload(
              /* executable= */ false,
              allowFail,
              outputPath,
              checksum,
              checksumValidation,
              pendingDownload,
              thread.getCallerLocation());
      registerAsyncTask(pendingTask);
      downloadedPath = downloadManager.finalizeDownload(pendingDownload);
    } catch (IOException e) {
      env.getListener().post(w);
      if (allowFail) {
        // Ensure deterministic contents of the repo directory in case it recovers.
        if (downloadDirectory != null) {
          deleteDownloadDirectory(downloadDirectory);
        }
        ImmutableMap<String, Object> struct =
            ImmutableMap.of("success", false, "error", e.toString());
        return StarlarkInfo.create(StructProvider.STRUCT, struct);
      } else {
        throw new RepositoryFunctionException(e, Transience.TRANSIENT);
      }
    }
    if (checksumValidation != null) {
      throw checksumValidation;
    }
    env.getListener().post(w);
    try (SilentCloseable c =
        Profiler.instance().profile("extracting: " + identifyingStringForLogging)) {
      env.getListener()
          .post(
              new ExtractProgress(
                  outputPath.getPath().toString(), "Extracting " + downloadedPath.getBaseName()));
      DecompressorDescriptor.Builder descriptorBuilder =
          DecompressorDescriptor.builder()
              .setContext(identifyingStringForLogging)
              .setArchivePath(downloadedPath)
              .setDestinationPath(outputPath.getPath())
              .setStripComponents(stripComponents)
              .setRenameFiles(renameFilesMap);
      if (!stripPrefix.isEmpty()) {
        descriptorBuilder.setPrefix(stripPrefix);
      }
      DecompressorValue.decompress(
          descriptorBuilder.build(),
          // Type does NOT need to be passed here, as the existing code renames the archive path to
          // include the type extension. The decompression code then uses the file extension to get
          // the proper decompressor.
          /* forceDecompressorType= */ Optional.empty());
      env.getListener().post(new ExtractProgress(outputPath.getPath().toString()));
    }

    StructImpl downloadResult = calculateDownloadResult(checksum, downloadedPath);
    deleteDownloadDirectory(downloadDirectory);
    return downloadResult;
  }

  /**
   * This method wraps the deleteTree method in a retry loop, to solve an issue when trying to
   * recursively clean up temporary directories during dependency downloads when they are stored on
   * filesystems where unlinking a file may not be immediately reflected in a list of its parent
   * directory. Specifically, the symptom of this problem was the entire bazel build aborting
   * because during the cleanup of a dependency download (e.g Rust crate), there was an IOException
   * because the parent directory being removed was "not empty" (yet). Please see
   * https://github.com/bazelbuild/bazel/issues/23687 and
   * https://github.com/bazelbuild/bazel/issues/20013 for further details.
   *
   * <p>The retries also cover Windows, which can keep an executable locked for a moment after its
   * process exited, so deleting it fails with "Permission denied".
   */
  private static void deleteTreeWithRetries(Path directory)
      throws IOException, InterruptedException {
    Instant start = Instant.now();
    Instant deadline = start.plus(Duration.ofSeconds(5));

    for (int attempts = 1; ; attempts++) {
      try {
        if (directory.exists()) {
          directory.deleteTree();
        }
        if (attempts > 1) {
          long elapsedMillis = Duration.between(start, Instant.now()).toMillis();
          logger.atInfo().log(
              "Deleting %s took %d attempts over %dms.",
              directory.getPathString(), attempts, elapsedMillis);
        }
        break;
      } catch (IOException e) {
        if (Instant.now().isAfter(deadline)) {
          throw new IOException(
              "Couldn't delete temporary directory ("
                  + directory.getPathString()
                  + ") after "
                  + attempts
                  + " attempts: "
                  + e.getMessage(),
              e);
        }
        try {
          Thread.sleep(Math.min(100, attempts * 10L));
        } catch (InterruptedException ie) {
          Thread.currentThread().interrupt();
          throw ie;
        }
      }
    }
  }

  private static void deleteDownloadDirectory(Path downloadDirectory)
      throws RepositoryFunctionException, InterruptedException {
    try {
      deleteTreeWithRetries(downloadDirectory);
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  @StarlarkMethod(
      name = "extract",
      doc = "Extract an archive to the repository directory.",
      useStarlarkThread = true,
      parameters = {
        @Param(
            name = "archive",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            named = true,
            doc =
                "path to the archive that will be unpacked,"
                    + " relative to the repository directory."),
        @Param(
            name = "output",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            defaultValue = "''",
            named = true,
            doc =
                "path to the directory where the archive will be unpacked,"
                    + " relative to the repository directory."),
        @Param(
            name = "strip_prefix",
            defaultValue = "''",
            named = true,
            doc =
                """
                a directory prefix to strip from the extracted files. Many archives contain a
                top-level directory that contains all files in the archive. Instead of needing to
                specify this prefix over and over in the <code>build_file</code>, this field can be
                used to strip it from extracted files.

                <p>For compatibility, this parameter may also be used under the deprecated name
                <code>stripPrefix</code>. Only one of <code>strip_prefix</code> or
                <code>strip_components</code> can be set.
                """),
        @Param(
            name = "rename_files",
            defaultValue = "{}",
            named = true,
            positional = false,
            doc =
                "An optional dict specifying files to rename during the extraction. Archive entries"
                    + " with names exactly matching a key will be renamed to the value, prior to"
                    + " any directory prefix adjustment. This can be used to extract archives that"
                    + " contain non-Unicode filenames, or which have files that would extract to"
                    + " the same path on case-insensitive filesystems."),
        @Param(
            name = "watch_archive",
            defaultValue = "'auto'",
            positional = false,
            named = true,
            doc =
                "whether to <a href=\"#watch\">watch</a> the archive file. Can be the string "
                    + "'yes', 'no', or 'auto'. Passing 'yes' is equivalent to immediately invoking "
                    + "the <a href=\"#watch\"><code>watch()</code></a> method; passing 'no' does "
                    + "not attempt to watch the file; passing 'auto' will only attempt to watch "
                    + "the file when it is legal to do so (see <code>watch()</code> docs for more "
                    + "information."),
        @Param(
            name = "stripPrefix",
            documented = false,
            positional = false,
            named = true,
            defaultValue = "''"),
        @Param(
            name = "strip_components",
            positional = false,
            named = true,
            defaultValue = "0",
            doc =
"""
Strip the given number of leading components from file paths on extraction. Only one of
<code>strip_components</code> or <code>strip_prefix</code> can be set.
"""),
        @Param(
            name = "type",
            defaultValue = "''",
            named = true,
            positional = false,
            doc =
                // Since this is an annotation label, the SUPPORTED_DECOMPRESSION_FORMATS string
                // must be a compile time constant (we can't call a method to get it).
                """
                The archive type of the downloaded file. By default, the archive type is \
                determined from the file extension of the URL. If the file has no \
                extension, you can explicitly specify either \
                """
                    + SUPPORTED_DECOMPRESSION_FORMATS
                    + " here."),
      })
  public void extract(
      Object archive,
      Object output,
      String stripPrefix,
      Dict<?, ?> renameFiles, // <String, String> expected
      String watchArchive,
      String oldStripPrefix,
      StarlarkInt stripComponentsI,
      String type,
      StarlarkThread thread)
      throws RepositoryFunctionException, InterruptedException, EvalException {
    stripPrefix = renamedStripPrefix("extract", stripPrefix, oldStripPrefix);
    int stripComponents = Starlark.toInt(stripComponentsI, "strip_components");
    validateStripping("extract", stripPrefix, stripComponents);
    StarlarkPath archivePath = getPath(archive, thread);

    if (!archivePath.exists()) {
      throw new RepositoryFunctionException(
          Starlark.errorf("Archive path '%s' does not exist.", archivePath), Transience.TRANSIENT);
    }
    if (archivePath.isDir()) {
      throw Starlark.errorf("attempting to extract a directory: %s", archivePath);
    }
    maybeWatch(archivePath, ShouldWatch.fromString(watchArchive));

    StarlarkPath outputPath = getPath(output, thread);
    checkInOutputDirectory("write", outputPath, /* checkLeaf= */ true);

    Map<String, String> renameFilesMap =
        Dict.cast(renameFiles, String.class, String.class, "rename_files");

    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newExtractEvent(
            archive.toString(),
            output.toString(),
            stripPrefix,
            renameFilesMap,
            identifyingStringForLogging,
            thread.getCallerLocation());
    env.getListener().post(w);

    env.getListener()
        .post(
            new ExtractProgress(
                outputPath.getPath().toString(), "Extracting " + archivePath.getBasename()));
    DecompressorDescriptor.Builder descriptorBuilder =
        DecompressorDescriptor.builder()
            .setContext(identifyingStringForLogging)
            .setArchivePath(archivePath.getPath())
            .setDestinationPath(outputPath.getPath())
            .setStripComponents(stripComponents)
            .setRenameFiles(renameFilesMap);
    if (!stripPrefix.isEmpty()) {
      descriptorBuilder.setPrefix(stripPrefix);
    }
    DecompressorValue.decompress(
        descriptorBuilder.build(), Optional.ofNullable(type).filter(s -> !s.isBlank()));
    env.getListener().post(new ExtractProgress(outputPath.getPath().toString()));
  }

  /** A progress event that reports about archive extraction. */
  protected static class ExtractProgress implements FetchProgress {
    private final String repositoryPath;
    private final String progress;
    private final boolean isFinished;

    ExtractProgress(String repositoryPath, String progress) {
      this.repositoryPath = repositoryPath;
      this.progress = progress;
      this.isFinished = false;
    }

    ExtractProgress(String repositoryPath) {
      this.repositoryPath = repositoryPath;
      this.progress = "";
      this.isFinished = true;
    }

    @Override
    public String getResourceIdentifier() {
      return repositoryPath;
    }

    @Override
    public String getProgress() {
      return progress;
    }

    @Override
    public boolean isFinished() {
      return isFinished;
    }
  }

  private static String renamedStripPrefix(String method, String stripPrefix, String oldStripPrefix)
      throws EvalException {
    if (oldStripPrefix.isEmpty()) {
      return stripPrefix;
    }
    if (stripPrefix.isEmpty()) {
      return oldStripPrefix;
    }
    throw Starlark.errorf(
        "%s() got multiple values for parameter 'strip_prefix' (via compatibility alias"
            + " 'stripPrefix')",
        method);
  }

  private static void validateStripping(String method, String stripPrefix, int stripComponents)
      throws EvalException {
    if (stripComponents < 0) {
      throw Starlark.errorf(
          "%s() has an invalid argument for 'strip_components': %d. Must be non-negative.",
          method, stripComponents);
    }

    if (!stripPrefix.isEmpty() && stripComponents > 0) {
      throw Starlark.errorf(
          "%s() got multiple strip values. Only one of 'strip_prefix' or 'strip_components' can be"
              + " set",
          method);
    }
  }

  @StarlarkMethod(
      name = "file",
      doc = "Generates a file in the repository directory with the provided content.",
      useStarlarkThread = true,
      parameters = {
        @Param(
            name = "path",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            doc = "Path of the file to create, relative to the repository directory."),
        @Param(
            name = "content",
            named = true,
            defaultValue = "''",
            doc = "The content of the file to create, empty by default."),
        @Param(
            name = "executable",
            named = true,
            defaultValue = "True",
            doc = "Set the executable flag on the created file, true by default."),
        @Param(
            name = "legacy_utf8",
            named = true,
            defaultValue = "False",
            doc =
                """
                No-op. This parameter is deprecated and will be removed in a future version of \
                Bazel.
                """),
      })
  public void createFile(
      Object path, String content, Boolean executable, Boolean legacyUtf8, StarlarkThread thread)
      throws RepositoryFunctionException, EvalException, InterruptedException {
    StarlarkPath p = getPath(path, thread);
    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newFileEvent(
            p.toString(),
            content,
            executable,
            identifyingStringForLogging,
            thread.getCallerLocation());
    env.getListener().post(w);
    try {
      checkInOutputDirectory("write", p);
      makeDirectories(p.getPath());
      p.getPath().delete();
      try (OutputStream stream = p.getPath().getOutputStream()) {
        stream.write(StringUnsafe.getInternalStringBytes(content));
      }
      if (executable) {
        p.getPath().setExecutable(true);
      }
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    } catch (InvalidPathException e) {
      throw new RepositoryFunctionException(
          Starlark.errorf("Could not create %s: %s", p, e.getMessage()), Transience.PERSISTENT);
    }
  }

  @StarlarkMethod(
      name = "copy",
      doc =
          """
          Copies the file or directory at <code>src</code> to <code>dst</code>. \
          <p>A copied file is always writable and its executable bit is determined by \
          <code>executable</code>, not by the source. If <code>src</code> is a symlink, the file \
          it points to is copied. Parent directories of <code>dst</code> are created as needed \
          and an existing file or symlink at <code>dst</code> is replaced, but it is an error if \
          <code>dst</code> is a directory. \
          <p>A directory is copied recursively, as if each file in it were copied individually: \
          symlinks are followed so that the copy doesn't contain any, existing files below \
          <code>dst</code> are overwritten and all other files below <code>dst</code> are kept. \
          It is an error if <code>dst</code> or any directory to be created below it already \
          exists as a file or symlink. <code>src</code> and <code>dst</code> must not overlap. \
          <p>On file systems that support it, a file is copied as a copy-on-write clone that \
          doesn't take up additional disk space. \
          """,
      useStarlarkThread = true,
      parameters = {
        @Param(
            name = "src",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            doc = "The path of the existing file or directory to copy."),
        @Param(
            name = "dst",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            doc = "The path of the copy to create, relative to the repository directory."),
        @Param(
            name = "executable",
            defaultValue = "True",
            positional = false,
            named = true,
            doc =
                """
                Whether to make the copied files executable. To make only some of the files in a \
                directory executable, copy the directory with <code>executable = False</code> \
                and then copy the files that should be executable individually.
                """),
        @Param(
            name = "watch_src",
            defaultValue = "'auto'",
            positional = false,
            named = true,
            doc =
                """
                Whether to <a href="#watch">watch</a> the source file or directory. Can be the \
                string 'yes', 'no', or 'auto'. Passing 'yes' is equivalent to immediately \
                invoking the <a href="#watch"><code>watch()</code></a> method for a file and \
                the <a href="repository_ctx.html#watch_tree"><code>watch_tree()</code></a> \
                method for a directory; passing 'no' does not attempt to watch the source; \
                passing 'auto' will only attempt to watch the source when it is legal to do so \
                (see <code>watch()</code> docs for more information).
                """),
      })
  public void copy(
      Object src, Object dst, Boolean executable, String watchSrc, StarlarkThread thread)
      throws RepositoryFunctionException, EvalException, InterruptedException {
    StarlarkPath srcPath = getPath(src, thread);
    StarlarkPath dstPath = getPath(dst, thread);
    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newCopyEvent(
            srcPath.toString(),
            dstPath.toString(),
            executable,
            identifyingStringForLogging,
            thread.getCallerLocation());
    env.getListener().post(w);
    boolean isDir = srcPath.isDir();
    if (isDir) {
      maybeWatchTree(srcPath.getPath(), ShouldWatch.fromString(watchSrc), ImmutableList.of());
    } else {
      maybeWatch(srcPath, ShouldWatch.fromString(watchSrc));
    }
    try {
      checkInOutputDirectory("write", dstPath);
      makeDirectories(dstPath.getPath());
      if (isDir) {
        createCopyDirectory(dstPath.getPath());
        copyTree(
            srcPath.getPath().resolveSymbolicLinks(),
            dstPath.getPath(),
            dstPath.getPath().resolveSymbolicLinks(),
            executable,
            new HashSet<>());
      } else {
        copyFile(srcPath.getPath(), dstPath.getPath(), executable);
      }
    } catch (IOException e) {
      throw new RepositoryFunctionException(
          new IOException(
              "Could not copy " + srcPath + " to " + dstPath + ": " + e.getMessage(), e),
          Transience.TRANSIENT);
    } catch (InvalidPathException | EvalException e) {
      throw new RepositoryFunctionException(
          Starlark.errorf("Could not copy %s to %s: %s", srcPath, dstPath, e.getMessage()),
          Transience.PERSISTENT);
    }
  }

  private static void copyFile(Path src, Path dst, boolean executable)
      throws IOException, EvalException {
    if (dst.isDirectory(Symlinks.NOFOLLOW)) {
      throw Starlark.errorf("%s is a directory", dst);
    }
    FileSystemUtils.copyFile(src, dst);
    // The copy has to remain modifiable by later steps of the repo rule such as patching. Its
    // permissions don't depend on the source since watching the source only tracks its contents.
    dst.chmod(executable ? 0755 : 0644);
  }

  /** Creates {@code dir} unless it already exists as a directory, never following symlinks. */
  private static void createCopyDirectory(Path dir) throws IOException, EvalException {
    FileStatus stat = dir.statIfFound(Symlinks.NOFOLLOW);
    if (stat == null) {
      dir.createDirectory();
    } else if (stat.isSymbolicLink()) {
      throw Starlark.errorf("%s is a symlink", dir);
    } else if (!stat.isDirectory()) {
      throw Starlark.errorf("%s is not a directory", dir);
    }
  }

  /**
   * Copies the files in the directory {@code src} to the existing directory {@code dst} in the same
   * way as {@link #copyFile} would copy each of them individually, following all symlinks.
   *
   * <p>We don't use {@link FileSystemUtils#copyTreesBelow} as it would copy symlinks as-is, but
   * tree watches only take the resolved content into account (which is the only consistent behavior
   * across Unix and Windows).
   *
   * @param src the directory to copy, with all symlinks resolved
   * @param dstRoot the directory that the top-level source directory is copied to, with all
   *     symlinks resolved
   * @param ancestors the directories that are currently being copied, with all symlinks resolved
   */
  private static void copyTree(
      Path src, Path dst, Path dstRoot, boolean executable, Set<Path> ancestors)
      throws IOException, EvalException {
    if (src.startsWith(dstRoot) || dstRoot.startsWith(src)) {
      // Copying would never terminate as it keeps picking up its own output.
      throw Starlark.errorf("%s and %s overlap", src, dstRoot);
    }
    if (!ancestors.add(src)) {
      throw Starlark.errorf("%s is part of a symlink cycle", src);
    }
    for (Dirent dirent : src.readdir(Symlinks.NOFOLLOW)) {
      Path srcChild = src.getChild(dirent.getName());
      Path dstChild = dst.getChild(dirent.getName());
      Dirent.Type type = dirent.getType();
      if (type == Dirent.Type.SYMLINK) {
        FileStatus stat = srcChild.statIfFound(Symlinks.FOLLOW);
        if (stat == null) {
          throw Starlark.errorf("%s is a dangling symlink", srcChild);
        }
        srcChild = srcChild.resolveSymbolicLinks();
        type = stat.isDirectory() ? Dirent.Type.DIRECTORY : Dirent.Type.FILE;
      }
      if (type == Dirent.Type.DIRECTORY) {
        createCopyDirectory(dstChild);
        copyTree(srcChild, dstChild, dstRoot, executable, ancestors);
      } else {
        copyFile(srcChild, dstChild, executable);
      }
    }
    ancestors.remove(src);
  }

  // Move to a common location like net.starlark.java.eval.Starlark?
  @Nullable
  private static <T> T nullIfNone(Object object, Class<T> type) {
    return object != Starlark.NONE ? type.cast(object) : null;
  }

  @StarlarkMethod(
      name = "getenv",
      doc =
          """
          Returns the value of an environment variable <code>name</code> as a string if exists, \
          or <code>default</code> if it doesn't. \
          <p>When building incrementally, any change to the value of the variable named by \
          <code>name</code> will cause this repository to be re-fetched.
          """,
      parameters = {
        @Param(
            name = "name",
            doc = "Name of desired environment variable.",
            allowedTypes = {@ParamType(type = String.class)}),
        @Param(
            name = "default",
            doc = "Default value to return if <code>name</code> is not found.",
            allowedTypes = {@ParamType(type = String.class), @ParamType(type = NoneType.class)},
            defaultValue = "None")
      },
      allowReturnNones = true)
  @Nullable
  public String getEnvironmentValue(String name, Object defaultValue)
      throws InterruptedException, NeedsSkyframeRestartException {
    try {
      String value = getValueAndRecordInput(new RepoRecordedInput.EnvVar(name));
      return value != null ? value : nullIfNone(defaultValue, String.class);
    } catch (IOException e) {
      throw new IllegalStateException("getting EnvVar never throws IOException", e);
    }
  }

  @StarlarkMethod(
      name = "path",
      doc =
          """
          Returns a path from a string, label, or path. If this context is a \
          <code>repository_ctx</code>, a relative path will resolve relative to the \
          repository directory. If it is a <code>module_ctx</code>, a relative path will \
          resolve relative to a temporary working directory for this module extension. \
          If the path is a label, it will resolve to \
          the path of the corresponding file. Note that remote repositories and module extensions \
          are executed during the analysis phase and thus cannot depends on a target result (the \
          label should point to a non-generated file). If path is a path, it will return \
          that path as is.
          """,
      parameters = {
        @Param(
            name = "path",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            doc =
                "<code>string</code>, <code>Label</code> or <code>path</code> from which to create"
                    + " a path from.")
      },
      useStarlarkThread = true)
  public StarlarkPath getPath(Object path, StarlarkThread thread)
      throws EvalException, InterruptedException {
    return switch (path) {
      case String s -> new StarlarkPath(this, workingDirectory.getRelative(s));
      case Label label -> getPathFromLabel(label, /* materialize= */ true, thread);
      case StarlarkPath starlarkPath -> starlarkPath;
      default ->
          throw Starlark.errorf("expected a string, Label, or path, got %s", Starlark.type(path));
    };
  }

  @StarlarkMethod(
      name = "read",
      doc = "Reads the content of a file on the filesystem.",
      useStarlarkThread = true,
      parameters = {
        @Param(
            name = "path",
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            doc = "Path of the file to read from."),
        @Param(
            name = "watch",
            defaultValue = "'auto'",
            positional = false,
            named = true,
            doc =
                """
                Whether to <a href="#watch">watch</a> the file. Can be the string 'yes', 'no', \
                or 'auto'. Passing 'yes' is equivalent to immediately invoking the \
                <a href="#watch"><code>watch()</code></a> method; passing 'no' does not \
                attempt to watch the file; passing 'auto' will only attempt to watch the \
                file when it is legal to do so (see <code>watch()</code> docs for more \
                information.
                """)
      })
  public String readFile(Object path, String watch, StarlarkThread thread)
      throws RepositoryFunctionException, EvalException, InterruptedException {
    StarlarkPath p =
        path instanceof Label label
            // Only the file itself is read, which doesn't require the rest of its repo.
            ? getPathFromLabel(label, /* materialize= */ false, thread)
            : getPath(path, thread);
    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newReadEvent(
            p.toString(), identifyingStringForLogging, thread.getCallerLocation());
    env.getListener().post(w);
    maybeWatch(p, ShouldWatch.fromString(watch));
    if (p.isDir()) {
      throw Starlark.errorf("attempting to read() a directory: %s", p);
    }
    try {
      return FileSystemUtils.readContent(p.getPath(), ISO_8859_1);
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  /**
   * Converts a regular {@link Path} to a {@link RepoCacheFriendlyPath} based on {@link
   * ShouldWatch}. If the path shouldn't be watched for whatever reason, returns null. If it's
   * illegal to watch the path in the current context, but the user still requested a watch, throws
   * an exception.
   */
  @Nullable
  protected RepoCacheFriendlyPath toRepoCacheFriendlyPath(Path path, ShouldWatch shouldWatch)
      throws EvalException {
    if (shouldWatch == ShouldWatch.NO) {
      return null;
    }
    if (path.startsWith(workingDirectory)) {
      // The path is under the working directory. Don't watch it, as it would cause a dependency
      // cycle.
      if (shouldWatch == ShouldWatch.AUTO) {
        return null;
      }
      throw Starlark.errorf("attempted to watch path under working directory");
    }
    if (path.startsWith(directories.getWorkspace())) {
      // The file is under the workspace root.
      PathFragment relPath = path.relativeTo(directories.getWorkspace());
      return RepoCacheFriendlyPath.createInsideWorkspace(RepositoryName.MAIN, relPath);
    }
    Path outputBaseExternal =
        directories.getOutputBase().getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION);
    if (path.startsWith(outputBaseExternal)) {
      PathFragment relPath = path.relativeTo(outputBaseExternal);
      if (!relPath.isEmpty()) {
        // The file is under a repo root.
        RepositoryName repoName;
        try {
          repoName = RepositoryName.create(relPath.getSegment(0));
        } catch (LabelSyntaxException e) {
          throw Starlark.errorf(
              "attempted to watch path under external repository directory: %s", e.getMessage());
        }
        PathFragment repoRelPath =
            relPath.relativeTo(PathFragment.createAlreadyNormalized(repoName.getName()));
        return RepoCacheFriendlyPath.createInsideWorkspace(repoName, repoRelPath);
      }
    }
    // The file is just under a random absolute path.
    if (!allowWatchingPathsOutsideWorkspace) {
      if (shouldWatch == ShouldWatch.AUTO) {
        return null;
      }
      throw Starlark.errorf(
          "attempted to watch path outside workspace, but it's prohibited in the current context");
    }
    return RepoCacheFriendlyPath.createOutsideWorkspace(path.asFragment());
  }

  /** Whether to watch a path. See {@link #readFile} for semantics */
  protected enum ShouldWatch {
    YES,
    NO,
    AUTO;

    static ShouldWatch fromString(String s) throws EvalException {
      return switch (s) {
        case "yes" -> YES;
        case "no" -> NO;
        case "auto" -> AUTO;
        default ->
            throw Starlark.errorf(
                "bad value for 'watch' parameter; want 'yes', 'no', or 'auto', got %s", s);
      };
    }
  }

  protected void maybeWatch(StarlarkPath starlarkPath, ShouldWatch shouldWatch)
      throws EvalException, RepositoryFunctionException, InterruptedException {
    RepoCacheFriendlyPath repoCacheFriendlyPath =
        toRepoCacheFriendlyPath(starlarkPath.getPath(), shouldWatch);
    if (repoCacheFriendlyPath == null) {
      return;
    }
    try {
      getValueAndRecordInput(new RepoRecordedInput.File(repoCacheFriendlyPath));
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  /**
   * Records a watch on a directory's non-recursive contents.
   *
   * <p>Callers must have checked recently that the given path points to a directory.
   */
  protected void maybeWatchDirents(Path path, ShouldWatch shouldWatch)
      throws EvalException, RepositoryFunctionException, InterruptedException {
    RepoCacheFriendlyPath repoCacheFriendlyPath = toRepoCacheFriendlyPath(path, shouldWatch);
    if (repoCacheFriendlyPath == null) {
      return;
    }
    try {
      // Dirents can only be recorded for directories, so we have to additionally track the type of
      // the file. When checking for invalidation, the type is verified first and if it doesn't
      // match, the directory entries are never requested.
      getValueAndRecordInput(new RepoRecordedInput.File(repoCacheFriendlyPath));
      getValueAndRecordInput(new RepoRecordedInput.Dirents(repoCacheFriendlyPath));
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  /**
   * Records a watch on a directory's recursive contents.
   *
   * <p>Callers must have checked recently that the given path points to a directory.
   */
  protected void maybeWatchTree(Path path, ShouldWatch shouldWatch, ImmutableList<String> excludes)
      throws EvalException, RepositoryFunctionException, InterruptedException {
    RepoCacheFriendlyPath repoCacheFriendlyPath = toRepoCacheFriendlyPath(path, shouldWatch);
    if (repoCacheFriendlyPath == null) {
      return;
    }
    try {
      // Requesting a DirTree for a path that is no longer a directory fails the build rather than
      // invalidating the repo, so the type is recorded first and checked before the DirTree.
      getValueAndRecordInput(new RepoRecordedInput.File(repoCacheFriendlyPath));
      getValueAndRecordInput(new RepoRecordedInput.DirTree(repoCacheFriendlyPath, excludes));
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  @StarlarkMethod(
      name = "watch",
      doc =
          """
          Tells Bazel to watch for changes to the given paths, whether or not they exist, or \
          whether they are files or directories. A change to any watched path will \
          invalidate this repository or module extension, and cause it to be refetched or \
          re-evaluated next time.<p>"Changes" include changes to the contents of the file \
          (if the path is a file); if the path was a file but is now a directory, or vice \
          versa; and if the path starts or stops existing. Notably, this does <em>not</em> \
          include changes to any files under the directory if the path is a directory. For \
          that, use <a href="path.html#readdir"><code>path.readdir()</code></a> \
          instead.<p>Note that attempting to watch paths inside the repo currently being \
          fetched, or inside the working directory of the current module extension, will \
          result in an error. A module extension attempting to watch a path outside the \
          current Bazel workspace will also result in an error.
          """,
      extraPositionals =
          @Param(
              name = "paths",
              doc =
                  "The paths to watch, each a <code>string</code>, <code>Label</code>, or"
                      + " <code>path</code>."),
      useStarlarkThread = true)
  public void watchForStarlark(Tuple paths, StarlarkThread thread)
      throws RepositoryFunctionException, EvalException, InterruptedException {
    if (paths.isEmpty()) {
      return;
    }
    if (paths.size() == 1) {
      maybeWatch(getPath(paths.get(0), thread), ShouldWatch.YES);
      return;
    }
    var inputs = LinkedHashMap.<RepoRecordedInput.File, SkyKey>newLinkedHashMap(paths.size());
    for (Object path : paths) {
      var input =
          new RepoRecordedInput.File(
              toRepoCacheFriendlyPath(getPath(path, thread).getPath(), ShouldWatch.YES));
      inputs.computeIfAbsent(input, file -> file.getSkyKey(directories));
    }
    var results = env.getValuesAndExceptions(inputs.values());
    try {
      for (var entry : inputs.entrySet()) {
        var input = entry.getKey();
        var key = entry.getValue();
        recordInput(input, input.toMarkerValue(key, results.get(key)));
      }
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  // Create parent directories for the given path
  protected static void makeDirectories(Path path) throws IOException {
    Path parent = path.getParentDirectory();
    if (parent != null) {
      parent.createDirectoryAndParents();
    }
  }

  @StarlarkMethod(
      name = "report_progress",
      doc = "Updates the progress status for the fetching of this repository or module extension.",
      parameters = {
        @Param(
            name = "status",
            defaultValue = "''",
            allowedTypes = {@ParamType(type = String.class)},
            doc = "<code>string</code> describing the current status of the fetch progress.")
      })
  public void reportProgress(String status) {
    env.getListener()
        .post(
            new FetchProgress() {
              @Override
              public String getResourceIdentifier() {
                return identifyingStringForLogging;
              }

              @Override
              public String getProgress() {
                return status;
              }

              @Override
              public boolean isFinished() {
                return false;
              }
            });
  }

  @StarlarkMethod(
      name = "os",
      structField = true,
      doc = "A struct to access information from the system.")
  public StarlarkOS getOs() {
    // Historically this event reported the location of the ctx.os expression, but that's no longer
    // available in the interpreter API. Now we just use a dummy location, and the user must
    // manually inspect the code where this context object is used if they wish to find the
    // offending ctx.os expression.
    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newOsEvent(identifyingStringForLogging, Location.BUILTIN);
    env.getListener().post(w);
    return osObject;
  }

  protected static void createDirectory(Path directory) throws RepositoryFunctionException {
    try {
      if (!directory.exists()) {
        makeDirectories(directory);
        directory.createDirectory();
      }
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    } catch (InvalidPathException e) {
      throw new RepositoryFunctionException(
          Starlark.errorf("Could not create %s: %s", directory, e.getMessage()),
          Transience.PERSISTENT);
    }
  }

  /** Whether this context supports remote execution. */
  public abstract boolean isRemotable();

  private boolean canExecuteRemote() {
    boolean featureEnabled =
        starlarkSemantics.getBool(BuildLanguageOptions.EXPERIMENTAL_REPO_REMOTE_EXEC);
    boolean remoteExecEnabled = remoteExecutor != null;
    return featureEnabled && isRemotable() && remoteExecEnabled;
  }

  protected abstract ImmutableMap<String, String> getRemoteExecProperties() throws EvalException;

  private Map.Entry<PathFragment, Path> getRemotePathFromLabel(Label label, StarlarkThread thread)
      throws EvalException, InterruptedException {
    Path localPath = getPathFromLabel(label, /* materialize= */ true, thread).getPath();
    PathFragment remotePath =
        label.getPackageIdentifier().getSourceRoot().getRelative(label.getName());
    return Maps.immutableEntry(remotePath, localPath);
  }

  private StarlarkExecutionResult executeRemote(
      Sequence<?> argumentsUnchecked, // <String> or <Label> expected
      int timeout,
      Map<String, String> environment,
      boolean quiet,
      String workingDirectory,
      StarlarkThread thread)
      throws EvalException, InterruptedException {
    checkState(canExecuteRemote());

    ImmutableSortedMap.Builder<PathFragment, Path> inputsBuilder =
        ImmutableSortedMap.naturalOrder();
    ImmutableList.Builder<String> argumentsBuilder = ImmutableList.builder();
    for (Object argumentUnchecked : argumentsUnchecked) {
      if (argumentUnchecked instanceof Label label) {
        Map.Entry<PathFragment, Path> remotePath = getRemotePathFromLabel(label, thread);
        argumentsBuilder.add(remotePath.getKey().toString());
        inputsBuilder.put(remotePath);
      } else {
        argumentsBuilder.add(argumentUnchecked.toString());
      }
    }

    ImmutableList<String> arguments = argumentsBuilder.build();

    try (SilentCloseable c =
        Profiler.instance()
            .profile(
                ProfilerTask.STARLARK_REPOSITORY_FN, () -> profileArgsDesc("remote", arguments))) {
      ExecutionResult result =
          remoteExecutor.execute(
              arguments,
              inputsBuilder.buildOrThrow(),
              getRemoteExecProperties(),
              ImmutableMap.copyOf(environment),
              workingDirectory,
              Duration.ofSeconds(timeout));

      String stdout = new String(result.stdout(), ISO_8859_1);
      String stderr = new String(result.stderr(), ISO_8859_1);

      if (!quiet) {
        OutErr outErr = OutErr.SYSTEM_OUT_ERR;
        outErr.printOut(stdout);
        outErr.printErr(stderr);
      }

      return new StarlarkExecutionResult(result.exitCode(), stdout, stderr);
    } catch (IOException e) {
      throw Starlark.errorf("remote_execute failed: %s", e.getMessage());
    }
  }

  private void validateExecuteArguments(Sequence<?> arguments) throws EvalException {
    boolean isRemotable = isRemotable();
    for (int i = 0; i < arguments.size(); i++) {
      Object arg = arguments.get(i);
      if (isRemotable) {
        if (!(arg instanceof String || arg instanceof Label)) {
          throw Starlark.errorf("Argument %d of execute is neither a label nor a string.", i);
        }
      } else {
        if (!(arg instanceof String || arg instanceof Label || arg instanceof StarlarkPath)) {
          throw Starlark.errorf("Argument %d of execute is neither a path, label, nor string.", i);
        }
      }
    }
  }

  /** Returns the command line arguments as a string for display in the profiler. */
  private static String profileArgsDesc(String method, List<String> args) {
    StringBuilder b = new StringBuilder();
    b.append(method).append(":");

    final String sep = " ";
    for (String arg : args) {
      int appendLen = sep.length() + arg.length();
      int remainingLen = MAX_PROFILE_ARGS_LEN - b.length();

      if (appendLen <= remainingLen) {
        b.append(sep);
        b.append(arg);
      } else {
        String shortenedArg = (sep + arg).substring(0, remainingLen);
        b.append(shortenedArg);
        b.append("...");
        break;
      }
    }

    return b.toString();
  }

  @StarlarkMethod(
      name = "execute",
      doc =
          """
          Executes the command given by the list of arguments. The execution time of the command \
          is limited by <code>timeout</code> (in seconds, default 600 seconds). This method \
          returns an <code>exec_result</code> structure containing the output of the \
          command. The <code>environment</code> map can be used to override some \
          environment variables to be passed to the process.
          """,
      useStarlarkThread = true,
      parameters = {
        @Param(
            name = "arguments",
            doc =
                """
                List of arguments, the first element should be the path to the program to \
                execute.
                """),
        @Param(
            name = "timeout",
            named = true,
            defaultValue = "600",
            doc = "Maximum duration of the command in seconds (default is 600 seconds)."),
        @Param(
            name = "environment",
            defaultValue = "{}",
            named = true,
            doc =
                """
                Force some environment variables to be set to be passed to the process. The value \
                can be <code>None</code> to remove the environment variable.
                """),
        @Param(
            name = "quiet",
            defaultValue = "True",
            named = true,
            doc = "If stdout and stderr should be printed to the terminal."),
        @Param(
            name = "working_directory",
            defaultValue = "\"\"",
            named = true,
            doc =
                """
                Working directory for command execution.
                Can be relative to the repository root or absolute.
                The default is the repository root.
                """),
      })
  public StarlarkExecutionResult execute(
      Sequence<?> arguments, // <String> or <StarlarkPath> or <Label> expected
      StarlarkInt timeoutI,
      Dict<?, ?> uncheckedEnvironment, // <String, Object> expected
      boolean quiet,
      String overrideWorkingDirectory,
      StarlarkThread thread)
      throws EvalException, RepositoryFunctionException, InterruptedException {
    validateExecuteArguments(arguments);
    int timeout = Starlark.toInt(timeoutI, "timeout");

    Map<String, Object> forceRepoEnvVariablesRaw =
        Dict.cast(uncheckedEnvironment, String.class, Object.class, "environment");
    Map<String, String> forceRepoEnvVariables = new LinkedHashMap<>();
    Set<String> removeRepoEnvVariables = new LinkedHashSet<>();
    for (Map.Entry<String, Object> entry : forceRepoEnvVariablesRaw.entrySet()) {
      String key = entry.getKey();
      Object value = entry.getValue();
      if (value == Starlark.NONE) {
        removeRepoEnvVariables.add(key);
      } else if (value instanceof String s) {
        forceRepoEnvVariables.put(key, s);
      } else {
        throw Starlark.errorf("environment values must be strings or None, got %s", value);
      }
    }

    if (canExecuteRemote()) {
      // Remote execution only sees the explicitly set environment variables, so removing env vars
      // isn't necessary.
      return executeRemote(
          arguments, timeout, forceRepoEnvVariables, quiet, overrideWorkingDirectory, thread);
    }

    // Execute on the local/host machine

    List<String> args = new ArrayList<>(arguments.size());
    for (Object arg : arguments) {
      if (arg instanceof Label label) {
        args.add(getPathFromLabel(label, /* materialize= */ true, thread).toString());
      } else {
        // String or StarlarkPath expected
        args.add(arg.toString());
      }
    }

    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newExecuteEvent(
            args,
            timeout,
            Maps.filterKeys(repoEnv, k -> !removeRepoEnvVariables.contains(k)),
            forceRepoEnvVariables,
            workingDirectory.getPathString(),
            quiet,
            identifyingStringForLogging,
            thread.getCallerLocation());
    env.getListener().post(w);
    createDirectory(workingDirectory);

    long timeoutMillis = Math.round(timeout * 1000L * timeoutScaling);
    if (processWrapper != null) {
      args =
          processWrapper
              .commandLineBuilder(args)
              .setTimeout(Duration.ofMillis(timeoutMillis))
              .build();
    }

    Path workingDirectoryPath;
    if (overrideWorkingDirectory != null && !overrideWorkingDirectory.isEmpty()) {
      workingDirectoryPath = getPath(overrideWorkingDirectory, thread).getPath();
    } else {
      workingDirectoryPath = workingDirectory;
    }
    createDirectory(workingDirectoryPath);

    final List<String> fargs = args;
    try (SilentCloseable c =
        Profiler.instance()
            .profile(ProfilerTask.STARLARK_REPOSITORY_FN, () -> profileArgsDesc("local", fargs))) {
      return StarlarkExecutionResult.builder(osObject.getEnvironmentVariables())
          .addArguments(args)
          .setDirectory(workingDirectoryPath.getPathFile())
          .addEnvironmentVariables(forceRepoEnvVariables)
          .removeEnvironmentVariables(removeRepoEnvVariables)
          .setTimeout(timeoutMillis)
          .setQuiet(quiet)
          .execute();
    }
  }

  @StarlarkMethod(
      name = "load_wasm",
      doc =
          """
          Load a WebAssembly module from a file on the filesystem.

          <p>This method returns a <code>wasm_module</code>, which can be passed to
          <a href="#execute_wasm"><code>execute_wasm</code></a> for execution.
          """,
      useStarlarkThread = true,
      enableOnlyWithFlag = BuildLanguageOptions.EXPERIMENTAL_REPOSITORY_CTX_EXECUTE_WASM,
      parameters = {
        @Param(
            name = "path",
            positional = true,
            named = true,
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class)
            },
            doc = "Path of the WebAssembly module to load."),
        @Param(
            name = "compile",
            defaultValue = "True",
            positional = false,
            named = true,
            enableOnlyWithFlag = BuildLanguageOptions.EXPERIMENTAL_REPOSITORY_CTX_WASM_COMPILATION,
            doc =
                """
                Whether to compile the WebAssembly module, which improves runtime performance
                but takes longer than loading without compilation.
                """),
        @Param(
            name = "allocate_fn",
            defaultValue = "'allocate'",
            positional = false,
            named = true,
            doc =
                """
                Name of an exported function that allocates memory in the module's address space.

                <p>The function signature must be <code>(size: u32, align: u32) -&gt; *u8</code>,
                where <code>size</code> is the size of the allocation and <code>align</code>
                is its alignment hint. The returned value must be a valid pointer within the
                module's address space, or <code>NULL</code> (<code>0x00000000</code>) to signal
                an allocation failure.

                <p>The allocation function is allowed to create an allocation that exceeds
                the requested size. The alignment hint may be ignored, and Bazel does not
                require that the returned pointer have any particular alignment.
                """),
        @Param(
            name = "watch",
            defaultValue = "'auto'",
            positional = false,
            named = true,
            doc =
                """
                Whether to <a href="#watch">watch</a> the file. Can be the string 'yes', 'no',
                or 'auto'. Passing 'yes' is equivalent to immediately invoking the
                <a href="#watch"><code>watch()</code></a> method; passing 'no' does not
                attempt to watch the file; passing 'auto' will only attempt to watch the
                file when it is legal to do so (see <code>watch()</code> docs for more
                information.
                """)
      })
  public StarlarkWasmModule loadWasm(
      Object path, boolean compile, String allocateFn, String watch, StarlarkThread thread)
      throws EvalException, RepositoryFunctionException, InterruptedException {
    StarlarkPath p = getPath(path, thread);

    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newLoadWasmEvent(
            p.toString(),
            compile,
            allocateFn,
            identifyingStringForLogging,
            thread.getCallerLocation());
    env.getListener().post(w);
    maybeWatch(p, ShouldWatch.fromString(watch));
    try {
      byte[] moduleContent = FileSystemUtils.readContent(p.getPath());
      return new StarlarkWasmModule(p, path, moduleContent, compile, allocateFn);
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  @StarlarkMethod(
      name = "execute_wasm",
      doc =
"""
          Instantiate a WebAssembly module and execute the specified function,
          passing in the given input buffer.

          <p>The function to execute must have the following signature:
<pre><code>
func(
  input_ptr: *u8,
  input_len: u32,
  output_ptr_ptr: **u8,
  output_ptr_len: *u32,
) -&gt; u32
</code></pre>

          <p>Additionally there must be an allocation function defined, named
          <code>allocate</code> by default. See <a href="#load_wasm"><code>load_wasm</code></a>
          for details on the allocation function's type signature and semantics.

          <p>The execution time is limited by <code>timeout</code> (in seconds,
          default 600 seconds). The memory use is limited by <code>memory_limit</code>
          (in bytes, default 64 MiB).

          <p>This method returns a <code>wasm_exec_result</code> structure containing
          the function's return code (in field <code>return_code</code>) and output
          buffer (in field <code>output</code>). If execution failed before the function
          returned then the return code will be negative and the <code>error_message</code>
          field will be set.
""",
      useStarlarkThread = true,
      enableOnlyWithFlag = BuildLanguageOptions.EXPERIMENTAL_REPOSITORY_CTX_EXECUTE_WASM,
      parameters = {
        @Param(
            name = "module",
            positional = true,
            named = true,
            allowedTypes = {
              @ParamType(type = String.class),
              @ParamType(type = Label.class),
              @ParamType(type = StarlarkPath.class),
              @ParamType(type = StarlarkWasmModule.class)
            },
            doc =
                """
                Path of the WebAssembly module to execute, or a <code>wasm_module</code>
                loaded by <a href="#load_wasm"><code>load_wasm</code></a>.
                """),
        @Param(
            name = "function",
            positional = true,
            named = true,
            doc = "The name of the function to execute"),
        @Param(
            name = "input",
            positional = false,
            named = true,
            doc = "The content of the input buffer."),
        @Param(
            name = "timeout",
            defaultValue = "600",
            positional = false,
            named = true,
            doc = "Execution timeout in seconds (default is 600 seconds)."),
        @Param(
            name = "memory_limit",
            defaultValue = "67108864", // 64 MiB
            positional = false,
            named = true,
            doc = "Memory limit in bytes (default is 64 MiB"),
        @Param(
            name = "watch",
            defaultValue = "'auto'",
            positional = false,
            named = true,
            doc =
                """
                Whether to <a href="#watch">watch</a> the file. Can be the string 'yes', 'no', \
                or 'auto'. Passing 'yes' is equivalent to immediately invoking the \
                <a href="#watch"><code>watch()</code></a> method; passing 'no' does not \
                attempt to watch the file; passing 'auto' will only attempt to watch the \
                file when it is legal to do so (see <code>watch()</code> docs for more \
                information.
                """)
      })
  public StarlarkWasmExecutionResult executeWasm(
      Object pathOrModule,
      String function,
      String input,
      StarlarkInt timeoutI,
      StarlarkInt memLimitI,
      String watch,
      StarlarkThread thread)
      throws EvalException, RepositoryFunctionException, InterruptedException {
    StarlarkPath path = null;
    StarlarkWasmModule wasmModule = null;
    switch (pathOrModule) {
      case StarlarkWasmModule m -> {
        wasmModule = m;
        path = m.getPath();
      }
      default -> path = getPath(pathOrModule, thread);
    }
    ;

    byte[] inputBytes = StringUnsafe.getInternalStringBytes(input);
    int timeoutSeconds = timeoutI.toInt("timeout");
    long memLimit = memLimitI.toLong("memory_limit");

    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newExecuteWasmEvent(
            path.toString(),
            function,
            inputBytes,
            timeoutSeconds,
            memLimit,
            identifyingStringForLogging,
            thread.getCallerLocation());
    env.getListener().post(w);

    long timeoutMillis = Math.round(timeoutSeconds * 1000L * timeoutScaling);
    Duration timeout = Duration.ofMillis(timeoutMillis);

    try {
      if (wasmModule == null) {
        maybeWatch(path, ShouldWatch.fromString(watch));
        byte[] moduleContent = FileSystemUtils.readContent(path.getPath());
        boolean compile =
            starlarkSemantics.getBool(
                BuildLanguageOptions.EXPERIMENTAL_REPOSITORY_CTX_WASM_COMPILATION);
        wasmModule = new StarlarkWasmModule(path, pathOrModule, moduleContent, compile, "allocate");
      }
      return wasmModule.execute(function, inputBytes, timeout, memLimit);
    } catch (IOException e) {
      throw new RepositoryFunctionException(e, Transience.TRANSIENT);
    }
  }

  @StarlarkMethod(
      name = "which",
      doc =
          """
          Returns the <code>path</code> of the corresponding program or <code>None</code> \
          if there is no such program in the path.
          """,
      allowReturnNones = true,
      useStarlarkThread = true,
      parameters = {
        @Param(name = "program", named = false, doc = "Program to find in the path."),
      })
  @Nullable
  public StarlarkPath which(String program, StarlarkThread thread) throws EvalException {
    WorkspaceRuleEvent w =
        WorkspaceRuleEvent.newWhichEvent(
            program, identifyingStringForLogging, thread.getCallerLocation());
    env.getListener().post(w);
    if (program.contains("/") || program.contains("\\")) {
      throw Starlark.errorf(
          "Program argument of which() may not contain a / or a \\ ('%s' given)", program);
    }
    if (program.length() == 0) {
      throw Starlark.errorf("Program argument of which() may not be empty");
    }
    try {
      StarlarkPath commandPath = findCommandOnPath(program);
      if (commandPath != null) {
        return commandPath;
      }

      if (!program.endsWith(OsUtils.executableExtension())) {
        program += OsUtils.executableExtension();
        return findCommandOnPath(program);
      }
    } catch (IOException e) {
      // IOException when checking executable file means we cannot read the file data so
      // we cannot execute it, swallow the exception.
    }
    return null;
  }

  @Nullable
  private StarlarkPath findCommandOnPath(String program) throws IOException {
    String pathEnvVariable = repoEnv.get("PATH");
    if (pathEnvVariable == null) {
      return null;
    }
    for (String p : Splitter.on(File.pathSeparator).split(pathEnvVariable)) {
      PathFragment fragment = PathFragment.create(p);
      if (fragment.isAbsolute()) {
        // We ignore relative path as they don't mean much here (relative to where? the workspace
        // root?).
        Path path = workingDirectory.getFileSystem().getPath(fragment).getChild(program.trim());
        if (path.exists() && path.isFile(Symlinks.FOLLOW) && path.isExecutable()) {
          return new StarlarkPath(this, path);
        }
      }
    }
    return null;
  }

  /**
   * Records that the fetch referred to the given repo by Label, so that the repo is fetched before
   * the recording one is considered up to date.
   */
  protected void recordRepoDependency(RepositoryName repo)
      throws EvalException, InterruptedException {}

  /**
   * Resolves the label into a file path.
   *
   * @param materialize whether the repo containing the file has to be available on the native file
   *     system
   */
  protected StarlarkPath getPathFromLabel(Label label, boolean materialize, StarlarkThread thread)
      throws EvalException, InterruptedException {
    RootedPath rootedPath = RepositoryUtils.getRootedPathFromLabel(label, env);
    if (rootedPath == null) {
      throw new NeedsSkyframeRestartException();
    }
    recordRepoDependency(label.getRepository());
    if (materialize
        && !label.getRepository().isMain()
        && directories.getOutputBase().getFileSystem()
            instanceof LazyMaterializer lazyMaterializer) {
      Path workspace = directories.getWorkspace();
      String requester =
          "%s at %s"
              .formatted(
                  identifyingStringForLogging,
                  shortenLocation(
                      thread.getCallerLocation(),
                      workspace != null ? workspace.asFragment() : null,
                      directories.getOutputBase().asFragment()));
      try {
        lazyMaterializer.ensureMaterialized(label.getRepository(), requester);
      } catch (IOException e) {
        throw Starlark.errorf(
            "Failed to materialize remote repo %s: %s", label.getRepository(), e.getMessage());
      }
    }
    return new StarlarkPath(this, rootedPath.asPath());
  }

  /**
   * Formats the given location like the UI does, but with the file relative to the workspace or,
   * failing that, the output base. This keeps it short enough for the progress bar even for files
   * in external repos.
   */
  static String shortenLocation(
      Location location, @Nullable PathFragment workspace, PathFragment outputBase) {
    PathFragment file = PathFragment.create(location.file());
    if (workspace != null && file.startsWith(workspace)) {
      file = file.relativeTo(workspace);
    } else if (file.startsWith(outputBase)) {
      file = file.relativeTo(outputBase);
    }
    return Location.fromFileLineColumn(file.getPathString(), location.line(), location.column())
        .toString();
  }
}
