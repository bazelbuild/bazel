// Copyright 2020 The Bazel Authors. All rights reserved.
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

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat.JSON;
import static com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat.PROTO;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroup;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroupFactory;
import com.google.devtools.build.lib.shell.JavaSubprocessFactory;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProtocol.Input;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.build.lib.worker.WorkerTestUtils.FakeSubprocess;
import com.google.devtools.build.lib.worker.WorkerTestUtils.TestWorker;
import com.google.devtools.common.options.Options;
import com.google.protobuf.ByteString;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.After;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link SingleplexWorker}. */
@RunWith(JUnit4.class)
public final class WorkerTest {
  final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);

  private TestWorker workerForCleanup = null;
  private final WorkerOptions options = Options.getDefaults(WorkerOptions.class);

  @After
  public void destroyWorker() throws IOException {
    if (workerForCleanup != null) {
      workerForCleanup.destroy();
      workerForCleanup = null;
    }
  }

  private static byte[] serializeResponseToProtoBytes(WorkResponse response) throws IOException {
    ByteArrayOutputStream baos = new ByteArrayOutputStream();
    response.writeDelimitedTo(baos);
    return baos.toByteArray();
  }

  private TestWorker createTestWorker(byte[] outputStreamBytes, WorkerProtocolFormat protocolFormat)
      throws IOException, InterruptedException, UserExecException {
    Preconditions.checkState(
        workerForCleanup == null, "createTestWorker can only be called once per test");

    WorkerKey key = WorkerTestUtils.createWorkerKey(protocolFormat, fs);

    FakeSubprocess fakeSubprocess = new FakeSubprocess(outputStreamBytes);

    Path workerBaseDir = fs.getPath("/outputbase/bazel-workers");
    int workerId = 1;
    Path logFile = workerBaseDir.getRelative("test-log-file.log");

    TestWorker worker =
        new TestWorker(key, workerId, key.getExecRoot(), logFile, fakeSubprocess, options);

    SandboxInputs sandboxInputs = null;
    SandboxOutputs sandboxOutputs = null;
    worker.prepareExecution(
        sandboxInputs, sandboxOutputs, key.getWorkerFilesWithDigests().keySet(), ImmutableMap.of());

    workerForCleanup = worker;

    return worker;
  }

  @Test
  public void testPutRequest_success() throws IOException, InterruptedException, UserExecException {
    WorkRequest request = WorkRequest.getDefaultInstance();

    TestWorker testWorker = createTestWorker(new byte[0], PROTO);
    testWorker.putRequest(request);

    OutputStream stdout = testWorker.getFakeSubprocess().getOutputStream();
    WorkRequest requestFromStdout =
        WorkRequest.parseDelimitedFrom(new ByteArrayInputStream(stdout.toString().getBytes(UTF_8)));

    assertThat(requestFromStdout).isEqualTo(request);
  }

  @Test
  public void testGetResponse_success()
      throws IOException, InterruptedException, UserExecException {
    WorkResponse response = WorkResponse.getDefaultInstance();

    TestWorker testWorker = createTestWorker(serializeResponseToProtoBytes(response), PROTO);
    WorkResponse readResponse = testWorker.getResponse(0);

    assertThat(readResponse).isEqualTo(response);
  }

  @Test
  public void testPutRequest_json_success()
      throws IOException, InterruptedException, UserExecException {
    TestWorker testWorker = createTestWorker(new byte[0], JSON);
    testWorker.putRequest(WorkRequest.getDefaultInstance());

    OutputStream stdout = testWorker.getFakeSubprocess().getOutputStream();
    assertThat(stdout.toString()).isEqualTo("{}\n");
  }

  @Test
  public void testGetResponse_json_success()
      throws IOException, InterruptedException, UserExecException {
    TestWorker testWorker = createTestWorker("{}\n".getBytes(UTF_8), JSON);
    WorkResponse readResponse = testWorker.getResponse(0);
    WorkResponse response = WorkResponse.getDefaultInstance();

    assertThat(readResponse).isEqualTo(response);
  }

  @Test
  public void testJsonWorkerProtocol_eof() throws Exception {
    ByteArrayInputStream emptyStream = new ByteArrayInputStream(new byte[0]);
    JsonWorkerProtocol protocol = new JsonWorkerProtocol(new ByteArrayOutputStream(), emptyStream);
    assertThat(protocol.getResponse()).isNull();
  }

  @Test
  public void testJsonWorkerProtocol_eofAfterResponse() throws Exception {
    ByteArrayInputStream stream = new ByteArrayInputStream("{}\n".getBytes(UTF_8));
    JsonWorkerProtocol protocol = new JsonWorkerProtocol(new ByteArrayOutputStream(), stream);
    assertThat(protocol.getResponse()).isEqualTo(WorkResponse.getDefaultInstance());
    assertThat(protocol.getResponse()).isNull();
  }

  @Test
  public void testPutRequest_json_populatedFields_success()
      throws IOException, InterruptedException, UserExecException {
    WorkRequest request =
        WorkRequest.newBuilder()
            .addArguments("testRequest")
            .addInputs(
                Input.newBuilder()
                    .setPath("testPath")
                    .setDigest(ByteString.copyFromUtf8("testDigest"))
                    .build())
            .setRequestId(1)
            .setVerbosity(11)
            .build();

    TestWorker testWorker = createTestWorker(new byte[0], JSON);
    testWorker.putRequest(request);

    OutputStream stdout = testWorker.getFakeSubprocess().getOutputStream();
    String requestJsonString =
        "{\"arguments\":[\"testRequest\"],\"inputs\":[{\"path\":\"testPath\",\"digest\":\"dGVzdERpZ2VzdA==\"}],\"requestId\":1,\"verbosity\":11}\n";
    assertThat(stdout.toString()).isEqualTo(requestJsonString);
  }

  @Test
  public void testGetResponse_json_populatedFields_success()
      throws IOException, InterruptedException, UserExecException {
    TestWorker testWorker =
        createTestWorker(
            "{\"exitCode\":1,\"output\":\"test output\",\"requestId\":1}".getBytes(UTF_8), JSON);
    WorkResponse readResponse = testWorker.getResponse(1);
    WorkResponse response =
        WorkResponse.newBuilder().setExitCode(1).setOutput("test output").setRequestId(1).build();

    assertThat(readResponse).isEqualTo(response);
  }

  @Test
  public void testPutRequest_destroyedWorker_throws() throws Exception {
    TestWorker testWorker = createTestWorker(new byte[0], PROTO);
    testWorker.destroy();
    assertThrows(IOException.class, () -> testWorker.putRequest(WorkRequest.getDefaultInstance()));
  }

  @Test
  public void testGetResponse_destroyedWorker_throws() throws Exception {
    TestWorker testWorker = createTestWorker(new byte[0], PROTO);
    testWorker.destroy();
    assertThrows(IOException.class, () -> testWorker.getResponse(0));
  }

  private void verifyGetResponseFailure(String responseString, String expectedError)
      throws IOException, InterruptedException, UserExecException {
    TestWorker testWorker = createTestWorker((responseString + "\n").getBytes(UTF_8), JSON);
    IOException ex = assertThrows(IOException.class, () -> testWorker.getResponse(0));
    assertThat(ex).hasMessageThat().contains(expectedError);
  }

  @Test
  public void testGetResponse_badJson_throws()
      throws IOException, InterruptedException, UserExecException {
    verifyGetResponseFailure(
        "{ \"output\": \"I'm missing a bracket\"", "Could not parse json work request correctly");
  }

  @Test
  public void testGetResponse_json_multipleExitCode_fails()
      throws IOException, InterruptedException, UserExecException {
    verifyGetResponseFailure(
        "{\"exitCode\":1,\"exitCode\":1}", "Work response cannot have more than one exit code");
  }

  @Test
  public void testGetResponse_json_multipleOutput_fails()
      throws IOException, InterruptedException, UserExecException {
    verifyGetResponseFailure(
        "{\"output\":\"\",\"output\":\"\"}", "Work response cannot have more than one output");
  }

  @Test
  public void testGetResponse_json_multipleRequestId_fails()
      throws IOException, InterruptedException, UserExecException {
    verifyGetResponseFailure(
        "{\"requestId\":0,\"requestId\":0}", "Work response cannot have more than one requestId");
  }

  @Test
  public void testGetResponse_json_unknownFieldsIgnored()
      throws IOException, InterruptedException, UserExecException {
    TestWorker testWorker =
        createTestWorker(
            "{\"exitCode\":1,\"output\":\"test output\",\"requestId\":1,\"unknown\":{1:['a']}}"
                .getBytes(UTF_8),
            JSON);
    WorkResponse readResponse = testWorker.getResponse(1);
    WorkResponse response =
        WorkResponse.newBuilder().setExitCode(1).setOutput("test output").setRequestId(1).build();

    assertThat(readResponse).isEqualTo(response);
  }

  @Test
  public void testGetResponse_deadProcessWithAvailableBytes_success()
      throws IOException, InterruptedException, UserExecException {
    byte[] responseBytes = "{}\n".getBytes(UTF_8);
    InputStream delayedStream =
        new InputStream() {
          private boolean firstAvailableCheck = true;
          private final InputStream delegate = new ByteArrayInputStream(responseBytes);

          @Override
          public int available() throws IOException {
            if (firstAvailableCheck) {
              firstAvailableCheck = false;
              return 0;
            }
            return delegate.available();
          }

          @Override
          public int read() throws IOException {
            return delegate.read();
          }

          @Override
          public int read(byte[] b, int off, int len) throws IOException {
            return delegate.read(b, off, len);
          }
        };

    FakeSubprocess fakeSubprocess =
        new FakeSubprocess(delayedStream) {
          @Override
          public boolean isAlive() {
            return false;
          }
        };

    WorkerKey key = WorkerTestUtils.createWorkerKey(JSON, fs);
    Path workerBaseDir = fs.getPath("/outputbase/bazel-workers");
    Path logFile = workerBaseDir.getRelative("test-log-file.log");
    TestWorker testWorker =
        new TestWorker(key, 1, key.getExecRoot(), logFile, fakeSubprocess, options);
    testWorker.prepareExecution(
        null, null, key.getWorkerFilesWithDigests().keySet(), ImmutableMap.of());
    workerForCleanup = testWorker;

    WorkResponse readResponse = testWorker.getResponse(0);
    assertThat(readResponse).isEqualTo(WorkResponse.getDefaultInstance());
  }

  /**
   * The output of a worker, whose reads block until there is data and can't be interrupted, like
   * those of a pipe.
   */
  private static class BlockingStream extends InputStream {
    private final ByteArrayOutputStream data = new ByteArrayOutputStream();
    private int position = 0;
    private boolean atEnd = false;
    private boolean blocked = false;
    private boolean readBlocked = false;
    private Thread readerThread = null;

    synchronized void write(String s) {
      data.writeBytes(s.getBytes(UTF_8));
      blocked = false;
      notifyAll();
    }

    synchronized void end() {
      atEnd = true;
      notifyAll();
    }

    /** Waits until a thread has looked for more data than there is. */
    synchronized void awaitBlocked() throws InterruptedException {
      while (!blocked) {
        wait();
      }
    }

    synchronized Thread getReaderThread() {
      return readerThread;
    }

    /** Whether a read is waiting, so that a write ends the wait at once. */
    synchronized boolean isReadBlocked() {
      return readBlocked;
    }

    @Override
    public synchronized int available() {
      int count = data.size() - position;
      if (count == 0) {
        blocked = true;
        notifyAll();
      }
      return count;
    }

    @Override
    public int read() throws IOException {
      byte[] b = new byte[1];
      return read(b, 0, 1) == -1 ? -1 : b[0] & 0xff;
    }

    @Override
    public synchronized int read(byte[] b, int off, int len) throws IOException {
      readerThread = Thread.currentThread();
      while (position == data.size() && !atEnd) {
        blocked = true;
        readBlocked = true;
        notifyAll();
        try {
          wait();
        } catch (InterruptedException e) {
          throw new AssertionError("A read of a pipe can't be interrupted", e);
        } finally {
          readBlocked = false;
        }
      }
      int count = Math.min(len, data.size() - position);
      if (count == 0) {
        return -1;
      }
      System.arraycopy(data.toByteArray(), position, b, off, count);
      position += count;
      return count;
    }
  }

  private TestWorker createTestWorker(InputStream output) throws Exception {
    WorkerKey key = WorkerTestUtils.createWorkerKey(JSON, fs);
    Path logFile = fs.getPath("/outputbase/bazel-workers/test-log-file.log");
    TestWorker worker =
        new TestWorker(key, 1, key.getExecRoot(), logFile, new FakeSubprocess(output), options);
    worker.prepareExecution(
        null, null, key.getWorkerFilesWithDigests().keySet(), ImmutableMap.of());
    workerForCleanup = worker;
    return worker;
  }

  /** Calls getResponse() on a new thread. */
  private static final class ResponseWaiter {
    private final FutureTask<WorkResponse> response;
    private final Thread thread;

    ResponseWaiter(TestWorker worker) {
      response = new FutureTask<>(() -> worker.getResponse(0));
      thread = new Thread(response);
      thread.start();
    }

    WorkResponse get() throws Exception {
      return response.get();
    }

    void interruptAndCheck() {
      thread.interrupt();
      ExecutionException e = assertThrows(ExecutionException.class, response::get);
      assertThat(e).hasCauseThat().isInstanceOf(InterruptedException.class);
    }
  }

  private static WorkResponse responseWithOutput(String output) {
    return WorkResponse.newBuilder().setOutput(output).build();
  }

  @Test
  public void testGetResponse_responseArrivesWhileWaiting_success() throws Exception {
    BlockingStream output = new BlockingStream();
    TestWorker testWorker = createTestWorker(output);

    ResponseWaiter first = new ResponseWaiter(testWorker);
    output.awaitBlocked();
    // If nothing waited in a read, the response would only be noticed at the next look for it.
    assertThat(output.isReadBlocked()).isTrue();
    output.write("{\"output\":\"first\"}\n");
    assertThat(first.get()).isEqualTo(responseWithOutput("first"));

    ResponseWaiter second = new ResponseWaiter(testWorker);
    output.write("{\"output\":\"second\"}\n");
    assertThat(second.get()).isEqualTo(responseWithOutput("second"));
    output.end();
  }

  @Test
  public void testGetResponse_interrupted_nextCallTakesLateResponse() throws Exception {
    BlockingStream output = new BlockingStream();
    TestWorker testWorker = createTestWorker(output);
    ResponseWaiter waiter = new ResponseWaiter(testWorker);
    output.awaitBlocked();
    waiter.interruptAndCheck();

    output.write("{\"output\":\"late\"}\n");
    assertThat(testWorker.getResponse(0)).isEqualTo(responseWithOutput("late"));
    output.write("{\"output\":\"next\"}\n");
    assertThat(testWorker.getResponse(0)).isEqualTo(responseWithOutput("next"));
    output.end();
  }

  @Test
  public void testGetResponse_interruptedInMidResponse_throws() throws Exception {
    BlockingStream output = new BlockingStream();
    TestWorker testWorker = createTestWorker(output);
    output.write("{\"output\":\"par");
    ResponseWaiter waiter = new ResponseWaiter(testWorker);
    output.awaitBlocked();

    waiter.interruptAndCheck();

    // This must not wait for the read, but the reader has to end when the output does.
    testWorker.destroy();
    output.end();
    output.getReaderThread().join();
  }

  /**
   * Runs a shell script as a worker, which leaves a child behind that has the output open until the
   * end of the test.
   */
  private WorkResponse getResponseOfWorkerWithOrphan(String script) throws Exception {
    assumeTrue(OS.getCurrent() != OS.WINDOWS); // There, the children are killed with the worker.
    Path outputBase = TestUtils.createUniqueTmpDir(null);
    WorkerKey key =
        WorkerTestUtils.createWorkerKeyFromOptions(
            JSON,
            outputBase,
            options,
            /* dynamic= */ false,
            WorkerTestUtils.createSpawn(
                WorkerTestUtils.execRequirementsBuilder("dummy").buildOrThrow()),
            "/bin/sh",
            "-c",
            "/bin/sleep 100000 & echo $! > pid; " + script);
    key.getExecRoot().createDirectoryAndParents();
    SingleplexWorker worker =
        new SingleplexWorker(
            key,
            1,
            key.getExecRoot(),
            outputBase.getChild("log"),
            options,
            /* cgroupFactory= */ null);
    try {
      worker.prepareExecution(null, null, ImmutableSet.of(), ImmutableMap.of());
      return worker.getResponse(0);
    } finally {
      worker.destroy();
      String pid = FileSystemUtils.readContent(key.getExecRoot().getChild("pid"), UTF_8).trim();
      assertThat(ProcessHandle.of(Long.parseLong(pid)).orElseThrow().destroy()).isTrue();
    }
  }

  @Test
  public void testGetResponse_processExitsButChildKeepsOutputOpen_returnsNull() throws Exception {
    assertThat(getResponseOfWorkerWithOrphan("exit 1")).isNull();
  }

  @Test
  public void testGetResponse_lastResponseWhenChildKeepsOutputOpen_success() throws Exception {
    assertThat(getResponseOfWorkerWithOrphan("echo '{\"output\":\"last\"}'"))
        .isEqualTo(responseWithOutput("last"));
  }

  @Test
  public void testGetResponse_processExitsInMidResponse_throws() throws Exception {
    BlockingStream output = new BlockingStream();
    TestWorker testWorker = createTestWorker(output);
    output.write("{\"output\":\"par");
    ResponseWaiter waiter = new ResponseWaiter(testWorker);
    output.awaitBlocked();

    testWorker.getFakeSubprocess().destroy();
    output.end();

    ExecutionException e = assertThrows(ExecutionException.class, waiter::get);
    assertThat(e).hasCauseThat().isInstanceOf(IOException.class);
    assertThat(testWorker.getRecordingStreamMessage()).isEqualTo("{\"output\":\"par");
  }

  @Test
  public void testGetResponse_garbage_isRecorded() throws Exception {
    String garbage = "Exception in thread \"main\"\n";
    TestWorker testWorker = createTestWorker(garbage.getBytes(UTF_8), JSON);

    assertThrows(IOException.class, () -> testWorker.getResponse(0));

    assertThat(testWorker.getRecordingStreamMessage()).isEqualTo(garbage);
  }

  /** A process that records what is done to it. */
  private static final class RecordingSubprocess extends FakeSubprocess {
    private final AtomicBoolean outputClosed;
    private boolean destroyed = false;

    RecordingSubprocess() throws IOException {
      this(new AtomicBoolean());
    }

    private RecordingSubprocess(AtomicBoolean outputClosed) throws IOException {
      super(
          new ByteArrayInputStream(new byte[0]) {
            @Override
            public void close() {
              outputClosed.set(true);
            }
          });
      this.outputClosed = outputClosed;
    }

    @Override
    public synchronized boolean destroy() {
      destroyed = true;
      return true;
    }

    synchronized void checkCleanedUp() {
      assertThat(destroyed).isTrue();
      assertThat(outputClosed.get()).isTrue();
    }
  }

  private interface WorkerWithCgroupFactory {
    SingleplexWorker create(WorkerKey key, VirtualCgroupFactory cgroupFactory);
  }

  /** Starts a worker whose process can't be added to its cgroup. */
  private void checkCleansUpProcessIfAddToCgroupFails(WorkerWithCgroupFactory workerFactory)
      throws Exception {
    WorkerKey key =
        WorkerTestUtils.createWorkerKey(
            JSON,
            fs,
            /* mnemonic= */ "dummy",
            /* multiplex= */ false,
            /* sandboxed= */ false,
            /* dynamic= */ false,
            "worker");
    VirtualCgroup cgroup = mock(VirtualCgroup.class);
    when(cgroup.exists()).thenReturn(true);
    doThrow(new IOException("can't add")).when(cgroup).addProcess(anyLong());
    VirtualCgroupFactory cgroupFactory = mock(VirtualCgroupFactory.class);
    when(cgroupFactory.create(any(), any())).thenReturn(cgroup);
    RecordingSubprocess process = new RecordingSubprocess();
    SingleplexWorker worker = workerFactory.create(key, cgroupFactory);

    SubprocessBuilder.setDefaultSubprocessFactory(params -> process);
    try {
      assertThrows(IOException.class, () -> worker.createProcess(ImmutableMap.of()));
    } finally {
      SubprocessBuilder.setDefaultSubprocessFactory(JavaSubprocessFactory.INSTANCE);
    }

    process.checkCleanedUp();
  }

  @Test
  public void testCreateProcess_addToCgroupFails_cleansUpProcess() throws Exception {
    checkCleansUpProcessIfAddToCgroupFails(
        (key, cgroupFactory) ->
            new SingleplexWorker(
                key, 1, key.getExecRoot(), fs.getPath("/log"), options, cgroupFactory));
  }

  @Test
  public void testCreateProcess_sandboxed_addToCgroupFails_cleansUpProcess() throws Exception {
    checkCleansUpProcessIfAddToCgroupFails(
        (key, cgroupFactory) ->
            new SandboxedWorker(
                key,
                1,
                key.getExecRoot(),
                fs.getPath("/log"),
                options,
                /* hardenedSandboxOptions= */ null,
                /* treeDeleter= */ null,
                /* useInMemoryTracking= */ false,
                cgroupFactory));
  }

  @Test
  public void testDestroy_idleWorker_endsReaderThread() throws Exception {
    BlockingStream output = new BlockingStream();
    TestWorker testWorker = createTestWorker(output);
    output.write("{\"output\":\"done\"}\n");
    assertThat(testWorker.getResponse(0)).isEqualTo(responseWithOutput("done"));

    assertThat(output.getReaderThread()).isNotSameInstanceAs(Thread.currentThread());
    testWorker.destroy();

    output.getReaderThread().join();
  }
}
