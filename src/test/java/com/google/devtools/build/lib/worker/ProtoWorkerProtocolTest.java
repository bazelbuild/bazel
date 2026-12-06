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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.protobuf.ByteString;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Framing and field-presence checks for the opt-in clone-private protobuf reader. */
@RunWith(JUnit4.class)
public final class ProtoWorkerProtocolTest {
  private static byte[] delimited(WorkResponse response) throws IOException {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    response.writeDelimitedTo(bytes);
    return bytes.toByteArray();
  }

  private static ProtoWorkerProtocol bounded(InputStream input, int maxBytes) {
    return ProtoWorkerProtocol.forClonePrivateWithMaxResponseBytes(
        new ByteArrayOutputStream(), input, maxBytes);
  }

  @Test
  public void oversizedDeclaredFrameIsRejectedBeforeReadingPayload() {
    InputStream lengthOnly =
        new ByteArrayInputStream(
            new byte[] {(byte) 0xff, (byte) 0xff, (byte) 0xff, (byte) 0xff, 0x07}) {
          @Override
          public synchronized int read(byte[] bytes, int offset, int length) {
            throw new AssertionError("Oversized response payload must not be read");
          }
        };

    IOException error =
        assertThrows(IOException.class, () -> bounded(lengthOnly, 1024).getResponse());

    assertThat(error).hasMessageThat().contains("exceeds clone-private limit");
  }

  @Test
  public void absentAndPresentEmptyInlineOutputAreDistinct() throws Exception {
    WorkResponse absent = WorkResponse.newBuilder().setExitCode(0).build();
    WorkResponse empty = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY).build();

    assertThat(
            bounded(new ByteArrayInputStream(delimited(absent)), 1024)
                .getResponse()
                .hasInlineOutput())
        .isFalse();
    WorkResponse parsed = bounded(new ByteArrayInputStream(delimited(empty)), 1024).getResponse();
    assertThat(parsed.hasInlineOutput()).isTrue();
    assertThat(parsed.getInlineOutput()).isEqualTo(ByteString.EMPTY);
  }

  @Test
  public void diagnosticOutputIsUnchangedInBothModes() throws Exception {
    WorkResponse expected =
        WorkResponse.newBuilder()
            .setExitCode(2)
            .setOutput("diagnostic: \u00e9")
            .setRequestId(7)
            .build();
    byte[] bytes = delimited(expected);

    WorkResponse defaultResponse =
        new ProtoWorkerProtocol(new ByteArrayOutputStream(), new ByteArrayInputStream(bytes))
            .getResponse();
    WorkResponse boundedResponse = bounded(new ByteArrayInputStream(bytes), 1024).getResponse();

    assertThat(defaultResponse).isEqualTo(expected);
    assertThat(boundedResponse).isEqualTo(expected);
    assertThat(boundedResponse.getOutputBytes())
        .isEqualTo(ByteString.copyFrom("diagnostic: \u00e9", StandardCharsets.UTF_8));
  }

  @Test
  public void truncatedFrameFailsRatherThanParsingPartialResponse() {
    assertThrows(
        EOFException.class,
        () -> bounded(new ByteArrayInputStream(new byte[] {4, 8, 0}), 1024).getResponse());
  }

  @Test
  public void boundedReaderConsumesExactlyOneFrameAtATime() throws Exception {
    WorkResponse first = WorkResponse.newBuilder().setInlineOutput(ByteString.EMPTY).build();
    WorkResponse second = WorkResponse.newBuilder().setOutput("second").build();
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    first.writeDelimitedTo(bytes);
    second.writeDelimitedTo(bytes);
    ProtoWorkerProtocol reader = bounded(new ByteArrayInputStream(bytes.toByteArray()), 1024);

    assertThat(reader.getResponse()).isEqualTo(first);
    assertThat(reader.getResponse()).isEqualTo(second);
    assertThat(reader.getResponse()).isNull();
  }

  @Test
  public void defaultReaderDoesNotApplyClonePrivateLimit() throws Exception {
    WorkResponse response = WorkResponse.newBuilder().setOutput("x".repeat(1024)).build();

    assertThat(
            new ProtoWorkerProtocol(
                    new ByteArrayOutputStream(), new ByteArrayInputStream(delimited(response)))
                .getResponse())
        .isEqualTo(response);
    assertThrows(
        IOException.class,
        () -> bounded(new ByteArrayInputStream(delimited(response)), 128).getResponse());
  }

  @Test
  public void emptyStreamReturnsNullAndInvalidLengthFails() throws Exception {
    assertThat(bounded(new ByteArrayInputStream(new byte[0]), 1024).getResponse()).isNull();
    assertThrows(
        IOException.class,
        () ->
            bounded(
                    new ByteArrayInputStream(
                        new byte[] {
                          (byte) 0xff, (byte) 0xff, (byte) 0xff, (byte) 0xff, 0x10
                        }),
                    1024)
                .getResponse());
    assertThrows(
        IllegalArgumentException.class,
        () -> bounded(new ByteArrayInputStream(new byte[0]), 0));
  }
}
