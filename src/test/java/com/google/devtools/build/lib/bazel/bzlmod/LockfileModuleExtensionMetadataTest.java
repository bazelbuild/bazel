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

package com.google.devtools.build.lib.bazel.bzlmod;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.bazel.bzlmod.GsonTypeAdapterUtil.LOCKFILE_GSON;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableMap;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import net.starlark.java.eval.Dict;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.StarlarkList;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests the lockfile serialization of {@link LockfileModuleExtensionMetadata}. */
@RunWith(JUnit4.class)
public class LockfileModuleExtensionMetadataTest {

  private static LockfileModuleExtensionMetadata create(Object directDeps, Object directDevDeps)
      throws EvalException {
    return LockfileModuleExtensionMetadata.of(
            ModuleExtensionMetadata.create(
                directDeps, directDevDeps, /* reproducible= */ false, /* factsObj= */ Dict.empty()))
        .orElseThrow();
  }

  private static JsonObject toJson(LockfileModuleExtensionMetadata metadata) {
    return LOCKFILE_GSON.toJsonTree(metadata).getAsJsonObject();
  }

  private static LockfileModuleExtensionMetadata roundTrip(
      LockfileModuleExtensionMetadata metadata) {
    return LOCKFILE_GSON.fromJson(
        LOCKFILE_GSON.toJson(metadata), LockfileModuleExtensionMetadata.class);
  }

  @Test
  public void list_serializedAsArray() throws Exception {
    var metadata = create(StarlarkList.immutableOf("foo", "bar"), StarlarkList.immutableOf("baz"));

    var json = toJson(metadata);
    assertThat(json.get("explicitRootModuleDirectDeps"))
        .isEqualTo(JsonParser.parseString("[\"foo\", \"bar\"]"));
    assertThat(json.get("explicitRootModuleDirectDevDeps"))
        .isEqualTo(JsonParser.parseString("[\"baz\"]"));
    assertThat(roundTrip(metadata)).isEqualTo(metadata);
  }

  @Test
  public void identityDict_serializedAsArray() throws Exception {
    var metadata =
        create(Dict.immutableCopyOf(ImmutableMap.of("foo", "foo")), StarlarkList.immutableOf());

    var json = toJson(metadata);
    assertThat(json.get("explicitRootModuleDirectDeps"))
        .isEqualTo(JsonParser.parseString("[\"foo\"]"));
    assertThat(json.get("explicitRootModuleDirectDevDeps")).isEqualTo(JsonParser.parseString("[]"));
    assertThat(roundTrip(metadata)).isEqualTo(metadata);
  }

  @Test
  public void dictMapping_serializedAsObject() throws Exception {
    var metadata =
        create(
            Dict.immutableCopyOf(ImmutableMap.of("my_foo", "foo", "bar", "bar")),
            Dict.immutableCopyOf(ImmutableMap.of("my_baz", "baz")));

    var json = toJson(metadata);
    assertThat(json.get("explicitRootModuleDirectDeps"))
        .isEqualTo(JsonParser.parseString("{\"my_foo\": \"foo\", \"bar\": \"bar\"}"));
    assertThat(json.get("explicitRootModuleDirectDevDeps"))
        .isEqualTo(JsonParser.parseString("{\"my_baz\": \"baz\"}"));
    var roundTripped = roundTrip(metadata);
    assertThat(roundTripped).isEqualTo(metadata);
    // The order of entries is preserved.
    assertThat(roundTripped.getExplicitRootModuleDirectDeps().keySet())
        .containsExactly("my_foo", "bar")
        .inOrder();
  }

  @Test
  public void all_serializedAsNull() throws Exception {
    var metadata = create("all", Dict.empty());

    var json = toJson(metadata);
    assertThat(json.has("explicitRootModuleDirectDeps")).isFalse();
    assertThat(json.has("explicitRootModuleDirectDevDeps")).isFalse();
    assertThat(roundTrip(metadata)).isEqualTo(metadata);
  }

  @Test
  public void duplicateExtensionName_rejected() {
    String json =
        """
        {
          "explicitRootModuleDirectDeps": {"a": "foo", "b": "foo"},
          "explicitRootModuleDirectDevDeps": [],
          "useAllRepos": "NO",
          "reproducible": false
        }
        """;

    assertThrows(
        JsonParseException.class,
        () -> LOCKFILE_GSON.fromJson(json, LockfileModuleExtensionMetadata.class));
  }
}
