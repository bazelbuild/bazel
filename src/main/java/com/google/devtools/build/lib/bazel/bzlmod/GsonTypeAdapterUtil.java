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

package com.google.devtools.build.lib.bazel.bzlmod;

import static com.google.devtools.build.lib.bazel.bzlmod.DelegateTypeAdapterFactory.DICT;
import static com.google.devtools.build.lib.bazel.bzlmod.DelegateTypeAdapterFactory.IMMUTABLE_BIMAP;
import static com.google.devtools.build.lib.bazel.bzlmod.DelegateTypeAdapterFactory.IMMUTABLE_LIST;
import static com.google.devtools.build.lib.bazel.bzlmod.DelegateTypeAdapterFactory.IMMUTABLE_MAP;
import static com.google.devtools.build.lib.bazel.bzlmod.DelegateTypeAdapterFactory.IMMUTABLE_SET;
import static com.google.devtools.build.lib.bazel.bzlmod.DelegateTypeAdapterFactory.IMMUTABLE_SORTED_MAP;
import static com.google.devtools.build.lib.rules.repository.RepoRecordedInput.NeverUpToDateRepoRecordedInput.PARSE_FAILURE;
import static com.google.devtools.build.lib.util.StringEncoding.internalToUnicode;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;

import com.google.common.base.Preconditions;
import com.google.common.base.Splitter;
import com.google.common.collect.ImmutableBiMap;
import com.google.common.collect.Interner;
import com.google.devtools.build.lib.bazel.bzlmod.Version.ParseException;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache;
import com.google.devtools.build.lib.bazel.repository.downloader.Checksum;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.concurrent.BlazeInterners;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonParseException;
import com.google.gson.TypeAdapter;
import com.google.gson.TypeAdapterFactory;
import com.google.gson.reflect.TypeToken;
import com.google.gson.stream.JsonReader;
import com.google.gson.stream.JsonToken;
import com.google.gson.stream.JsonWriter;
import com.ryanharter.auto.value.gson.GenerateTypeAdapter;
import java.io.IOException;
import java.lang.reflect.ParameterizedType;
import java.lang.reflect.Type;
import java.util.Base64;
import java.util.Optional;
import javax.annotation.Nullable;

/**
 * Utility class to hold type adapters and helper methods to get gson registered with type adapters
 */
public final class GsonTypeAdapterUtil {

  // This is needed because Bazel uses a custom String encoding internally, see StringEncoding for
  // details.
  public static final TypeAdapter<String> STRING_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, String s) throws IOException {
          jsonWriter.value(internalToUnicode(s));
        }

        @Override
        public String read(JsonReader jsonReader) throws IOException {
          return unicodeToInternal(jsonReader.nextString());
        }
      };

  public static final TypeAdapter<Version> VERSION_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, Version version) throws IOException {
          jsonWriter.value(version.toString());
        }

        @Override
        public Version read(JsonReader jsonReader) throws IOException {
          Version version;
          String versionString = unicodeToInternal(jsonReader.nextString());
          try {
            version = Version.parse(versionString);
          } catch (ParseException e) {
            throw new JsonParseException(
                String.format("Unable to parse Version %s from the lockfile", versionString), e);
          }
          return version;
        }
      };

  public static final TypeAdapter<ModuleKey> MODULE_KEY_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, ModuleKey moduleKey) throws IOException {
          if (moduleKey == null) {
            jsonWriter.nullValue();
            return;
          }
          jsonWriter.value(internalToUnicode(moduleKey.toString()));
        }

        @Override
        public ModuleKey read(JsonReader jsonReader) throws IOException {
          String jsonString = unicodeToInternal(jsonReader.nextString());
          try {
            return ModuleKey.fromString(jsonString);
          } catch (ParseException e) {
            throw new JsonParseException(
                String.format("Unable to parse ModuleKey %s version from the lockfile", jsonString),
                e);
          }
        }
      };

  public static final TypeAdapter<Label> LABEL_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, Label label) throws IOException {
          if (label == null) {
            jsonWriter.nullValue();
            return;
          }
          jsonWriter.value(internalToUnicode(label.getUnambiguousCanonicalForm()));
        }

        @Override
        public Label read(JsonReader jsonReader) throws IOException {
          return Label.parseCanonicalUnchecked(unicodeToInternal(jsonReader.nextString()));
        }
      };

  // There are few distinct repo rules, but many repos using them.
  private static final Interner<RepoRuleId> REPO_RULE_ID_INTERNER =
      BlazeInterners.newWeakInterner();

  public static final TypeAdapter<RepoRuleId> REPO_RULE_ID_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, RepoRuleId repoRuleId) throws IOException {
          if (repoRuleId == null) {
            jsonWriter.nullValue();
            return;
          }
          jsonWriter.value(internalToUnicode(repoRuleId.toString()));
        }

        @Override
        public RepoRuleId read(JsonReader jsonReader) throws IOException {
          String s = unicodeToInternal(jsonReader.nextString());
          int percent = s.indexOf('%');
          RepoRuleId repoRuleId =
              percent == -1
                  ? new RepoRuleId(null, s)
                  : new RepoRuleId(
                      Label.parseCanonicalUnchecked(s.substring(0, percent)),
                      s.substring(percent + 1));
          return REPO_RULE_ID_INTERNER.intern(repoRuleId);
        }
      };

  // Repository names are always ASCII and thus don't require special encoding handling.
  public static final TypeAdapter<RepositoryName> REPOSITORY_NAME_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, RepositoryName repoName) throws IOException {
          if (repoName == null) {
            jsonWriter.nullValue();
            return;
          }
          jsonWriter.value(repoName.getName());
        }

        @Override
        public RepositoryName read(JsonReader jsonReader) throws IOException {
          return RepositoryName.createUnvalidated(jsonReader.nextString());
        }
      };

  public static final TypeAdapter<ModuleExtensionId> MODULE_EXTENSION_ID_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, ModuleExtensionId moduleExtId) throws IOException {
          String isolationKeyPart = moduleExtId.isolationKey().map(key -> "%" + key).orElse("");
          jsonWriter.value(
              internalToUnicode(
                  moduleExtId.bzlFileLabel()
                      + "%"
                      + moduleExtId.extensionName()
                      + isolationKeyPart));
        }

        @Override
        public ModuleExtensionId read(JsonReader jsonReader) throws IOException {
          String jsonString = unicodeToInternal(jsonReader.nextString());
          var extIdParts = Splitter.on('%').splitToList(jsonString);
          Optional<ModuleExtensionId.IsolationKey> isolationKey;
          if (extIdParts.size() > 2) {
            try {
              isolationKey =
                  Optional.of(ModuleExtensionId.IsolationKey.fromString(extIdParts.get(2)));
            } catch (ParseException e) {
              throw new JsonParseException(
                  String.format(
                      "Unable to parse ModuleExtensionID isolation key: '%s' from the lockfile",
                      extIdParts.get(2)),
                  e);
            }
          } else {
            isolationKey = Optional.empty();
          }
          try {
            return ModuleExtensionId.create(
                Label.parseCanonical(extIdParts.get(0)), extIdParts.get(1), isolationKey);
          } catch (LabelSyntaxException e) {
            throw new JsonParseException(
                String.format(
                    "Unable to parse ModuleExtensionID bzl file label: '%s' from the lockfile",
                    extIdParts.get(0)),
                e);
          }
        }
      };

  public static final TypeAdapter<ModuleExtensionEvalFactors>
      MODULE_EXTENSION_FACTORS_TYPE_ADAPTER =
          new TypeAdapter<>() {

            @Override
            public void write(JsonWriter jsonWriter, ModuleExtensionEvalFactors extFactors)
                throws IOException {
              jsonWriter.value(internalToUnicode(extFactors.toString()));
            }

            @Override
            public ModuleExtensionEvalFactors read(JsonReader jsonReader) throws IOException {
              return ModuleExtensionEvalFactors.parse(unicodeToInternal(jsonReader.nextString()));
            }
          };

  public static final TypeAdapter<ModuleExtensionId.IsolationKey> ISOLATION_KEY_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, ModuleExtensionId.IsolationKey isolationKey)
            throws IOException {
          jsonWriter.value(internalToUnicode(isolationKey.toString()));
        }

        @Override
        public ModuleExtensionId.IsolationKey read(JsonReader jsonReader) throws IOException {
          String jsonString = unicodeToInternal(jsonReader.nextString());
          try {
            return ModuleExtensionId.IsolationKey.fromString(jsonString);
          } catch (ParseException e) {
            throw new JsonParseException(
                String.format("Unable to parse isolation key: '%s' from the lockfile", jsonString),
                e);
          }
        }
      };

  public static final TypeAdapter<byte[]> BYTE_ARRAY_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, byte[] value) throws IOException {
          jsonWriter.value(Base64.getEncoder().encodeToString(value));
        }

        @Override
        public byte[] read(JsonReader jsonReader) throws IOException {
          return Base64.getDecoder().decode(jsonReader.nextString());
        }
      };

  public static final TypeAdapterFactory OPTIONAL =
      new TypeAdapterFactory() {
        @Nullable
        @Override
        @SuppressWarnings("unchecked")
        public <T> TypeAdapter<T> create(Gson gson, TypeToken<T> typeToken) {
          if (typeToken.getRawType() != Optional.class) {
            return null;
          }
          Type type = typeToken.getType();
          if (!(type instanceof ParameterizedType)) {
            return null;
          }
          Type elementType = ((ParameterizedType) typeToken.getType()).getActualTypeArguments()[0];
          var elementTypeAdapter = gson.getAdapter(TypeToken.get(elementType));
          if (elementTypeAdapter == null) {
            return null;
          }
          // Explicit nulls for Optional.empty are required for env variable tracking, but are too
          // noisy and unnecessary for other types.
          return (TypeAdapter<T>)
              new OptionalTypeAdapter<>(
                  elementTypeAdapter, /* serializeNulls= */ elementType.equals(String.class));
        }
      };

  private static final class OptionalTypeAdapter<T> extends TypeAdapter<Optional<T>> {
    private final TypeAdapter<T> elementTypeAdapter;
    private final boolean serializeNulls;

    public OptionalTypeAdapter(TypeAdapter<T> elementTypeAdapter, boolean serializeNulls) {
      this.elementTypeAdapter = elementTypeAdapter;
      this.serializeNulls = serializeNulls;
    }

    @Override
    public void write(JsonWriter jsonWriter, Optional<T> t) throws IOException {
      Preconditions.checkNotNull(t);
      if (t.isEmpty()) {
        boolean oldSerializeNulls = jsonWriter.getSerializeNulls();
        jsonWriter.setSerializeNulls(serializeNulls);
        try {
          jsonWriter.nullValue();
        } finally {
          jsonWriter.setSerializeNulls(oldSerializeNulls);
        }
      } else {
        elementTypeAdapter.write(jsonWriter, t.get());
      }
    }

    @Override
    public Optional<T> read(JsonReader jsonReader) throws IOException {
      if (jsonReader.peek() == JsonToken.NULL) {
        jsonReader.nextNull();
        return Optional.empty();
      } else {
        return Optional.of(elementTypeAdapter.read(jsonReader));
      }
    }
  }

  private static final TypeAdapter<RepoRecordedInput.WithValue>
      REPO_RECORDED_INPUT_WITH_VALUE_TYPE_ADAPTER =
          new TypeAdapter<>() {
            @Override
            public void write(JsonWriter jsonWriter, RepoRecordedInput.WithValue value)
                throws IOException {
              jsonWriter.value(internalToUnicode(value.toString()));
            }

            @Override
            public RepoRecordedInput.WithValue read(JsonReader jsonReader) throws IOException {
              return RepoRecordedInput.WithValue.parse(unicodeToInternal(jsonReader.nextString()))
                  .orElseGet(() -> new RepoRecordedInput.WithValue(PARSE_FAILURE, ""));
            }
          };

  // This can't reuse the existing type adapter factory for Optional as we need to explicitly
  // serialize null values but don't want to rely on GSON's serializeNulls.
  private static final class OptionalChecksumTypeAdapterFactory implements TypeAdapterFactory {

    @Nullable
    @Override
    public <T> TypeAdapter<T> create(Gson gson, TypeToken<T> typeToken) {
      if (typeToken.getRawType() != Optional.class) {
        return null;
      }
      Type type = typeToken.getType();
      if (!(type instanceof ParameterizedType)) {
        return null;
      }
      Type elementType = ((ParameterizedType) type).getActualTypeArguments()[0];
      if (elementType != Checksum.class) {
        return null;
      }
      @SuppressWarnings("unchecked")
      TypeAdapter<T> typeAdapter = (TypeAdapter<T>) new OptionalChecksumTypeAdapter();
      return typeAdapter;
    }

    // Checksums are always ASCII and thus don't require special encoding handling.
    private static class OptionalChecksumTypeAdapter extends TypeAdapter<Optional<Checksum>> {
      // This value must not be a valid checksum string.
      private static final String NOT_FOUND_MARKER = "not found";

      @Override
      public void write(JsonWriter jsonWriter, Optional<Checksum> checksum) throws IOException {
        if (checksum.isPresent()) {
          jsonWriter.value(checksum.get().toString());
        } else {
          jsonWriter.value(NOT_FOUND_MARKER);
        }
      }

      @Override
      public Optional<Checksum> read(JsonReader jsonReader) throws IOException {
        String checksumString = unicodeToInternal(jsonReader.nextString());
        if (checksumString.equals(NOT_FOUND_MARKER)) {
          return Optional.empty();
        }
        try {
          return Optional.of(Checksum.fromString(DownloadCache.KeyType.SHA256, checksumString));
        } catch (Checksum.InvalidChecksumException e) {
          throw new JsonParseException(String.format("Invalid checksum: %s", checksumString), e);
        }
      }
    }
  }

  /**
   * Serializes the {@code root_module_direct_deps} and {@code root_module_direct_dev_deps} of
   * {@link LockfileModuleExtensionMetadata}, which map module-local repo names to the names of the
   * repos exported by the extension.
   *
   * <p>If all entries map a name to itself, which is always the case for the list form, the mapping
   * is written as a JSON array of repo names to keep lockfile entries compact. Otherwise, it is
   * written as a JSON object.
   */
  private static final TypeAdapter<ImmutableBiMap<String, String>> REPO_NAME_MAPPING_TYPE_ADAPTER =
      new TypeAdapter<>() {
        @Override
        public void write(JsonWriter jsonWriter, ImmutableBiMap<String, String> mapping)
            throws IOException {
          if (mapping.entrySet().stream().allMatch(e -> e.getKey().equals(e.getValue()))) {
            jsonWriter.beginArray();
            for (String repoName : mapping.keySet()) {
              jsonWriter.value(internalToUnicode(repoName));
            }
            jsonWriter.endArray();
          } else {
            jsonWriter.beginObject();
            for (var entry : mapping.entrySet()) {
              jsonWriter.name(internalToUnicode(entry.getKey()));
              jsonWriter.value(internalToUnicode(entry.getValue()));
            }
            jsonWriter.endObject();
          }
        }

        @Override
        public ImmutableBiMap<String, String> read(JsonReader jsonReader) throws IOException {
          var mapping = ImmutableBiMap.<String, String>builder();
          if (jsonReader.peek() == JsonToken.BEGIN_ARRAY) {
            jsonReader.beginArray();
            while (jsonReader.hasNext()) {
              String repoName = unicodeToInternal(jsonReader.nextString());
              mapping.put(repoName, repoName);
            }
            jsonReader.endArray();
          } else {
            jsonReader.beginObject();
            while (jsonReader.hasNext()) {
              mapping.put(
                  unicodeToInternal(jsonReader.nextName()),
                  unicodeToInternal(jsonReader.nextString()));
            }
            jsonReader.endObject();
          }
          try {
            return mapping.buildOrThrow();
          } catch (IllegalArgumentException e) {
            // Duplicate keys or values.
            throw new JsonParseException(e);
          }
        }
      };

  public static final Gson LOCKFILE_GSON =
      newGsonBuilder()
          .setPrettyPrinting()
          .registerTypeAdapter(Facts.class, new FactsAdapter())
          .registerTypeAdapterFactory(new OptionalChecksumTypeAdapterFactory())
          // Only LockfileModuleExtensionMetadata has fields of this type in the lockfile. This
          // takes precedence over IMMUTABLE_BIMAP since it is registered later.
          .registerTypeAdapter(
              new TypeToken<ImmutableBiMap<String, String>>() {}.getType(),
              REPO_NAME_MAPPING_TYPE_ADAPTER.nullSafe())
          .create();

  public static final Gson SINGLE_EXTENSION_USAGES_VALUE_GSON = newGsonBuilder().create();

  private static GsonBuilder newGsonBuilder() {
    return new GsonBuilder()
        .disableHtmlEscaping()
        .enableComplexMapKeySerialization()
        .registerTypeAdapterFactory(GenerateTypeAdapter.FACTORY)
        .registerTypeAdapterFactory(DICT)
        .registerTypeAdapterFactory(IMMUTABLE_MAP)
        .registerTypeAdapterFactory(IMMUTABLE_SORTED_MAP)
        .registerTypeAdapterFactory(IMMUTABLE_LIST)
        .registerTypeAdapterFactory(IMMUTABLE_BIMAP)
        .registerTypeAdapterFactory(IMMUTABLE_SET)
        .registerTypeAdapterFactory(OPTIONAL)
        .registerTypeAdapter(String.class, STRING_ADAPTER)
        .registerTypeAdapter(Label.class, LABEL_TYPE_ADAPTER)
        .registerTypeAdapter(RepoRuleId.class, REPO_RULE_ID_TYPE_ADAPTER)
        .registerTypeAdapter(RepositoryName.class, REPOSITORY_NAME_TYPE_ADAPTER)
        .registerTypeAdapter(Version.class, VERSION_TYPE_ADAPTER)
        .registerTypeAdapter(ModuleKey.class, MODULE_KEY_TYPE_ADAPTER)
        .registerTypeAdapter(ModuleExtensionId.class, MODULE_EXTENSION_ID_TYPE_ADAPTER)
        .registerTypeAdapter(
            ModuleExtensionEvalFactors.class, MODULE_EXTENSION_FACTORS_TYPE_ADAPTER)
        .registerTypeAdapter(ModuleExtensionId.IsolationKey.class, ISOLATION_KEY_TYPE_ADAPTER)
        .registerTypeAdapter(AttributeValues.class, new AttributeValuesAdapter())
        .registerTypeAdapter(byte[].class, BYTE_ARRAY_TYPE_ADAPTER)
        .registerTypeAdapter(
            RepoRecordedInput.WithValue.class, REPO_RECORDED_INPUT_WITH_VALUE_TYPE_ADAPTER);
  }

  private GsonTypeAdapterUtil() {}
}
