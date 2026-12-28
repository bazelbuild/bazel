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

package com.google.devtools.build.lib.query2.query.output;

import static com.google.devtools.build.lib.util.StringEncoding.internalToUnicode;

import com.google.common.base.Preconditions;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.HashFunction;
import com.google.common.hash.Hasher;
import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.Attribute.ComputedDefault;
import com.google.devtools.build.lib.packages.AttributeFormatter;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.BuildType.SelectorList;
import com.google.devtools.build.lib.packages.LabelPrinter;
import com.google.devtools.build.lib.packages.ProtoUtils;
import com.google.devtools.build.lib.packages.RawAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.RuleClass;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.query2.proto.proto2api.Build;
import com.google.devtools.build.lib.unsafe.StringUnsafe;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.Map;
import javax.annotation.Nullable;

/**
 * Contains the logic for condensing the various properties of rules that contribute to their
 * "affectedness" into a simple hash value. The resulting hash may be compared across queries to
 * tell if a rule has changed in a potentially meaningful way.
 */
public final class SyntheticAttributeHashCalculator {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private static final ThreadLocal<HashOutput> hashOutputByThread =
      ThreadLocal.withInitial(HashOutput::new);

  private SyntheticAttributeHashCalculator() {}

  /**
   * Returns a hash of various properties of a rule which might contribute to the rule's
   * "affectedness". This includes, but is not limited to, attribute values and error-state.
   *
   * @param rule The rule instance to calculate the hash for.
   * @param serializedAttributes Any available attribute which have already been serialized. This is
   *     an optimization to avoid re-serializing attributes internally.
   * @param extraDataForAttrHash Extra data to add to the hash.
   */
  public static String compute(
      Rule rule,
      Map<Attribute, Build.Attribute> serializedAttributes,
      Object extraDataForAttrHash,
      HashFunction hashFunction,
      boolean includeAttributeSourceAspects,
      boolean includeStarlarkRuleEnv) {
    return compute(
        rule, serializedAttributes, extraDataForAttrHash, hashFunction, includeAttributeSourceAspects,
        includeStarlarkRuleEnv, /* canonicalizeLabelSelects= */ false);
  }

  /** Computes the native target hash with optional ordering of label-valued select conditions. */
  public static String compute(
      Rule rule,
      Map<Attribute, Build.Attribute> serializedAttributes,
      Object extraDataForAttrHash,
      HashFunction hashFunction,
      boolean includeAttributeSourceAspects,
      boolean includeStarlarkRuleEnv,
      boolean canonicalizeLabelSelects) {
    HashOutput cachedOutput = hashOutputByThread.get();
    // A nested hash on the same thread needs its own encoder.
    HashOutput output = cachedOutput.inUse ? new HashOutput() : cachedOutput;
    boolean completed = false;
    try {
      output.begin(hashFunction);
      writeRule(
          rule,
          serializedAttributes,
          extraDataForAttrHash,
          includeAttributeSourceAspects,
          includeStarlarkRuleEnv,
          canonicalizeLabelSelects,
          output);
      String hash = output.finish();
      completed = true;
      return hash;
    } catch (IOException e) {
      throw new IllegalStateException("Unexpected IO failure writing to digest stream", e);
    } finally {
      if (!completed && output == cachedOutput) {
        // The encoder may still contain bytes from the failed hash.
        hashOutputByThread.remove();
      }
      output.clear();
    }
  }

  private static void writeRule(
      Rule rule,
      Map<Attribute, Build.Attribute> serializedAttributes,
      Object extraDataForAttrHash,
      boolean includeAttributeSourceAspects,
      boolean includeStarlarkRuleEnv,
      boolean canonicalizeLabelSelects,
      HashOutput output)
      throws IOException {
    CodedOutputStream codedOut = output.codedOut;
    RuleClass ruleClass = rule.getRuleClassObject();
    if (ruleClass.isStarlark() && includeStarlarkRuleEnv) {
      codedOut.writeByteArrayNoTag(
          Preconditions.checkNotNull(ruleClass.getRuleDefinitionEnvironmentDigest(), rule));
    }

    RawAttributeMapper rawAttributeMapper = RawAttributeMapper.of(rule);
    for (Attribute attr : rule.getAttributes()) {
      String attrName = attr.getName();

      if (attrName.equals("generator_location")) {
        // generator_location can be ignored for the purpose of telling if a rule has changed.
        continue;
      }

      Object valueToHash = rawAttributeMapper.getRawAttributeValue(rule, attr);

      if (valueToHash instanceof ComputedDefault computedDefault) {
        // ConfiguredDefaults need special handling to detect changes in evaluated values.
        if (!computedDefault.dependencies().isEmpty()) {
          // TODO(b/29038463): We're skipping computed defaults that depend on other configurable
          // attributes because there currently isn't a way to evaluate such a computed default;
          // there isn't *one* value it evaluates to.
          continue;
        }

        try {
          valueToHash = computedDefault.getDefault(rawAttributeMapper);
        } catch (IllegalArgumentException e) {
          // TODO(mschaller): Catching IllegalArgumentException isn't ideal. It's thrown by
          // AbstractAttributeMapper#get if the attribute's type doesn't match its value, which
          // would happen if a ComputedDefault function accessed an attribute whose value was
          // configurable. We check whether the ComputedDefault declared any configurable
          // attribute dependencies above, but someone could make a mistake and fail to declare
          // something. There's no mechanism that enforces correct declaration right now.
          // This allows us to recover from such an error by skipping an attribute, as opposed to
          // crashing.
          logger.atWarning().log(
              "Recovering from failed evaluation of ComputedDefault attribute value: %s", e);
          continue;
        }
      }

      boolean select = valueToHash instanceof SelectorList<?>;
      boolean sortConditions =
          canonicalizeLabelSelects && attrName.equals(RuleClass.CONFIG_SETTING_DEPS_ATTRIBUTE);
      Build.Attribute attrPb;
      if (select || !serializedAttributes.containsKey(attr)) {
        if (canonicalizeLabelSelects
            && !select
            && !sortConditions
            && !includeAttributeSourceAspects
            && output.writeStringAttribute(attr, valueToHash)) {
          continue;
        }
        // We didn't already serialize the attribute or it's a SelectorList. Latter may
        // have been flattened while we want the full representation, so we start from scratch.
        attrPb =
            AttributeFormatter.getAttributeProto(
                attr,
                valueToHash,
                /* explicitlySpecified= */ false, // We care about value, not how it was set.
                /* encodeBooleanAndTriStateAsIntegerAndString= */ false,
                /* sourceAspect= */ null,
                includeAttributeSourceAspects,
                LabelPrinter.legacy());
      } else {
        attrPb = serializedAttributes.get(attr);
      }

      if (sortConditions) {
        // Bazel synthesizes this private membership list from condition keys in traversal order.
        var labels = new ArrayList<>(attrPb.getStringListValueList());
        labels.sort(Comparator.naturalOrder());
        attrPb = attrPb.toBuilder().clearStringListValue().addAllStringListValue(labels).build();
      } else if (canonicalizeLabelSelects
          && select
          && (attr.getType() == BuildType.LABEL || attr.getType() == BuildType.LABEL_LIST)) {
        // Bazel resolves these arms by condition and specialization. Keep the order of
        // concatenated selects and each arm's value, and leave user-dictionary order intact.
        var builder = attrPb.toBuilder();
        for (var selector : builder.getSelectorListBuilder().getElementsBuilderList()) {
          var entries = new ArrayList<>(selector.getEntriesList());
          entries.sort(Comparator.comparing(Build.Attribute.SelectorEntry::getLabel));
          selector.clearEntries().addAllEntries(entries);
        }
        attrPb = builder.build();
      }
      attrPb.writeTo(codedOut);
    }

    // Rules can be considered changed when the containing package goes in/out of error.
    codedOut.writeBoolNoTag(rule.getPackageoid().containsErrors());

    // Include a summary of any package-wide data that applies to this target (e.g. custom make
    // variables aka `vardef`).
    codedOut.writeStringNoTag((String) extraDataForAttrHash);

    Label transitiveVisibility = rule.getTransitiveVisibility();
    codedOut.writeBoolNoTag(transitiveVisibility != null);
    if (transitiveVisibility != null) {
      codedOut.writeStringNoTag(transitiveVisibility.getCanonicalForm());
    }
  }

  private static final class HashOutput extends OutputStream {
    private final byte[] labelBuffer = new byte[256];
    private final CodedOutputStream codedOut = CodedOutputStream.newInstance(this);
    private Hasher hasher;
    private boolean inUse;

    void begin(HashFunction hashFunction) {
      inUse = true;
      hasher = hashFunction.newHasher();
    }

    String finish() throws IOException {
      codedOut.flush();
      return BaseEncoding.base64().encode(hasher.hash().asBytes());
    }

    void clear() {
      hasher = null;
      inUse = false;
    }

    /**
     * Writes simple attributes in Build.Attribute.writeTo order, including the presence of
     * explicitly_specified and nodep even when false. Returns false before writing for other types.
     */
    private boolean writeStringAttribute(Attribute attr, @Nullable Object value)
        throws IOException {
      Type<?> type = attr.getType();
      boolean list = type instanceof Type.ListType<?>;
      Type<?> element = list ? type.getListElementType() : type;
      boolean string = element == Type.STRING || element == Type.STRING_NO_INTERN;
      if (!string
          && element != BuildType.LABEL
          && element != BuildType.NODEP_LABEL
          && element != BuildType.OUTPUT) {
        return false;
      }

      codedOut.writeString(Build.Attribute.NAME_FIELD_NUMBER, internalToUnicode(attr.getName()));
      codedOut.writeEnum(
          Build.Attribute.TYPE_FIELD_NUMBER, ProtoUtils.getDiscriminatorFromType(type).getNumber());
      if (value != null) {
        if (list) {
          for (Object entry : (Collection<?>) value) {
            writeValue(Build.Attribute.STRING_LIST_VALUE_FIELD_NUMBER, string, entry);
          }
        } else {
          writeValue(Build.Attribute.STRING_VALUE_FIELD_NUMBER, string, value);
        }
      }
      codedOut.writeBool(Build.Attribute.EXPLICITLY_SPECIFIED_FIELD_NUMBER, false);
      codedOut.writeBool(Build.Attribute.NODEP_FIELD_NUMBER, element == BuildType.NODEP_LABEL);
      return true;
    }

    private void writeValue(int field, boolean string, Object value) throws IOException {
      if (string) {
        codedOut.writeString(field, internalToUnicode(value.toString()));
      } else {
        writeLabel(field, (Label) value);
      }
    }

    private void writeLabel(int field, Label label) throws IOException {
      var repo = label.getRepository();
      String repoName = repo.getName();
      String pkg = label.getPackageName();
      String name = label.getName();
      long prefixLength = repo.isMain() ? 0 : 2L + repoName.length();
      if (!repo.isVisible()
          || prefixLength + 3 + pkg.length() + name.length() > labelBuffer.length
          || !StringUnsafe.isAscii(repoName)
          || !StringUnsafe.isAscii(pkg)
          || !StringUnsafe.isAscii(name)) {
        // Preserve diagnostic names and UTF-8 decoding, including malformed sequences.
        codedOut.writeString(field, internalToUnicode(LabelPrinter.legacy().toString(label)));
        return;
      }

      // Assemble the legacy label without passing String backing arrays to a caller's Hasher.
      int i = 0;
      if (!repo.isMain()) {
        labelBuffer[i++] = '@';
        labelBuffer[i++] = '@';
        i = copyAscii(repoName, i);
      }
      labelBuffer[i++] = '/';
      labelBuffer[i++] = '/';
      i = copyAscii(pkg, i);
      labelBuffer[i++] = ':';
      i = copyAscii(name, i);
      codedOut.writeByteArray(field, labelBuffer, 0, i);
    }

    private int copyAscii(String s, int offset) {
      System.arraycopy(StringUnsafe.getInternalStringBytes(s), 0, labelBuffer, offset, s.length());
      return offset + s.length();
    }

    @Override
    public void write(int value) {
      hasher.putByte((byte) value);
    }

    @Override
    public void write(byte[] bytes, int offset, int length) {
      hasher.putBytes(bytes, offset, length);
    }
  }
}
