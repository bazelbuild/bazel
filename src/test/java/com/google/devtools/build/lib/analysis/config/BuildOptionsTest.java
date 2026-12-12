// Copyright 2009 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.analysis.config;

import static com.google.common.collect.MoreCollectors.onlyElement;
import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Lists;
import com.google.devtools.build.lib.analysis.config.BuildOptions.MapBackedChecksumCache;
import com.google.devtools.build.lib.analysis.config.BuildOptions.OptionsChecksumCache;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.devtools.common.options.Converters.CommaSeparatedOptionListConverter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDefinition;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.OptionsParser;
import com.google.protobuf.ByteString;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import net.starlark.java.eval.StarlarkInt;
import net.starlark.java.eval.StarlarkList;
import org.junit.Test;
import org.junit.runner.RunWith;

/**
 * A test for {@link BuildOptions}.
 *
 * <p>Currently this tests native options and Starlark options completely separately since these two
 * types of options do not interact. In the future when we begin to migrate native options to
 * Starlark options, the format of this test class will need to accommodate that overlap.
 */
@RunWith(TestParameterInjector.class)
public final class BuildOptionsTest {

  /** Extra options for this test. */
  @OptionsClass
  public abstract static class DummyTestOptions extends FragmentOptions {
    public DummyTestOptions() {}

    @Option(
        name = "str_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "defVal")
    public abstract String getStrOption();

    public abstract void setStrOption(String value);

    @Option(
        name = "another_str_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "defVal")
    public abstract String getAnotherStrOption();

    @Option(
        name = "bool_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "false")
    public abstract boolean getBoolOption();

    @Option(
        name = "list_option",
        converter = CommaSeparatedOptionListConverter.class,
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "null")
    public abstract List<String> getListOption();

    @Option(
        name = "null_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "null")
    public abstract String getNullOption();

    @Option(
        name = "accumulating_option",
        allowMultiple = true,
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "null")
    public abstract List<String> getAccumulatingOption();

    @Option(
        name = "dummy_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "internal_default",
        implicitRequirements = {"--implicit_option=set_implicitly"})
    public abstract String getDummyOption();

    @Option(
        name = "implicit_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "implicit_default")
    public abstract String getImplicitOption();
  }

  /** Extra options for this test. */
  @OptionsClass
  public abstract static class SecondDummyTestOptions extends FragmentOptions {
    @Option(
        name = "second_str_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "defVal")
    public abstract String getStrOption();
  }

  /** Extra non-fragment options for this test. */
  @OptionsClass
  public abstract static class DummyNonFragmentOptions extends OptionsBase {
    public DummyNonFragmentOptions() {}

    @Option(
        name = "non_fragment_str_option",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "defVal")
    public abstract String getStrOption();

    public abstract void setStrOption(String value);
  }

  private static final ImmutableList<Class<? extends FragmentOptions>> BUILD_CONFIG_OPTIONS =
      ImmutableList.of(DummyTestOptions.class);

  @Test
  public void starlarkOptionCoverageDependsOnBothOptionsAndSourceLabels() {
    Label a = Label.parseCanonicalUnchecked("//flags:a");
    Label b = Label.parseCanonicalUnchecked("//flags:b");
    Label c = Label.parseCanonicalUnchecked("//flags:c");
    BuildOptions options = BuildOptions.of(ImmutableMap.of(a, "on", b, "off"));
    ImmutableSet<Label> labels = ImmutableSet.of(a, b);
    assertThat(options.starlarkOptionsCoveredBy(labels)).isTrue();
    assertThat(options.starlarkOptionsCoveredBy(ImmutableSet.of(a, c))).isFalse();
    assertThat(options.starlarkOptionsCoveredBy(labels)).isTrue();
    BuildOptions changed = options.toBuilder().addStarlarkOption(c, "on").build();
    assertThat(changed.starlarkOptionsCoveredBy(labels)).isFalse();
    assertThat(changed.starlarkOptionsCoveredBy(ImmutableSet.of(a, b, c))).isTrue();
  }

  @Test
  public void optionSetCaching() {
    BuildOptions a =
        BuildOptions.of(
            BUILD_CONFIG_OPTIONS,
            OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build());
    BuildOptions b =
        BuildOptions.of(
            BUILD_CONFIG_OPTIONS,
            OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build());
    // The cache keys of the OptionSets must be equal even if these are
    // different objects, if they were created with the same options (no options in this case).
    assertThat(b.toString()).isEqualTo(a.toString());
    assertThat(b.checksum()).isEqualTo(a.checksum());
    assertThat(a).isEqualTo(b);
  }

  @Test
  public void optionsEquality() throws Exception {
    String[] options1 = new String[] {"--str_option=foo"};
    String[] options2 = new String[] {"--str_option=bar"};
    // Distinct instances with the same values are equal:
    assertThat(BuildOptions.of(BUILD_CONFIG_OPTIONS, options1))
        .isEqualTo(BuildOptions.of(BUILD_CONFIG_OPTIONS, options1));
    // Same fragments, different values aren't equal:
    assertThat(
            BuildOptions.of(BUILD_CONFIG_OPTIONS, options1)
                .equals(BuildOptions.of(BUILD_CONFIG_OPTIONS, options2)))
        .isFalse();
    // Same values, different fragments aren't equal:
    assertThat(
            BuildOptions.of(BUILD_CONFIG_OPTIONS, options1)
                .equals(
                    BuildOptions.of(
                        ImmutableList.of(DummyTestOptions.class, SecondDummyTestOptions.class),
                        options1)))
        .isFalse();
  }

  @Test
  public void checksumOfChangedClone(@TestParameter boolean viaOptionDefinition) throws Exception {
    var options = BuildOptions.of(BUILD_CONFIG_OPTIONS, "--str_option=foo");
    var checksum = options.checksum();

    var clone = options.clone();
    assertThat(clone.checksum()).isEqualTo(checksum);
    var fragment = clone.get(DummyTestOptions.class);
    if (viaOptionDefinition) {
      OptionDefinition.getOptionDefinitions(DummyTestOptions.class).stream()
          .filter(def -> def.getOptionName().equals("str_option"))
          .collect(onlyElement())
          .setValue(fragment, "bar");
    } else {
      fragment.setStrOption("bar");
    }
    var changed = BuildOptions.builder().merge(clone).build();

    assertThat(options.checksum()).isEqualTo(checksum);
    assertThat(changed.checksum())
        .isEqualTo(BuildOptions.of(BUILD_CONFIG_OPTIONS, "--str_option=bar").checksum());
  }

  @Test
  public void checksumOfCloneReusesFragmentDigests() throws Exception {
    var options = BuildOptions.of(BUILD_CONFIG_OPTIONS, "--str_option=foo");
    var checksum = options.checksum();
    var digest = options.get(DummyTestOptions.class).checksum();

    var clone = options.toBuilder().build();
    var fragment = clone.get(DummyTestOptions.class);
    fragment.setStrOption(fragment.getStrOption());

    assertThat(fragment.checksum()).isSameInstanceAs(digest);
    assertThat(clone.checksum()).isEqualTo(checksum);
  }

  @Test
  public void hexChecksum_fragmentOptions() throws Exception {
    var options1 = Options.parse(DummyTestOptions.class, "--str_option=foo").getOptions();
    var options2 = Options.parse(DummyTestOptions.class, "--str_option=foo").getOptions();
    var options3 = Options.parse(DummyTestOptions.class, "--str_option=bar").getOptions();

    assertThat(FragmentOptions.hexChecksum(options1))
        .isEqualTo(FragmentOptions.hexChecksum(options2));
    assertThat(FragmentOptions.hexChecksum(options1))
        .isNotEqualTo(FragmentOptions.hexChecksum(options3));

    options1.setStrOption("bar");
    assertThat(FragmentOptions.hexChecksum(options1))
        .isEqualTo(FragmentOptions.hexChecksum(options3));
  }

  @Test
  public void hexChecksum_nonFragmentOptions() throws Exception {
    var options1 =
        Options.parse(DummyNonFragmentOptions.class, "--non_fragment_str_option=foo").getOptions();
    var options2 =
        Options.parse(DummyNonFragmentOptions.class, "--non_fragment_str_option=foo").getOptions();
    var options3 =
        Options.parse(DummyNonFragmentOptions.class, "--non_fragment_str_option=bar").getOptions();

    assertThat(FragmentOptions.hexChecksum(options1))
        .isEqualTo(FragmentOptions.hexChecksum(options2));
    assertThat(FragmentOptions.hexChecksum(options1))
        .isNotEqualTo(FragmentOptions.hexChecksum(options3));

    options1.setStrOption("bar");
    assertThat(FragmentOptions.hexChecksum(options1))
        .isEqualTo(FragmentOptions.hexChecksum(options3));
  }

  @Test
  public void serialization(@TestParameter boolean useSharedValues) throws Exception {
    var tester =
        new SerializationTester(
            BuildOptions.of(makeOptionsClassBuilder().build(), "--str_option=foo"),
            BuildOptions.of(makeOptionsClassBuilder().build(), "--str_option=bar"),
            BuildOptions.of(makeOptionsClassBuilder().add(SecondDummyTestOptions.class).build()),
            BuildOptions.of(
                makeOptionsClassBuilder().add(SecondDummyTestOptions.class).build(),
                "--str_option=foo",
                "--second_str_option=baz",
                "--another_str_option=bar"),
            BuildOptions.builder()
                .addStarlarkOption(Label.parseCanonicalUnchecked("//custom:flag"), "hello")
                .build());

    if (useSharedValues) {
      tester.makeMemoizingAndAllowFutureBlocking(true);
      tester.addCodec(BuildOptions.valueSharingCodec());
    } else {
      tester.addDependency(OptionsChecksumCache.class, new MapBackedChecksumCache());
    }

    tester.runTests();
  }

  private static ImmutableList.Builder<Class<? extends FragmentOptions>> makeOptionsClassBuilder() {
    return ImmutableList.<Class<? extends FragmentOptions>>builder().addAll(BUILD_CONFIG_OPTIONS);
  }

  @Test
  public void serialize_primeFails_throws() throws Exception {
    OptionsChecksumCache failToPrimeCache =
        new OptionsChecksumCache() {
          @Override
          public BuildOptions getOptions(String checksum) {
            throw new UnsupportedOperationException();
          }

          @Override
          public boolean prime(BuildOptions options) {
            return false;
          }
        };
    BuildOptions options = BuildOptions.of(BUILD_CONFIG_OPTIONS);
    ObjectCodecs codecs =
        new ObjectCodecs(
            ImmutableClassToInstanceMap.of(OptionsChecksumCache.class, failToPrimeCache));
    assertThrows(SerializationException.class, () -> codecs.serialize(options));
  }

  @Test
  public void deserialize_unprimedCache_throws() throws Exception {
    BuildOptions options = BuildOptions.of(BUILD_CONFIG_OPTIONS);

    ObjectCodecs codecs =
        new ObjectCodecs(
            ImmutableClassToInstanceMap.of(
                OptionsChecksumCache.class, new MapBackedChecksumCache()));
    ByteString bytes = codecs.serialize(options);
    assertThat(bytes).isNotNull();

    // Different checksum cache than the one used for serialization, and it has not been primed.
    ObjectCodecs notPrimed =
        new ObjectCodecs(
            ImmutableClassToInstanceMap.of(
                OptionsChecksumCache.class, new MapBackedChecksumCache()));
    Exception e = assertThrows(SerializationException.class, () -> notPrimed.deserialize(bytes));
    assertThat(e).hasMessageThat().contains(options.checksum());
  }

  @Test
  public void deserialize_primedCache_returnsPrimedInstance() throws Exception {
    BuildOptions options = BuildOptions.of(BUILD_CONFIG_OPTIONS);

    ObjectCodecs codecs =
        new ObjectCodecs(
            ImmutableClassToInstanceMap.of(
                OptionsChecksumCache.class, new MapBackedChecksumCache()));
    ByteString bytes = codecs.serialize(options);
    assertThat(bytes).isNotNull();

    // Different checksum cache than the one used for serialization, but it has been primed.
    OptionsChecksumCache checksumCache = new MapBackedChecksumCache();
    assertThat(checksumCache.prime(options)).isTrue();
    ObjectCodecs primed =
        new ObjectCodecs(ImmutableClassToInstanceMap.of(OptionsChecksumCache.class, checksumCache));
    assertThat(primed.deserialize(bytes)).isSameInstanceAs(options);
  }

  @Test
  public void testMultiValueOptionImmutability() {
    BuildOptions options =
        BuildOptions.of(
            BUILD_CONFIG_OPTIONS,
            OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build());
    DummyTestOptions dummyTestOptions = options.get(DummyTestOptions.class);
    assertThrows(
        UnsupportedOperationException.class,
        () -> dummyTestOptions.getAccumulatingOption().add("foo"));
  }

  @Test
  public void parsingResultMatch() throws Exception {
    BuildOptions original =
        BuildOptions.of(BUILD_CONFIG_OPTIONS, "--str_option=foo", "--bool_option");

    OptionsParser matchingParser =
        OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build();
    matchingParser.parse("--str_option=foo", "--bool_option");

    OptionsParser notMatchingParser =
        OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build();
    notMatchingParser.parse("--str_option=foo", "--nobool_option");

    assertThat(original.matches(matchingParser)).isTrue();
    assertThat(original.matches(notMatchingParser)).isFalse();
  }

  @Test
  public void parsingResultMatchStarlark() throws Exception {
    BuildOptions original =
        BuildOptions.builder()
            .addStarlarkOption(Label.parseCanonicalUnchecked("//custom:flag"), "hello")
            .build();

    OptionsParser matchingParser =
        OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build();
    matchingParser.setStarlarkOptions(ImmutableMap.of("//custom:flag", "hello"), ImmutableSet.of());

    OptionsParser notMatchingParser =
        OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build();
    notMatchingParser.setStarlarkOptions(
        ImmutableMap.of("//custom:flag", "foo"), ImmutableSet.of());

    assertThat(original.matches(matchingParser)).isTrue();
    assertThat(original.matches(notMatchingParser)).isFalse();
  }

  @Test
  public void parsingResultMatchMissingFragment() throws Exception {
    BuildOptions original = BuildOptions.of(BUILD_CONFIG_OPTIONS, "--str_option=foo");

    ImmutableList<Class<? extends FragmentOptions>> fragmentClasses =
        ImmutableList.of(DummyTestOptions.class, SecondDummyTestOptions.class);

    OptionsParser parser = OptionsParser.builder().optionsClasses(fragmentClasses).build();
    parser.parse("--str_option=foo", "--second_str_option=bar");

    assertThat(original.matches(parser)).isTrue();
  }

  @Test
  public void parsingResultMatchEmptyNativeMatch() throws Exception {
    BuildOptions original = BuildOptions.of(BUILD_CONFIG_OPTIONS, "--str_option=foo");

    ImmutableList<Class<? extends FragmentOptions>> fragmentClasses =
        ImmutableList.of(DummyTestOptions.class, SecondDummyTestOptions.class);

    OptionsParser parser = OptionsParser.builder().optionsClasses(fragmentClasses).build();
    parser.parse("--second_str_option=bar");

    assertThat(original.matches(parser)).isFalse();
  }

  @Test
  public void parsingResultMatchEmptyNativeMatchWithStarlark() throws Exception {
    BuildOptions original =
        BuildOptions.builder()
            .addStarlarkOption(Label.parseCanonicalUnchecked("//custom:flag"), "hello")
            .build();

    ImmutableList<Class<? extends FragmentOptions>> fragmentClasses =
        ImmutableList.<Class<? extends FragmentOptions>>builder()
            .add(DummyTestOptions.class)
            .add(SecondDummyTestOptions.class)
            .build();

    OptionsParser parser = OptionsParser.builder().optionsClasses(fragmentClasses).build();
    parser.parse("--second_str_option=bar");
    parser.setStarlarkOptions(ImmutableMap.of("//custom:flag", "hello"), ImmutableSet.of());

    assertThat(original.matches(parser)).isTrue();
  }

  @Test
  public void parsingResultMatchStarlarkOptionMissing() throws Exception {
    BuildOptions original =
        BuildOptions.builder()
            .addStarlarkOption(Label.parseCanonicalUnchecked("//custom:flag1"), "hello")
            .build();

    OptionsParser parser = OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build();
    parser.setStarlarkOptions(ImmutableMap.of("//custom:flag2", "foo"), ImmutableSet.of());

    assertThat(original.matches(parser)).isFalse();
  }

  @Test
  public void parsingResultMatchNullOption() throws Exception {
    BuildOptions original = BuildOptions.of(BUILD_CONFIG_OPTIONS);

    OptionsParser parser = OptionsParser.builder().optionsClasses(BUILD_CONFIG_OPTIONS).build();
    parser.parse("--null_option=foo"); // Note: null_option is null by default.

    assertThat(original.matches(parser)).isFalse();
  }

  @Test
  public void nativeOptionsOrderedLexicographically() {
    var options1 = Options.getDefaults(DummyTestOptions.class);
    var options2 = Options.getDefaults(SecondDummyTestOptions.class);

    BuildOptions forward =
        BuildOptions.builder().addFragmentOptions(options1).addFragmentOptions(options2).build();
    BuildOptions backward =
        BuildOptions.builder().addFragmentOptions(options2).addFragmentOptions(options1).build();

    assertThat(forward.getFragmentClasses())
        .isInOrder(BuildOptions.LEXICAL_FRAGMENT_OPTIONS_COMPARATOR);
    assertThat(backward.getFragmentClasses())
        .isInOrder(BuildOptions.LEXICAL_FRAGMENT_OPTIONS_COMPARATOR);
    assertThat(forward.getNativeOptions()).containsExactly(options1, options2).inOrder();
    assertThat(backward.getNativeOptions()).containsExactly(options1, options2).inOrder();
  }

  @Test
  public void starlarkOptionsOrderedByLabel() {
    Label label1 = Label.parseCanonicalUnchecked("//pkg:option1");
    Label label2 = Label.parseCanonicalUnchecked("//pkg:option2");

    BuildOptions forward =
        BuildOptions.builder()
            .addStarlarkOption(label1, true)
            .addStarlarkOption(label2, false)
            .build();
    BuildOptions backward =
        BuildOptions.builder()
            .addStarlarkOption(label2, false)
            .addStarlarkOption(label1, true)
            .build();
    assertThat(forward.getStarlarkOptions()).containsExactly(label1, true, label2, false).inOrder();
    assertThat(backward.getStarlarkOptions())
        .containsExactly(label1, true, label2, false)
        .inOrder();
    assertThat(backward).isEqualTo(forward);
    assertThat(backward.checksum()).isEqualTo(forward.checksum());
  }

  @Test
  public void listAndSetAreDifferent() {
    Label label = Label.parseCanonicalUnchecked("//pkg:option");

    BuildOptions optionsWithList =
        BuildOptions.builder().addStarlarkOption(label, Lists.newArrayList("a")).build();
    BuildOptions optionsWithSet =
        BuildOptions.builder()
            .addStarlarkOption(label, new LinkedHashSet<>(ImmutableList.of("a")))
            .build();

    assertThat(optionsWithList).isNotEqualTo(optionsWithSet);
    assertThat(optionsWithList.checksum()).isNotEqualTo(optionsWithSet.checksum());
  }

  @Test
  public void emptyListDifferentFromListWithEmptyString() {
    Label label = Label.parseCanonicalUnchecked("//pkg:option");

    BuildOptions emptyListOptions =
        BuildOptions.builder().addStarlarkOption(label, new ArrayList<>()).build();
    BuildOptions emptyStringListOptions =
        BuildOptions.builder().addStarlarkOption(label, Lists.newArrayList("")).build();

    assertThat(emptyListOptions).isNotEqualTo(emptyStringListOptions);
    assertThat(emptyListOptions.checksum()).isNotEqualTo(emptyStringListOptions.checksum());
  }

  @Test
  public void emptySetDifferentFromSetWithEmptyString() {
    Label label = Label.parseCanonicalUnchecked("//pkg:option");

    BuildOptions emptySetOptions =
        BuildOptions.builder().addStarlarkOption(label, new LinkedHashSet<>()).build();
    BuildOptions emptyStringSetOptions =
        BuildOptions.builder()
            .addStarlarkOption(label, new LinkedHashSet<>(ImmutableList.of("")))
            .build();

    assertThat(emptySetOptions).isNotEqualTo(emptyStringSetOptions);
    assertThat(emptySetOptions.checksum()).isNotEqualTo(emptyStringSetOptions.checksum());
  }

  @Test
  public void listElementTypesAreDifferent() {
    var label = Label.parseCanonicalUnchecked("//pkg:option");

    var stringListOptions =
        BuildOptions.builder().addStarlarkOption(label, StarlarkList.immutableOf("1")).build();
    var intListOptions =
        BuildOptions.builder()
            .addStarlarkOption(label, StarlarkList.immutableOf(StarlarkInt.of(1)))
            .build();

    assertThat(stringListOptions).isNotEqualTo(intListOptions);
    assertThat(stringListOptions.checksum()).isNotEqualTo(intListOptions.checksum());
  }

  @Test
  public void stringListDifferentFromLabelList() {
    var label = Label.parseCanonicalUnchecked("//pkg:option");

    var stringListOptions =
        BuildOptions.builder()
            .addStarlarkOption(label, StarlarkList.immutableOf("//pkg:value"))
            .build();
    var labelListOptions =
        BuildOptions.builder()
            .addStarlarkOption(
                label, StarlarkList.immutableOf(Label.parseCanonicalUnchecked("//pkg:value")))
            .build();

    assertThat(stringListOptions).isNotEqualTo(labelListOptions);
    assertThat(stringListOptions.checksum()).isNotEqualTo(labelListOptions.checksum());
  }

  @Test
  public void listElementBoundariesAreDifferent() {
    var label = Label.parseCanonicalUnchecked("//pkg:option");

    var oneElementOptions =
        BuildOptions.builder().addStarlarkOption(label, Lists.newArrayList("a, b")).build();
    var twoElementOptions =
        BuildOptions.builder().addStarlarkOption(label, Lists.newArrayList("a", "b")).build();

    assertThat(oneElementOptions).isNotEqualTo(twoElementOptions);
    assertThat(oneElementOptions.checksum()).isNotEqualTo(twoElementOptions.checksum());
  }
}
