// Copyright 2018 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.analysis.starlark;

import static com.google.devtools.build.lib.analysis.starlark.FunctionTransitionUtil.applyAndValidate;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.BuildOptionsView;
import com.google.devtools.build.lib.analysis.config.StarlarkDefinedConfigTransition;
import com.google.devtools.build.lib.analysis.config.transitions.SplitTransition;
import com.google.devtools.build.lib.analysis.config.transitions.TransitionFactory;
import com.google.devtools.build.lib.events.EventHandler;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.AttributeMap;
import com.google.devtools.build.lib.packages.AttributeTransitionData;
import com.google.devtools.build.lib.packages.ConfiguredAttributeMapper;
import com.google.devtools.build.lib.packages.StructImpl;
import com.google.devtools.build.lib.packages.StructProvider;
import com.google.devtools.build.lib.starlarkbuildapi.SplitTransitionProviderApi;
import com.google.devtools.build.lib.util.HashCodes;
import java.lang.ref.WeakReference;
import java.util.LinkedHashMap;
import java.util.Map;
import javax.annotation.Nullable;
import net.starlark.java.eval.Printer;
import net.starlark.java.eval.Starlark.InvalidStarlarkValueException;
import net.starlark.java.eval.StarlarkSemantics;

/**
 * This class implements {@link TransitionFactory} to provide a starlark-defined transition that
 * rules can apply to their dependencies' configurations. This transition has access to (1) the map
 * of the current configuration's build settings and (2) the configured attributes of the given rule
 * (not its dependencies').
 *
 * <p>For starlark defined rule class transitions, see {@link StarlarkRuleTransitionProvider}.
 *
 * <p>TODO(bazel-team): Consider allowing dependency-typed attributes to actually return providers
 * instead of just labels (see {@code StarlarkAttributesCollection#addAttribute}).
 */
public class StarlarkAttributeTransitionProvider
    implements TransitionFactory<AttributeTransitionData>, SplitTransitionProviderApi {

  public static final String ERROR_MESSAGE_FOR_NO_ATTR =
      "No attribute '%s' in attr. Make sure you declared a rule attribute with this name.";

  private final StarlarkDefinedConfigTransition starlarkDefinedConfigTransition;

  // Only the declaration and whether this is an exec transition affect the set
  // of referenced settings. Avoid retaining or comparing configured attributes.
  @Nullable private transient volatile Object settingsKey;
  @Nullable private final ImmutableList<String> attributeFields;

  public StarlarkAttributeTransitionProvider(
      StarlarkDefinedConfigTransition starlarkDefinedConfigTransition) {
    this.starlarkDefinedConfigTransition = starlarkDefinedConfigTransition;
    this.attributeFields =
        starlarkDefinedConfigTransition
                    instanceof StarlarkDefinedConfigTransition.RegularTransition t
                && !t.isExecTransition()
            ? t.getAttributeFields()
            : null;
  }

  @VisibleForTesting
  public StarlarkDefinedConfigTransition getStarlarkDefinedConfigTransitionForTesting() {
    return starlarkDefinedConfigTransition;
  }

  @Override
  public int hashCode() {
    return starlarkDefinedConfigTransition.hashCode();
  }

  @Override
  public boolean equals(Object obj) {
    return obj instanceof StarlarkAttributeTransitionProvider other
        && getClass() == obj.getClass()
        && starlarkDefinedConfigTransition.equals(other.starlarkDefinedConfigTransition);
  }

  @Override
  public SplitTransition create(AttributeTransitionData data) {
    return createWithScopeDetails(data, StarlarkBuildSettingsDetailsValue.EMPTY);
  }

  /**
   * Creates a {@link FunctionSplitTransition} with the given scope details. Only the exec
   * transition reads them, see {@link
   * com.google.devtools.build.lib.analysis.config.StarlarkExecTransitionLoader.StarlarkExecTransitionProvider}.
   */
  protected SplitTransition createWithScopeDetails(
      AttributeTransitionData data, StarlarkBuildSettingsDetailsValue scopeDetails) {
    AttributeMap attributeMap = data.attributes();
    Preconditions.checkArgument(
        attributeMap == null || attributeMap instanceof ConfiguredAttributeMapper);
    // TODO(bazel-team): consider caching transition instances to save CPU time, similar to what's
    // done in StarlarkRuleTransitionProvider. This could benefit builds that apply transitions over
    // many build graph edges.
    return new FunctionSplitTransition(
        starlarkDefinedConfigTransition, (ConfiguredAttributeMapper) attributeMap, scopeDetails);
  }

  private Map<String, Object> attributesForTransition(@Nullable ConfiguredAttributeMapper mapper) {
    if (mapper == null) {
      return ImmutableMap.of();
    }
    if (attributeFields == null) {
      return allAttributes(mapper);
    }
    if (attributeFields.isEmpty()) {
      return ImmutableMap.of();
    }
    // Private names may refer to several different native spellings. Restrict the
    // projection to public scalars that have the same representation in Starlark.
    ImmutableMap.Builder<String, Object> values = ImmutableMap.builder();
    for (String name : attributeFields) {
      if (name.isEmpty() || name.startsWith("_")) {
        return allAttributes(mapper);
      }
      var attribute = mapper.getAttributeDefinition(name);
      if (attribute == null || !attribute.getPublicName().equals(name)) {
        return allAttributes(mapper);
      }
      Object value = mapper.get(name, attribute.getType());
      if (!(value instanceof String || value instanceof Boolean)) {
        return allAttributes(mapper);
      }
      values.put(name, value);
    }
    return values.buildOrThrow();
  }

  private static Map<String, Object> allAttributes(ConfiguredAttributeMapper mapper) {
    Map<String, Object> attributes = new LinkedHashMap<>();
    for (String name : mapper.getAttributeNames()) {
      Object value = mapper.get(name, mapper.getAttributeType(name));
      try {
        attributes.put(Attribute.getStarlarkName(name), Attribute.valueToStarlark(value));
      } catch (InvalidStarlarkValueException e) {
        // Some native rule attributes cannot be represented in Starlark.
      }
    }
    return attributes;
  }

  public boolean allowImmutableFlagChanges() {
    return false;
  }

  public boolean isExecTransitionProvider() {
    return false;
  }

  @Override
  public TransitionType transitionType() {
    return TransitionType.ATTRIBUTE;
  }

  @Override
  public boolean isSplit() {
    return true;
  }

  @Override
  public void repr(Printer printer, StarlarkSemantics semantics) {
    printer.append("<transition object>");
  }

  final class FunctionSplitTransition extends StarlarkTransition implements SplitTransition {
    private final StructImpl attrObject;
    private final StarlarkBuildSettingsDetailsValue scopeDetails;
    private final int hashCode;
    private transient volatile WeakReference<StructImpl> equalAttributes;

    private FunctionSplitTransition(
        StarlarkDefinedConfigTransition starlarkDefinedConfigTransition,
        ConfiguredAttributeMapper attributeMap,
        StarlarkBuildSettingsDetailsValue scopeDetails) {
      super(starlarkDefinedConfigTransition);
      this.scopeDetails = scopeDetails;

      attrObject =
          StructProvider.STRUCT.create(
              attributesForTransition(attributeMap), ERROR_MESSAGE_FOR_NO_ATTR);
      this.hashCode = computeHashCode();
    }

    private FunctionSplitTransition(
        FunctionSplitTransition original, StarlarkBuildSettingsDetailsValue scopeDetails) {
      super(starlarkDefinedConfigTransition);
      this.attrObject = original.attrObject;
      this.scopeDetails = scopeDetails;
      this.hashCode = computeHashCode();
    }

    @Override
    public Object settingsCacheKey() {
      Object key = settingsKey;
      if (key == null) {
        // DynamicCodec also takes this path after restoring a provider. Concurrent misses can
        // compute the same set of declared settings under different keys.
        key = new Object();
        settingsKey = key;
      }
      return key;
    }

    private int computeHashCode() {
      int hash = HashCodes.MULTIPLIER * attrObject.hashCode() + super.hashCode();
      return HashCodes.MULTIPLIER * hash + System.identityHashCode(scopeDetails);
    }

    @Override
    public StarlarkTransition withAdditionalScopeDetails(
        StarlarkBuildSettingsDetailsValue scopeDetails) {
      return new FunctionSplitTransition(this, this.scopeDetails.union(scopeDetails));
    }

    /**
     * @return the post-transition build options or a clone of the original build options if an
     *     error was encountered during transition application/validation.
     */
    @Override
    public final ImmutableMap<String, BuildOptions> split(
        BuildOptionsView buildOptionsView, EventHandler eventHandler) throws InterruptedException {
      // Starlark transitions already have logic to enforce they only access declared inputs and
      // outputs. Rather than complicate BuildOptionsView with more access points to BuildOptions,
      // we just use the original BuildOptions and trust the transition's enforcement logic.
      BuildOptions buildOptions = buildOptionsView.underlying();
      ImmutableMap<String, BuildOptions> res =
          applyAndValidate(
              buildOptions,
              starlarkDefinedConfigTransition,
              allowImmutableFlagChanges(),
              isExecTransitionProvider(),
              attrObject,
              eventHandler,
              scopeDetails);
      if (res == null) {
        return ImmutableMap.of("error", buildOptions.clone());
      }
      return res;
    }

    @Override
    public boolean isExecTransition() {
      return isExecTransitionProvider();
    }

    @Override
    public boolean equals(Object object) {
      if (object == this) {
        return true;
      }
      if (!(object instanceof FunctionSplitTransition other)) {
        return false;
      }
      return scopeDetails == other.scopeDetails
          && super.equals(other)
          && hasSameAttributes(other.attrObject);
    }

    // A mapper can produce hundreds of edges that all probe the same cache entry.
    // Only memoize success for immutable structs, without retaining another target.
    private boolean hasSameAttributes(StructImpl other) {
      WeakReference<StructImpl> previous = equalAttributes;
      if (attrObject == other || (previous != null && previous.refersTo(other))) {
        return true;
      }
      if (!attrObject.equals(other)) {
        return false;
      }
      if (attrObject.isImmutable() && other.isImmutable()) {
        equalAttributes = new WeakReference<>(other);
      }
      return true;
    }

    @Override
    public int hashCode() {
      return hashCode;
    }
  }
}
