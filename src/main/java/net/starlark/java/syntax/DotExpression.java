// Copyright 2014 The Bazel Authors. All rights reserved.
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
package net.starlark.java.syntax;

import com.google.common.collect.ImmutableMap;
import javax.annotation.Nullable;

/** Syntax node for a dot expression. e.g. obj.field, but not obj.method() */
public final class DotExpression extends Expression {

  private final Expression object;
  private final int dotOffset;
  // This Identifier's `binding` is left null by the resolver.
  private final Identifier field;

  private record Layout(ImmutableMap<String, Integer> fields, int index) {}

  @Nullable private transient Layout layout;

  /** Returns the offset of this field, or -1 if the supplied schema lacks it. */
  public int fieldIndex(ImmutableMap<String, Integer> fields) {
    // Only the immutable schema and offset are shared. A racing writer may change which
    // layout we remember, but the identity check always precedes use of its offset.
    Layout cached = layout;
    if (cached != null && cached.fields() == fields) {
      return cached.index();
    }
    Integer i = fields.get(field.getName());
    if (i == null) {
      return -1;
    }
    if (cached == null) {
      layout = new Layout(fields, i);
    }
    return i;
  }

  DotExpression(FileLocations locs, Expression object, int dotOffset, Identifier field) {
    super(locs);
    this.object = object;
    this.dotOffset = dotOffset;
    this.field = field;
  }

  public Expression getObject() {
    return object;
  }

  public Identifier getField() {
    return field;
  }

  @Override
  public int getStartOffset() {
    return object.getStartOffset();
  }

  @Override
  public int getEndOffset() {
    return field.getEndOffset();
  }

  public Location getDotLocation() {
    return locs.getLocation(dotOffset);
  }

  @Override
  public void accept(NodeVisitor visitor) {
    visitor.visit(this);
  }
}
