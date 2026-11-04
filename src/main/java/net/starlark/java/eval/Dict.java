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

package net.starlark.java.eval;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Maps;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.function.BiConsumer;
import javax.annotation.Nullable;
import net.starlark.java.annot.Param;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.eval.Dict.MapBackedDict;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.TypeConstructor;
import net.starlark.java.syntax.Types;

/**
 * A Dict is a Starlark dictionary (dict), a mapping from keys to values.
 *
 * <p>Dicts are iterable in both Java and Starlark; the iterator yields successive keys.
 *
 * <p>Starlark operations on dicts, including element update {@code dict[k]=v} and the {@code
 * update} and {@code setdefault} methods, may insert arbitrary Starlark values as dict keys/values,
 * regardless of the type argument used to reference the dict from Java code. Therefore, as long as
 * a dict is mutable, Java code should refer to it only through a type such as {@code Dict<Object,
 * Object>} or {@code Dict<?, ?>} to avoid undermining the type-safety of the Java application. Once
 * the dict becomes frozen, it is safe to {@link #cast} it to a more specific type that accurately
 * reflects its entries, such as {@code Dict<String, StarlarkInt>}.
 *
 * <p>The following Dict methods, defined by the {@link Map} interface, are not supported. Use the
 * corresponding methods with "entry" in their name; they may report mutation failure by throwing a
 * checked exception:
 *
 * <pre>
 * void clear()         -- use clearEntries
 * V put(K, V)          -- use putEntry
 * void putAll(Map)     -- use putEntries
 * V remove(Object key) -- use pop
 * </pre>
 */
@StarlarkBuiltin(
    name = "dict",
    category = "core",
    doc =
        "dict is a built-in type representing an associative mapping or <i>dictionary</i>. A"
            + " dictionary supports indexing using <code>d[k]</code> and key membership testing"
            + " using <code>k in d</code>; both operations take constant time. Unfrozen"
            + " dictionaries are mutable, and may be updated by assigning to <code>d[k]</code> or"
            + " by calling certain methods. Dictionaries are iterable; iteration yields the"
            + " sequence of keys in insertion order. Iteration order is unaffected by updating the"
            + " value associated with an existing key, but is affected by removing then reinserting"
            + " a key.\n"
            + "<pre>d = {0: \"x\", 2: \"z\", 1: \"y\"}\n"
            + "[k for k in d]  # [0, 2, 1]\n"
            + "d.pop(2)\n"
            + "d[0], d[2] = \"a\", \"b\"\n"
            + "0 in d, \"a\" in d  # (True, False)\n"
            + "[(k, v) for k, v in d.items()]  # [(0, \"a\"), (1, \"y\"), (2, \"b\")]\n"
            + "</pre>\n"
            + "<p>There are four ways to construct a dictionary:\n"
            + "<ol>\n"
            + "<li>A dictionary expression <code>{k: v, ...}</code> yields a new dictionary with"
            + " the specified key/value entries, inserted in the order they appear in the"
            + " expression. Evaluation fails if any two key expressions yield the same value.\n"
            + "<li>A dictionary comprehension <code>{k: v for vars in seq}</code> yields a new"
            + " dictionary into which each key/value pair is inserted in loop iteration order."
            + " Duplicates are permitted: the first insertion of a given key determines its"
            + " position in the sequence, and the last determines its associated value.\n"
            + "<pre class=\"language-python\">\n"
            + "{k: v for k, v in ((\"a\", 0), (\"b\", 1), (\"a\", 2))}  # {\"a\": 2, \"b\": 1}\n"
            + "{i: 2*i for i in range(3)}  # {0: 0, 1: 2, 2: 4}\n"
            + "</pre>\n"
            + "<li>A call to the built-in <a href=\"../globals/all.html#dict\">dict</a> function"
            + " returns a dictionary containing the specified entries, which are inserted in"
            + " argument order, positional arguments before named. As with comprehensions,"
            + " duplicate keys are permitted.\n"
            + "<li>The union expression <code>x | y</code> yields a new dictionary by combining two"
            + " existing dictionaries. If the two dictionaries have a key <code>k</code> in common,"
            + " the right hand side dictionary's value of the key (in other words,"
            + " <code>y[k]</code>) wins. The <code>|=</code> variant of the union operator modifies"
            + " a dictionary in-place. Example:<br><pre class=language-python>d = {\"foo\":"
            + " \"FOO\", \"bar\": \"BAR\"} | {\"foo\": \"FOO2\", \"baz\": \"BAZ\"}\n"
            + "# d == {\"foo\": \"FOO2\", \"bar\": \"BAR\", \"baz\": \"BAZ\"}\n"
            + "d = {\"a\": 1, \"b\": 2}\n"
            + "d |= {\"b\": 3, \"c\": 4}\n"
            + "# d == {\"a\": 1, \"b\": 3, \"c\": 4}</pre></ol>")
public abstract sealed class Dict<K, V>
    implements Map<K, V>,
        StarlarkValue,
        Mutability.Freezable,
        StarlarkIndexable,
        StarlarkIterable<K>
    permits MapBackedDict, CompactImmutableDict {
  public static TypeConstructor getAssociatedTypeConstructor() {
    return Types.DICT_CONSTRUCTOR;
  }

  Dict() {}

  @Override
  public final StarlarkType getStarlarkType(StarlarkSemantics semantics) {
    // TODO(ilist@): store the type for non-homogeneous dicts
    // Current implementation traverses the dict and computes union of all elements - same as most
    // of the native calls. This is correct, but could be expensive.
    if (isEmpty()) {
      return mutability().isFrozen()
          ? Types.dict(Types.NEVER, Types.NEVER)
          : Types.dict(Types.ANY, Types.ANY);
    }
    // Minimize temp allocations, since this method is called frequently.
    var accumulator =
        new BiConsumer<K, V>() {
          @Nullable StarlarkType firstKeyType;
          @Nullable ImmutableSet.Builder<StarlarkType> keyTypes;
          @Nullable StarlarkType firstValueType;
          @Nullable ImmutableSet.Builder<StarlarkType> valueTypes;

          @Override
          public void accept(K k, V v) {
            StarlarkType kt = Starlark.getStarlarkTypePropagatingStackOverflow(k, semantics);
            if (keyTypes != null) {
              keyTypes.add(kt);
            } else if (firstKeyType == null) {
              firstKeyType = kt;
            } else if (!kt.equals(firstKeyType)) {
              keyTypes = ImmutableSet.builder();
              keyTypes.add(firstKeyType);
              keyTypes.add(kt);
            }

            StarlarkType vt = Starlark.getStarlarkTypePropagatingStackOverflow(v, semantics);
            if (valueTypes != null) {
              valueTypes.add(vt);
            } else if (firstValueType == null) {
              firstValueType = vt;
            } else if (!vt.equals(firstValueType)) {
              valueTypes = ImmutableSet.builder();
              valueTypes.add(firstValueType);
              valueTypes.add(vt);
            }
          }
        };
    forEach(accumulator);
    return Types.dict(
        accumulator.keyTypes == null
            ? accumulator.firstKeyType
            : Types.union(accumulator.keyTypes.build()),
        accumulator.valueTypes == null
            ? accumulator.firstValueType
            : Types.union(accumulator.valueTypes.build()));
  }

  /**
   * Takes ownership of the supplied LinkedHashMap and returns a new Dict that wraps it. The caller
   * must not subsequently modify the map, but the Dict may do so.
   */
  static <K, V> Dict<K, V> wrap(@Nullable Mutability mu, LinkedHashMap<K, V> contents) {
    if (mu == null) {
      mu = Mutability.IMMUTABLE;
    }
    if (mu == Mutability.IMMUTABLE && contents.isEmpty()) {
      return empty();
    }

    // TODO: b/507408768 - Can we get Mutability.IMMUTABLE here? If so, consider ImmutableDict.
    return new MutableDict<>(mu, contents);
  }

  @Override
  public final boolean isEmpty() {
    return size() == 0;
  }

  @Override
  public final boolean truth() {
    return !isEmpty();
  }

  @Override
  public final boolean isImmutable() {
    return mutability().isFrozen();
  }

  @Override
  public boolean isAcyclic() {
    return isEmpty();
  }

  @Override
  public abstract boolean updateIteratorCount(int delta);

  @Override
  public final void checkHashable() throws EvalException {
    // Even a frozen dict is unhashable.
    throw Starlark.errorf("unhashable type: 'dict'");
  }

  @StarlarkMethod(
      name = "get",
      doc =
          "Returns the value for <code>key</code> if <code>key</code> is in the dictionary, "
              + "else <code>default</code>. If <code>default</code> is not given, it defaults to "
              + "<code>None</code>, so that this method never throws an error.",
      parameters = {
        @Param(name = "key", doc = "The key to look for."),
        @Param(
            name = "default",
            defaultValue = "None",
            named = true,
            doc = "The default value to use (instead of None) if the key is not found.")
      },
      useStarlarkThread = true)
  // TODO(adonovan): This method is named get2 as a temporary workaround for a bug in
  // StarlarkAnnotations.getStarlarkMethod. The two 'get' methods cause it to get
  // confused as to which one has the annotation. Fix it and remove "2" suffix.
  public final Object get2(Object key, Object defaultValue, StarlarkThread thread)
      throws EvalException {
    Object v = get(key);
    if (v != null) {
      return v;
    }

    // This statement is executed for its effect, which is to throw "unhashable"
    // if key is unhashable, instead of returning defaultValue.
    // I think this is a bug: the correct behavior is simply 'return defaultValue'.
    // See https://github.com/bazelbuild/starlark/issues/65.
    containsKey(thread.getSemantics(), key);

    return defaultValue;
  }

  @StarlarkMethod(
      name = "pop",
      doc =
          "Removes a <code>key</code> from the dict, and returns the associated value. "
              + "If no entry with that key was found, remove nothing and return the specified "
              + "<code>default</code> value; if no default value was specified, fail instead.",
      parameters = {
        @Param(name = "key", doc = "The key."),
        @Param(
            name = "default",
            defaultValue = "unbound",
            named = true,
            doc = "a default value if the key is absent."),
      },
      useStarlarkThread = true)
  public abstract Object pop(Object key, Object defaultValue, StarlarkThread thread)
      throws EvalException;

  @StarlarkMethod(
      name = "popitem",
      doc =
          "Remove and return the first <code>(key, value)</code> pair from the dictionary. "
              + "<code>popitem</code> is useful to destructively iterate over a dictionary, "
              + "as often used in set algorithms. "
              + "If the dictionary is empty, the <code>popitem</code> call fails.")
  public abstract Tuple popitem() throws EvalException;

  @StarlarkMethod(
      name = "setdefault",
      doc =
          "If <code>key</code> is in the dictionary, return its value. "
              + "If not, insert key with a value of <code>default</code> "
              + "and return <code>default</code>. "
              + "<code>default</code> defaults to <code>None</code>.",
      parameters = {
        @Param(name = "key", doc = "The key."),
        @Param(
            name = "default",
            defaultValue = "None",
            named = true,
            doc = "a default value if the key is absent."),
      })
  public abstract V setdefault(K key, V defaultValue) throws EvalException;

  @StarlarkMethod(
      name = "update",
      doc =
          "Updates the dictionary first with the optional positional argument, <code>pairs</code>, "
              + " then with the optional keyword arguments\n"
              + "If the positional argument is present, it must be a dict, iterable, or None.\n"
              + "If it is a dict, then its key/value pairs are inserted into this dict. "
              + "If it is an iterable, it must provide a sequence of pairs (or other iterables "
              + "of length 2), each of which is treated as a key/value pair to be inserted.\n"
              + "Each keyword argument <code>name=value</code> causes the name/value "
              + "pair to be inserted into this dict.",
      parameters = {
        @Param(
            name = "pairs",
            defaultValue = "[]",
            doc =
                "Either a dictionary or a list of entries. Entries must be tuples or lists with "
                    + "exactly two elements: key, value."),
      },
      extraKeywords = @Param(name = "kwargs", doc = "Dictionary of additional entries."),
      useStarlarkThread = true)
  public final void update(Object pairs, Dict<String, Object> kwargs, StarlarkThread thread)
      throws EvalException {
    Starlark.checkMutable(this);
    @SuppressWarnings("unchecked")
    Dict<Object, Object> dict = (Dict) this; // see class doc comment
    update("update", dict, pairs, kwargs);
  }

  // Common implementation of dict(pairs, **kwargs) and dict.update(pairs, **kwargs).
  static void update(
      String funcname, Dict<Object, Object> dict, Object pairs, Map<String, Object> kwargs)
      throws EvalException {
    if (pairs instanceof Map) { // common case
      dict.putEntries((Map<?, ?>) pairs);
    } else {
      Iterable<?> iterable;
      try {
        iterable = Starlark.toIterable(pairs);
      } catch (EvalException unused) {
        throw Starlark.errorf("in %s, got %s, want iterable", funcname, Starlark.type(pairs));
      }
      int pos = 0;
      for (Object item : iterable) {
        Object[] pair;
        try {
          pair = Starlark.toArray(item);
        } catch (EvalException unused) {
          throw Starlark.errorf(
              "in %s, dictionary update sequence element #%d is not iterable (%s)",
              funcname, pos, Starlark.type(item));
        }
        if (pair.length != 2) {
          throw Starlark.errorf(
              "in %s, item #%d has length %d, but exactly two elements are required",
              funcname, pos, pair.length);
        }
        dict.putEntry(pair[0], pair[1]);
        pos++;
      }
    }

    dict.putEntries(kwargs);
  }

  @StarlarkMethod(
      name = "values",
      doc =
          "Returns the list of values:"
              + "<pre class=\"language-python\">"
              + "{2: \"a\", 4: \"b\", 1: \"c\"}.values() == [\"a\", \"b\", \"c\"]</pre>\n",
      useStarlarkThread = true)
  public abstract StarlarkList<?> values0(StarlarkThread thread);

  @StarlarkMethod(
      name = "items",
      doc =
          "Returns the list of key-value tuples:"
              + "<pre class=\"language-python\">"
              + "{2: \"a\", 4: \"b\", 1: \"c\"}.items() == [(2, \"a\"), (4, \"b\"), (1, \"c\")]"
              + "</pre>\n",
      useStarlarkThread = true)
  public abstract StarlarkList<?> items(StarlarkThread thread);

  @StarlarkMethod(
      name = "keys",
      doc =
          "Returns the list of keys:"
              + "<pre class=\"language-python\">{2: \"a\", 4: \"b\", 1: \"c\"}.keys() == [2, 4, 1]"
              + "</pre>\n",
      useStarlarkThread = true)
  public abstract StarlarkList<?> keys(StarlarkThread thread);

  /** Returns an immutable empty dict. */
  public static <K, V> Dict<K, V> empty() {
    return CompactImmutableDict.empty();
  }

  /** Returns a new empty dict with the specified mutability. */
  public static <K, V> Dict<K, V> of(@Nullable Mutability mu) {
    if (mu == null) {
      mu = Mutability.IMMUTABLE;
    }
    if (mu == Mutability.IMMUTABLE) {
      return empty();
    } else {
      return new MutableDict<>(mu, Maps.newLinkedHashMapWithExpectedSize(1));
    }
  }

  /** Returns a new dict with the specified mutability containing the entries of {@code m}. */
  public static <K, V> Dict<K, V> copyOf(@Nullable Mutability mu, Map<? extends K, ? extends V> m) {
    if (mu == null) {
      mu = Mutability.IMMUTABLE;
    }

    if (mu == Mutability.IMMUTABLE) {
      if (m.isEmpty()) {
        return empty();
      }

      if (m instanceof ImmutableMap) {
        m.forEach(
            (k, v) -> {
              Starlark.checkValid(k);
              Starlark.checkValid(v);
            });
        @SuppressWarnings("unchecked")
        ImmutableMap<K, V> immutableMap = (ImmutableMap<K, V>) m;
        return new ImmutableMapBackedDict<>(immutableMap);
      }

      if (m instanceof Dict && ((Dict<?, ?>) m).isImmutable()) {
        @SuppressWarnings("unchecked")
        Dict<K, V> dict = (Dict<K, V>) m;
        return dict;
      }

      m.forEach(
          (k, v) -> {
            Starlark.checkValid(k);
            Starlark.checkValid(v);
          });
      return CompactImmutableDict.copyOf(m);
    } else {
      LinkedHashMap<K, V> linkedHashMap = Maps.newLinkedHashMapWithExpectedSize(m.size());
      m.forEach((k, v) -> linkedHashMap.put(Starlark.checkValid(k), Starlark.checkValid(v)));
      return new MutableDict<>(mu, linkedHashMap);
    }
  }

  /** Returns an immutable dict containing the entries of {@code m}. */
  public static <K, V> Dict<K, V> immutableCopyOf(Map<? extends K, ? extends V> m) {
    return copyOf(null, m);
  }

  /** Returns a new empty Dict.Builder. */
  public static <K, V> Builder<K, V> builder() {
    return new Builder<>();
  }

  /** A reusable builder for Dicts. */
  public static final class Builder<K, V> {
    private final ArrayList<Object> items = new ArrayList<>(); // [k, v, ... k, v]

    /** Adds an entry (k, v) to the builder, overwriting any previous entry with the same key . */
    @CanIgnoreReturnValue
    public Builder<K, V> put(K k, V v) {
      items.add(Starlark.checkValid(k));
      items.add(Starlark.checkValid(v));
      return this;
    }

    /** Adds all the map's entries to the builder. */
    @CanIgnoreReturnValue
    public Builder<K, V> putAll(Map<? extends K, ? extends V> map) {
      items.ensureCapacity(items.size() + 2 * map.size());
      map.forEach(this::put);
      return this;
    }

    /** Returns a new immutable Dict containing the entries added so far. */
    public Dict<K, V> buildImmutable() {
      return build(null);
    }

    /** Returns a new {@link ImmutableKeyTrackingDict} containing the entries added so far. */
    public ImmutableKeyTrackingDict<K, V> buildImmutableWithKeyTracking() {
      return new ImmutableKeyTrackingDict<>(buildImmutableMap());
    }

    /**
     * Returns a new Dict containing the entries added so far. The result has the specified
     * mutability; null means immutable.
     */
    public Dict<K, V> build(@Nullable Mutability mu) {
      if (mu == null || mu == Mutability.IMMUTABLE) {
        if (items.isEmpty()) {
          return empty();
        }
        return CompactImmutableDict.copyOf(buildLinkedHashMap());
      }
      return new MutableDict<>(mu, buildLinkedHashMap());
    }

    private void populateMap(int n, BiConsumer<K, V> mapEntryConsumer) {
      for (int i = 0; i < n; i++) {
        @SuppressWarnings("unchecked")
        K k = (K) items.get(2 * i); // safe
        @SuppressWarnings("unchecked")
        V v = (V) items.get(2 * i + 1); // safe
        mapEntryConsumer.accept(k, v);
      }
    }

    private ImmutableMap<K, V> buildImmutableMap() {
      int n = items.size() / 2;
      ImmutableMap.Builder<K, V> immutableMapBuilder = ImmutableMap.builderWithExpectedSize(n);
      populateMap(n, immutableMapBuilder::put);
      // Respect the desired semantics of Builder#put.
      return immutableMapBuilder.buildKeepingLast();
    }

    private LinkedHashMap<K, V> buildLinkedHashMap() {
      int n = items.size() / 2;
      LinkedHashMap<K, V> map = Maps.newLinkedHashMapWithExpectedSize(n);
      populateMap(n, map::put);
      return map;
    }
  }

  @Override
  public void unsafeShallowFreeze() {
    Mutability.Freezable.checkUnsafeShallowFreezePrecondition(this);
  }

  /**
   * Puts an entry into a dict, after validating that mutation is allowed.
   *
   * @param key the key of the added entry
   * @param value the value of the added entry
   * @throws EvalException if the key is invalid or the dict is frozen
   */
  public abstract void putEntry(K key, V value) throws EvalException;

  /**
   * Puts all the entries from a given map into the dict, after validating that mutation is allowed.
   *
   * @param map the map whose entries are added
   * @throws EvalException if some key is invalid or the dict is frozen
   */
  public abstract <K2 extends K, V2 extends V> void putEntries(Map<K2, V2> map)
      throws EvalException;

  /**
   * Clears the dict.
   *
   * @throws EvalException if the dict is frozen
   */
  @StarlarkMethod(name = "clear", doc = "Remove all items from the dictionary.")
  public abstract void clearEntries() throws EvalException;

  @Override
  public final void repr(Printer printer, StarlarkSemantics semantics) {
    printer.printList(entrySet(), "{", ", ", "}", semantics);
  }

  @Override
  public final String toString() {
    return Starlark.repr(this, StarlarkSemantics.DEFAULT);
  }

  /**
   * Casts a non-null Starlark value {@code x} to a {@code Dict<K, V>} after checking that all keys
   * and values are instances of {@code keyType} and {@code valueType}, respectively. On error, it
   * throws an EvalException whose message includes {@code what}, ideally a string literal, as a
   * description of the role of {@code x}. If x is null, it returns an immutable empty dict.
   */
  public static <K, V> Dict<K, V> cast(Object x, Class<K> keyType, Class<V> valueType, String what)
      throws EvalException {
    Preconditions.checkNotNull(x);
    if (!(x instanceof Dict)) {
      throw Starlark.errorf("got %s for '%s', want dict", Starlark.type(x), what);
    }

    for (Map.Entry<?, ?> e : ((Map<?, ?>) x).entrySet()) {
      if (!keyType.isAssignableFrom(e.getKey().getClass())
          || !valueType.isAssignableFrom(e.getValue().getClass())) {
        // TODO(adonovan): change message to "found <K2, V2> entry",
        // without suggesting that the entire dict is <K2, V2>.
        throw Starlark.errorf(
            "got dict<%s, %s> for '%s', want dict<%s, %s>",
            Starlark.type(e.getKey()),
            Starlark.type(e.getValue()),
            what,
            Starlark.classType(keyType),
            Starlark.classType(valueType));
      }
    }

    @SuppressWarnings("unchecked") // safe
    Dict<K, V> res = (Dict<K, V>) x;
    return res;
  }

  /** Like {@link #cast}, but if x is None, returns an empty Dict. */
  public static <K, V> Dict<K, V> noneableCast(
      Object x, Class<K> keyType, Class<V> valueType, String what) throws EvalException {
    return x == Starlark.NONE ? empty() : cast(x, keyType, valueType, what);
  }

  @Override
  public final Object getIndex(StarlarkSemantics semantics, Object key) throws EvalException {
    Object v = get(key);
    if (v == null) {
      throw Starlark.errorf("key %s not found in dictionary", Starlark.repr(key, semantics));
    }
    return v;
  }

  @Override
  public final boolean containsKey(StarlarkSemantics semantics, Object key) throws EvalException {
    Starlark.checkHashable(key);
    return containsKey(key);
  }

  // disallowed java.util.Map update operations

  // TODO(adonovan): make mutability exception a subclass of (unchecked)
  // UnsupportedOperationException, allowing the primary Dict operations
  // to satisfy the Map operations below in the usual way (like ImmutableMap does).

  @Deprecated // use clearEntries
  @Override
  public final void clear() {
    throw new UnsupportedOperationException();
  }

  @Nullable
  @Deprecated // use putEntry
  @Override
  public final V put(K key, V value) {
    throw new UnsupportedOperationException();
  }

  @Deprecated // use putEntries
  @Override
  public final void putAll(Map<? extends K, ? extends V> map) {
    throw new UnsupportedOperationException();
  }

  @Nullable
  @Deprecated // use pop
  @Override
  public final V remove(Object key) {
    throw new UnsupportedOperationException();
  }

  /** Implementation backed by a (non-dict) {@link Map}. */
  // TODO: b/536902188 - Make private once we no longer have to worry about OpenJDK 21 in the bazel
  // bootstrap test (https://bugs.openjdk.org/browse/JDK-8284011).
  abstract static sealed class MapBackedDict<K, V> extends Dict<K, V> {
    private Map<K, V> contents;

    private MapBackedDict(Map<K, V> contents) {
      this.contents = Preconditions.checkNotNull(contents);
    }

    @Override
    public Object pop(Object key, Object defaultValue, StarlarkThread thread) throws EvalException {
      Starlark.checkMutable(this);
      Object value = contents.remove(key);
      if (value != null) {
        return value;
      }

      Starlark.checkHashable(key);

      if (defaultValue != Starlark.UNBOUND) {
        return defaultValue;
      }
      // TODO(adonovan): improve error; this ain't Python.
      throw Starlark.errorf("KeyError: %s", Starlark.repr(key, thread.getSemantics()));
    }

    @Override
    public Tuple popitem() throws EvalException {
      if (isEmpty()) {
        throw Starlark.errorf("popitem: empty dictionary");
      }

      Starlark.checkMutable(this);

      Iterator<Entry<K, V>> iterator = contents.entrySet().iterator();
      Entry<K, V> entry = iterator.next();
      iterator.remove();
      return Tuple.pair(entry.getKey(), entry.getValue());
    }

    @Override
    public V setdefault(K key, V defaultValue) throws EvalException {
      Starlark.checkMutable(this);
      Starlark.checkHashable(key);

      V prev = contents.putIfAbsent(key, defaultValue); // see class doc comment
      return prev != null ? prev : defaultValue;
    }

    @Override
    public StarlarkList<?> values0(StarlarkThread thread) {
      return StarlarkList.wrap(thread.mutability(), contents.values().toArray());
    }

    @Override
    public StarlarkList<?> items(StarlarkThread thread) {
      Object[] array = new Object[size()];
      int i = 0;
      for (Map.Entry<?, ?> e : entrySet()) {
        array[i++] = Tuple.pair(e.getKey(), e.getValue());
      }
      return StarlarkList.wrap(thread.mutability(), array);
    }

    @Override
    public StarlarkList<?> keys(StarlarkThread thread) {
      return StarlarkList.wrap(thread.mutability(), contents.keySet().toArray());
    }

    @Override
    public void putEntry(K key, V value) throws EvalException {
      Starlark.checkMutable(this);
      Starlark.checkHashable(key);
      contents.put(key, value);
    }

    @Override
    public <K2 extends K, V2 extends V> void putEntries(Map<K2, V2> map) throws EvalException {
      Starlark.checkMutable(this);
      for (Map.Entry<K2, V2> e : map.entrySet()) {
        K2 k = e.getKey();
        Starlark.checkHashable(k);
        contents.put(k, e.getValue());
      }
    }

    @Override
    public void clearEntries() throws EvalException {
      Starlark.checkMutable(this);
      contents.clear();
    }

    @Override
    public boolean containsKey(Object key) {
      return contents.containsKey(key);
    }

    @Override
    public boolean containsValue(Object value) {
      return contents.containsValue(value);
    }

    @Override
    public Set<Map.Entry<K, V>> entrySet() {
      return Collections.unmodifiableMap(contents).entrySet();
    }

    @Nullable
    @Override
    public V get(Object key) {
      return contents.get(key);
    }

    @Override
    public Set<K> keySet() {
      return Collections.unmodifiableMap(contents).keySet();
    }

    @Override
    public int size() {
      return contents.size();
    }

    @Override
    public Collection<V> values() {
      return Collections.unmodifiableMap(contents).values();
    }

    @Override
    public void forEach(BiConsumer<? super K, ? super V> action) {
      contents.forEach(action);
    }

    @Override
    public Iterator<K> iterator() {
      return keySet().iterator();
    }

    @Override
    public int hashCode() {
      return contents.hashCode();
    }

    @Override
    public boolean equals(Object o) {
      return contents.equals(o);
    }
  }

  /** A {@link Dict} that is mutable until its {@link #mutability()} is frozen. */
  // TODO(bazel-team): Memory optimization opportunity: Make it so that a call to
  // `mutability.freeze()` causes `contents` here to become an ImmutableMap. Benchmarks show that
  // for many targets, this can save a small amount of retained heap (up to 1%). But for some
  // targets the bookkeeping required for this causes unacceptably increased temporary heap, and the
  // CPU overhead of the bookkeeping and the CPU cost of the ImmutableMap#copyOf call cause
  // unacceptably increased CPU. In other words, the overall tradeoff is not obviously worth it in
  // all cases. So be careful making this optimization! See comment #12 of b/225469491 for details.
  private static final class MutableDict<K, V> extends MapBackedDict<K, V> implements Compactable {
    // Number of active iterators (unused once frozen).
    private transient int iteratorCount; // transient for serialization by Bazel

    /** Final except for {@link #unsafeShallowFreeze}; must not be modified any other way. */
    private Mutability mutability;

    MutableDict(Mutability mutability, LinkedHashMap<K, V> contents) {
      super(contents);
      Preconditions.checkNotNull(mutability);
      Preconditions.checkArgument(mutability != Mutability.IMMUTABLE, mutability);
      this.mutability = mutability;
    }

    @Override
    public Mutability mutability() {
      return mutability;
    }

    @Override
    public void unsafeShallowFreeze() {
      super.unsafeShallowFreeze();
      this.mutability = Mutability.IMMUTABLE;
    }

    @Override
    public boolean updateIteratorCount(int delta) {
      if (mutability.isFrozen()) {
        return false;
      }
      if (delta > 0) {
        iteratorCount++;
      } else if (delta < 0) {
        iteratorCount--;
      }
      return iteratorCount > 0;
    }

    @Override
    public StarlarkValue unsafeOptimizeMemoryLayout() {
      Preconditions.checkState(mutability.isFrozen());
      // The private field contents can only be accessed if the type is MapBackedDict
      MapBackedDict<K, V> self = this;
      CompactImmutableDict<K, V> compact = CompactImmutableDict.copyOf(self.contents);
      self.contents = compact;
      return compact;
    }
  }

  /** A deeply immutable {@link Dict} backed by an {@link ImmutableMap}. */
  // TODO: b/507408768 - Using CompactImmutableDict instead of this leads to more memory use because
  //  callers retain the ImmutableMap. Can callers use CompactImmutableDict instead?
  private static sealed class ImmutableMapBackedDict<K, V> extends MapBackedDict<K, V> {

    ImmutableMapBackedDict(ImmutableMap<K, V> contents) {
      super(contents);
    }

    @Override
    public Mutability mutability() {
      return Mutability.IMMUTABLE;
    }

    @Override
    public boolean updateIteratorCount(int delta) {
      return false;
    }
  }

  /**
   * An immutable {@code Dict} that tracks accessed keys.
   *
   * <p>Only keys present in the dict are tracked. Any call to {@link #keySet} or {@link #entrySet}
   * conservatively results in all keys being considered as accessed - notably, this happens with
   * iteration, {@link #repr}, and a mutable copy.
   */
  public static final class ImmutableKeyTrackingDict<K, V> extends ImmutableMapBackedDict<K, V> {
    private final ImmutableSet.Builder<K> accessedKeys = ImmutableSet.builder();

    private ImmutableKeyTrackingDict(ImmutableMap<K, V> contents) {
      super(contents);
    }

    public ImmutableSet<K> getAccessedKeys() {
      return accessedKeys.build();
    }

    @Override
    @SuppressWarnings("unchecked") // Present keys must be of type K.
    public boolean containsKey(Object key) {
      if (super.containsKey(key)) {
        accessedKeys.add((K) key);
        return true;
      }
      return false;
    }

    @Override
    public StarlarkList<?> items(StarlarkThread thread) {
      Set<K> keySet = super.keySet();
      accessedKeys.addAll(keySet);
      return super.items(thread);
    }

    @Nullable
    @Override
    @SuppressWarnings("unchecked") // Present keys must be of type K.
    public V get(Object key) {
      V value = super.get(key);
      if (value != null) {
        accessedKeys.add((K) key);
      }
      return value;
    }

    @Override
    public Set<K> keySet() {
      Set<K> keySet = super.keySet();
      accessedKeys.addAll(keySet);
      return keySet;
    }

    @Override
    public Set<Map.Entry<K, V>> entrySet() {
      accessedKeys.addAll(super.keySet());
      return super.entrySet();
    }

    @Override
    public void forEach(BiConsumer<? super K, ? super V> action) {
      super.forEach(
          (k, v) -> {
            accessedKeys.add(k);
            action.accept(k, v);
          });
    }
  }
}
