// Copyright 2015 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Preconditions.checkArgument;

import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.util.Arrays;
import java.util.IllegalFormatException;
import java.util.List;
import java.util.Map;
import java.util.MissingFormatWidthException;

/**
 * A printer of Starlark values.
 *
 * <p>Subclasses may override methods such as {@link #repr} and {@link #printList} to alter the
 * formatting behavior.
 */
// TODO(adonovan): disallow printing of objects that are not Starlark values.
public class Printer {

  private final StringBuilder buffer;

  private final int maxChars;
  private final int maxDepth;
  private final int maxElements;
  private boolean truncated;

  // Stack of values in the middle of being printed.
  // Each renders as "..." if recursively encountered,
  // indicating a cycle.
  private Object[] stack;
  private int depth;

  private static final char Q1 = '\'';
  private static final char Q2 = '"';

  /** Creates a printer that writes to the given buffer. */
  public Printer(StringBuilder buffer) {
    this(buffer, Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE);
  }

  /** Creates a printer that uses a fresh buffer. */
  public Printer() {
    this(new StringBuilder());
  }

  /**
   * Creates a printer that writes to the given buffer, with limits on maximum character count,
   * recursion depth, and elements per collection.
   */
  public Printer(StringBuilder buffer, int maxChars, int maxDepth, int maxElements) {
    this.buffer = buffer;
    this.maxChars = maxChars;
    this.maxDepth = maxDepth;
    this.maxElements = maxElements;
  }

  /** Returns the maximum number of elements to print per collection. */
  public int getMaxElements() {
    return maxElements;
  }

  /** Returns the maximum recursion depth for compound values. */
  public int getMaxDepth() {
    return maxDepth;
  }

  /** Returns the maximum character length for the output. */
  public int getMaxChars() {
    return maxChars;
  }

  private void markTruncated() {
    if (!truncated) {
      buffer.append("...");
      truncated = true;
    }
  }

  /** Appends a char to the printer's buffer */
  @CanIgnoreReturnValue
  public final Printer append(char c) {
    if (truncated) {
      return this;
    }
    if (buffer.length() >= maxChars) {
      markTruncated();
      return this;
    }
    buffer.append(c);
    return this;
  }

  /** Appends a char sequence to the printer's buffer */
  @CanIgnoreReturnValue
  public final Printer append(CharSequence s) {
    return append(s, 0, s.length());
  }

  /** Appends a char subsequence to the printer's buffer */
  @CanIgnoreReturnValue
  public final Printer append(CharSequence s, int start, int end) {
    if (truncated) {
      return this;
    }
    int len = end - start;
    if (buffer.length() + len > maxChars) {
      int remaining = Math.max(0, maxChars - buffer.length());
      buffer.append(s, start, start + remaining);
      markTruncated();
      return this;
    }
    buffer.append(s, start, end);
    return this;
  }

  /** Appends an integer to the printer's buffer */
  @CanIgnoreReturnValue
  public final Printer append(int i) {
    return append(Integer.toString(i));
  }

  /** Appends a long integer to the printer's buffer */
  @CanIgnoreReturnValue
  public final Printer append(long l) {
    return append(Long.toString(l));
  }

  /**
   * Appends a list to the printer's buffer. List elements are rendered with {@code repr}.
   *
   * <p>May be overridden by subclasses.
   *
   * @param list the list of objects to repr (each as with repr)
   * @param before a string to print before the list items, e.g. an opening bracket
   * @param separator a separator to print between items
   * @param after a string to print after the list items, e.g. a closing bracket
   */
  @CanIgnoreReturnValue
  public Printer printList(
      Iterable<?> list,
      String before,
      String separator,
      String after,
      StarlarkSemantics semantics) {
    if (truncated) {
      return this;
    }
    this.append(before);
    String sep = "";
    int count = 0;
    for (Object elem : list) {
      if (truncated) {
        break;
      }
      if (count >= maxElements) {
        this.append(sep).append("...");
        break;
      }
      count++;
      this.append(sep);
      sep = separator;
      this.repr(elem, semantics);
    }
    return this.append(after);
  }

  @Override
  public final String toString() {
    return buffer.toString();
  }

  /**
   * Appends the {@code StarlarkValue.debugPrint} representation of a value (as used by the Starlark
   * {@code print} statement) to the printer's buffer.
   *
   * <p>Implementations of StarlarkValue may define their own behavior of {@code debugPrint}.
   */
  @CanIgnoreReturnValue
  public Printer debugPrint(Object o, StarlarkThread thread) {
    if (truncated) {
      return this;
    }
    if (o instanceof StarlarkValue) {
      ((StarlarkValue) o).debugPrint(this, thread);
      return this;
    }

    return this.str(o, thread.getSemantics());
  }

  /**
   * Appends the {@code StarlarkValue.str} representation of a value to the printer's buffer. Unlike
   * {@code repr(x)}, it does not quote strings at top level, though strings and other values
   * appearing as elements of other structures are quoted as if by {@code repr}.
   *
   * <p>Implementations of StarlarkValue may define their own behavior of {@code str}.
   */
  @CanIgnoreReturnValue
  public Printer str(Object o, StarlarkSemantics semantics) {
    if (truncated) {
      return this;
    }
    if (o instanceof String) {
      return this.append((String) o);

    } else if (o instanceof StarlarkValue) {
      ((StarlarkValue) o).str(this, semantics);
      return this;

    } else {
      return this.repr(o, semantics);
    }
  }

  /**
   * Appends the {@code StarlarkValue.repr} (quoted) representation of a value to the printer's
   * buffer. The quoted form is often a Starlark expression that evaluates to the value.
   *
   * <p>Implementations of StarlarkValue may define their own behavior of {@code repr}.
   *
   * <p>Cyclic values are rendered as {@code ...} if they are recursively encountered by the same
   * printer. (Implementations of {@link StarlarkValue#repr} should avoid calling {@code
   * Starlark#repr}, as it creates another printer, which hide cycles from the cycle detector.)
   *
   * <p>In addition to Starlark values, {@code repr} also prints instances of classes Map, List,
   * Map.Entry, or Class. All other values are formatted using their {@code toString} method.
   * TODO(adonovan): disallow that.
   */
  @CanIgnoreReturnValue
  public Printer repr(Object o, StarlarkSemantics semantics) {
    if (truncated) {
      return this;
    }
    // atomic values (leaves of the object graph)
    switch (o) {
      case null -> {
        // Java null is not a valid Starlark value, but sometimes printers are used on non-Starlark
        // values such as Locations or Nodes.
        return append("null");
      }
      case String s -> {
        return appendQuoted(s);
      }
      case StarlarkInt starlarkInt -> {
        starlarkInt.repr(this, semantics);
        return this;
      }
      case Boolean b -> {
        return append(b ? "True" : "False");
      }
      case Integer i -> {
        return append(i); // a non-Starlark value
      }
      case Class<?> aClass -> {
        return append(Starlark.classType(aClass)); // a non-Starlark value
      }
      default -> {}
    }

    // compound values (may form cycles in the object graph)

    if (depth >= maxDepth) {
      return append("...");
    }

    if (!push(o)) {
      return append("..."); // elided cycle
    }
    try {
      switch (o) {
        case StarlarkValue value -> value.repr(this, semantics);
        // -- non-Starlark values --
        case Map<?, ?> map -> printList(map.entrySet(), "{", ", ", "}", semantics);
        case List<?> list -> printList(list, "[", ", ", "]", semantics);
        case Map.Entry<?, ?> entry ->
            this.repr(entry.getKey(), semantics).append(": ").repr(entry.getValue(), semantics);
        default ->
            // All other non-Starlark Java values (e.g. Node, Location).
            // Starlark code cannot access values of o that would reach here,
            // and native code is already trusted to be deterministic.
            append(o.toString());
      }
    } finally {
      pop();
    }

    return this;
  }

  @CanIgnoreReturnValue
  private Printer appendQuoted(String s) {
    this.append('"');
    int len = s.length();
    int i = 0;
    if (!truncated && len < maxChars - buffer.length()) {
      // Strings such as labels often need no escaping.
      for (; i < len; i++) {
        char c = s.charAt(i);
        if (c < ' ' || c == '"' || c == '\\') {
          break;
        }
      }
      if (i > 0) {
        // Leave room for the closing quote when the whole string fits in the prefix.
        buffer.ensureCapacity(buffer.length() + i + 1);
        append(s, 0, i);
      }
    }
    for (; i < len && !truncated; i++) {
      escapeCharacter(s.charAt(i));
    }
    return this.append('"');
  }

  @CanIgnoreReturnValue
  private Printer appendTripleQuoted(String s, char quoteChar) {
    checkArgument(quoteChar == Q1 || quoteChar == Q2, "quoteChar must be ' or \"");
    String delimiter = String.valueOf(quoteChar).repeat(3);
    this.append(delimiter);
    char otherQuote = (quoteChar == Q2 ? Q1 : Q2);
    for (int i = 0; i < s.length(); i++) {
      if (truncated) {
        return this;
      }
      char c = s.charAt(i);
      if (c == otherQuote || c == '\n') {
        this.append(c);
      } else if (c == quoteChar) {
        // Escape quoteChar only if it would otherwise be interpreted as the start of the closing
        // delimiter:
        if (i + 1 == s.length()) {
          // ... if it immediately precedes the closing delimiter
          this.append('\\').append(c);
        } else if (i + 3 <= s.length() && s.substring(i, i + 3).equals(delimiter)) {
          // ... or if it's part of an embedded triple-quote substring.
          this.append('\\').append(c);
        } else {
          this.append(c);
        }
      } else {
        escapeCharacter(c);
      }
    }
    return this.append(delimiter);
  }

  /**
   * Appends a "pretty" quoted string representation of {@code s} to the printer's buffer.
   *
   * <p>It heuristically chooses between single-line double quotes, and triple quotes (either ''' or
   * """) based on the content of the string to minimize escaping.
   */
  @CanIgnoreReturnValue
  public final Printer appendPrettyQuoted(String s) {
    if (!s.contains("\n")) {
      return appendQuoted(s);
    }
    return appendTripleQuoted(s, determineQuoteChar(s));
  }

  private static char determineQuoteChar(String s) {
    int doubleQuotes = 0;
    int singleQuotes = 0;
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      if (c == Q2) {
        doubleQuotes++;
      } else if (c == Q1) {
        singleQuotes++;
      }
    }

    char quoteChar = Q2;
    boolean startsOrEndsWithDouble = s.startsWith("\"") || s.endsWith("\"");
    boolean startsOrEndsWithSingle = s.startsWith("'") || s.endsWith("'");

    if (doubleQuotes > singleQuotes) {
      quoteChar = Q1;
    } else if (startsOrEndsWithDouble && !startsOrEndsWithSingle) {
      quoteChar = Q1;
    }

    return quoteChar;
  }

  @CanIgnoreReturnValue
  private Printer backslashChar(char c) {
    return this.append('\\').append(c);
  }

  @CanIgnoreReturnValue
  private Printer escapeCharacter(char c) {
    if (c == '"') {
      return backslashChar(c);
    }
    return switch (c) {
      case '\\' -> backslashChar('\\');
      case '\r' -> backslashChar('r');
      case '\n' -> backslashChar('n');
      case '\t' -> backslashChar('t');
      default -> {
        if (c < 32) {
          // TODO(bazel-team): support \x escapes
          yield this.append(String.format("\\x%02x", (int) c));
        }
        yield this.append(c); // no need to support UTF-8
      }
    };
  }

  // Reports whether x is already present on the visitation stack, pushing it if not.
  private boolean push(Object x) {
    // cyclic?
    for (int i = 0; i < depth; i++) {
      if (x == stack[i]) {
        return false;
      }
    }

    if (stack == null) {
      this.stack = new Object[4];
    } else if (depth == stack.length) {
      this.stack = Arrays.copyOf(stack, 2 * stack.length);
    }
    this.stack[depth++] = x;
    return true;
  }

  private void pop() {
    this.stack[--depth] = null;
  }

  /**
   * Appends a string, formatted as if by Starlark's {@code str % tuple} operator, to the printer's
   * buffer.
   *
   * <p>Supported conversions:
   *
   * <ul>
   *   <li>{@code %s} (convert as if by {@code str()})
   *   <li>{@code %r} (convert as if by {@code repr()})
   *   <li>{@code %d} (convert an integer to its decimal representation)
   * </ul>
   *
   * To encode a literal percent character, escape it as {@code %%}. It is an error to have a
   * non-escaped {@code %} at the end of the string or followed by any character not listed above.
   *
   * @param format the format string
   * @param arguments an array containing arguments to substitute into the format operators in order
   * @throws IllegalFormatException if the format string is invalid or the arguments do not match it
   */
  public static void format(
      Printer printer, StarlarkSemantics semantics, String format, Object... arguments) {
    formatWithList(printer, semantics, format, Arrays.asList(arguments));
  }

  /** Same as {@link #format}, but with a list instead of variadic args. */
  @SuppressWarnings("FormatString") // see b/178189609
  public static void formatWithList(
      Printer printer, StarlarkSemantics semantics, String pattern, List<?> arguments) {
    // N.B. MissingFormatWidthException is the only kind of IllegalFormatException
    // whose constructor can take and display arbitrary error message, hence its use below.
    // TODO(adonovan): this suggests we're using the wrong exception. Throw IAE?

    int length = pattern.length();
    int argLength = arguments.size();
    int i = 0; // index of next character in pattern
    int a = 0; // index of next argument in arguments

    while (i < length) {
      int p = pattern.indexOf('%', i);
      if (p == -1) {
        printer.append(pattern, i, length);
        break;
      }
      if (p > i) {
        printer.append(pattern, i, p);
      }
      if (p == length - 1) {
        throw new MissingFormatWidthException(
            "incomplete format pattern ends with %: " + Starlark.repr(pattern, semantics));
      }
      char conv = pattern.charAt(p + 1);
      i = p + 2;

      // %%: literal %
      if (conv == '%') {
        printer.append('%');
        continue;
      }

      // get argument
      if (a >= argLength) {
        throw new MissingFormatWidthException(
            "not enough arguments for format pattern "
                + Starlark.repr(pattern, semantics)
                + ": "
                + Starlark.repr(Tuple.copyOf(arguments), semantics));
      }
      Object arg = arguments.get(a++);

      switch (conv) {
        case 'd', 'o', 'x', 'X' -> {
          Number n =
              switch (arg) {
                case StarlarkInt starlarkInt -> starlarkInt.toNumber();
                case Integer integer -> integer;
                case StarlarkFloat starlarkFloat -> {
                  double d = starlarkFloat.toDouble();
                  try {
                    yield StarlarkInt.ofFiniteDouble(d).toNumber();
                  } catch (IllegalArgumentException unused) {
                    throw new MissingFormatWidthException("got " + arg + ", want a finite number");
                  }
                }
                default ->
                    throw new MissingFormatWidthException(
                        String.format(
                            "got %s for '%%%c' format, want int or float",
                            Starlark.type(arg), conv));
              };
          printer.append(
              String.format(
                  conv == 'd' ? "%d" : conv == 'o' ? "%o" : conv == 'x' ? "%x" : "%X", n));
        }

        case 'e', 'f', 'g', 'E', 'F', 'G' -> {
          double v =
              switch (arg) {
                case Integer integer -> (double) integer;
                case StarlarkInt starlarkInt -> starlarkInt.toDouble();
                case StarlarkFloat starlarkFloat -> starlarkFloat.toDouble();
                default ->
                    throw new MissingFormatWidthException(
                        String.format(
                            "got %s for '%%%c' format, want int or float",
                            Starlark.type(arg), conv));
              };
          printer.append(StarlarkFloat.format(v, conv));
        }

        case 'r' -> printer.repr(arg, semantics);

        case 's' -> printer.str(arg, semantics);

        default ->
            // The call to Starlark.repr doesn't cause an infinite recursion
            // because it's only used to format a string properly.
            throw new MissingFormatWidthException(
                String.format(
                    "unsupported format character \"%s\" at index %s in %s",
                    conv, p + 1, Starlark.repr(pattern, semantics)));
      }
    }
    if (a < argLength) {
      throw new MissingFormatWidthException("not all arguments converted during string formatting");
    }
  }
}
