// Copyright 2019 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.repository.decompressor;

import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.github.difflib.UnifiedDiffUtils;
import com.github.difflib.patch.AbstractDelta;
import com.github.difflib.patch.Patch;
import com.github.difflib.patch.PatchFailedException;
import com.google.common.base.Preconditions;
import com.google.common.base.Splitter;
import com.google.common.base.Strings;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.collect.Lists;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import javax.annotation.Nullable;

/** Implementation of native patch. */
public class PatchUtil {

  private static final Pattern CHUNK_HEADER_RE =
      Pattern.compile("^@@\\s+-(?:(\\d+)(?:,(\\d+))?)\\s+\\+(?:(\\d+)(?:,(\\d+))?)\\s+@@$");

  // A path that git has quoted, see quote_c_style in git's quote.c.
  private static final String QUOTED_PATH =
      "\"[^\"\\\\]*+(?:\\\\(?:[0-3][0-7]{2}|[abtnvfr\"\\\\])[^\"\\\\]*+)*+\"";

  private static final Pattern QUOTED_PATH_RE = Pattern.compile(QUOTED_PATH);

  // Two paths of which at least one is quoted. A path that isn't quoted never contains a quote.
  private static final Pattern QUOTED_GIT_HEADER_PATHS_RE =
      Pattern.compile("(" + QUOTED_PATH + "|[^\"]+) (" + QUOTED_PATH + "|[^\"]+)");

  /** The possible results of ChunkHeader.check. */
  public enum Result {
    COMPLETE, // The entire chunk is read
    CONTINUE, // Should continue reading the chunk
    ERROR, // The chunk body doesn't match the chunk header's size description
  }

  private static class ChunkHeader {
    private final int oldSize;
    private final int newSize;

    public Result check(int oldLineCnt, int newLineCnt) {
      if (oldLineCnt == oldSize && newLineCnt == newSize) {
        return Result.COMPLETE;
      }
      if (oldLineCnt <= oldSize && newLineCnt <= newSize) {
        return Result.CONTINUE;
      }
      return Result.ERROR;
    }

    ChunkHeader(String header) throws PatchFailedException {
      Matcher m = CHUNK_HEADER_RE.matcher(header);
      if (m.find()) {
        String size;
        size = m.group(2);
        oldSize = (size == null) ? 1 : Integer.parseInt(size);
        size = m.group(4);
        newSize = (size == null) ? 1 : Integer.parseInt(size);
      } else {
        throw new PatchFailedException("Wrong chunk header: " + header);
      }
    }
  }

  private enum LineType {
    OLD_FILE,
    NEW_FILE,
    CHUNK_HEAD,
    CHUNK_ADD,
    CHUNK_DEL,
    CHUNK_EQL,
    GIT_HEADER,
    RENAME_FROM,
    RENAME_TO,
    NEW_MODE,
    NEW_FILE_MODE,
    DELETED_FILE_MODE,
    COPY_TO,
    BINARY_PATCH,
    OTHER_GIT_LINE,
    CHUNK_NO_NEWLINE,
    UNKNOWN
  }

  private static final String[] GIT_LINE_PREFIXES = {
    "old mode ",
    "new mode ",
    "new file mode ",
    "copy from ",
    "rename old ",
    "rename new ",
    "similarity index ",
    "dissimilarity index ",
    "index "
  };

  private static LineType getLineType(String line, boolean isReadingChunk, boolean isGitDiff) {
    // A line starting with '\' is a diff comment line, such as "\ No newline at end of file".
    if (line.startsWith("\\")) {
      return LineType.CHUNK_NO_NEWLINE;
    }
    if (isReadingChunk) {
      if (line.startsWith("+")) {
        return LineType.CHUNK_ADD;
      }
      if (line.startsWith("-")) {
        return LineType.CHUNK_DEL;
      }
      if (line.startsWith(" ") || line.isEmpty()) {
        return LineType.CHUNK_EQL;
      }
    } else {
      if (line.startsWith("--- ")) {
        return LineType.OLD_FILE;
      }
      if (line.startsWith("+++ ")) {
        return LineType.NEW_FILE;
      }
      if (line.startsWith("diff --git ")) {
        return LineType.GIT_HEADER;
      }
      if (isGitDiff) {
        // Only recognize the following when we saw "diff --git " before.
        if (line.startsWith("rename from ")) {
          return LineType.RENAME_FROM;
        }
        if (line.startsWith("rename to ")) {
          return LineType.RENAME_TO;
        }
        if (line.startsWith("new mode ")) {
          return LineType.NEW_MODE;
        }
        if (line.startsWith("new file mode ")) {
          return LineType.NEW_FILE_MODE;
        }
        if (line.startsWith("deleted file mode ")) {
          return LineType.DELETED_FILE_MODE;
        }
        if (line.startsWith("copy to ")) {
          return LineType.COPY_TO;
        }
        if (line.equals("GIT binary patch")
            || (line.startsWith("Binary files ") && line.endsWith(" differ"))) {
          return LineType.BINARY_PATCH;
        }
        for (String prefix : GIT_LINE_PREFIXES) {
          if (line.startsWith(prefix)) {
            return LineType.OTHER_GIT_LINE;
          }
        }
      }
    }
    if (line.startsWith("@@") && line.lastIndexOf("@@") != 0) {
      int pos = line.indexOf("@@", 2);
      Matcher m = CHUNK_HEADER_RE.matcher(line.substring(0, pos + 2));
      if (m.find()) {
        return LineType.CHUNK_HEAD;
      }
    }
    return LineType.UNKNOWN;
  }

  private static ImmutableList<String> readFile(Path file) throws IOException {
    return FileSystemUtils.readLinesAsLatin1(file);
  }

  private static void writeFile(Path file, List<String> content, boolean crlf) throws IOException {
    if (crlf) {
      file.getParentDirectory().createDirectoryAndParents();
      FileSystemUtils.asByteSink(file).asCharSink(ISO_8859_1).writeLines(content, "\r\n");
    } else {
      FileSystemUtils.writeLinesAs(file, ISO_8859_1, content);
    }
  }

  /** Returns whether the first line of the file ends in CRLF. */
  private static boolean startsWithCrlf(Path file) throws IOException {
    try (InputStream in = new BufferedInputStream(file.getInputStream())) {
      int previous = -1;
      for (int c = in.read(); c != -1; c = in.read()) {
        if (c == '\n') {
          return previous == '\r';
        }
        previous = c;
      }
    }
    return false;
  }

  private static boolean getReadPermission(int permission) {
    // Parse read permission from posix file permission notation
    return (permission & 4) == 4;
  }

  private static boolean getWritePermission(int permission) {
    // Parse write permission from posix file permission notation
    return (permission & 2) == 2;
  }

  private static boolean getExecutablePermission(int permission) {
    // Parse executable permission from posix file permission notation
    return (permission & 1) == 1;
  }

  private static int getFilePermissionValue(Path file) throws IOException {
    return (file.isReadable() ? 4 : 0)
        + (file.isWritable() ? 2 : 0)
        + (file.isExecutable() ? 1 : 0);
  }

  private static void setFilePermission(Path file, int permission) throws IOException {
    file.setReadable(getReadPermission(permission));
    file.setWritable(getWritePermission(permission));
    file.setExecutable(getExecutablePermission(permission));
  }

  private static void applyPatchToFile(
      Patch<String> patch, Path oldFile, Path newFile, boolean isRenaming, int filePermission)
      throws IOException, PatchFailedException {
    // The file we should read oldContent from.
    Path inputFile = null;
    if (oldFile != null && oldFile.exists()) {
      inputFile = oldFile;
    } else if (newFile != null && newFile.exists()) {
      inputFile = newFile;
    }

    ImmutableList<String> oldContent;
    boolean crlf = false;
    if (inputFile == null) {
      oldContent = ImmutableList.of();
    } else {
      oldContent = readFile(inputFile);
      crlf = startsWithCrlf(inputFile);
      // Preserve old file permission if no explicit permission is set.
      if (filePermission == -1) {
        filePermission = getFilePermissionValue(inputFile);
      }
    }

    List<String> newContent = new ArrayList<>(oldContent);
    // Apply the chunks separately and in reverse order to workaround an issue in applyFuzzy.
    // See https://github.com/java-diff-utils/java-diff-utils/pull/125#issuecomment-1749385825
    for (AbstractDelta<String> delta : Lists.reverse(patch.getDeltas())) {
      Patch<String> tmpPatch = new Patch<>();
      tmpPatch.addDelta(delta);
      try {
        newContent = tmpPatch.applyFuzzy(newContent, 2);
      } catch (PatchFailedException | IndexOutOfBoundsException e) {
        throw new PatchFailedException(
            String.format(
                "in patch applied to %s: %s, error applying change near line %s",
                oldFile, e.getMessage(), delta.getSource().getPosition() + 1));
      }
    }

    // The file we should write newContent to.
    Path outputFile;
    if (oldFile != null && oldFile.exists() && !isRenaming) {
      outputFile = oldFile;
    } else {
      outputFile = newFile;
    }

    // The old file should always change, therefore we can just delete the original file.
    // If the output file name is the same as the old file, we'll just recreate it later.
    if (oldFile != null) {
      oldFile.delete();
    }

    // Does this patch look like deleting a file.
    boolean isDeleteFile = newFile == null && newContent.isEmpty();

    if (outputFile != null && !isDeleteFile) {
      if (outputFile.isSymbolicLink()) {
        outputFile.delete();
      }
      writeFile(outputFile, newContent, crlf);
      if (filePermission != -1) {
        setFilePermission(outputFile, filePermission);
      }
    }
  }

  /**
   * Strip a number of leading components from a path
   *
   * @param path the original path
   * @param strip the number of leading components to strip
   * @return The stripped path
   */
  private static String stripPath(String path, int strip) {
    int pos = 0;
    while (pos < path.length() && strip > 0) {
      if (path.charAt(pos) == '/') {
        strip--;
      }
      pos++;
    }
    return path.substring(pos);
  }

  /**
   * Decode a path that git has quoted because it contains special characters. Other paths are
   * returned unchanged.
   */
  private static String unquotePath(String path) {
    if (!QUOTED_PATH_RE.matcher(path).matches()) {
      return path;
    }
    StringBuilder result = new StringBuilder();
    for (int i = 1; i < path.length() - 1; i++) {
      char c = path.charAt(i);
      if (c != '\\') {
        result.append(c);
        continue;
      }
      c = path.charAt(++i);
      if (c >= '0' && c <= '3') {
        // Each octal escape is one byte of the path, which is also what a char of Bazel's internal
        // string encoding stands for.
        result.append((char) Integer.parseInt(path.substring(i, i + 3), 8));
        i += 2;
      } else {
        result.append(
            switch (c) {
              case 'a' -> '\007';
              case 'b' -> '\b';
              case 't' -> '\t';
              case 'n' -> '\n';
              case 'v' -> '\013';
              case 'f' -> '\f';
              case 'r' -> '\r';
              default -> c; // A quote or a backslash.
            });
      }
    }
    return result.toString();
  }

  /**
   * Extract the old and the new file path, with their prefixes, from a line starting with "diff
   * --git ". Returns an empty list if it is ambiguous where the first path ends.
   */
  private static ImmutableList<String> extractGitHeaderPaths(String line, int strip) {
    String paths = line.substring("diff --git ".length());
    Matcher m = QUOTED_GIT_HEADER_PATHS_RE.matcher(paths);
    if (paths.contains("\"") && m.matches()) {
      return ImmutableList.of(unquotePath(m.group(1)), unquotePath(m.group(2)));
    }

    // Git doesn't quote paths with spaces, so a line such as "diff --git a/foo bar b/foo bar" can
    // only be split because both paths are the same apart from their prefixes. If nothing is to be
    // stripped, there may be no prefixes, as in "diff --git foo bar foo bar".
    ImmutableList<Integer> prefixes = strip == 0 ? ImmutableList.of(0, 1) : ImmutableList.of(strip);
    for (int prefix : prefixes) {
      for (int pos = paths.indexOf(' '); pos != -1; pos = paths.indexOf(' ', pos + 1)) {
        String oldPath = paths.substring(0, pos);
        String newPath = paths.substring(pos + 1);
        String strippedPath = stripPath(oldPath, prefix);
        if (!strippedPath.isEmpty() && strippedPath.equals(stripPath(newPath, prefix))) {
          return ImmutableList.of(oldPath, newPath);
        }
      }
    }

    // The file is renamed or copied.
    List<String> args = Splitter.on(' ').splitToList(paths);
    return args.size() == 2 ? ImmutableList.copyOf(args) : ImmutableList.of();
  }

  /**
   * Extract the old and the new file path of a renamed file, with their prefixes, from a line
   * starting with "diff --git ". Returns an empty list if the line doesn't match the given paths,
   * which have no prefixes. The given paths may be quoted, the returned ones aren't.
   */
  private static ImmutableList<String> extractRenamedGitHeaderPaths(
      String line, String renameFrom, String renameTo) {
    renameFrom = unquotePath(renameFrom);
    renameTo = unquotePath(renameTo);
    String paths = line.substring("diff --git ".length());
    for (int pos = paths.indexOf(' '); pos != -1; pos = paths.indexOf(' ', pos + 1)) {
      String oldPath = unquotePath(paths.substring(0, pos));
      String newPath = unquotePath(paths.substring(pos + 1));
      if (("/" + oldPath).endsWith("/" + renameFrom) && ("/" + newPath).endsWith("/" + renameTo)) {
        return ImmutableList.of(oldPath, newPath);
      }
    }
    return ImmutableList.of();
  }

  /** Extract the file path from a line starting with "rename from ", "rename to " or "copy to ". */
  private static String extractUnprefixedPath(String line, String linePrefix, int strip, int loc)
      throws PatchFailedException {
    // Unlike in the other lines, the path has no "a/" or "b/" prefix here.
    String path =
        stripPath(unquotePath(line.substring(linePrefix.length()).trim()), Math.max(strip - 1, 0));
    if (path.isEmpty()) {
      throw new PatchFailedException(
          String.format("Cannot determine file name from line %d:\n%s", loc, line));
    }
    return path;
  }

  /**
   * Extract the file path from a patch line starting with "--- " or "+++ " Returns null if the path
   * is /dev/null, otherwise returns the extracted path if succeeded or throw an exception if
   * failed.
   */
  @Nullable
  private static String extractPath(String line, int strip, int loc) throws PatchFailedException {
    // The line could look like:
    // --- a/foo/bar.txt   2019-05-27 17:19:37.054593200 +0200
    // +++ b/foo/bar.txt   2019-05-27 17:19:37.054593200 +0200
    // If strip is 1, we want extract the file path as foo/bar.txt
    Preconditions.checkArgument(line.startsWith("+++ ") || line.startsWith("--- "));
    line = Iterables.get(Splitter.on('\t').split(line), 0);
    if (line.length() > 4) {
      String path = line.substring(4).trim();
      if (path.equals("/dev/null")) {
        return null;
      }
      path = stripPath(unquotePath(path), strip);
      if (!path.isEmpty()) {
        return path;
      }
    }
    throw new PatchFailedException(
        String.format(
            "Cannot determine file name with strip = %d at line %d:\n%s", strip, loc, line));
  }

  @Nullable
  private static Path getFilePath(String path, Path outputDirectory, int loc)
      throws PatchFailedException {
    if (path == null) {
      return null;
    }
    Path filePath = outputDirectory.getRelative(path);
    try {
      if (!PathContainment.isWithinRoot(outputDirectory, filePath, /* checkLeaf= */ true)) {
        throw new PatchFailedException(
            String.format(
                "Cannot patch file outside of external repository (%s), file path = \"%s\" at line"
                    + " %d",
                outputDirectory.getPathString(), path, loc));
      }
    } catch (IOException e) {
      throw new PatchFailedException(
          String.format(
              "Cannot resolve file path \"%s\" at line %d: %s", path, loc, e.getMessage()));
    }
    return filePath;
  }

  private static void checkPatchContentIsComplete(
      List<String> patchContent, ChunkHeader header, int oldLineCount, int newLineCount, int loc)
      throws PatchFailedException {
    // If the patchContent is not empty, it should have correct format.
    if (!patchContent.isEmpty()) {
      if (patchContent.size() < 2
          || !patchContent.get(0).startsWith("---")
          || !patchContent.get(1).startsWith("+++")) {
        throw new PatchFailedException(
            String.format(
                "The patch content must start with ---/+++ prelude lines at line %d.", loc));
      }
      if (header == null) {
        throw new PatchFailedException(
            String.format(
                "Looks like a unified diff at line %d, but no patch chunk was found.", loc));
      }
      Result result = header.check(oldLineCount, newLineCount);
      // result will never be Result.Error here because it would have been throw in previous
      // line already.
      if (result == Result.CONTINUE) {
        throw new PatchFailedException(
            String.format("Expecting more chunk line at line %d", loc + patchContent.size()));
      }
    }
  }

  private static void checkFilesStatusForRenaming(
      Path oldFile, Path newFile, String oldFileStr, String newFileStr, int loc)
      throws IOException, PatchFailedException {
    // If we're doing a renaming,
    // old file should be specified and exists,
    // new file should be specified but doesn't exist yet.
    String oldFileError = "";
    String newFileError = "";
    if (oldFile == null) {
      oldFileError = ", old file name is not specified";
    } else if (!oldFile.exists()) {
      oldFileError = String.format(", old file name (%s) doesn't exist", oldFileStr);
    }
    if (newFile == null) {
      newFileError = ", new file name is not specified";
    } else if (newFile.exists(Symlinks.NOFOLLOW)) {
      newFileError = String.format(", new file name (%s) already exists", newFileStr);
    }
    if (!oldFileError.isEmpty() || !newFileError.isEmpty()) {
      throw new PatchFailedException(
          String.format("Cannot rename file (near line %d)%s%s.", loc, oldFileError, newFileError));
    }
  }

  private static void checkFilesStatusForPatching(
      Patch<String> patch,
      Path oldFile,
      Path newFile,
      String oldFileStr,
      String newFileStr,
      boolean hasNewFileMode,
      int loc)
      throws IOException, PatchFailedException {
    // At least one of oldFile or newFile should be specified.
    if (oldFile == null && newFile == null) {
      throw new PatchFailedException(
          String.format(
              "Wrong patch format near line %d, neither new file or old file are specified.", loc));
    }

    // Does this patch look like adding a new file. Git writes no chunk if the new file is empty.
    boolean isAddFile =
        patch.getDeltas().isEmpty()
            ? hasNewFileMode
            : patch.getDeltas().size() == 1
                && patch.getDeltas().get(0).getSource().getLines().isEmpty();

    // If this patch is not adding a new file,
    // then either old file or new file should be specified and exists,
    // if not we throw an error.
    if (!isAddFile
        && (oldFile == null || !oldFile.exists())
        && (newFile == null || !newFile.exists())) {
      String oldFileError;
      String newFileError;
      if (oldFile == null) {
        oldFileError = ", old file name is not specified";
      } else {
        oldFileError = String.format(", old file name (%s) doesn't exist", oldFileStr);
      }
      if (newFile == null) {
        newFileError = ", new file name is not specified";
      } else {
        newFileError = String.format(", new file name (%s) doesn't exist", newFileStr);
      }
      throw new PatchFailedException(
          String.format(
              "Cannot find file to patch (near line %d)%s%s.", loc, oldFileError, newFileError));
    }
  }

  /**
   * Apply a patch file under a directory
   *
   * @param patchFile the patch file to apply
   * @param strip the number of leading components to strip from file path in the patch file
   * @param outputDirectory the directory to apply the patch file to
   */
  public static void apply(Path patchFile, int strip, Path outputDirectory)
      throws IOException, PatchFailedException {
    applyInternal(patchFile, strip, outputDirectory, /* singleFile= */ null);
  }

  /**
   * Apply a patch file under a directory, skipping all parts of the patch file that do not apply to
   * the given single file.
   *
   * @param patchFile the patch file to apply
   * @param strip the number of leading components to strip from file path in the patch file
   * @param outputDirectory the directory to apply the patch file to
   * @param singleFile only apply the parts of the patch file that apply to this file. Renaming the
   *     file is not supported in this case.
   */
  public static void applyToSingleFile(
      Path patchFile, int strip, Path outputDirectory, Path singleFile)
      throws IOException, PatchFailedException {
    applyInternal(patchFile, strip, outputDirectory, singleFile);
  }

  private static void applyInternal(
      Path patchFile, int strip, Path outputDirectory, @Nullable Path singleFile)
      throws IOException, PatchFailedException {
    if (!patchFile.exists()) {
      throw new PatchFailedException("Cannot find patch file: " + patchFile.getPathString());
    }

    String singleFileStr =
        singleFile != null ? singleFile.relativeTo(outputDirectory).getPathString() : null;
    boolean isGitDiff = false;
    boolean hasRenameFrom = false;
    boolean hasRenameTo = false;
    boolean hasNewFileMode = false;
    boolean hasDeletedFileMode = false;
    boolean isReadingChunk = false;
    List<String> patchContent = new ArrayList<>();
    ChunkHeader header = null;
    String oldFileStr = null;
    String newFileStr = null;
    Path oldFile = null;
    Path newFile = null;
    int oldLineCount = 0;
    int newLineCount = 0;
    int filePermission = -1;
    int gitHeaderLocation = 0;
    String renameFrom = null;
    Result result;

    ImmutableList<String> patchFileLines = readFile(patchFile);
    for (int i = 0; i <= patchFileLines.size(); i++) {
      // Adding an extra line to make sure last chunk also gets applied.
      String line = i < patchFileLines.size() ? patchFileLines.get(i) : "$";
      LineType type = getLineType(line, isReadingChunk, isGitDiff);
      // A git header line, an unknown line, or a "--- " line following a complete chunk (i.e., the
      // start of the next file in a patch without git headers) should trigger an action to apply
      // collected patch content to a file.
      if (type == LineType.GIT_HEADER
          || type == LineType.UNKNOWN
          || (type == LineType.OLD_FILE && header != null)) {
        // Renaming is a git only format
        boolean isRenaming = isGitDiff && hasRenameFrom && hasRenameTo;

        if (!patchContent.isEmpty() || isRenaming || filePermission != -1 || hasDeletedFileMode) {
          // We collected something useful, let's do some checks before applying the patch.
          int patchStartLocation = i + 1 - patchContent.size();

          checkPatchContentIsComplete(
              patchContent, header, oldLineCount, newLineCount, patchStartLocation);

          if (patchContent.isEmpty()
              && !isRenaming
              && singleFile == null
              && oldFile == null
              && newFile == null) {
            // The git header is the only line with the file name.
            throw new PatchFailedException(
                String.format(
                    "Cannot determine file name with strip = %d at line %d:\n%s",
                    strip, gitHeaderLocation, patchFileLines.get(gitHeaderLocation - 1)));
          }

          if (isRenaming) {
            if (singleFile != null) {
              if (singleFile.equals(newFile) || singleFile.equals(oldFile)) {
                throw new PatchFailedException(
                    "Renaming %s while applying patches to it as a single file is not supported."
                        .formatted(singleFile));
              }
            } else {
              checkFilesStatusForRenaming(
                  oldFile, newFile, oldFileStr, newFileStr, patchStartLocation);
            }
          }
          if (singleFileStr != null
              && strip == 0
              && ("a/" + singleFileStr).equals(oldFileStr)
              && ("b/" + singleFileStr).equals(newFileStr)) {
            throw new PatchFailedException(
                String.format(
                    "error at line %d: the patch file contains a/b prefixes, did you forget to"
                        + " set patch_strip = 1?",
                    patchStartLocation));
          }

          if (singleFile == null || (singleFile.equals(newFile) && singleFile.equals(oldFile))) {
            Patch<String> patch = UnifiedDiffUtils.parseUnifiedDiff(patchContent);
            checkFilesStatusForPatching(
                patch,
                oldFile,
                newFile,
                oldFileStr,
                newFileStr,
                hasNewFileMode,
                patchStartLocation);

            if (hasDeletedFileMode && patchContent.isEmpty()) {
              // The file is empty, or its content was left out by `git diff --irreversible-delete`.
              oldFile.delete();
            } else {
              applyPatchToFile(patch, oldFile, newFile, isRenaming, filePermission);
            }
          }
        }

        patchContent.clear();
        header = null;
        oldFileStr = null;
        newFileStr = null;
        oldFile = null;
        newFile = null;
        filePermission = -1;
        oldLineCount = 0;
        newLineCount = 0;
        isReadingChunk = false;
        // If the new patch starts with "diff --git " then it's a git diff.
        isGitDiff = type == LineType.GIT_HEADER;
        if (isGitDiff) {
          // In case there is no line starting with +++ and --- (file permission change),
          // try to parse the file names from the line starting with "diff --git"
          gitHeaderLocation = i + 1;
          List<String> paths = extractGitHeaderPaths(line, strip);
          if (!paths.isEmpty()) {
            oldFileStr = Strings.emptyToNull(stripPath(paths.get(0), strip));
            oldFile = getFilePath(oldFileStr, outputDirectory, i + 1);
            newFileStr = Strings.emptyToNull(stripPath(paths.get(1), strip));
            newFile = getFilePath(newFileStr, outputDirectory, i + 1);
          }
        }
        hasRenameFrom = false;
        hasRenameTo = false;
        hasNewFileMode = false;
        hasDeletedFileMode = false;
      }
      switch (type) {
        case OLD_FILE -> {
          patchContent.add(line);
          oldFileStr = extractPath(line, strip, i + 1);
          oldFile = getFilePath(oldFileStr, outputDirectory, i + 1);
        }
        case NEW_FILE -> {
          patchContent.add(line);
          newFileStr = extractPath(line, strip, i + 1);
          newFile = getFilePath(newFileStr, outputDirectory, i + 1);
        }
        case NEW_MODE, NEW_FILE_MODE -> {
          // The line should look like: "new mode 100755" or "new file mode 100755"
          // 7 is the file permission for owner, which is at index 12 or 17
          int index = type == LineType.NEW_MODE ? 12 : 17;
          if (line.length() <= index) {
            throw new PatchFailedException("Truncated file mode at line " + (i + 1) + ": " + line);
          }
          char c = line.charAt(index);
          if (c < '0' || c > '7') {
            throw new PatchFailedException(
                "Wrong file mode format at line " + (i + 1) + ": " + line);
          }
          filePermission = c - '0';
          hasNewFileMode = type == LineType.NEW_FILE_MODE;
        }
        case DELETED_FILE_MODE -> {
          hasDeletedFileMode = true;
          if (!Objects.equals(oldFileStr, newFileStr)) {
            // The git header doesn't tell for sure which file is meant, so rely on the "--- " line.
            oldFileStr = null;
            oldFile = null;
          }
          // Same as for "+++ /dev/null", which is missing if there is no chunk.
          newFileStr = null;
          newFile = null;
        }
        case CHUNK_HEAD -> {
          int pos = line.indexOf("@@", 2);
          String headerStr = line.substring(0, pos + 2);
          patchContent.add(headerStr);
          header = new ChunkHeader(headerStr);
          oldLineCount = 0;
          newLineCount = 0;
          isReadingChunk = true;
        }
        case CHUNK_ADD -> {
          newLineCount++;
          patchContent.add(line);
          result = header.check(oldLineCount, newLineCount);
          if (result == Result.COMPLETE) {
            isReadingChunk = false;
          } else if (result == Result.ERROR) {
            throw new PatchFailedException(
                "Wrong chunk detected near line "
                    + (i + 1)
                    + ": "
                    + line
                    + ", does not expect an added line here.");
          }
        }
        case CHUNK_DEL -> {
          oldLineCount++;
          patchContent.add(line);
          result = header.check(oldLineCount, newLineCount);
          if (result == Result.COMPLETE) {
            isReadingChunk = false;
          } else if (result == Result.ERROR) {
            throw new PatchFailedException(
                "Wrong chunk detected near line "
                    + (i + 1)
                    + ": "
                    + line
                    + ", does not expect a deleted line here.");
          }
        }
        case CHUNK_EQL -> {
          oldLineCount++;
          newLineCount++;
          patchContent.add(line);
          result = header.check(oldLineCount, newLineCount);
          if (result == Result.COMPLETE) {
            isReadingChunk = false;
          } else if (result == Result.ERROR) {
            throw new PatchFailedException(
                "Wrong chunk detected near line "
                    + (i + 1)
                    + ": "
                    + line
                    + ", does not expect a context line here.");
          }
        }
        case CHUNK_NO_NEWLINE -> {
          if (!patchContent.isEmpty() && header != null) {
            patchContent.add(line);
          }
        }
        case RENAME_FROM -> {
          hasRenameFrom = true;
          renameFrom = line.substring("rename from ".length());
          if (oldFileStr == null) {
            oldFileStr = extractUnprefixedPath(line, "rename from ", strip, i + 1);
            oldFile = getFilePath(oldFileStr, outputDirectory, i + 1);
          }
        }
        case RENAME_TO -> {
          hasRenameTo = true;
          if (newFileStr == null) {
            newFileStr = extractUnprefixedPath(line, "rename to ", strip, i + 1);
            newFile = getFilePath(newFileStr, outputDirectory, i + 1);
          }
          if (hasRenameFrom) {
            // The git header alone can be misleading: "diff --git a/foo bar b/foo" is a rename of
            // "foo bar", but also looks like two paths that both are "foo" without a prefix.
            List<String> paths =
                extractRenamedGitHeaderPaths(
                    patchFileLines.get(gitHeaderLocation - 1),
                    renameFrom,
                    line.substring("rename to ".length()));
            if (!paths.isEmpty()) {
              oldFileStr = Strings.emptyToNull(stripPath(paths.get(0), strip));
              oldFile = getFilePath(oldFileStr, outputDirectory, i + 1);
              newFileStr = Strings.emptyToNull(stripPath(paths.get(1), strip));
              newFile = getFilePath(newFileStr, outputDirectory, i + 1);
            }
          }
        }
        case COPY_TO -> {
          if (newFileStr == null) {
            newFileStr = extractUnprefixedPath(line, "copy to ", strip, i + 1);
            newFile = getFilePath(newFileStr, outputDirectory, i + 1);
          }
          if (singleFile == null || singleFile.equals(newFile)) {
            throw new PatchFailedException(
                String.format(
                    "Cannot create %s at line %d, copying a file is not supported.",
                    newFileStr, i + 1));
          }
        }
        case BINARY_PATCH -> {
          if (singleFile == null || singleFile.equals(newFile)) {
            String fileStr = newFileStr != null ? newFileStr : oldFileStr;
            if (fileStr == null) {
              // The git header is ambiguous, but it still tells the user which file is meant.
              fileStr = patchFileLines.get(gitHeaderLocation - 1);
            }
            throw new PatchFailedException(
                String.format(
                    "Cannot patch %s at line %d, binary patches are not supported.",
                    fileStr, i + 1));
          }
        }
        case OTHER_GIT_LINE, GIT_HEADER, UNKNOWN -> {}
      }
    }
  }

  private PatchUtil() {}
}
