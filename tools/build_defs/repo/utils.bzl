# Copyright 2018 The Bazel Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# WARNING:
# https://github.com/bazelbuild/bazel/issues/17713
# .bzl files in this package (tools/build_defs/repo) are evaluated
# in a Starlark environment without "@_builtins" injection, and must not refer
# to symbols associated with build/workspace .bzl files

"""Utils for manipulating external repositories, once fetched.

### Setup

These utilities are intended to be used by other repository rules. They
can be loaded as follows.

```python
load(
    "@bazel_tools//tools/build_defs/repo:utils.bzl",
    "workspace_and_buildfile",
    "patch",
    "update_attrs",
)
```
"""

# Temporary directory for downloading remote patch files.
_REMOTE_PATCH_DIR = ".tmp_remote_patches"

# Name preserved for backwards compatibility only - this function used to
# write a WORKSPACE file if requested.
def workspace_and_buildfile(ctx):
    """Utility function for writing a BUILD file.

    This rule is intended to be used in the implementation function of a
    repository rule.
    It assumes the parameters `name`, `build_file`, and `build_file_content` to
    be present in `ctx.attr`; the latter two possibly with value None.

    Args:
      ctx: The repository context of the repository rule calling this utility
        function.
    """
    if ctx.attr.build_file and ctx.attr.build_file_content:
        ctx.fail("Only one of build_file and build_file_content can be provided.")

    if ctx.attr.build_file:
        ctx.copy(ctx.attr.build_file, "BUILD.bazel")
    elif ctx.attr.build_file_content:
        ctx.file("BUILD.bazel", ctx.attr.build_file_content)

def apply_overlay(ctx, root, overlay_dir):
    """Copies an in-repository overlay into the fetched source root.

    Uses disjoint staging and the repository context's normal copy checks.
    Overlay files are non-executable, like ordinary Bazel configuration files.

    Args:
      ctx: The repository context.
      root: The materialized source root.
      overlay_dir: A relative directory inside root.
    """
    if not overlay_dir:
        return

    if any([part in ("", ".", "..", ".git") for part in overlay_dir.split("/")]) or "\\" in overlay_dir or ":" in overlay_dir:
        fail("overlay_dir must be a relative repository directory: " + overlay_dir)
    source = root.get_child(overlay_dir)
    if not source.is_dir or source.realpath != source:
        fail("overlay_dir must name an existing directory: " + overlay_dir)

    # Select a staging name that cannot collide with a fetched or overlaid entry.
    names = {entry.basename.lower(): True for entry in root.readdir() + source.readdir()}
    staging_name = ".bazel_overlay"
    for _ in range(len(names) + 1):
        if staging_name not in names:
            break
        staging_name += "_"
    staging = root.get_child(staging_name)
    ctx.copy(source, staging, executable = False, watch_src = "no")
    for entry in staging.readdir():
        if entry.basename.lower() == ".git":
            fail("overlay_dir must not contain Git metadata")
        ctx.copy(entry, root.get_child(entry.basename), executable = False, watch_src = "no")
    ctx.delete(staging)

def _is_windows(ctx):
    return ctx.os.name.lower().find("windows") != -1

def _use_native_patch(patch_args):
    """If patch_args only contains -p<NUM> options, we can use the native patch implementation."""
    for arg in patch_args:
        if not arg.startswith("-p"):
            return False
    return True

def _expand_workspace(ctx, urls):
    # URLs of files in a registry at file://%workspace%/... keep %workspace% so
    # that the repo definition doesn't depend on the location of the workspace.
    workspace_root = str(ctx.workspace_root)
    return [url.replace("%workspace%", workspace_root) for url in urls]

def _download_patch(ctx, patch_url, integrity, auth = None):
    name = patch_url.split("/")[-1]
    patch_path = ctx.path(_REMOTE_PATCH_DIR).get_child(name)
    urls = _expand_workspace(ctx, [patch_url])
    download_info = ctx.download(
        urls,
        patch_path,
        canonical_id = ctx.attr.canonical_id,
        auth = get_auth(ctx, urls) if auth == None else auth,
        integrity = integrity,
    )
    return patch_path, download_info

def download_remote_files(ctx, auth = None):
    """Utility function for downloading remote files.

    This rule is intended to be used in the implementation function of
    a repository rule. It assumes the parameters `remote_file_urls` and
    `remote_file_integrity` to be present in `ctx.attr`.

    Existing files will be overwritten.

    Args:
      ctx: The repository context of the repository rule calling this utility
        function.
      auth: An optional dict specifying authentication information for some of the URLs.

    Returns:
        dict mapping file paths to a download info.
    """
    pending = {}
    for path, remote_file_urls in ctx.attr.remote_file_urls.items():
        urls = _expand_workspace(ctx, remote_file_urls)
        pending[path] = ctx.download(
            urls,
            path,
            canonical_id = ctx.attr.canonical_id,
            auth = get_auth(ctx, urls) if auth == None else auth,
            integrity = ctx.attr.remote_file_integrity.get(path, ""),
            block = False,
            # Overlaid files may be shell scripts.
            executable = True,
        )

    # Wait until the requests are done
    return {path: token.wait() for path, token in pending.items()}

def patch(ctx, patches = None, patch_cmds = None, patch_cmds_win = None, patch_tool = None, patch_args = None, auth = None, patch_directory = None):
    """Implementation of patching an already extracted repository.

    This rule is intended to be used in the implementation function of
    a repository rule. If the parameters `patches`, `patch_tool`,
    `patch_args`, `patch_cmds`, `patch_cmds_win` and `patch_directory`
    are not specified then they are taken from `ctx.attr`.

    Args:
      ctx: The repository context of the repository rule calling this utility
        function.
      patches: The patch files to apply. List of strings, Labels, or paths.
      patch_cmds: Bash commands to run for patching, passed one at a
        time to bash -c. List of strings
      patch_cmds_win: Powershell commands to run for patching, passed
        one at a time to powershell /c. List of strings. If the
        boolean value of this parameter is false, patch_cmds will be
        used and this parameter will be ignored.
      patch_tool: Path of the patch tool to execute for applying
        patches. String.
      patch_args: Arguments to pass to the patch tool. List of strings.
      auth: An optional dict specifying authentication information for some of the URLs.
      patch_directory: Directory relative to the repository root in which to
        apply `patches` and run `patch_cmds`. Remote patches are always applied
        at the repository root. Defaults to the repository root.

    Returns:
        dict mapping remote patch URLs to a download info.
    """
    bash_exe = ctx.os.environ["BAZEL_SH"] if "BAZEL_SH" in ctx.os.environ else "bash"
    powershell_exe = ctx.os.environ["BAZEL_POWERSHELL"] if "BAZEL_POWERSHELL" in ctx.os.environ else "powershell.exe"

    if patches == None:
        patches = []
    if hasattr(ctx.attr, "patches") and ctx.attr.patches:
        patches += ctx.attr.patches

    remote_patches = {}
    remote_patch_strip = 0
    if hasattr(ctx.attr, "remote_patches") and ctx.attr.remote_patches:
        if hasattr(ctx.attr, "remote_patch_strip"):
            remote_patch_strip = ctx.attr.remote_patch_strip
        remote_patches = ctx.attr.remote_patches

    if patch_cmds == None and hasattr(ctx.attr, "patch_cmds"):
        patch_cmds = ctx.attr.patch_cmds
    if patch_cmds == None:
        patch_cmds = []

    if patch_cmds_win == None and hasattr(ctx.attr, "patch_cmds_win"):
        patch_cmds_win = ctx.attr.patch_cmds_win
    if patch_cmds_win == None:
        patch_cmds_win = []

    if patch_tool == None and hasattr(ctx.attr, "patch_tool"):
        patch_tool = ctx.attr.patch_tool
    if not patch_tool:
        patch_tool = "patch"
        native_patch = True
    else:
        native_patch = False

    if patch_args == None and hasattr(ctx.attr, "patch_args"):
        patch_args = ctx.attr.patch_args
    if patch_args == None:
        patch_args = []

    if hasattr(ctx.attr, "patch_strip"):
        new_patch_args = ["-p%s" % ctx.attr.patch_strip]
        new_patch_args.extend(patch_args)
        patch_args = new_patch_args

    if patch_directory == None and hasattr(ctx.attr, "patch_directory"):
        patch_directory = ctx.attr.patch_directory

    if len(remote_patches) > 0 or len(patches) > 0 or len(patch_cmds) > 0:
        ctx.report_progress("Patching repository")

    # Apply remote patches
    remote_patches_download_info = {}
    for patch_url in remote_patches:
        integrity = remote_patches[patch_url]
        patchfile, download_info = _download_patch(ctx, patch_url, integrity, auth)
        remote_patches_download_info[patch_url] = download_info
        ctx.patch(patchfile, remote_patch_strip)
        ctx.delete(patchfile)
    ctx.delete(ctx.path(_REMOTE_PATCH_DIR))

    # Support for the remote_module_file_urls attribute, which is only meant for
    # internal use by Bazel when defining a Bazel module repository.
    # Download the module file after applying remote (i.e., registry) patches
    # since modules may decide to patch their packaged module and the patch may
    # not apply to the file checked in to the registry.
    # Download the module file before applying local patches since users should
    # still be able to modify it via a single_version_override.
    remote_module_file_urls = getattr(ctx.attr, "remote_module_file_urls", [])
    if remote_module_file_urls:
        if not ctx.attr.remote_module_file_integrity:
            fail("remote_module_file_integrity must be set when remote_module_file_urls is set")
        ctx.delete("MODULE.bazel")
        remote_module_file_urls = _expand_workspace(ctx, remote_module_file_urls)
        ctx.download(
            remote_module_file_urls,
            "MODULE.bazel",
            auth = get_auth(ctx, remote_module_file_urls),
            integrity = ctx.attr.remote_module_file_integrity,
        )

    # Apply local patches
    if native_patch and _use_native_patch(patch_args):
        if patch_args:
            strip = int(patch_args[-1][2:])
        else:
            strip = 0
        for patchfile in patches:
            ctx.patch(patchfile, strip, directory = patch_directory or "")
    else:
        for patchfile in patches:
            # Auto-watching also permits patches generated inside this repository.
            ctx.read(patchfile, watch = "auto")
            command = "{patchtool} {patch_args} < {patchfile}".format(
                patchtool = patch_tool,
                patchfile = ctx.path(patchfile),
                patch_args = " ".join([
                    "'%s'" % arg
                    for arg in patch_args
                ]),
            )
            st = ctx.execute([bash_exe, "-c", command], working_directory = patch_directory or "")
            if st.return_code:
                fail("Error applying patch %s:\n%s%s" %
                     (str(patchfile), st.stderr, st.stdout))

    if _is_windows(ctx) and patch_cmds_win:
        for cmd in patch_cmds_win:
            st = ctx.execute([powershell_exe, "/c", cmd], working_directory = patch_directory or "")
            if st.return_code:
                fail("Error applying patch command %s:\n%s%s" %
                     (cmd, st.stdout, st.stderr))
    else:
        for cmd in patch_cmds:
            st = ctx.execute([bash_exe, "-c", cmd], working_directory = patch_directory or "")
            if st.return_code:
                fail("Error applying patch command %s:\n%s%s" %
                     (cmd, st.stdout, st.stderr))

    return remote_patches_download_info

def update_attrs(orig, keys, override):
    """Utility function for altering and adding the specified attributes to a particular repository rule invocation.

     This is used to make a rule reproducible.

    Args:
        orig: dict of actually set attributes (either explicitly or implicitly)
            by a particular rule invocation
        keys: complete set of attributes defined on this rule
        override: dict of attributes to override or add to orig

    Returns:
        dict of attributes with the keys from override inserted/updated
    """
    result = {}
    for key in keys:
        if hasattr(orig, key):
            result[key] = getattr(orig, key)
    result["name"] = orig.name
    result.update(override)
    return result

def maybe(repo_rule, name, **kwargs):
    """Utility function for only adding a repository if it's not already present.

    This is to implement safe repositories.bzl macro documented in
    https://bazel.build/rules/deploying#dependencies.

    Args:
        repo_rule: repository rule function.
        name: name of the repository to create.
        **kwargs: remaining arguments that are passed to the repo_rule function.

    Returns:
        Nothing, defines the repository when needed as a side-effect.
    """
    if not native.existing_rule(name):
        repo_rule(name = name, **kwargs)

def read_netrc(ctx, filename):
    """Utility function to parse at least a basic .netrc file.

    Args:
      ctx: The repository context of the repository rule calling this utility
        function.
      filename: the name of the .netrc file to read

    Returns:
      dict mapping a machine names to a dict with the information provided
      about them
    """

    # Do not cause the repo rule to rerun due to changes to auth info when it is
    # successful. Failures are not cached.
    contents = ctx.read(filename, watch = "no")
    return parse_netrc(contents, filename)

def parse_netrc(contents, filename = "a .netrc file"):
    """Utility function to parse at least a basic .netrc file.

    Args:
      contents: input for the parser.
      filename: filename to use in error messages, if any.

    Returns:
      dict mapping a machine names to a dict with the information provided
      about them
    """

    # Parse the file. This is mainly a token-based update of a simple state
    # machine, but we need to keep the line structure to correctly determine
    # the end of a `macdef` command.
    netrc = {}
    currentmachinename = None
    currentmachine = {}
    macdef = None
    currentmacro = ""
    cmd = None
    for line in contents.splitlines():
        if line.startswith("#"):
            # Comments start with #. Ignore these lines.
            continue
        elif macdef:
            # as we're in a macro, just determine if we reached the end.
            if line:
                currentmacro += line + "\n"
            else:
                # reached end of macro, add it
                currentmachine[macdef] = currentmacro
                macdef = None
                currentmacro = ""
        else:
            line = line.replace("\t", " ")

            # Essentially line.split(None) which starlark does not support.
            tokens = [
                w.strip()
                for w in line.split(" ")
                if len(w.strip()) > 0
            ]
            for token in tokens:
                if cmd:
                    # we have a command that expects another argument
                    if cmd == "machine":
                        # a new machine definition was provided, so save the
                        # old one, if present
                        if not currentmachinename == None:
                            netrc[currentmachinename] = currentmachine
                        currentmachine = {}
                        currentmachinename = token
                    elif cmd == "macdef":
                        macdef = "macdef %s" % (token,)
                        # a new macro definition; the documentation says
                        # "its contents begin with the next .netrc line [...]",
                        # so should there really be tokens left in the current
                        # line, they're not part of the macro.

                    else:
                        currentmachine[cmd] = token
                    cmd = None
                elif token in [
                    "machine",
                    "login",
                    "password",
                    "account",
                    "macdef",
                ]:
                    # command takes one argument
                    cmd = token
                elif token == "default":
                    # defines the default machine; again, store old machine
                    if not currentmachinename == None:
                        netrc[currentmachinename] = currentmachine

                    # We use the empty string for the default machine, as that
                    # can never be a valid hostname ("default" could be, in the
                    # default search domain).
                    currentmachinename = ""
                    currentmachine = {}
                else:
                    fail("Unexpected token '%s' while reading %s" % (token, filename))
    if not currentmachinename == None:
        netrc[currentmachinename] = currentmachine
    return netrc

# The characters that use_netrc accepts in the port, the host name and the IPv6
# address of a URL. RFC 3986 allows more of them in a host, e.g.,
# percent-encoded ones, but URLs with such a host are ignored.
_DIGITS = "0123456789"
_HOST_NAME_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" + _DIGITS + "-._"
_IPV6_ADDRESS_CHARS = "abcdefABCDEF" + _DIGITS + ":."

def _consists_of(s, chars):
    for c in s.elems():
        if c not in chars:
            return False
    return True

def _get_netrc_host(url):
    """Returns the host of an http(s) URL, for looking it up in a netrc dict.

    The URL is parsed as specified by RFC 3986, section 3.2, so that the result
    is the host that a request for the URL is sent to.

    Args:
      url: the URL.

    Returns:
      the host, including the brackets of an IPv6 address, or None if the URL
      is not an http(s) URL or if its authority is anything but a host name or
      an IPv6 address with an optional port, e.g., if it contains user
      information.
    """
    scheme, separator, rest = url.partition("://")
    if not separator or scheme.lower() not in ["http", "https"]:
        # For other protocols, bazel currently does not support
        # authentication. So ignore them.
        return None

    # The authority ends at the first "/", "?" or "#".
    authority = rest
    for delimiter in ["/", "?", "#"]:
        authority = authority.partition(delimiter)[0]

    # Split off the optional port. A ":" within an IPv6 address doesn't start it.
    host, colon, port = authority.rpartition(":")
    if not colon or "]" in port:
        host, port = authority, ""
    if not _consists_of(port, _DIGITS):
        return None

    if host.startswith("[") and host.endswith("]"):
        # An IPv6 address, which has at least two colons. Keep the brackets, as
        # java.net.URI.getHost() does.
        valid = host.count(":") >= 2 and _consists_of(host[1:-1], _IPV6_ADDRESS_CHARS)
    else:
        valid = host != "" and _consists_of(host, _HOST_NAME_CHARS)
    return host if valid else None

def use_netrc(netrc, urls, patterns):
    """Compute an auth dict from a parsed netrc file and a list of URLs.

    The host of each URL is determined as specified by RFC 3986 and compared
    case-insensitively with the machine names in `netrc` and the keys of
    `patterns`. If several of them differ only in case, an exact match takes
    precedence, otherwise the last one is used. URLs with user information or a
    malformed authority are ignored.

    Args:
      netrc: a netrc file already parsed to a dict, e.g., as obtained from
        read_netrc
      urls: a list of URLs.
      patterns: optional dict of url to authorization patterns

    Returns:
      dict suitable as auth argument for ctx.download; more precisely, the dict
      will map all URLs where the netrc file provides login and password to a
      dict containing the corresponding login, password and optional authorization pattern,
      as well as the mapping of "type" to "basic" or "pattern".
    """
    auth = {}
    patterns = patterns or {}
    netrc_lower = {machine.lower(): info for machine, info in netrc.items()}
    patterns_lower = {host.lower(): pattern for host, pattern in patterns.items()}
    for url in urls:
        host = _get_netrc_host(url)
        if not host:
            continue
        host_lower = host.lower()
        if host in netrc:
            authforhost = netrc[host]
        elif host_lower in netrc_lower:
            authforhost = netrc_lower[host_lower]
        elif "" in netrc:
            authforhost = netrc[""]
        else:
            continue

        pattern = patterns.get(host, patterns_lower.get(host_lower))
        if pattern != None:
            auth_dict = {
                "type": "pattern",
                "pattern": pattern,
            }

            if "login" in authforhost:
                auth_dict["login"] = authforhost["login"]

            if "password" in authforhost:
                auth_dict["password"] = authforhost["password"]

            auth[url] = auth_dict
        elif "password" in authforhost:
            if "login" in authforhost:
                auth[url] = {
                    "type": "basic",
                    "login": authforhost["login"],
                    "password": authforhost["password"],
                }
            else:
                auth[url] = {
                    "type": "pattern",
                    "pattern": "Bearer <password>",
                    "password": authforhost["password"],
                }
        else:
            # buildifier: disable=print
            print("WARNING: Found machine in .netrc for URL %s, but no password." % url)

    return auth

def read_user_netrc(ctx):
    """Read user's default netrc file.

    If the `NETRC` environment variable is set to a non-empty value, the file it
    names is read; as with `read_netrc`, it is an error if that file does not
    exist. Otherwise, `.netrc` in the user's home directory (`$HOME`, or
    `%USERPROFILE%` on Windows) is read if it exists.

    Args:
      ctx: The repository context of the repository rule calling this utility function.

    Returns:
      dict mapping a machine names to a dict with the information provided about them.
    """
    netrc_env = ctx.os.environ.get("NETRC", "")
    if netrc_env:
        return read_netrc(ctx, netrc_env)

    if ctx.os.name.startswith("windows"):
        home_dir = ctx.os.environ.get("USERPROFILE", "")
    else:
        home_dir = ctx.os.environ.get("HOME", "")

    if not home_dir:
        return {}

    netrcfile = "{}/.netrc".format(home_dir)
    if not ctx.path(netrcfile).exists:
        return {}
    return read_netrc(ctx, netrcfile)

def get_auth(ctx, urls):
    """Utility function to obtain the correct auth dict for a list of urls from .netrc file.

    Support optional netrc and auth_patterns attributes if available.

    Args:
      ctx: The repository context of the repository rule calling this utility
        function.
      urls: the list of urls to read

    Returns:
      the auth dict which can be passed to repository_ctx.download
    """
    if hasattr(ctx.attr, "netrc") and ctx.attr.netrc:
        netrc = read_netrc(ctx, ctx.attr.netrc)
    elif "NETRC" in ctx.os.environ:
        netrc = read_netrc(ctx, ctx.os.environ["NETRC"])
    else:
        netrc = read_user_netrc(ctx)
    auth_patterns = {}
    if hasattr(ctx.attr, "auth_patterns") and ctx.attr.auth_patterns:
        auth_patterns = ctx.attr.auth_patterns
    return use_netrc(netrc, urls, auth_patterns)
