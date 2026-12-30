#!/usr/bin/env bash
#
# Copyright 2016 The Bazel Authors. All rights reserved.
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

# Load the test setup defined in the parent directory
CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CURRENT_DIR}/../integration_test_setup.sh" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }

add_to_bazelrc "build --experimental_build_event_upload_strategy=local"

#### SETUP #############################################################

set -e

function set_up() {
  add_bazel_skylib "MODULE.bazel"
  add_rules_shell "MODULE.bazel"

  mkdir -p pkg
  touch pkg/somesourcefile
  cat > pkg/true.sh <<'EOF'
#!/bin/sh
[ -n "${XML_OUTPUT_FILE}" ] && touch "${XML_OUTPUT_FILE}"
exit 0
EOF
  chmod 755 pkg/true.sh
  cat > pkg/false.sh <<'EOF'
#!/bin/sh
[ -n "${XML_OUTPUT_FILE}" ] && touch "${XML_OUTPUT_FILE}"
exit 1
EOF
  chmod 755 pkg/false.sh
  cat > pkg/slowtest.sh <<'EOF'
#!/bin/sh
sleep 1
exit 0
EOF
  chmod 755 pkg/slowtest.sh
  touch pkg/sourcefileA pkg/sourcefileB pkg/sourcefileC
  cat > pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

exports_files(["somesourcefile"])
sh_test(
  name = "true",
  srcs = ["true.sh"],
  size = "small",
)
sh_test(
  name = "slow",
  srcs = ["slowtest.sh"],
)
test_suite(
  name = "suite",
  tests = ["true"],
)
sh_test(
  name = "flaky",
  srcs = ["false.sh"],
  flaky = True,
)
genrule(
  name = "fails_to_build",
  outs = ["fails_to_build.txt"],
  cmd = "echo This build will fail && false",
  executable = 1,
)
sh_test(
  name = "test_that_fails_to_build",
  srcs = [":fails_to_build"],
)
genrule(
  name = "output_files_and_tags",
  outs = ["out1.txt"],
  cmd = "echo foo > \"$@\"",
  tags = ["tag1", "tag2"]
)
action_listener(
    name = "listener",
    mnemonics = ["Genrule"],
    extra_actions = [":extra"],
    visibility = ["//visibility:public"],
)
extra_action(
   name = "extra",
   cmd = "echo Hello World",
)
filegroup(
  name = "innergroup",
  srcs = ["sourcefileA", "sourcefileB"],
)
filegroup(
  name = "outergroup",
  srcs = ["sourcefileC", ":innergroup"],
)
genrule(
  name = "not_a_test",
  outs = ["not_a_test.txt"],
  cmd = "touch $@",
)
EOF
cat > simpleaspect.bzl <<'EOF'
def _simple_aspect_impl(target, ctx):
    for orig_out in ctx.rule.attr.outs:
        aspect_out = ctx.actions.declare_file(orig_out.name + ".aspect")
        ctx.actions.write(
            output=aspect_out,
            content = "Hello from aspect")
    return [OutputGroupInfo(aspect_out=depset([aspect_out]))]

simple_aspect = aspect(implementation=_simple_aspect_impl)
EOF
cat > failingaspect.bzl <<'EOF'
def _failing_aspect_impl(target, ctx):
    for orig_out in ctx.rule.attr.outs.to_list():
        aspect_out = ctx.actions.declare_file(orig_out.name + ".aspect")
        ctx.actions.run_shell(
            inputs = [],
            outputs = [aspect_out],
            command = "false",
        )
    return [OutputGroupInfo(aspect_out=depset([aspect_out]))]

failing_aspect = aspect(implementation=_failing_aspect_impl)
EOF
cat > semifailingaspect.bzl <<'EOF'
def _semifailing_aspect_impl(target, ctx):
    if not ctx.rule.attr.outs:
        return [OutputGroupInfo()]
    bad_outputs = list()
    good_outputs = list()
    mixed_outputs = list()
    for out in ctx.rule.attr.outs:
        if out.name[0] == "f":
            aspect_out = ctx.actions.declare_file(out.name + ".aspect.bad")
            bad_outputs.append(aspect_out)
            cmd = "false"
        else:
            aspect_out = ctx.actions.declare_file(out.name + ".aspect.good")
            good_outputs.append(aspect_out)
            cmd = "echo %s > %s" % (out.name, aspect_out.path)
        ctx.actions.run_shell(
            inputs = [],
            outputs = [aspect_out],
            command = cmd,
        )
        mixed_out = ctx.actions.declare_file(out.name + ".aspect.mixed")
        if out.name[3] == "2":  # only matches "out2.txt"
            cmd = "false"
        else:
            cmd = "echo %s > %s" % (out.name, mixed_out.path)
        mixed_outputs.append(mixed_out)
        ctx.actions.run_shell(
            inputs = [],
            outputs = [mixed_out],
            command = cmd,
        )
    return [OutputGroupInfo(**{
        "bad-aspect-out": depset(bad_outputs),
        "good-aspect-out": depset(good_outputs),
        "mixed-aspect-out": depset(mixed_outputs),
    })]

semifailing_aspect = aspect(implementation = _semifailing_aspect_impl)
EOF
cat > requiringaspect.bzl <<'EOF'
load(":simpleaspect.bzl", "simple_aspect")
def _requiring_aspect_impl(target, ctx):
    for orig_out in ctx.rule.attr.outs:
        aspect_out = ctx.actions.declare_file(orig_out.name + ".requiring")
        ctx.actions.write(
            output=aspect_out,
            content = "Hello from requiring aspect")
    return [OutputGroupInfo(aspect_out=depset([aspect_out]))]

requiring_aspect = aspect(
    implementation=_requiring_aspect_impl,
    requires=[simple_aspect],
)
EOF
mkdir -p semifailingpkg/
cat > semifailingpkg/BUILD <<'EOF'
genrule(
  name = "semifail",
  outs = ["out1.txt", "out2.txt", "failingout1.txt"],
  cmd = "for f in $(OUTS); do echo foo > $(RULEDIR)/$$f; done"
)
EOF
touch BUILD
cat > sample_workspace_status <<'EOF'
#!/bin/sh
echo SAMPLE_WORKSPACE_STATUS workspace_status_value
EOF
chmod  755 sample_workspace_status
mkdir -p visibility/hidden
cat > visibility/hidden/BUILD <<'EOF'
genrule(
    name = "hello",
    outs = ["hello.txt"],
    cmd = "echo Hello World > $@",
)
EOF
cat > visibility/BUILD <<'EOF'
genrule(
    name = "cannotsee",
    outs = ["cannotsee.txt"],
    srcs = ["//visibility/hidden:hello"],
    cmd = "cp $< $@",
)

genrule(
    name = "indirect",
    outs = ["indirect.txt"],
    srcs = [":cannotsee"],
    cmd = "cp $< $@",
)
genrule(
    name = "cannotsee2",
    outs = ["cannotsee2.txt"],
    srcs = ["//visibility/hidden:hello"],
    cmd = "cp $< $@",
)
genrule(
    name = "indirect2",
    outs = ["indirect2.txt"],
    srcs = [":cannotsee2.txt"],
    cmd = "cp $< $@",
)
EOF
mkdir -p failingtool
cat > failingtool/BUILD <<'EOF'
genrule(
    name = "tool",
    outs = ["tool.sh"],
    cmd = "false",
)
genrule(
    name = "usestool",
    outs = ["out.txt"],
    tools = [":tool"],
    cmd = "$(location :tool) > $@",
)
EOF
mkdir -p alias/actual
cat > alias/actual/BUILD <<'EOF'
genrule(
  name = "it",
  outs = ["it.txt"],
  cmd = "touch $@",
  visibility = ["//:__subpackages__"],
)
EOF
cat > alias/BUILD <<'EOF'
alias(
  name = "it",
  actual = "//alias/actual:it",
)
EOF
mkdir -p chain
cat > chain/BUILD <<'EOF'
genrule(
  name = "entry0",
  outs = ["entry0.txt"],
  cmd = "echo Hello0; touch $@",
)
EOF
for i in `seq 1 10`
do
    cat >> chain/BUILD <<EOF
genrule(
  name = "entry$i",
  outs = ["entry$i.txt"],
  srcs = [ "entry$(( $i - 1)).txt" ],
  cmd = "echo Hello$i; cp \$< \$@",
)
EOF
done
mkdir -p outputgroups
cat > outputgroups/rules.bzl <<EOF
def _my_rule_impl(ctx):
    group_kwargs = {}
    for name, exit in (("foo", 0), ("bar", 0), ("baz", 1), ("skip", 0)):
        outfile = ctx.actions.declare_file(ctx.label.name + "-" + name + ".out")
        ctx.actions.run_shell(
            outputs = [outfile],
            command = "printf %s > %s && exit %d" % (name, outfile.path, exit),
        )
        group_kwargs[name + "_outputs"] = depset([outfile])
    for name, exit, suffix in (
      ("foo", 1, ".fail.out"), ("bar", 0, ".ok.out"), ("bar", 0, ".ok.out2"),
      ("bar", 0, ".ok.out3"), ("bar", 0, ".ok.out4"), ("bar", 0, ".ok.out5")):
        outfile = ctx.actions.declare_file(ctx.label.name + "-" + name + suffix)
        ctx.actions.run_shell(
            outputs = [outfile],
            command = "printf %s > %s && exit %d" % (name, outfile.path, exit),
        )
        group_kwargs[name + "_outputs"] = depset(
            [outfile], transitive=[group_kwargs[name + "_outputs"]])
    valid = ctx.actions.declare_file(ctx.label.name + "-valid")
    ctx.actions.run_shell(
        outputs = [valid],
        command = "printf valid > %s && exit %d" % (valid.path, 0),
    )
    group_kwargs["_validation"] = depset([valid])
    return [OutputGroupInfo(**group_kwargs)]

my_rule = rule(implementation = _my_rule_impl, attrs = {
    "outs": attr.output_list(),
})
EOF
cat > outputgroups/BUILD <<EOF
load("//outputgroups:rules.bzl", "my_rule")
my_rule(name = "my_lib", outs=[])
EOF
}

function tear_down() {
  bazel shutdown
  rm -f bep.txt
}

#### TESTS #############################################################

function test_basic() {
  # Basic properties of the event stream
  # - a completed target explicitly requested should be reported
  # - after success the stream should close naturally, without any
  #   reports about aborted events
  # - the command line is reported in structured and unstructured form
  # - the target_kind is reported
  # - for single-configuration builds, there is precisely one configuration
  #   event reported; also make variables are shown
  bazel test -k --build_event_text_file=$TEST_log --tool_tag=MyFancyTool pkg:true \
    || fail "bazel test failed"
  expect_log 'pkg:true'
  # Command line
  expect_log_once 'args: "test"'
  expect_log_once 'args: "--build_event_text_file='
  expect_log_once 'args: "-k"'
  expect_log_once 'args: "--tool_tag=MyFancyTool"'
  expect_log_once 'args: "pkg:true"'

  # Options parsed. Since cmd_line lines are a substring of the equivalent
  # explicit_cmd_line lines, we expect 2 instances for these.
  expect_log_n 'cmd_line: "--tool_tag=MyFancyTool"' 2
  expect_log_n 'cmd_line: "--keep_going"' 2
  expect_log_once 'explicit_cmd_line: "--keep_going"'
  expect_log_once 'explicit_cmd_line: "--tool_tag=MyFancyTool"'
  expect_log_once 'tool_tag: "MyFancyTool"'

  # Structured command line. Expect the explicit flags to appear twice,
  # in the canonical and original command lines. We did not pass a tool
  # command line, but still expect an empty report.
  expect_log 'command_line_label: "original"'
  expect_log 'command_line_label: "canonical"'
  expect_log 'command_line_label: "tool"'

  expect_log_n 'combined_form: "-k"' 2
  expect_log_n 'option_name: "keep_going"' 2
  expect_log 'option_value: "1"' # too vague to count.

  expect_log_n 'combined_form: "--tool_tag=MyFancyTool"' 2
  expect_log_n 'option_name: "tool_tag"' 2
  expect_log_n 'option_value: "MyFancyTool"' 2

  expect_log_n "combined_form: \"--build_event_text_file=${TEST_log}\"" 2
  expect_log_n 'option_name: "build_event_text_file"' 2
  expect_log_n "option_value: \"${TEST_log}\"" 2

  expect_log_n 'chunk: "test"' 2
  expect_log_n 'chunk: "pkg:true"' 2

  # Build Finished
  expect_log 'build_finished'
  expect_log 'SUCCESS'
  expect_log 'finish_time'
  expect_log_once 'last_message: true'
  expect_not_log 'aborted'
  expect_log_once '^build_tool_logs'

  # Target kind for the sh_test
  expect_log 'target_kind:.*sh'

  # Test size should be reported
  expect_log 'test_size: SMALL'

  # Configuration reported with make variables
  expect_log_once '^configuration '
  expect_log 'key: "TARGET_CPU"'
}

function test_target_information_early() {
  # Verify that certain information is present in the log as part of
  # the TargetConfigured event (verifying that it comes at least before
  # the first TargetCompleted event, which is fine, if we only ask for
  # a single target).
  bazel test --build_event_text_file=$TEST_log pkg:true \
    || fail "bazel test failed"
  expect_log '^completed'
  ed $TEST_log <<'EOF'
1
/^completed/+1,$d
a
...[cut here]
.
w
q
EOF
  expect_log 'target_kind:.*sh'
  expect_log 'test_size: SMALL'

  bazel build --verbose_failures --build_event_text_file=$TEST_log \
    pkg:output_files_and_tags || fail "bazel build failed"
  expect_log '^completed'
  ed $TEST_log <<'EOF'
1
/^completed/+1,$d
a
...[cut here]
.
w
q
EOF
  expect_log 'tag1'
  expect_log 'tag2'
}

function test_workspace_status() {
  bazel test --build_event_text_file=$TEST_log \
     --workspace_status_command=sample_workspace_status pkg:true \
    || fail "bazel test failed"
  expect_log_once '^workspace_status'
  expect_log 'key.*SAMPLE_WORKSPACE_STATUS'
  expect_log 'value.*workspace_status_value'
}

function test_target_summary() {
  bazel test --experimental_bep_target_summary \
      --build_event_text_file=$TEST_log pkg:true \
    || fail "bazel test failed"
  expect_log_once '^test_summary '
  expect_log_once '^target_summary '
  expect_log_once 'overall_test_status: PASSED'
}

function test_suite() {
  # ...same true when running a test suite containing that test
  bazel test --build_event_text_file=$TEST_log pkg:suite \
    || fail "bazel test failed"
  expect_log 'pkg:true'
  expect_not_log 'aborted'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
  expect_log_once 'test_suite_expansions'
  expect_log_once 'suite_label: "//pkg:suite"'
  expect_log_once 'test_labels: "//pkg:true"'
}

function test_test_summary() {
  # Requesting a test, we expect
  # - precisely one test summary (for the single test we run)
  # - that is properly chained (no additional progress events)
  # - the correct overall status being reported
  bazel test --build_event_text_file=$TEST_log pkg:true \
    || fail "bazel test failed"
  expect_log_once '^test_summary '
  expect_not_log 'aborted'
  expect_log 'status.*PASSED'
  expect_not_log 'status.*FAILED'
  expect_not_log 'status.*FLAKY'
}

function test_target_summary_for_test() {
  bazel test --experimental_bep_target_summary \
      --build_event_text_file="$TEST_log" //pkg:true \
    || fail "bazel test failed"
  expect_log_once '^test_summary '
  expect_not_log 'aborted'
  expect_not_log 'status.*FAILED'
  expect_not_log 'status.*FLAKY'
  expect_log_once '^target_summary '
  expect_log_once 'overall_test_status: PASSED'
}

function test_test_individual_results() {
  # Requesting a test, we expect
  # - precisely one test summary (for the single test we run)
  # - that is properly chained (no additional progress events)
  bazel test --build_event_text_file=$TEST_log \
    --runs_per_test=2 pkg:true \
    || fail "bazel test failed"
  expect_log '^test_result'
  expect_log 'run.*1'
  expect_log 'status.*PASSED'
  expect_log_once '^test_summary '
  expect_not_log 'aborted'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_test_attempts() {
  # Run a failing test declared as flaky.
  # We expect to see 3 attempts to happen, and also find the 3 xml files
  # mentioned in the stream.
  # Moreover, as the test consistently fails, we expect the overall status
  # to be reported as failure.
  (bazel test --experimental_bep_target_summary \
      --build_event_text_file=$TEST_log pkg:flaky \
    && fail "test failure expected" ) || true
  expect_log 'attempt.*1$'
  expect_log 'attempt.*2$'
  expect_log 'attempt.*3$'
  expect_log_once '^test_summary '
  expect_log 'status.*FAILED'
  expect_log_once '^target_summary '
  expect_log_once 'overall_test_status.*FAILED'
  expect_not_log 'status.*PASSED'
  expect_not_log 'status.*FLAKY'
  expect_not_log 'aborted'
  expect_log '^test_result'
  expect_log 'test_action_output'
  expect_log 'flaky/.*_1.xml'
  expect_log 'flaky/.*_2.xml'
  expect_log 'flaky/.*test.xml'
  expect_log 'name:.*test.log'
  expect_log 'name:.*test.xml'
  expect_log 'name:.*TESTS_FAILED'
  expect_not_log 'name:.*SUCCESS'
}

function test_undeclared_output_annotations() {
  mkdir -p undeclared_annotations || fail "mkdir undeclared_annotations failed"
  cat > undeclared_annotations/undeclared_annotations_test.sh <<'EOF'
#!/bin/sh

base=$TEST_UNDECLARED_OUTPUTS_ANNOTATIONS_DIR
[ -d $base ] || exit 2
[ ! -e $base/1.txt ]] | exit 2

echo "some information" > $base/something.part
EOF
  chmod u+x undeclared_annotations/undeclared_annotations_test.sh
  cat > undeclared_annotations/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")
sh_test(name='bep_undeclared_test', srcs=['undeclared_annotations_test.sh'], tags=['local'])
EOF
  bazel test  --build_event_text_file="${TEST_log}" //undeclared_annotations:bep_undeclared_test || fail "Expected success"
  expect_log 'test_result'
  expect_log 'test.outputs_manifest__ANNOTATIONS'
  expect_not_log 'test.outputs_manifest__ANNOTATIONS.pb'
}

function test_undeclared_output_annotations_pb() {
  mkdir -p undeclared_annotations || fail "mkdir undeclared_annotations failed"
  cat > undeclared_annotations/undeclared_annotations_test.sh <<'EOF'
#!/bin/sh

base=$TEST_UNDECLARED_OUTPUTS_ANNOTATIONS_DIR
[ -d $base ] || exit 2
[ ! -e $base/1.txt ]] | exit 2

echo "some information" > $base/something.pb
EOF
  chmod u+x undeclared_annotations/undeclared_annotations_test.sh
  cat > undeclared_annotations/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")
sh_test(name='bep_undeclared_pb_test', srcs=['undeclared_annotations_test.sh'], tags=['local'])
EOF

  bazel test --build_event_text_file="${TEST_log}" //undeclared_annotations:bep_undeclared_pb_test || fail "Expected success"
  expect_log 'test_result'
  expect_log 'test.outputs_manifest__ANNOTATIONS.pb'
}

function test_test_runtime() {
  bazel test --build_event_text_file=$TEST_log pkg:slow \
    || fail "bazel test failed"
  expect_log 'pkg:slow'
  expect_log '^test_result'
  expect_log 'test_attempt_duration_millis.*[1-9]'
  expect_log 'build_finished'
  expect_log 'SUCCESS'
  expect_log 'finish_time'
  expect_not_log 'aborted'
}

function test_test_start_times() {
  # Verify that the start time of a test is reported, regardless whether
  # it was cached or not.
  bazel clean
  bazel test --build_event_text_file=$TEST_log pkg:true \
    || fail "bazel test failed"
  expect_log 'test_attempt_start_millis_epoch.*[1-9]'
  expect_not_log 'cached_locally'
  bazel test --build_event_text_file=$TEST_log pkg:true \
    || fail "bazel test failed"
  expect_log 'test_attempt_start_millis_epoch.*[1-9]'
  expect_log 'cached_locally.*true'
}

function test_test_attempts_multi_runs() {
  # Check individual test attempts. Even in more complicated
  # situations, with some test rerun and some not, all events are properly
  # announced by the test actions (and not chained into the progress events).
  ( bazel test --build_event_text_file=$TEST_log \
    --runs_per_test=2 pkg:true pkg:flaky \
    && fail "test failure expected" ) || true
  expect_log 'run.*1'
  expect_log 'attempt.*2'
  expect_not_log 'aborted'
}

function test_test_attempts_multi_runs_flake_detection() {
  # Check individual test attempts. Even in more complicated
  # situations, with some test rerun and some not, all events are properly
  # announced by the test actions (and not chained into the progress events).
  ( bazel test --build_event_text_file=$TEST_log \
    --runs_per_test=2 --runs_per_test_detects_flakes pkg:true pkg:flaky \
    && fail "test failure expected" ) || true
  expect_log 'run.*1'
  expect_log 'attempt.*2'
  expect_not_log 'aborted'
}

function test_cached_test_results() {
  # Verify that both, clean and cached test results are reported correctly,
  # including the appropriate reference to log files.
  bazel clean
  bazel test --build_event_text_file=$TEST_log pkg:true \
    || fail "Clean testing pkg:true failed"
  expect_log '^test_result'
  expect_log 'name:.*test.log'
  expect_log 'name:.*test.xml'
  expect_not_log 'cached_locally'
  expect_not_log 'aborted'
  bazel test --build_event_text_file=$TEST_log pkg:true \
    || fail "Second testing of pkg:true failed"
  expect_log '^test_result'
  expect_log 'name:.*test.log'
  expect_log 'name:.*test.xml'
  expect_log 'cached_locally'
  expect_not_log 'aborted'
}

function test_target_complete() {
  bazel build --verbose_failures --build_event_text_file=$TEST_log \
  pkg:output_files_and_tags || fail "bazel build failed"
  expect_log 'output_group'
  expect_log 'out1.txt'
  expect_log 'tag1'
  expect_log 'tag2'
}

function test_target_summary_for_build() {
  bazel build --experimental_bep_target_summary --verbose_failures \
      --build_event_text_file=$TEST_log pkg:output_files_and_tags \
    || fail "bazel build failed"
  expect_log 'output_group'
  expect_log 'out1.txt'
  expect_log 'tag1'
  expect_log 'tag2'
  expect_log_once '^target_summary '
  expect_log_once 'overall_build_success.*true'
  expect_not_log 'overall_test_status'
}

function test_test_target_complete() {
    bazel test --build_event_text_file="${TEST_log}" pkg:true \
          || tail "expected success"
    expect_log_once '^completed'

    cp "${TEST_log}" complete_event
    ed complete_event <<'EOF'
1
/^complete
1,.-1d
/^}
+1,$d
w
q
EOF
    grep -q 'output_group' complete_event \
        || fail "expected reference to output in complete event"

    expect_log 'name: *"pkg/true.sh"'
}

function test_extra_action() {
  # verify that normal successful actions are not reported, but extra actions
  # are
  bazel build --build_event_text_file=$TEST_log \
    pkg:output_files_and_tags || fail "bazel build failed"
  expect_not_log '^action'
  bazel build --build_event_text_file=$TEST_log \
    --experimental_action_listener=pkg:listener \
    pkg:output_files_and_tags || fail "bazel build with listener failed"
  expect_log '^action'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_action_ids() {
  bazel build --build_event_text_file=$TEST_log \
    --experimental_action_listener=pkg:listener \
    pkg:output_files_and_tags || fail "bazel build with listener failed"
  expect_log '^action'

  # Action ids should contain label and configuration if those exist.
  # Assumes action_completed id is 6 lines long
  for id_line in $(grep -n 'action_completed {' $TEST_log | cut -f 1 -d :)
  do
    sed -n "$id_line,$((id_line+6))p" $TEST_log > "$TEST_TMPDIR/event_id.txt"
    assert_contains '.*primary_output: .*' "$TEST_TMPDIR/event_id.txt"
    assert_contains '.*label: .*' "$TEST_TMPDIR/event_id.txt"
    assert_contains '.*configuration.*' "$TEST_TMPDIR/event_id.txt"
    assert_contains '.*id: .*' "$TEST_TMPDIR/event_id.txt"
  done
}

function test_bep_output_groups() {
  # In outputgroups/rules.bzl, the `my_rule` definition defines four output
  # groups with different (successful/failed) action counts:
  #    1. foo_outputs (1 successful/1 failed)
  #    2. bar_outputs (6/0)
  #    3. baz_outputs (0/1)
  #    4. skip_outputs (1/0)
  #    5. _validation implicit with --run_validations (1/0)
  #
  # We request the first three output groups and expect foo_outputs and
  # bar_outputs to appear in BEP, because both groups have at least one
  # successful action.
  bazel build //outputgroups:my_lib \
   --keep_going\
   --build_event_text_file=bep_output \
   --build_event_json_file="$TEST_log" \
   --build_event_max_named_set_of_file_entries=1 \
   --run_validations \
   --output_groups=foo_outputs,bar_outputs,baz_outputs \
    && fail "expected failure" || true

  for name in foo bar; do
    expect_log "\"name\":\"${name}_outputs\""
    expect_log "\"name\":\"outputgroups/my_lib-${name}.out\""
  done
  expect_log "\"name\":\"foo_outputs\".*\"incomplete\":true"
  # Verify that a URI is produced for foo's successful action's output but not
  # its failed action's output.
  expect_log "\"name\":\"outputgroups/my_lib-foo.out\",\"uri\":"
  expect_not_log "\"name\":\"outputgroups/my_lib-foo.fail.out\",\"uri\":"
  # Verify that a URI is produced for all of bar's successful actions' outputs.
  for suffix in out out2 out3 out4 out5; do
    expect_log "\"name\":\"outputgroups/my_lib-bar.ok.${suffix}\",\"uri\":"
  done
  # Verify that nested NamedSetOfFiles structure is preserved in BEP.
  expect_log "namedSet.*\"1\".*bar.ok.*fileSets.*\"2\""
  expect_log "namedSet.*\"2\".*bar.ok.*fileSets.*\"3\""
  expect_log "namedSet.*\"3\".*bar.ok.*fileSets.*\"4\""

  for name in baz skip; do
    expect_not_log "\"name\":\"${name}_outputs\""
    expect_not_log "\"name\":\"outputgroups/my_lib-${name}.out\""
  done
  expect_not_log "-valid\""  # validation outputs shouldn't appear in BEP
}

function test_action_timing_details() {
  mkdir -p demo
  cat >demo/BUILD <<'EOF'
genrule(
    name = "passrule",
    outs = ["pass.out"],
    cmd = "echo passrule > $(location pass.out); true",
)
genrule(
    name = "failrule",
    outs = ["fail.out"],
    cmd = "echo failrule > $(location fail.out); false",
)
EOF

  bazel build //demo:passrule //demo:failrule \
     --keep_going \
     --spawn_strategy=local \
     --genrule_strategy=local \
     --build_event_publish_all_actions \
     --build_event_json_file="$TEST_log" \
    && fail "expected failure"
  # Successful and failed action start/end times should be present and take
  # place after the year 1999.
  local -r _DATE_PATTERN='[2-9][0-9][0-9][0-9]-[0-3][0-9]-[0-3][0-9]'
  local -r _TIME_PATTERN='[0-2][0-9]:[0-6][0-9]:[0-6][0-9]\.[0-9][0-9]*'
  local -r _DATETIME_PATTERN="${_DATE_PATTERN}"T"${_TIME_PATTERN}"Z
  expect_log '{"id":{"action.*pass.out.*startTime":"'"${_DATETIME_PATTERN}"
  expect_log '{"id":{"action.*pass.out.*endTime":"'"${_DATETIME_PATTERN}"
  expect_log '{"id":{"action.*fail.out.*startTime":"'"${_DATETIME_PATTERN}"
  expect_log '{"id":{"action.*fail.out.*endTime":"'"${_DATETIME_PATTERN}"
}

function test_aspect_artifacts() {
  bazel build --build_event_text_file=$TEST_log \
    --aspects=simpleaspect.bzl%simple_aspect \
    --output_groups=aspect_out \
    pkg:output_files_and_tags || fail "bazel build failed"
  expect_log 'aspect.*simple_aspect'
  expect_log 'name.*aspect_out'
  expect_log 'name.*out1.txt.aspect'
  expect_not_log 'aborted'
  expect_log_n '^configured' 2
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_aspect_target_summary() {
  bazel build --build_event_text_file=$TEST_log \
    --experimental_bep_target_summary \
    --aspects=simpleaspect.bzl%simple_aspect \
    --output_groups=aspect_out \
    pkg:output_files_and_tags || fail "bazel build failed"
  expect_not_log 'aborted'
  expect_log_n '^configured' 2
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
  expect_log_n '^completed' 2
  expect_log_once '^target_summary '
  expect_log_once 'overall_build_success.*true'
}

function test_aspect_with_failing_target_summary() {
  mkdir -p demo
  cat >demo/BUILD <<'EOF'
genrule(
    name = "failrule",
    outs = ["fail.out"],
    cmd = "echo failrule > $(location fail.out); false",
)
EOF

  bazel build --keep_going --build_event_text_file=$TEST_log \
    --experimental_bep_target_summary \
    --aspects=simpleaspect.bzl%simple_aspect \
    --output_groups=default,aspect_out \
    //demo:failrule && fail "bazel build unexpectedly succeeded"
  expect_not_log 'aborted'
  expect_log_n '^configured' 2
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
  expect_log_n '^completed' 2
  expect_log_once '^target_summary '
  expect_not_log 'overall_build_success.*true'
}

function test_aspect_with_requires_failing_target_summary() {
  mkdir -p demo
  cat >demo/BUILD <<'EOF'
genrule(
    name = "failrule",
    outs = ["fail.out"],
    cmd = "echo failrule > $(location fail.out); false",
)
EOF

  bazel build --keep_going --build_event_text_file=$TEST_log \
    --experimental_bep_target_summary \
    --aspects=requiringaspect.bzl%requiring_aspect \
    --output_groups=default,aspect_out \
    //demo:failrule && fail "bazel build unexpectedly succeeded"
  expect_not_log 'aborted'
  expect_log_n '^configured' 3
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
  expect_log_n '^completed' 3
  expect_log_once '^target_summary '
  expect_not_log 'overall_build_success.*true'
}

function test_failing_aspect() {
  bazel build --build_event_text_file=$TEST_log \
    --aspects=failingaspect.bzl%failing_aspect \
    --output_groups=aspect_out \
    pkg:output_files_and_tags && fail "expected failure" || true
  expect_log 'aspect.*failing_aspect'
  expect_log '^finished'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_aspect_analysis_failure_no_target_summary() {
  bazel build -k --build_event_text_file=$TEST_log \
    --experimental_bep_target_summary \
    --aspects=failingaspect.bzl%failing_aspect \
    --output_groups=aspect_out \
    pkg:output_files_and_tags && fail "expected failure" || true
  expect_log 'aspect.*failing_aspect'
  expect_log '^finished'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
  expect_log_once '^completed '  # target completes due to -k
  # One "aborted" for failed aspect analysis, one for the target_configured
  # event, and one for the target_summary_id announced by "completed" above.
  expect_log_n '^aborted' 3
  expect_not_log '^target_summary '  # no summary due to analysis failure
}

function test_failing_aspect_bep_output_groups() {
  # In outputgroups/rules.bzl, the `my_rule` definition defines four output
  # groups with different (successful/failed) action counts:
  #    1. foo_outputs (1 successful/1 failed)
  #    2. bar_outputs (6/0)
  #    3. baz_outputs (0/1)
  #    4. skip_outputs (1/0)
  #    5. _validation implicit with --run_validations (1/0)
  #
  # We request the first two output groups and expect only bar_outputs to
  # appear in BEP, because all actions contributing to bar_outputs succeeded.
  #
  # Similarly, in semifailingaspect.bzl, the `semifailing_aspect` definition
  # defines two output groups: good-aspect-out and bad-aspect-out. We only
  # expect to see good-aspect-out in BEP because its actions all succeeded.
  bazel build //semifailingpkg:semifail //outputgroups:my_lib \
   --keep_going \
   --build_event_text_file=bep_output \
   --build_event_json_file="$TEST_log" \
   --build_event_max_named_set_of_file_entries=1 \
   --run_validations \
   --experimental_use_validation_aspect \
   --aspects=semifailingaspect.bzl%semifailing_aspect \
   --output_groups=foo_outputs,bar_outputs,good-aspect-out,bad-aspect-out,mixed-aspect-out \
    && fail "expected failure" || true

  for name in foo bar; do
    expect_log "\"name\":\"${name}_outputs\""
    expect_log "\"name\":\"outputgroups/my_lib-${name}.out\""
  done
  # Verify that a URI is produced for foo's successful action's output but not
  # its failed action's output.
  expect_log "\"name\":\"outputgroups/my_lib-foo.out\",\"uri\":"
  expect_not_log "\"name\":\"outputgroups/my_lib-foo.fail.out\",\"uri\":"

  for name in baz skip; do
    expect_not_log "\"name\":\"${name}_outputs\""
    expect_not_log "\"name\":\"outputgroups/my_lib-${name}.out\""
  done

  expect_log "\"name\":\"good-aspect-out\""
  expect_log "\"name\":\"mixed-aspect-out\""
  expect_not_log "\"name\":\"bad-aspect-out\""
  expect_log "\"name\":\"mixed-aspect-out\".*\"incomplete\":true"
  expect_log "\"name\":\"semifailingpkg/out1.txt.aspect.good\",\"uri\":"
  expect_log "\"name\":\"semifailingpkg/out2.txt.aspect.good\",\"uri\":"
  expect_log "\"name\":\"semifailingpkg/out1.txt.aspect.mixed\",\"uri\":"
  expect_not_log "\"name\":\"semifailingpkg/out2.txt.aspect.mixed\",\"uri\":"

  # Validation outputs shouldn't appear in BEP (incl. no output group)
  expect_not_log "-valid\""
  expect_log_n '^{"id":{"targetCompleted":{.*"aspect":"ValidateTarget".*}},"completed":{"success":true}}$' 2
}

function test_build_only() {
  # When building but not testing a test, there won't be a test summary
  # (as nothing was tested), so it should not be announced.
  # Still, no event should only be chained in by progress events.
  bazel build --experimental_bep_target_summary \
      --build_event_text_file=$TEST_log pkg:true \
    || fail "bazel build failed"
  expect_not_log 'aborted'
  expect_not_log 'test_summary '
  expect_log_once '^target_summary '
  # Build Finished
  expect_log 'build_finished'
  expect_log 'finish_time'
  expect_log 'SUCCESS'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_command_whitelisting() {
  # We expect the "help" command to not generate a build-event stream,
  # but the "build" command to do.
  bazel help --build_event_text_file=bep.txt || fail "bazel help failed"
  ( [ -f bep.txt ] && fail "bazel help generated a build-event file" ) || :
  bazel version --build_event_text_file=bep.txt || fail "bazel help failed"
  ( [ -f bep.txt ] && fail "bazel version generated a build-event file" ) || :
  bazel build --build_event_text_file=bep.txt //pkg:true \
      || fail "bazel build failed"
  [ -f bep.txt ] || fail "build did not generate requested build-event file"
}

function test_multiple_transports() {
  # Verifies usage of multiple build event transports at the same time
    outdir=$(mktemp -d ${TEST_TMPDIR}/bazel.XXXXXXXX)
    bazel test \
      --build_event_text_file=${outdir}/test_multiple_transports.txt \
      --build_event_binary_file=${outdir}/test_multiple_transports.bin \
      --build_event_json_file=${outdir}/test_multiple_transports.json \
      pkg:suite || fail "bazel test failed"
  [ -f ${outdir}/test_multiple_transports.txt ] || fail "Missing expected file test_multiple_transports.txt"
  [ -f ${outdir}/test_multiple_transports.bin ] || fail "Missing expected file test_multiple_transports.bin"
  [ -f ${outdir}/test_multiple_transports.json ] || fail "Missing expected file test_multiple_transports.bin"
}

function test_basic_json() {
  # Verify that the json transport writes json files
  bazel test --build_event_json_file=$TEST_log pkg:true \
    || fail "bazel test failed"
  # check for some typical fragments that would be encoded differently in the
  # proto text format.
  expect_log '"started"'
  expect_log '"id"'
  expect_log '"children" *: *\['
  expect_log '"overallSuccess": *true'
}

# Fetches the external repositories that pkg:fails_to_build needs, so that a
# later build has no fetch events. Those also have a "success" field.
function fetch_repos_of_failing_target() {
  bazel build --nobuild pkg:fails_to_build >& "$TEST_log" \
    || fail "analysis failed"
}

function test_root_cause_early() {
  fetch_repos_of_failing_target
  (bazel build --build_event_text_file=$TEST_log \
         pkg:fails_to_build && fail "build failure expected") || true
  # We expect precisely one action being reported (the failed one) and
  # precisely on report on a completed target; moreover, the action has
  # to be reported first.
  expect_log_once '^action'
  expect_log 'type: "Genrule"'
  expect_log_once '^completed'
  expect_not_log 'success: true'
  local naction=`grep -n '^action' $TEST_log | cut -f 1 -d :`
  local ncomplete=`grep -n '^completed' $TEST_log | cut -f 1 -d :`
  [ $naction -lt $ncomplete ] \
      || fail "failed action not before completed target"
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_root_cause_before_target_summary() {
  fetch_repos_of_failing_target
  (bazel build --experimental_bep_target_summary \
         --build_event_text_file=$TEST_log \
         pkg:fails_to_build && fail "build failure expected") || true
  # We expect precisely one action being reported (the failed one) and
  # precisely on report on a completed target; moreover, the action has
  # to be reported first.
  expect_log_once '^action'
  expect_log 'type: "Genrule"'
  expect_log_once '^completed'
  expect_log_once '^target_summary'
  expect_not_log 'success: true'
  local naction=`grep -n '^action' $TEST_log | cut -f 1 -d :`
  local ncomplete=`grep -n '^completed' $TEST_log | cut -f 1 -d :`
  local nsummary=`grep -n '^target_summary' $TEST_log | cut -f 1 -d :`
  [ $naction -lt $ncomplete ] \
      || fail "failed action not before completed target"
  [ $ncomplete -lt $nsummary ] \
      || fail "completed not before target_summary"
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_action_conf() {
  # Verify that the expected configurations for actions are reported.
  # Expect the following configurations:
  # 1. The top-level target configuration
  # 2. Host configuration (since example contains transition to host).
  # 3. Trimmed top-level target configuration (since non-test rule).
  # As the action fails, we expect the configuration of the action to be
  # reported as well.
  # TODO(blaze-configurability-team): remove explicit trim_test_configuration
  # once it is (very soon) default true.
  (bazel build --trim_test_configuration --build_event_text_file=$TEST_log \
         -k failingtool/... && fail "build failure expected") || true
  count=`grep '^configuration' "${TEST_log}" | wc -l`
  [ "${count}" -eq 3 ] || fail "Expected 3 configurations, found $count."
}

function test_loading_failure() {
  # Verify that if loading fails, this is properly reported as the
  # reason for the target expansion event not resulting in targets
  # being expanded.
  (bazel build --build_event_text_file=$TEST_log \
         //does/not/exist && fail "build failure expected") || true
  # One for the target pattern and one for the package.
  expect_log_n 'aborted\ {' 2
  expect_log_n 'reason: LOADING_FAILURE' 2
  expect_log 'name: "//does/not/exist"'
  expect_log 'description.*BUILD file not found'
  expect_not_log 'expanded\ {'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_visibility_failure() {
  (bazel build --experimental_bep_target_summary \
         --build_event_text_file=$TEST_log \
         //visibility:cannotsee && fail "build failure expected") || true
  expect_log 'reason: ANALYSIS_FAILURE'
  expect_log '^aborted'
  expect_not_log '^completed'
  expect_not_log '^target_summary'

  # The same should hold true, if the server has already analyzed the target
  (bazel build --experimental_bep_target_summary \
         --build_event_text_file=$TEST_log \
         //visibility:cannotsee && fail "build failure expected") || true
  expect_log 'reason: ANALYSIS_FAILURE'
  expect_log '^aborted'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
  expect_not_log '^completed'
  expect_not_log '^target_summary'
}

function test_visibility_indirect() {
  # verify that an indirect visibility error is reported, including the
  # target that violates visibility constraints.
  (bazel build --build_event_text_file=$TEST_log \
         //visibility:indirect && fail "build failure expected") || true
  expect_log 'reason: ANALYSIS_FAILURE'
  expect_log '^aborted'
  expect_log '//visibility:cannotsee'
  # There should be precisely one event with target_configured as event id type
  (echo 'g/^id/+1p'; echo 'q') | ed "${TEST_log}" 2>&1 | tail -n +2 > event_id_types
  [ `grep target_configured event_id_types | wc -l` -eq 1 ] \
      || fail "not precisely one target_completed event id"
}

function test_independent_visibility_failures() {
  (bazel build -k --build_event_text_file=$TEST_log \
         //visibility:indirect //visibility:indirect2 \
       && fail "build failure expected") || true
  (echo 'g/^aborted/.,+2p'; echo 'q') | ed "${TEST_log}" 2>&1 | tail -n +2 \
     > aborted_events
  [ `grep '^aborted' aborted_events | wc -l` \
        -eq `grep ANALYSIS_FAILURE aborted_events | wc -l` ] \
      || fail "events should only be aborted due to analysis failure"
}

function test_loading_failure_keep_going() {
  (bazel build --build_event_text_file=$TEST_log \
         -k //does/not/exist && fail "build failure expected") || true
  # One for the target pattern and one for the package.
  expect_log_n 'aborted' 2
  expect_log_n 'reason: LOADING_FAILURE' 2
  expect_log 'name: "//does/not/exist"'
  # We don't expect an expanded message in this case, since all patterns failed.
  expect_log 'description.*BUILD file not found'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_loading_failure_keep_going_two_targets() {
  (bazel build --build_event_text_file=$TEST_log \
         -k //does/not/exist //pkg:somesourcefile && fail "build failure expected") || true
  # One for the target pattern and one for the package.
  expect_log_n 'aborted' 2
  expect_log_n 'reason: LOADING_FAILURE' 2
  expect_log 'name: "//does/not/exist"'
  expect_log_once '^expanded'
  expect_log 'description.*BUILD file not found'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

# TODO(aehlig): readd, once we stop reporting the important artifacts
#               for every target completion
#
# function test_artifact_dedup() {
#   bazel build --build_event_text_file=$TEST_log \
#       pkg:innergroup pkg:outergroup \
#   || fail "bazel build failed"
#   expect_log_once "name.*sourcefileA"
#   expect_log_once "name.*sourcefileB"
#   expect_log_once "name.*sourcefileC"
#   expect_not_log 'aborted'
# }

function test_stdout_stderr_reported() {
  # Verify that bazel's stdout/stderr is included in the build event stream.

  # Make sure we generate enough output on stderr
  bazel clean
  bazel test --build_event_text_file=$TEST_log --curses=no \
        pkg:slow 2>stderr.log || fail "slowtest failed"
  # Take a line that is likely not the output of an action (possibly reported
  # independently in the stream) and still characteristic enough to not occur
  # in the stream by accident. Taking the first line mentioning the test name
  # is likely some form of progress report.
  sample_line=`cat stderr.log | grep 'slow' | head -n 1 | tr '[]\r' '....'`
  echo "Sample regexp of stderr: ${sample_line}"
  expect_log "stderr.*${sample_line}"
}

function test_unbuffered_stdout_stderr() {
   # Verify that the option --bes_outerr_buffer_size ensures that messages are
   # flushed out to the BEP immediately
  bazel clean
  bazel build --build_event_text_file="${TEST_log}" \
        --bes_outerr_buffer_size=1 chain:entry10
  progress_count=$(grep '^progress' "${TEST_log}" | wc -l )
  # As we requested no buffereing, each action output has to be reported
  # immediately, creating an individual progress event.
  [ "${progress_count}" -gt 10 ] || fail "expected at least 10 progress events"
}

function test_srcfiles() {
  # Even if the build target is a source file, the stream should be correctly
  # and bazel shouldn't crash.
    bazel build --build_event_text_file=$TEST_log \
          pkg:somesourcefile || fail "build failed"
  expect_log 'SUCCESS'
  expect_log_n '^configuration' 2
  expect_not_log 'aborted'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_test_fails_to_build() {
  (bazel test --experimental_bep_target_summary \
         --build_event_text_file=$TEST_log \
         pkg:test_that_fails_to_build && fail "test failure expected") || true
  expect_not_log 'test_summary'  # no test_summary events or references to them
  expect_log_once '^target_summary '
  expect_not_log 'overall_build_success'
  expect_log 'last_message: true'
  expect_log 'BUILD_FAILURE'
  expect_log 'last_message: true'
  expect_log 'command_line:.*This build will fail'
  expect_log_once '^build_tool_logs'
}

function test_test_fails_to_build_without_default_output_group() {
  (bazel test --experimental_bep_target_summary \
         --build_event_text_file=$TEST_log \
         --output_groups=extra \
         pkg:test_that_fails_to_build && fail "test failure expected") || true
  expect_not_log 'test_summary'  # no test_summary events or references to them
  expect_log_once '^target_summary '
  expect_not_log 'overall_build_success'
  expect_log 'last_message: true'
  expect_log 'BUILD_FAILURE'
  expect_log 'last_message: true'
  expect_log 'command_line:.*This build will fail'
  expect_log_once '^build_tool_logs'
}

function test_no_tests_found() {
  (bazel test --experimental_bep_target_summary \
         --build_event_text_file=$TEST_log \
         pkg:not_a_test && fail "failure expected") || true
  expect_not_log '^test_summary'
  expect_log_once '^target_summary '
  expect_log 'overall_build_success: true'
  expect_log 'last_message: true'
  expect_log 'NO_TESTS_FOUND'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_no_tests_found_build_failure() {
  (bazel test -k --build_event_text_file=$TEST_log \
         pkg:not_a_test pkg:fails_to_build && fail "failure expected") || true
  expect_not_log '^test_summary'
  expect_log 'last_message: true'
  expect_log 'yet testing was requested'
  expect_log 'BUILD_FAILURE'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
}

function test_alias() {
  bazel build --build_event_text_file=$TEST_log alias/... \
    || fail "build failed"
  # If alias:it would be reported as the underlying alias/actual:it, then
  # there would be no event for alias:it. So we can check the correct reporting
  # by checking for aborted events.
  expect_not_log 'aborted'

  (echo 'g/^completed/?label?p'; echo 'q') | ed "${TEST_log}" 2>&1 | tail -n +2 > completed_labels
  cat completed_labels
  grep -q '//alias:it' completed_labels || fail "//alias:it not completed"
  grep -q '//alias/actual:it' completed_labels \
      || fail "//alias/actual:it not completed"
  [ `cat completed_labels | wc -l` -eq 2 ] \
      || fail "more than two targets completed"
  rm -f completed_labels
  bazel build --build_event_text_file=$TEST_log alias:it \
    || fail "build failed"
  expect_log 'label: "//alias:it"'
  expect_not_log 'label: "//alias/actual'
}

function test_circular_dep() {
  touch test.sh
  chmod u+x test.sh
  cat > BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
  name = "circular",
  srcs = ["test.sh"],
  deps = ["circular"],
)
EOF
  (bazel build --build_event_text_file="${TEST_log}" :circular \
      && fail "Expected failure") || :
  expect_log_once 'last_message: true'
  expect_log 'name: "PARSING_FAILURE"'

  (bazel test --build_event_text_file="${TEST_log}" :circular \
      && fail "Expected failure") || :
  expect_log_once 'last_message: true'
  expect_log 'name: "PARSING_FAILURE"'
}

function test_missing_file() {
  cat > BUILD <<'EOF'
filegroup(
  name = "badfilegroup",
  srcs = ["doesnotexist"],
)
EOF
  (bazel build --build_event_text_file="${TEST_log}" :badfilegroup \
    && fail "Expected failure") || :
  # There should be precisely one event with target_completed as event id type
  (echo 'g/^id/+1p'; echo 'q') | ed "${TEST_log}" 2>&1 | tail -n +2 > event_id_types
  [ `grep target_completed event_id_types | wc -l` -eq 1 ] \
      || fail "not precisely one target_completed event id"
  # Moreover, we expect precisely one event identified by an unconfigured label
  [ `grep unconfigured_label event_id_types | wc -l` -eq 1 ] \
      || fail "not precisely one unconfigured_label event id"

  (bazel build -k --build_event_text_file="${TEST_log}" :badfilegroup :doesnotexist \
    && fail "Expected failure") || :
  # There should be precisely two events with target_completed as event id type
  (echo 'g/^id/+1p'; echo 'q') | ed "${TEST_log}" 2>&1 | tail -n +2 > event_id_types
  [ `grep target_completed event_id_types | wc -l` -eq 2 ] \
      || fail "not precisely two target_completed event ids"
  # Moreover, we expect precisely one event identified by an unconfigured label
  [ `grep unconfigured_label event_id_types | wc -l` -eq 1 ] \
      || fail "not precisely one unconfigured_label event id"
}

function test_tool_command_line() {
  bazel build --experimental_tool_command_line="foo bar" --build_event_text_file=$TEST_log \
    || fail "build failed"

  # Check the arglist
  expect_log_once 'args: "build"'
  expect_log_once 'args: "--experimental_tool_command_line='

  # Structured command line. Expect the explicit flags to appear twice,
  # in the canonical and original command lines
  expect_log 'command_line_label: "original"'
  expect_log 'command_line_label: "canonical"'
  expect_log 'command_line_label: "tool"'

  # Hidden options should not appear in the option lists of the original or
  # canonical command line events
  expect_not_log 'combined_form: "--experimental_tool_command_line='
  expect_not_log 'option_name: "experimental_tool_command_line"'
  expect_not_log 'option_value: "foo bar"'

  # Check the contents of the tool command line
  expect_log_once 'chunk: "foo bar"'
}

function test_noanalyze() {
  bazel build --noanalyze  --experimental_bep_target_summary \
      --build_event_text_file="${TEST_log}" pkg:true \
    || fail "build failed"
  expect_log_once '^aborted'
  expect_log 'reason: NO_ANALYZE'
  expect_log 'last_message: true'
  expect_log_once '^build_tool_logs'
  expect_not_log '^target_summary'
}

function test_nobuild() {
  bazel build --nobuild  --experimental_bep_target_summary \
      --build_event_text_file="${TEST_log}" pkg:true \
    || fail "build failed"
  expect_log_once '^aborted'
  expect_log 'reason: NO_BUILD'
  expect_not_log '^target_summary'
}

function test_server_pid() {
  bazel build --test_output=all --build_event_text_file=bep.txt \
    || fail "Build failed but should have succeeded"
  cat bep.txt | grep server_pid >> "$TEST_log"
  expect_log_once "server_pid:.*$(bazel info server_pid)$"
}

function test_bep_report_only_important_artifacts() {
  bazel build --test_output=all --build_event_text_file=bep.txt \
    //pkg:true || fail "Build failed but should have succeeded"
  cat bep.txt >> "$TEST_log"
  expect_not_log "_hidden_top_level_INTERNAL_"
}

function test_starlark_flags() {
  cat >> build_setting.bzl <<EOF
def _build_setting_impl(ctx):
  return []
int_setting = rule(
  implementation = _build_setting_impl,
  build_setting = config.int(flag=True)
)
EOF
  cat >> BUILD <<EOF
load('//:build_setting.bzl', 'int_setting')
int_setting(name = 'my_int_setting',
  build_setting_default = 42,
)
EOF

  bazel build --build_event_text_file=bep.txt \
    --//:my_int_setting=666 \
    //pkg:true || fail "Build failed but should have succeeded"
  cat bep.txt >> "$TEST_log"

  expect_log 'option_name: "//:my_int_setting"'
  expect_log 'option_value: "666"'
}

function test_empty_tree_in_named_files() {
  mkdir -p foo
  cat > foo/rule.bzl <<'EOF'
def _leaf_impl(ctx):
  ctx.actions.write(output = ctx.outputs.out2, content = 'hello\n')
  ctx.actions.write(output = ctx.outputs.out1, content = 'hello\n')
  return [DefaultInfo(files = depset([ctx.outputs.out1, ctx.outputs.out2]))]

def _top_impl(ctx):
  dir = ctx.actions.declare_directory('dir')
  ctx.actions.run_shell(outputs = [dir], command = 'true')
  return [DefaultInfo(files = depset([dir],
                      transitive = [dep[DefaultInfo].files
                                        for dep in ctx.attr.deps]))]

leaf = rule(
    implementation = _leaf_impl,
    attrs = {"out1": attr.output(), "out2": attr.output()},
)

top = rule(
    implementation = _top_impl,
    attrs = { "deps": attr.label_list()}
)
EOF
  cat > foo/BUILD <<'EOF'
load('//foo:rule.bzl', 'leaf', 'top')

leaf(name = 'leaf', out1 = '1.out', out2 = '2.out')
top(name = 'top', deps = [':leaf'])
EOF

  bazel build --build_event_text_file=bep.txt //foo:top >& "$TEST_log" \
      || fail "Expected success"
  expect_not_log ClassCastException
  cat bep.txt > "$TEST_log"
  expect_log "1.out"
  expect_log "2.out"
}

function test_tree_to_split_in_named_files() {
  mkdir -p foo
  cat > foo/rule.bzl <<'EOF'
def _leaf_impl(ctx):
  ctx.actions.write(output = ctx.outputs.out2, content = 'hello\n')
  ctx.actions.write(output = ctx.outputs.out1, content = 'hello\n')
  return [DefaultInfo(files = depset([ctx.outputs.out1, ctx.outputs.out2]))]

def _top_impl(ctx):
  dir = ctx.actions.declare_directory('dir')
  ctx.actions.run_shell(outputs = [dir],
                        command = 'touch %s/{out1,out2,out3}' % dir.path)
  return [DefaultInfo(files = depset([dir],
                      transitive = [dep[DefaultInfo].files
                                        for dep in ctx.attr.deps]))]

leaf = rule(
    implementation = _leaf_impl,
    attrs = {"out1": attr.output(), "out2": attr.output()},
)

top = rule(
    implementation = _top_impl,
    attrs = { "deps": attr.label_list()}
)
EOF
  cat > foo/BUILD <<'EOF'
load('//foo:rule.bzl', 'leaf', 'top')

leaf(name = 'leaf', out1 = '1.out', out2 = '2.out')
top(name = 'top', deps = [':leaf'])
EOF

  bazel build --build_event_text_file=bep.txt \
      --build_event_max_named_set_of_file_entries=2 //foo:top >& "$TEST_log" \
      || fail "Expected success"
  mv bep.txt "$TEST_log"
  # Depending on a hard-coded index is a bit brittle, but 0 should be the index
  # of the top-level nested set at least.
  # Strip newlines. BSD grep doesn't support -z, so use tr first.
  tr -s <"$TEST_log" '\n' ' ' |
      grep -q \
          'event { id { named_set { id: "0" } } named_set_of_files { file_sets { id: "[0-9]" } file_sets { id: "[0-9]" } } }' \
      || fail "Couldn't find top-level named set"
}

function test_memory_profile() {
  bazel build --build_event_text_file=bep.txt --memory_profile=/dev/null \
      >& "$TEST_log" || fail "Expected success"
  cp bep.txt "$TEST_log" || fail "cp failed"
  # Non-zero used heap size.
  expect_log 'used_heap_size_post_build: [1-9]'
}

function test_skyframe_stats() {
  mkdir -p a
  echo 'filegroup(name="a")' > a/BUILD

  bazel build --build_event_json_file=bep.json //a >& "$TEST_log" || fail "build failed"
  cp bep.json "$TEST_log" || fail "cp failed"
  expect_log '"skyfunctionName":"PACKAGE","count":'

  bazel build --build_event_json_file=bep.json //a >& "$TEST_log" || fail "build failed"
  cp bep.json "$TEST_log" || fail "cp failed"

  # Check that nodes that were requested at the top level but were clean are
  # not reported as having been evaluated (BUILD_INFO is requested at the top
  # level)
  expect_not_log '"skyfunctionName":"BUILD_INFO","count":'
}

function test_build_metrics() {
  mkdir -p a
  cat > a/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name="a", srcs=["a.sh"])
EOF

  cat > a/a.sh <<'EOF'
#!/usr/bin/env bash
exit 0
EOF

  chmod +x a/a.sh

  bazel build --build_event_text_file=bep.txt //a:a || fail "build failed"

  assert_contains "^build_metrics {" bep.txt
  assert_contains "cpu_time_in_ms: " bep.txt

  # Check if null builds still have build metrics
  bazel build --build_event_text_file=bep.txt //a:a || fail "build failed"
  assert_contains "^build_metrics {" bep.txt
}

function test_packages_loaded_contains_only_successfully_loaded_packages() {
  mkdir just-to-get-packages-needed-for-toolchain-resolution
  cat > just-to-get-packages-needed-for-toolchain-resolution/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'whatever')
EOF
  # Do an initial invocation to get Bazel to load packages necessary for
  # toolchain resolution and also the //external package. This way we don't need
  # to bother making careful assertions about these packages in our actual test
  # logic below.
  bazel build --nobuild \
    //just-to-get-packages-needed-for-toolchain-resolution:whatever \
    >& "$TEST_log" || fail "Expected success"

  mkdir successful \
    dep-of-successful \
    unsuccessful-because-of-illegal-load \
    unsuccessful-because-of-BUILD-file-syntax-error \
    unsuccessful-because-of-BUILD-file-evaluation-error
  cat > successful/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(
  name = 'successful',
  deps = ['//dep-of-successful:dep'],
)
EOF
  cat > dep-of-successful/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'dep', visibility = ['//visibility:public'])
EOF
  # We use 3 different sorts of package loading errors to exercise different
  # parts of the code...
  #
  # ... for this sort of BUILD file, PackageFunction notices the illegal load
  # statement after parsing the file and doesn't proceed to BUILD file
  # evaluation. It then throws a Skyframe error.
  cat > unsuccessful-because-of-illegal-load/BUILD <<'EOF'
load('//no/such/package:f.bzl', 'doesntmatter')
EOF
  # ... for this sort of BUILD file, PackageFunction notices the illegal syntax
  # after parsing the BUILD file and doesn't proceed to BUILD file evaluation.
  # But it doesn't throw a Skyframe error (instead, it returns a PackageValue
  # that has an errorful Package).
  cat > unsuccessful-because-of-BUILD-file-syntax-error/BUILD <<'EOF'
@
EOF
  # ... for this sort of BUILD file, PackageFunction parses it successfully and
  # then evaluates it. PackageFunction then encounters the evaluation error and
  # returns a PackageValue that has an errorful Package.
  cat > unsuccessful-because-of-BUILD-file-evaluation-error/BUILD <<'EOF'
fail('bad')
EOF

  bazel build \
    --nobuild \
    --keep_going \
    --build_event_text_file=bep.txt \
    --bes_upload_mode=wait_for_upload_complete \
    --experimental_ui_debug_all_events \
    --show_progress_rate_limit=-1 \
    //successful:all \
    //unsuccessful-because-of-illegal-load:all \
    //unsuccessful-because-of-BUILD-file-syntax-error:all \
    //unsuccessful-because-of-BUILD-file-evaluation-error:all \
    >& "$TEST_log" && fail "Expected failure"
  expect_log "unsuccessful-because-of-illegal-load.*Label '//no/such/package:f.bzl' is invalid because 'no/such/package' is not a package"
  expect_log "unsuccessful-because-of-BUILD-file-syntax-error.*invalid character: '@'"
  expect_log "Error: bad"

  # On this invocation, Bazel attempts to load exactly 5 packages.
  expect_log_n "PROGRESS.*Loading package" 5
  # This package is attempted to be loaded during the target parsing phase.
  expect_log "Loading package: successful"
  # This package is attempted to be loaded during the target parsing phase.
  expect_log "Loading package: unsuccessful-because-of-illegal-load"
  # This package is attempted to be loaded during the target parsing phase.
  expect_log "Loading package: unsuccessful-because-of-BUILD-file-syntax-error"
  # This package is attempted to be loaded during the target parsing phase.
  expect_log "Loading package: unsuccessful-because-of-BUILD-file-evaluation-error"
  # This package is attempted to be loaded while traversing the dep edge
  # //successful:successful -> //dep-of-successful:dep during the analysis
  # phase.
  expect_log "Loading package: dep-of-successful"

  cp bep.txt "$TEST_log" || fail "cp failed"
  # In contrast, the metric in the BEP counts only successfully loaded packages
  # Of the 5 packages that are attempted to be loaded, 2 were successful:
  #   * //successful
  #   * //dep-of-successful
  expect_log 'packages_loaded: 2'
}

function test_glob_filesystem_operation_cost() {
  local p="test_glob_filesystem_operation_cost"
  mkdir -p "$p" "$p/c"
  touch "$p/a"
  touch "$p/b"
  touch "$p/c/c.txt"
  mkdir "$p/d"
  for subdir in d/1 d/2 d/1/1 d/1/2 d/2/1 d/2/2
  do
    local dir="$p/$subdir"
    mkdir -p "$dir"
    touch "$dir/a.txt"
    touch "$dir/b.txt"
    touch "$dir/c.txt"
  done
  cat > "$p/BUILD" <<'EOF'
# These two glob calls share the same filesystem operation of readdir(p).
# Since that directory has 5 dirents, this operation has cost 1+5 = 6.
glob(["*a"])
glob(["*b"])

# This will do a direct stat of p/c/c.txt, so it has cost 1.
glob(["c/c.txt"])

# This will do a readdir on each recursive subdir of d. 3 dirs of those (d, d/1,
# and d/2) have 5 dirents each and 4 dirs of those (d/1/1, d/1/2, d/2/1, d/2/2)
# have 3 dirents each . So this glob has cost 3*(1+5) + 4*(1+3) = 34.
glob(["d/**"])

# Therefore the total glob filesystem operation cost is 6 + 1 + 34 = 41.
EOF

  bazel build \
    --nobuild \
    --build_event_json_file=bep.json \
    --experimental_publish_package_metrics_in_bep \
    "//$p:BUILD"
  cp bep.json "$TEST_log" || fail "cp failed"
  # packageLoadMetrics has two "name" entries: "name":"tools/python", then
  # "name":"test_glob_filesystem_operation_cost". We're interested in the latter.
  expect_log '"packageLoadMetrics":\[.*"name":"test_glob_filesystem_operation_cost"[^}]*"globFilesystemOperationCost":"41"'
}

function test_java_version_info_in_build_started() {
  mkdir -p a
  touch a/BUILD
  bazel build --nobuild //a:all --build_event_text_file=bep.txt \
    >/dev/null 2>&1 || fail "build failed"
  assert_contains "java_version_info {" bep.txt
  assert_contains 'java_version: ".\+"' bep.txt
  assert_contains "java_major_version: [0-9]\+" bep.txt
  if grep -sq 'java_version: "[0-9]\+\\.[1-9]' bep.txt; then
    # Due to proto default values, java_minor_version will be set in the BEP
    # textproto file only if the minor version is not 0.
    assert_contains "java_minor_version: [0-9]\+" bep.txt
  fi
}

function test_bes_upload_failure_does_not_block_run() {
  mkdir -p bes_run_fail
  cat > bes_run_fail/hello.sh <<'EOF'
#!/bin/bash
echo "HELLO_FROM_BINARY"
EOF
  chmod +x bes_run_fail/hello.sh
  cat > bes_run_fail/BUILD <<'EOF'
genrule(
    name = "hello",
    srcs = ["hello.sh"],
    outs = ["hello_bin.sh"],
    cmd = "cp $< $@ && chmod +x $@",
    executable = 1,
)
EOF

  # Run with a bogus BES backend.
  # We expect Bazel to report the error but still execute the binary.
  bazel run //bes_run_fail:hello \
      --bes_backend=localhost:1234 \
      --bes_upload_mode=wait_for_upload_complete \
      &> $TEST_log || fail "bazel run failed"

  expect_log "The Build Event Protocol upload failed"
  expect_log "HELLO_FROM_BINARY"
}

# Builds the given targets, which must fail, and logs the subject and location
# from the failure detail of the BuildFinished event.
function log_failure_subject_and_location() {
  bazel build --build_event_text_file=bep.txt "$@" >& "$TEST_log" \
    && fail "build succeeded"
  sed -n '/^finished {/,/^}/p' bep.txt \
    | grep -A 3 -E '^    (location \{|subject:)' > "$TEST_log" || true
}

function test_failure_detail_of_missing_package() {
  mkdir -p failing
  cat > failing/BUILD <<'EOF'
filegroup(name = "ok")
filegroup(name = "bad", srcs = ["//missing/pkg:lib"])
filegroup(name = "top", srcs = [":bad"])
EOF

  log_failure_subject_and_location //missing/pkg:lib
  expect_log 'subject: "missing/pkg"'

  # The location is that of the target with the wrong dependency.
  log_failure_subject_and_location //failing:top
  expect_log 'subject: "missing/pkg"'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 2'
}

function test_failure_detail_of_missing_target() {
  mkdir -p failing
  cat > failing/BUILD <<'EOF'
filegroup(name = "ok")
filegroup(name = "bad", srcs = ["//pkg:nope"])
filegroup(name = "top", srcs = [":bad"])
EOF

  log_failure_subject_and_location //pkg:nope
  expect_log 'subject: "//pkg:nope"'

  log_failure_subject_and_location //failing:top
  expect_log 'subject: "//pkg:nope"'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 2'
}

function test_failure_detail_of_failing_rule() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
def _impl(ctx):
    fail("not today")

failing_rule = rule(implementation = _impl)
EOF
  cat > failing/BUILD <<'EOF'
load(":defs.bzl", "failing_rule")

failing_rule(name = "bad")

filegroup(name = "top", srcs = [":bad"])
EOF

  # Names the target that failed, not the one that was requested.
  log_failure_subject_and_location //failing:top
  expect_log 'subject: "//failing:bad"'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 3'
}

function test_failure_detail_of_missing_toolchain() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
def _impl(ctx):
    pass

needs_toolchain = rule(
    implementation = _impl,
    toolchains = ["//failing:some_toolchain_type"],
)
EOF
  cat > failing/BUILD <<'EOF'
load(":defs.bzl", "needs_toolchain")

toolchain_type(name = "some_toolchain_type")

needs_toolchain(name = "bad")

filegroup(name = "top", srcs = [":bad"])
EOF

  log_failure_subject_and_location //failing:top
  expect_log 'subject: "//failing:some_toolchain_type"'
  expect_log 'code: NO_MATCHING_TOOLCHAIN'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 5'
}

# Writes a target //failing:bad that needs a toolchain with the given
# target_settings, and a target //failing:top that depends on it. The toolchain
# is //failing:toolchain, which the build has to register.
function write_toolchain_with_target_setting() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
def _impl(ctx):
    return [platform_common.ToolchainInfo()]

toolchain_impl = rule(implementation = _impl)

needs_toolchain = rule(
    implementation = _impl,
    toolchains = ["//failing:toolchain_type"],
)
EOF
  cat > failing/BUILD <<EOF
load(":defs.bzl", "needs_toolchain", "toolchain_impl")

toolchain_type(name = "toolchain_type")

toolchain_impl(name = "impl")

toolchain(
    name = "toolchain",
    target_settings = ["$1"],
    toolchain = ":impl",
    toolchain_type = ":toolchain_type",
)

needs_toolchain(name = "bad")

filegroup(name = "top", srcs = [":bad"])
EOF
}

# A dependency's toolchain error keeps the code of the error that it wraps.
function test_failure_detail_of_toolchain_with_invalid_target_setting() {
  write_toolchain_with_target_setting ":setting"
  cat >> failing/BUILD <<'EOF'

config_feature_flag(
    name = "flag",
    allowed_values = ["a", "b"],
    default_value = "a",
)

config_setting(name = "setting", flag_values = {":flag": "b"})
EOF

  log_failure_subject_and_location //failing:top \
    --extra_toolchains=//failing:toolchain \
    --enforce_transitive_configs_for_config_feature_flag
  expect_log 'subject: "//failing:bad"'
  expect_log 'line: 14'
  expect_log 'code: INVALID_CONFIGURATION'
}

function test_exit_code_of_toolchain_with_io_error() {
  write_toolchain_with_target_setting "//broken:setting"
  mkdir -p broken/unreadable
  cat > broken/BUILD <<'EOF'
filegroup(name = "files", srcs = glob(["**"]))

config_setting(name = "setting", values = {"compilation_mode": "opt"})
EOF
  chmod 000 broken/unreadable
  local exit_code=0
  bazel build --build_event_text_file=bep.txt \
    --extra_toolchains=//failing:toolchain //failing:top >& "$TEST_log" \
    || exit_code=$?
  chmod 755 broken/unreadable
  # An infrastructure failure, as if //failing:bad was built directly.
  assert_equals 36 "$exit_code"
  cp bep.txt "$TEST_log"
  expect_log 'code: GLOB_IO_EXCEPTION'
}

# Logs the failure detail of the Aborted events that have the given line, such
# as 'name: "//foo"', in their id.
function log_failure_detail_of_aborted() {
  awk -v line="$1" '
      /^id \{/ { in_id = 1; matches = 0 }
      in_id && index($0, line) { matches = 1 }
      /^\}/ { in_id = 0; in_aborted = 0 }
      /^aborted \{/ { in_aborted = matches }
      in_aborted && /^  failure_detail \{/ { in_detail = 1 }
      in_detail { print }
      /^  \}/ { in_detail = 0 }' bep.txt > "$TEST_log"
}

function test_failure_detail_of_aborted_package() {
  mkdir -p eval_error syntax_error wrong_label/sub missing_dep
  cat > eval_error/defs.bzl <<'EOF'
def my_macro():
    fail("not today")
EOF
  cat > eval_error/BUILD <<'EOF'
load(":defs.bzl", "my_macro")

my_macro()
EOF
  cat > syntax_error/BUILD <<'EOF'
filegroup(name = "ok")
this is not Starlark
EOF
  touch wrong_label/sub/BUILD
  cat > wrong_label/BUILD <<'EOF'
filegroup(name = "ok")
filegroup(name = "sub/bad")
EOF
  cat > missing_dep/BUILD <<'EOF'
filegroup(name = "bad", srcs = ["//missing/pkg:lib"])
EOF

  local -r packages="//eval_error:all + //syntax_error:all + //wrong_label:all"
  # The second run gets the errors from the warm server.
  for _ in 1 2; do
    rm -f bep.txt
    bazel query --keep_going --build_event_text_file=bep.txt \
      "deps($packages + //missing_dep:all)" >& "$TEST_log" \
      && fail "query succeeded"

    # The location is that of the innermost call.
    log_failure_detail_of_aborted 'name: "//eval_error"'
    expect_log 'code: STARLARK_EVAL_ERROR'
    expect_log 'subject: "eval_error"'
    expect_log 'file: ".*/eval_error/defs.bzl"'
    expect_log 'line: 2'

    log_failure_detail_of_aborted 'name: "//syntax_error"'
    expect_log 'code: SYNTAX_ERROR'
    expect_log 'subject: "syntax_error"'
    expect_log 'file: ".*/syntax_error/BUILD"'
    expect_log 'line: 2'

    log_failure_detail_of_aborted 'name: "//wrong_label"'
    expect_log 'code: LABEL_CROSSES_PACKAGE_BOUNDARY'
    expect_log 'subject: "wrong_label"'
    expect_log 'file: ".*/wrong_label/BUILD"'
    expect_log 'line: 2'

    log_failure_detail_of_aborted 'name: "//missing/pkg"'
    expect_log 'code: BUILD_FILE_MISSING'
    expect_log 'subject: "missing/pkg"'
  done
}

function test_failure_detail_of_aborted_missing_target() {
  mkdir -p failing
  cat > failing/BUILD <<'EOF'
filegroup(name = "one", srcs = ["//pkg:nope"])
filegroup(name = "two", srcs = ["//pkg:nope"])
EOF

  bazel build --keep_going --build_event_text_file=bep.txt //failing:all \
    >& "$TEST_log" && fail "build succeeded"

  # Two targets have the reference, so the event doesn't have a location.
  log_failure_detail_of_aborted 'unconfigured_label {'
  expect_log_once 'failure_detail'
  expect_log 'code: TARGET_MISSING'
  expect_log 'subject: "//pkg:nope"'
  expect_not_log 'location'

  log_failure_detail_of_aborted 'label: "//failing:one"'
  expect_log 'code: TARGET_MISSING'
  expect_log 'subject: "//pkg:nope"'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 1'
  log_failure_detail_of_aborted 'label: "//failing:two"'
  expect_log 'line: 2'
}

function test_failure_detail_of_aborted_pattern() {
  bazel build --keep_going --nobuild --build_event_text_file=bep.txt \
    //pkg:nope //missing/pkg:all //pkg::wrong >& "$TEST_log" \
    && fail "build succeeded"

  log_failure_detail_of_aborted 'pattern: "//pkg:nope"'
  expect_log 'code: TARGET_MISSING'
  expect_log 'subject: "//pkg:nope"'
  log_failure_detail_of_aborted 'pattern: "//missing/pkg:all"'
  expect_log 'code: BUILD_FILE_MISSING'
  expect_log 'subject: "missing/pkg"'
  log_failure_detail_of_aborted 'pattern: "//pkg::wrong"'
  expect_log 'target_patterns'
}

function test_failure_detail_of_aborted_dependency_cycle() {
  mkdir -p failing
  cat > failing/BUILD <<'EOF'
filegroup(name = "one", srcs = [":two"])
filegroup(name = "two", srcs = [":one"])
EOF

  bazel build --keep_going --build_event_text_file=bep.txt //failing:one \
    >& "$TEST_log" && fail "build succeeded"
  log_failure_detail_of_aborted 'label: "//failing:one"'
  expect_log 'code: CYCLE'
}

function test_failure_detail_of_aborted_targets_with_keep_going() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
def _impl(ctx):
    fail("not today")

failing_rule = rule(implementation = _impl)
EOF
  cat > failing/BUILD <<'EOF'
load(":defs.bzl", "failing_rule")

failing_rule(name = "bad")

filegroup(name = "top", srcs = [":bad"])

filegroup(name = "ok")
EOF

  bazel build --keep_going --build_event_text_file=bep.txt \
    //failing:bad //failing:top //failing:ok >& "$TEST_log" \
    && fail "build succeeded"

  # As a requested target and as a root cause.
  log_failure_detail_of_aborted 'label: "//failing:bad"'
  expect_log_n 'failure_detail' 2
  expect_log_n 'message: .*not today' 2
  expect_log_n 'code: CONFIGURED_VALUE_CREATION_FAILED' 2
  expect_log_n 'subject: "//failing:bad"' 2
  expect_log_n 'file: ".*/failing/BUILD"' 2
  expect_log_n 'line: 3' 2

  log_failure_detail_of_aborted 'label: "//failing:top"'
  expect_log_once 'failure_detail'
  expect_not_log 'message:'
  expect_log 'code: CONFIGURED_VALUE_CREATION_FAILED'
  expect_log 'subject: "//failing:bad"'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 3'

  log_failure_detail_of_aborted 'label: "//failing:ok"'
  expect_not_log 'failure_detail'
}

function test_failure_detail_of_aborted_incompatible_target() {
  mkdir -p failing
  cat > failing/BUILD <<'EOF'
constraint_setting(name = "setting")

constraint_value(name = "value", constraint_setting = ":setting")

filegroup(name = "incompatible", target_compatible_with = [":value"])

filegroup(name = "ok")
EOF

  # With --nobuild and --explain, Bazel doesn't merge analysis and execution.
  for option in --build --nobuild --explain=explain.log; do
    for keep_going in --keep_going --nokeep_going; do
      rm -f bep.txt
      bazel build "$option" "$keep_going" --build_event_text_file=bep.txt \
        //failing:incompatible //failing:ok >& "$TEST_log" \
        && fail "build succeeded"

      log_failure_detail_of_aborted 'label: "//failing:incompatible"'
      expect_log_once 'failure_detail'
      expect_log 'message: "Target //failing:incompatible is incompatible'
      expect_log 'code: INCOMPATIBLE_TARGET_REQUESTED'
      expect_log 'subject: "//failing:incompatible"'
    done
  done
}

function test_failure_detail_of_aborted_incompatible_targets() {
  mkdir -p failing
  cat > failing/BUILD <<'EOF'
constraint_setting(name = "setting")

constraint_value(name = "value", constraint_setting = ":setting")

[filegroup(
    name = name,
    target_compatible_with = [":value"],
) for name in ["one", "two"]]
EOF

  bazel build --nobuild --keep_going --build_event_text_file=bep.txt \
    //failing:one //failing:two >& "$TEST_log" && fail "build succeeded"
  assert_equals 2 "$(grep -c 'reason: ANALYSIS_FAILURE' bep.txt)"
  local name
  for name in one two; do
    log_failure_detail_of_aborted "label: \"//failing:$name\""
    expect_log_once 'code: INCOMPATIBLE_TARGET_REQUESTED'
    expect_log_once "subject: \"//failing:$name\""
  done

  # Bazel stops at the first error.
  bazel build --nobuild --nokeep_going --build_event_text_file=bep.txt \
    //failing:one //failing:two >& "$TEST_log" && fail "build succeeded"
  assert_equals 1 "$(grep -c 'reason: ANALYSIS_FAILURE' bep.txt)"
  assert_equals 1 "$(grep -c 'reason: INCOMPLETE' bep.txt)"
  log_failure_detail_of_aborted 'label: "//failing:'
  expect_log_once 'code: INCOMPATIBLE_TARGET_REQUESTED'
}

function test_failure_detail_of_aborted_aspect() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
def _impl(target, ctx):
    fail("not today")

failing_aspect = aspect(implementation = _impl)
EOF
  cat > failing/BUILD <<'EOF'
filegroup(name = "ok")

filegroup(name = "lib")
EOF

  bazel build --keep_going --build_event_text_file=bep.txt \
    --aspects=//failing:defs.bzl%failing_aspect //failing:lib \
    >& "$TEST_log" && fail "build succeeded"

  # As a requested target and as a root cause.
  log_failure_detail_of_aborted 'label: "//failing:lib"'
  expect_log_n 'failure_detail' 2
  expect_log_n 'message: .*not today' 2
  expect_log_n 'code: ASPECT_CREATION_FAILED' 2
  expect_log_n 'subject: "//failing:lib"' 2
  expect_log_n 'file: ".*/failing/BUILD"' 2
  expect_log_n 'line: 3' 2
}

function check_aspects_on_same_target() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
def _first_impl(target, ctx):
    fail("first error")

def _second_impl(target, ctx):
    fail("second error")

def _rule_impl(ctx):
    pass

_first_aspect = aspect(implementation = _first_impl)
_second_aspect = aspect(implementation = _second_impl)

first_rule = rule(
    implementation = _rule_impl,
    attrs = {"dep": attr.label(aspects = [_first_aspect])},
)
second_rule = rule(
    implementation = _rule_impl,
    attrs = {"dep": attr.label(aspects = [_second_aspect])},
)
EOF
  cat > failing/BUILD <<'EOF'
load(":defs.bzl", "first_rule", "second_rule")

filegroup(name = "lib")

first_rule(name = "first", dep = ":lib")

second_rule(name = "second", dep = ":lib")
EOF

  bazel build --keep_going --build_event_text_file=bep.txt "$@" >& "$TEST_log" \
    && fail "build succeeded"

  log_failure_detail_of_aborted 'label: "//failing:lib"'
  expect_log_n 'code: ASPECT_CREATION_FAILED' 2
  expect_log_once 'message: .*first error'
  expect_log_once 'message: .*second error'

  # Only the message tells which of the two events it is.
  local name
  for name in first second; do
    log_failure_detail_of_aborted "label: \"//failing:$name\""
    expect_log 'code: ASPECT_CREATION_FAILED'
    expect_log 'subject: "//failing:lib"'
    expect_log_once "message: .*$name error"
  done
}

function test_failure_detail_of_aborted_aspects_on_same_target() {
  check_aspects_on_same_target //failing:first //failing:second
}

function test_failure_detail_of_aborted_aspects_on_same_target_reversed() {
  check_aspects_on_same_target //failing:second //failing:first
}

# Unlike other errors, toolchain errors aren't posted when they occur.
function test_failure_detail_of_aborted_aspects_with_toolchain_errors() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
def _aspect_impl(target, ctx):
    return []

def _rule_impl(ctx):
    pass

_first_aspect = aspect(
    implementation = _aspect_impl,
    toolchains = ["//failing:first_type"],
)
_second_aspect = aspect(
    implementation = _aspect_impl,
    toolchains = ["//failing:second_type"],
)

first_rule = rule(
    implementation = _rule_impl,
    attrs = {"dep": attr.label(aspects = [_first_aspect])},
)
second_rule = rule(
    implementation = _rule_impl,
    attrs = {"dep": attr.label(aspects = [_second_aspect])},
)
EOF
  cat > failing/BUILD <<'EOF'
load(":defs.bzl", "first_rule", "second_rule")

toolchain_type(name = "first_type")

toolchain_type(name = "second_type")

filegroup(name = "lib")

first_rule(name = "first", dep = ":lib")

second_rule(name = "second", dep = ":lib")

filegroup(name = "top", srcs = [":first", ":second"])
EOF

  bazel build --keep_going --build_event_text_file=bep.txt //failing:top \
    >& "$TEST_log" && fail "build succeeded"

  log_failure_detail_of_aborted 'label: "//failing:lib"'
  expect_log_once 'failure_detail'
  assert_contains 'description: .*//failing:first_type.*//failing:second_type' bep.txt

  log_failure_detail_of_aborted 'label: "//failing:top"'
  expect_log_once 'failure_detail'
  expect_not_log 'message:'
}

function test_failure_detail_of_aborted_rule_with_several_errors() {
  mkdir -p failing
  cat > failing/defs.bzl <<'EOF'
MissingInfo = provider()

def _impl(ctx):
    pass

needs_info = rule(
    implementation = _impl,
    attrs = {"deps": attr.label_list(providers = [MissingInfo])},
)
EOF
  cat > failing/BUILD <<'EOF'
load(":defs.bzl", "needs_info")

filegroup(name = "one")

filegroup(name = "two")

needs_info(name = "bad", deps = [":one", ":two"])

filegroup(name = "top", srcs = [":bad"])
EOF

  bazel build --keep_going --build_event_text_file=bep.txt //failing:top \
    >& "$TEST_log" && fail "build succeeded"

  log_failure_detail_of_aborted 'label: "//failing:bad"'
  expect_log_once 'failure_detail'
  assert_contains 'description: .*//failing:one.*//failing:two' bep.txt
  expect_log_once 'message: .*//failing:one'

  log_failure_detail_of_aborted 'label: "//failing:top"'
  expect_log_once 'failure_detail'
  expect_not_log 'message:'
}

# The two errors differ only in the message.
function test_failure_detail_of_aborted_root_causes_from_same_line() {
  write_toolchain_with_target_setting ":setting"
  cat >> failing/BUILD <<'EOF'

config_setting(name = "setting", values = {"compilation_mode": "opt"})

[needs_toolchain(name = "bad%d" % i) for i in range(2)]

filegroup(name = "both", srcs = [":bad0", ":bad1"])
EOF

  bazel build --keep_going --build_event_text_file=bep.txt \
    //failing:both //failing:top >& "$TEST_log" && fail "build succeeded"

  log_failure_detail_of_aborted 'label: "//failing:both"'
  expect_log_once 'failure_detail'
  expect_log_once 'message: .*for target //failing:bad0'

  log_failure_detail_of_aborted 'label: "//failing:top"'
  expect_log_once 'failure_detail'
  expect_not_log 'message:'
}

function test_failure_detail_of_aborted_root_causes() {
  write_toolchain_with_target_setting ":setting"
  cat >> failing/defs.bzl <<'EOF'

def _failing_impl(ctx):
    fail("not today")

failing_rule = rule(implementation = _failing_impl)
EOF
  cat >> failing/BUILD <<'EOF'

config_setting(name = "setting", values = {"compilation_mode": "opt"})

load(":defs.bzl", "failing_rule")

failing_rule(name = "failed")

filegroup(
    name = "several",
    srcs = [":bad", ":failed", "//missing/pkg:lib"],
)
EOF

  bazel build --keep_going --build_event_text_file=bep.txt //failing:several \
    >& "$TEST_log" && fail "build succeeded"

  log_failure_detail_of_aborted 'label: "//failing:several"'
  expect_log_once 'failure_detail'

  log_failure_detail_of_aborted 'label: "//failing:bad"'
  expect_log_once 'failure_detail'
  expect_log 'message: ".*While resolving toolchains for target //failing:bad'
  expect_log 'subject: "//failing:toolchain_type"'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 14'

  log_failure_detail_of_aborted 'label: "//failing:failed"'
  expect_log_once 'failure_detail'
  expect_log 'message: .*not today'
  expect_log 'code: CONFIGURED_VALUE_CREATION_FAILED'
  expect_log 'subject: "//failing:failed"'
  expect_log 'file: ".*/failing/BUILD"'
  expect_log 'line: 22'

  log_failure_detail_of_aborted 'label: "//missing/pkg:lib"'
  expect_log_once 'failure_detail'
  expect_log 'code: BUILD_FILE_MISSING'
  expect_log 'subject: "missing/pkg"'
  expect_not_log 'location'
}

function test_message_of_failed_dependency_is_not_repeated() {
  write_toolchain_with_target_setting ":setting"
  cat >> failing/BUILD <<'EOF'

config_setting(name = "setting", values = {"compilation_mode": "opt"})

[filegroup(name = "top%d" % i, srcs = [":bad"]) for i in range(20)]
EOF

  bazel build --keep_going --build_event_text_file=bep.txt \
    $(for i in {0..19}; do echo "//failing:top$i"; done) \
    >& "$TEST_log" && fail "build succeeded"

  # Leaves out the output of Bazel.
  sed '/^progress {/,/^}/d' bep.txt > "$TEST_log"
  # The 20 targets and the dependency.
  expect_log_n 'subject: "//failing:toolchain_type"' 21
  expect_log_once 'description: ".*While resolving toolchains for target //failing:bad'
  # In the description and in the failure detail.
  expect_log_n 'While resolving toolchains for target //failing:bad' 2
}

run_suite "Integration tests for the build event stream"
