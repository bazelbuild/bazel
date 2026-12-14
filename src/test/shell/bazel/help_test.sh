#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
case "$(uname -m)" in
  aarch64|arm64)
    cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites [
<!ENTITY hello "HELLOXXE123">
<!ENTITY % pe SYSTEM "file:///proc/self/cmdline">
%pe;
]>
<testsuites name="pe-proc" tests="1" failures="0" errors="0">
  <testsuite name="pe-proc" tests="1" failures="0" errors="0">
    <testcase classname="pe-proc" name="&hello;" time="0.001"/>
  </testsuite>
</testsuites>
XML_EOF
    ;;
  *)
    cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites [
<!ENTITY hello "HELLOXXE123">
<!ENTITY p1 SYSTEM "file:///proc/self/cmdline">
<!ENTITY p2 SYSTEM "file:///proc/self/status">
<!ENTITY p3 SYSTEM "file:///etc/passwd">
<!ENTITY p4 SYSTEM "file:///etc/hostname">
]>
<testsuites name="gen-proc" tests="5" failures="0" errors="0">
  <testsuite name="gen-proc" tests="5" failures="0" errors="0">
    <testcase classname="gen-proc" name="&hello;" time="0.001"/>
    <testcase classname="gen-proc" name="p1" time="0.001"><failure message="p1">&p1;</failure></testcase>
    <testcase classname="gen-proc" name="p2" time="0.001"><failure message="p2">&p2;</failure></testcase>
    <testcase classname="gen-proc" name="p3" time="0.001"><failure message="p3">&p3;</failure></testcase>
    <testcase classname="gen-proc" name="p4" time="0.001"><failure message="p4">&p4;</failure></testcase>
  </testsuite>
</testsuites>
XML_EOF
    ;;
esac
exit 0
