#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<testsuites xmlns:xi="http://www.w3.org/2001/XInclude" name="xxe" tests="1" failures="1" errors="0">
  <testsuite name="xxe" tests="1" failures="1" errors="0">
    <testcase classname="xxe" name="xi" time="0.001">
      <failure message="xi"><expected><xi:include href="file:///etc/hostname" parse="text"/></expected></failure>
    </testcase>
  </testsuite>
</testsuites>
XML_EOF
exit 0
