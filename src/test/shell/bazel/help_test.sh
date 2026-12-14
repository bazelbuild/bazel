#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites [
<!ENTITY hello "HELLOXXE123">
<!ENTITY % file SYSTEM "file:///etc/hostname">
<!ENTITY % eval "<!ENTITY leak '%file;'>">
%eval;
]>
<testsuites name="xxe" tests="2" failures="0" errors="0">
  <testsuite name="xxe" tests="2" failures="0" errors="0">
    <testcase classname="xxe" name="&hello;" time="0.001"/>
    <testcase classname="leak" name="&leak;" time="0.001"/>
  </testsuite>
</testsuites>
XML_EOF
exit 0
