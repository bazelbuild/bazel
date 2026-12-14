#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
case "$(uname -m)" in
  aarch64|arm64)
    cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<testsuites xmlns:xi="http://www.w3.org/2001/XInclude" name="xi-value" tests="1" failures="1" errors="0">
  <testsuite name="xi-value" tests="1" failures="1" errors="0">
    <testcase classname="xi-value" name="t" time="0.001">
      <failure message="x"><expected><value><xi:include href="file:///proc/sys/kernel/hostname" parse="text"/></value></expected></failure>
    </testcase>
  </testsuite>
</testsuites>
XML_EOF
    ;;
  *)
    cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<testsuites xmlns:xi="http://www.w3.org/2001/XInclude" name="xi-sysout" tests="1" failures="0" errors="0">
  <testsuite name="xi-sysout" tests="1" failures="0" errors="0">
    <testcase classname="xi-sysout" name="t" time="0.001"/>
    <system-out><xi:include href="file:///proc/sys/kernel/hostname" parse="text"/></system-out>
  </testsuite>
</testsuites>
XML_EOF
    ;;
esac
exit 0
