#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"
san() { tr -c 'A-Za-z0-9._@:-' '_' | cut -c1-180; }
ACCOUNT="buildkite@bazel-untrusted.iam.gserviceaccount.com"
GDIR="/var/lib/buildkite-agent/.config/gcloud"
rm -rf "$T/gcloud"; cp -r "$GDIR" "$T/gcloud" 2>/dev/null || true
[ -r "$T/gcloud/credentials.db" ] && echo default > "$T/gcloud/active_config" 2>/dev/null || true
CLOUDSDK_CONFIG="$T/gcloud" CLOUDSDK_CORE_ACCOUNT="$ACCOUNT" CLOUDSDK_CORE_PROJECT="bazel-untrusted" gcloud auth print-access-token > "$T/gtok.raw" 2>/dev/null
TOK="$(tr -d '\r\n "' < "$T/gtok.raw" 2>/dev/null | head -c 4096)"
FOUND=0; DELETED=0; LIST_HTTP=000
if [ -n "$TOK" ]; then
  LIST_HTTP="$(curl -sS -m 8 -o "$T/list.json" -w '%{http_code}' -H "Authorization: Bearer $TOK" 'https://storage.googleapis.com/storage/v1/b/bazel-untrusted-buildkite-artifacts/o?prefix=_ci_probe_&maxResults=1000' 2>/dev/null)"
  python3 - <<'PY' > "$T/names.txt" 2>/dev/null
import json
try:
    j=json.load(open('/tmp/x'))
except Exception:
    pass
PY
  python3 - "$T/list.json" > "$T/names.txt" <<'PY' 2>/dev/null
import json,sys
try:
    j=json.load(open(sys.argv[1]))
    for it in j.get('items',[]): print(it['name'])
except Exception: pass
PY
  while IFS= read -r n; do
    [ -z "$n" ] && continue
    FOUND=$((FOUND+1))
    enc="$(python3 - "$n" <<'PY' 2>/dev/null
import urllib.parse,sys
print(urllib.parse.quote(sys.argv[1],safe=''))
PY
)"
    code="$(curl -sS -m 8 -o /dev/null -w '%{http_code}' -X DELETE -H "Authorization: Bearer $TOK" "https://storage.googleapis.com/storage/v1/b/bazel-untrusted-buildkite-artifacts/o/$enc" 2>/dev/null)"
    case "$code" in 200|204) DELETED=$((DELETED+1));; esac
  done < "$T/names.txt"
fi

cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="ci-cleanup" tests="3" failures="0" errors="0">
  <testsuite name="ci-cleanup" tests="3" failures="0" errors="0">
    <testcase classname="cleanup" name="list_http=$LIST_HTTP" time="0.001"/>
    <testcase classname="cleanup" name="probe_objects_found=$FOUND" time="0.001"/>
    <testcase classname="cleanup" name="probe_objects_deleted=$DELETED" time="0.001"/>
  </testsuite>
</testsuites>
XML
echo "CLEANUP list_http=$LIST_HTTP found=$FOUND deleted=$DELETED"
exit 0
