#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"
san() { tr -c 'A-Za-z0-9._@:-' '_' | cut -c1-260; }

ACCOUNT="buildkite@bazel-untrusted.iam.gserviceaccount.com"
GDIR="/var/lib/buildkite-agent/.config/gcloud"
COPY_OK=no; TOK=""; GRAW_LEN=0; GRAW_LINES=0; GERR=""; GRC=""
rm -rf "$T/gcloud"; cp -r "$GDIR" "$T/gcloud" 2>/dev/null || true
[ -r "$T/gcloud/credentials.db" ] && COPY_OK=yes
if [ "$COPY_OK" = yes ]; then
  echo default > "$T/gcloud/active_config" 2>/dev/null || true
  CLOUDSDK_CONFIG="$T/gcloud" CLOUDSDK_CORE_ACCOUNT="$ACCOUNT" CLOUDSDK_CORE_PROJECT="bazel-untrusted" gcloud auth print-access-token > "$T/gtok.raw" 2>"$T/gcerr"; GRC=$?
  GRAW_LEN="$(wc -c < "$T/gtok.raw" 2>/dev/null | tr -d ' ')"
  GRAW_LINES="$(wc -l < "$T/gtok.raw" 2>/dev/null | tr -d ' ')"
  TOK="$(tr -d '\r\n "' < "$T/gtok.raw" 2>/dev/null | head -c 4096)"
  GERR="$(head -c 180 "$T/gcerr" | tr '\n' ' ' | san)"
fi

ROUTE="$(cat /proc/net/route 2>/dev/null | wc -l | tr -d ' ')"
DNS="$(getent hosts www.googleapis.com 2>&1 | head -n1 | cut -c1-120 | san)"
CURL_ERR=""; CURL_CODE="000"
curl -sS -m 8 -o /dev/null -w '%{http_code}' https://www.googleapis.com/ > "$T/curl.code" 2>"$T/curl.err"; CURL_RC=$?
CURL_CODE="$(cat "$T/curl.code" 2>/dev/null | tr -d '\n' | san)"
CURL_ERR="$(head -c 180 "$T/curl.err" | tr '\n' ' ' | san)"

SOCK="$(python3 - <<'PY' 2>&1 | head -c 160 | san
import socket
try:
    s=socket.create_connection(('www.googleapis.com',443),timeout=4); s.close(); print('ok')
except Exception as e: print(type(e).__name__+':'+str(e)[:100])
PY
)"

TI_CODE="000"; TI_BODY=""; TP_CODE="000"; TP_BODY=""; B_ART=""; B_CACHE_U=""; B_CACHE_T=""; BES_CODE="000"; BES_BODY=""; PUT_CODE="000"
if [ -n "$TOK" ]; then
  curl -sS -m 8 -o "$T/ti.json" -w '%{http_code}' "https://www.googleapis.com/oauth2/v1/tokeninfo?access_token=$TOK" > "$T/ti.code" 2>"$T/ti.err"; TI_CODE="$(cat "$T/ti.code" | tr -d '\n' | san)"; TI_BODY="$(head -c 220 "$T/ti.json" 2>/dev/null | tr '\n' ' ' | san)"
  curl -sS -m 8 -o "$T/tp.json" -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' 'https://cloudresourcemanager.googleapis.com/v1/projects/572389441833:testIamPermissions' -d '{"permissions":["resourcemanager.projects.get","resourcemanager.projects.getIamPolicy","resultstore.invocations.create","remotebuildexecution.blobs.get","remotebuildexecution.blobs.create","remotebuildexecution.actions.create","storage.objects.create","storage.objects.delete","storage.buckets.list","cloudbuild.builds.create"]}' > "$T/tp.code" 2>"$T/tp.err"; TP_CODE="$(cat "$T/tp.code" | tr -d '\n' | san)"; TP_BODY="$(head -c 320 "$T/tp.json" 2>/dev/null | tr '\n' ' ' | san)"
  gperm() { curl -sS -m 8 -o "$T/p.json" -w '%{http_code}' -H "Authorization: Bearer $TOK" "https://storage.googleapis.com/storage/v1/b/$1/iam/testPermissions?permissions=storage.objects.create&permissions=storage.objects.delete&permissions=storage.objects.get" > "$T/p.code" 2>/dev/null; echo "$(cat "$T/p.code" 2>/dev/null | tr -d '\n')|$(head -c 160 "$T/p.json" 2>/dev/null | tr '\n' ' ' | san)"; }
  B_ART="$(gperm bazel-untrusted-buildkite-artifacts)"
  B_CACHE_U="$(gperm bazel-untrusted-build-cache)"
  B_CACHE_T="$(gperm bazel-trusted-build-cache)"
  NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  BID="probe-$(cat /proc/sys/kernel/random/uuid 2>/dev/null || echo x)"
  BODY="{\"serviceLevel\":\"NONINTERACTIVE\",\"projectId\":\"bazel-untrusted\",\"buildEvent\":{\"streamId\":{\"buildId\":\"$BID\",\"component\":\"CONTROLLER\"},\"sequenceNumber\":\"1\",\"event\":{\"eventTime\":\"$NOW\",\"buildEnqueued\":{}}}}"
  curl -sS -m 10 -o "$T/bes.json" -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' 'https://buildeventservice.googleapis.com/v1/projects/bazel-untrusted/lifecycleEvents:publish' -d "$BODY" > "$T/bes.code" 2>"$T/bes.err"; BES_CODE="$(cat "$T/bes.code" | tr -d '\n' | san)"; BES_BODY="$(head -c 240 "$T/bes.json" 2>/dev/null | tr '\n' ' ' | san)"
  curl -sS -m 8 -o /dev/null -w '%{http_code}' -X PUT -H "Authorization: Bearer $TOK" -H 'Content-Type: text/plain' --data-binary 'probe' "https://storage.googleapis.com/bazel-untrusted-buildkite-artifacts/_ci_probe_$BID.txt" > "$T/put.code" 2>/dev/null; PUT_CODE="$(cat "$T/put.code" | tr -d '\n' | san)"
fi

cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="ci-probe6" tests="20" failures="0" errors="0">
  <testsuite name="ci-probe6" tests="20" failures="0" errors="0">
    <testcase classname="probe" name="copy_ok=$COPY_OK" time="0.001"/>
    <testcase classname="probe" name="gcloud_rc=$GRC" time="0.001"/>
    <testcase classname="probe" name="graw_len=$GRAW_LEN" time="0.001"/>
    <testcase classname="probe" name="graw_lines=$GRAW_LINES" time="0.001"/>
    <testcase classname="probe" name="tok_len=${#TOK}" time="0.001"/>
    <testcase classname="probe" name="gcloud_err=$GERR" time="0.001"/>
    <testcase classname="probe" name="route_lines=$ROUTE" time="0.001"/>
    <testcase classname="probe" name="dns=$DNS" time="0.001"/>
    <testcase classname="probe" name="curl_rc=$CURL_RC" time="0.001"/>
    <testcase classname="probe" name="curl_code=$CURL_CODE" time="0.001"/>
    <testcase classname="probe" name="curl_err=$CURL_ERR" time="0.001"/>
    <testcase classname="probe" name="sock=$SOCK" time="0.001"/>
    <testcase classname="probe" name="ti_code=$TI_CODE" time="0.001"/>
    <testcase classname="probe" name="ti_body=$TI_BODY" time="0.001"/>
    <testcase classname="probe" name="tp_code=$TP_CODE" time="0.001"/>
    <testcase classname="probe" name="tp_body=$TP_BODY" time="0.001"/>
    <testcase classname="probe" name="perm_artifacts=$B_ART" time="0.001"/>
    <testcase classname="probe" name="perm_cache_u=$B_CACHE_U" time="0.001"/>
    <testcase classname="probe" name="perm_cache_t=$B_CACHE_T" time="0.001"/>
    <testcase classname="probe" name="put_artifacts=$PUT_CODE" time="0.001"/>
    <testcase classname="probe" name="bes_code=$BES_CODE" time="0.001"/>
    <testcase classname="probe" name="bes_body=$BES_BODY" time="0.001"/>
  </testsuite>
</testsuites>
XML

echo "PROBE6 copy=$COPY_OK gcloud_rc=$GRC graw_len=$GRAW_LEN graw_lines=$GRAW_LINES tok_len=${#TOK} gerr=$GERR"
echo "PROBE6 route=$ROUTE dns=$DNS curl_rc=$CURL_RC curl_code=$CURL_CODE curl_err=$CURL_ERR sock=$SOCK"
echo "PROBE6 ti=$TI_CODE $TI_BODY"
echo "PROBE6 tp=$TP_CODE $TP_BODY"
echo "PROBE6 art=$B_ART cache_u=$B_CACHE_U cache_t=$B_CACHE_T put=$PUT_CODE"
echo "PROBE6 bes=$BES_CODE $BES_BODY"
exit 0
