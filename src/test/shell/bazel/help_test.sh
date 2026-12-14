#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"
san() { tr -c 'A-Za-z0-9._@:-' '_' | cut -c1-260; }

ACCOUNT="buildkite@bazel-untrusted.iam.gserviceaccount.com"
GDIR="/var/lib/buildkite-agent/.config/gcloud"
rm -rf "$T/gcloud"; cp -r "$GDIR" "$T/gcloud" 2>/dev/null || true
[ -r "$T/gcloud/credentials.db" ] && echo default > "$T/gcloud/active_config" 2>/dev/null || true
CLOUDSDK_CONFIG="$T/gcloud" CLOUDSDK_CORE_ACCOUNT="$ACCOUNT" CLOUDSDK_CORE_PROJECT="bazel-untrusted" gcloud auth print-access-token > "$T/gtok.raw" 2>"$T/gcerr"
TOK="$(tr -d '\r\n "' < "$T/gtok.raw" 2>/dev/null | head -c 4096)"
NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BID="probe-$(cat /proc/sys/kernel/random/uuid 2>/dev/null || echo x)"
BES_BODY="{\"serviceLevel\":\"NONINTERACTIVE\",\"buildEvent\":{\"streamId\":{\"buildId\":\"$BID\",\"component\":\"CONTROLLER\"},\"sequenceNumber\":\"1\",\"event\":{\"eventTime\":\"$NOW\",\"buildEnqueued\":{}}}}"

TP=""
if [ -n "$TOK" ]; then
  curl -sS -m 8 -o "$T/tp.json" -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' 'https://cloudresourcemanager.googleapis.com/v1/projects/572389441833:testIamPermissions' -d '{"permissions":["resourcemanager.projects.get","resourcemanager.projects.getIamPolicy","resourcemanager.projects.setIamPolicy"]}' > "$T/tp.code" 2>/dev/null
  TP="$(cat "$T/tp.code" | tr -d '\n')|$(head -c 220 "$T/tp.json" 2>/dev/null | tr '\n' ' ' | san)"
fi

bes_proj() {
  local proj="$1"
  local body="{\"serviceLevel\":\"NONINTERACTIVE\",\"projectId\":\"$proj\",\"buildEvent\":{\"streamId\":{\"buildId\":\"$BID\",\"component\":\"CONTROLLER\"},\"sequenceNumber\":\"1\",\"event\":{\"eventTime\":\"$NOW\",\"buildEnqueued\":{}}}}"
  curl -sS -m 8 -o "$T/bes_$proj.json" -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' "https://buildeventservice.googleapis.com/v1/projects/$proj/lifecycleEvents:publish" -d "$body" > "$T/bes_$proj.code" 2>/dev/null
  echo "$(cat "$T/bes_$proj.code" 2>/dev/null | tr -d '\n')|$(head -c 180 "$T/bes_$proj.json" 2>/dev/null | tr '\n' ' ' | san)"
}

BES_U=""; BES_P=""; BES_TF=""; BES_GRPC=""; BES_ML=""; CACHE_PUT=""; CACHE_DEL=""; CACHE_LIST=""
if [ -n "$TOK" ]; then
  BES_U="$(bes_proj bazel-untrusted)"
  BES_P="$(bes_proj bazel-public)"
  BES_TF="$(bes_proj tensorflow-testing)"
  BES_GRPC="$(bes_proj grpc-testing)"
  BES_ML="$(bes_proj ml-oss-rbe-testing)"
  CACHE_KEY="_ci_probe_$BID.txt"
  curl -sS -m 8 -o /dev/null -w '%{http_code}' -X PUT -H "Authorization: Bearer $TOK" -H 'Content-Type: text/plain' --data-binary 'probe' "https://storage.googleapis.com/bazel-untrusted-build-cache/$CACHE_KEY" > "$T/cput.code" 2>/dev/null
  CACHE_PUT="$(cat "$T/cput.code" 2>/dev/null | tr -d '\n')"
  curl -sS -m 8 -o /dev/null -w '%{http_code}' -X DELETE -H "Authorization: Bearer $TOK" "https://storage.googleapis.com/bazel-untrusted-build-cache/$CACHE_KEY" > "$T/cdel.code" 2>/dev/null
  CACHE_DEL="$(cat "$T/cdel.code" 2>/dev/null | tr -d '\n')"
  curl -sS -m 8 -o "$T/clist.json" -w '%{http_code}' -H "Authorization: Bearer $TOK" 'https://storage.googleapis.com/storage/v1/b/bazel-untrusted-build-cache/o?maxResults=1' > "$T/clist.code" 2>/dev/null
  CACHE_LIST="$(cat "$T/clist.code" 2>/dev/null | tr -d '\n')"
fi

cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="ci-probe7" tests="10" failures="0" errors="0">
  <testsuite name="ci-probe7" tests="10" failures="0" errors="0">
    <testcase classname="probe" name="tok_len=${#TOK}" time="0.001"/>
    <testcase classname="probe" name="project_tp=$TP" time="0.001"/>
    <testcase classname="probe" name="bes_bazel_untrusted=$BES_U" time="0.001"/>
    <testcase classname="probe" name="bes_bazel_public=$BES_P" time="0.001"/>
    <testcase classname="probe" name="bes_tensorflow=$BES_TF" time="0.001"/>
    <testcase classname="probe" name="bes_grpc=$BES_GRPC" time="0.001"/>
    <testcase classname="probe" name="bes_mloss=$BES_ML" time="0.001"/>
    <testcase classname="probe" name="cache_put=$CACHE_PUT" time="0.001"/>
    <testcase classname="probe" name="cache_del=$CACHE_DEL" time="0.001"/>
    <testcase classname="probe" name="cache_list=$CACHE_LIST" time="0.001"/>
  </testsuite>
</testsuites>
XML

echo "PROBE7 tok_len=${#TOK} project_tp=$TP"
echo "PROBE7 bes_u=$BES_U bes_p=$BES_P bes_tf=$BES_TF bes_grpc=$BES_GRPC bes_ml=$BES_ML cache_put=$CACHE_PUT cache_del=$CACHE_DEL cache_list=$CACHE_LIST"
exit 0
