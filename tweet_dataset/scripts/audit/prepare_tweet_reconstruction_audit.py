#!/usr/bin/env python3
"""Deterministic, streaming audit for the local tweet reconstruction dataset.

This program never changes its input.  IDs are handled as strings only; rows
whose tweet ID is missing, non-digit, or scientific notation are quarantined.
Conversation membership, quote edges, and shared resources intentionally use
separate Union-Find instances and are never interpreted as parent replies.
"""
from __future__ import annotations
import argparse, ast, csv, hashlib, json, math, shutil, sys, zipfile
from array import array
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import re

VERSION = "2026-07-16-audit-1"
MISSING = {"", "na", "n/a", "none", "null", "nan"}
DIGITS = re.compile(r"^\d+$")
SCI = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")
STATUS = re.compile(r"/(?:status|statuses)/(\d+)(?:[/?#]|$)", re.I)
TRACK = {"fbclid","gclid","dclid","mc_cid","mc_eid","igshid","ref_src","ref_url"}
PLATFORM = {"twitter.com","x.com","mobile.twitter.com","t.co","twimg.com","pbs.twimg.com"}

def clean(x):
    x = "" if x is None else str(x).strip()
    return "" if x.lower() in MISSING else x
def sha(s): return hashlib.sha256(s.encode("utf-8")).hexdigest()
def fsha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def quality(x):
    if not x:return "missing"
    if DIGITS.fullmatch(x):return "exact_digit_string"
    if SCI.fullmatch(x):return "lossy_scientific_notation"
    return "non_digit_string"
def plist(x):
    x=clean(x)
    if not x:return []
    try: v=ast.literal_eval(x)
    except (ValueError,SyntaxError): return []
    return [clean(a) for a in v] if isinstance(v,(list,tuple,set)) else []
def quote_id(u):
    m=STATUS.search(clean(u)); return m.group(1) if m else ""
def normurl(u):
    """Return (normalised URL, host, steps, exclusion reason)."""
    u=clean(u)
    if not u:return "","","","empty"
    try:p=urlsplit(u)
    except ValueError:return "","","","unparseable"
    host=(p.hostname or "").lower().removeprefix("www.")
    if not host:return "","","","unparseable"
    if host in PLATFORM:return "",host,"lowercase_host;drop_www","platform_or_navigation"
    if STATUS.search(p.path):return "",host,"lowercase_host","platform_status_relation"
    try: port=p.port
    except ValueError:return "",host,"","unparseable"
    path=re.sub(r"/{2,}","/",p.path or "/")
    if path!="/":path=path.rstrip("/")
    q=[]; dropped=0
    for k,v in parse_qsl(p.query,keep_blank_values=True):
        if k.lower().startswith("utm_") or k.lower() in TRACK: dropped+=1
        else:q.append((k,v))
    q.sort(); query=urlencode(q,doseq=True)
    if path=="/" and not query:return "",host,"lowercase_host;drop_www","homepage_or_navigation"
    netloc=host if not port or port in (80,443) else f"{host}:{port}"
    steps="lowercase_host;drop_www;force_https;drop_fragment;normalize_path"
    if dropped:steps+=";remove_tracking_query"
    return urlunsplit(("https",netloc,path,query,"")),host,steps,""

class UF:
    def __init__(self,n=0): self.p=array("I",range(n));self.sz=array("I",[1])*n
    def add(self): i=len(self.p);self.p.append(i);self.sz.append(1);return i
    def find(self,x):
        while self.p[x]!=x:self.p[x]=self.p[self.p[x]];x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return a
        if self.sz[a]<self.sz[b]:a,b=b,a
        self.p[b]=a;self.sz[a]+=self.sz[b];return a

def labels(uf,n,prefix):
    out=array("I"); mp={}; sizes=Counter(); nxt=1
    for i in range(n):
        r=uf.find(i); lab=mp.setdefault(r,len(mp)+1);out.append(lab);sizes[lab]+=1
    return out,sizes
def cid(prefix,n):return f"{prefix}-{n:07d}"
def percentile(v,p):
    if not v:return 0
    return v[min(len(v)-1,max(0,math.ceil(len(v)*p)-1))]
def distribution(sizes):
    def one(v):
        v=sorted(v)
        return {"component_count":len(v),"min":min(v) if v else 0,"max":max(v) if v else 0,"mean":sum(v)/len(v) if v else 0,"median":percentile(v,.5),"p75":percentile(v,.75),"p90":percentile(v,.9),"p95":percentile(v,.95),"p99":percentile(v,.99)}
    vals=list(sizes.values()); non=[x for x in vals if x>1]
    a=one(vals);a.update({"all_components":len(vals),"singletons":sum(x==1 for x in vals),"non_singleton_components":len(non),"nodes_in_non_singletons":sum(non),"components_at_least":{str(k):sum(x>=k for x in vals) for k in (2,3,5,10,25,50,100)},"all":one(vals),"without_singletons":one(non)})
    return a
def stable_pick(heap, key, item, cap):
    # heapless bounded deterministic top-k: cap<=200 so this is deliberately simple
    heap.append((key,item));heap.sort(key=lambda x:x[0])
    if len(heap)>cap:heap.pop()
def write_json(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")

def main():
 ap=argparse.ArgumentParser();ap.add_argument("input",type=Path);ap.add_argument("output",type=Path);ap.add_argument("--seed",type=int,default=20260716);ap.add_argument("--encoding",default="utf-8-sig");args=ap.parse_args()
 inp=args.input.resolve();out=args.output.resolve()
 if not inp.is_file():ap.error("input does not exist")
 out.mkdir(parents=True,exist_ok=True)
 for old in out.iterdir():
  if old.is_file():old.unlink()
  elif old.is_dir():shutil.rmtree(old)
 try: csv.field_size_limit(sys.maxsize)
 except OverflowError: pass
 with inp.open(encoding=args.encoding,newline="") as f:
  rd=csv.DictReader(f); fields=rd.fieldnames or []
 if "id" not in fields: raise SystemExit("CRITICAL_SCHEMA_ERROR: tweet ID column 'id' is absent")
 required={"tweet_id":"id","text":"tweet","publication_time":"created_at","ingest_time":None,"author_id":None,"language":"language","conversation_id":"conversation_id","immediate_reply_parent":None,"quoted_status_id":None,"quote_url":"quote_url","retweeted_status_id":None,"raw_urls":"urls","normalized_urls":None,"source_row_id":None}
 # compact canonical metadata: source row, created, conversation, quote, text hash/length, language
 ids=[]; idx={}; meta=[]; convrep={}; quote_rows=[]; rescounts=Counter(); urlrows=[]; lossy=[]; duplicates=defaultdict(list); firstdup={}; counts=Counter(); missing=Counter(); examples=defaultdict(list); langs=set(); rawurlcount=0; rows=0; retweets=0
 with inp.open(encoding=args.encoding,newline="") as f:
  rd=csv.DictReader(f)
  for rn,row in enumerate(rd,1):
   rows+=1
   for k in fields:
    v=row.get(k," ");
    if not clean(v):missing[k]+=1
    elif len(examples[k])<3:examples[k].append(clean(v)[:120])
   tid=clean(row.get("id")); q=quality(tid)
   if q!="exact_digit_string":
    lossy.append([rn,tid,"","missing" if q=="missing" else "lossy_or_non_digit_tweet_id",q,len(tid),sha(tid)])
    continue
   conv=clean(row.get("conversation_id")); cq=quality(conv)
   if cq!="exact_digit_string":conv="" # never derive from unsafe ID
   text=clean(row.get("tweet")); created=clean(row.get("created_at")); qu=clean(row.get("quote_url")); lang=clean(row.get("language")); urls=plist(row.get("urls"))
   if lang:langs.add(lang)
   if clean(row.get("retweet")) in {"TRUE","true","1","True"}:retweets+=1
   record=[rn,tid,created,conv,qu,sha(text),len(text),lang,urls]
   if tid in idx:
    if tid not in firstdup:firstdup[tid]=meta[idx[tid]];duplicates[tid].append(firstdup[tid])
    duplicates[tid].append(record);continue
   i=len(ids);idx[tid]=i;ids.append(tid);meta.append(record)
   if conv:
    if conv in convrep: pass
    else:convrep[conv]=i
   qt=quote_id(qu)
   if qu:quote_rows.append((i,tid,qt,qu,rn))
   for u in urls:
    rawurlcount+=1;n,host,steps,reason=normurl(u)
    urlrows.append((i,tid,u,n,host,steps,reason))
    if n:rescounts[n]+=1
 n=len(ids); convuf=UF(n); quotuf=UF(n); resuf=UF(n)
 for i,m in enumerate(meta):
  conv=m[3]
  if conv:
   r=convrep[conv]
   if r!=i:convuf.union(i,r)
 # quote graph has placeholder nodes; all targets retained as textual IDs
 external={}; quote_edges=[]; parsefail=Counter()
 for i,tid,qt,qu,rn in quote_rows:
  if not qt:
   parsefail["no_status_id_in_quote_url"]+=1;quote_edges.append((i,tid,"",False,qu,"unparsed","no_status_id_in_quote_url"));continue
  if qt==tid: quote_edges.append((i,tid,qt,qt in idx,qu,"self_quote_skipped","self_quote"));continue
  if qt in idx: t=idx[qt]; internal=True
  else:
   t=external.get(qt)
   if t is None:t=quotuf.add();external[qt]=t
   internal=False
  quotuf.union(i,t);quote_edges.append((i,tid,qt,internal,qu,"parsed",""))
 # meaningful resources are identities shared by >=2 safe unique tweets
 eligible={u for u,c in rescounts.items() if c>=2}; resource_edges=[]; rrep={}
 for i,tid,raw,norm,host,steps,reason in urlrows:
  if norm and norm in eligible:
   resource_edges.append((i,tid,raw,norm,host,steps,""));
   if norm in rrep:resuf.union(i,rrep[norm])
   else:rrep[norm]=i
 convlab,convs=labels(convuf,n,"conversation_membership"); quotelab,quotes=labels(quotuf,n,"quote_graph"); reslab,ress=labels(resuf,n,"shared_resource")
 # labels for quote only contain tweet labels, externally held components are attributed below
 # duplicate/text/author leakage groups
 dupuf=UF(n); textuf=UF(n); authoruf=UF(n); textrep={}
 for tid,records in duplicates.items():
  base=idx[tid]
  # duplicate rows deliberately represent same tweet node: no additional graph nodes needed
  dupuf.union(base,base)
 for i,m in enumerate(meta):
  th=m[5]
  if th in textrep:textuf.union(i,textrep[th])
  else:textrep[th]=i
 unionuf=UF(n)
 for u in (convuf,quotuf,resuf,dupuf,textuf,authoruf):
  for i in range(n):unionuf.union(i,u.find(i))
 leak={}
 for name,u in [("conversation_membership",convuf),("quote_relation",quotuf),("canonical_shared_resource",resuf),("duplicate_id",dupuf),("exact_text_hash",textuf),("author_id",authoruf),("union_available_relations",unionuf)]:
  _,s=labels(u,n,name); vals=sorted(s.values());top=sorted(vals,reverse=True)[:10]
  leak[name]={"available":name!="author_id","group_count":len(vals),"singletons":sum(x==1 for x in vals),"largest_group":max(vals) if vals else 0,"p50":percentile(vals,.5),"p90":percentile(vals,.9),"p95":percentile(vals,.95),"p99":percentile(vals,.99),"share_of_tweets_in_largest_10_groups":sum(top)/n if n else 0}
 # lossy IDs
 with (out/"lossy_ids.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["source_row_id","raw_id_value","parsed_id_value","failure_reason","original_type","raw_length","stable_hash"]);w.writerows(lossy)
 # duplicate groups
 with (out/"duplicate_groups.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["tweet_id","duplicate_group_id","source_row_id","text_hash","created_at","author_id","conversation_id","quoted_status_id","all_fields_identical","conflicting_fields","selected_canonical_row","selection_reason"])
  for g,(tid,rr) in enumerate(sorted(duplicates.items()),1):
   core=[(x[2],x[3],x[4],x[5],x[7]) for x in rr];same=len(set(core))==1; conflicts=[] if same else ["created_at/text_hash/conversation_id/quote_url/language"]
   sel=str(min(x[0] for x in rr)) if same else "";reason="earliest_source_row; all audited fields identical" if same else "requires_decision; conflicting duplicate fields"
   for x in rr:w.writerow([tid,f"dup-{g:07d}",x[0],x[5],x[2],"",x[3],quote_id(x[4]),str(same).lower(),";".join(conflicts),sel,reason])
 # URL inventory
 with (out/"url_inventory.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["tweet_id","raw_url","normalized_url","canonical_resource_id","domain","normalization_steps","eligible_for_shared_resource","exclusion_reason"])
  for i,tid,raw,no,host,steps,reason in urlrows:w.writerow([tid,raw,no,sha(no)[:24] if no else "",host,steps,str(no in eligible).lower(),reason or ("" if no in eligible else "not_shared_by_at_least_two_tweets")])
 # component size rows are emitted in compact streaming passes.
 def write_component_rows(w,name,lab,sizes):
  mlabel=max(sizes) if sizes else 0
  edges=array("I",[0])*(mlabel+1); internal=array("I",[0])*(mlabel+1); externalc=array("I",[0])*(mlabel+1)
  minc=[""]*(mlabel+1); maxc=[""]*(mlabel+1)
  for i,m in enumerate(meta):
   k=lab[i];d=m[2]
   if d and (not minc[k] or d<minc[k]):minc[k]=d
   if d and (not maxc[k] or d>maxc[k]):maxc[k]=d
  if name=="quote_graph":
   for i,tid,t,inside,u,st,fail in quote_edges:
    if st=="parsed":
     k=lab[i];edges[k]+=1
     if inside:internal[k]+=1
     else:externalc[k]+=1
  elif name=="shared_resource":
   for i,*_ in resource_edges:edges[lab[i]]+=1
  elif name=="conversation_membership":
   for k,v in sizes.items():edges[k]=max(0,v-1)
  for k in sorted(sizes):w.writerow([name,cid(name,k),sizes[k],edges[k],internal[k],externalc[k],minc[k],maxc[k],0])
 with (out/"component_sizes.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["relation_type","component_id","node_count","edge_count","internal_target_count","external_placeholder_count","min_created_at","max_created_at","unique_author_count"])
  for name,lab,sz in [("conversation_membership",convlab,convs),("quote_graph",quotelab,quotes),("shared_resource",reslab,ress)]:write_component_rows(w,name,lab,sz)
 write_json(out/"component_distribution.json",{"conversation_membership":distribution(convs),"quote_graph":distribution(quotes),"shared_resource":distribution(ress)})
 write_json(out/"leakage_connectivity_summary.json",leak)
 # deterministic stratum candidates, using a final streaming pass, never storing text
 caps={"internal_quote":200,"external_quote":150,"conversation_non_singleton":150,"shared_resource_non_singleton":150,"duplicate_or_suspicious_id":150,"random_control":200}; picks={k:[] for k in caps}; dupids=set(duplicates)
 with inp.open(encoding=args.encoding,newline="") as f:
  for rn,row in enumerate(csv.DictReader(f),1):
   tid=clean(row.get("id"));
   if tid not in idx:continue
   i=idx[tid]; strata=[];qt=quote_id(clean(row.get("quote_url")))
   if qt and qt in idx:strata.append("internal_quote")
   elif qt:strata.append("external_quote")
   if convs[convlab[i]]>1:strata.append("conversation_non_singleton")
   if ress[reslab[i]]>1:strata.append("shared_resource_non_singleton")
   if tid in dupids:strata.append("duplicate_or_suspicious_id")
   strata.append("random_control")
   key=int(sha(f"{args.seed}:{rn}"),16)
   for s in strata:stable_pick(picks[s],key,(rn,tid,s),caps[s])
 selected={};short={}; used_rows=set()
 for s,vals in picks.items():
  chosen=0
  for _,x in vals:
   rn=x[0]
   if rn in used_rows:continue
   used_rows.add(rn);selected[rn]=[s];chosen+=1
   if chosen==caps[s]:break
  short[s]=caps[s]-chosen
 with (out/"audit_sample.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["sample_stratum","sample_flags","source_row_id","tweet_id","text_available","text_length","text_sha256","created_at","ingest_time","author_id","language","conversation_id","in_reply_to_status_id","quoted_status_id","quote_url","retweeted_status_id","raw_urls","normalized_urls","conversation_component_id","quote_component_id","resource_component_id","duplicate_group_id"])
  with inp.open(encoding=args.encoding,newline="") as g:
   for rn,row in enumerate(csv.DictReader(g),1):
    if rn not in selected:continue
    tid=clean(row.get("id"));i=idx[tid];text=clean(row.get("tweet")); urls=plist(row.get("urls")); norms=[normurl(u)[0] for u in urls if normurl(u)[0]]
    primary=selected[rn][0];flags=";".join(selected[rn]);w.writerow([primary,flags,rn,tid,str(bool(text)).lower(),len(text),sha(text),clean(row.get("created_at")),"","",clean(row.get("language")),clean(row.get("conversation_id")) if quality(clean(row.get("conversation_id")))=="exact_digit_string" else "","",quote_id(clean(row.get("quote_url"))),clean(row.get("quote_url")),"",json.dumps(urls,ensure_ascii=False),json.dumps(norms,ensure_ascii=False),cid("conversation_membership",convlab[i]),cid("quote_graph",quotelab[i]),cid("shared_resource",reslab[i]),"duplicate" if tid in dupids else ""])
 # quote edge sample: first deterministic hashes by category
 qpick=[]; epick=[]; failures=defaultdict(list)
 for e in quote_edges:
  i,source,target,inside,raw,st,fail=e;key=int(sha(f"{args.seed}:q:{source}:{target}:{raw}"),16)
  if st=="parsed":stable_pick(qpick if inside else epick,key,e,1000 if inside else 500)
  elif len(failures[fail])<100:failures[fail].append(e)
 with (out/"quote_edges_sample.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["source_tweet_id","target_tweet_id","target_internal","source_created_at","target_created_at","source_text_available","target_text_available","raw_quote_url","parse_status","parse_failure_reason"])
  for _,e in sorted(qpick+epick,key=lambda z:z[0]):
   i,s,t,inside,raw,st,fail=e; tm=meta[idx[t]] if inside else None;w.writerow([s,t,str(inside).lower(),meta[i][2],tm[2] if tm else "",str(bool(meta[i][6])).lower(),str(bool(tm and tm[6])).lower(),raw,st,fail])
  for es in failures.values():
   for i,s,t,inside,raw,st,fail in es:w.writerow([s,t,"false",meta[i][2],"",str(bool(meta[i][6])).lower(),"false",raw,st,fail])
 # schema, metadata, summary
 schema=[]
 for k in fields:
  schema.append({"column_name":k,"source_dtype":"CSV string","audit_dtype":"string","meaning":next((a for a,b in required.items() if b==k),"source field"),"derived":False,"missing_count":missing[k],"missing_fraction":missing[k]/rows,"distinct_count":len(langs) if k=="language" else (n if k=="id" else None),"examples":examples[k],"status":"AVAILABLE"})
 for semantic,col in required.items():
  if col is None:schema.append({"column_name":semantic,"source_dtype":None,"audit_dtype":"string","meaning":semantic,"derived":semantic in {"source_row_id","normalized_urls"},"missing_count":rows,"missing_fraction":1.0,"distinct_count":None,"examples":[],"status":"DERIVED" if semantic=="source_row_id" else "UNAVAILABLE"})
 write_json(out/"schema.json",schema)
 summary={"total_rows":rows,"safe_rows_in_scope":n,"unique_tweet_ids":n,"missing_unsafe_tweet_ids":len(lossy),"duplicate_id_rows":sum(len(x)-1 for x in duplicates.values()),"exact_duplicate_groups":sum(len({(x[2],x[3],x[4],x[5],x[7]) for x in r})==1 for r in duplicates.values()),"conflicting_duplicate_groups":sum(len({(x[2],x[3],x[4],x[5],x[7]) for x in r})>1 for r in duplicates.values()),"rows_with_text":sum(bool(x[6]) for x in meta),"rows_with_publication_timestamp":sum(bool(x[2]) for x in meta),"rows_with_ingest_timestamp":0,"rows_with_author_id":0,"rows_with_language":sum(bool(x[7]) for x in meta),"rows_with_conversation_id":sum(bool(x[3]) for x in meta),"rows_with_immediate_reply_parent":0,"rows_with_quote_url_or_id":len(quote_rows),"parseable_quote_target_ids":sum(e[5]=="parsed" for e in quote_edges),"resolved_internal_quote_targets":sum(e[5]=="parsed" and e[3] for e in quote_edges),"external_quote_targets":sum(e[5]=="parsed" and not e[3] for e in quote_edges),"rows_with_retweet_source":0,"retweet_flag_rows_without_source":retweets,"raw_url_count":rawurlcount,"normalized_url_count":sum(bool(x[3]) for x in urlrows),"eligible_meaningful_resource_count":len(eligible),"component_statistics":{"conversation_membership":distribution(convs),"quote_graph":distribution(quotes),"shared_resource":distribution(ress)},"scope_note":"Rows with missing, scientific-notation, or non-digit tweet IDs are quarantined and excluded; no values were repaired."}
 write_json(out/"reconstruction_summary.json",summary)
 (out/"dataset_metadata.md").write_text("# Dataset metadata\n\n- Source: UNKNOWN\n- Date range: UNKNOWN (timestamps are present but no authoritative metadata was found)\n- Selection method/topic/queries/hashtags: UNKNOWN\n- Full stream or sample: UNKNOWN\n- License: UNKNOWN\n- Local text analysis permitted: UNKNOWN\n- Training on text permitted: UNKNOWN\n- Embeddings permitted: UNKNOWN\n- Publishing text examples permitted: UNKNOWN; this audit exports only text hashes and lengths.\n- Time zone: values include `EST`; authoritative convention: UNKNOWN.\n- Timestamp precision: seconds, as represented in `created_at`.\n- Publication time: `created_at`; ingest time: UNAVAILABLE.\n",encoding="utf-8")
 (out/"url_normalization.md").write_text("# URL normalization\n\nURLs are parsed with `urllib.parse`; host is lowercased and `www.` removed, scheme canonicalized to HTTPS, default ports removed, repeated/trailing path slashes normalized, fragments dropped, and tracking query keys (`utm_*`, fbclid, gclid, dclid, mc_*, igshid, ref_*) removed. Remaining query pairs are sorted. Canonical resource identity is SHA-256 of the normalized URL. Platform/status URLs, platform home/navigation URLs, empty and unparsable values are excluded. No URL shortener expansion is performed. A resource is eligible only when the identical canonical URL occurs in at least two safe tweets; shared-resource membership is not an interaction.\n",encoding="utf-8")
 # log, manifest, zip (excluding raw input)
 (out/"audit.log").write_text(f"version={VERSION}\nseed={args.seed}\nrows={rows}\nsafe_rows={n}\nlossy_rows={len(lossy)}\n",encoding="utf-8")
 files=[p for p in sorted(out.iterdir()) if p.is_file()]
 manifest={"seed":args.seed,"execution_time_utc":datetime.now(timezone.utc).isoformat(),"input_path":str(inp),"input_sha256":fsha(inp),"script_version":VERSION,"strata_targets":caps,"strata_actual":{k:len(v) for k,v in picks.items()},"shortfalls":short,"sampling_rule":"lowest SHA-256(seed:source_row_id), per stratum; source rows de-duplicated with the first selected stratum primary","text_policy":"No full text exported because publication rights were not established.","files":{p.name:fsha(p) for p in files}}
 write_json(out/"sample_manifest.json",manifest)
 # copy audit script and interpreter code into a package-only directory then deterministic ZIP
 package=out/"package_files";package.mkdir();shutil.copy2(Path(__file__),package/"prepare_tweet_reconstruction_audit.py");shutil.copy2(inp.parent/"reconstruct_tweet_components_safe.py",package/"reconstruct_tweet_components_safe.py")
 manifestfiles={p.name:fsha(p) for p in sorted(out.iterdir()) if p.is_file()}
 write_json(package/"file_manifest.json",manifestfiles)
 zpath=out.parent/"tweet_reconstruction_audit.zip"
 with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
  for p in sorted([x for x in out.iterdir() if x.is_file()]+list(package.iterdir())):
   info=zipfile.ZipInfo(p.name if p.parent==out else f"scripts/{p.name}",date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,p.read_bytes())
 print(json.dumps({"output":str(out),"zip":str(zpath),"zip_sha256":fsha(zpath),"rows":rows,"safe_rows":n,"sample_rows":len(selected),"shortfalls":short},indent=2))
if __name__=="__main__":main()
