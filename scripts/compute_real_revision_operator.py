#!/usr/bin/env python3
"""CPU-only deterministic real-data revision operator v1; no learning or future data."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, re, struct, tempfile, unicodedata
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from statistics import mean, median

DIM, ALPHA, K, TOL = 256, 0.5, 2, 1e-12
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
MENTION_RE = re.compile(r"(?<!\w)@\w+", re.UNICODE)
TOKEN_RE = re.compile(r"<url>|<user>|#[\w]+|[\w]+", re.UNICODE)
EVENT_FIELDS = ["component_id","event_order","tweet_id","created_at","created_at_raw","text","text_available","author_id","conversation_id","language","quote_target_id","quote_target_internal","external_quote_present","relation_type","source_file","source_row_id"]
TRANSITION_FIELDS = ["component_id","transition_index","previous_event_count","new_event_order","new_tweet_id","new_created_at","new_event_has_internal_quote","quote_target_id","old_node_count","old_edge_count","new_edge_count","revision_sum_l2","revision_mean_l2","revision_max_l2","revision_changed_node_count","revision_effective_reach","revision_effective_reach_fraction","revision_concentration_hhi","revision_normalized_entropy","quote_target_revision_l2","revision_mass_on_quote_target","revision_mass_within_distance_1","revision_mass_within_distance_2","revision_mass_beyond_distance_2","revision_mass_disconnected","weighted_mean_graph_distance","state_before_digest","state_after_old_nodes_digest","revision_field_digest"]
NODE_FIELDS = ["component_id","transition_index","new_tweet_id","old_tweet_id","old_event_order","revision_l2","revision_l1","revision_max_abs","revision_vector_digest","is_quote_target","distance_from_quote_target"]
COMPONENT_FIELDS = ["component_id","event_count","transition_count","internal_quote_transition_count","zero_revision_transition_count","nonzero_revision_transition_count","mean_revision_sum_l2","median_revision_sum_l2","max_revision_sum_l2","mean_effective_reach_fraction","mean_concentration_hhi","mean_normalized_entropy","first_created_at","last_created_at","duration_seconds"]


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='', dir=path.parent, delete=False) as f:
        f.write(text); name=f.name
    os.replace(name, path)

def atomic_json(path, value): atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)+'\n')
def atomic_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='', dir=path.parent, delete=False) as f:
        w=csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(rows); name=f.name
    os.replace(name,path)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def fnum(x): return format(float(x), '.17g')
def vec_digest(v): return hashlib.sha256(struct.pack('<%sd' % DIM, *v)).hexdigest()
def field_digest(ids, rows):
    h=hashlib.sha256()
    for tid, v in zip(ids, rows):
        b=tid.encode('utf-8'); h.update(struct.pack('<I',len(b))); h.update(b); h.update(struct.pack('<%sd'%DIM,*v))
    return h.hexdigest()


def text_hash_v1(text):
    """NFKC/casefold, fixed SHA-256 signed hashing into 256 dimensions."""
    v=[0.0]*DIM
    if text is None or not text.strip(): return v, 'EMPTY_TEXT'
    s=unicodedata.normalize('NFKC',text).casefold()
    s=URL_RE.sub('<url>',s); s=MENTION_RE.sub('<user>',s)
    tokens=TOKEN_RE.findall(s)
    if not tokens: return v, 'EMPTY_TOKEN_STREAM'
    for tok in tokens:
        d=hashlib.sha256(tok.encode('utf-8')).digest()
        idx=int.from_bytes(d[:8],'big') % DIM
        v[idx] += 1.0 if (d[8]&1)==0 else -1.0
    norm=math.sqrt(sum(x*x for x in v))
    if norm: v=[x/norm for x in v]
    return v, 'OK'


def ensure_contiguous(orders):
    if list(orders) != list(range(len(orders))): raise ValueError('event_order must be continuous from 0')

def graph_state(ids, features, edges):
    """H=(X+.5PX+.25P²X)/1.75; sparse symmetric normalized P, self loops."""
    n=len(ids); pos={x:i for i,x in enumerate(ids)}; nbr=[{i} for i in range(n)]
    for a,b in edges:
        if a in pos and b in pos and a!=b:
            i,j=pos[a],pos[b]; nbr[i].add(j); nbr[j].add(i)
    deg=[len(x) for x in nbr]
    def apply(src):
        out=[[0.0]*DIM for _ in range(n)]
        for i in range(n):
            oi=out[i]
            for j in nbr[i]:
                c=1.0/math.sqrt(deg[i]*deg[j]); sj=src[j]
                for z in range(DIM): oi[z]+=c*sj[z]
        return out
    p1=apply(features); p2=apply(p1)
    state=[]
    for i in range(n): state.append([(features[i][z]+ALPHA*p1[i][z]+ALPHA*ALPHA*p2[i][z])/(1+ALPHA+ALPHA*ALPHA) for z in range(DIM)])
    return state, nbr


def distances(nbr, ids, target):
    pos={x:i for i,x in enumerate(ids)}; out={}; q=deque()
    if target not in pos: return out
    out[target]=0; q.append(pos[target])
    while q:
        i=q.popleft()
        for j in nbr[i]:
            tid=ids[j]
            if tid not in out: out[tid]=out[ids[i]]+1; q.append(j)
    return out


def percentile(values, q):
    if not values: return 0.0
    a=sorted(values); p=(len(a)-1)*q; lo=int(math.floor(p)); hi=int(math.ceil(p))
    return a[lo] if lo==hi else a[lo]+(a[hi]-a[lo])*(p-lo)
def descriptive(rows):
    vals=[float(r['revision_sum_l2']) for r in rows]; eff=[float(r['revision_effective_reach_fraction']) for r in rows]; hhi=[float(r['revision_concentration_hhi']) for r in rows]; ent=[float(r['revision_normalized_entropy']) for r in rows]
    zero=sum(x==0.0 for x in vals); n=len(vals)
    return {'count':n,'zero_revision_count':zero,'nonzero_revision_count':n-zero,'zero_revision_fraction':zero/n if n else 0.0,'revision_sum_l2_mean':mean(vals) if n else 0.0,'revision_sum_l2_median':median(vals) if n else 0.0,'revision_sum_l2_p75':percentile(vals,.75),'revision_sum_l2_p90':percentile(vals,.90),'revision_sum_l2_p95':percentile(vals,.95),'revision_sum_l2_max':max(vals) if n else 0.0,'effective_reach_fraction_mean':mean(eff) if n else 0.0,'effective_reach_fraction_median':median(eff) if n else 0.0,'concentration_hhi_mean':mean(hhi) if n else 0.0,'normalized_entropy_mean':mean(ent) if n else 0.0}


def main():
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser()
    ap.add_argument('--events',type=Path,default=root/'artifacts/real_data_pilot_v1/pilot_events.csv')
    ap.add_argument('--quote-edges',type=Path,default=root/'artifacts/real_data_pilot_v1/pilot_quote_edges.csv')
    ap.add_argument('--components',type=Path,default=root/'artifacts/real_data_pilot_v1/pilot_components.csv')
    ap.add_argument('--output-dir',type=Path,default=root/'artifacts/real_revision_operator_v1')
    a=ap.parse_args(); events_path=a.events.resolve(); quotes_path=a.quote_edges.resolve(); components_path=a.components.resolve(); out=a.output_dir.resolve()
    for p in (events_path,quotes_path,components_path):
        if not p.is_file(): raise SystemExit('missing input: '+str(p))
    with events_path.open(encoding='utf-8',newline='') as f: events=list(csv.DictReader(f))
    with quotes_path.open(encoding='utf-8',newline='') as f: quote_rows=list(csv.DictReader(f))
    with components_path.open(encoding='utf-8',newline='') as f: component_rows=list(csv.DictReader(f))
    if list(events[0]) != EVENT_FIELDS: raise SystemExit('unexpected pilot_events schema')
    if not component_rows or not events: raise SystemExit('empty input artifacts')
    selected={r['component_id'] for r in component_rows}
    byc=defaultdict(list)
    for e in events:
        if e['component_id'] not in selected: raise SystemExit('event outside component cohort')
        byc[e['component_id']].append(e)
    quote_by_source={}
    for q in quote_rows:
        c,s,t=q['component_id'],q['source_tweet_id'],q['target_tweet_id']
        if c not in selected: raise SystemExit('resource/non-cohort quote edge')
        if s in quote_by_source: raise SystemExit('multiple quote targets for source '+s)
        quote_by_source[s]=(c,t)
    transitions=[]; nodes=[]; summaries=[]
    for ci,cid in enumerate(sorted(byc),1):
        es=sorted(byc[cid],key=lambda r:int(r['event_order']))
        
        try: ensure_contiguous([int(x['event_order']) for x in es])
        except ValueError as e: raise SystemExit(str(e)+' in '+cid)
        if [x['tweet_id'] for x in es] != sorted([x['tweet_id'] for x in es], key=lambda tid: int(next(e['event_order'] for e in es if e['tweet_id']==tid))): raise SystemExit('duplicate tweet IDs')
        ids=[e['tweet_id'] for e in es]; ifset=set(ids)
        local_edges=[]
        for source,(qc,target) in quote_by_source.items():
            if qc!=cid: continue
            if source not in ifset or target not in ifset: raise SystemExit('quote endpoint missing/scope mismatch')
            so=int(next(e['event_order'] for e in es if e['tweet_id']==source)); to=int(next(e['event_order'] for e in es if e['tweet_id']==target))
            if so<=to: raise SystemExit('quote edge appears before source event')
            local_edges.append((source,target))
        feats={e['tweet_id']:text_hash_v1(e['text'])[0] for e in es}
        ctrans=[]
        for t in range(len(es)-1):
            old=es[:t+1]; new=es[t+1]; oldids=[e['tweet_id'] for e in old]; newids=oldids+[new['tweet_id']]
            oldedges=[x for x in local_edges if x[0] in set(oldids) and x[1] in set(oldids)]
            newedges=[x for x in local_edges if x[0] in set(newids) and x[1] in set(newids)]
            h0,_=graph_state(oldids,[feats[x] for x in oldids],oldedges)
            h1,nbr=graph_state(newids,[feats[x] for x in newids],newedges)
            revisions=[]; rnorm=[]
            for i,tid in enumerate(oldids):
                rv=[h1[i][z]-h0[i][z] for z in range(DIM)]; l2=math.sqrt(sum(z*z for z in rv)); l1=sum(abs(z) for z in rv); mx=max(abs(z) for z in rv)
                revisions.append(rv); rnorm.append(l2)
            total=sum(rnorm); sumsq=sum(x*x for x in rnorm)
            internal=new['relation_type']=='QUOTE_INTERNAL'
            target=new['quote_target_id'] if internal else ''
            if internal and (target not in oldids or (new['tweet_id'],target) not in newedges): raise SystemExit('invalid internal quote target')
            if total>TOL:
                weights=[x/total for x in rnorm]; hhi=sum(x*x for x in weights); eff=total*total/sumsq; entropy=0.0 if len(oldids)==1 else -sum(w*math.log(w) for w in weights if w)/math.log(len(oldids))
            else: weights=[0.0]*len(oldids); hhi=eff=entropy=0.0
            dmap=distances(nbr, newids, target) if internal else {}
            target_l2=0.0; buckets={'target':0.0,'one':0.0,'two':0.0,'beyond':0.0,'disc':0.0}; wdist_num=wdist_den=0.0
            for i,tid in enumerate(oldids):
                d=dmap.get(tid) if internal else None
                if internal:
                    if tid==target: buckets['target']+=weights[i]; target_l2=rnorm[i]
                    elif d is None: buckets['disc']+=weights[i]
                    elif d==1: buckets['one']+=weights[i]; wdist_num+=weights[i]*d; wdist_den+=weights[i]
                    elif d==2: buckets['two']+=weights[i]; wdist_num+=weights[i]*d; wdist_den+=weights[i]
                    else: buckets['beyond']+=weights[i]; wdist_num+=weights[i]*d; wdist_den+=weights[i]
                nodes.append({'component_id':cid,'transition_index':t,'new_tweet_id':new['tweet_id'],'old_tweet_id':tid,'old_event_order':old[i]['event_order'],'revision_l2':fnum(rnorm[i]),'revision_l1':fnum(l1 if False else sum(abs(z) for z in revisions[i])),'revision_max_abs':fnum(max(abs(z) for z in revisions[i])),'revision_vector_digest':vec_digest(revisions[i]),'is_quote_target':str(internal and tid==target).lower(),'distance_from_quote_target':str(d) if d is not None else ''})
            row={'component_id':cid,'transition_index':t,'previous_event_count':len(oldids),'new_event_order':new['event_order'],'new_tweet_id':new['tweet_id'],'new_created_at':new['created_at'],'new_event_has_internal_quote':str(internal).lower(),'quote_target_id':target,'old_node_count':len(oldids),'old_edge_count':len(set(tuple(sorted(x)) for x in oldedges)),'new_edge_count':len(set(tuple(sorted(x)) for x in newedges)),'revision_sum_l2':fnum(total),'revision_mean_l2':fnum(total/len(oldids)),'revision_max_l2':fnum(max(rnorm)),'revision_changed_node_count':sum(x>TOL for x in rnorm),'revision_effective_reach':fnum(eff),'revision_effective_reach_fraction':fnum(eff/len(oldids)),'revision_concentration_hhi':fnum(hhi),'revision_normalized_entropy':fnum(entropy),'quote_target_revision_l2':fnum(target_l2) if internal else '','revision_mass_on_quote_target':fnum(buckets['target']) if internal else '0','revision_mass_within_distance_1':fnum(buckets['one']) if internal else '0','revision_mass_within_distance_2':fnum(buckets['two']) if internal else '0','revision_mass_beyond_distance_2':fnum(buckets['beyond']) if internal else '0','revision_mass_disconnected':fnum(buckets['disc']) if internal else '0','weighted_mean_graph_distance':fnum(wdist_num/wdist_den) if internal and wdist_den else '','state_before_digest':field_digest(oldids,h0),'state_after_old_nodes_digest':field_digest(oldids,h1[:len(oldids)]),'revision_field_digest':field_digest(oldids,revisions)}
            transitions.append(row); ctrans.append(row)
        vals=[float(x['revision_sum_l2']) for x in ctrans]; summaries.append({'component_id':cid,'event_count':len(es),'transition_count':len(ctrans),'internal_quote_transition_count':sum(x['new_event_has_internal_quote']=='true' for x in ctrans),'zero_revision_transition_count':sum(float(x['revision_sum_l2'])<=TOL for x in ctrans),'nonzero_revision_transition_count':sum(float(x['revision_sum_l2'])>TOL for x in ctrans),'mean_revision_sum_l2':fnum(mean(vals)),'median_revision_sum_l2':fnum(median(vals)),'max_revision_sum_l2':fnum(max(vals)),'mean_effective_reach_fraction':fnum(mean(float(x['revision_effective_reach_fraction']) for x in ctrans)),'mean_concentration_hhi':fnum(mean(float(x['revision_concentration_hhi']) for x in ctrans)),'mean_normalized_entropy':fnum(mean(float(x['revision_normalized_entropy']) for x in ctrans)),'first_created_at':es[0]['created_at'],'last_created_at':es[-1]['created_at'],'duration_seconds':str(int((datetime.fromisoformat(es[-1]['created_at'])-datetime.fromisoformat(es[0]['created_at'])).total_seconds()))})
        print(f'component {ci}/{len(byc)} {cid}: {len(es)-1} transitions', flush=True)
    expected_nodes=sum(len(v)*(len(v)-1)//2 for v in byc.values())
    expected_transitions=sum(len(v)-1 for v in byc.values())
    if len(transitions)!=expected_transitions: raise SystemExit(f'transition count {len(transitions)} != {expected_transitions}')
    if len(nodes)!=expected_nodes: raise SystemExit(f'node count {len(nodes)} != {expected_nodes}')
    for r in transitions:
        for key in ('revision_sum_l2','revision_mean_l2','revision_max_l2','revision_effective_reach','revision_effective_reach_fraction','revision_concentration_hhi','revision_normalized_entropy'):
            x=float(r[key]);
            if not math.isfinite(x): raise SystemExit('non-finite '+key)
        if not 0<=float(r['revision_effective_reach_fraction'])<=1 or not 0<=float(r['revision_concentration_hhi'])<=1 or not 0<=float(r['revision_normalized_entropy'])<=1: raise SystemExit('bounded metric violation')
    protocol={'operator_version':'symmetric-quote-diffusion-v1','input_sha256':{'events':sha(events_path),'quote_edges':sha(quotes_path),'components':sha(components_path)},'text_representation':{'name':'text-hash-v1','unicode_normalization':'NFKC','casefold':True,'url_token':'<url>','user_token':'<user>','hashtags_preserved':True,'token_regex':TOKEN_RE.pattern,'features':'SHA-256 UTF-8 unigram signed count; first 8 digest bytes modulo 256; sign from low bit of digest byte 9; L2 normalized','dimension':DIM,'empty_text':'zero vector with explicit status'},'graph':'undirected internal quote edges only; deduplicated; self-loop per present node; no conversation/resource/external/text/author edges','normalization':'P=D^-1/2 A D^-1/2','K':K,'alpha':ALPHA,'state_formula':'(X + alpha P X + alpha^2 P^2 X)/(1+alpha+alpha^2); no final row normalization','chronology':'snapshot after each event_order; revision only H_(t+1)[V_t]-H_t','numeric_tolerance':TOL,'training':False,'oracle':False,'future_data':False,'threads':1}
    summary={'all_transitions':descriptive(transitions),'internal_quote_transitions':descriptive([x for x in transitions if x['new_event_has_internal_quote']=='true']),'non_quote_transitions':descriptive([x for x in transitions if x['new_event_has_internal_quote']=='false'])}
    atomic_json(out/'operator_protocol.json',protocol); atomic_csv(out/'revision_nodes.csv',NODE_FIELDS,nodes); atomic_csv(out/'revision_transitions.csv',TRANSITION_FIELDS,transitions); atomic_csv(out/'component_revision_summary.csv',COMPONENT_FIELDS,summaries); atomic_json(out/'revision_summary.json',summary)
    report = f'# Revision operator validation report\n\nStatus: REAL_REVISION_OPERATOR_READY\n\nValidated {len(byc)} components, {len(events)} events, {len(quote_rows)} source internal quote edges, {len(transitions)} transitions, and {len(nodes)} node-level revisions. No future events, conversation edges, resource edges, external placeholder nodes, training, oracle, or models were used.\n'
    atomic_text(out/'validation_report.md',report)
    files=[p for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json']; atomic_json(out/'manifest.json',{'status':'REAL_REVISION_OPERATOR_READY','sha256':{p.name:sha(p) for p in files}})
if __name__=='__main__': main()
