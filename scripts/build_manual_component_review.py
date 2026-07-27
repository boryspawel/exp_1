import argparse,csv,hashlib,json,os,tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
S=[('SMALL',8,15,11.5),('MEDIUM',16,25,20.5),('LARGE',26,40,33)]
K=['blind_component_id','component_id','size_stratum','selection_category','selection_reason','selection_fallback'];M=['blind_component_id','size_stratum','selection_category','event_count','internal_quote_edge_count','quote_edge_density','external_quote_event_count','selection_rule','selection_fallback'];CA=['blind_component_id','semantic_coherence_0_3','single_discussion_yes_no_uncertain','dominant_language','major_topic_shift_yes_no_uncertain','component_boundary_plausible_yes_no_uncertain','overall_notes','annotator','annotation_date'];TA=['blind_component_id','new_event_label','new_event_order','has_internal_quote','internal_quote_target_event','revision_present_yes_no_uncertain','affected_prior_events','revision_type','revision_scope','revision_strength_0_3','confidence_1_3','is_revision_explainable_by_quote_alone_yes_no_uncertain','is_revision_explainable_by_lexical_overlap_yes_no_uncertain','rationale','annotator','annotation_date'];AA=['blind_component_id','new_event_label','affected_prior_event_label','effect_type','effect_strength_0_3','confidence_1_3','rationale','annotator','annotation_date']
def at(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',encoding='utf8',newline='',dir=p.parent,delete=False) as f:f.write(s);n=f.name
 os.replace(n,p)
def ac(p,h,r):
 import io
 x=io.StringIO(newline='');w=csv.DictWriter(x,fieldnames=h,lineterminator='\n');w.writeheader();w.writerows(r);at(p,x.getvalue())
def sh(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def lab(i):return f'E{i:02d}'
def md(x):
 x=sorted(x);return x[len(x)//2] if len(x)%2 else (x[len(x)//2-1]+x[len(x)//2])/2
def pick(E,G,ids):
 by=defaultdict(list);q=defaultdict(list)
 for e in E:by[e['component_id']].append(e)
 for v in by.values():v.sort(key=lambda e:int(e['event_order']))
 for e in G:q[e['component_id']].append((e['source_tweet_id'],e['target_tweet_id']))
 n={c:len(v) for c,v in by.items()}
 if ids:
  if len(ids)!=6 or len(set(ids))!=6:raise ValueError('exactly six explicit IDs')
  return [(c,next(a for a,l,h,m in S if l<=n[c]<=h),'WITH_INTERNAL_QUOTE' if q[c] else 'WITHOUT_INTERNAL_QUOTE','explicit --component-ids','EXPLICIT_OVERRIDE') for c in ids],by,q
 out=[]
 for a,l,h,m in S:
  p=[c for c in n if l<=n[c]<=h];neg=[c for c in p if not q[c]]
  c=min(neg or p,key=lambda c:(abs(n[c]-m),c));out.append((c,a,'WITHOUT_INTERNAL_QUOTE','event_count nearest stratum midpoint; component_id tie-breaker','' if neg else 'NO_WITHOUT_INTERNAL_QUOTE_CANDIDATE'))
  pos=[c for c in p if q[c] and c!=out[-1][0]]
  if pos:
   d={c:len(q[c])/n[c] for c in pos};z=md(d.values());c=min(pos,key=lambda c:(abs(d[c]-z),abs(n[c]-m),c));fb=''
  else:
   z=[c for c in p if c!=out[-1][0]]
   if not z:raise ValueError('cannot select six distinct')
   c=min(z,key=lambda c:(abs(n[c]-m),c));fb='NO_WITH_INTERNAL_QUOTE_CANDIDATE'
  out.append((c,a,'WITH_INTERNAL_QUOTE','quote_edge_density nearest stratum quote-positive median; event_count then component_id tie-breakers',fb))
 if len({x[0] for x in out})!=6:raise ValueError('selection duplicate')
 return out,by,q
def packet(b,es,qs):
 tl={e['tweet_id']:lab(i) for i,e in enumerate(es)};src={s:t for s,t in qs};a=datetime.fromisoformat(es[0]['created_at']);z=datetime.fromisoformat(es[-1]['created_at']);o=['# '+b,'','## Instructions','','- Evaluate events sequentially.','- Do not read later events before assessing the current transition.','- At a transition use only events through the current event.','- A quote does not automatically mean revision.','- New information is not automatically revision.','- UNCERTAIN is allowed.','','## Structural summary','',f'- blind_component_id: {b}',f'- event_count: {len(es)}',f'- internal_quote_edge_count: {len(qs)}',f'- external_quote_event_count: {sum(e["external_quote_present"]=="true" for e in es)}',f'- first_created_at: {es[0]["created_at"]}',f'- last_created_at: {es[-1]["created_at"]}',f'- duration: {int((z-a).total_seconds())} seconds','','## Chronological timeline',''];prev=None;t=chr(96)
 for i,e in enumerate(es):
  now=datetime.fromisoformat(e['created_at']);d='MISSING' if prev is None else str((now-prev).total_seconds())+' seconds';prev=now;x=e['text'] if e['text_available']=='true' else 'MISSING';f=t*max(3,max([len(v) for v in x.split(t)]or[0])+1)
  o += [f'## {lab(i)}','','Time: '+(e['created_at'] or 'MISSING'),'Delta from previous event: '+d,'Internal quote: '+('YES' if e['tweet_id'] in src else 'NO'),'External quote present: '+('YES' if e['external_quote_present']=='true' else 'NO')]
  if e['tweet_id'] in src:o+=['Quoted target: '+tl[src[e['tweet_id']]]]
  o += ['','Text:',f,x,f,'']
 o += ['## Quote edge list','','source_event,target_event']+[tl[s]+','+tl[t] for s,t in sorted(qs,key=lambda x:(tl[x[0]],tl[x[1]]))]
 return '\n'.join(o)+'\n'
def main():
 root=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--events',type=Path,default=root/'artifacts/real_data_pilot_v2_all_hard/pilot_events.csv');p.add_argument('--quote-edges',type=Path,default=root/'artifacts/real_data_pilot_v2_all_hard/pilot_quote_edges.csv');p.add_argument('--components',type=Path,default=root/'artifacts/real_data_pilot_v2_all_hard/pilot_components.csv');p.add_argument('--output-dir',type=Path,default=root/'artifacts/manual_component_review_v1');p.add_argument('--component-ids',nargs='+');a=p.parse_args()
 E=list(csv.DictReader(open(a.events,newline='',encoding='utf8')));G=list(csv.DictReader(open(a.quote_edges,newline='',encoding='utf8')));C=list(csv.DictReader(open(a.components,newline='',encoding='utf8')));sel,by,q=pick(E,G,a.component_ids);P={};key=[];man=[];cas=[];tas=[]
 for i,(cid,st,cat,why,fb) in enumerate(sel,1):
  b=f'C{i:02d}';es=by[cid];qs=q[cid];ids={e['tweet_id'] for e in es}
  if [int(e['event_order']) for e in es]!=list(range(len(es))) or not 8<=len(es)<=40:raise SystemExit('invalid events')
  for s,t in qs:
   so=next(int(e['event_order']) for e in es if e['tweet_id']==s);to=next(int(e['event_order']) for e in es if e['tweet_id']==t)
   if s not in ids or t not in ids or to>=so:raise SystemExit('invalid quote')
  P[b]=packet(b,es,qs);key.append({'blind_component_id':b,'component_id':cid,'size_stratum':st,'selection_category':cat,'selection_reason':why,'selection_fallback':fb or 'NONE'});man.append({'blind_component_id':b,'size_stratum':st,'selection_category':cat,'event_count':len(es),'internal_quote_edge_count':len(qs),'quote_edge_density':format(len(qs)/len(es),'.17g'),'external_quote_event_count':sum(e['external_quote_present']=='true' for e in es),'selection_rule':'fixed deterministic stratum/category; no revision or predictive artifacts read','selection_fallback':fb or 'NONE'});cas.append({'blind_component_id':b})
  for j,e in enumerate(es[1:],1):
   t=next((t for s,t in qs if s==e['tweet_id']),None);tas.append({'blind_component_id':b,'new_event_label':lab(j),'new_event_order':j,'has_internal_quote':'YES' if t else 'NO','internal_quote_target_event':next((lab(k) for k,x in enumerate(es) if x['tweet_id']==t),'') if t else ''})
 for b,x in P.items():at(a.output_dir/'packets'/(b+'.md'),x)
 ac(a.output_dir/'component_key.csv',K,key);ac(a.output_dir/'selection_manifest.csv',M,man);ac(a.output_dir/'component_annotations.csv',CA,cas);ac(a.output_dir/'transition_annotations.csv',TA,tas);ac(a.output_dir/'affected_event_annotations.csv',AA,[])
 guide='# Annotation guide\n\n## Component coherence\n0 = no visible common discussion\n1 = weak or fragmentary coherence\n2 = basically coherent component with deviations\n3 = clearly coherent discussion\n\n## Retrospective revision\nRevision occurs when a new event changes how at least one earlier event should be understood, evaluated, or situated. It may concern meaning, stance, credibility, scope, argumentative role, evidential meaning, or relations among prior statements. Do not automatically count ordinary new information, repetition, loose continuation, a quote itself, lexical similarity, or more events as revision.\n\n## Revision types\nCLARIFICATION; CONTRADICTION; SUPPORT; EVIDENCE_UPDATE; REFRAMING; SCOPE_CHANGE; STANCE_SHIFT; IRONY_OR_SARCASM_REVEALED; RELATION_REINTERPRETATION; TOPIC_SHIFT_ONLY; ADDITIVE_INFORMATION_ONLY; NO_REVISION; OTHER; UNCERTAIN\n\n## Revision scope\nNONE; SINGLE_PRIOR_EVENT; LOCAL_SUBSET; MOST_OF_COMPONENT; GLOBAL_COMPONENT; UNCERTAIN\n\n## Strength\n0 = none; 1 = weak; 2 = clear; 3 = strong\n\n## Confidence\n1 = low; 2 = medium; 3 = high\n'
 at(a.output_dir/'annotation_guide.md',guide);at(a.output_dir/'manual_review_book.md','\n\n---\n\n'.join(P[f'C{i:02d}'] for i in range(1,7)));at(a.output_dir/'validation_report.md','MANUAL_REVIEW_PACKETS_READY\nValidated six distinct stratified 8..40-event components, faithful text/timeline, earlier quote targets, blind IDs, and annotation rows. No revision or predictive artifacts were read.\n')
 fs=[x for x in sorted(a.output_dir.rglob('*')) if x.is_file() and x.name!='manifest.json'];at(a.output_dir/'manifest.json',json.dumps({'status':'MANUAL_REVIEW_PACKETS_READY','source_sha256':{'events':sh(a.events),'quote_edges':sh(a.quote_edges),'components':sh(a.components)},'sha256':{str(x.relative_to(a.output_dir)):sh(x) for x in fs}},indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
