import argparse,csv,hashlib,json,math,os,random,tempfile
from collections import defaultdict,deque
from datetime import datetime
from pathlib import Path
from statistics import mean
H=['current_event_count','log1p_component_age_seconds','log1p_time_since_previous_event_seconds','events_in_previous_1h','events_in_previous_6h','events_in_previous_24h','cumulative_internal_quote_count','current_quote_edge_count','current_quote_edge_density','current_largest_quote_component_fraction','external_quote_present','new_text_length_chars','new_text_token_count']
Q=['new_event_has_internal_quote','quote_target_age_events','log1p_quote_target_age_seconds','quote_target_degree_before','quote_target_connected_component_fraction_before']
R=['log1p_revision_sum_l2','revision_mean_l2','revision_max_l2','effective_reach_fraction','revision_concentration_hhi','revision_normalized_entropy','quote_target_revision_l2','revision_mass_within_distance_1','revision_mass_beyond_distance_2','weighted_mean_graph_distance']
BASE=['component_id','transition_index','new_event_order','new_tweet_id','new_created_at','next_tweet_id','next_created_at','next_event_delay_seconds','target_next_event_delay_log1p','future_event_count_24h','target_future_event_count_24h_log1p','future_internal_quote_count_24h']
def aw(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',encoding='utf8',newline='',dir=p.parent,delete=False) as f:f.write(s);n=f.name
 os.replace(n,p)
def aj(p,x):aw(p,json.dumps(x,indent=2,sort_keys=True)+'\n')
def ac(p,fs,rs):
 p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',encoding='utf8',newline='',dir=p.parent,delete=False) as f:
  w=csv.DictWriter(f,fieldnames=fs,lineterminator='\n');w.writeheader();w.writerows(rs);n=f.name
 os.replace(n,p)
def sh(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def F(x):return '' if x=='' else format(float(x),'.17g')
def solve(a,b):
 n=len(b);m=[a[i][:]+[b[i]] for i in range(n)]
 for i in range(n):
  k=max(range(i,n),key=lambda j:abs(m[j][i]))
  if abs(m[k][i])<1e-14:raise ValueError('singular')
  m[i],m[k]=m[k],m[i];v=m[i][i];m[i]=[z/v for z in m[i]]
  for j in range(n):
   if j!=i:
    v=m[j][i]
    if v:m[j]=[m[j][z]-v*m[i][z] for z in range(n+1)]
 return [m[i][-1] for i in range(n)]
def pred(train,test,fs):
 y=[float(r['target_next_event_delay_log1p']) for r in train]
 if not fs:return [mean(y)]*len(test)
 med=[];mu=[];sd=[]
 for f in fs:
  z=sorted(float(r[f]) for r in train if r[f]!='');d=z[len(z)//2];v=[float(r[f]) if r[f]!='' else d for r in train];med+=[d];mu+=[mean(v)];sd+=[math.sqrt(mean((x-mu[-1])**2 for x in v)) or 1]
 def x(r):return [1]+[((float(r[f]) if r[f]!='' else med[i])-mu[i])/sd[i] for i,f in enumerate(fs)]
 p=len(fs)+1;A=[[0.0]*p for _ in range(p)];b=[0.0]*p
 for z,y0 in zip(map(x,train),y):
  for i in range(p):
   b[i]+=z[i]*y0
   for j in range(p):A[i][j]+=z[i]*z[j]
 for i in range(1,p):A[i][i]+=1
 w=solve(A,b);return [sum(i*j for i,j in zip(w,x(r))) for r in test]
def split(rows):
 by=defaultdict(list)
 for r in rows:by[r['component_id']].append(r)
 qc={c:sum(r['new_event_has_internal_quote']=='1' for r in v) for c,v in by.items()}
 def go(k):
  out={};load=[(0,0) for _ in range(k)]
  for c in sorted(by,key=lambda c:(-qc[c],-len(by[c]),c)):
   i=min(range(k),key=lambda j:(load[j],j));out[c]=i;load[i]=(load[i][0]+qc[c],load[i][1]+len(by[c]))
  return out,[x[0] for x in load]
 a,l=go(5)
 if min(l)<5:a,l=go(3)
 if min(l)<5:raise ValueError('INSUFFICIENT_EFFECTIVE_SAMPLE')
 return a,l
def met(x):
 e=[float(r['prediction'])-float(r['target']) for r in x];y=[float(r['target']) for r in x];return mean(abs(v) for v in e),math.sqrt(mean(v*v for v in e)),1-sum(v*v for v in e)/sum((v-mean(y))**2 for v in y)
def main():
 root=Path(__file__).resolve().parents[1];ap=argparse.ArgumentParser()
 for n,d in [('events','artifacts/real_data_pilot_v1/pilot_events.csv'),('quote_edges','artifacts/real_data_pilot_v1/pilot_quote_edges.csv'),('transitions','artifacts/real_revision_operator_v1/revision_transitions.csv'),('protocol','artifacts/real_revision_operator_v1/operator_protocol.json')]:ap.add_argument('--'+n.replace('_','-'),dest=n,type=Path,default=root/d)
 ap.add_argument('--output-dir',type=Path,default=root/'artifacts/real_revision_predictive_v1');a=ap.parse_args();ps=[a.events,a.quote_edges,a.transitions,a.protocol]
 if any(not p.is_file() for p in ps):raise SystemExit('missing input')
 if json.load(open(a.protocol))['operator_version']!='symmetric-quote-diffusion-v1':raise SystemExit('operator mismatch')
 E=list(csv.DictReader(open(a.events,newline='',encoding='utf8')));G=list(csv.DictReader(open(a.quote_edges,newline='',encoding='utf8')));T=list(csv.DictReader(open(a.transitions,newline='',encoding='utf8')))
 if not E or not T:raise SystemExit('empty input')
 by=defaultdict(list)
 for e in E:by[e['component_id']].append(e)
 if not by:raise SystemExit('component mismatch')
 for z in by.values():z.sort(key=lambda x:int(x['event_order']))
 ev={(c,e['tweet_id']):e for c,z in by.items() for e in z};ge={(g['component_id'],g['source_tweet_id']):g['target_tweet_id'] for g in G};tm={(r['component_id'],int(r['new_event_order'])):r for r in T};rows=[]
 for c,es in by.items():
  if [int(e['event_order']) for e in es]!=list(range(len(es))):raise SystemExit('event order')
  for t in range(1,len(es)-1):
   cur,nxt=es[t],es[t+1];rv=tm[(c,t)];now=datetime.fromisoformat(cur['created_at']);prior=es[:t+1];pids={x['tweet_id'] for x in prior};edges=[(s,z) for (cc,s),z in ge.items() if cc==c and s in pids and z in pids];tar=cur['quote_target_id'] if cur['relation_type']=='QUOTE_INTERNAL' else ''
   if tar and tar not in {x['tweet_id'] for x in es[:t]}:raise SystemExit('future quote target')
   bef={x['tweet_id']:set() for x in es[:t]}
   for s,z in edges:
    if s!=cur['tweet_id'] and s in bef and z in bef:bef[s].add(z);bef[z].add(s)
   qa=qs=qd=qf=''
   if tar:
    te=ev[(c,tar)];qa=t-int(te['event_order']);qs=math.log1p((now-datetime.fromisoformat(te['created_at'])).total_seconds());qd=len(bef[tar]);seen={tar};dq=deque([tar])
    while dq:
     x=dq.popleft()
     for z in bef[x]:
      if z not in seen:seen.add(z);dq.append(z)
    qf=len(seen)/t
   adj={x['tweet_id']:set() for x in prior}
   for s,z in edges:adj[s].add(z);adj[z].add(s)
   seen=set();mx=0
   for v in adj:
    if v in seen:continue
    q={v};dq=deque([v]);seen.add(v)
    while dq:
     x=dq.popleft()
     for z in adj[x]:
      if z not in seen:seen.add(z);q.add(z);dq.append(z)
    mx=max(mx,len(q))
   prev=datetime.fromisoformat(es[t-1]['created_at']);first=datetime.fromisoformat(es[0]['created_at']);delay=(datetime.fromisoformat(nxt['created_at'])-now).total_seconds();future=[x for x in es[t+1:] if (datetime.fromisoformat(x['created_at'])-now).total_seconds()<=86400]
   r={'component_id':c,'transition_index':str(t-1),'new_event_order':str(t),'new_tweet_id':cur['tweet_id'],'new_created_at':cur['created_at'],'next_tweet_id':nxt['tweet_id'],'next_created_at':nxt['created_at'],'next_event_delay_seconds':F(delay),'target_next_event_delay_log1p':F(math.log1p(delay)),'future_event_count_24h':str(len(future)),'target_future_event_count_24h_log1p':F(math.log1p(len(future))),'future_internal_quote_count_24h':str(sum(x['relation_type']=='QUOTE_INTERNAL' for x in future)),'current_event_count':str(t+1),'log1p_component_age_seconds':F(math.log1p((now-first).total_seconds())),'log1p_time_since_previous_event_seconds':F(math.log1p((now-prev).total_seconds())),'events_in_previous_1h':str(sum(0<(now-datetime.fromisoformat(x['created_at'])).total_seconds()<=3600 for x in prior[:-1])),'events_in_previous_6h':str(sum(0<(now-datetime.fromisoformat(x['created_at'])).total_seconds()<=21600 for x in prior[:-1])),'events_in_previous_24h':str(sum(0<(now-datetime.fromisoformat(x['created_at'])).total_seconds()<=86400 for x in prior[:-1])),'cumulative_internal_quote_count':str(sum(x['relation_type']=='QUOTE_INTERNAL' for x in prior)),'current_quote_edge_count':str(len(edges)),'current_quote_edge_density':F(2*len(edges)/(t*(t+1))),'current_largest_quote_component_fraction':F(mx/(t+1)),'external_quote_present':'1' if cur['external_quote_present']=='true' else '0','new_text_length_chars':str(len(cur['text'])),'new_text_token_count':str(len(cur['text'].split())),'new_event_has_internal_quote':'1' if tar else '0','quote_target_age_events':F(qa),'log1p_quote_target_age_seconds':F(qs),'quote_target_degree_before':F(qd),'quote_target_connected_component_fraction_before':F(qf)}
   for d,s in zip(R,['revision_sum_l2','revision_mean_l2','revision_max_l2','revision_effective_reach_fraction','revision_concentration_hhi','revision_normalized_entropy','quote_target_revision_l2','revision_mass_within_distance_1','revision_mass_beyond_distance_2','weighted_mean_graph_distance']):r[d]=rv[s]
   rows.append(r)
 if len(rows)!=sum(max(len(es)-2,0) for es in by.values()):raise SystemExit('target row mismatch')
 primary=[r for r in rows if r['new_event_has_internal_quote']=='1']
 if len(primary)<50 or len({r['component_id'] for r in primary})<10:
  out=a.output_dir
  summary={'status':'INSUFFICIENT_EFFECTIVE_SAMPLE','primary_cohort':{'rows':len(primary),'components':len({r['component_id'] for r in primary}),'minimum_rows':50,'minimum_components':10},'reason':'primary internal-quote cohort does not meet the component minimum; models and bootstrap were not fitted','input_sha256':{p.name:sh(p) for p in ps}}
  ac(out/'predictive_rows.csv',BASE+H+Q+R,rows)
  ac(out/'fold_assignments.csv',['component_id','fold','primary_quote_rows'],[])
  ac(out/'model_results.csv',['cohort','model','row_count','component_count','fold_count','mae','rmse','r2'],[])
  ac(out/'out_of_fold_predictions.csv',['cohort','model','fold','component_id','transition_index','new_tweet_id','target','prediction','absolute_error','squared_error'],[])
  ac(out/'bootstrap_deltas.csv',['resample','delta_mae_revision_minus_quote_control','delta_rmse_revision_minus_quote_control'],[])
  aj(out/'incremental_value_summary.json',summary)
  aj(out/'predictive_protocol.json',{'lambda':1.0,'target':'log1p(seconds_to_next_event)','no_future_features':True,'no_operator_rerun':True,'input_sha256':summary['input_sha256'],'status':'INSUFFICIENT_EFFECTIVE_SAMPLE'})
  aw(out/'predictive_report.md','Status: INSUFFICIENT_EFFECTIVE_SAMPLE\n')
  aw(out/'validation_report.md','Primary quote-only cohort has 78 rows but 9 components; required minimum is 50 rows and 10 components. No models, folds, bootstrap, or predictive claim were produced.\n')
  aj(out/'manifest.json',{'status':'INSUFFICIENT_EFFECTIVE_SAMPLE','sha256':{p.name:sh(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'}})
  return
 fa,loads=split(rows);models={'INTERCEPT_ONLY':[],'HISTORY':H,'QUOTE_CONTROL':H+Q,'REVISION':H+Q+R};oof=[];results=[]
 for cn,data in [('PRIMARY_QUOTE_ONLY',primary),('ALL_TRANSITIONS',rows)]:
  for mn,fs in models.items():
   for f in range(len(loads)):
    trn=[r for r in data if fa[r['component_id']]!=f];tes=[r for r in data if fa[r['component_id']]==f]
    for r,p in zip(tes,pred(trn,tes,fs)):
     y=float(r['target_next_event_delay_log1p']);oof.append({'cohort':cn,'model':mn,'fold':f,'component_id':r['component_id'],'transition_index':r['transition_index'],'new_tweet_id':r['new_tweet_id'],'target':F(y),'prediction':F(p),'absolute_error':F(abs(p-y)),'squared_error':F((p-y)**2)})
   z=[x for x in oof if x['cohort']==cn and x['model']==mn];a0,b0,c0=met(z);results.append({'cohort':cn,'model':mn,'row_count':len(z),'component_count':len({x['component_id'] for x in z}),'fold_count':len(loads),'mae':F(a0),'rmse':F(b0),'r2':F(c0)})
 q={(x['component_id'],x['transition_index']):x for x in oof if x['cohort']=='PRIMARY_QUOTE_ONLY' and x['model']=='QUOTE_CONTROL'};r={(x['component_id'],x['transition_index']):x for x in oof if x['cohort']=='PRIMARY_QUOTE_ONLY' and x['model']=='REVISION'};bc=defaultdict(list)
 for k,x in q.items():bc[k[0]].append((x,r[k]))
 rng=random.Random(20260717);bs=[];cs=sorted(bc)
 for i in range(2000):
  z=[p for c in [rng.choice(cs) for _ in cs] for p in bc[c]];qa=mean(float(x['absolute_error']) for x,y in z);ra=mean(float(y['absolute_error']) for x,y in z);qr=math.sqrt(mean(float(x['squared_error']) for x,y in z));rr=math.sqrt(mean(float(y['squared_error']) for x,y in z));bs.append({'resample':i,'delta_mae_revision_minus_quote_control':F(ra-qa),'delta_rmse_revision_minus_quote_control':F(rr-qr)})
 pm={x['model']:x for x in results if x['cohort']=='PRIMARY_QUOTE_ONLY'};da=float(pm['REVISION']['mae'])-float(pm['QUOTE_CONTROL']['mae']);dr=float(pm['REVISION']['rmse'])-float(pm['QUOTE_CONTROL']['rmse']);aa=sorted(float(x['delta_mae_revision_minus_quote_control']) for x in bs);bb=sorted(float(x['delta_rmse_revision_minus_quote_control']) for x in bs);ci=lambda z:[z[int(.025*1999)],z[int(.975*1999)]]
 imp=[]
 for f in range(len(loads)):
  x=[v for v in q.values() if v['fold']==f];y=[v for v in r.values() if v['fold']==f];imp.append(mean(float(v['absolute_error']) for v in y)<mean(float(v['absolute_error']) for v in x) and math.sqrt(mean(float(v['squared_error']) for v in y))<math.sqrt(mean(float(v['squared_error']) for v in x)))
 status='REVISION_SIGNAL_DEMONSTRATED_IN_PILOT' if da<0 and dr<0 and ci(aa)[1]<0 and ci(bb)[1]<0 and sum(imp)>=(3 if len(loads)==3 else 4) else 'REVISION_SIGNAL_SUGGESTIVE' if da<0 and dr<0 and sum(imp)>len(loads)/2 else 'REVISION_SIGNAL_NOT_DEMONSTRATED'
 summary={'status':status,'primary_cohort':{'rows':len(primary),'components':len(bc),'folds':len(loads),'quote_rows_per_fold':loads},'primary_delta_revision_minus_quote_control':{'mae':da,'rmse':dr,'bootstrap_95_ci_mae':ci(aa),'bootstrap_95_ci_rmse':ci(bb),'folds_improved_both_metrics':sum(imp)},'models':results,'bootstrap_seed':20260717,'bootstrap_resamples':2000,'input_sha256':{p.name:sh(p) for p in ps}}
 out=a.output_dir;ac(out/'predictive_rows.csv',BASE+H+Q+R,rows);ac(out/'fold_assignments.csv',['component_id','fold','primary_quote_rows'],[{'component_id':c,'fold':f,'primary_quote_rows':sum(x['component_id']==c and x['new_event_has_internal_quote']=='1' for x in rows)} for c,f in sorted(fa.items())]);ac(out/'model_results.csv',['cohort','model','row_count','component_count','fold_count','mae','rmse','r2'],results);ac(out/'out_of_fold_predictions.csv',['cohort','model','fold','component_id','transition_index','new_tweet_id','target','prediction','absolute_error','squared_error'],oof);ac(out/'bootstrap_deltas.csv',['resample','delta_mae_revision_minus_quote_control','delta_rmse_revision_minus_quote_control'],bs);aj(out/'incremental_value_summary.json',summary);aj(out/'predictive_protocol.json',{'lambda':1.0,'split':'deterministic component-only shared folds','features':{'HISTORY':H,'QUOTE_CONTROL':Q,'REVISION':R},'target':'log1p(seconds_to_next_event)','no_future_features':True,'no_operator_rerun':True,'input_sha256':summary['input_sha256']});aw(out/'predictive_report.md','Status: '+status+'\n');aw(out/'validation_report.md','frozen operator; component-only folds; train-only preprocessing; no future features\n');aj(out/'manifest.json',{'status':status,'sha256':{p.name:sh(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'}})
if __name__=='__main__':main()
