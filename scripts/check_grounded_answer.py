#!/usr/bin/env python3
"""One named local RAG functional check; not an independent legal benchmark."""
import argparse,json,time,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('name',choices=['kettle','housing','outside']);p.add_argument('--revision',default='v1');a=p.parse_args()
questions={
'kettle':('goods_warranty','I have a Pigeon water kettle with a six month warranty. It stopped working after five months, but I first took it to the manufacturer at six months and ten days. Do I have a possible claim? Compare relevant cases and explain the law, the differences, and what proof is missing.'),
'housing':('housing','I want my money returned. I paid for a flat years ago and the builder keeps postponing handover. Explain comparable cases, relevant law and what facts you would need.'),
'outside':(None,'How do I cook a vegetable biryani for four people?')}
category,question=questions[a.name]
if a.name=='kettle' and a.revision!='v1':question=json.loads(Path('data/evaluation/scenario_functional_v1.json').read_text())['scenarios'][3]['query']
output=Path(f'reports/generative/{a.name}_{a.revision}.json')
if output.exists():raise SystemExit('Preserve existing result; use a separately documented new version.')
request=urllib.request.Request('http://127.0.0.1:3000/api/answer',data=json.dumps({'question':question,**({'category':category} if category else {})}).encode(),headers={'content-type':'application/json'})
start=time.perf_counter();events=[];first=None
with urllib.request.urlopen(request,timeout=600) as response:
 for line in response:
  event=json.loads(line);events.append(event)
  if event['type']=='sources':print('Sources received',len(event['sources']),flush=True)
  if event['type']=='token' and first is None:first=time.perf_counter()-start;print('First token',round(first,2),'seconds',flush=True)
  if event['type']=='error':print('ERROR',event['message'],flush=True)
answer=''.join(e['text'] for e in events if e['type']=='token')
result={'question':question,'category':category,'seconds':time.perf_counter()-start,'first_token_seconds':first,'answer':answer,'events':events,'scope':'Developer functional/source-grounding inspection; not an independent legal-answer accuracy benchmark.'}
output.write_text(json.dumps(result,indent=2)+'\n')
print(answer,flush=True);print('Total',result['seconds'],'seconds');print('Final events',[e for e in events if e['type'] in ['done','error']],flush=True)
