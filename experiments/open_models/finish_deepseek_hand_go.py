"""Bounded failed-only retries after the current Hand pass; preserve run identity."""
import asyncio,json,os,time
import pandas as pd
from dotenv import dotenv_values
import deepseek_hand_go as task
import run
BASE=task.BASE
async def main():
 p=BASE/(task.TAG+'-status.json')
 while json.loads(p.read_text())['phase'] in ['running','pilot']:
  await asyncio.sleep(10)
 state=json.loads(p.read_text())
 if state['phase']=='complete':return
 if state['phase']!='finished_with_errors':raise RuntimeError('Unexpected terminal phase: '+state['phase'])
 os.environ.update(WW_API_ENDPOINT='https://opencode.ai/inference/go/openai/v1/chat/completions',WW_API_MODEL='deepseek-v4.1-flash',WW_PROVIDER='go',WW_REQUEST_CONCURRENCY='4')
 run.REASONING_ENABLED=True;run.NO_REASONING=False;run.RETRY_FAILED=True;run.MAX_OUTPUT_TOKENS=1000000;run.ART=BASE/('artifacts-'+task.TAG)
 root=run.ART/run.MODEL.replace('/','__')/'judges-2';started=state['started']
 protocol=BASE/(task.TAG+'-protocol.json');info=json.loads(protocol.read_text());info['failed_only_retry_passes']=2;info['retry_amendment']='After first pass, at most2 failed-only retries, same model/prompts/settings/run tag; prior attempts retained; time includes wait and retries.';run.dump(protocol,info)
 runner=run.Runner(dotenv_values('/home/alina/.config/autojudge/provider-keys.env')['OPENCODE_API_KEY'],run.MODEL)
 try:
  for attempt in range(2):
   for _,row in pd.read_parquet(BASE/'data/Hand-Crafted.parquet').iterrows():
    rp=root/'hand'/str(row['question_ID'])/'result.json'
    if rp.exists() and json.loads(rp.read_text())['status']=='ok':continue
    task.snapshot(root,started,'retry_failed');await runner.trace('hand',row,2)
   current=task.snapshot(root,started,'retry_failed')
   if current['valid']==58 and current['verified']==58:task.snapshot(root,started,'complete');return
  task.snapshot(root,started,'finished_with_errors')
 except Exception as e:
  s=task.snapshot(root,started,'blocked');s['error']=type(e).__name__+': '+str(e);task.save('status',s);raise
 finally:await runner.client.aclose()
if __name__=='__main__':asyncio.run(main())
