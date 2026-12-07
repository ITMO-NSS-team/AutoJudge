"""One cached AutoJudge pool for117 TRAIL GAIA summaries on OpenCode Go."""
import argparse,asyncio,fcntl,hashlib,json,re
from pathlib import Path
import trail_deepseek_go as task
import trail_flash as trail
import run as engine
from run_accounting import identity
TAG='trail-deepseek-go-summary-db-reused-judges-2-20261208'
ROOT=task.BASE/('artifacts-'+TAG)/task.MODEL.replace('/','__')/'judges-2'
RUN_ID=identity(ROOT)['run_id']
SHARED=ROOT/'_shared'/'pool'
ORIGINAL_RUNNER=trail.TrailRunner
REUSE_INSTRUCTION=('\nThis one pool will be reused unchanged across117 different TRAIL GAIA executions. '
 'Use the supplied first summary only to understand the input format and evaluation needs. '
 'Every instruction must evaluate the CURRENT history_for_evaluating, query and valid_span_ids. '
 'Do not hardcode any trace ID, span ID, step record ID, task-specific claim or verdict from the seed. '
 'Use generic criteria from the supplied taxonomy and runtime PostgreSQL tool; retain exactly2 judges+1 FINAL_AGGREGATOR.')

def validate_pool(pool):
    if not isinstance(pool,list) or len(pool)!=3:raise ValueError('Expected exactly2 judges+aggregator')
    names=[p.get('name') for p in pool]
    if len(set(names))!=3 or names.count('FINAL_AGGREGATOR')!=1:raise ValueError('Invalid shared pool names')
    for p in pool:
        if not isinstance(p.get('instructions'),str) or not p['instructions'].strip():raise ValueError('Empty shared judge instruction')
        if not isinstance(p.get('mcp_tools'),list):raise ValueError('Invalid tools list')
        if re.search(r'(?<![a-fA-F0-9])[a-fA-F0-9]{16,64}(?![a-fA-F0-9])',json.dumps(p)):
            raise ValueError('Shared pool hardcodes a trace/span/hash ID')
    return pool

def load_pool():
    pool=json.loads((SHARED/'pool.json').read_text());validate_pool(pool)
    manifest=json.loads((SHARED/'manifest.json').read_text());actual=engine.sha(SHARED/'pool.json')
    if manifest['pool_sha256']!=actual:raise RuntimeError('Cached pool changed: refusing to regenerate or continue')
    return pool,actual

class ReusedTrailRunner(ORIGINAL_RUNNER):
    async def agent(self,path,stage,instructions,payload,subset,tid,tools=True):
        if stage=='pool':instructions+=REUSE_INSTRUCTION
        return await super().agent(path,stage,instructions,payload,subset,tid,tools)
    async def prepare_shared_pool(self,cases):
        assert len(cases)==117 and all(c['subset']=='gaia' for c in cases)
        SHARED.mkdir(parents=True,exist_ok=True)
        with (SHARED/'creation.lock').open('a') as lock:
            while True:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:await asyncio.sleep(.2)
            try:
                c=cases[0];summary=json.loads((trail.PREP/'gaia'/(c['trace_id']+'.json')).read_text())
                payload={'query':'Evaluate this agent execution using the TRAIL taxonomy. Locate errors by their original span_id, not a step number.','history_for_evaluating':summary,'table_name':'trail','valid_span_ids':c['spans']}
                if not (SHARED/'pool.json').exists():
                    engine.dump(SHARED/'input.json',payload)
                    pool=validate_pool(await super().build_pool(SHARED,payload,'gaia',c['trace_id']))
                    engine.dump(SHARED/'pool.json',pool)
                else:validate_pool(json.loads((SHARED/'pool.json').read_text()))
                sha=engine.sha(SHARED/'pool.json')
                if not (SHARED/'manifest.json').exists():engine.dump(SHARED/'manifest.json',{'run_id':RUN_ID,'pool_sha256':sha,'seed_trace':c['trace_id'],'seed_summary_sha256':c['summary_sha256'],'seed_selection':'first GAIA in fixed audited ordering, independent of labels/predictions','cases':117,'policy':'One successful construction, cache immutable across all traces/retries/resumes; HTTP/pool-structure retries retained.'})
                pool,sha=load_pool()
                result={'status':'ok','benchmark':'TRAIL','kind':'shared_pool_construction','run_id':RUN_ID,'pool_sha256':sha,'judges':2,'aggregators':1,'charged_once':True}
                engine.dump(SHARED/'result.json',result)
                await self.tracing.publish(SHARED,result,self.model,retrospective=False)
                protocol=json.loads(task.PROTOCOL.read_text());protocol.update(pool='reused',shared_pool_sha256=sha,shared_pool_manifest=str(SHARED/'manifest.json'),pool_seed=c['trace_id'],reuse_instruction=REUSE_INSTRUCTION,pool_cost_accounting='shared cost/tokens/HTTP included once in GAIA evaluation; never duplicated into per-trace calls');engine.dump(task.PROTOCOL,protocol)
            finally:fcntl.flock(lock,fcntl.LOCK_UN)
    async def build_pool(self,path,payload,sub,tid):
        if sub!='gaia':raise ValueError('Only GAIA allowed')
        pool,sha=load_pool()
        engine.dump(path/'pool-reference.json',{'run_id':RUN_ID,'pool_sha256':sha,'shared_pool_path':str(SHARED/'pool.json'),'new_model_calls':0})
        return pool

def configure_task():
    task.TAG=TAG;task.ROOT=ROOT;task.RUN_ID=RUN_ID;task.STATUS=task.BASE/(TAG+'-status.json');task.PROTOCOL=task.BASE/(TAG+'-protocol.json');task.POOL_MODE='reused';task.RUN_DATE='08.12.2026';trail.TrailRunner=ReusedTrailRunner

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','status','tracker'],default='run',nargs='?');a=p.parse_args();configure_task()
    if a.action=='run':asyncio.run(task.launch())
    elif a.action=='status':task.configure();print(json.dumps(task.snapshot(persist=False)))
    else:print(json.dumps(task.tracker(),ensure_ascii=False))
