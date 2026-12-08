"""AutoJudge TRAIL frozen-summary+DB repeat on the OpenCode Go subscription."""
import argparse,asyncio,hashlib,json,os,statistics,time
from pathlib import Path
from dotenv import dotenv_values
import trail_flash as trail
import run as engine
from run_accounting import identity
BASE=engine.BASE
TAG='trail-deepseek-go-summary-db-judges-2-20261207'
MODEL='deepseek/deepseek-v4.1-flash'
POOL_MODE='per-trace'
JUDGE_COUNT=2
RUN_DATE='07.12.2026'
ROOT=BASE/('artifacts-'+TAG)/MODEL.replace('/','__')/'judges-2'
RUN_ID=identity(ROOT)['run_id']
STATUS=BASE/(TAG+'-status.json')
PROTOCOL=BASE/(TAG+'-protocol.json')
def configure():
    trail.MODEL=MODEL;trail.TAG=TAG;trail.ROOT=ROOT;trail.ART=ROOT.parents[1];trail.RUN_ID=RUN_ID;trail.STATUS=STATUS;trail.PROTOCOL=PROTOCOL
    trail.GROUPS=[g for g in trail.GROUPS if g[0]=='gaia']
    trail.configure()
    engine.REASONING_ENABLED=True;engine.REASONING_EFFORT=None;engine.NO_REASONING=False;engine.MAX_OUTPUT_TOKENS=65536
    os.environ.update(WW_API_ENDPOINT='https://opencode.ai/inference/go/openai/v1/chat/completions',WW_API_MODEL='deepseek-v4.1-flash',WW_PROVIDER='go',WW_REQUEST_CONCURRENCY='4')
def snapshot(phase=None,started=None,persist=True,**extra):
    old=json.loads(STATUS.read_text()) if STATUS.exists() else {}
    start=started or old.get('started',time.time());groups={}
    for sub,*_,n in trail.GROUPS:
        rs=[];verified=0;latencies=[];http=cost=0;inp=out=unknown=0;stage_cost={};calls=0
        for p in (ROOT/sub).glob('*/result.json'):
            r=json.loads(p.read_text());rs.append(r);rp=p.parent/'langfuse-receipt.json'
            if r['status']=='ok':latencies.append(r['seconds'])
            if rp.exists():
                d=json.loads(rp.read_text());verified+=d.get('verified') is True and d.get('run_id')==RUN_ID and d.get('fingerprint')==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        for p in (ROOT/sub).glob('*/calls/*.json'):
            r=json.loads(p.read_text());u=r.get('response',{}).get('usage',{});v=u.get('opencode',{}).get('list_cost');unknown+=v is None;calls+=1;cost+=v or 0;http+=r.get('seconds',0);inp+=u.get('prompt_tokens',0);out+=u.get('completion_tokens',0);s=r.get('stage','other');g='judges' if s.startswith('judge-') else s;stage_cost[g]=stage_cost.get(g,0)+(v or 0)
        groups[sub]={'planned':n,'observed':len(rs),'valid':sum(r['status']=='ok' for r in rs),'verified':verified,'failed':sum(r['status']!='ok' for r in rs),'mean_successful_trace_seconds':statistics.mean(latencies) if latencies else None,'median_successful_trace_seconds':statistics.median(latencies) if latencies else None,'http_seconds_sum':http,'cost_api_equivalent_usd':cost if calls>unknown else None,'cost_stage_api_equivalent_usd':stage_cost,'calls':calls,'missing_cost_calls':unknown,'input_tokens':inp,'output_tokens':out}
    shared={'calls':0,'cost_api_equivalent_usd':0.,'missing_cost_calls':0,'input_tokens':0,'output_tokens':0,'http_seconds_sum':0.}
    if POOL_MODE=='reused':
        for p in (ROOT/'_shared').glob('**/calls/*.json'):
            r=json.loads(p.read_text());u=r.get('response',{}).get('usage',{});v=u.get('opencode',{}).get('list_cost');shared['calls']+=1;shared['cost_api_equivalent_usd']+=v or 0;shared['missing_cost_calls']+=v is None;shared['input_tokens']+=u.get('prompt_tokens',0);shared['output_tokens']+=u.get('completion_tokens',0);shared['http_seconds_sum']+=r.get('seconds',0)
    wall=time.time()-start
    if phase is None and old.get('phase') in ['complete','finished_with_errors','pilot_failed','blocked']:wall=old.get('wall_seconds',wall)
    s={**old,'pool_mode':POOL_MODE,'shared_pool':shared,'evaluation_total_api_equivalent_usd':sum((g['cost_api_equivalent_usd'] or 0) for g in groups.values())+shared['cost_api_equivalent_usd'],'evaluation_total_missing_cost_calls':sum(g['missing_cost_calls'] for g in groups.values())+shared['missing_cost_calls'],'phase':phase or old.get('phase','prepared'),'run_id':RUN_ID,'started':start,'updated':time.time(),'wall_seconds':wall,'counts':groups,**extra};
    if persist:engine.dump(STATUS,s)
    return s
async def launch():
    configure();started=json.loads(STATUS.read_text()).get('started',time.time()) if STATUS.exists() else time.time()
    cases=[c for c in json.loads((trail.PREP/'audit.json').read_text()) if c['subset']=='gaia'];assert len(cases)==117
    inputs=[]
    for c in cases:
        p=trail.PREP/c['subset']/(c['trace_id']+'.json');s=json.loads(p.read_text());source=Path(c['summary_source']);assert s==json.loads(source.read_text())
        assert engine.sha(source)==c['summary_sha256']
        text=json.dumps(s,ensure_ascii=False)
        assert all('"'+k+'":' not in text for k in trail.REMOVED)
        sid=s['step_by_step_summary'][0]['id'];original=trail.fetch(c['subset'],c['trace_id'],{'table_name':'trail','state_id':sid})
        assert original.get('message')=='Success',(c['subset'],c['trace_id'])
        assert trail.fetch(c['subset'],'not-this-trace',{'table_name':'trail','state_id':sid}).get('content') is None
        inputs.append({k:c[k] for k in ['subset','trace_id','summary_sha256','raw_sha256','summary_steps']})
    engine.dump(BASE/(TAG+'-input-audit.json'),inputs)
    engine.dump(PROTOCOL,{'run_id':RUN_ID,'conference':'ICDE','provider':'OpenCode Go Plus subscription','endpoint':os.environ['WW_API_ENDPOINT'],'model':MODEL,'api_model':os.environ['WW_API_MODEL'],'temperature':0,'reasoning':{'enabled':True},'max_output_tokens':65536,'judges':JUDGE_COUNT,'aggregators':1,'pool':POOL_MODE,'access':'frozen summary+PostgreSQL span retrieval','counts':{'gaia':117},'scope_amendment':'GAIA only; SWE-bench excluded by user. Earlier per-trace condition retains a separate cancelled SWE pilot; no SWE scheduling here.','trace_concurrency':1,'judge_concurrency':'parallel','request_concurrency':4,'pilot':'3 GAIA, then forced DB smoke with LF server read-back; verified smoke reused on resume; full run only on success','trace_passes':3,'http_attempts':3,'tool_rounds':10,'pool_validation_attempts':3,'aggregator_schema_attempts':3,'structured_pool_output':True,'prompts':'unchanged TRAIL TrailRunner from trail_flash.py; exhaustive supported errors, concise per error; no WW word cap','prompt_source_sha256':engine.sha(BASE/'trail_flash.py'),'taxonomy_schema_sha256':engine.sha(engine.ROOT/'src/autojudge/meta_agents/prompts/output_schema_prompts/trail_bench.py'),'input_audit_sha256':engine.sha(BASE/(TAG+'-input-audit.json')),'summaries':'existing frozen summaries, same inputs as prior GLM summary+DB run; generation excluded from cost/time','timing':'per-trace seconds pool+judges+aggregator+DB/schema retries; series wall includes LF/pauses; HTTP sum excludes queue/LF and overlaps parallel calls','cost':'API-equivalent usage.opencode.list_cost, not subscription payment; all retained attempts; preflight separate','scoring':'TRAIL upstream scorer; taxonomy/locations strict; failed outputs empty; planned denominator location/joint; category F1 over observed with coverage; Pearson valid score pairs'})
    runner=trail.TrailRunner(dotenv_values('/home/alina/.config/autojudge/provider-keys.env')['OPENCODE_API_KEY'],MODEL)
    assert runner.endpoint==os.environ['WW_API_ENDPOINT'] and runner.api_model=='deepseek-v4.1-flash'
    assert runner.intermediate_judges==JUDGE_COUNT
    async def evaluate(c,phase):
        snapshot(phase,started=started,current={'subset':c['subset'],'trace_id':c['trace_id']})
        await runner.evaluate(c)
        print(json.dumps(snapshot(phase,started=started)),flush=True)
    pilot=cases[:3]
    try:
        if hasattr(runner,'prepare_shared_pool'):
            snapshot('shared_pool',started=started)
            await runner.prepare_shared_pool(cases)
        for attempt in range(2):
            for c in pilot:await evaluate(c,'pilot_three')
            if all(json.loads((ROOT/c['subset']/c['trace_id']/'result.json').read_text())['status']=='ok' for c in pilot):break
        else:snapshot('pilot_failed',started=started);return
        c=pilot[0];p=ROOT/'_preflight'/'db-smoke';summary=json.loads((trail.PREP/c['subset']/(c['trace_id']+'.json')).read_text());sid=summary['step_by_step_summary'][0]['id']
        receipt=p/'langfuse-receipt.json'
        smoke_verified=receipt.exists() and json.loads(receipt.read_text()).get('verified') is True and json.loads(receipt.read_text()).get('run_id')==RUN_ID
        if not smoke_verified:
            await runner.agent(p,'db-smoke','You MUST call get_content_tool exactly once with the supplied state_id and table_name trail. After receiving it, reply OK.',{'state_id':sid,'table_name':'trail'},c['subset'],c['trace_id'])
            retrieved=[json.loads(f.read_text()) for f in (p/'retrieval').glob('*.json')]
            if not retrieved or not any(x['result'].get('message')=='Success' for x in retrieved):raise RuntimeError('DB smoke did not retrieve actual span')
            smoke={'status':'ok','run_id':RUN_ID,'benchmark':'TRAIL','kind':'db_tool_preflight','excluded_from_evaluation':True};engine.dump(p/'result.json',smoke);await runner.tracing.publish(p,smoke,MODEL,retrospective=False)
        for attempt in range(1,4):
            for c in cases:await evaluate(c,'running')
            s=snapshot('running',started=started,attempt=attempt,db_smoke_verified=True)
            if all(g['valid']==g['verified']==g['planned'] for g in s['counts'].values()):snapshot('complete',started=started,sheet_sync='pending');return
        snapshot('finished_with_errors',started=started,sheet_sync='pending')
    except Exception as e:snapshot('blocked',started=started,error=type(e).__name__+': '+str(e));raise
    finally:await runner.client.aclose()
def tracker():
    configure()
    import trail_tracker as tt
    tt.ROOT=ROOT;tt.RUN_ID=RUN_ID;tt.STATUS=STATUS;tt.MODEL=MODEL
    d=tt.snapshot();s=snapshot(persist=False)
    for row in d['rows']:
        sub=row[0].split()[-1];g=s['counts'][sub];row[3]=RUN_DATE;row[4]=MODEL;row[6]='enabled';row[7]=JUDGE_COUNT;row[11]='Завершён' if g['valid']==g['verified']==g['planned'] else s['phase'];row[18]=g['cost_api_equivalent_usd'] if g['cost_api_equivalent_usd'] is not None else 'Нет usage для оценки';row[19]=row[18]/g['planned'] if isinstance(row[18],(int,float)) else row[18]
        for ci,stage in [(22,'pool'),(23,'judges'),(24,'aggregator')]:row[ci]=g['cost_stage_api_equivalent_usd'].get(stage,'Нет usage для оценки' if g['calls'] else 'TBD')
        if POOL_MODE=='reused':
            shared=s['shared_pool'];gcost=g['cost_api_equivalent_usd'] or 0;known=g['calls']>g['missing_cost_calls'] or shared['calls']>shared['missing_cost_calls'];row[18]=gcost+shared['cost_api_equivalent_usd'] if known else 'TBD';row[19]=row[18]/g['planned'] if known else 'TBD';row[22]=shared['cost_api_equivalent_usd'] if shared['calls']>shared['missing_cost_calls'] else 'TBD';row[25]+=shared['input_tokens'];row[26]+=shared['output_tokens'];row[21]+=shared['http_seconds_sum']/86400;row[10]='reused:1 pool for117 GAIA';row[20]=s['wall_seconds']/86400
            row[28]+=' Shared pool cost/tokens/HTTP included ONCE; no pool generation per trace; successful trace latency excludes one-time construction. Shared missing cost='+str(shared['missing_cost_calls'])+'.'
        row[28]+=' OpenCode Go Plus; DeepSeek; t0 reasoning enabled;'+str(JUDGE_COUNT)+'+1 graph per trace; max65536. Cost≈USD from usage.opencode.list_cost, not subscription payment; summaries/preflight excluded. Pool mode='+POOL_MODE+'. Series wall and successful-trace mean/median in status; HTTP sum overlaps judges.'
    return d
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','status','tracker'],default='run',nargs='?');a=p.parse_args()
    if a.action=='run':asyncio.run(launch())
    elif a.action=='status':
        configure();print(json.dumps(snapshot(persist=False)))
    else:print(json.dumps(tracker(),ensure_ascii=False))
