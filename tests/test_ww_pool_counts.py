import asyncio,importlib.util,json
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('ww_count_runner',Path(__file__).resolve().parents[1]/'experiments/open_models/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

@pytest.mark.parametrize('count',[1,2,3,6])
def test_exact_intermediate_count_and_one_aggregator(tmp_path,monkeypatch,count):
    monkeypatch.setattr(m,'BASE',tmp_path);monkeypatch.setattr(m,'ART',tmp_path/'artifacts');monkeypatch.setattr(m,'RETRY_FAILED',True,raising=False)
    summary=tmp_path/'summaries/hand/trace.json';summary.parent.mkdir(parents=True);summary.write_text(json.dumps({'steps':[{'state_id':'trace_1','summary':'Evidence'}]}))
    runner=object.__new__(m.Runner);runner.model='test/model';stages=[]
    async def agent(path,stage,*a,**k):
        stages.append(stage)
        if stage=='pool':return json.dumps([{'name':f'JUDGE_{i}','instructions':'Check evidence','mcp_tools':[]} for i in range(count)]+[{'name':'FINAL_AGGREGATOR','instructions':'Aggregate','mcp_tools':[]}])
        if stage=='aggregator':return json.dumps({'agent':'WebSurfer','step':1,'reason':'Evidence'})
        return 'Finding'
    monkeypatch.setattr(runner,'agent',agent)
    asyncio.run(runner._trace_impl('hand',{'question_ID':'trace','question':'Task','history':[{}],'mistake_agent':'WebSurfer','mistake_step':0},count))
    assert stages.count('pool')==stages.count('aggregator')==1
    assert len([s for s in stages if s.startswith('judge-')])==count
    root=tmp_path/'artifacts/test__model'/f'judges-{count}/hand/trace'
    result=json.loads((root/'result.json').read_text());pool=json.loads((root/'pool.json').read_text())
    assert result['status']=='ok' and result['judges']==count
    assert len(pool)==count+1
