import asyncio
import importlib.util
import json
from pathlib import Path
import httpx

spec=importlib.util.spec_from_file_location('wwrun',Path(__file__).resolve().parents[1]/'experiments/open_models/run.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_stream_retries_empty_content_and_preserves_usage(tmp_path):
    requests=[]
    def handler(request):
        payload=json.loads(request.content);requests.append(payload)
        content=None if len(requests)==1 else 'OK'
        events=[{'provider':'mock','choices':[{'delta':{'content':content},'finish_reason':'stop'}]}, {'choices':[],'usage':{'cost':0.01,'prompt_tokens':1,'completion_tokens':1}}]
        return httpx.Response(200,text=''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n')
    async def run():
        runner=module.Runner('offline-test',module.MODEL,tracing=object())
        await runner.client.aclose()
        runner.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:return await runner.call(tmp_path,'judge',[])
        finally:await runner.client.aclose()
    result=asyncio.run(run())
    assert result['content']=='OK'
    assert len(requests)==2
    assert all(r['temperature']==0 and r['max_tokens']==1000000 for r in requests)
    assert all('Relace' in r['provider']['ignore'] for r in requests)
    calls=[json.loads(p.read_text()) for p in (tmp_path/'calls').glob('*.json')]
    assert len(calls)==2
    assert sum(r['response']['usage']['cost'] for r in calls)==0.02
    assert any('error' in r for r in calls)
    assert not list((tmp_path/'pending').glob('*.json'))
