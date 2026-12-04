"""Finish only DeepSeek two-judge Hand/Algo; preserve and retry failures."""
import json,subprocess,sys,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
def state(**kw):(BASE/'qwen38-status.json').write_text(json.dumps({'time':time.time(),**kw},indent=2))
for attempt in range(1,5):
 state(phase='finishing_two_judges',model='qwen/qwen3.8-27b',attempt=attempt,judges=[2],retry_failed=True)
 rc=subprocess.call([sys.executable,str(BASE/'run.py'),'run','--judges','2','--retry-failed','--model','qwen/qwen3.8-27b','--reasoning-enabled','--max-output-tokens','235929'],cwd=ROOT)
 results=[]
 for sub,expected in [('hand',58),('algo',126)]:
  fs=list((BASE/'artifacts/qwen__qwen3.8-27b/judges-2'/sub).glob('*/result.json'))
  rs=[json.loads(p.read_text()) for p in fs]
  results.append({'subset':sub,'expected':expected,'completed':len(rs),'valid':sum(r['status']=='ok' for r in rs)})
 if all(r['valid']==r['expected'] for r in results):
  state(phase='complete_two_judges',results=results);break
 if rc:
  state(phase='retrying_two_judges',returncode=rc,results=results)
else:state(phase='needs_inspection_two_judges',results=results)
