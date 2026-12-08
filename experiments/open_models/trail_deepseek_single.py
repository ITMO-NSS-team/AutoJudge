"""TRAIL GAIA117, per-trace1 microjudge+1aggregator, DeepSeek/OpenCode Go."""
import argparse,asyncio,json
import trail_deepseek_go as task
import trail_flash as trail
from run_accounting import identity
TAG='trail-deepseek-go-summary-db-judges-1-20261208'
ROOT=task.BASE/('artifacts-'+TAG)/task.MODEL.replace('/','__')/'judges-1'
RUN_ID=identity(ROOT)['run_id']
class SingleTrailRunner(trail.TrailRunner):
    intermediate_judges=1

def configure_task():
    task.TAG=TAG;task.ROOT=ROOT;task.RUN_ID=RUN_ID;task.STATUS=task.BASE/(TAG+'-status.json');task.PROTOCOL=task.BASE/(TAG+'-protocol.json');task.POOL_MODE='per-trace';task.JUDGE_COUNT=1;task.RUN_DATE='08.12.2026';trail.TrailRunner=SingleTrailRunner

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','status','tracker'],default='run',nargs='?');a=p.parse_args();configure_task()
    if a.action=='run':asyncio.run(task.launch())
    elif a.action=='status':task.configure();print(json.dumps(task.snapshot(persist=False)))
    else:print(json.dumps(task.tracker(),ensure_ascii=False))
