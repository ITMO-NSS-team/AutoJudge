"""Resume the technical pilot, gate the full DeepSeek grid, persist status."""
import json, os, subprocess, sys, time
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
MODEL='deepseek/deepseek-v4.1-flash'
def status(**kw):
 (BASE/'supervisor-status.json').write_text(json.dumps({'time':time.time(),**kw},indent=2))
def main():
 # Optional existing pilot PID prevents overlapping paid requests.
 if len(sys.argv)>1:
  pid=int(sys.argv[1]);status(phase='waiting_for_existing_pilot',pid=pid)
  while True:
   try:os.kill(pid,0)
   except ProcessLookupError:break
   time.sleep(5)
 command=[sys.executable,str(BASE/'run.py'),'run']
 status(phase='pilot')
 rc=subprocess.call(command+['--limit','1'],cwd=ROOT)
 results=[json.loads(p.read_text()) for p in (BASE/'artifacts'/MODEL.replace('/','__')).glob('judges-*/*/*/result.json')]
 # Run before the full dataset, so eight records correspond to 2 pilot traces x 4 counts.
 if rc or len(results)!=8 or any(r['status']!='ok' for r in results):
  status(phase='pilot_failed',returncode=rc,results=len(results),failures=[r for r in results if r['status']!='ok']);return 1
 status(phase='full_grid',model=MODEL,judges=[2,3,4,5],hand=58,algo=126)
 rc=subprocess.call(command,cwd=ROOT)
 subprocess.call([sys.executable,str(BASE/'run.py'),'report'],cwd=ROOT)
 status(phase='complete' if rc==0 else 'failed',returncode=rc)
 return rc
if __name__=='__main__':raise SystemExit(main())
