"""Wait for first timing pass; retry failed cases twice without rerunning successes."""
import os,subprocess,sys,time,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
if len(sys.argv)>1:
 while True:
  try:os.kill(int(sys.argv[1]),0)
  except ProcessLookupError:break
  time.sleep(10)
for attempt in range(2):
 p=BASE/'deepseek-go-latency-20261204-report.json'
 if p.exists():
  d=json.loads(p.read_text())
  if len(d['cases'])==10 and all(r['status']=='ok' for r in d['cases']):break
 subprocess.call([sys.executable,str(BASE/'benchmark_deepseek_latency.py')],cwd=BASE.parents[1])
