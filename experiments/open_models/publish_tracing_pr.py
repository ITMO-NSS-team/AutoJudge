"""Bounded retries for explicitly authorized PR publication during network failure."""
import json,os,subprocess,time
from pathlib import Path
from dotenv import dotenv_values
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
env=os.environ.copy();env['GH_DEBUG']=''
if not (env.get('GH_TOKEN') or env.get('GITHUB_TOKEN')):
 token=dotenv_values('/home/alina/Desktop/AutoJudge/.env').get('GITHUB_TOKEN')
 if token:env['GH_TOKEN']=token
for attempt in range(1,4):
 state={'phase':'publishing','attempt':attempt,'time':time.time()};(BASE/'pr-publication-status.json').write_text(json.dumps(state,indent=2))
 try:
  push=subprocess.run(['git','-c','http.version=HTTP/1.1','push','-u','origin','fix/open-model-langfuse-and-resume'],cwd=ROOT,env=env,timeout=90,capture_output=True,text=True)
  if push.returncode:raise RuntimeError('git push failed (network/auth); no PR created')
  r=subprocess.run(['gh','pr','create','--base','experiment/open-model-reproducibility','--head','fix/open-model-langfuse-and-resume','--title','Require verified Langfuse tracing for open-model experiments','--body-file',str(BASE/'tracing-pr-description.md')],cwd=ROOT,env=env,timeout=60,capture_output=True,text=True)
  if r.returncode:raise RuntimeError('PR creation failed (network/auth or existing PR); inspect gh pr list')
  state.update(phase='published',url=r.stdout.strip());(BASE/'pr-publication-status.json').write_text(json.dumps(state,indent=2));break
 except Exception as e:
  state.update(phase='retry_pending',error=type(e).__name__+': '+str(e));(BASE/'pr-publication-status.json').write_text(json.dumps(state,indent=2))
  if attempt<3:time.sleep(60)
else:
 state['phase']='publication_blocked';(BASE/'pr-publication-status.json').write_text(json.dumps(state,indent=2))
