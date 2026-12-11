"""Run the complete launcher with a fake interpreter and local stub servers."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.name == "nt" or not shutil.which("setsid"), reason="Linux process groups required")
def test_launcher_restarts_cache_treatments_and_reuses_one_snapshot_and_fixture(tmp_path):
    root=Path(__file__).resolve().parents[2]
    fake=tmp_path/"fake-python"
    fake.write_text(f"#!{sys.executable}\n"+r'''
import json,os,sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
if sys.argv[1]=='-c':
    if 'json.load' in sys.argv[2]:
        code=sys.argv[2];sys.argv=sys.argv[2:];exec(code)
    raise SystemExit(0)
args=sys.argv[1:]
def value(flag):return args[args.index(flag)+1]
kind='serve' if args[0].endswith('serve_vllm.py') else args[1]
with open(os.environ['COMPARE_TRACE'],'a') as out:
    out.write(json.dumps(dict(kind=kind,args=args))+'\n')
if kind=='serve':
    Path(value('--manifest')).write_text('{}')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200);self.end_headers();self.wfile.write(b'{}')
        def log_message(self,*args):pass
    HTTPServer.allow_reuse_address=True
    HTTPServer(('127.0.0.1',int(value('--port'))),Handler).serve_forever()
elif kind=='snapshot':
    Path(value('--out')).write_text(json.dumps(dict(model=dict(snapshot='/same/frozen/model'))))
elif kind=='prepare':
    Path(value('--out')).write_text(json.dumps(dict(max_model_len=16384)))
else:
    Path(value('--out')).write_text('{}')
''')
    fake.chmod(0o755)
    samples=tmp_path/"samples.jsonl"
    samples.write_text('{}\n')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    trace=tmp_path/"trace.jsonl"
    env={**os.environ, "SLURM_SUBMIT_DIR":str(root), "HF_PYTHON":str(fake),
        "VLLM_PYTHON":str(fake), "SAMPLES":str(samples), "OUTPUT":str(tmp_path/"run"),
        "PORT":str(port), "COMPARE_TRACE":str(trace), "RUN_GAMES":"0", "DTYPE":"bfloat16"}
    env.pop("FIXTURE",None)
    result=subprocess.run(['bash',str(root/'ctrlg-alfworld/slurm/compare_backends.sh')],
        env=env,cwd=root,capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    events=[json.loads(line) for line in trace.read_text().splitlines()]
    assert [e['kind'] for e in events]==['snapshot','prepare','run','serve','run','serve','run','summarize']
    def arg(event,flag):return event['args'][event['args'].index(flag)+1]
    runs=[e for e in events if e['kind']=='run']
    assert [arg(e,'--arm') for e in runs]==['hf','vllm_off','vllm_on']
    for flag in ('--fixture','--snapshot-info','--dtype','--config','--split','--max-steps'):
        assert len({arg(e,flag) for e in runs})==1
    assert all('--skip-games' in e['args'] for e in runs)
    servers=[e for e in events if e['kind']=='serve']
    assert '--disable-prefix-caching' in servers[0]['args']
    assert '--disable-prefix-caching' not in servers[1]['args']
    assert all(arg(e,'--model')=='/same/frozen/model' and arg(e,'--max-num-seqs')=='1'
        and arg(e,'--dtype')=='bfloat16' for e in servers)
    assert (tmp_path/'run/comparison.json').is_file()
    with socket.socket() as sock:
        assert sock.connect_ex(('127.0.0.1',port))!=0
