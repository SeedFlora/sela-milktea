"""Local smoke tests with no remote credentials, raw reviews, checkpoints or GPU."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import Handler, ThreadingHTTPServer, SITE, MIMES


class SiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.results = ROOT / "results"
        cls.server.allowed = {"/"+p.relative_to(SITE).as_posix():p for p in SITE.rglob("*")
                              if p.is_file() and p.suffix in MIMES and p.resolve().is_relative_to(SITE)}
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def fetch(self, path, method="GET", body=None, headers=None):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=8)
        try:
            conn.request(method,path,body,headers or {})
            res=conn.getresponse()
            return res.status, res.read()
        finally:
            conn.close()

    def test_aggregates(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMP")) as tmp, patch.dict(os.environ,{"MILKTEA_PRIVATE":tmp}):
            base=json.loads((SITE/"aggregate.json").read_bytes())
            code,raw=self.fetch("/api/results")
            db=json.loads(raw)
            self.assertEqual(code,200)
            self.assertFalse(db["local"])
            for name,rows in base.items():
                if name!="source":
                    self.assertEqual(rows,db[name])
            ckpt=Path(tmp)/"checkpoint"
            ckpt.mkdir()
            (ckpt/"index.txt").write_text("10")
            self.assertEqual(json.loads(self.fetch("/api/results")[1])["settings"],["winner"])

    def test_assets(self):
        for name,path in self.server.allowed.items():
            code,body=self.fetch(name)
            self.assertEqual(code,200)
            self.assertEqual(body,path.read_bytes())
        self.assertEqual(self.fetch("/")[1],(SITE/"index.html").read_bytes())
        if (ROOT/'scene/sela.glb').is_file():
            self.assertEqual((SITE/'assets/sela.glb').read_bytes(),(ROOT/'scene/sela.glb').read_bytes())
        self.assertIn('summary',json.loads((SITE/'aggregate.json').read_bytes()))

    def test_private_paths(self):
        for p in ["/../README.md","/private/audit.csv","/results/summary.csv","/.git/config","/.env"]:
            self.assertEqual(self.fetch(p)[0],404)
        self.assertEqual(self.fetch("/",headers={"Host":"external.invalid"})[0],403)
        self.assertEqual(self.fetch("/predict","POST","{}",{"Content-Type":"application/json","Origin":"https://external.invalid"})[0],403)
        self.assertEqual(self.fetch("/predict","POST","{}",{"Content-Type":"application/json"})[0],400)

    def test_serverless(self):
        js="""
        const assert=require('node:assert/strict')
        const handler=require('./api/results.js')
        const reference=require('./site/aggregate.json')
        async function get(method){
          const res={setHeader(){},end(s){return JSON.parse(s)}}
          return [await handler({method},res),res.statusCode]
        }
        ;(async()=>{
          assert.deepEqual(await get('GET'),[reference,200])
          assert.equal((await get('POST'))[1],405)
          const {source,...payload}=reference
          process.env.SUPABASE_URL='https://test.supabase.co'
          process.env.SUPABASE_PUBLISHABLE_KEY='sb_publishable_test'
          global.fetch=async()=>({ok:true,json:async()=>[{payload}]})
          assert.deepEqual(await get('GET'),[{source:'supabase',...payload},200])
          global.fetch=async()=>({ok:true,json:async()=>[{payload:{...payload,summary:[]}}]})
          assert.deepEqual(await get('GET'),[reference,200])
          global.fetch=async()=>{throw Error('offline')}
          assert.deepEqual(await get('GET'),[reference,200])
        })().catch(e=>{console.error(e.message.slice(0,200));process.exitCode=1})
        """
        subprocess.run(["node","-e",js],check=True,cwd=ROOT,
                       env={k:v for k,v in os.environ.items() if not k.startswith("SUPABASE_")})


if __name__=="__main__":
    unittest.main(verbosity=2)
