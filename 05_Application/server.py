"""Local research interface for the revised seven-model, 24-input study."""
import argparse
import json
from pathlib import Path
import sys
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse
APP=Path(__file__).resolve().parent
sys.path.insert(0,str(APP.parent/'03_Code'))
from application_model import ApplicationModels

class Handler(SimpleHTTPRequestHandler):
    runtime=None
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(APP),**kwargs)
    def send_json(self,value,status=200):
        data=json.dumps(value,allow_nan=False).encode('utf-8')
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/api/config':return self.send_json(self.runtime.config())
        if path=='/api/metrics':return self.send_json(self.runtime.metrics.to_dict(orient='records'))
        if path=='/api/classification-metrics':return self.send_json(self.runtime.class_metrics.to_dict(orient='records'))
        if path.startswith('/api/'):return self.send_json(dict(error='Unknown endpoint'),404)
        return super().do_GET()
    def do_POST(self):
        try:
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<=50000:raise ValueError('Invalid request size')
            payload=json.loads(self.rfile.read(length))
            if self.path=='/api/forward':return self.send_json(self.runtime.forward(payload['recipe'],payload.get('model','ETR'),payload.get('classifier','GB')))
            if self.path=='/api/inverse':return self.send_json(self.runtime.inverse(payload['target_nm'],payload.get('max_bead_probability',.2)))
            return self.send_json(dict(error='Unknown endpoint'),404)
        except (ValueError,KeyError,TypeError) as exc:return self.send_json(dict(error=str(exc)),400)
    def log_message(self,format,*args):print(format%args,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8000);args=parser.parse_args()
    Handler.runtime=ApplicationModels()
    print(f'ElectroSpinML revision 20261127: http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
