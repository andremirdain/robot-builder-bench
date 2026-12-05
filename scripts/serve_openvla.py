"""Serve one OpenVLA checkpoint on 127.0.0.1 so a bench on another machine can ask it for actions.

    python serve_openvla.py [--port 8765] [--model openvla/openvla-7b]

    GET  /health                      -> {"model": ..., "unnorm_keys": [...], "device": ...}
    POST /act   {"image_jpeg_b64": ..., "instruction": ..., "unnorm_key": ...}
                                      -> {"action": [dx, dy, dz, droll, dpitch, dyaw, gripper], "ms": ...}

Listens on the loopback address only; reach it through an SSH tunnel.
"""
import argparse, base64, io, json, time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--model", default="openvla/openvla-7b")
args = parser.parse_args()

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print("loading", args.model, "on", device, flush=True)
t0 = time.time()
processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
KEYS = sorted(vla.norm_stats.keys())
print(f"loaded in {time.time() - t0:.0f} s; {len(KEYS)} un-normalisation keys", flush=True)
print("READY", flush=True)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"model": args.model, "unnorm_keys": KEYS, "device": device})

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            image = Image.open(io.BytesIO(base64.b64decode(request["image_jpeg_b64"]))).convert("RGB")
            prompt = f"In: What action should the robot take to {request['instruction'].lower().rstrip('.')}?\nOut:"
            t = time.time()
            inputs = processor(prompt, image).to(device, dtype=torch.bfloat16)
            with torch.inference_mode():
                action = vla.predict_action(**inputs, unnorm_key=request.get("unnorm_key", "bridge_orig"), do_sample=False)
            self._send(200, {"action": [float(x) for x in action], "ms": round(1000 * (time.time() - t))})
        except Exception as problem:  # the client should see what went wrong
            self._send(500, {"error": f"{type(problem).__name__}: {problem}"})

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
