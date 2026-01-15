# client3_pipe.py
# -*- coding: utf-8 -*-

import sys
import json
import requests

SERVER = "http://127.0.0.1:8001"

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            r = requests.post(f"{SERVER}/single", json={
                "text": req.get("text", ""),
                "image": req.get("image"),
                "max_tokens": int(req.get("max_tokens", 256)),
                "temperature": float(req.get("temperature", 0.0)),
                "return_perf": bool(req.get("return_perf", False)),
            }, timeout=600)
            r.raise_for_status()
            resp = r.json()
            out = {
                "id": req.get("id"),
                "image": req.get("image"),
                "text": req.get("text", ""),
                "output_text": resp.get("text", ""),
                "perf": resp.get("perf"),
            }
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False) + "\n")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
