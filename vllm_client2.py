# client2_batch_file.py
# -*- coding: utf-8 -*-

import json
import argparse
import requests

SERVER = "http://127.0.0.1:8001"

def read_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def post(path, payload=None, timeout=3600):
    r = requests.post(f"{SERVER}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()
def get(path, timeout=30):
    r = requests.get(f"{SERVER}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--infile", required=True)
    ap.add_argument("--outfile", default="batch_output.jsonl")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--perf", action="store_true")
    args = ap.parse_args()
    print(args)

    status=get("/status")
    print("server status:", json.dumps(status, ensure_ascii=False, indent=2))
    if status.get("model_path") != args.model:
        # 如果 server 上加载的模型与目标不同，先 stop 再 start
        try:
            post("/stop", {})
        except Exception:
            pass
        resp = post("/start", {"model_path": args.model})
        print(json.dumps(resp, ensure_ascii=False, indent=2))

    items = read_jsonl(args.infile)

    with open(args.outfile, "w", encoding="utf-8") as out:
        for i in range(0, len(items), args.chunk):
            chunk = items[i:i+args.chunk]
            r = requests.post(f"{SERVER}/single_batch", json={
                "items": chunk,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "return_perf": args.perf,
            }, timeout=3600)
            r.raise_for_status()
            resp = r.json()
            for row in resp["results"]:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        perf = resp.get("perf")
        if perf is not None:
            out.write(json.dumps(perf, ensure_ascii=False) + "\n")

    print("done ->", args.outfile)

if __name__ == "__main__":
    main()
