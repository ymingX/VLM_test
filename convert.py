# make_batch_jsonl.py
# -*- coding: utf-8 -*-

import json
import argparse
from pathlib import Path

PROMPT = "Locate car license in bbox. Recognize license text. Determine types of license."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="in.txt", help="每行一个图片路径")
    ap.add_argument("--outfile", default="batch_input.jsonl", help="输出 JSONL 文件")
    ap.add_argument("--root", default="", help="可选：给每行路径加一个根目录前缀")
    args = ap.parse_args()

    infile = Path(args.infile)
    outfile = Path(args.outfile)
    root = args.root.strip()

    n = 0
    outfile.parent.mkdir(parents=True, exist_ok=True)

    with infile.open("r", encoding="utf-8") as fin, outfile.open("w", encoding="utf-8") as fout:
        for line in fin:
            p = line.strip()
            if not p:
                continue
            if p.startswith("#"):
                continue

            image_path = str(Path(root) / p) if root else p

            rec = {
                "id": str(n + 1),
                "image": image_path,
                "text": PROMPT,
                "return_perf": True,  # 便于其它 client/pipe 使用；client2 是否启用仍以 --perf 为准
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"done: {n} items -> {outfile}")

if __name__ == "__main__":
    main()
