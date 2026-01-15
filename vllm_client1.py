# client1_repl.py
# -*- coding: utf-8 -*-
import readline  # noqa: F401
import json
import shlex
import requests

SERVER = "http://127.0.0.1:8001"

mode = "single"          # single | contextual
performance = False
pending_image = None
session_id = None

HELP = r"""
/start [model_path]          让 server 加载模型（不填则用 server 默认）
/stop                        让 server 卸载模型、释放显存
/status                      查看 server 状态

/mode                        查看模式
/mode single                 单轮独立
/mode contextual             上下文对话（需要 session）
/new                         新建 session（仅 contextual）
/clear                       清空当前 session 历史（仅 contextual）

/image <path>                绑定下一轮图片
/performance on|off           是否让 server 返回 perf，并打印

/exit /quit                   退出
""".strip()

def post(path, payload=None, timeout=3600):
    r = requests.post(f"{SERVER}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()

def get(path, timeout=30):
    r = requests.get(f"{SERVER}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()

def main():
    global mode, performance, pending_image, session_id
    print("client1 REPL (HTTP). /help 查看命令。")

    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break

        if not line:
            continue

        if line.startswith("/"):
            cmd, *rest = shlex.split(line)
            args = rest

            if cmd == "/help":
                print(HELP)

            elif cmd == "/status":
                print(json.dumps(get("/status"), ensure_ascii=False, indent=2))

            elif cmd == "/start":
                payload = {}
                if len(args) == 1:
                    payload["model_path"] = args[0]
                resp = post("/start", payload)
                print(json.dumps(resp, ensure_ascii=False, indent=2))

            elif cmd == "/stop":
                resp = post("/stop", {})
                session_id = None
                print(json.dumps(resp, ensure_ascii=False, indent=2))

            elif cmd == "/mode":
                if len(args) == 0:
                    print("mode =", mode)
                elif len(args) == 1 and args[0] in ("single", "contextual"):
                    mode = args[0]
                    print("mode =", mode)
                    if mode == "contextual" and session_id is None:
                        # 自动 new 一个 session
                        resp = post("/session/new", {})
                        session_id = resp["session_id"]
                        print(f"new session_id={session_id} log_path={resp['log_path']}")
                else:
                    print("用法: /mode 或 /mode single|contextual")

            elif cmd == "/new":
                resp = post("/session/new", {})
                session_id = resp["session_id"]
                print(f"new session_id={session_id} log_path={resp['log_path']}")

            elif cmd == "/clear":
                if not session_id:
                    print("当前没有 session；先 /new 或切到 /mode contextual 自动创建。")
                else:
                    print(post("/session/clear", {"session_id": session_id}))

            elif cmd == "/image":
                if not args:
                    print("用法: /image <path>")
                else:
                    pending_image = " ".join(args)
                    print("OK image =", pending_image)

            elif cmd == "/performance":
                if len(args) == 1 and args[0] in ("on", "off"):
                    performance = (args[0] == "on")
                    print("performance =", performance)
                else:
                    print("用法: /performance on|off")

            elif cmd in ("/exit", "/quit"):
                print("退出。")
                break

            else:
                print("未知命令。")
            continue

        # 普通文本 -> 调用 server
        if mode == "single":
            resp = post("/single", {
                "text": line,
                "image": pending_image,
                "max_tokens": 512,
                "temperature": 0.0,
                "return_perf": performance,
            })
        else:
            if session_id is None:
                resp2 = post("/session/new", {})
                session_id = resp2["session_id"]
                print(f"(auto) new session_id={session_id}")
            resp = post("/chat", {
                "session_id": session_id,
                "text": line,
                "image": pending_image,
                "max_tokens": 512,
                "temperature": 0.0,
                "return_perf": performance,
            })

        pending_image = None
        print("\nassistant:\n" + resp["text"])
        if performance and resp.get("perf") is not None:
            print(json.dumps(resp["perf"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
