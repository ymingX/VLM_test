# qwen_vl_repl_app.py
# -*- coding: utf-8 -*-
import readline  # noqa: F401

import os
import sys
import shlex
import time
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any

import torch
from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor

MAX_NEW_TOKENS=512

# ----------------------------
# Utilities
# ----------------------------

def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ensure_log_dir():
    os.makedirs("log", exist_ok=True)

def human_bytes(n: int) -> str:
    # simple human readable
    step = 1024.0
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < step:
            return f"{n:.2f} {unit}"
        n /= step
    return f"{n:.2f} PiB"

def cuda_mem_snapshot() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False}
    device = torch.cuda.current_device()
    return {
        "cuda": True,
        "device_id": device,
        "device_name": torch.cuda.get_device_name(device),
        "allocated": torch.cuda.memory_allocated(device),
        "reserved": torch.cuda.memory_reserved(device),
        "max_allocated": torch.cuda.max_memory_allocated(device),
        "max_reserved": torch.cuda.max_memory_reserved(device),
    }

def format_cuda_mem(mem: Dict[str, Any]) -> str:
    if not mem.get("cuda"):
        return "CUDA: 不可用"
    return (
        f"CUDA[{mem['device_id']}] {mem['device_name']} | "
        f"allocated={human_bytes(mem['allocated'])}, reserved={human_bytes(mem['reserved'])}, "
        f"max_allocated={human_bytes(mem['max_allocated'])}, max_reserved={human_bytes(mem['max_reserved'])}"
    )

def safe_print(s: str):
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("utf-8", errors="ignore").decode("utf-8"), flush=True)


# ----------------------------
# App State
# ----------------------------

@dataclass
class AppState:
    model = None
    processor = None
    model_id_or_path: Optional[str] = None

    mode: str = "independent"  # "independent" or "contextual"
    performance: bool = False

    # contextual chat history
    messages: List[Dict[str, Any]] = field(default_factory=list)

    # image path for next turn (applies to next user message)
    pending_image: Optional[str] = None

    # logging
    contextual_session_id: int = 0
    contextual_log_path: Optional[str] = None
    independent_log_path: str = os.path.join("log", "independent.log")

    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None


# ----------------------------
# Logging
# ----------------------------

def log_event(path: str, payload: Dict[str, Any]):
    ensure_log_dir()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

def get_contextual_log_path(state: AppState) -> str:
    ensure_log_dir()
    if state.contextual_log_path:
        return state.contextual_log_path
    # create one if missing
    state.contextual_session_id += 1
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    state.contextual_log_path = os.path.join("log", f"contextual_{ts}_session{state.contextual_session_id}.log")
    return state.contextual_log_path


# ----------------------------
# Core Inference
# ----------------------------

def build_user_content(text: str, image_path: Optional[str]) -> List[Dict[str, Any]]:
    content = []
    if image_path:
        # Qwen-VL supports local path; processor will load it.
        content.append({"type": "image", "image": image_path})
    content.append({"type": "text", "text": text})
    return content

def infer_once(state: AppState, user_text: str) -> Dict[str, Any]:
    if not state.is_loaded():
        return {"ok": False, "error": "模型未加载。请先 /start [model_path]"}

    # snapshot before
    mem0 = cuda_mem_snapshot()
    if mem0.get("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()

    # Build messages according to mode
    if state.mode == "independent":
        messages = [
            {
                "role": "user",
                "content": build_user_content(user_text, state.pending_image),
            }
        ]
    else:
        # contextual
        if not state.messages:
            state.messages = []
        messages = state.messages + [
            {
                "role": "user",
                "content": build_user_content(user_text, state.pending_image),
            }
        ]

    # consume pending image (only for next turn)
    used_image = state.pending_image
    state.pending_image = None

    # Preprocess
    t_pre0 = time.perf_counter()
    inputs = state.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    t_pre1 = time.perf_counter()

    # Important: move tensors to the same device as model (device_map auto may shard)
    # With HF-style generate, inputs can often stay on CPU and be moved internally,
    # but to be safe, we move tensors to first parameter's device when possible.
    # For sharded models, inputs on cuda:0 is usually fine.
    try:
        first_param_device = next(state.model.parameters()).device
        inputs = {k: (v.to(first_param_device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    except StopIteration:
        pass

    input_tokens = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else None

    # Generate
    t_gen0 = time.perf_counter()
    with torch.inference_mode():
        generated_ids = state.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
    t_gen1 = time.perf_counter()

    # Trim prompt
    in_ids = inputs["input_ids"]
    generated_ids_trimmed = [
        out_ids[len(in_ids[i]):] for i, out_ids in enumerate(generated_ids)
    ]

    # Decode
    t_dec0 = time.perf_counter()
    output_text = state.processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    t_dec1 = time.perf_counter()

    assistant_text = output_text[0] if output_text else ""

    # Update context if contextual
    if state.mode == "contextual":
        state.messages = messages + [{"role": "assistant", "content": [{"type": "text", "text": assistant_text}]}]

    t1 = time.perf_counter()
    mem1 = cuda_mem_snapshot()

    # token stats
    gen_tokens = int(generated_ids_trimmed[0].shape[-1]) if generated_ids_trimmed else None

    perf = {
        "time_total_s": t1 - t0,
        "time_preprocess_s": t_pre1 - t_pre0,
        "time_generate_s": t_gen1 - t_gen0,
        "time_decode_s": t_dec1 - t_dec0,
        "input_tokens": input_tokens,
        "generated_tokens": gen_tokens,
        "cuda_mem_before": mem0,
        "cuda_mem_after": mem1,
    }

    return {
        "ok": True,
        "assistant_text": assistant_text,
        "used_image": used_image,
        "perf": perf,
    }


# ----------------------------
# Commands
# ----------------------------

HELP_TEXT = r"""
可用命令：
  /start [model_path]         加载模型（常驻GPU，直到 /stop）
  /stop                       停止服务并释放显存
  /status                     查看状态

  /mode                       查看当前模式
  /mode independent           独立对话模式（每轮独立）
  /mode contextual            关联对话模式（保留上下文）

  /image <路径>               设置下一轮对话使用的图片（本地路径）
  /clear                      清除当前上下文（仅 contextual）
  /new                        开始新的关联对话会话（仅 contextual，创建新log）

  /performance [on|off]       开启/关闭性能统计显示
  /help                       显示帮助

输入非 / 开头的内容将作为用户消息发送给模型。
""".strip()

def cmd_status(state: AppState):
    safe_print("=== 状态 ===")
    safe_print(f"时间: {now_str()}")
    safe_print(f"模型已加载: {state.is_loaded()}")
    safe_print(f"模型路径/ID: {state.model_id_or_path}")
    safe_print(f"模式: {state.mode}")
    safe_print(f"性能统计: {'on' if state.performance else 'off'}")
    safe_print(f"待用图片: {state.pending_image}")
    if state.mode == "contextual":
        safe_print(f"上下文轮数(含assistant): {len(state.messages)} 条 message")
        safe_print(f"当前会话log: {get_contextual_log_path(state)}")
    else:
        safe_print(f"独立模式log: {state.independent_log_path}")
    safe_print(format_cuda_mem(cuda_mem_snapshot()))

def cmd_start(state: AppState, model_path: str):
    if state.is_loaded():
        safe_print("模型已在运行中；如需切换模型，请先 /stop")
        return

    safe_print(f"开始加载模型: {model_path}")
    t0 = time.perf_counter()
    print(torch.cuda.current_device())
    # 建议：AWQ/量化模型可用 dtype="auto"
    # 如需 flash_attention_2，自行加 attn_implementation="flash_attention_2" 且 dtype=torch.bfloat16 等
    state.model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype="auto",
        device_map={"": torch.cuda.current_device()},
        # device_map="auto",
    )
    state.processor = AutoProcessor.from_pretrained(model_path)

    state.model_id_or_path = model_path
    t1 = time.perf_counter()

    safe_print(f"加载完成，用时 {t1 - t0:.2f}s")
    safe_print(format_cuda_mem(cuda_mem_snapshot()))

    print("cuda available:", torch.cuda.is_available())
    print("first param device:", next(state.model.parameters()).device)
    # 如果模型支持 hf_device_map（通常有）
    if hasattr(state.model, "hf_device_map"):
        print("hf_device_map:", state.model.hf_device_map)

def cmd_stop(state: AppState):
    if not state.is_loaded():
        safe_print("当前没有运行中的模型。")
        return

    safe_print("正在停止服务并释放资源...")
    state.model = None
    state.processor = None
    state.model_id_or_path = None

    # 清理上下文与图片
    state.pending_image = None
    state.messages = []
    state.contextual_log_path = None
    state.contextual_session_id = 0

    # 释放显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    safe_print("已停止。")
    safe_print(format_cuda_mem(cuda_mem_snapshot()))

def cmd_mode(state: AppState, arg: Optional[str]):
    if arg is None:
        safe_print(f"当前模式: {state.mode}")
        return
    arg = arg.strip().lower()
    if arg not in ("independent", "contextual"):
        safe_print("用法: /mode independent 或 /mode contextual")
        return
    state.mode = arg
    safe_print(f"已切换到模式: {state.mode}")

    # 切换到 contextual 时，默认开启一个会话 log（但不强制清空历史）
    if state.mode == "contextual":
        get_contextual_log_path(state)

def cmd_image(state: AppState, path: str):
    if not path:
        safe_print("用法: /image <本地图片路径>")
        return
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        safe_print(f"图片不存在: {path}")
        return
    state.pending_image = path
    safe_print(f"已设置下一轮使用图片: {path}")

def cmd_clear(state: AppState):
    if state.mode != "contextual":
        safe_print("/clear 仅在 contextual 模式可用。")
        return
    state.messages = []
    safe_print("已清空当前上下文（contextual）。")

def cmd_new(state: AppState):
    if state.mode != "contextual":
        safe_print("/new 仅在 contextual 模式可用。")
        return
    state.messages = []
    state.pending_image = None
    state.contextual_log_path = None  # force new file
    path = get_contextual_log_path(state)
    safe_print(f"已开启新会话，log: {path}")

def cmd_performance(state: AppState, arg: Optional[str]):
    if arg is None:
        safe_print(f"性能统计: {'on' if state.performance else 'off'}")
        return
    arg = arg.strip().lower()
    if arg not in ("on", "off"):
        safe_print("用法: /performance on 或 /performance off")
        return
    state.performance = (arg == "on")
    safe_print(f"性能统计已设置为: {'on' if state.performance else 'off'}")

def write_chat_log(state: AppState, user_text: str, assistant_text: str, used_image: Optional[str], perf: Optional[Dict[str, Any]]):
    payload = {
        "time": now_str(),
        "mode": state.mode,
        "model": state.model_id_or_path,
        "image": used_image,
        "user": user_text,
        "assistant": assistant_text,
    }
    if state.performance and perf is not None:
        payload["perf"] = perf

    if state.mode == "contextual":
        log_path = get_contextual_log_path(state)
    else:
        log_path = state.independent_log_path

    log_event(log_path, payload)

def print_perf(perf: Dict[str, Any]):
    safe_print("=== 性能统计 ===")
    safe_print(
        f"Time: total={perf['time_total_s']:.3f}s, "
        f"preprocess={perf['time_preprocess_s']:.3f}s, "
        f"generate={perf['time_generate_s']:.3f}s, "
        f"decode={perf['time_decode_s']:.3f}s"
        f"Gen Speed: total={(perf['generated_tokens']/perf['time_generate_s']):.2f}tokens/s, "
    )
    safe_print(f"tokens: input={perf['input_tokens']}, generated={perf['generated_tokens']}")
    safe_print("GPU(before): " + format_cuda_mem(perf["cuda_mem_before"]))
    safe_print("GPU(after) : " + format_cuda_mem(perf["cuda_mem_after"]))


# ----------------------------
# REPL Loop
# ----------------------------

def parse_command(line: str):
    # returns (cmd, args_list)
    parts = shlex.split(line.strip())
    if not parts:
        return None, []
    return parts[0], parts[1:]

def main():
    state = AppState()
    ensure_log_dir()

    safe_print("Qwen 本地推理交互 App 已启动。输入 /help 查看命令。")
    safe_print("提示：先用 /start [model_path] 加载模型。")

    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            safe_print("\n退出。")
            break

        if not line:
            continue

        if line.startswith("/"):
            cmd, args = parse_command(line)
            if cmd in ("/help",):
                safe_print(HELP_TEXT)

            elif cmd == "/start":
                if len(args) != 1:
                    safe_print("用法: /start [model_path]")
                    continue
                cmd_start(state, args[0])



            elif cmd == "/stop":
                cmd_stop(state)

            elif cmd == "/set":
                if args[0]=="max_new_tokens":
                    MAX_NEW_TOKENS=args[1]
                    print("set max_new_tokens=%d",MAX_NEW_TOKENS)

            elif cmd == "/status":
                cmd_status(state)

            elif cmd == "/mode":
                if len(args) == 0:
                    cmd_mode(state, None)
                elif len(args) == 1:
                    cmd_mode(state, args[0])
                else:
                    safe_print("用法: /mode 或 /mode independent|contextual")

            elif cmd == "/image":
                if len(args) < 1:
                    safe_print("用法: /image <本地图片路径>")
                    continue
                # allow spaces path: args were shlex-split, join back
                img_path = " ".join(args)
                cmd_image(state, img_path)

            elif cmd == "/clear":
                cmd_clear(state)

            elif cmd == "/new":
                cmd_new(state)

            elif cmd == "/performance":
                if len(args) == 0:
                    cmd_performance(state, None)
                elif len(args) == 1:
                    cmd_performance(state, args[0])
                else:
                    safe_print("用法: /performance 或 /performance on|off")

            elif cmd in ("/exit", "/quit"):
                safe_print("退出。")
                break

            else:
                safe_print("未知命令。输入 /help 查看帮助。")

            continue

        # Normal user message
        user_text = line
        result = infer_once(state, user_text)
        if not result["ok"]:
            safe_print("错误: " + result["error"])
            continue

        assistant_text = result["assistant_text"]
        used_image = result.get("used_image")
        perf = result.get("perf")

        safe_print("\nassistant:\n" + assistant_text)

        # log
        write_chat_log(state, user_text, assistant_text, used_image, perf)

        # perf
        if state.performance and perf is not None:
            print_perf(perf)


if __name__ == "__main__":
    main()
