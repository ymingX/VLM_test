# vllm-client.py
# -*- coding: utf-8 -*-
import readline  # noqa: F401
import os
# 必须在 import vllm 前设置
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import sys
import shlex
import time
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any

import torch
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info


# ----------------------------
# Utilities
# ----------------------------

def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ensure_log_dir():
    os.makedirs("log", exist_ok=True)

def human_bytes(n: int) -> str:
    step = 1024.0
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < step:
            return f"{n:.3f} {unit}"
        n /= step
    return f"{n:.3f} PiB"

def cuda_mem_snapshot() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False}
    import pynvml
    pynvml.nvmlInit()
    idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    h = pynvml.nvmlDeviceGetHandleByIndex(idx)
    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
    name = pynvml.nvmlDeviceGetName(h)
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="ignore")
    return {
        "cuda": True,
        "device_id": idx,
        "device_name": name,
        "used": int(mem.used),
        "free": int(mem.free),
        "total": int(mem.total),
    }

def format_cuda_mem(mem: Dict[str, Any]) -> str:
    if not mem.get("cuda"):
        return "CUDA: 不可用"
    return (
        # f"CUDA[{mem['device_id']}] {mem['device_name']} | "
        f"used={human_bytes(mem['used'])}, free={human_bytes(mem['free'])}, total={human_bytes(mem['total'])}"
        # f"max_allocated={human_bytes(mem['max_allocated'])}, max_reserved={human_bytes(mem['max_reserved'])}"
    )

def safe_print(s: str):
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("utf-8", errors="ignore").decode("utf-8"), flush=True)

def log_event(path: str, payload: Dict[str, Any]):
    ensure_log_dir()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

def parse_command(line: str):
    parts = shlex.split(line.strip())
    if not parts:
        return None, []
    return parts[0], parts[1:]


# ----------------------------
# App State
# ----------------------------

@dataclass
class AppState:
    llm: Optional[LLM] = None
    processor: Optional[Any] = None  # AutoProcessor

    model_path: Optional[str] = None

    mode: str = "single"  # single | contextual
    performance: bool = False

    # chat history for contextual mode (Qwen-style messages)
    messages: List[Dict[str, Any]] = field(default_factory=list)

    # image for next user turn
    pending_image: Optional[str] = None

    # vLLM config
    max_model_len: int = 4096
    enforce_eager: bool = True  # True: 冷启动更快；False: 吞吐更高但初始化更慢

    # logging
    contextual_session_id: int = 0
    contextual_log_path: Optional[str] = None
    single_log_path: str = os.path.join("log", "single.log")

    def is_loaded(self) -> bool:
        return self.llm is not None and self.processor is not None


def get_contextual_log_path(state: AppState) -> str:
    ensure_log_dir()
    if state.contextual_log_path:
        return state.contextual_log_path
    state.contextual_session_id += 1
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    state.contextual_log_path = os.path.join(
        "log", f"contextual_{ts}_session{state.contextual_session_id}.log"
    )
    return state.contextual_log_path


# ----------------------------
# Prompt & MM input building
# ----------------------------

def build_user_message(text: str, image_path: Optional[str]) -> Dict[str, Any]:
    content = []
    if image_path:
        content.append({"type": "image", "image": image_path})
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}

def build_assistant_message(text: str) -> Dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}

def prepare_vllm_input(messages: List[Dict[str, Any]], processor) -> Dict[str, Any]:
    # 1) chat template -> prompt string
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # 2) process vision info -> multi_modal_data + kwargs
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )

    mm_data = {}
    if image_inputs is not None:
        mm_data["image"] = image_inputs
    if video_inputs is not None:
        mm_data["video"] = video_inputs

    return {
        "prompt": prompt,
        "multi_modal_data": mm_data,
        "mm_processor_kwargs": video_kwargs,
    }


# ----------------------------
# Inference
# ----------------------------

def infer_once(state: AppState, user_text: str) -> Dict[str, Any]:
    if not state.is_loaded():
        return {"ok": False, "error": "模型未加载。请先 /start [model_path]"}

    mem0 = cuda_mem_snapshot()
    if mem0.get("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()

    # Build message list according to mode
    user_msg = build_user_message(user_text, state.pending_image)
    used_image = state.pending_image
    state.pending_image = None  # consume

    if state.mode == "single":
        messages = [user_msg]
    else:
        messages = state.messages + [user_msg]

    # Prepare vLLM request
    t_prep0 = time.perf_counter()
    vllm_input = prepare_vllm_input(messages, state.processor)
    t_prep1 = time.perf_counter()

    # Generate
    # 你也可以把这些参数做成命令可调；这里先给稳妥默认
    sampling_params = SamplingParams(
        temperature=0.0,
        top_k=-1,
        max_tokens=512,
        stop_token_ids=[],
    )

    t_gen0 = time.perf_counter()
    outputs = state.llm.generate([vllm_input], sampling_params=sampling_params)
    t_gen1 = time.perf_counter()

    out0 = outputs[0]
    assistant_text = out0.outputs[0].text if out0.outputs else ""

    # token stats（vLLM 会给 token ids）
    prompt_tokens = len(getattr(out0, "prompt_token_ids", []) or [])
    gen_tokens = len(getattr(out0.outputs[0], "token_ids", []) or []) if out0.outputs else None

    # Update contextual history
    if state.mode == "contextual":
        state.messages = messages + [build_assistant_message(assistant_text)]

    t1 = time.perf_counter()
    mem1 = cuda_mem_snapshot()
    mem1=format_cuda_mem(mem1)
    mem0=format_cuda_mem(mem0)
    perf = {
        "time_total_s": float(f"{t1 - t0:.2f}"),
        "time_prepare_s": float(f"{t_prep1 - t_prep0:.2f}"),
        "time_generate_s": float(f"{t_gen1 - t_gen0:.2f}"),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "speed" : f"{gen_tokens / (t_gen1 - t_gen0):.2f} tokens/s",
        "cuda_device" : f"{torch.cuda.get_device_name(torch.cuda.current_device())} id:{torch.cuda.current_device()}",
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
  /start [model_path]               加载本地模型目录（vLLM 常驻 GPU，直到 /stop）
  /stop                             停止服务并释放显存
  /status                           查看状态

  /mode                             查看当前模式
  /mode single                 独立对话模式（每轮独立）
  /mode contextual                  关联对话模式（保留上下文）

  /image <路径>                     设置下一轮对话使用的图片（本地路径）
  /clear                            清除当前上下文（仅 contextual）
  /new                              开始新的关联对话会话（仅 contextual，创建新log）

  /performance [on|off]             开启/关闭性能统计显示
  /help                             显示帮助
  /exit 或 /quit                     退出程序

说明：
- 本程序使用 vLLM Python API（非 HTTP server），模型加载后会在本进程常驻。
- vLLM 不支持 GGUF；model_path 应是 Transformers/ModelScope 结构的本地目录。
""".strip()

def cmd_status(state: AppState):
    safe_print("=== 状态 ===")
    safe_print(f"时间: {now_str()}")
    safe_print(f"模型已加载: {state.is_loaded()}")
    safe_print(f"模型路径: {state.model_path}")
    safe_print(f"模式: {state.mode}")
    safe_print(f"性能统计: {'on' if state.performance else 'off'}")
    safe_print(f"待用图片: {state.pending_image}")
    safe_print(f"vLLM max_model_len: {state.max_model_len}")
    safe_print(f"vLLM enforce_eager: {state.enforce_eager}")
    if state.mode == "contextual":
        safe_print(f"上下文 message 数: {len(state.messages)}")
        safe_print(f"当前会话log: {get_contextual_log_path(state)}")
    else:
        safe_print(f"独立模式log: {state.single_log_path}")
    safe_print(format_cuda_mem(cuda_mem_snapshot()))

def cmd_start(state: AppState, model_path: str):
    if state.is_loaded():
        safe_print("模型已在运行中；如需切换模型，请先 /stop")
        return

    model_path = os.path.expanduser(model_path)
    if not os.path.isdir(model_path):
        safe_print(f"模型路径不是目录或不存在: {model_path}")
        return

    safe_print(f"开始加载模型(vLLM): {model_path}")
    t0 = time.perf_counter()

    # processor（Qwen3-VL 的 chat_template / image processor 都在这）
    processor = AutoProcessor.from_pretrained(model_path)

    llm_kwargs = dict(
        model=model_path,
        tokenizer=model_path,
        mm_encoder_tp_mode="data",
        tensor_parallel_size=1,
        max_model_len=state.max_model_len,
        dtype="auto",
        seed=0,
        disable_log_stats=True,
        enforce_eager=state.enforce_eager,
    )

    llm = LLM(**llm_kwargs)

    state.processor = processor
    state.llm = llm
    state.model_path = model_path

    t1 = time.perf_counter()
    safe_print(f"加载完成，用时 {t1 - t0:.2f}s")
    safe_print(format_cuda_mem(cuda_mem_snapshot()))

def cmd_stop(state: AppState):
    if not state.is_loaded():
        safe_print("当前没有运行中的模型。")
        return

    safe_print("正在停止服务并释放资源...")

    # 尽量先解除引用，再 GC
    try:
        state.llm = None
        state.processor = None
        state.model_path = None
        state.pending_image = None
        state.messages = []
        state.contextual_log_path = None
        state.contextual_session_id = 0
    finally:
        gc.collect()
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
    if arg not in ("single", "contextual"):
        safe_print("用法: /mode single 或 /mode contextual")
        return
    state.mode = arg
    safe_print(f"已切换到模式: {state.mode}")
    if state.mode == "contextual":
        get_contextual_log_path(state)

def cmd_image(state: AppState, path: str):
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
    state.contextual_log_path = None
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

def write_chat_log(state: AppState, user_text: str, assistant_text: str,
                   used_image: Optional[str], perf: Optional[Dict[str, Any]]):
    payload = {
        "time": now_str(),
        "mode": state.mode,
        "model_path": state.model_path,
        "image": used_image,
        "user": user_text,
        "assistant": assistant_text,
    }
    if state.performance and perf is not None:
        payload["perf"] = perf

    log_path = get_contextual_log_path(state) if state.mode == "contextual" else state.single_log_path
    log_event(log_path, payload)

def print_perf(perf: Dict[str, Any]):
    safe_print("=== 性能统计 ===")
    safe_print(
        f"耗时(s): total={perf['time_total_s']:.3f}, "
        f"prepare={perf['time_prepare_s']:.3f}, "
        f"generate={perf['time_generate_s']:.3f}"
    )
    safe_print(
        f"tokens: prompt={perf['prompt_tokens']}, generated={perf['generated_tokens']}"
        f" | speed={perf['speed']}"
    )
    safe_print("GPU(before): " + perf["cuda_mem_before"])
    safe_print("GPU(after) : " + perf["cuda_mem_after"])


# ----------------------------
# REPL Loop
# ----------------------------

def main():
    state = AppState()
    ensure_log_dir()

    safe_print("vLLM Qwen3-VL 交互客户端已启动。输入 /help 查看命令。")
    safe_print("提示：先 /start [本地模型目录]，如 /start ./models/Qwen/Qwen3-VL-4B-Instruct")

    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            safe_print("\n退出。")
            break
        except KeyboardInterrupt:
            # 不退出服务，仅取消这次输入
            safe_print("\n已取消当前输入（服务仍在运行）。")
            continue

        if not line:
            continue

        if line.startswith("/"):
            cmd, args = parse_command(line)
            if cmd == "/help":
                safe_print(HELP_TEXT)

            elif cmd == "/start":
                if len(args) != 1:
                    safe_print("用法: /start [model_path]")
                    continue
                cmd_start(state, args[0])

            elif cmd == "/stop":
                cmd_stop(state)

            elif cmd == "/status":
                cmd_status(state)

            elif cmd == "/mode":
                if len(args) == 0:
                    cmd_mode(state, None)
                elif len(args) == 1:
                    cmd_mode(state, args[0])
                else:
                    safe_print("用法: /mode 或 /mode single|contextual")

            elif cmd == "/image":
                if len(args) < 1:
                    safe_print("用法: /image <本地图片路径>")
                    continue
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

        # User message -> inference
        result = infer_once(state, line)
        if not result["ok"]:
            safe_print("错误: " + result["error"])
            continue

        assistant_text = result["assistant_text"]
        safe_print("\nassistant:\n" + assistant_text)

        write_chat_log(
            state,
            user_text=line,
            assistant_text=assistant_text,
            used_image=result.get("used_image"),
            perf=result.get("perf"),
        )

        if state.performance and result.get("perf"):
            print_perf(result["perf"])


if __name__ == "__main__":
    main()
