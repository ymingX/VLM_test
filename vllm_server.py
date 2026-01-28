# vlm_server.py
# -*- coding: utf-8 -*-
import readline  # noqa: F401
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

# -------- config --------
DEFAULT_MODEL_PATH = os.environ.get("VLM_MODEL_PATH", "./models/Qwen/Qwen3-VL-4B-Instruct")
DEFAULT_MAX_MODEL_LEN = int(os.environ.get("VLM_MAX_MODEL_LEN", "2048"))
DEFAULT_ENFORCE_EAGER = os.environ.get("VLM_ENFORCE_EAGER", "1") == "1"
DEFAULT_GPU_MEMORY_UTILIZATION = float(os.environ.get("VLM_GPU_MEMORY_UTILIZATION", "0.7"))
LOG_DIR = os.environ.get("VLM_LOG_DIR", "log")

DEFAULT_PROMPT = "Locate car license in bbox. Recognize license text. Determine types of license."

# -------- utils --------
def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ensure_log_dir():
    os.makedirs(LOG_DIR, exist_ok=True)

def log_event(path: str, payload: Dict[str, Any]):
    ensure_log_dir()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")

def human_bytes(n: int) -> str:
    step = 1024.0
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < step:
            return f"{n:.3f} {unit}"
        n /= step
    return f"{n:.3f} PiB"

def cuda_mem_snapshot() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False, "error": "cuda not available"}
    try:
        import pynvml
    except ModuleNotFoundError as exc:
        return {"cuda": False, "error": f"pynvml not available: {exc}"}
    try:
        pynvml.nvmlInit()
        idx = torch.cuda.current_device()
        h = pynvml.nvmlDeviceGetHandleByIndex(idx)
        mi = pynvml.nvmlDeviceGetMemoryInfo(h)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="ignore")
        return {
            "cuda": True,
            "device_id": idx,
            "device_name": name,
            "used": int(mi.used),
            "free": int(mi.free),
            "total": int(mi.total),
        }
    except pynvml.NVMLError as exc:
        return {"cuda": False, "error": f"nvml error: {exc}"}
def format_cuda_mem(mem: Dict[str, Any]) -> str:
    if not mem.get("cuda"):
        err = mem.get("error")
        return f"CUDA: 不可用{f' ({err})' if err else ''}"
    return (
        # f"CUDA[{mem['device_id']}] {mem['device_name']} | "
        f"used={human_bytes(mem['used'])}, free={human_bytes(mem['free'])}, total={human_bytes(mem['total'])}"
        # f"max_allocated={human_bytes(mem['max_allocated'])}, max_reserved={human_bytes(mem['max_reserved'])}"
    )


def build_user_message(text: str, image: Optional[str]) -> Dict[str, Any]:
    content = []
    if image:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}

def build_assistant_message(text: str) -> Dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}

def prepare_vllm_input(messages: List[Dict[str, Any]], processor) -> Dict[str, Any]:
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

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

    return {"prompt": prompt, "multi_modal_data": mm_data, "mm_processor_kwargs": video_kwargs}

# -------- state --------
@dataclass
class SessionState:
    session_id: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    log_path: str = ""

@dataclass
class EngineState:
    loaded: bool = False
    model_path: Optional[str] = None
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    enforce_eager: bool = DEFAULT_ENFORCE_EAGER
    processor: Optional[Any] = None
    llm: Optional[LLM] = None

engine = EngineState()
sessions: Dict[str, SessionState] = {}
boot_time = time.time()

def require_engine():
    if not engine.loaded or engine.llm is None or engine.processor is None:
        raise HTTPException(status_code=400, detail="Engine not started. Call /start first.")

def new_session_id() -> str:
    # 简单可读的 session id
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")

def get_single_log_path() -> str:
    ensure_log_dir()
    return os.path.join(LOG_DIR, "single.jsonl")

def get_contextual_log_path(session_id: str) -> str:
    ensure_log_dir()
    return os.path.join(LOG_DIR, f"contextual_{session_id}.jsonl")

# -------- api models --------
class StartRequest(BaseModel):
    model_path: Optional[str] = None
    max_model_len: Optional[int] = None
    enforce_eager: Optional[bool] = None

class StartResponse(BaseModel):
    ok: bool
    model_path: str
    max_model_len: int
    enforce_eager: bool
    load_time_s: float
    # cuda_mem: Dict[str, Any]
    cuda_mem: str

class StopResponse(BaseModel):
    ok: bool
    # cuda_mem: Dict[str, Any]
    cuda_mem: str

class StatusResponse(BaseModel):
    ok: bool
    uptime_s: float
    loaded: bool
    model_path: Optional[str]
    max_model_len: int
    enforce_eager: bool
    sessions: int
    # cuda_mem: Dict[str, Any]
    cuda_mem: str

class SingleRequest(BaseModel):
    text: str = DEFAULT_PROMPT
    image: Optional[str] = None
    max_tokens: int = 256
    temperature: float = 0.0
    return_perf: bool = False

class SingleResponse(BaseModel):
    ok: bool
    text: str
    prompt_tokens: int
    generated_tokens: Optional[int]
    perf: Optional[Dict[str, Any]] = None

class SessionNewResponse(BaseModel):
    ok: bool
    session_id: str
    log_path: str

class SessionClearRequest(BaseModel):
    session_id: str

class ChatRequest(BaseModel):
    session_id: str
    text: str
    image: Optional[str] = None
    max_tokens: int = 256
    temperature: float = 0.0
    return_perf: bool = False

class ChatResponse(BaseModel):
    ok: bool
    text: str
    prompt_tokens: int
    generated_tokens: Optional[int]
    perf: Optional[Dict[str, Any]] = None

class BatchItem(BaseModel):
    id: Optional[str] = None
    text: str = DEFAULT_PROMPT
    image: Optional[str] = None

class SingleBatchRequest(BaseModel):
    items: List[BatchItem]
    max_tokens: int = 512
    temperature: float = 0.0
    return_perf: bool = False

class SingleBatchResult(BaseModel):
    id: Optional[str] = None
    image: Optional[str] = None
    text: str
    output_text: str
    prompt_tokens: int
    generated_tokens: Optional[int]
    perf: Optional[Dict[str, Any]] = None

class SingleBatchResponse(BaseModel):
    ok: bool
    results: List[SingleBatchResult]
    perf: Optional[Dict[str, Any]] = None

# -------- fastapi --------
app = FastAPI(title="Qwen3-VL vLLM Server (stateful)")

@app.get("/status", response_model=StatusResponse)
def status():
    return StatusResponse(
        ok=True,
        uptime_s=time.time() - boot_time,
        loaded=engine.loaded,
        model_path=engine.model_path,
        max_model_len=engine.max_model_len,
        enforce_eager=engine.enforce_eager,
        sessions=len(sessions),
        cuda_mem=format_cuda_mem(cuda_mem_snapshot()),
    )

@app.post("/start", response_model=StartResponse)
def start(req: StartRequest):
    if engine.loaded:
        mem = cuda_mem_snapshot()
        mem=format_cuda_mem(mem) 
        return StartResponse(
            ok=True,
            model_path=engine.model_path or "",
            max_model_len=engine.max_model_len,
            enforce_eager=engine.enforce_eager,
            load_time_s=0.0,
            cuda_mem=mem,
        )

    model_path = os.path.expanduser(req.model_path or DEFAULT_MODEL_PATH)
    if not os.path.isdir(model_path):
        raise HTTPException(status_code=400, detail=f"model_path not found: {model_path}")

    engine.max_model_len = int(req.max_model_len or DEFAULT_MAX_MODEL_LEN)
    engine.enforce_eager = bool(req.enforce_eager) if req.enforce_eager is not None else DEFAULT_ENFORCE_EAGER

    gpu_memory_utilization = DEFAULT_GPU_MEMORY_UTILIZATION
    mem = cuda_mem_snapshot()
    if mem.get("cuda") and mem.get("total"):
        free_ratio = mem["free"] / mem["total"]
        if gpu_memory_utilization > free_ratio:
            gpu_memory_utilization = max(0.1, free_ratio * 0.98)

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_path)
    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        mm_encoder_tp_mode="data",
        tensor_parallel_size=1,
        max_model_len=engine.max_model_len,
        dtype=torch.bfloat16,
        seed=0,
        disable_log_stats=True,
        enforce_eager=engine.enforce_eager,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    t1 = time.perf_counter()

    engine.processor = processor
    engine.llm = llm
    engine.model_path = model_path
    engine.loaded = True

    return StartResponse(
        ok=True,
        model_path=model_path,
        max_model_len=engine.max_model_len,
        enforce_eager=engine.enforce_eager,
        load_time_s=t1 - t0,
        cuda_mem=format_cuda_mem(cuda_mem_snapshot()),
    )

@app.post("/stop", response_model=StopResponse)
def stop():
    # 卸载模型 & 清理 session（你也可以选择保留 session，视需求）
    engine.llm = None
    engine.processor = None
    engine.model_path = None
    engine.loaded = False
    sessions.clear()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    return StopResponse(ok=True, cuda_mem=format_cuda_mem(cuda_mem_snapshot()))

@app.post("/single", response_model=SingleResponse)
def single(req: SingleRequest):
    require_engine()

    msgs = [build_user_message(req.text, req.image)]
    vllm_in = prepare_vllm_input(msgs, engine.processor)

    sp = SamplingParams(temperature=req.temperature, top_k=-1, max_tokens=req.max_tokens, stop_token_ids=[])

    mem0 = format_cuda_mem(cuda_mem_snapshot())
    t0 = time.perf_counter()
    out = engine.llm.generate([vllm_in], sampling_params=sp)[0]
    t1 = time.perf_counter()
    mem1 = format_cuda_mem(cuda_mem_snapshot())
    text = out.outputs[0].text if out.outputs else ""
    prompt_tokens = len(getattr(out, "prompt_token_ids", []) or [])
    gen_tokens = len(getattr(out.outputs[0], "token_ids", []) or []) if out.outputs else None

    perf = None
    if req.return_perf:
        dt = t1 - t0
        perf = {
            "time_generate_s": dt,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": gen_tokens,
            "speed_toks_s": (gen_tokens / dt) if (gen_tokens is not None and dt > 0) else None,
            "cuda_mem_before": mem0,
            "cuda_mem_after": mem1,
        }

    # server-side log
    log_event(get_single_log_path(), {
        "time": now_str(),
        "type": "single",
        "model_path": engine.model_path,
        "image": req.image,
        "user": req.text,
        "assistant": text,
        "perf": perf,
    })

    return SingleResponse(ok=True, text=text, prompt_tokens=prompt_tokens, generated_tokens=gen_tokens, perf=perf)

@app.post("/single_batch", response_model=SingleBatchResponse)
def single_batch(req: SingleBatchRequest):
    require_engine()

    vllm_inputs = []
    metas = []
    for it in req.items:
        msgs = [build_user_message(it.text, it.image)]
        vllm_inputs.append(prepare_vllm_input(msgs, engine.processor))
        metas.append(it)

    sp = SamplingParams(temperature=req.temperature, top_k=-1, max_tokens=req.max_tokens, stop_token_ids=[])

    mem0 = format_cuda_mem(cuda_mem_snapshot())
    t0 = time.perf_counter()
    outs = engine.llm.generate(vllm_inputs, sampling_params=sp)
    t1 = time.perf_counter()
    mem1 = format_cuda_mem(cuda_mem_snapshot())
    results: List[SingleBatchResult] = []
    for it, out in zip(metas, outs):
        text = out.outputs[0].text if out.outputs else ""
        prompt_tokens = len(getattr(out, "prompt_token_ids", []) or [])
        gen_tokens = len(getattr(out.outputs[0], "token_ids", []) or []) if out.outputs else None

        per_item_perf = None
        if req.return_perf:
            per_item_perf = {"prompt_tokens": prompt_tokens, "generated_tokens": gen_tokens}

        results.append(SingleBatchResult(
            id=it.id, image=it.image, text=it.text,
            output_text=text, prompt_tokens=prompt_tokens, generated_tokens=gen_tokens,
            # perf=per_item_perf
        ))

        # log each item
        log_event(get_single_log_path(), {
            "time": now_str(),
            "type": "single",
            "batch": True,
            "id": it.id,
            "model_path": engine.model_path,
            "image": it.image,
            "user": it.text,
            "assistant": text,
        })

    perf = None
    if req.return_perf:
        dt = t1 - t0
        total_gen = sum([r.generated_tokens or 0 for r in results])
        perf = {
            "time_generate_s": f"{dt:.2f}",
            "total_items": len(results),
            "total_generated_tokens": total_gen,
            "speed_toks_s": f"{(total_gen / dt):.2f} ",
            "cuda_mem_before": mem0,
            "cuda_mem_after": mem1,
        }

    return SingleBatchResponse(ok=True, results=results, perf=perf)

@app.post("/session/new", response_model=SessionNewResponse)
def session_new():
    require_engine()
    sid = new_session_id()
    log_path = get_contextual_log_path(sid)
    sessions[sid] = SessionState(session_id=sid, messages=[], log_path=log_path)
    log_event(log_path, {"time": now_str(), "type": "session_new", "session_id": sid})
    return SessionNewResponse(ok=True, session_id=sid, log_path=log_path)

@app.post("/session/clear")
def session_clear(req: SessionClearRequest):
    require_engine()
    s = sessions.get(req.session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found")
    s.messages = []
    log_event(s.log_path, {"time": now_str(), "type": "session_clear", "session_id": req.session_id})
    return {"ok": True}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    require_engine()
    s = sessions.get(req.session_id)
    if not s:
        raise HTTPException(status_code=404, detail="session not found, call /session/new")

    # append user
    user_msg = build_user_message(req.text, req.image)
    messages = s.messages + [user_msg]

    vllm_in = prepare_vllm_input(messages, engine.processor)
    sp = SamplingParams(temperature=req.temperature, top_k=-1, max_tokens=req.max_tokens, stop_token_ids=[])

    mem0 = format_cuda_mem(cuda_mem_snapshot())
    t0 = time.perf_counter()
    out = engine.llm.generate([vllm_in], sampling_params=sp)[0]
    t1 = time.perf_counter()
    mem1 = format_cuda_mem(cuda_mem_snapshot())
    text = out.outputs[0].text if out.outputs else ""
    prompt_tokens = len(getattr(out, "prompt_token_ids", []) or [])
    gen_tokens = len(getattr(out.outputs[0], "token_ids", []) or []) if out.outputs else None

    # update session history
    s.messages = messages + [build_assistant_message(text)]

    perf = None
    if req.return_perf:
        dt = t1 - t0
        perf = {
            "time_generate_s": dt,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": gen_tokens,
            "speed_toks_s": (gen_tokens / dt) if (gen_tokens is not None and dt > 0) else None,
            "cuda_mem_before": mem0,
            "cuda_mem_after": mem1,
        }

    # log
    log_event(s.log_path, {
        "time": now_str(),
        "type": "chat",
        "session_id": req.session_id,
        "model_path": engine.model_path,
        "image": req.image,
        "user": req.text,
        "assistant": text,
        "perf": perf,
    })

    return ChatResponse(ok=True, text=text, prompt_tokens=prompt_tokens, generated_tokens=gen_tokens, perf=perf)
