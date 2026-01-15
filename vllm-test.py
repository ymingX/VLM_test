# vllm-test-fast.py
# -*- coding: utf-8 -*-

import os
# 必须放在 import vllm 前
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
# 可选：减少 tokenizers 并行导致的噪声/线程争抢
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import torch
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from vllm import LLM, SamplingParams


FAST_STARTUP = True  # True: 更快启动；False: 更强吞吐（冷启动慢）


def prepare_inputs_for_vllm(messages, processor):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True
    )

    mm_data = {}
    if image_inputs is not None:
        mm_data["image"] = image_inputs
    if video_inputs is not None:
        mm_data["video"] = video_inputs

    return {
        "prompt": text,
        "multi_modal_data": mm_data,
        "mm_processor_kwargs": video_kwargs,
    }


def main():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "images/img3.jpg"},
                {"type": "text", "text": "Locate and recognize car license. Response in bbox and recognized license text"},
            ],
        }
    ]

    checkpoint_path = "./models/Qwen/Qwen3-VL-4B-Instruct"
    processor = AutoProcessor.from_pretrained(checkpoint_path)
    inputs = [prepare_inputs_for_vllm(messages, processor)]

    # 关键：别用 32768 起步，先用 8192/4096
    max_model_len = 2048

    llm_kwargs = dict(
        model=checkpoint_path,
        mm_encoder_tp_mode="data",
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        dtype=torch.bfloat16,
        seed=0,
        disable_log_stats=True,
    )

    if FAST_STARTUP:
        # 让启动更快：跳过 torch.compile / cudagraph 的大量 warmup
        llm_kwargs.update(dict(
            enforce_eager=True,
        ))

    llm = LLM(**llm_kwargs)

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=512,
        top_k=-1,
        stop_token_ids=[],
    )

    outputs = llm.generate(inputs, sampling_params=sampling_params)
    print(outputs[0].outputs[0].text)

    # 尽量优雅退出，减少 NCCL / core died 报错
    try:
        del llm
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
