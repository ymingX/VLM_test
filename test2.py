from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor
import torch
import time

def load_model(model_path):
    """加载模型和processor"""
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    return model, processor

def inference_image(model, processor, image_path, prompt):
    """图片推理函数"""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    
    # ========== 步骤1: 准备输入 ==========
    t1 = time.perf_counter()
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    t2 = time.perf_counter()
    print(f"⏱️  预处理时间: {(t2-t1)*1000:.2f} ms")
    
    # ========== 步骤2: 移到GPU ==========
    t3 = time.perf_counter()
    inputs = inputs.to(model.device)
    torch.cuda.synchronize()
    t4 = time.perf_counter()
    print(f"⏱️  数据转移时间: {(t4-t3)*1000:.2f} ms")
    
    input_tokens = inputs.input_ids.shape[1]
    print(f"📊 输入token数: {input_tokens}")
    
    # ========== 步骤3: 模型推理 ==========
    t5 = time.perf_counter()
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
    torch.cuda.synchronize()
    t6 = time.perf_counter()
    inference_time = (t6-t5)*1000
    print(f"⏱️  推理时间: {inference_time:.2f} ms")
    
    # ========== 步骤4: 解码输出 ==========
    t7 = time.perf_counter()
    generated_ids_trimmed = [
        out_ids[len(in_ids):] 
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )
    t8 = time.perf_counter()
    print(f"⏱️  解码时间: {(t8-t7)*1000:.2f} ms")
    
    # ========== 性能统计 ==========
    output_tokens = len(generated_ids_trimmed[0])
    total_time = (t8-t1)*1000
    
    print(f"\n{'='*50}")
    print(f"📈 性能统计")
    print(f"{'='*50}")
    print(f"📤 输出token数: {output_tokens}")
    print(f"⏱️  总耗时: {total_time:.2f} ms")
    print(f"⚡ 生成速度: {output_tokens/(inference_time/1000):.2f} tokens/s")
    print(f"⏰ 每token时间: {inference_time/output_tokens:.2f} ms/token")
    print(f"💾 显存占用: {torch.cuda.max_memory_allocated(0)/1024**3:.2f} GB")
    print(f"{'='*50}\n")
    
    return output_text[0]

# 主程序
if __name__ == "__main__":
    import sys
    # 加载模型
    # model_path = "./Models/Qwen3-VL-4B-Instruct"
    # model_path = "./Models/Qwen3-VL-2B-Instruct-FP8"
    model_path = "./Models/cpatonn-mirror/Qwen3-VL-4B-Instruct-AWQ-4bit"
    print("Loading model...")
    model, processor = load_model(model_path)
    print(f"✅ Model loaded on device: {model.device}\n")
    
    # 推理
    # image_path = "./images/frame_000000.jpg"
    # prompt = "描述这张图片"
        # 检查参数
    if len(sys.argv) != 3:
        print("用法: python test.py [image_path] [prompt]")
        print("示例: python test.py ./images/frame_000000.jpg \"Describe this image in detail.\"")
        sys.exit(1)
    image_path = sys.argv[1]
    prompt = sys.argv[2]

    
    print("🚀 Generating response...\n")
    result = inference_image(model, processor, image_path, prompt)
    print(f"📝 结果:\n{result}")

