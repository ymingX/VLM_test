from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor
import torch

# 加载模型（使用本地路径）
model = Qwen3VLForConditionalGeneration.from_pretrained(
    "./Models/Qwen3-VL-4B-Instruct", 
    torch_dtype=torch.bfloat16,  # 使用bfloat16节省显存
    device_map="auto"
)

# 加载processor（使用相同的本地路径）✅ 修复点1
processor = AutoProcessor.from_pretrained("./Models/Qwen3-VL-4B-Instruct")

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "./images/frame_000000.jpg",
            },
            {
                "type": "text", 
                # "text": "Describe this image."
                "text": "描述这张图片."
            },
        ],
    }
]

# 准备输入
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)

# ✅ 修复点2：将输入数据移到GPU
inputs = inputs.to(model.device)

# 推理生成
generated_ids = model.generate(**inputs, max_new_tokens=128)
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, 
    skip_special_tokens=True, 
    clean_up_tokenization_spaces=False
)
print(output_text)
