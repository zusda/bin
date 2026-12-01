# quantize_w4a16_for_vllm.py
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier

MODEL_PATH = r"F:\code\python\DPO\Qwen3.5-4B"
OUTPUT_PATH = r"F:\code\python\DPO\Qwen3.5-4B-W4A16-GPTQ_2"


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("Loading model and tokenizer...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    # GPTQ W4A16 配方：权重 4bit，激活 16bit，group_size=128
    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head"],  # 通常不量化输出头
    )

    print("Quantizing...")
    oneshot(
        model=model,
        dataset="perfectblend",          # llm-compressor 内置校准集
        splits="train[:512]",
        recipe=recipe,
        max_seq_length=2048,
        num_calibration_samples=512,
    )

    print(f"Saving to {OUTPUT_PATH}...")
    model.save_pretrained(OUTPUT_PATH, save_compressed=True)
    tokenizer.save_pretrained(OUTPUT_PATH)

    print("Done.")
    print("Load in vLLM with:")
    print(f'  vllm serve "{OUTPUT_PATH}" --quantization compressed-tensors')


if __name__ == "__main__":
    main()
