# 03_SFT训练.py
# 作用：在 Llama-3.2-3B-Instruct 上做 LoRA SFT（领域语言 + 输出格式）
# 冒烟测试：SMOKE=1 python 03_SFT训练.py （50 条数据、10 步，约 5~10 分钟）
# 正式训练：python 03_SFT训练.py （约 1~1.5 小时）
# 断点续训：RESUME=1 python 03_SFT训练.py
# 成功标志：outputs/sft_merged/ 目录生成
import os
import json
import csv

SMOKE = os.environ.get("SMOKE") == "1"
RESUME = os.environ.get("RESUME") == "1"

# ================= 定稿参数（勿随意改动）=================
BASE_MODEL = "models/llama3.2-3b-instruct"
DATA_PATH = "data/sft_all.jsonl"
OUTPUT_DIR = "outputs/sft"
MAX_SEQ_LENGTH = 2048
LORA_R, LORA_ALPHA = 16, 16
BATCH_SIZE, GRAD_ACCUM = 4, 4          # 等效 batch 16
LR = 2e-4
EPOCHS = 1
SAVE_STEPS, SAVE_LIMIT = 200, 3
SEED = 42
# =========================================================

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer
from transformers import TrainerCallback


class CSVLogger(TrainerCallback):
    """所有指标无条件落盘 logs/sft_log.csv，断线不丢。"""
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        row = {"step": state.global_step, **logs}
        exists = os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if not exists:
                w.writeheader()
            w.writerow(row)


def main():
    ds = load_dataset("json", data_files=DATA_PATH, split="train")
    if SMOKE:
        ds = ds.select(range(50))
        print("[冒烟模式] 50 条数据 × 10 步")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    # 用 Llama-3 对话模板把 input/output 渲染成训练文本
    def to_text(row):
        messages = [
            {"role": "user", "content": row["input"]},
            {"role": "assistant", "content": row["output"]},
        ]
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    ds = ds.map(to_text, remove_columns=ds.column_names)

    args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        num_train_epochs=EPOCHS,
        max_steps=10 if SMOKE else -1,
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=5 if SMOKE else 10,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_LIMIT,
        seed=SEED,
        report_to=["swanlab"] if os.environ.get("SWANLAB_API_KEY") else [],
        run_name="legal-sft",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=args,
        callbacks=[CSVLogger("logs/sft_log.csv")],
    )
    trainer.train(resume_from_checkpoint=RESUME or None)

    # 保存 LoRA 适配器（双保险）+ 合并后的完整模型（供 GRPO 阶段加载）
    model.save_pretrained("outputs/sft_lora")
    tokenizer.save_pretrained("outputs/sft_lora")
    model.save_pretrained_merged("outputs/sft_merged", tokenizer, save_method="merged_16bit")
    print("\n[完成] LoRA 存档: outputs/sft_lora/ | 合并模型: outputs/sft_merged/")
    if SMOKE:
        print("[冒烟模式] 若上面 loss 正常下降且无报错，即可正式训练：python 03_SFT训练.py")
    else:
        print("【重要】现在立即把 outputs/sft_lora 下载回本地或推送到魔搭，再进入 GRPO 阶段！")
        print("下一步：SMOKE=1 python 04_GRPO训练.py  （冒烟测试）")


if __name__ == "__main__":
    main()
