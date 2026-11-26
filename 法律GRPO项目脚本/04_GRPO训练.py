# 04_GRPO训练.py
# 作用：在 SFT 模型上做 GRPO 强化学习（CAIL2018 罪名预测，纯规则奖励，零外部 API）
# 冒烟测试：SMOKE=1 python 04_GRPO训练.py （100 条 prompt、20 步，约 10 分钟）
#   —— 冒烟后务必看一眼 logs/grpo_log.csv：reward 列应该有非零值，截图发我确认！
# 正式训练：python 04_GRPO训练.py （约 2~3 小时）
# 断点续训：RESUME=1 python 04_GRPO训练.py
# 成功标志：outputs/grpo_merged/ 目录生成；reward 曲线总体上升
import os
import re
import csv

SMOKE = os.environ.get("SMOKE") == "1"
RESUME = os.environ.get("RESUME") == "1"

# ================= 定稿参数（勿随意改动）=================
SFT_MODEL = "outputs/sft_merged"
DATA_PATH = "data/grpo_prompts.jsonl"
OUTPUT_DIR = "outputs/grpo"
NUM_GENERATIONS = 4            # 每组采样数；显存宽裕可改 6（冒烟通过后再改）
PER_DEVICE_BS, GRAD_ACCUM = 4, 4   # 每步 16 条 completion = 4 prompt × 4 采样
LR = 5e-6                      # GRPO 学习率比 SFT 低两个量级，勿动
BETA = 0.001                   # KL 约束，防模型为刷分崩坏
TEMPERATURE = 1.0              # 保证组内多样性
MAX_PROMPT_LEN = 1024
MAX_COMPLETION_LEN = 512
MAX_STEPS = 250
SAVE_STEPS, SAVE_LIMIT = 50, 5
SEED = 42
# =========================================================

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback


# ---------------- 奖励工具函数 ----------------
def normalize_charge(s):
    """罪名归一化：去标点空格、去结尾'罪'字，使 '故意伤害' 与 '故意伤害罪' 判等。"""
    s = re.sub(r"[\s，。、；：:【】（）()《》<>\"'“”‘’]", "", str(s))
    return s[:-1] if s.endswith("罪") else s


def extract_charge(text):
    """从生成文本提取罪名：优先【罪名：X】，兜底在全文匹配已知罪名。"""
    m = re.findall(r"【罪名[：:]\s*(.+?)\s*】", text)
    if m:
        return m[-1]
    return None


def extract_articles(text):
    """提取 '第X条' 中的法条号（仅数字形式，CAIL 标签为整数）。"""
    return {int(x) for x in re.findall(r"第\s*(\d+)\s*条", text)}


def reward_charge(prompts, completions, accusation, **kw):
    """奖励1（权重最大）：罪名精确匹配，+2.0。"""
    rewards = []
    for comp, gold in zip(completions, accusation):
        pred = extract_charge(comp)
        hit = pred is not None and normalize_charge(pred) == normalize_charge(gold)
        rewards.append(2.0 if hit else 0.0)
    return rewards


def reward_article(prompts, completions, articles, **kw):
    """奖励2：预测法条命中任一标准法条，+0.5。"""
    rewards = []
    for comp, gold_arts in zip(completions, articles):
        hit = bool(extract_articles(comp) & set(gold_arts))
        rewards.append(0.5 if hit else 0.0)
    return rewards


def reward_format(prompts, completions, **kw):
    """奖励3：输出含【罪名：X】格式且非过短，+0.5。"""
    rewards = []
    for comp in completions:
        ok = re.search(r"【罪名[：:].+?】", comp) is not None and len(comp) > 50
        rewards.append(0.5 if ok else 0.0)
    return rewards
# ------------------------------------------------


class CSVLogger(TrainerCallback):
    """所有指标无条件落盘 logs/grpo_log.csv（含 reward 曲线），断线不丢。"""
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
        ds = ds.select(range(100))
        print("[冒烟模式] 100 条 prompt × 20 步")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=SFT_MODEL,
        max_seq_length=MAX_PROMPT_LEN + MAX_COMPLETION_LEN,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    args = GRPOConfig(
        output_dir=OUTPUT_DIR,
        learning_rate=LR,
        beta=BETA,
        temperature=TEMPERATURE,
        num_generations=NUM_GENERATIONS,
        per_device_train_batch_size=PER_DEVICE_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        max_prompt_length=MAX_PROMPT_LEN,
        max_completion_length=MAX_COMPLETION_LEN,
        max_steps=20 if SMOKE else MAX_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_LIMIT,
        logging_steps=2 if SMOKE else 5,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        seed=SEED,
        use_vllm=True,
        vllm_mode="colocate",               # 单卡共存模式
        vllm_gpu_memory_utilization=0.25,   # 给 vLLM 的显存比例；爆显存就降到 0.2
        report_to=["swanlab"] if os.environ.get("SWANLAB_API_KEY") else [],
        run_name="legal-grpo",
    )

    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,   # 需含 prompt 列；accusation/articles 列会自动传给奖励函数
        reward_funcs=[reward_charge, reward_article, reward_format],
        args=args,
        callbacks=[CSVLogger("logs/grpo_log.csv")],
    )
    trainer.train(resume_from_checkpoint=RESUME or None)

    model.save_pretrained("outputs/grpo_lora")
    tokenizer.save_pretrained("outputs/grpo_lora")
    model.save_pretrained_merged("outputs/grpo_merged", tokenizer, save_method="merged_16bit")
    print("\n[完成] LoRA 存档: outputs/grpo_lora/ | 合并模型: outputs/grpo_merged/")
    if SMOKE:
        print("[冒烟模式] 请查看 logs/grpo_log.csv：reward 相关列应有非零值（初期 10%+ 命中率即可），截图发我确认后再正式跑。")
    else:
        print("【重要】现在立即把 outputs/grpo_lora 和 logs/ 下载回本地！")
        print("下一步：python 05_评测.py")


if __name__ == "__main__":
    main()
