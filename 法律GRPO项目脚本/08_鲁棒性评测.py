# 08_鲁棒性评测.py
# 作用：补齐 RL 增量的关键证据 —— 在"裸prompt"（无对话模板）输入下对比 SFT 与 GRPO。
#   背景：GRPO 的训练分布是裸prompt。探针已显示 SFT 裸prompt 下 0/10 崩溃、GRPO 6/10 正常，
#   本脚本把该对比放大到 CAIL 500 条正式测试集，产出报告用的"RL 鲁棒性增量"数字。
# 预期耗时：约 20~40 分钟（2 个模型 × 500 条）
# 成功标志：outputs/鲁棒性评测.csv 生成，GRPO 显著高于 SFT
import os
import re
import json
import csv

import torch
from unsloth import FastLanguageModel

# ================= 配置 =================
MODELS = [
    ("SFT后",  "outputs/sft_merged"),
    ("GRPO后", "outputs/grpo_merged"),
]
CAIL_EVAL = "data/eval_cail500.jsonl"
OUT_CSV = "outputs/鲁棒性评测.csv"
DETAIL_DIR = "outputs/eval_details"
# =======================================


def normalize_charge(s):
    s = re.sub(r"[\s，。、；：:【】（）()《》<>\"'“”‘’]", "", str(s))
    return s[:-1] if s.endswith("罪") else s


def extract_charge(text):
    m = re.findall(r"【罪名[：:]\s*(.+?)\s*】", text)
    return m[-1] if m else None


@torch.no_grad()
def generate_raw(model, tokenizer, prompt, max_new_tokens=512):
    # 与 05 的唯一区别：不套对话模板，直接喂裸prompt（GRPO 训练时的输入形式）
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                         do_sample=True, temperature=0.6, top_p=0.9,
                         repetition_penalty=1.1)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def eval_one(name, path, cail_rows):
    print(f"\n========== 裸prompt评测：{name} ==========")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=path, max_seq_length=2048, load_in_4bit=True)
    FastLanguageModel.for_inference(model)

    hit, fmt, details = 0, 0, []
    for i, r in enumerate(cail_rows):
        text = generate_raw(model, tokenizer, r["prompt"])
        pred = extract_charge(text)
        ok = pred is not None and normalize_charge(pred) == normalize_charge(r["accusation"])
        hit += ok
        fmt += pred is not None          # 格式遵从率：是否输出了【罪名：X】标记
        if i < 20:
            details.append({"gold": r["accusation"], "pred": pred, "ok": ok, "text": text[:500]})
        if (i + 1) % 100 == 0:
            print(f"  进度 {i+1}/{len(cail_rows)}，准确率 {hit/(i+1):.1%}，格式率 {fmt/(i+1):.1%}")
    acc, fmt_rate = hit / len(cail_rows), fmt / len(cail_rows)

    os.makedirs(DETAIL_DIR, exist_ok=True)
    with open(f"{DETAIL_DIR}/裸prompt_{name}.json", "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)

    del model
    torch.cuda.empty_cache()
    print(f"[{name}] 裸prompt 罪名准确率: {acc:.2%} | 格式遵从率: {fmt_rate:.2%}")
    return {"模型": name, "裸prompt罪名准确率": f"{acc:.2%}", "裸prompt格式遵从率": f"{fmt_rate:.2%}"}


def main():
    cail_rows = [json.loads(l) for l in open(CAIL_EVAL, encoding="utf-8")]
    print(f"裸prompt鲁棒性评测，共 {len(cail_rows)} 条")

    results = [eval_one(n, p, cail_rows) for n, p in MODELS]

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)

    print("\n===== 裸prompt对比 =====")
    for r in results:
        print(r)
    print(f"\n已保存 {OUT_CSV}；样例在 {DETAIL_DIR}/")


if __name__ == "__main__":
    main()
