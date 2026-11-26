# 05_评测.py
# 作用：三个模型版本（基座 / SFT / GRPO）在两套评测上出对比数字
#   主指标：CAIL 官方测试集 500 条罪名预测准确率（数据干净，报告主打）
#   辅助指标：DISC-Law-Eval 客观选择题准确率（与训练数据同源，报告中注明"仅供参考"）
# 预期耗时：30~60 分钟
# 成功标志：outputs/评测结果.csv 生成，共 3 行 × 2 列准确率
import os
import re
import json
import csv

import torch
from unsloth import FastLanguageModel

# ================= 配置 =================
MODELS = [
    ("基座模型", "models/llama3.2-3b-instruct"),
    ("SFT后",   "outputs/sft_merged"),
    ("GRPO后",  "outputs/grpo_merged"),
]
CAIL_EVAL = "data/eval_cail500.jsonl"
MCQ_EVAL = "data/eval_mcq.jsonl"
MCQ_MAX = 800                     # 选择题是辅助指标，取子集提速（全量 2563 太慢）
OUT_CSV = "outputs/评测结果.csv"
DETAIL_DIR = "outputs/eval_details"   # 每题的回答留档，做对比展示用
# =======================================


def normalize_charge(s):
    s = re.sub(r"[\s，。、；：:【】（）()《》<>\"'“”‘’]", "", str(s))
    return s[:-1] if s.endswith("罪") else s


def extract_charge(text):
    m = re.findall(r"【罪名[：:]\s*(.+?)\s*】", text)
    if m:
        return m[-1]
    return None


def extract_mcq_answer(text):
    """提取选择题答案字母，如 'ABD'。"""
    m = re.findall(r"答案[是为：:]\s*([A-D]{1,4})", text)
    if m:
        return "".join(sorted(set(m[-1])))
    m = re.findall(r"\b([A-D]{1,4})\b", text.strip()[:50])
    return "".join(sorted(set(m[0]))) if m else ""


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=512):
    # 关键：用 Llama 对话模板渲染（SFT 训练用的格式）；裸文本会让模型退化成文书续写
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    # 不用纯贪心：3B LoRA 模型贪心解码极易陷入重复循环、不输出【罪名：X】导致误判
    out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                         do_sample=True, temperature=0.6, top_p=0.9,
                         repetition_penalty=1.1)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def eval_one(name, path, cail_rows, mcq_rows):
    print(f"\n========== 评测：{name} ==========")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=path, max_seq_length=2048, load_in_4bit=True)
    FastLanguageModel.for_inference(model)

    # --- 主指标：CAIL 罪名预测 ---
    hit, details = 0, []
    for i, r in enumerate(cail_rows):
        text = generate(model, tokenizer, r["prompt"])
        pred = extract_charge(text)
        ok = pred is not None and normalize_charge(pred) == normalize_charge(r["accusation"])
        hit += ok
        if i < 20:  # 每版留 20 条样例做报告展示
            details.append({"gold": r["accusation"], "pred": pred, "ok": ok, "text": text[:500]})
        if (i + 1) % 100 == 0:
            print(f"  CAIL 进度 {i+1}/{len(cail_rows)}，当前准确率 {hit/(i+1):.1%}")
    cail_acc = hit / len(cail_rows)

    # --- 辅助指标：客观选择题 ---
    mcq_hit = 0
    for r in mcq_rows:
        prompt = ("你是一名法律AI助手。请回答以下法律选择题，"
                  "最后一行以“答案是：X”给出选项字母。\n\n" + r["question"])
        text = generate(model, tokenizer, prompt, max_new_tokens=128)
        mcq_hit += extract_mcq_answer(text) == "".join(sorted(r["answer"]))
    mcq_acc = mcq_hit / len(mcq_rows) if mcq_rows else float("nan")

    os.makedirs(DETAIL_DIR, exist_ok=True)
    with open(f"{DETAIL_DIR}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)

    del model
    torch.cuda.empty_cache()
    print(f"[{name}] CAIL罪名准确率: {cail_acc:.2%} | 选择题准确率: {mcq_acc:.2%}")
    return {"模型": name, "CAIL罪名预测准确率": f"{cail_acc:.2%}", "客观选择题准确率": f"{mcq_acc:.2%}"}


def main():
    cail_rows = [json.loads(l) for l in open(CAIL_EVAL, encoding="utf-8")]
    mcq_rows = [json.loads(l) for l in open(MCQ_EVAL, encoding="utf-8")][:MCQ_MAX] if os.path.exists(MCQ_EVAL) else []
    print(f"主指标 {len(cail_rows)} 条 | 辅助指标 {len(mcq_rows)} 条")

    results = [eval_one(n, p, cail_rows, mcq_rows) for n, p in MODELS]

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)

    print("\n===== 最终对比 =====")
    for r in results:
        print(r)
    print(f"\n已保存 {OUT_CSV}；对比样例在 {DETAIL_DIR}/")
    print("下一步：export MS_TOKEN=你的令牌 && python 06_导出与上传.py")


if __name__ == "__main__":
    main()
