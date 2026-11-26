# 02_数据清洗.py
# 作用：产出四份训练/评测数据（全部 JSONL，UTF-8）
#   data/sft_all.jsonl        —— SFT 训练集（DISC 子集 + CAIL 格式锚定样本，共约 7000~9000 条）
#   data/grpo_prompts.jsonl   —— GRPO 训练用 prompt 集（3000 条，含 prompt/accusation/articles 三列）
#   data/eval_cail500.jsonl   —— CAIL 官方测试集抽 500 条（主指标，训练绝不见）
#   data/eval_mcq.jsonl       —— DISC-Law-Eval 客观选择题（辅助指标）
# 预期耗时：2~5 分钟
# 重要：运行后请把打印的【DISC 前缀分布】截图发我确认子集选择是否正确！
import json
import os
import random
import glob
import csv
from collections import Counter

random.seed(42)
os.makedirs("data", exist_ok=True)

# ============ 可调配置 ============
TOP_N_ACCUSATION = 25        # 高频罪名保留数量
MAX_FACT_CHARS = 512         # 案件事实最大字符数
GRPO_PROMPT_N = 3000         # GRPO prompt 池大小
EVAL_N = 500                 # CAIL 预留测试集大小
SFT_CAIL_FORMAT_N = 2000     # 用 CAIL 造的"格式锚定"SFT 样本数（与 GRPO prompt 池不重叠）
SFT_TOTAL_CAP = 9000         # SFT 总量上限
# DISC 子集选择：优先包含这些前缀关键词；若命中文太少会自动用问答数据补足
INCLUDE_KEYWORDS = ["judgment", "judicial", "exam", "kaoshi", "判决", "司法"]
FALLBACK_PREFIX = "legal_question_answering"
# =================================

# GRPO / 评测共用的 prompt 模板（数据期就渲染好，训练脚本不再拼接）
PROMPT_TEMPLATE = (
    "你是一名法律AI助手。请阅读以下案件事实，逐步分析，并以指定格式给出结论。\n"
    "要求：\n"
    "1. 简要分析行为性质与构成要件；\n"
    "2. 最后一行以【罪名：XXX】给出预测罪名（只写一个最主要的罪名）；\n"
    "3. 以【相关法条：第X条】给出依据法条。\n\n"
    "案件事实：{fact}"
)


def load_json_or_jsonl(path):
    """兼容 JSON 数组文件和 JSONL 文件。"""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


def normalize_cail_row(row):
    """把两种来源（OSS原始嵌套格式 / HF扁平格式）统一成 {fact, accusation, articles}。"""
    meta = row.get("meta") or row
    fact = row.get("fact", "")
    acc = meta.get("accusation") or []
    arts = meta.get("relevant_articles") or []
    if isinstance(acc, str):
        acc = [acc]
    if isinstance(arts, (int, str)):
        arts = [arts]
    return {"fact": fact, "accusation": [str(a) for a in acc], "articles": [int(a) for a in arts]}


def load_cail():
    """加载 CAIL2018-Small（exercise_contest 划分），返回 {'train': [...], 'test': [...]}。"""
    # 路径一：OSS 下载的原始文件
    if os.path.isdir("data/cail2018"):
        files = glob.glob("data/cail2018/**/*.json*", recursive=True)
        train_rows, test_rows = [], []
        for p in files:
            name = os.path.basename(p).lower()
            rows = load_json_or_jsonl(p)
            if "train" in name and "small" in name or "exercise" in name and "train" in name:
                train_rows.extend(rows)
            elif "test" in name and ("small" in name or "exercise" in name):
                test_rows.extend(rows)
        # 若文件命名不含 small/exercise，则退而取 data_train/data_test
        if not train_rows:
            for p in files:
                name = os.path.basename(p).lower()
                rows = load_json_or_jsonl(p)
                if "train" in name:
                    train_rows.extend(rows)
                elif "test" in name:
                    test_rows.extend(rows)
        if train_rows and test_rows:
            print(f"[CAIL] 来源：本地 OSS 文件（train={len(train_rows)}, test={len(test_rows)}）")
            return {"train": [normalize_cail_row(r) for r in train_rows],
                    "test": [normalize_cail_row(r) for r in test_rows]}
    # 路径二：HF 镜像兜底
    print("[CAIL] 本地文件不可用，尝试 HF 镜像（hf-mirror）...")
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    from datasets import load_dataset, get_dataset_config_names
    ds = None
    for cfg in ("exercise_contest", None):
        try:
            ds = load_dataset("cail2018", cfg) if cfg else load_dataset("cail2018")
            break
        except Exception as e:
            print(f"  config={cfg} 失败: {e}")
    assert ds is not None, "CAIL2018 两种下载路径均失败，请截图发我"
    splits = {k: v for k, v in ds.items()}
    def pick(keys):
        for k in splits:
            if any(s in k for s in keys):
                return splits[k]
        return None
    train_ds = pick(["exercise_contest_train", "train"])
    test_ds = pick(["exercise_contest_test", "test"])
    print(f"[CAIL] 来源：HF 镜像（train={len(train_ds)}, test={len(test_ds)}）")
    return {"train": [normalize_cail_row(r) for r in train_ds],
            "test": [normalize_cail_row(r) for r in test_ds]}


def main():
    # ---------- 1. CAIL2018：GRPO prompt 池 + 格式锚定 SFT + 预留测试集 ----------
    cail = load_cail()

    # 统计高频罪名（用罪名列表的第一个，CAIL 罪名列表通常只有一项）
    counter = Counter(r["accusation"][0] for r in cail["train"] if r["accusation"])
    top_accusations = {a for a, _ in counter.most_common(TOP_N_ACCUSATION)}
    print(f"\n[CAIL] 高频 Top{TOP_N_ACCUSATION} 罪名（部分）:",
          [a for a, _ in counter.most_common(10)], "...")

    def ok(row):
        return (row["fact"] and len(row["fact"]) <= MAX_FACT_CHARS
                and row["accusation"] and row["accusation"][0] in top_accusations)

    train_pool = [r for r in cail["train"] if ok(r)]
    test_pool = [r for r in cail["test"] if ok(r)]
    random.shuffle(train_pool)
    random.shuffle(test_pool)
    print(f"[CAIL] 过滤后：train={len(train_pool)}, test={len(test_pool)}")
    assert len(train_pool) >= GRPO_PROMPT_N + SFT_CAIL_FORMAT_N, "训练池样本不足，把 TOP_N 调大或 MAX_FACT_CHARS 调大后截图发我"
    assert len(test_pool) >= EVAL_N, "测试池样本不足，调小 EVAL_N"

    grpo_rows = train_pool[:GRPO_PROMPT_N]
    sft_format_rows = train_pool[GRPO_PROMPT_N: GRPO_PROMPT_N + SFT_CAIL_FORMAT_N]
    eval_rows = test_pool[:EVAL_N]

    with open("data/grpo_prompts.jsonl", "w", encoding="utf-8") as f:
        for r in grpo_rows:
            f.write(json.dumps({
                "prompt": PROMPT_TEMPLATE.format(fact=r["fact"]),
                "accusation": r["accusation"][0],
                "articles": r["articles"],
            }, ensure_ascii=False) + "\n")

    with open("data/eval_cail500.jsonl", "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps({
                "prompt": PROMPT_TEMPLATE.format(fact=r["fact"]),
                "accusation": r["accusation"][0],
                "articles": r["articles"],
            }, ensure_ascii=False) + "\n")

    # 格式锚定 SFT 样本：教模型输出【罪名：X】【相关法条：第X条】
    sft_cail = []
    for r in sft_format_rows:
        acc = r["accusation"][0]
        acc_display = acc if acc.endswith("罪") else acc + "罪"
        arts = "、".join(f"第{a}条" for a in r["articles"])
        sft_cail.append({
            "input": PROMPT_TEMPLATE.format(fact=r["fact"]),
            "output": f"根据案件事实，被告人的行为符合{acc_display}的构成要件。【罪名：{acc_display}】【相关法条：{arts}】",
        })

    # ---------- 2. DISC-Law-SFT：领域语言与推理风格 ----------
    disc_rows = []
    disc_files = glob.glob("data/disc_law_sft/*.jsonl")
    assert disc_files, "未找到 data/disc_law_sft/*.jsonl，请先成功运行 01 脚本"
    for p in disc_files:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    # 部分文件含 reference 等多余列，统一只留需要的
                    disc_rows.append({"id": str(row.get("id", "")),
                                      "input": row.get("input", ""),
                                      "output": row.get("output", "")})

    prefix_counter = Counter(str(r.get("id", "")).rsplit("_", 1)[0] for r in disc_rows)
    print("\n========== DISC 前缀分布（请截图发我确认）==========")
    for prefix, n in prefix_counter.most_common():
        print(f"  {prefix}: {n}")
    print("====================================================\n")

    picked = [r for r in disc_rows
              if any(k in str(r.get("id", "")) for k in INCLUDE_KEYWORDS)]
    if len(picked) < 2000:
        need = 4000 - len(picked)
        picked += [r for r in disc_rows
                   if str(r.get("id", "")).startswith(FALLBACK_PREFIX)][:need]
    random.shuffle(picked)

    sft_disc = []
    for r in picked:
        inp, out = str(r.get("input", "")).strip(), str(r.get("output", "")).strip()
        if inp and out and len(inp) + len(out) <= 2500:   # 约 1500 token，留有余量
            sft_disc.append({"input": inp, "output": out})

    # ---------- 3. 合并 SFT 数据 ----------
    sft_all = sft_disc + sft_cail
    random.shuffle(sft_all)
    sft_all = sft_all[:SFT_TOTAL_CAP]
    with open("data/sft_all.jsonl", "w", encoding="utf-8") as f:
        for r in sft_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------- 4. DISC-Law-Eval 客观题合并 ----------
    mcq_rows = []
    for p in glob.glob("data/disc_law_eval/*.csv"):
        with open(p, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                q = row.get("input", "").strip()
                ans = row.get("output", "").strip().upper()
                opts = [row.get(c, "").strip() for c in ("A", "B", "C", "D")]
                if q and ans and all(opts):
                    text = q + "\n" + "\n".join(f"{c}. {o}" for c, o in zip("ABCD", opts))
                    mcq_rows.append({"question": text, "answer": ans,
                                     "source": os.path.basename(p)})
    random.shuffle(mcq_rows)
    with open("data/eval_mcq.jsonl", "w", encoding="utf-8") as f:
        for r in mcq_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------- 汇总 ----------
    print("===== 产出汇总 =====")
    print(f"sft_all.jsonl       : {len(sft_all)} 条（DISC {len(sft_disc)} + CAIL格式锚定 {len(sft_cail)}）")
    print(f"grpo_prompts.jsonl  : {len(grpo_rows)} 条")
    print(f"eval_cail500.jsonl  : {len(eval_rows)} 条")
    print(f"eval_mcq.jsonl      : {len(mcq_rows)} 条")
    print("\n下一步：SMOKE=1 python 03_SFT训练.py  （冒烟测试）")


if __name__ == "__main__":
    main()
