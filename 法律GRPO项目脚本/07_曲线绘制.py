# 07_曲线绘制.py
# 作用：读取 logs/ 下的 CSV，生成报告用曲线图（PNG，保存到 outputs/图表/）
# 运行：pip install matplotlib pandas（缺啥装啥）&& python 07_曲线绘制.py
# 产物：outputs/图表/sft_loss.png、grpo_rewards.png、grpo_kl_length.png
import os
import csv

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("outputs/图表", exist_ok=True)


def load_log(path):
    """容错读取训练日志 CSV：不同步骤的字段可能不一致（缺字段/多字段）。"""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    df = pd.DataFrame(rows)
    df = df[[c for c in df.columns if c]]  # 丢弃多余字段汇集成的 None 列
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def smooth(s, w=10):
    """滑动平均，让曲线可读。"""
    return s.rolling(window=w, min_periods=1).mean()


# ---------- 1. SFT loss 曲线 ----------
if os.path.exists("logs/sft_log.csv"):
    df = load_log("logs/sft_log.csv")
    if "loss" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.plot(df["step"], df["loss"], alpha=0.3, label="raw")
        plt.plot(df["step"], smooth(df["loss"]), label="smoothed")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("SFT Training Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("outputs/图表/sft_loss.png", dpi=150)
        plt.close()
        print("OK: outputs/图表/sft_loss.png")

# ---------- 2. GRPO reward 曲线（核心图）----------
if os.path.exists("logs/grpo_log.csv"):
    df = load_log("logs/grpo_log.csv")
    reward_cols = {
        "rewards/reward_charge/mean": "Charge (+2.0)",
        "rewards/reward_article/mean": "Article (+0.5)",
        "rewards/reward_format/mean": "Format (+0.5)",
        "reward": "Total reward",
    }
    plt.figure(figsize=(9, 5))
    for col, label in reward_cols.items():
        if col in df.columns:
            plt.plot(df["step"], smooth(df[col]), label=label)
    plt.xlabel("Step")
    plt.ylabel("Reward (mean)")
    plt.title("GRPO Reward Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/图表/grpo_rewards.png", dpi=150)
    plt.close()
    print("OK: outputs/图表/grpo_rewards.png")

    # ---------- 3. KL 与生成长度（辅助诊断图）----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if "kl" in df.columns:
        axes[0].plot(df["step"], smooth(df["kl"]))
        axes[0].set_title("KL Divergence")
        axes[0].set_xlabel("Step")
        axes[0].grid(alpha=0.3)
    if "completions/mean_length" in df.columns:
        axes[1].plot(df["step"], smooth(df["completions/mean_length"]))
        axes[1].set_title("Mean Completion Length")
        axes[1].set_xlabel("Step")
        axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/图表/grpo_kl_length.png", dpi=150)
    plt.close()
    print("OK: outputs/图表/grpo_kl_length.png")

    # 顺带打印首尾对比，方便快速判断提升幅度
    print("\n===== GRPO 首尾对比（前20步均值 vs 后20步均值）=====")
    for col, label in reward_cols.items():
        if col in df.columns:
            head = df[col].head(20).mean()
            tail = df[col].tail(20).mean()
            print(f"  {label:15s}: {head:.3f} -> {tail:.3f}  ({'+' if tail > head else ''}{(tail - head):.3f})")
else:
    print("未找到 logs/grpo_log.csv")
