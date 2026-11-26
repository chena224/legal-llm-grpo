# 法律罪名预测小模型：SFT + GRPO 强化学习全流程实践

基于 **Llama-3.2-3B-Instruct**，在法律领域完成 **SFT（监督微调）→ GRPO（强化学习）** 两阶段训练，并通过三组对照实验量化 RL 的真实贡献。模型权重见 [ModelScope 仓库](https://modelscope.cn/models/chen224/legal-llama3.2-3b-grpo)，在线演示见魔搭创空间 `legal-charge-predict`。

> ⚠️ 本项目仅供学习与技术交流，模型输出不构成任何法律意见或建议。

## 项目亮点

- **完整 RL 闭环**：不是"调包跑通"，而是包含在线采样（vLLM）、规则奖励设计、KL 控制、训练动态监控的完整 GRPO 实践
- **诚实的消融对比**：基座 / SFT / GRPO 三方在两套评测、两种输入形式下的完整数字，说清 RL 到底贡献了什么
- **可复现**：脚本按 01→08 编号顺序执行即可复现全部结果，国内网络环境适配（ModelScope / hf-mirror / ghproxy）

## 训练管线

```
Llama-3.2-3B-Instruct
        │
        ▼  阶段一：SFT（LoRA r=16, lr=2e-4, 1 epoch, seq 2048, 4bit QLoRA）
   8000 条指令数据（DISC-Law-SFT 判决预测/司法考试子集 6000 + CAIL 格式锚定样本 2000）
        │
        ▼  阶段二：GRPO（16bit + vLLM colocate, lr=5e-6, β=0.001, 400 步）
   CAIL2018 罪名预测，3000 prompts × 6 采样/步，规则奖励：
   罪名精确匹配 +2.0 ｜ 法条命中 +0.5 ｜ 格式合规 +0.5（无 LLM 裁判）
        │
        ▼  导出
   合并权重 → GGUF (Q4_K_M) → ModelScope + Gradio 演示
```

## 核心结果

**表 1：CAIL2018 官方测试集 500 条 · 罪名预测准确率（对话模板输入）**

| 模型 | 准确率 |
|---|---|
| 基座 Llama-3.2-3B-Instruct | 8.40% |
| SFT 后 | 84.40% |
| SFT + GRPO | 84.00% |

**表 2：裸 prompt 输入鲁棒性（同一测试集，不使用对话模板）——RL 的真实增量**

| 模型 | 罪名准确率 | 格式遵从率 |
|---|---|---|
| SFT 后 | 11.40% | 29.80% |
| **SFT + GRPO** | **65.20%** | **100.00%** |

**表 3：DISC-Law-Eval 客观选择题 800 条（能力保持检查，如实披露）**

| 模型 | 准确率 |
|---|---|
| 基座 | 26.00% |
| SFT 后 | 18.62% |
| SFT + GRPO | 18.00% |

**结论**：SFT 让模型学会任务，但只对训练时的输入形式鲁棒——换成裸 prompt 即崩溃（格式遵从率 29.8%，输出退化为判决书续写）。GRPO 在训练分布上对齐后，**格式遵从率提升至 100%，准确率 +53.8 个百分点，且不损失模板输入下的能力**（84.0% vs 84.4%，差异在噪声范围内）。代价是领域特化导致选择题能力下降（表 3），这是本项目如实披露的局限。

**训练动态**（GRPO 400 步）：罪名奖励 0 → 0.53~0.7（满分 2.0），格式奖励 → ~0.4（满分 0.5，即 80% 遵从），frac_reward_zero_std ≈ 0（组内方差健康）。曲线见 `outputs/grpo_rewards.png`。

## 关键工程问题与解决（面试可聊）

1. **对话模板错位**：SFT 用 `apply_chat_template` 训练，初版评测却喂裸文本，导致 SFT 评测一度只有 1%。通过 2 模型 × 2 输入形式的对照探针定位为模板错位，而非训练失败。教训：**训练与推理的 prompt 渲染方式必须严格一致**。
2. **贪心解码陷阱**：3B LoRA 模型贪心生成极易陷入重复循环、丢失格式标记。评测统一改用温度采样（T=0.6, top_p=0.9, rep=1.1）。
3. **vLLM 生态版本坑**：vLLM ≥0.34 移除 bitsandbytes 量化（GRPO 须 16bit 加载）；TRL 版本不支持 `vllm_max_model_len`，KV cache 按 131072 全长规划导致 OOM，改用 `vllm_gpu_memory_utilization=0.4` 解决。
4. **依赖版本锁**：unsloth 2026.11 要求 transformers ≤5.17.0，但 vLLM 会反向升级——版本 pin 必须放在全部安装之后执行并断言校验。
5. **国内网络全链路适配**：ModelScope 模型源（3.2 系列无 `Meta-` 前缀）、hf-mirror 数据集镜像、ghproxy GitHub 加速。

## 数据说明

- **SFT**：[DISC-Law-SFT](https://huggingface.co/datasets/ShengbinYue/DISC-Law-SFT) 判决预测 + 司法考试子集（按 id 前缀筛选）6000 条；CAIL2018 格式锚定样本 2000 条（与 GRPO prompt 池不重叠）
- **GRPO**：CAIL2018-Small 训练集，筛 Top-25 高频罪名、事实 ≤512 字，3000 条
- **评测**：CAIL2018 官方测试集 500 条（训练绝不见）；DISC-Law-Eval 客观题 800 条（与 SFT 数据同源，仅作能力保持参考，非独立评测）

## 与已发表工作的对比

| 模型 | 参数量 | 法律能力来源 | 备注 |
|---|---|---|---|
| DISC-Law-LLM | 13B | SFT + 检索增强 | 复旦 DISC，公开报告 |
| ChatLaw | 13B/33B | 混合数据 SFT | 公开报告 |
| LawGPT / 智海-录问 | 7B | 法律 SFT | 公开报告 |
| **本项目** | **3B** | **SFT + GRPO** | CAIL 罪名预测 84.4%，单任务专精 |

注：各工作评测口径不同，数字不可直接横比；本项目对比维度是「小参数量 + 强化学习管线」而非综合法律能力。

## 复现指南

环境：单卡 ≥24GB（GRPO 阶段 16bit + vLLM 建议 ≥48GB，本项目用 RTX 6000D 96GB；24GB 卡需关 vLLM）。

```bash
bash 01_环境与下载.sh        # 依赖 + 模型 + 数据集（国内镜像）
python 02_数据清洗.py        # 产出 SFT/GRPO/评测数据
python 03_SFT训练.py         # 约 10 分钟（RTX 6000D）
python 04_GRPO训练.py        # 约 45 分钟
python 05_评测.py            # 三方对比：模板输入
python 08_鲁棒性评测.py      # 裸 prompt 对比：RL 增量
python 07_曲线绘制.py        # loss / reward 曲线
python 06_导出与上传.py      # GGUF 导出 + 上传 ModelScope
```

`诊断生成对比.py` 为调试探针：快速对照模型在裸 prompt / 对话模板下的行为差异。

## 目录结构

```
├── 01_环境与下载.sh / 02_数据清洗.py / 03_SFT训练.py / 04_GRPO训练.py
├── 05_评测.py / 08_鲁棒性评测.py / 07_曲线绘制.py / 06_导出与上传.py
├── app.py + requirements.txt   # Gradio 演示（创空间部署）
├── outputs/                    # 训练产物与曲线（sft_loss.png, grpo_rewards.png ...）
└── data/                       # 清洗后数据（sft_all / grpo_prompts / eval_*）
```

## 局限与后续方向

- 仅覆盖 25 个高频罪名；数罪并罚、法条竞合未建模
- 领域特化导致通用法律选择题能力下降，可通过混入通用指令数据缓解
- 奖励设计为完全规则化；可探索过程奖励（分析步骤质量）或混合奖励
- 一次性训练未调参；GRPO 步数、β、奖励权重均有优化空间
