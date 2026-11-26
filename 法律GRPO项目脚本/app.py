# app.py —— 魔搭创空间 Gradio 演示应用
# 部署：创空间只需上传本文件 + requirements.txt，GGUF 会在首次启动时自动从模型仓库下载
# 本地调试：pip install llama-cpp-python gradio modelscope && python app.py
import glob
import os

import gradio as gr
from llama_cpp import Llama

MS_REPO = "chen224/legal-llama3.2-3b-grpo"
GGUF_NAME = "grpo_merged.Q4_K_M.gguf"


def find_or_download_gguf():
    """优先用本地 GGUF；没有则从魔搭模型仓库下载（只下 Q4_K_M 一个文件）。"""
    hits = glob.glob("*.gguf") + glob.glob("models/*.gguf")
    if hits:
        return hits[0]
    print(f"本地无 GGUF，从 {MS_REPO} 下载 {GGUF_NAME} ...")
    from modelscope.hub.file_download import model_file_download
    return model_file_download(MS_REPO, GGUF_NAME)


llm = Llama(
    model_path=find_or_download_gguf(),
    n_ctx=4096,
    n_gpu_layers=int(os.environ.get("N_GPU_LAYERS", "0")),  # 创空间免费档无 GPU
    verbose=False,
)

PROMPT_TEMPLATE = (
    "你是一名法律AI助手。请阅读以下案件事实，逐步分析，并以指定格式给出结论。\n"
    "要求：\n"
    "1. 简要分析行为性质与构成要件；\n"
    "2. 最后一行以【罪名：XXX】给出预测罪名（只写一个最主要的罪名）；\n"
    "3. 以【相关法条：第X条】给出依据法条。\n\n"
    "案件事实：{fact}"
)


def predict(fact):
    if not fact.strip():
        return "请输入案件事实描述。"
    # 与评测口径一致：温度采样，避免 3B 模型贪心解码陷入重复循环
    out = llm(
        PROMPT_TEMPLATE.format(fact=fact.strip()),
        max_tokens=512,
        temperature=0.6,
        top_p=0.9,
        repeat_penalty=1.1,
        stop=["案件事实："],
    )
    return out["choices"][0]["text"].strip()


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        lines=8, label="案件事实描述",
        placeholder="例如：2015年11月5日上午，被告人胡某在某公司车间内，与被害人孙某因工作琐事发生争执……"),
    outputs=gr.Textbox(lines=10, label="模型分析（预测罪名与依据法条）"),
    title="法律罪名预测小模型（Llama-3.2-3B + SFT + GRPO）",
    description=(
        "基于 CAIL2018 数据、经 SFT + GRPO 强化学习训练的 3B 法律模型演示："
        "输入案件事实，输出预测罪名与相关法条。\n\n"
        "⚠️ 本演示仅供学习与技术交流，模型输出不构成任何法律意见或建议。"
    ),
    examples=[
        ["2015年11月5日上午，被告人胡某在平湖市乍浦镇的嘉兴市多凌金牛制衣有限公司车间内，与被害人孙某因工作琐事发生争执，后被告人胡某持铁棍击打孙某头部，致其轻伤一级。"],
        ["被告人张某于深夜潜入某小区居民家中，趁屋内无人，窃走现金人民币8000元及金项链一条，后被民警抓获。"],
    ],
)

if __name__ == "__main__":
    demo.launch()
