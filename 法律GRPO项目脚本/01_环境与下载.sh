#!/usr/bin/env bash
# 01_环境与下载.sh
# 作用：安装依赖 + 下载基座模型与全部数据集（全程国内源，无海外依赖）
# 预期耗时：10~20 分钟（主要取决于模型下载）
# 成功标志：末尾打印各数据集行数，无报错中断
set -e
cd "$(dirname "$0")"
mkdir -p data models outputs logs

echo "===== [0/4] 安装依赖 ====="
pip install -q --upgrade pip
pip install -q unsloth "trl>=0.15" datasets modelscope gradio swanlab accelerate bitsandbytes
# 版本钉死：unsloth 硬性要求 transformers<=5.17.0；huggingface-hub 保持最新（vllm 需要>=2.0，
# datasets 虽声明要<2.0 但实测运行正常，pip 的冲突黄字可忽略）
pip install -q "transformers>=4.52.4,<=5.17.0" "protobuf>=6.31.1,<7"
# vLLM 供 GRPO 阶段在线采样使用；若安装失败先继续，冒烟测试时会暴露
pip install -q vllm || echo "[警告] vllm 安装失败，GRPO 阶段可能需要调整，届时截图发我"

python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA可用:', torch.cuda.is_available(), '| 显卡:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '无')"
python -c "import torch; assert torch.cuda.is_available(), '未检测到GPU，检查镜像选择！'"

echo "===== [1/4] 下载基座模型 Llama-3.2-3B-Instruct（魔搭，国内满速）====="
# 注意：必须检查 config.json 而非目录——上次 404 会留下空目录导致误跳过
if [ ! -f "models/llama3.2-3b-instruct/config.json" ]; then
  # 主选：LLM-Research 官方镜像（3.2 系列不带 Meta- 前缀）；失败自动试 unsloth 镜像
  modelscope download --model LLM-Research/Llama-3.2-3B-Instruct --local_dir models/llama3.2-3b-instruct \
    || modelscope download --model unsloth/Llama-3.2-3B-Instruct --local_dir models/llama3.2-3b-instruct
else
  echo "已存在，跳过"
fi

echo "===== [2/4] 下载 DISC-Law-SFT（HF 国内镜像，直接拉原始文件）====="
# 该仓库 4 个文件列结构不一致（部分含 reference 列），load_dataset 会报 CastError，
# 故改为直接下载 JSONL 原文件，由 02 脚本自行解析
mkdir -p data/disc_law_sft
if [ ! -f "data/disc_law_sft/DISC-Law-SFT-Pair.jsonl" ]; then
  HF_ENDPOINT=https://hf-mirror.com python - <<'EOF'
from huggingface_hub import hf_hub_download
import shutil
files = [
    "DISC-Law-SFT-Pair-QA-released.jsonl",
    "DISC-Law-SFT-Pair.jsonl",
    "DISC-Law-SFT-Triplet-QA-released.jsonl",
    "DISC-Law-SFT-Triplet-released.jsonl",
]
total = 0
for f in files:
    p = hf_hub_download("ShengbinYue/DISC-Law-SFT", f, repo_type="dataset")
    dst = "data/disc_law_sft/" + f
    shutil.copy(p, dst)
    n = sum(1 for _ in open(dst, encoding="utf-8"))
    total += n
    print(f"OK: {f} ({n} 行)")
print("DISC-Law-SFT 总行数:", total)
EOF
else
  echo "已存在，跳过"
fi

echo "===== [3/4] 下载 CAIL2018（阿里云 OSS 直链优先）====="
if [ ! -d "data/cail2018" ]; then
  cd data
  if wget -q --show-progress --timeout=120 https://cail.oss-cn-qingdao.aliyuncs.com/CAIL2018_ALL_DATA.zip -O cail2018.zip; then
    unzip -q -o cail2018.zip -d cail2018
    echo "CAIL2018 解压完成，内容如下："
    find cail2018 -maxdepth 2 -type f | head -20
  else
    echo "[警告] OSS 直链下载失败，02 脚本将自动改用 HF 镜像兜底，可继续"
  fi
  cd ..
else
  echo "已存在，跳过"
fi

echo "===== [4/4] 下载 DISC-Law-Eval 客观题（GitHub，自动走镜像）====="
python - <<'EOF'
import os, json, requests

os.makedirs("data/disc_law_eval", exist_ok=True)
API = "https://api.github.com/repos/FudanDISC/DISC-LawLLM/contents/eval/datasets/objective"
MIRROR_API = "https://ghproxy.net/https://api.github.com/repos/FudanDISC/DISC-LawLLM/contents/eval/datasets/objective"

files = None
for url in (API, MIRROR_API):
    try:
        r = requests.get(url, timeout=20)
        if r.ok:
            files = [f["name"] for f in r.json() if f["name"].endswith(".csv")]
            break
    except Exception:
        continue

if not files:
    # 最后兜底：至少保证用户已验证过的这份
    files = ["mcq_mult_cpa.csv"]
    print("[警告] 无法列出 GitHub 目录，仅下载已知文件:", files)

for name in files:
    dst = f"data/disc_law_eval/{name}"
    if os.path.exists(dst):
        continue
    for base in ("https://raw.githubusercontent.com/FudanDISC/DISC-LawLLM/main/eval/datasets/objective",
                 "https://ghproxy.net/https://raw.githubusercontent.com/FudanDISC/DISC-LawLLM/main/eval/datasets/objective"):
        try:
            r = requests.get(f"{base}/{name}", timeout=30)
            if r.ok and len(r.content) > 100:
                open(dst, "wb").write(r.content)
                print("下载成功:", name, len(r.content), "bytes")
                break
        except Exception:
            continue
    else:
        print("[警告] 下载失败:", name, "（可稍后在 GitHub 网页手动下载放入 data/disc_law_eval/）")
print("评测集文件:", os.listdir("data/disc_law_eval"))
EOF

echo ""
echo "===== 全部完成 ====="
ls -lh models/llama3.2-3b-instruct | head -5
ls -lh data/disc_law_sft/ 2>/dev/null || true
echo "下一步：python 02_数据清洗.py"
