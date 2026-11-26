# 06_导出与上传.py
# 作用：GRPO 最终模型 → GGUF（Q4_K_M）→ 上传魔搭仓库
# 前置：export MS_TOKEN=你的最小权限令牌（不要写进任何文件！）
# 预期耗时：20~30 分钟（含上传）
# 成功标志：魔搭网页上你的模型仓库出现 GGUF 文件
import os

# ================= 配置（改成你的仓库名）=================
GRPO_MODEL = "outputs/grpo_merged"
GGUF_DIR = "outputs/gguf"
MS_REPO = "chen224/legal-llama3.2-3b-grpo"   # 形如 "你的用户名/仓库名"
# =========================================================

from unsloth import FastLanguageModel


def main():
    token = os.environ.get("MS_TOKEN")
    assert token, "请先 export MS_TOKEN=你的魔搭令牌"

    # ---------- 1. 导出 GGUF ----------
    # Unsloth 实际输出目录会在指定名后加 "_gguf" 后缀；已导出过则直接跳过复用
    actual_dir = GGUF_DIR + "_gguf" if os.path.isdir(GGUF_DIR + "_gguf") else GGUF_DIR
    have_gguf = os.path.isdir(actual_dir) and any(f.endswith(".gguf") for f in os.listdir(actual_dir))
    if have_gguf:
        print(f"===== 检测到已导出的 GGUF，跳过量化，直接上传：{actual_dir} =====")
    else:
        print("===== 加载 GRPO 模型并量化导出 GGUF（Q4_K_M）=====")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=GRPO_MODEL, max_seq_length=2048, load_in_4bit=False)
        FastLanguageModel.for_inference(model)
        model.save_pretrained_gguf(GGUF_DIR, tokenizer, quantization_method="q4_k_m")
        actual_dir = GGUF_DIR + "_gguf" if os.path.isdir(GGUF_DIR + "_gguf") else GGUF_DIR
        print("GGUF 已导出：", os.listdir(actual_dir))

    # ---------- 2. 上传魔搭 ----------
    print("===== 上传魔搭 =====")
    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(token)
    # 新版 SDK：顶层 create_model_repo/upload_folder 已移除，统一走 HubApi 方法
    try:
        api.create_model(MS_REPO)
        print(f"已创建仓库 {MS_REPO}")
    except Exception as e:
        print(f"仓库可能已存在，继续上传（{type(e).__name__}: {e}）")
    api.upload_folder(repo_id=MS_REPO, folder_path=actual_dir)
    # 同时把 16bit 合并权重也传一份（可选，体积约 6GB，嫌慢可注释掉）
    # upload_folder(repo_id=MS_REPO, folder_path=GRPO_MODEL, path_in_repo="merged_16bit")
    print(f"[完成] 查看：https://modelscope.cn/models/{MS_REPO}")
    print(f"\n下一步：把 {actual_dir} 里的 .gguf 文件也下载回本地（LM Studio 可直接加载）；")
    print("然后到魔搭『创空间』新建 Gradio 空间，把 app.py 和 GGUF 文件传上去即可上线 demo。")


if __name__ == "__main__":
    main()
