#!/usr/bin/env bash
# =============================================================================
# download_models.sh —— 下载 Qwen3-4B-Instruct（modelscope 优先，国内快）
# =============================================================================
set -euo pipefail

# 🔴 review-R9：HF 上没有 "Qwen3-4B-Instruct"，正确 ID 是
#    Qwen/Qwen3-4B-Instruct-2507（instruct 非思考版，适配我们的迭代格式）
TARGET_DIR="${MODEL_DIR:-/mnt/agents/models/Qwen3-4B-Instruct-2507}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
MS_MODEL_ID="${MS_MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
mkdir -p "$TARGET_DIR"

if python3 -c "import modelscope" 2>/dev/null; then
    echo "▶ modelscope 下载 → $TARGET_DIR"
    modelscope download --model "$MS_MODEL_ID" --local_dir "$TARGET_DIR" || {
        echo "⚠️ modelscope 拉取失败，回退 HF 镜像"; export HF_ENDPOINT=https://hf-mirror.com
        hf download "$MODEL_ID" --local-dir "$TARGET_DIR"; }
else
    echo "▶ 未安装 modelscope，改用 huggingface-cli（必要时先 export HF_ENDPOINT=https://hf-mirror.com）"
    pip install -U "huggingface_hub[cli]"
    hf download "$MODEL_ID" --local-dir "$TARGET_DIR"
fi

echo "=== 下载校验 ==="
ls -lh "$TARGET_DIR" | head -20
python3 - "$TARGET_DIR" <<'PY'
import sys, os
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
ids = tok.apply_chat_template(
    [{"role": "user", "content": "1+1=?"}], tokenize=True, add_generation_prompt=True)
print(f"✅ tokenizer 正常, 该prompt共{len(ids)}个token, pad={tok.pad_token}, eos={tok.eos_token}")
PY
echo "✅ 完成。训练脚本默认路径即 $TARGET_DIR（configs/pipeline_config.py::SERVER_MODEL_DIR）"
