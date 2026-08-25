# -*- coding: utf-8 -*-
"""
download_datasets.py —— 外部数据集下载（已核实官方来源版）
==========================================================

D0-23 实查修正：计划文档只给了数据集名字，最初版本脚本假设它们在 HuggingFace
并用运行时搜索兜底 —— 实测 HF 上根本搜不到 OptiBench/ReSocratic，
**官方发布渠道是 GitHub 仓库 yangzhch6/ReSocratic**（论文 arXiv:2407.09887）：

    - data/OptiBench.json                    605 题（linear/nonlinear × notable/table）
      ⚠️ 官方实测 605 题，计划文档写的 816 题对不上 —— 以实物为准
    - synthetic_data/resocratic-29k.json     29k 条 SFT 合成数据（Git LFS, ~138MB）

国内网络实测（2026-08-25）：
    raw.githubusercontent.com 超时；media.githubusercontent.com 可用但慢(~15KB/s)；
    gh api（api.github.com）稳定 —— 所以普通文件走 gh api，LFS 大文件走 media 直链。

SearchBench（计划文档的"约束修改过防泄露测试集"）：
    ❌ 未能定位官方源。HF 搜索命中的 SearchBench 均为网页检索/代码检索领域，非 OR。
    处置：held-out 的 optibench_holdout.jsonl（200 题）+ 自研 test 划分承担
    "未见题评测"职责；若后续确认其来源再接入（见 DEVLOG D0-24）。

用法：
    python scripts/download_datasets.py --all
    python scripts/download_datasets.py --dataset optibench   # 小文件先到先用
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import pipeline_config as cfg      # noqa: E402

GITHUB_REPO = "yangzhch6/ReSocratic"
LFS_BASE = f"https://media.githubusercontent.com/media/{GITHUB_REPO}/main"

# name -> (仓库内路径, 本地落位目录, 是否 LFS 大文件)
SOURCES = {
    "optibench": ("data/OptiBench.json", "optibench", False),
    "resocratic": ("synthetic_data/resocratic-29k.json", "resocratic", True),
}


def _gh_api_bytes(repo_path: str) -> bytes:
    """gh api 拉文件内容（≤1MB 的普通文件；base64 由 jq 解码）。"""
    out = subprocess.run(
        ["gh", "api", "-H", "Accept: application/vnd.github.raw",
         f"repos/{GITHUB_REPO}/contents/{repo_path}"],
        capture_output=True, check=True, timeout=300,
    )
    return out.stdout


def _curl_lfs(repo_path: str, dest: Path) -> None:
    """LFS 大文件走 media 直链 + curl 后台可断点续传(-C -)。"""
    url = f"{LFS_BASE}/{repo_path}"
    subprocess.run(["curl", "-L", "-C", "-", "--retry", "3", url, "-o", str(dest)],
                   check=True)


def _to_jsonl(src: Path) -> Path:
    """统一转成逐行 JSON：兼容「pretty-printed 数组」和「已是 jsonl」两种输入。"""
    dest = src.with_suffix(".jsonl")
    if dest.exists() and dest.stat().st_mtime >= src.stat().st_mtime:
        print(f"  ⏭️ {dest.name} 已是最新")
        return dest
    text = src.read_text(encoding="utf-8")
    try:
        records = json.loads(text)              # 整体是 JSON 数组
        if not isinstance(records, list):
            raise ValueError("顶层不是数组")
    except (json.JSONDecodeError, ValueError):
        records = []                            # 否则按 jsonl 逐行解析
        for line in text.splitlines():
            line = line.strip().rstrip(",")
            if line.startswith("[") or line.startswith("]"):
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    with open(dest, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  ✅ {len(records)} 条 → {dest}")
    return dest


def download_one(name: str) -> None:
    repo_path, local_dir, is_lfs = SOURCES[name]
    target_dir = cfg.RAW_DIR / local_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(repo_path).name
    dest = target_dir / filename

    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  ⏭️ {name} 已存在({dest.stat().st_size>>10}KB)，跳过下载")
    elif is_lfs:
        print(f"  ▶ LFS 大文件直链下载 {filename}（~138MB，慢网请耐心/可断点续传）")
        _curl_lfs(repo_path, dest)
    else:
        print(f"  ▶ gh api 下载 {filename}")
        dest.write_bytes(_gh_api_bytes(repo_path))

    _to_jsonl(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", choices=list(SOURCES))
    args = ap.parse_args()

    cfg.ensure_dirs()
    names = list(SOURCES) if args.all else [args.dataset]
    if not names:
        ap.error("需要 --all 或 --dataset")

    for name in names:
        print(f"\n▶ 处理 {name}")
        try:
            download_one(name)
        except Exception as e:                              # noqa: BLE001
            print(f"  ❌ {name} 失败: {type(e).__name__}: {e}")
            print("     该阶段可跳过，pipeline 对缺失外部数据是容错的")

    print("\n⚠️ SearchBench 官方源未定位（详见本文件头注释），"
          "当前以 optibench_holdout(200题)+自研test 承担未见题评测")


if __name__ == "__main__":
    main()
