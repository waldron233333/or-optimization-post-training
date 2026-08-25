# -*- coding: utf-8 -*-
"""
download_datasets.py —— 外部数据集下载（OptiBench / ReSocratic / SearchBench）
=============================================================================

为什么不在代码里硬编码 HF 仓库 ID？
    写本脚本时开发机无法联网核实三个数据集的准确 repo id（计划文档只给了名字）。
    硬编码一个记错的 ID 会浪费服务器时间排错 —— 所以这里采用「运行时解析」：
    用 HF API 按关键词搜索、按下载量挑最匹配的仓库；也支持 --repo-id 显式指定。

用法（服务器上）：
    python scripts/download_datasets.py --all                 # 全部三件套
    python scripts/download_datasets.py --dataset resocratic
    python scripts/download_datasets.py --dataset optibench --repo-id <确定ID>

国内镜像：
    export HF_ENDPOINT=https://hf-mirror.com    # 必要时取消注释写入 ~/.bashrc

产出落位（供 prepare_sft_data.py / 后续处理消费）：
    data/raw/optibench/*.jsonl
    data/raw/resocratic/*.jsonl
    data/raw/searchbench/*.jsonl

⚠️ 已知事实（写脚本时点）：OptiBench 论文为 "OptiBench: Solving Large-Scale
   Optimization Problems..."（LP/MILP+NL），ReSocratic 为其配套反向合成数据集，
   SearchBench 是「修改过约束」的防泄露测试集 —— 三者的 HF 组织名需以运行时
   搜索结果为准，找到后把确认的 repo_id 回填到下方 CANDIDATES 注释里。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import pipeline_config as cfg      # noqa: E402

# 关键词 → 目标落位目录。搜索命中后按 downloads 排序取第一名（可被 --repo-id 覆盖）。
SEARCH_TERMS = {
    "optibench": ["optibench", "optimus optimization"],
    "resocratic": ["resocratic", "resocratic-29k"],
    "searchbench": ["searchbench optimization", "searchbench OR"],
}


def resolve_repo_id(name: str, explicit: str | None) -> str:
    """HF API 搜索 + 启发式挑选。返回 repo id。"""
    if explicit:
        print(f"  使用显式指定: {explicit}")
        return explicit

    from huggingface_hub import HfApi

    api = HfApi()
    hits = []
    for term in SEARCH_TERMS[name]:
        try:
            hits.extend(api.list_datasets(search=term, sort="downloads",
                                          direction=-1, limit=10))
        except Exception as e:                          # noqa: BLE001
            print(f"  ⚠️ 搜索 '{term}' 失败: {e}")
    if not hits:
        raise SystemExit(
            f"❌ 未搜到 {name} 对应数据集。请在 HF 网页搜索后用 "
            f"--repo-id 显式指定（论文页通常给出官方仓库链接）。"
        )
    best = max(hits, key=lambda d: getattr(d, "downloads", 0))
    print(f"  🔍 候选({len(hits)}): " +
          ", ".join(f"{d.id}({getattr(d, 'downloads', 0)})" for d in hits[:3]))
    print(f"  ✅ 选定: {best.id}")
    return best.id


def download_one(name: str, repo_id: str) -> int:
    """snapshot_download 到缓存，再把 json/jsonl/parquet 归置到 data/raw/<name>/。"""
    from huggingface_hub import snapshot_download

    target = cfg.RAW_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    local = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["*.jsonl", "*.json", "*.parquet"],   # 只要数据文件，不要仓库杂物
    )

    n = 0
    src = Path(local)
    for fp in list(src.glob("**/*.jsonl")) + list(src.glob("**/*.json")):
        if fp.stat().st_size > 200 * 2**20:                 # 单文件>200MB 的先跳过并提示
            print(f"  ⚠️ 跳过大文件 {fp.name} ({fp.stat().st_size>>20}MB)")
            continue
        out_name = f"{fp.stem}.jsonl"
        if fp.suffix == ".parquet":
            continue                                        # parquet 由专用转换处理
        with open(fp, encoding="utf-8") as fin, open(target / out_name, "w",
                                                      encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    json.dumps(json.loads(line), ensure_ascii=False)
                    fout.write(line + "\n")
                    n += 1
                except json.JSONDecodeError:
                    fout.write(json.dumps({"raw_text": line}, ensure_ascii=False) + "\n")
                    n += 1
    print(f"  ✅ {name}: {n} 行 → {target}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dataset", choices=list(SEARCH_TERMS))
    ap.add_argument("--repo-id", default=None, help="显式指定 HF dataset id")
    args = ap.parse_args()

    cfg.ensure_dirs()
    names = list(SEARCH_TERMS) if args.all else [args.dataset]
    if not names:
        ap.error("需要 --all 或 --dataset")

    for name in names:
        print(f"\n▶ 处理 {name}")
        try:
            rid = resolve_repo_id(name, args.repo_id if len(names) == 1 else None)
            download_one(name, rid)
        except Exception as e:                              # noqa: BLE001
            # 单个数据集失败不拖垮其余下载 —— 服务器时间是稀缺资源
            print(f"  ❌ {name} 失败: {type(e).__name__}: {e}")
            print("     该阶段可跳过，pipeline 对缺失外部数据是容错的")


if __name__ == "__main__":
    main()
