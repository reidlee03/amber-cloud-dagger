#!/usr/bin/env python3
"""Merge Cloud DAgger shards, deduplicate by FEN, re-filter blacklist, and emit diagnosis report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def fen_key(fen: str) -> str:
    parts = fen.split()
    return f"{parts[0]} {parts[1]}" if len(parts) >= 2 else fen.strip()


def load_blacklist(path: Path | None) -> set:
    if not path or not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = set()
    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                keys.add(fen_key(item))
            elif isinstance(item, dict) and "fen" in item:
                keys.add(fen_key(item["fen"]))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--blacklist", default="")
    ap.add_argument("--out-name", default="hard_positions_v531_n40k.parquet")
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blacklist = load_blacklist(Path(args.blacklist) if args.blacklist else None)

    pq_files = sorted(in_dir.rglob("shard_*.parquet"))
    diag_files = sorted(in_dir.rglob("diag_*.json"))
    print(f"Found {len(pq_files)} parquet shards and {len(diag_files)} diag JSONs", flush=True)

    # Deduplicate by FEN key, keeping the entry with highest abs_err_cp
    seen: Dict[str, Dict] = {}
    raw_rows = 0
    bl_dropped = 0
    for pf in pq_files:
        tbl = pq.read_table(pf)
        raw_rows += tbl.num_rows
        for row in tbl.to_pylist():
            fk = fen_key(row["fen"])
            if fk in blacklist:
                bl_dropped += 1
                continue
            prev = seen.get(fk)
            if prev is None or row["abs_err_cp"] > prev["abs_err_cp"]:
                seen[fk] = row

    rows = list(seen.values())
    schema = pa.schema([
        ("fen", pa.string()),
        ("cp", pa.int32()),
        ("wdl_w", pa.int32()),
        ("wdl_d", pa.int32()),
        ("wdl_l", pa.int32()),
        ("amber_static_cp", pa.int32()),
        ("abs_err_cp", pa.int32()),
        ("bucket", pa.int8()),
        ("is_hard", pa.bool_()),
        ("source", pa.string()),
    ])
    out_pq = out_dir / args.out_name
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out_pq, compression="zstd")

    # Aggregate diagnostics
    agg = {
        "shards": len(diag_files),
        "raw_rows": raw_rows,
        "blacklist_dropped": bl_dropped,
        "unique_rows": len(rows),
        "hard_rows": sum(1 for r in rows if r["is_hard"]),
        "normal_rows": sum(1 for r in rows if not r["is_hard"]),
        "games_total": 0,
        "games_handicap": 0,
        "games_selfplay": 0,
        "handicap_w": 0,
        "handicap_d": 0,
        "handicap_l": 0,
        "selfplay_w": 0,
        "selfplay_d": 0,
        "selfplay_l": 0,
        "positions_checked": 0,
        "errors": 0,
        "buckets_search": {str(b): {"count": 0, "sum_abs_err": 0, "ge_150": 0, "ge_300": 0} for b in range(8)},
        "buckets_true_pika": {str(b): {"count": 0, "sum_err": 0, "ge_150": 0, "ge_300": 0} for b in range(8)},
        "first_blunder_plies": [],
    }
    for df in diag_files:
        d = json.loads(df.read_text(encoding="utf-8"))
        st = d["stats"]
        for k in (
            "games_total", "games_handicap", "games_selfplay",
            "handicap_w", "handicap_d", "handicap_l",
            "selfplay_w", "selfplay_d", "selfplay_l",
            "positions_checked", "errors",
        ):
            agg[k] += st.get(k, 0)
        for b in range(8):
            sb = str(b)
            for fk in ("count", "sum_abs_err", "ge_150", "ge_300"):
                agg["buckets_search"][sb][fk] += st["buckets"][sb][fk]
        agg["first_blunder_plies"].extend(st.get("first_blunder_plies", []))

    for r in rows:
        err = abs(r["amber_static_cp"] - r["cp"])
        sb = str(r["bucket"])
        bs = agg["buckets_true_pika"][sb]
        bs["count"] += 1
        bs["sum_err"] += err
        if err >= 150:
            bs["ge_150"] += 1
        if err >= 300:
            bs["ge_300"] += 1

    # Summary stats
    plies = agg["first_blunder_plies"]
    blunder_summary = {}
    if plies:
        arr = np.asarray(plies, dtype=np.float32)
        blunder_summary = {
            "count": int(arr.size),
            "p25": round(float(np.percentile(arr, 25)), 1),
            "median": round(float(np.percentile(arr, 50)), 1),
            "p75": round(float(np.percentile(arr, 75)), 1),
            "mean": round(float(np.mean(arr)), 1),
        }

    # Top-3 loss buckets by true Pikafish MAE
    bucket_rows = []
    for b in range(8):
        sb = str(b)
        tp = agg["buckets_true_pika"][sb]
        sr = agg["buckets_search"][sb]
        t_mae = tp["sum_err"] / tp["count"] if tp["count"] else 0.0
        s_mae = sr["sum_abs_err"] / sr["count"] if sr["count"] else 0.0
        bucket_rows.append((b, tp["count"], t_mae, tp["ge_150"], tp["ge_300"], sr["count"], s_mae))
    top3 = sorted([x for x in bucket_rows if x[1] > 0], key=lambda x: x[2], reverse=True)[:3]

    worst_samples = sorted(
        rows,
        key=lambda r: abs(r["amber_static_cp"] - r["cp"]),
        reverse=True,
    )[:20]

    summary = {
        "shards": agg["shards"],
        "raw_rows": raw_rows,
        "blacklist_dropped": bl_dropped,
        "unique_rows": agg["unique_rows"],
        "hard_rows": agg["hard_rows"],
        "normal_rows": agg["normal_rows"],
        "games_total": agg["games_total"],
        "handicap_record": f"{agg['handicap_w']}W/{agg['handicap_d']}D/{agg['handicap_l']}L",
        "selfplay_record": f"{agg['selfplay_w']}W/{agg['selfplay_d']}D/{agg['selfplay_l']}L",
        "positions_checked": agg["positions_checked"],
        "errors": agg["errors"],
        "first_blunder_ply": blunder_summary,
        "top3_buckets_by_true_mae": [
            {"bucket": x[0], "rows": x[1], "true_mae_cp": round(x[2], 1), "ge_150": x[3], "ge_300": x[4]}
            for x in top3
        ],
        "buckets_true_pika": agg["buckets_true_pika"],
        "buckets_search": agg["buckets_search"],
        "worst_samples": [
            {
                "fen": w["fen"],
                "amber_static_cp": w["amber_static_cp"],
                "pika_cp": w["cp"],
                "true_err_cp": abs(w["amber_static_cp"] - w["cp"]),
                "bucket": w["bucket"],
                "source": w["source"],
            }
            for w in worst_samples
        ],
    }
    sum_path = out_dir / "diagnosis_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Readable Chinese markdown report
    lines = [
        "# 琥珀 v5.3.1 云端败局诊断与难例重标报告",
        "",
        "## 总览",
        f"- 分片数：`{agg['shards']}`",
        f"- 总对局数：`{agg['games_total']}`（让步局 `{agg['games_handicap']}`：`{agg['handicap_w']}W/{agg['handicap_d']}D/{agg['handicap_l']}L`；自弈局 `{agg['games_selfplay']}`：`{agg['selfplay_w']}W/{agg['selfplay_d']}D/{agg['selfplay_l']}L`）",
        f"- 检查安静局面：`{agg['positions_checked']:,}`",
        f"- 重标原始行：`{raw_rows:,}` | 黑名单剔除：`{bl_dropped:,}` | 去重后唯一行：`{agg['unique_rows']:,}`（难例 `{agg['hard_rows']:,}`，常规 `{agg['normal_rows']:,}`）",
        f"- 异常/重启次数：`{agg['errors']}`",
    ]
    if blunder_summary:
        lines.append(
            f"- 让步局首次落后 >=150cp 的半回合：中位数 `{blunder_summary['median']}`（P25 `{blunder_summary['p25']}` / P75 `{blunder_summary['p75']}`，均值 `{blunder_summary['mean']}`，样本 `{blunder_summary['count']}`）"
        )
    lines.extend([
        "",
        "## 8 材料阶段桶误差热力表",
        "",
        "| 桶 (棋子数约) | 重标样本 | 相对 Pikafish MAE (cp) | 误差≥150 | 误差≥300 | 搜索检查样本 | 静态vs搜索 MAE (cp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for b, cnt, t_mae, ge150, ge300, scnt, s_mae in bucket_rows:
        pc_lo = b * 4 + 2
        pc_hi = pc_lo + 3 if b < 7 else 32
        lines.append(
            f"| {b} ({pc_lo}-{pc_hi}) | {cnt:,} | {t_mae:.1f} | {ge150:,} | {ge300:,} | {scnt:,} | {s_mae:.1f} |"
        )

    lines.extend([
        "",
        "## Top-3 失误高发材料桶",
        "",
    ])
    for rank, x in enumerate(top3, 1):
        lines.append(f"{rank}. **桶 {x[0]}**：相对 Pikafish MAE `{x[2]:.1f} cp`（样本 `{x[1]:,}`，≥150cp `{x[3]:,}`，≥300cp `{x[4]:,}`）")

    lines.extend([
        "",
        "## 误差最大的前 20 个局面样本",
        "",
        "| # | 桶 | 来源 | 琥珀静态 | Pikafish | 绝对误差 | FEN |",
        "|---:|---:|---|---:|---:|---:|---|",
    ])
    for i, w in enumerate(worst_samples, 1):
        lines.append(
            f"| {i} | {w['bucket']} | {w['source']} | {w['amber_static_cp']} | {w['cp']} | {abs(w['amber_static_cp'] - w['cp'])} | `{w['fen']}` |"
        )

    md_path = out_dir / "DIAGNOSIS_V531.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Merged {len(rows)} unique rows -> {out_pq}", flush=True)
    print(f"Wrote {sum_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
