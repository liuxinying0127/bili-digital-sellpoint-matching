# -*- coding: utf-8 -*-
"""一条命令跑完整条管线。

    python src/run_all.py                    # 用 data/ 下的样本
    python src/run_all.py --src data/xxx.csv # 换一份输入

产出写到 outputs/：品类×卖点得分、人群分层、消融结果、季度权重、聚合摘要。
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from clean import build_users, clean_danmaku, clean_videos          # noqa: E402
from dictionary import NO_MOTIVE_LABEL, SELL_LIST                   # noqa: E402
from model import (                                                 # noqa: E402
    ablation,
    compose,
    compute_components,
    quarterly_weights,
    rank_table,
    segment_table,
    select_categories,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")


def load_inputs(videos_path, danmaku_path):
    """读原始表。时间列仍是 epoch 秒，保持与平台返回一致。"""
    videos = pd.read_csv(videos_path, encoding="utf-8-sig")
    danmaku = pd.read_csv(danmaku_path, encoding="utf-8-sig")
    return videos, danmaku


def summarise(p, d, users, base, rank, seg, abl, dyn):
    """把全量口径的关键数字压成一份 JSON，README 里的每个数字都能在这里对上。"""
    months = d["month"].astype(str)
    last12 = sorted(months.unique())[-12:]
    return {
        "meta": {
            "n_products": int(len(p)),
            "n_danmaku": int(len(d)),
            "n_users": int(len(users)),
            "n_videos_with_danmaku": int(d["bvid"].nunique()),
            "product_from": str(p["pubdate"].min())[:10],
            "product_to": str(p["pubdate"].max())[:10],
            "danmaku_from": str(d["ctime"].min())[:10],
            "danmaku_to": str(d["ctime"].max())[:10],
            "avg_danmaku_len": round(float(d["len_c"].mean()), 2),
            "last12m_share": round(float(months.isin(last12).mean()) * 100, 2),
            "last12m_count": int(months.isin(last12).sum()),
        },
        "category_counts": {
            "products": {k: int(v) for k, v in p["cat"].value_counts().items()},
            "danmaku": {k: int(v) for k, v in d["cat"].value_counts().items()},
        },
        "scores": [
            {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}
            for row in base[["cat", "sell", "A", "E", "S", "R",
                             "p_share", "u_share", "M", "score"]]
            .assign(A=lambda x: x.A.round(4), E=lambda x: x.E.round(4),
                    S=lambda x: x.S.round(4), R=lambda x: x.R.round(4),
                    p_share=lambda x: (x.p_share * 100).round(2),
                    u_share=lambda x: (x.u_share * 100).round(2),
                    M=lambda x: x.M.round(4))
            .to_dict("records")
        ],
        "ranking": rank.to_dict("records"),
        "segments": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in seg.to_dict("records")
        ],
        "ablation": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in abl.to_dict("records")
        ],
        "quarterly_weights": {
            q: [round(float(x), 4) for x in g["w"].tolist()]
            for q, g in dyn.groupby("quarter")
        },
        "sell_dimensions": SELL_LIST,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=os.path.join(DATA, "sample_videos.csv"))
    ap.add_argument("--danmaku", default=os.path.join(DATA, "sample_danmaku.csv"))
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    raw_v, raw_d = load_inputs(args.videos, args.danmaku)
    print(f"输入：视频 {len(raw_v)} 条 | 弹幕 {len(raw_d)} 条")

    p = clean_videos(raw_v)
    print(f"商品端清洗后 {len(p)} 条")

    d = clean_danmaku(raw_d, p)
    print(f"用户端清洗后 {len(d)} 条")

    users = build_users(d)
    print(f"用户 {len(users)} 人，人均弹幕 {len(d) / max(len(users), 1):.2f} 条")

    cats = select_categories(p, d)
    print(f"纳入建模的品类：{cats}")
    if not cats:
        raise SystemExit("没有任何品类同时满足样本量门槛，请检查输入数据")

    base = compose(compute_components(p, d, cats), quarterly_weights(d, cats))
    rank = rank_table(base, p, d, cats)
    seg = segment_table(users)
    abl = ablation(base, cats)

    dyn = quarterly_weights(d, cats)

    base.to_csv(os.path.join(args.out, "match_scores.csv"), index=False, encoding="utf-8-sig")
    rank.to_csv(os.path.join(args.out, "rank.csv"), index=False, encoding="utf-8-sig")
    seg.to_csv(os.path.join(args.out, "segments.csv"), index=False, encoding="utf-8-sig")
    abl.to_csv(os.path.join(args.out, "ablation.csv"), index=False, encoding="utf-8-sig")
    dyn.to_csv(os.path.join(args.out, "quarterly_weights.csv"), index=False, encoding="utf-8-sig")

    stats = summarise(p, d, users, base, rank, seg, abl, dyn)
    with open(os.path.join(args.out, "summary_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n各品类主推卖点：")
    print(rank[["cat", "n_products", "n_danmaku", "top1", "score1"]].to_string(index=False))
    print("\n消融（平均秩相关 / 最低）：")
    print(abl.round(3).to_string(index=False))
    print(f"\n结果已写入 {os.path.relpath(args.out, ROOT)}/")


if __name__ == "__main__":
    main()
