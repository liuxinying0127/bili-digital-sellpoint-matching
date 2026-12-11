# -*- coding: utf-8 -*-
"""原始表 → 清洗表。

输入是两张"原始格式"的表（字段与平台返回一致，时间仍是 epoch 秒），
输出是带卖点/动机标签的商品表、弹幕表、用户表。中间不做任何聚合，
聚合留给 model.py，这样清洗结果可以直接拿去做别的研究。
"""
import numpy as np
import pandas as pd

from dictionary import MOTIVE_LIST, NO_MOTIVE_LABEL, SELL_LIST
from parse import (
    assign_category,
    normalize_text,
    score_motives,
    score_sell_points,
)


def _share_within_row(df, cols, prefix):
    """把一行的多个计数转成和为 1 的构成比；全零行按均匀分布处理。"""
    sub = df[cols].astype(float)
    total = sub.sum(axis=1).replace(0, np.nan)
    out = sub.div(total, axis=0).fillna(1.0 / len(cols))
    out.columns = [prefix + c for c in cols]
    return out


def clean_videos(raw):
    """商品端清洗：去重、去掉无发布时间/零播放、判品类、投射卖点。"""
    p = raw.drop_duplicates("bvid").copy()
    p["pubdate"] = pd.to_datetime(p["pubdate"], unit="s", errors="coerce")
    p = p.dropna(subset=["pubdate", "view"])
    p = p[p["view"] > 0]
    p["pub_month"] = p["pubdate"].dt.strftime("%Y-%m")
    p["pub_year"] = p["pubdate"].dt.year
    p["title"] = p["title"].fillna("")
    p["desc"] = p["desc"].fillna("")
    # 简介只取前 300 字：再往后的内容多是推广信息与无关段落
    p["text"] = (p["title"] + " " + p["desc"].str.slice(0, 300)).str.lower()

    p["cat"] = [
        assign_category(t, tn)
        for t, tn in zip(p["text"], p.get("tname", pd.Series([None] * len(p))))
    ]
    p = p[p["cat"].notna()].copy()

    num_cols = ["view", "danmaku", "reply", "favorite", "coin", "share", "like", "duration"]
    for c in num_cols:
        if c not in p:
            p[c] = 0
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0)

    # 互动强度：投币与收藏比点赞"贵"，权重给高，避免纯播放量决定热度
    p["inter"] = (p["like"] + p["favorite"] * 2 + p["danmaku"] * 1.5
                  + p["reply"] * 2 + p["coin"] * 2)
    p["view_lg"] = np.log10(1 + p["view"])
    p["heat"] = p["view_lg"] + 0.5 * np.log10(1 + p["inter"])
    p["danmaku_rate"] = (p["danmaku"] / p["view"].replace(0, np.nan)).fillna(0) * 1000
    p["like_rate"] = (p["like"] / p["view"].replace(0, np.nan)).fillna(0) * 100
    p["dur_min"] = p["duration"] / 60.0

    sp_rows = [score_sell_points(t) for t in p["text"]]
    sp = pd.DataFrame(sp_rows, index=p.index)[SELL_LIST]
    for dim in SELL_LIST:
        p["sp_" + dim] = sp[dim]
    sp_cols = ["sp_" + d for d in SELL_LIST]
    p["sp_total"] = p[sp_cols].sum(axis=1)
    p = pd.concat([p, _share_within_row(p, sp_cols, "w_")], axis=1)
    return p.reset_index(drop=True)


def clean_danmaku(raw, videos):
    """用户端清洗：去重、去掉过短文本、挂上所属品类的卖点/动机计数。"""
    d = raw.drop_duplicates("dm_hash").copy()
    d["ctime"] = pd.to_datetime(d["ctime"], unit="s", errors="coerce")
    d = d.dropna(subset=["ctime"])
    d["msg_n"] = d["msg"].apply(normalize_text)
    # 长度 <2 的弹幕基本是单字感叹，无法投射到任何卖点
    d = d[d["msg_n"].str.len() >= 2]
    d = d.merge(videos[["bvid", "cat", "pub_month", "title"]], on="bvid", how="inner")

    d["month"] = d["ctime"].dt.strftime("%Y-%m")
    d["hour"] = d["ctime"].dt.hour
    d["weekday"] = d["ctime"].dt.dayofweek
    d["len_c"] = d["msg_n"].str.len()
    d["low"] = d["msg_n"].str.lower()

    # 弹幕模式：4=顶部固定、5=底部固定，其余为滚动
    d["dm_pos"] = np.select([d["mode"] == 4, d["mode"] == 5], ["顶部", "底部"], default="滚动")
    # 彩色弹幕要花硬币/大会员，是"付费表达"信号
    d["is_color"] = (d["color"] != 16777215).astype(int)
    d["is_big"] = (d["font"] > 25).astype(int)

    sp = pd.DataFrame([score_sell_points(t) for t in d["low"]], index=d.index)[SELL_LIST]
    for dim in SELL_LIST:
        d["c_" + dim] = sp[dim]
    mo = pd.DataFrame([score_motives(t) for t in d["low"]], index=d.index)[MOTIVE_LIST]
    for m in MOTIVE_LIST:
        d["m_" + m] = mo[m]
    return d.reset_index(drop=True)


def build_users(danmaku):
    """把弹幕折叠到用户级，并判定主要表达动机。

    动机判定有个坑：单靠"得分最高的那一项"会让人数最多的类别永远是
    词表最长的那一类。这里改成先按各动机的全样本均值做相对富集（除以均值），
    再取最大的；全零用户单独标为"未表达动机"。
    """
    g = danmaku.groupby("uid_hash").agg(
        n_dm=("dm_hash", "count"),
        n_video=("bvid", "nunique"),
        n_cat=("cat", "nunique"),
        color_ratio=("is_color", "mean"),
        big_ratio=("is_big", "mean"),
        avg_len=("len_c", "mean"),
        first=("ctime", "min"),
        last=("ctime", "max"),
        top_ratio=("dm_pos", lambda s: (s == "顶部").mean()),
    ).reset_index()

    g["main_cat"] = (danmaku.groupby("uid_hash")["cat"]
                     .agg(lambda s: s.value_counts().index[0])
                     .reindex(g["uid_hash"]).values)

    for dim in SELL_LIST:
        g["u_" + dim] = (danmaku.groupby("uid_hash")["c_" + dim].mean()
                         .reindex(g["uid_hash"]).values)
    g = pd.concat([g, _share_within_row(g, ["u_" + x for x in SELL_LIST], "sp_")], axis=1)

    for m in MOTIVE_LIST:
        g["um_" + m] = (danmaku.groupby("uid_hash")["m_" + m].mean()
                        .reindex(g["uid_hash"]).values)
    g = pd.concat([g, _share_within_row(g, ["um_" + x for x in MOTIVE_LIST], "mo_")], axis=1)

    g["tenure_d"] = (g["last"] - g["first"]).dt.days + 1
    g["active"] = np.select(
        [g["n_dm"] >= 8, g["n_dm"] >= 4, g["n_dm"] >= 2],
        ["高活跃", "中活跃", "低活跃"], default="单次")

    for m in MOTIVE_LIST:
        col = "um_" + m
        base_rate = max(g[col].mean(), 1e-9)
        g["r_" + m] = g[col] / base_rate      # 1.0 表示与全体平均持平

    rcols = ["r_" + m for m in MOTIVE_LIST]
    rs = g[rcols].clip(lower=0.05)
    g["has_motive_signal"] = g[["um_" + m for m in MOTIVE_LIST]].sum(axis=1) > 0
    g["main_motive"] = rs.idxmax(axis=1).str.replace("r_", "", regex=False)
    g.loc[~g["has_motive_signal"], "main_motive"] = NO_MOTIVE_LABEL
    g["motive_clarity"] = np.where(
        g["has_motive_signal"], (rs.max(axis=1) / rs.sum(axis=1)).round(3), np.nan)
    return g
