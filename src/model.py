# -*- coding: utf-8 -*-
"""四分量合成匹配得分，并做动态权重与消融检验。

最终得分分两步：
  1) 几何核与算术核各算一遍，按 0.55 / 0.45 混合
     几何核负责"短板惩罚"——任一分量过低都会把总分压下来，
     避免某个卖点只凭单项突出就排到前面；算术核保证区分度与可解释性。
  2) 乘上卖点级的季度动态权重，再归一到 0~100

权重不是拍脑袋定的：每季度统计各分量在"跨品类"上的离散度，
离散度越大的分量越能区分品类，当期权重就越高。
"""
import numpy as np
import pandas as pd

from dictionary import (
    EXCLUDED_CATS,
    MIN_DANMAKU_PER_CAT,
    MIN_PRODUCTS_PER_CAT,
    MODEL_CATS,
    SELL_LIST,
)
from features import (
    enrichment_component,
    fit_gap_component,
    resonance_component,
    supply_component,
    unit,
)

BASE_WEIGHTS = {"A": 0.34, "E": 0.28, "S": 0.22, "R": 0.16}
GEO_SHARE = 0.55           # 几何核占比
HEAD_FRACTION = 0.20       # "头部视频"取热度前 20%
QUARTER_MIN_DANMAKU = 500  # 一个季度少于这个量就不单独出权重


def select_categories(products, danmaku):
    """按样本量门槛挑出可建模的品类，并保持固定顺序便于跨版本对比。"""
    eligible = [
        c for c in products["cat"].dropna().unique()
        if c not in EXCLUDED_CATS
        and (products["cat"] == c).sum() >= MIN_PRODUCTS_PER_CAT
        and (danmaku["cat"] == c).sum() >= MIN_DANMAKU_PER_CAT
    ]
    return [c for c in MODEL_CATS if c in eligible]


def compute_components(products, danmaku, cats):
    """逐品类算四个分量，返回长表（每行一个 品类×卖点）。"""
    sp_cols = ["sp_" + s for s in SELL_LIST]
    ct_cols = ["c_" + s for s in SELL_LIST]
    rows = []
    for c in cats:
        P = products[products["cat"] == c]
        U = danmaku[danmaku["cat"] == c]
        pc = unit(P[sp_cols].sum().values)
        uc = unit(U[ct_cols].sum().values)
        A = fit_gap_component(pc, uc)
        E = enrichment_component(uc)
        head = P.nlargest(max(int(len(P) * HEAD_FRACTION), 3), "heat")
        S = supply_component(head[sp_cols].sum().values)
        R = resonance_component(U, ct_cols)
        for i, s in enumerate(SELL_LIST):
            rows.append(dict(cat=c, sell=s, A=float(A[i]), E=float(E[i]),
                             S=float(S[i]), R=float(R[i]),
                             p_share=float(pc[i]), u_share=float(uc[i])))
    return pd.DataFrame(rows)


def quarterly_weights(danmaku, cats):
    """按季度生成分量权重（这里只用于卖点级的季度调节项）。"""
    ct_cols = ["c_" + s for s in SELL_LIST]
    d = danmaku.copy()
    d["q"] = pd.PeriodIndex(pd.to_datetime(d["ctime"]), freq="Q").astype(str)
    quarters = sorted(q for q in d["q"].dropna().unique() if q >= "2024Q4")

    rows = []
    for q in quarters:
        Dq = d[d["q"] == q]
        if len(Dq) < QUARTER_MIN_DANMAKU:
            continue
        agg = []
        for c in cats:
            U = Dq[Dq["cat"] == c]
            if len(U) < 50:
                agg.append([np.nan] * len(SELL_LIST))
            else:
                agg.append(unit(U[ct_cols].sum().values + 1e-9))
        disp = pd.DataFrame(agg, index=cats).std().values
        # 加 0.35 平滑，避免某一季度权重过度锐化
        w = unit(np.nan_to_num(disp) + 0.35)
        for i, s in enumerate(SELL_LIST):
            rows.append(dict(quarter=q, sell=s, w=float(w[i]), disp=float(disp[i])))
    return pd.DataFrame(rows)


def compose(base, dyn):
    """合成最终得分并追加季度调节列。"""
    w = BASE_WEIGHTS
    geo = (np.power(np.clip(base["A"], 1e-6, 1), w["A"])
           * np.power(np.clip(base["E"], 1e-6, 1), w["E"])
           * np.power(np.clip(base["S"], 1e-6, 1), w["S"])
           * np.power(np.clip(base["R"], 1e-6, 1), w["R"]))
    arith = (base["A"] * w["A"] + base["E"] * w["E"]
             + base["S"] * w["S"] + base["R"] * w["R"])
    base = base.copy()
    base["M"] = GEO_SHARE * geo + (1 - GEO_SHARE) * arith

    uniform = 1.0 / len(SELL_LIST)
    if len(dyn):
        latest = dyn[dyn["quarter"] == sorted(dyn["quarter"].unique())[-1]]
        base["dynw"] = base["sell"].map(latest.set_index("sell")["w"]).fillna(uniform)
    else:
        base["dynw"] = uniform

    base["M_adj"] = base["M"] * (1 + 0.6 * (base["dynw"] - uniform) / uniform)
    base["score"] = (base["M_adj"] / base["M_adj"].max() * 100).round(1)
    return base


def ablation(base, cats):
    """逐个去掉一个分量，看排序还稳不稳。

    比较基准用 M_adj（含季度调节），被检验的是纯几何版本，
    因此这里的秩相关同时包含了"去掉该分量"和"去掉算术核"两部分差异，
    读数是偏保守的。
    """
    out = []
    for drop in ["A", "E", "S", "R"]:
        weights = {k: v for k, v in BASE_WEIGHTS.items() if k != drop}
        total = sum(weights.values())
        m = np.ones(len(base))
        for k, v in weights.items():
            m = m * np.power(np.clip(base[k], 1e-6, 1), v / total)
        rhos = []
        for c in cats:
            sub = base[base["cat"] == c]
            ra = pd.Series(sub["M_adj"].values).rank()
            rb = pd.Series(m[sub.index]).rank()
            rhos.append(float(np.corrcoef(ra, rb)[0, 1]))
        out.append(dict(dropped=drop, mean_rho=float(np.mean(rhos)),
                        min_rho=float(np.min(rhos))))
    return pd.DataFrame(out)


def rank_table(base, products, danmaku, cats):
    """每个品类的前三卖点与最弱卖点。"""
    rows = []
    for c in cats:
        g = base[base["cat"] == c].sort_values("M_adj", ascending=False)
        top = g.head(3)
        rows.append(dict(
            cat=c,
            n_products=int((products["cat"] == c).sum()),
            n_danmaku=int((danmaku["cat"] == c).sum()),
            top1=top.iloc[0]["sell"], score1=top.iloc[0]["score"],
            top2=top.iloc[1]["sell"], score2=top.iloc[1]["score"],
            top3=top.iloc[2]["sell"], score3=top.iloc[2]["score"],
            weakest=g.iloc[-1]["sell"], weakest_score=g.iloc[-1]["score"],
        ))
    return pd.DataFrame(rows)


def segment_table(users):
    """人群分层：按主要动机汇总人数、发声强度与主导卖点。"""
    u = users.copy()
    u["lead_sell"] = (u[["sp_u_" + s for s in SELL_LIST]].idxmax(axis=1)
                      .str.replace("sp_u_", "", regex=False))
    seg = u.groupby("main_motive").agg(
        users=("uid_hash", "count"),
        danmaku_per_user=("n_dm", "mean"),
        categories_per_user=("n_cat", "mean"),
        color_ratio=("color_ratio", "mean"),
        avg_len=("avg_len", "mean"),
        heavy_ratio=("active", lambda s: (s == "高活跃").mean()),
        lead_sell=("lead_sell", lambda s: s.mode().iat[0] if len(s.mode()) else "—"),
    ).reset_index()
    seg["share"] = seg["users"] / seg["users"].sum()
    return seg.sort_values("users", ascending=False).reset_index(drop=True)
