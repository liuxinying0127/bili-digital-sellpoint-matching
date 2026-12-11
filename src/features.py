# -*- coding: utf-8 -*-
"""四个匹配分量的定义。

每个分量只回答一个问题，互相不替代：
  A 契合度 —— 商家讲的与用户议的，是不是同一批卖点
  E 富集度 —— 这个卖点是否显著高于本品类平均水平
  S 供给力 —— 头部的流量位是否真的在讲这个卖点
  R 共鸣度 —— 是普遍诉求，还是靠单个爆款撑起来

全部是纯函数，输入 ndarray/DataFrame，返回 ndarray。
"""
import numpy as np


def unit(x):
    """归一化成和为 1 的构成比；全零时退化为均匀分布。"""
    x = np.asarray(x, dtype=float)
    s = x.sum()
    return x / s if s > 0 else np.full_like(x, 1.0 / len(x))


def total_variation(p, q):
    """总变差距离，取值 0~1。保留它主要是为了做单测对照。"""
    return 0.5 * np.abs(np.asarray(p, dtype=float) - np.asarray(q, dtype=float)).sum()


def fit_gap_component(pc, uc):
    """A：逐卖点的供需契合度。

    注意这里不能写成 1 - TV(pc, uc)。TV 是对整条向量求距离、返回一个标量，
    结果会让同一品类下的 8 个卖点共用一个契合度——分数看上去正常，
    但卖点级排序完全丧失区分力（实测唯一值个数 = 1）。

    正确做法是逐卖点度量"它在本品类内的相对结构位置"：
    两侧各自除以本次最大值做同尺度化，再用 1-|Δ| 度量。
    """
    pc = np.asarray(pc, dtype=float)
    uc = np.asarray(uc, dtype=float)
    pmax = pc.max() if pc.max() > 0 else 1.0
    umax = uc.max() if uc.max() > 0 else 1.0
    return 1.0 - np.abs(pc / pmax - uc / umax)


def enrichment_component(uc, beta=2.2):
    """E：关注富集度。占比相对品类均值的倍数，经 softmax 锐化。"""
    uc = np.asarray(uc, dtype=float)
    mean = uc.mean()
    ratio = uc / mean if mean > 0 else np.ones_like(uc)
    z = ratio * beta
    e = np.exp(z - z.max())
    return e / e.sum()


def supply_component(head_counts, eps=1e-9):
    """S：头部视频的内容供给力。head_counts 为头部视频各卖点的命中数之和。"""
    return unit(np.asarray(head_counts, dtype=float) + eps)


def gini_complement(x):
    """1 - 基尼系数：越接近 1 说明越"人人有份"，越接近 0 说明越集中于少数样本。

    用来判断某个卖点的讨论是普遍诉求还是单点爆款。
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.5
    cum = np.cumsum(x)
    g = (n + 1 - 2 * np.sum(cum) / cum[-1]) / n
    return float(np.clip(1 - g, 0, 1))


def resonance_component(danmaku, cols, video_col="bvid"):
    """R：人群共鸣度。逐卖点计算它在各视频间弹幕分布的弥散程度。"""
    return np.array([gini_complement(danmaku.groupby(video_col)[c].sum().values)
                     for c in cols])


def spearman_rank_corr(a, b):
    """排序稳定性用：斯皮尔曼秩相关（无 scipy 依赖的两列版本）。"""
    ra = np.asarray(a).argsort().argsort().astype(float)
    rb = np.asarray(b).argsort().argsort().astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float(ra.dot(rb) / denom) if denom > 0 else 0.0
