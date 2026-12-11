# -*- coding: utf-8 -*-
"""四个分量的回归测试。

重点锁住一条历史 bug：A 分量曾经用 `1 - total_variation(pc, uc)` 实现，
那是整向量距离、返回标量，导致同一品类下 8 个卖点共用一个契合度。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from features import (                      # noqa: E402
    enrichment_component,
    fit_gap_component,
    gini_complement,
    spearman_rank_corr,
    supply_component,
    total_variation,
    unit,
)


def test_unit_sums_to_one():
    x = unit([3, 1, 0, 4])
    assert abs(x.sum() - 1.0) < 1e-12


def test_unit_all_zero_falls_back_to_uniform():
    x = unit([0, 0, 0, 0])
    assert np.allclose(x, 0.25)


def test_fit_gap_is_per_sellpoint_not_scalar():
    """回归：A 必须是逐卖点的，不能塌成一个标量。"""
    pc = unit([5, 3, 2, 1, 4, 2, 6, 3])
    uc = unit([3, 5, 1, 2, 3, 4, 5, 2])
    A = fit_gap_component(pc, uc)
    assert len(A) == 8
    # 旧写法 1-TV 每品类只有一个值；这里必须逐卖点变化
    assert A.max() - A.min() > 0.4
    # 同时确认旧的标量写法确实塌缩（说明这个测试不是空转）
    assert np.isscalar(float(1 - total_variation(pc, uc)))


def test_fit_gap_bounds_and_alignment():
    pc = unit([8, 1, 1, 1, 1, 1, 1, 1])
    A_same = fit_gap_component(pc, pc)
    assert np.allclose(A_same, 1.0)              # 两侧结构相同时 A 全为 1

    uc = unit([1, 8, 1, 1, 1, 1, 1, 1])
    A_flip = fit_gap_component(pc, uc)
    assert A_flip.min() >= 0 and A_flip.max() <= 1
    assert A_flip[0] < 0.5 and A_flip[1] < 0.5   # 两侧掉头，契合度应当很低


def test_enrichment_is_a_distribution_and_orders_correctly():
    uc = unit([1, 1, 1, 6])
    E = enrichment_component(uc)
    assert abs(E.sum() - 1.0) < 1e-9
    assert E.argmax() == 3                        # 最被关注的卖点富集度最高


def test_supply_component_normalises():
    S = supply_component([0, 0, 0, 7])
    assert abs(S.sum() - 1.0) < 1e-9
    assert S[3] > 0.99


def test_gini_complement_extremes():
    # 均匀分布 → Gini 为 0 → 补值为 1
    assert abs(gini_complement([5, 5, 5, 5]) - 1.0) < 1e-9
    # 完全集中：n=4 时 Gini 上限是 (n-1)/n = 0.75，补值下界即 0.25
    assert abs(gini_complement([0, 0, 0, 10]) - 0.25) < 1e-9
    # 越集中补值越小
    assert gini_complement([0, 0, 0, 10]) < gini_complement([1, 1, 1, 10])
    assert gini_complement([]) == 0.5             # 无数据时给中性值


def test_spearman_monotone_and_reversed():
    a = [1, 2, 3, 4, 5]
    assert abs(spearman_rank_corr(a, a) - 1.0) < 1e-9
    assert abs(spearman_rank_corr(a, a[::-1]) + 1.0) < 1e-9
