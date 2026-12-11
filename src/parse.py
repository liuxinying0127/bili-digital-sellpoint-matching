# -*- coding: utf-8 -*-
"""文本 → 结构化标签。

三件事：把弹幕/标题洗成可比对的文本、判品类、把文本投射到卖点与动机两个坐标上。
所有函数都是纯函数（不读文件、不写文件），可以单独 import 出来试。
"""
import re

from dictionary import (
    CATEGORY_RULES,
    DIGITAL_TNAMES,
    MOTIVE_SIGNALS,
    SELL_POINTS,
)

RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_AT = re.compile(r"@[\w\-\u4e00-\u9fa5]{1,20}")
RE_EMOJI = re.compile(r"\[[^\[\]]{1,10}\]")      # B站表情码形如 [妙啊]
RE_REPEAT = re.compile(r"(.)\1{4,}")             # "哈哈哈哈哈" 压成 "哈哈"


def normalize_text(s):
    """去掉表情码、@、链接，压掉连续重复字符。

    连续重复必须压：弹幕里"好好好好好"会把"好看"这类词表命中数放大好几倍，
    让一条刷屏弹幕在构成比里占掉不该有的权重。
    """
    if not isinstance(s, str):
        return ""
    s = RE_EMOJI.sub("", s)
    s = RE_AT.sub("", s)
    s = RE_URL.sub("", s)
    s = RE_REPEAT.sub(r"\1\1", s)
    return re.sub(r"\s+", " ", s).strip()


def count_hits(text, words):
    """词表中出现在 text 里的词数（每个词最多计 1 次）。"""
    return sum(1 for w in words if w in text)


def assign_category(text, tname=None):
    """按命中次数最多的品类规则归类；都命不中时看分区是否属数码。

    返回 None 表示"不是数码内容"——宁可丢样本，也不要让它进兜底类，
    否则"数码综合"会吸走大量杂项，把品类构成比搅浑。
    """
    best, best_score = None, 0
    for name, pattern in CATEGORY_RULES:
        score = len(re.findall(pattern, text, flags=re.I))
        if score > best_score:
            best, best_score = name, score
    if best:
        return best

    from dictionary import NON_DIGITAL_PAT
    if tname in DIGITAL_TNAMES and re.search(
            r"数码|开箱|测评|评测|科技|硬件|黑科技|产品|参数|配置|新品|上手|买|入手|"
            r"性价比|升级|换机|发布会", text, flags=re.I):
        if re.search(NON_DIGITAL_PAT, text):
            return None
        return "数码综合"
    return None


def score_sell_points(text):
    """把一个文本映射成 8 维卖点的命中计数。"""
    return {dim: count_hits(text, words) for dim, words in SELL_POINTS.items()}


def score_motives(text):
    """给 6 类动机打分：强信号 2 分、弱信号 1 分。

    强/弱分开是为了让"跑分多少帧"压过"这个配置怎么样"——前者是明确的
    参数求证，后者可能只是随口一问。
    """
    out = {}
    for name, (strong, weak) in MOTIVE_SIGNALS.items():
        out[name] = 2 * count_hits(text, strong) + count_hits(text, weak)
    return out


def dominant_motive(motive_counts):
    """取动机得分最高的一项；全为 0 时返回"未表达动机"。"""
    from dictionary import NO_MOTIVE_LABEL

    total = sum(motive_counts.values())
    if total <= 0:
        return NO_MOTIVE_LABEL, 0.0
    best = max(motive_counts.items(), key=lambda kv: kv[1])
    return best[0], best[1] / total
