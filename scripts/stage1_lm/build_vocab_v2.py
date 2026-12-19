#!/usr/bin/env python3
"""阶段 1-A v2 精简高质词表（allowed_vocab_v2.txt）与防塌缩口语先验（lex1_v2.tsv）构建器。

解决 v1 两项根因：
1. 词表瘦身与拆透明粘连：保留 zc_lexicon + zc_spoken_lexicon + zc_cuoyin + 133 过审新词，剔除仅在 zc_harmony_lexicon 的医药专词与 sc.dict 低频噪音，移除透明语法粘连词释放 2-gram 预算。
2. 冷启动口语先验修复：融合 RIME-LMDG (jichu + 单字折算 zi) 与 SUBTLEX-CH 真实词频，避免「好+的」单字极高先验在 Pass-1 切碎「好的/我的/你的/我不/你不」等双字核心口语词。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

PROTECTED_WORDS = frozenset({
    "不好意思", "生日快乐", "新年快乐", "大额存单", "公众号", "我想想",
    "好的", "我的", "你的", "他的", "她的", "我不", "你不", "谢谢", "我想",
    "你好", "你在", "干嘛", "祝你", "下次", "再见", "明天见", "马上到",
})

EXPLICIT_TRANSPARENT_GLUE = frozenset({
    "我们的", "你们的", "他们的", "她们的", "咱们的", "自己的", "大家的", "别人的",
    "什么的", "怎样的", "我想要的", "我想说的", "没有什么",
    "早上好", "晚上好", "下午好", "中午好",
    "你好吗", "你好啊", "好的吧", "好的呢", "好的呀", "好的啊", "好的啦",
})

XIEXIE_SUFFIXES = frozenset({
    "你", "您", "大家", "各位", "你们", "他", "他们", "她", "我", "亲", "啦", "了", "啊", "呀", "哦",
})

WOXIANG_NEXT_CHARS = frozenset(
    "一上下不与买了从他以你借做先养再写出分到办去发吃看说问要走跟这那给让请找"
)

MUST_VERIFY_CORE_WORDS = (
    "好的", "我的", "你的", "他的", "她的", "我不", "你不", "谢谢", "我想",
    "你好", "你在", "干嘛", "祝你", "下次", "再见", "明天见", "马上到", "大额存单", "公众号",
)


def is_transparent_glue(word: str, protected: set[str]) -> bool:
    """仅剔除 3–5 字指定透明粘连短语；严禁触碰任何 1–2 字词或受保护词/准入新词。"""
    if len(word) <= 2 or word in protected:
        return False
    if word in EXPLICIT_TRANSPARENT_GLUE:
        return True
    if 3 <= len(word) <= 4 and word.startswith("谢谢"):
        suf = word[2:]
        if suf in XIEXIE_SUFFIXES or (len(suf) == 2 and suf[0] in ("你", "您", "他", "她") and suf[1] in ("们", "啦", "了", "啊", "呀", "哦")):
            return True
    if 3 <= len(word) <= 4 and word.startswith("我想") and word[2] in WOXIANG_NEXT_CHARS:
        return True
    return False


def load_yaml_weights(yaml_path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    body = False
    with yaml_path.open("r", encoding="utf-8-sig") as f:
        for ln in f:
            if not body:
                body = ln.strip() == "..."
                continue
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split("\t")
            if len(cols) >= 2:
                w = cols[0].strip()
                wt = int(cols[2]) if len(cols) >= 3 and cols[2].isdigit() else 1
                out[w] = out.get(w, 0) + wt
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harmony-tools", type=Path, required=True)
    ap.add_argument("--harmony-libime-data", type=Path, required=True)
    ap.add_argument("--spoken-sources", type=Path, required=True)
    ap.add_argument("--handover-dir", type=Path, required=True)
    ap.add_argument("--review-tsv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--jichu-sc-min-weight", type=int, default=150)
    ap.add_argument("--subtlex-sc-min-count", type=int, default=8)
    ap.add_argument("--token-penalty", type=float, default=2.0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.harmony_tools))
    import build_harmony_lexicon as bhl  # type: ignore
    import spoken_corpus_loader as scl  # type: ignore

    def dict_words(p: Path) -> set[str]:
        trie = bhl.ReadOnlyDATrie(bhl.zstd_decompress_dict(p.read_bytes()))
        return {w for _, w, _ in scl.iter_trie_entries(trie)}

    w_lex = dict_words(args.harmony_libime_data / "zc_lexicon.dict")
    w_spk = dict_words(args.harmony_libime_data / "zc_spoken_lexicon.dict")
    w_cuo = dict_words(args.harmony_libime_data / "zc_cuoyin.dict")
    w_har = dict_words(args.harmony_libime_data / "zc_harmony_lexicon.dict")
    w_sc = dict_words(args.harmony_libime_data / "sc.dict")

    # 读取 133 条已过审新词
    rev_lines = args.review_tsv.read_text(encoding="utf-8").splitlines()
    hdr = rev_lines[0].split("\t")
    i_w = hdr.index("word")
    i_dec = hdr.index("decision")
    i_tot = hdr.index("total_freq")
    approved_new: dict[str, int] = {}
    for ln in rev_lines[1:]:
        cols = ln.split("\t")
        if cols[i_dec] == "APPROVE_CANDIDATE":
            approved_new[cols[i_w]] = int(cols[i_tot])
    if len(approved_new) != 133:
        raise RuntimeError(f"过审新词条数预期 133，实际 {len(approved_new)}")

    core_pool = w_lex | w_spk | w_cuo | set(approved_new)
    harmony_only = w_har - core_pool

    # 读取现网 zh_CN.lm 词表
    lm_raw = (args.harmony_libime_data / "zh_CN.lm").read_bytes()
    v_start = lm_raw.find(b"<unk>\0")
    if v_start < 0:
        raise RuntimeError("现网 zh_CN.lm 未找到词表区")
    shipped_lm_vocab = {x.decode("utf-8") for x in lm_raw[v_start:].split(b"\0") if x}

    # 读取真实口语与现代词频源
    subtlex, sub_tot = scl.load_subtlex_wf(args.spoken_sources / "SUBTLEX-CH-WF.zip")
    jichu = load_yaml_weights(args.spoken_sources / "jichu.dict.yaml")
    zi = load_yaml_weights(args.spoken_sources / "zi.dict.yaml")

    old_priors: dict[str, int] = {}
    for ln in (args.handover_dir / "allowed_vocab_priors.tsv").read_text(encoding="utf-8").splitlines():
        w, _, c = ln.partition("\t")
        if w and c:
            old_priors[w] = int(c)

    # 严筛 sc.dict 补充池：BMP 基本汉字 \u4e00..\u9fff、字长 1..4、在现网 LM 词表内、排除医药专词尾池、严格由 SUBTLEX-CH / jichu / zi 支撑
    bmp_re = re.compile(r"^[\u4e00-\u9fff]{1,4}$")
    sc_extra = {
        w for w in (w_sc - core_pool - harmony_only)
        if bmp_re.match(w)
        and w in shipped_lm_vocab
        and (
            (w in subtlex and subtlex[w][0] >= args.subtlex_sc_min_count)
            or jichu.get(w, 0) >= args.jichu_sc_min_weight
            or (len(w) == 1 and zi.get(w, 0) >= 10)
        )
    }

    protected_all = set(PROTECTED_WORDS) | set(approved_new)
    raw_union = core_pool | sc_extra
    removed_glue = sorted(w for w in raw_union if is_transparent_glue(w, protected_all))
    vocab_v2 = sorted(
        w for w in raw_union
        if w not in removed_glue
        and w not in ("<s>", "</s>", "<unk>")
        and not any(ch.isspace() for ch in w)
    )
    vocab_set = set(vocab_v2)

    # 强校验所有核心必检词与 133 条新词 100% 在 vocab_v2 中，且无任何 <=2 字词被删
    if any(len(w) <= 2 for w in removed_glue):
        raise RuntimeError(f"误删 <=2 字词: {[w for w in removed_glue if len(w) <= 2]}")
    missing_core = [w for w in MUST_VERIFY_CORE_WORDS if w not in vocab_set]
    missing_new = [w for w in approved_new if w not in vocab_set]
    if missing_core or missing_new:
        raise RuntimeError(f"核心词或新词缺失: core={missing_core}, new={missing_new}")

    # 构造防塌缩真实词频先验：
    # - 单字：zi 统计的是全语料字频（含多字词内部字），折算独立成词比例 0.22，避免单字先验虚高吞噬双字词；
    # - 多字词：融合 jichu 现代词频、SUBTLEX-CH 影视口语词频（x1.5 口语权重）与旧先验温和兜底；
    # - 133 条新词：按挖掘真实频次等比映射并保底 >= 1500。
    sum_jichu = float(sum(jichu.values()))
    scale_sub = sum_jichu / float(sub_tot)
    scale_old = sum_jichu / float(max(1, sum(old_priors.values())))

    pseudo_counts: dict[str, int] = {}
    for w in vocab_v2:
        if len(w) == 1:
            c_zi = zi.get(w, 0) * 0.22
            c_old = old_priors.get(w, 1) * scale_old * 0.30
            cnt = int(max(1.0, c_zi if c_zi > 0 else c_old))
        elif w in approved_new:
            cnt = max(2500, int(approved_new[w] * 4.0))
        else:
            c_ji = float(jichu.get(w, 0))
            c_sub = float(subtlex[w][0]) * scale_sub * 1.5 if w in subtlex else 0.0
            c_old = float(old_priors.get(w, 1)) * scale_old * 0.25
            cnt = int(max(1.0, c_ji, c_sub, c_old))
        pseudo_counts[w] = cnt

    # 对所有核心双字口语词（zc_spoken_lexicon 非黑名单词 + 核心必检双字词）施加 Pass-1 Viterbi 不被单字切碎的数学保底：
    # segment.cc 保留整词 W=c1c2 当且仅当 P(W) > exp(-penalty) * P(c1) * P(c2)
    exp_neg_pen = math.exp(-args.token_penalty)
    total_mass = float(sum(pseudo_counts.values()))
    boosted_2char = 0
    core_2char_guard: set[str] = set()
    for w in vocab_v2:
        if len(w) == 2 and ((w in w_spk and not scl.is_safety_blocked(w)) or w in PROTECTED_WORDS):
            core_2char_guard.add(w)
            c1 = pseudo_counts.get(w[0], 1)
            c2 = pseudo_counts.get(w[1], 1)
            split_thresh = exp_neg_pen * float(c1) * float(c2) / total_mass
            need = int(split_thresh * 1.45) + 50
            if pseudo_counts[w] < need:
                total_mass += float(need - pseudo_counts[w])
                pseudo_counts[w] = need
                boosted_2char += 1
        elif len(w) == 2 and w in subtlex and subtlex[w][0] >= 15 and not scl.is_safety_blocked(w):
            core_2char_guard.add(w)

    # 写出 lex1_v2.tsv（与 lexicon_costs.py 完全同口径：-ln((cnt + 0.5) / (total + 0.5 * |V|))）
    # 先对 133 条准入新词与核心必检词检查任意真子串切分（如 2+2 切分），若被高频子词压过则抬升先验保证 Pass-1 必能切出整词
    alpha = 0.5
    denom = float(sum(pseudo_counts.values())) + alpha * float(len(vocab_v2))

    def cost_of_cnt(cnt: int) -> float:
        return -math.log((float(cnt) + alpha) / denom)

    def best_proper_split_cost(word: str) -> float:
        m = len(word)
        dp = [1e300] * (m + 1)
        dp[0] = 0.0
        for i in range(m):
            if dp[i] >= 1e299:
                continue
            for j in range(i + 1, m + 1):
                if i == 0 and j == m:
                    continue
                sub = word[i:j]
                if sub in pseudo_counts:
                    c = cost_of_cnt(pseudo_counts[sub]) + args.token_penalty
                elif j == i + 1:
                    c = 22.0 + args.token_penalty
                else:
                    continue
                if dp[i] + c < dp[j]:
                    dp[j] = dp[i] + c
        return dp[m]

    boosted_new_subsplit = 0
    for w in sorted(set(approved_new) | set(MUST_VERIFY_CORE_WORDS)):
        best_split = best_proper_split_cost(w)
        whole = cost_of_cnt(pseudo_counts[w]) + args.token_penalty
        if whole >= best_split - 0.40:
            # 反解所需计数使 whole <= best_split - 0.45
            target_cost = best_split - 0.45 - args.token_penalty
            need_cnt = int(math.exp(-target_cost) * denom) + 10
            if need_cnt > pseudo_counts[w]:
                denom += float(need_cnt - pseudo_counts[w])
                pseudo_counts[w] = need_cnt
                boosted_new_subsplit += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab_out = args.out_dir / "allowed_vocab_v2.txt"
    lex1_out = args.out_dir / "lex1_v2.tsv"
    guard_out = args.out_dir / "core_spoken_and_new_guard.txt"
    new_out = args.out_dir / "approved_new_words_133.txt"

    vocab_out.write_text("\n".join(vocab_v2) + "\n", encoding="utf-8", newline="\n")
    new_out.write_text("\n".join(sorted(approved_new)) + "\n", encoding="utf-8", newline="\n")
    guard_words = sorted(core_2char_guard | set(approved_new) | (set(MUST_VERIFY_CORE_WORDS) & vocab_set))
    guard_out.write_text("\n".join(guard_words) + "\n", encoding="utf-8", newline="\n")

    denom = float(sum(pseudo_counts.values())) + alpha * float(len(vocab_v2))
    costs1: dict[str, float] = {}
    with lex1_out.open("w", encoding="utf-8", newline="\n") as f:
        for w in vocab_v2:
            c = -math.log((float(pseudo_counts[w]) + alpha) / denom)
            costs1[w] = c
            f.write(f"{w}\t{c:.6f}\n")

    # 数学自检：核验 MUST_VERIFY_CORE_WORDS 与 133 条准入新词在 Pass-1 Viterbi 下严格胜过任意真子串切分！
    viterbi_checks: dict[str, dict[str, float]] = {}
    for w in list(MUST_VERIFY_CORE_WORDS) + sorted(approved_new):
        whole = costs1[w] + args.token_penalty
        split_c = best_proper_split_cost(w)
        margin = split_c - whole
        if w in MUST_VERIFY_CORE_WORDS:
            viterbi_checks[w] = {"whole_cost": round(whole, 4), "best_split_cost": round(split_c, 4), "margin": round(margin, 4)}
        if margin <= 0:
            raise RuntimeError(f"Pass-1 Viterbi 任意子词切分保活校验失败 {w}: whole={whole:.4f} >= split={split_c:.4f}")

    report = {
        "core_pool_size": len(core_pool),
        "harmony_only_excluded": len(harmony_only),
        "sc_extra_kept": len(sc_extra),
        "transparent_glue_removed_count": len(removed_glue),
        "transparent_glue_removed_words": removed_glue,
        "allowed_vocab_v2_count": len(vocab_v2),
        "allowed_vocab_v2_sha256": sha256_file(vocab_out),
        "lex1_v2_sha256": sha256_file(lex1_out),
        "approved_new_words_count": len(approved_new),
        "boosted_2char_spoken_in_lex1": boosted_2char,
        "boosted_new_subsplit_in_lex1": boosted_new_subsplit,
        "guard_words_count": len(guard_words),
        "must_verify_pass1_margins": viterbi_checks,
    }
    (args.out_dir / "vocab_v2_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({
        "allowed_vocab_v2_count": len(vocab_v2),
        "sc_extra_kept": len(sc_extra),
        "harmony_only_excluded": len(harmony_only),
        "transparent_glue_removed_count": len(removed_glue),
        "boosted_2char_spoken_in_lex1": boosted_2char,
        "sample_removed_glue": removed_glue[:35],
        "pass1_margins": viterbi_checks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
