#!/usr/bin/env python3
"""阶段 1-A 防坑补强 A：确定性净化《拆词名单.tsv》并输出净化名单与逐条清洗审计表。

三步净化规则：
1. 规则 ①（RULE1_AA_REDUPLICATION）：删除全部二字 AA 叠词（len(w) == 2 and w[0] == w[1]，保护「等等/看看/谢谢/狗狗」等）；
2. 规则 ②（RULE2A_FIX_SHIYI / RULE2B_FIX_GREEDY_XYI）：将 a == "是一"（及同类贪心伪前缀 "有一/每一/另一/下一/上一/哪一/这一/那一/新一"）
   且 "一" + b 在受控词表内的条目修正为 X + 一Y（如「是一个 -> 是 + 一个」「是一种 -> 是 + 一种」）；
3. 规则 ③（RULE3A_MANDATORY_25 / RULE3B_TOP3000_MANUAL_AUDIT）：删除必保整词前词、双字原子名词及前 3,000 行人工复核审出的
   专有名词/品牌地名、多字错切词与不可拆原子词，保留全部真短语（第 1 档 0.8）与真动宾/主谓短搭配（第 2 档 0.3）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

# 贪心切出的非词伪前缀（注：「这一/那一」在「这一领域/这一阶段」中本身是合法指示词，不在此列）
GREEDY_YI_PREFIXES = frozenset({
    "是一", "有一", "每一", "另一", "下一", "上一", "哪一", "新一",
})

# 方案与派单强制要求保护的 25 个整词前词与原子名词
MANDATORY_PROTECTED_25 = frozenset({
    "对不起", "不好意思", "没关系", "生日", "恭喜",
    "账号", "教育", "数量", "迟到", "视频",
    "时评", "抖音", "软件", "红包", "优惠券",
    "项目", "价格", "国际", "应用", "国家",
    "大家", "小说", "人才", "商品", "主题",
})

# 前 3,000 行逐行人工审校 + 核心整词联想前词/专名额外剔除集（按语用类别归档原因，零评测题特化）
TOP3000_EXTRA_BY_REASON: dict[str, tuple[str, ...]] = {
    "整词联想高频连词与礼貌问候词及必检前词保护": (
        "但是", "可是", "因此", "不过", "从而", "乃至", "反而", "于是",
        "你在", "你好", "再见", "请问", "晚安",
    ),
    "前3000行品牌机构与地理专有名词保护": (
        "百度", "华为", "京东", "英超", "中共", "拼多多", "三星", "快手", "美的", "美联储",
        "成都", "山东", "四川", "天津", "河南", "海南", "澳门", "云南", "湖北", "湖南",
        "河北", "福建", "长江", "贵州", "山西", "三国", "江南", "内蒙古", "越南", "西藏",
    ),
    "多字词边界错切或粘连成语及核心专名保护": (
        "不锈钢", "至关重要", "物联网", "公众号", "大额存单", "元宇宙", "必不可少",
        "称之为", "玻璃钢", "与众不同", "一对一", "机动车",
    ),
    "前3000行不可拆双字原子名词保护": (
        "职业", "位置", "行为", "类型", "方向", "事件", "性能", "东西", "官网", "电话",
        "手游", "道路", "剧情", "身份", "人生", "版本", "语言", "尺寸", "家长", "高校",
        "美食", "小区", "小学", "目的", "作者", "外观", "地址", "种类", "代码", "原料",
        "名称", "福利", "家居", "电源", "梦想", "步骤", "选项", "级别", "指南", "难题",
        "少年", "场所", "地点", "路线", "成员", "定义", "天气", "房间", "单元", "老人",
        "导演", "乡村", "高中", "主任", "业主", "民族", "中文", "难度", "日期", "规格",
        "事故", "库存", "信用", "周期", "快递", "车间", "门店", "物业", "市民", "美女",
        "年龄", "窗口", "家人", "文档", "本科", "歌曲", "院校", "节日", "现金", "道具",
        "颗粒", "少女", "站点", "样品", "型号", "类别", "病人", "列表", "节点", "头发",
        "文本", "通讯", "性质", "学历", "事项", "英文", "校长", "门窗", "目录", "买家",
        "风水", "长度", "面板", "副本", "网红", "风机", "小镇", "逻辑", "展会", "灯光",
        "锅炉", "园林", "院长", "顾问", "食材", "板材", "常识", "工会", "要点", "热点",
        "重量", "详情", "次数", "江湖", "包裹", "分子", "职责", "美术", "新年", "书记",
        "首页", "轮胎", "车主", "职位", "女神", "分数", "美元", "功率", "幼儿", "精度",
        "白酒", "电压", "党史", "行程", "春天", "网址", "内存", "句子", "奶茶", "男生",
        "港口", "品类", "法治", "海报", "光学", "权威", "主人", "样本", "事实", "啤酒",
        "队长", "火锅", "周末", "支部", "书法", "百姓", "套餐", "医保", "天空", "支架",
        "心灵", "初中", "大地", "水分", "密度", "门口", "星座", "路面", "菜单", "商会",
        "岁月", "面料", "合约", "钱包", "酒吧", "班级", "部长", "五金", "条款", "学者",
        "小白", "煤矿", "王国", "首都", "真相", "街头", "美学", "屋顶", "王者", "国民",
        "宝石", "天才", "吉祥", "情景", "金钱", "笔记", "灵芝", "子女", "邮箱", "体积",
        "门票", "太空", "人间", "剧本", "场合", "委员", "会长", "车站", "车身", "鲜花",
        "高峰", "手指", "套路", "外卖", "头像", "图纸", "胚胎", "迷你", "雨水", "日记",
        "总监", "薄膜", "废水", "姓名", "简历", "奖项", "热水", "乡镇", "少儿", "欲望",
        "期刊", "天使", "部落", "音响", "风暴", "歌手", "脚本", "眼镜", "饭店", "小吃",
        "国王", "战队", "皮带", "店面", "家乡", "女王", "军团", "美景", "子宫", "情怀",
        "职能", "空白", "编剧", "梦幻", "硬度", "几何", "缺点", "市区", "学问", "时长",
        "夏日", "卡车", "实木", "卡通",
    ),
}


def build_extra_reason_map() -> dict[str, str]:
    out: dict[str, str] = {}
    for reason, words in TOP3000_EXTRA_BY_REASON.items():
        for w in words:
            if w in MANDATORY_PROTECTED_25:
                raise ValueError(f"额外剔除集与必保 25 词重复: {w}")
            if w in out:
                raise ValueError(f"额外剔除集内部重复: {w}")
            out[w] = reason
    return out


EXTRA_PROTECTED_REASON = build_extra_reason_map()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def curate_split_entries(
    raw_lines: list[str],
    vocab_set: set[str],
) -> tuple[list[str], list[str], dict[str, object]]:
    """对拆词名单原始行执行确定性三步净化，返回 (净化后TSV行, 审计TSV行, 统计摘要)。"""
    curated_lines: list[str] = []
    audit_lines: list[str] = [
        "row_no\tword\told_a\told_b\ttier\tlog10_prob\taction\trule_id\tnew_a\tnew_b\treason"
    ]

    raw_entry_count = 0
    kept_tier1 = 0
    kept_tier2 = 0
    removed_rule1_aa = 0
    rewritten_rule2a_shiyi = 0
    rewritten_rule2b_xyi = 0
    removed_rule3a_mandatory = 0
    removed_rule3b_extra = 0
    removed_rule3b_in_top3000: list[dict[str, object]] = []
    removed_rule3a_hit_words: list[str] = []

    for ln in raw_lines:
        s = ln.rstrip("\r\n")
        if not s:
            continue
        if s.startswith("#"):
            curated_lines.append(s)
            continue

        raw_entry_count += 1
        row_no = raw_entry_count
        cols = s.split("\t")
        if len(cols) < 4:
            raise ValueError(f"第 {row_no} 行列数不足 4 列: {s!r}")
        word, a, b, tier = cols[0], cols[1], cols[2], cols[3]
        score = cols[4] if len(cols) >= 5 else ""
        if a + b != word:
            raise ValueError(f"第 {row_no} 行原始拼接不一致: {word} != {a} + {b}")
        if tier not in ("1", "2"):
            raise ValueError(f"第 {row_no} 行档位非法: {tier!r}")

        # 规则 ①：删除全部二字 AA 叠词
        if len(word) == 2 and word[0] == word[1]:
            removed_rule1_aa += 1
            audit_lines.append(
                f"{row_no}\t{word}\t{a}\t{b}\t{tier}\t{score}\tDELETE\tRULE1_AA_REDUPLICATION\t\t\t二字AA叠词保护"
            )
            continue

        # 规则 ③：删除必保 25 词及前 3,000 行人工复核不可拆词
        if word in MANDATORY_PROTECTED_25:
            removed_rule3a_mandatory += 1
            removed_rule3a_hit_words.append(word)
            audit_lines.append(
                f"{row_no}\t{word}\t{a}\t{b}\t{tier}\t{score}\tDELETE\tRULE3A_MANDATORY_25\t\t\t方案强制必保整词前词或双字原子名词"
            )
            continue

        if word in EXTRA_PROTECTED_REASON:
            removed_rule3b_extra += 1
            reason = EXTRA_PROTECTED_REASON[word]
            if row_no <= 3000:
                removed_rule3b_in_top3000.append({
                    "row_no": row_no,
                    "word": word,
                    "old_split": f"{a}+{b}",
                    "tier": tier,
                    "reason": reason,
                })
            audit_lines.append(
                f"{row_no}\t{word}\t{a}\t{b}\t{tier}\t{score}\tDELETE\tRULE3B_TOP3000_MANUAL_AUDIT\t\t\t{reason}"
            )
            continue

        # 规则 ②：修正 a == "是一"（及同类 X一 贪心伪前缀）且 "一" + b 在词表内的单字量词/「方面」条目为 X + 一Y
        new_a, new_b = a, b
        if (
            a in GREEDY_YI_PREFIXES
            and (len(b) == 1 or b == "方面")
            and ("一" + b) in vocab_set
            and (not vocab_set or a[0] in vocab_set)
        ):
            new_a = a[0]
            new_b = "一" + b
            if new_a + new_b != word:
                raise AssertionError(f"修正后拼接不一致: {word} != {new_a} + {new_b}")
            if a == "是一":
                rewritten_rule2a_shiyi += 1
                rule_id = "RULE2A_FIX_SHIYI"
                reason = "修正是一+X贪心错切为是+一X"
            else:
                rewritten_rule2b_xyi += 1
                rule_id = "RULE2B_FIX_GREEDY_XYI"
                reason = "修正X一+Y贪心伪前缀错切为X+一Y"
            audit_lines.append(
                f"{row_no}\t{word}\t{a}\t{b}\t{tier}\t{score}\tREWRITE\t{rule_id}\t{new_a}\t{new_b}\t{reason}"
            )

        out_cols = [word, new_a, new_b, tier] + ([score] if len(cols) >= 5 else [])
        curated_lines.append("\t".join(out_cols))
        if tier == "1":
            kept_tier1 += 1
        else:
            kept_tier2 += 1

    kept_total = kept_tier1 + kept_tier2
    removed_total = removed_rule1_aa + removed_rule3a_mandatory + removed_rule3b_extra
    if kept_total + removed_total != raw_entry_count:
        raise AssertionError("条目守恒校验失败")

    summary = {
        "raw_entry_count": raw_entry_count,
        "curated_entry_count": kept_total,
        "curated_tier1_phrase_count": kept_tier1,
        "curated_tier2_rest_count": kept_tier2,
        "removed_total_count": removed_total,
        "removed_rule1_aa_count": removed_rule1_aa,
        "removed_rule3a_mandatory25_hit_count": removed_rule3a_mandatory,
        "removed_rule3a_mandatory25_hit_words": removed_rule3a_hit_words,
        "removed_rule3a_mandatory25_absent_in_raw": sorted(MANDATORY_PROTECTED_25 - set(removed_rule3a_hit_words)),
        "removed_rule3b_extra_total_count": removed_rule3b_extra,
        "removed_rule3b_top3000_count": len(removed_rule3b_in_top3000),
        "removed_rule3b_top3000_items": removed_rule3b_in_top3000,
        "rewritten_total_count": rewritten_rule2a_shiyi + rewritten_rule2b_xyi,
        "rewritten_rule2a_shiyi_count": rewritten_rule2a_shiyi,
        "rewritten_rule2b_xyi_count": rewritten_rule2b_xyi,
    }
    return curated_lines, audit_lines, summary


def verify_curated_contracts(curated_lines: list[str]) -> None:
    """强校验核心负例 100% 剔除、是一+X 100% 扶正、真短语与真短搭配 100% 保留。"""
    cmap: dict[str, tuple[str, str, str]] = {}
    for ln in curated_lines:
        if not ln or ln.startswith("#"):
            continue
        w, a, b, tier = ln.split("\t")[:4]
        if a + b != w:
            raise RuntimeError(f"净化后拼接错误: {w} != {a} + {b}")
        cmap[w] = (a, b, tier)

    must_absent = (
        set(MANDATORY_PROTECTED_25)
        | {
            "等等", "看看", "谢谢", "狗狗", "常常", "人人", "说说", "试试",
            "但是", "于是", "你在", "晚安", "大额存单", "公众号", "华为", "机动车",
        }
    )
    leaked = sorted(w for w in must_absent if w in cmap)
    if leaked:
        raise RuntimeError(f"不可拆保护词泄漏至净化名单: {leaked}")

    must_rewritten = {
        "是一个": ("是", "一个", "1"),
        "是一种": ("是", "一种", "1"),
        "是一家": ("是", "一家", "1"),
        "是一名": ("是", "一名", "1"),
        "有一个": ("有", "一个", "1"),
    }
    for w, exp in must_rewritten.items():
        if cmap.get(w) != exp:
            raise RuntimeError(f"规则 ② 修正断言失败 {w}: 期望 {exp}, 实际 {cmap.get(w)}")

    must_kept = {
        "生日快乐": ("生日", "快乐", "1"),
        "充电宝": ("充电", "宝", "1"),
        "二维码": ("二维", "码", "1"),
        "去公园": ("去", "公园", "1"),
        "明天早上": ("明天", "早上", "1"),
        "但是我": ("但是", "我", "1"),
        "吃饭": ("吃", "饭", "2"),
        "喝水": ("喝", "水", "2"),
        "打电话": ("打", "电话", "2"),
        "打球": ("打", "球", "2"),
        "发红包": ("发", "红包", "2"),
        "祝你": ("祝", "你", "2"),
        "我爱": ("我", "爱", "2"),
    }
    for w, exp in must_kept.items():
        if cmap.get(w) != exp:
            raise RuntimeError(f"真短语/真短搭配保留断言失败 {w}: 期望 {exp}, 实际 {cmap.get(w)}")


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _ensure_utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-split-list", type=Path, required=True, help="原始拆词名单.tsv 路径")
    ap.add_argument("--vocab-file", type=Path, required=True, help="受控词表 allowed_vocab_v2.txt 路径")
    ap.add_argument("--out-dir", type=Path, required=True, help="仓外输出目录（如 zc-deps-build/stage1_lm_1219）")
    ap.add_argument("--copy-raw", action="store_true", help="同时归档原始名单副本至输出目录并记录 SHA-256")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab_set = set(args.vocab_file.read_text(encoding="utf-8").splitlines())
    raw_lines = args.raw_split_list.read_text(encoding="utf-8").splitlines()

    curated_lines, audit_lines, summary = curate_split_entries(raw_lines, vocab_set)
    verify_curated_contracts(curated_lines)

    curated_path = args.out_dir / "split_list_curated.tsv"
    audit_path = args.out_dir / "split_list_audit.tsv"
    report_path = args.out_dir / "split_list_curation_report.json"

    curated_path.write_text("\n".join(curated_lines) + "\n", encoding="utf-8", newline="\n")
    audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8", newline="\n")

    raw_archive_sha = None
    if args.copy_raw:
        raw_copy_path = args.out_dir / "split_list_raw.tsv"
        if args.raw_split_list.resolve() != raw_copy_path.resolve():
            shutil.copy2(args.raw_split_list, raw_copy_path)
        raw_archive_sha = sha256_file(raw_copy_path)

    full_report = {
        "raw_split_list_bytes": args.raw_split_list.stat().st_size,
        "raw_split_list_sha256": sha256_file(args.raw_split_list),
        "archived_raw_copy_sha256": raw_archive_sha,
        "curated_split_list_bytes": curated_path.stat().st_size,
        "curated_split_list_sha256": sha256_file(curated_path),
        "audit_tsv_bytes": audit_path.stat().st_size,
        "audit_tsv_sha256": sha256_file(audit_path),
        **summary,
    }
    report_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        k: v for k, v in full_report.items() if k != "removed_rule3b_top3000_items"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
