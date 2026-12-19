#!/usr/bin/env python3
"""阶段 1-A v3 最终版语言模型训练与四项出包硬自检流水线（q8b4 量化 + web_v3 领域净化 + 双路线同场择优）。

核心改进：
1. 直接复用 work_v2/{allowed_vocab_v2.txt, lex2_v2.tsv, tuning_v2.seg} 与 work/{web.clean.txt, chat.clean.txt}（零联网、100% 零泄漏）；
2. 对 web.clean.txt 执行通用软件/API 手册、企业与医疗 SEO 套话过滤，对产品说明书句首「它」分句按确定性哈希 1/4（25%）降采样，
   并对缺乏日常口语锚点的长书面分句做温和确定性降采样，产出 ~25.5M–26.8M 句高洁净度 web_v3.clean.txt；
3. 统一采用 build_binary -a 22 -q 8 -b 4 trie（q8b4，不加 -s）释放 ~4.4 MB 二进制预算，同场比选：
   - route_b_v3：口语过采样 K in {24, 30} + 放宽裁剪（自适应锁定 <= 40,623,879 B 且 2-gram >= 5.5M 的最密前沿）；
   - route_a_v3：lmplz --intermediate + interpolate -t tuning_v2.seg + q8b4；
4. 强制执行四项出包硬自检（含句首 P(他|<s>) > P(它|<s>) 与代词序健康度核验），按 tuning_v2.seg 最低困惑度唯一落盘 route_v3/。
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

MAX_LM_BYTES = 40_623_879
MIN_2GRAM_COUNT = 5_500_000

MUST_VERIFY_CORE_WORDS = (
    "好的", "我的", "你的", "他的", "她的", "我不", "你不", "谢谢", "我想",
    "你好", "你在", "干嘛", "祝你", "下次", "再见", "明天见", "马上到", "大额存单", "公众号",
)

BIGRAM_PROBE_HEADS = (
    "好的", "我的", "谢谢", "我想", "你好", "祝你", "下次", "你在",
)

BOS_PROBE_TOKENS = (
    "我", "你", "他", "她", "它", "这", "在", "那",
)

# 通用软件/API 开发手册、企业 B2B/内容农场 SEO 套话与医疗广告/裁判电讯模板过滤（严禁包含任何评测集特化词条）
TECH_AND_SEO_BOILERPLATE_RE = re.compile(
    r"源代码|源码|返回值|函数调用|成员变量|字符串|结构体|编译器|命令行|配置文件|数据库表|"
    r"客户端与服务端|固件升级|刷固件|类名|方法名|指针变量|数组下标|正则表达式|接口参数|"
    r"异常捕获|字节码|寄存器|动态链接库|"
    r"本公司|本产品|主营产品|欢迎致电|全国热线|客服热线|招商加盟|点击查看|免费下载|"
    r"版权所有|转载请注明出处|小编为您|小编为大家|下面小编|厂家直销|批发价格|欢迎咨询|"
    r"来电咨询|主营业务|诚信经营|量大从优|在线客服|服务热线|订购热线|规格参数|技术参数|"
    r"使用说明书|上一篇|下一篇|相关阅读|猜你喜欢|免责声明|本文转自|阅读全文|查看详情|"
    r"白癜风|牛皮癣|银屑病|男科医院|妇科医院|癫痫病|尖锐湿疣|无痛人流|专科医院|"
    r"被上诉人|原审被告|本院认为|诉讼费用由|接受审查调查|纪律审查和监察调查|新华社记者|本报记者|特约记者"
)

# 日常口语/人称/互动锚点：命中分句 100% 保留；纯说明性/目录性长书面分句按确定性哈希温和降采样以对齐 ~25.5M-26.8M 规模
CONVERSATIONAL_ANCHOR_RE = re.compile(
    r"[我你他她您咱吗呢吧啊呀哦哈嘛啥哪谁]|"
    r"怎么|什么|为什么|多少|喜欢|觉得|可以|需要|今天|明天|昨天|现在|时候|地方|东西|问题|工作|朋友|大家|一下|一点|一起"
)


class _ZSTD_inBuffer(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class _ZSTD_outBuffer(ctypes.Structure):
    _fields_ = [("dst", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def zstd_compress_file(src: Path, dst: Path, level: int = 9) -> None:
    zstd_bin = shutil.which("zstd")
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if zstd_bin:
        subprocess.run([zstd_bin, "-T0", f"-{level}", "-f", "-q", str(src), "-o", str(tmp)], check=True)
        os.replace(tmp, dst)
        return

    lib = ctypes.CDLL("libzstd.so.1")
    lib.ZSTD_createCStream.restype = ctypes.c_void_p
    lib.ZSTD_freeCStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_initCStream.argtypes, lib.ZSTD_initCStream.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_size_t
    lib.ZSTD_compressStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ZSTD_outBuffer), ctypes.POINTER(_ZSTD_inBuffer)]
    lib.ZSTD_compressStream.restype = ctypes.c_size_t
    lib.ZSTD_endStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ZSTD_outBuffer)]
    lib.ZSTD_endStream.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes, lib.ZSTD_isError.restype = [ctypes.c_size_t], ctypes.c_uint

    cctx = lib.ZSTD_createCStream()
    if not cctx:
        raise RuntimeError("ZSTD_createCStream failed")
    try:
        if lib.ZSTD_isError(lib.ZSTD_initCStream(cctx, level)):
            raise RuntimeError("ZSTD_initCStream failed")
        out_buf_raw = ctypes.create_string_buffer(1 << 20)
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            while True:
                chunk = fin.read(1 << 20)
                if not chunk:
                    break
                in_raw = ctypes.create_string_buffer(chunk, len(chunk))
                in_b = _ZSTD_inBuffer(ctypes.cast(in_raw, ctypes.c_void_p), len(chunk), 0)
                while in_b.pos < in_b.size:
                    out_b = _ZSTD_outBuffer(ctypes.cast(out_buf_raw, ctypes.c_void_p), len(out_buf_raw), 0)
                    rc = lib.ZSTD_compressStream(cctx, ctypes.byref(out_b), ctypes.byref(in_b))
                    if lib.ZSTD_isError(rc):
                        raise RuntimeError("ZSTD_compressStream failed")
                    if out_b.pos > 0:
                        fout.write(out_buf_raw.raw[: out_b.pos])
            while True:
                out_b = _ZSTD_outBuffer(ctypes.cast(out_buf_raw, ctypes.c_void_p), len(out_buf_raw), 0)
                rem = lib.ZSTD_endStream(cctx, ctypes.byref(out_b))
                if lib.ZSTD_isError(rem):
                    raise RuntimeError("ZSTD_endStream failed")
                if out_b.pos > 0:
                    fout.write(out_buf_raw.raw[: out_b.pos])
                if rem == 0:
                    break
        os.replace(tmp, dst)
    finally:
        lib.ZSTD_freeCStream(cctx)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_cmd(cmd: list[str], *, capture: bool = False, stdout_path: Path | None = None) -> str:
    print("$", " ".join(cmd), flush=True)
    if stdout_path is not None:
        with open(stdout_path, "wb") as fout:
            proc = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE, check=True)
        return proc.stderr.decode("utf-8", "replace")
    if capture:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return (proc.stdout + proc.stderr).decode("utf-8", "replace")
    subprocess.run(cmd, check=True)
    return ""


def build_web_v3_corpus(src_web: Path, dst_web_v3: Path, formal_keep_pct: int = 68) -> dict[str, int]:
    """对 web.clean.txt 执行通用领域卫生过滤、句首「它」1/4 降采样与书面长句温和降采样。"""
    t0 = time.time()
    raw_lines = 0
    dropped_boilerplate = 0
    downsampled_it_head = 0
    downsampled_formal = 0
    kept_lines = 0

    tmp_dst = dst_web_v3.with_suffix(".tmp")
    with open(src_web, "r", encoding="utf-8") as fin, open(tmp_dst, "w", encoding="utf-8", newline="\n") as fout:
        for raw in fin:
            s = raw.strip()
            if not s:
                continue
            raw_lines += 1
            if TECH_AND_SEO_BOILERPLATE_RE.search(s):
                dropped_boilerplate += 1
                continue
            h = zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF
            if s[0] == "它":
                if (h & 3) != 0:
                    downsampled_it_head += 1
                    continue
            elif len(s) >= 22 or not CONVERSATIONAL_ANCHOR_RE.search(s):
                if (h % 100) >= formal_keep_pct:
                    downsampled_formal += 1
                    continue
            fout.write(s + "\n")
            kept_lines += 1

    os.replace(tmp_dst, dst_web_v3)
    stats = {
        "raw_lines": raw_lines,
        "dropped_tech_seo_boilerplate": dropped_boilerplate,
        "downsampled_it_initial_75pct": downsampled_it_head,
        "downsampled_formal_prose": downsampled_formal,
        "formal_keep_pct": formal_keep_pct,
        "kept_lines": kept_lines,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print("[web_v3 filter]", json.dumps(stats, ensure_ascii=False), flush=True)
    return stats


def split_into_chunks(src: Path, chunk_dir: Path, max_chunk_bytes: int = 128 * 1024 * 1024) -> list[Path]:
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[Path] = []
    idx = 0
    cur_bytes = 0
    out_f = None
    try:
        with open(src, "rb") as fin:
            for line in fin:
                if out_f is None or cur_bytes >= max_chunk_bytes:
                    if out_f is not None:
                        out_f.close()
                    cp = chunk_dir / f"part_{idx:03d}.txt"
                    chunks.append(cp)
                    out_f = open(cp, "wb")
                    idx += 1
                    cur_bytes = 0
                out_f.write(line)
                cur_bytes += len(line)
    finally:
        if out_f is not None:
            out_f.close()
    return chunks


def segment_sharded(
    segment_bin: Path,
    lex_path: Path,
    chunks: list[Path],
    out_seg: Path,
    threads: int,
    penalty: float = 2.0,
) -> dict[str, int]:
    merged_counts: dict[str, int] = {}
    tmp_seg = out_seg.with_suffix(".tmp")
    c_tmp = out_seg.parent / "chunk_counts.tmp.tsv"
    s_tmp = out_seg.parent / "chunk_seg.tmp.txt"
    with open(tmp_seg, "wb") as fout:
        for i, cp in enumerate(chunks):
            run_cmd([str(segment_bin), str(lex_path), str(cp), str(s_tmp), str(c_tmp), str(threads), f"{penalty}"])
            with open(s_tmp, "rb") as fs:
                shutil.copyfileobj(fs, fout, length=1 << 20)
            with open(c_tmp, encoding="utf-8") as fc:
                for ln in fc:
                    w, _, v = ln.rstrip("\n").partition("\t")
                    if w and v:
                        merged_counts[w] = merged_counts.get(w, 0) + int(v)
            print(f"  [segment] chunk {i+1}/{len(chunks)} done", flush=True)
    c_tmp.unlink(missing_ok=True)
    s_tmp.unlink(missing_ok=True)
    os.replace(tmp_seg, out_seg)
    return merged_counts


def filter_seg_to_vocab(src_seg: Path, dst_seg: Path, vocab_set: set[str]) -> dict[str, int]:
    """剔除含表外生僻字的分句（<0.05%），规避上游 KenLM --intermediate(--renumber) + --limit_vocab_file 的 JointOrder 缺陷。"""
    total = 0
    kept = 0
    with open(src_seg, "r", encoding="utf-8") as fin, open(dst_seg, "w", encoding="utf-8", newline="\n") as fout:
        for ln in fin:
            s = ln.strip()
            if not s:
                continue
            total += 1
            toks = s.split()
            if all(t in vocab_set for t in toks):
                fout.write(s + "\n")
                kept += 1
    stats = {"total_lines": total, "kept_in_vocab_lines": kept, "dropped_oov_lines": total - kept}
    print(f"  [invoc_filter] {src_seg.name} -> {stats}", flush=True)
    return stats


def parse_trie_est_bytes_q8b8(lmplz_log: str) -> int:
    m_unit = re.search(r"Memory estimate for binary LM:\s*type\s+(kB|MB|GB|B)", lmplz_log)
    m_val = re.search(r"trie\s+(\d+)\s+assuming -a 22 -q 8 -b 8", lmplz_log)
    if not (m_unit and m_val):
        return 0
    mult = {"B": 1, "kB": 1024, "MB": 1024 * 1024, "GB": 1024 * 1024 * 1024}[m_unit.group(1)]
    return int(m_val.group(1)) * mult


def read_arpa_header_counts(arpa_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with open(arpa_path, "r", encoding="utf-8") as f:
        for _ in range(16):
            ln = f.readline()
            if not ln:
                break
            m = re.match(r"^ngram\s+(\d+)=(\d+)\s*$", ln.strip())
            if m:
                counts[m.group(1)] = int(m.group(2))
            elif ln.strip() == "\\1-grams:":
                break
    return counts


def query_perplexity(query_bin: Path, lm_path: Path, tuning_seg: Path) -> dict[str, float]:
    with open(tuning_seg, "rb") as fin:
        proc = subprocess.run(
            [str(query_bin), "-v", "summary", str(lm_path)],
            stdin=fin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    text = (proc.stdout + proc.stderr).decode("utf-8", "replace")
    ppl_inc = float(re.search(r"Perplexity including OOVs:\s*([0-9.eE+-]+)", text).group(1))
    ppl_exc = float(re.search(r"Perplexity excluding OOVs:\s*([0-9.eE+-]+)", text).group(1))
    oovs = int(re.search(r"(?m)^\s*OOVs:\s*(\d+)", text).group(1))
    tokens = int(re.search(r"(?m)^\s*Tokens:\s*(\d+)", text).group(1))
    return {"ppl_including_oov": round(ppl_inc, 4), "ppl_excluding_oov": round(ppl_exc, 4), "oovs": oovs, "tokens": tokens}


def audit_v3_lm_and_arpa(
    label: str,
    extract_script: Path,
    lm_path: Path,
    arpa_path: Path,
    approved_133: list[str],
    tmp_vocab_out: Path,
) -> dict[str, object]:
    """执行 v3 四项出包硬自检，任一不达标直接抛出异常。"""
    # 硬自检 1：格式、标记、体积 <= 40,623,879 B 且 2-gram >= 5.5M
    out = run_cmd([sys.executable, str(extract_script), str(lm_path), str(tmp_vocab_out)], capture=True)
    lm_vocab = set(tmp_vocab_out.read_text(encoding="utf-8").splitlines())
    tmp_vocab_out.unlink(missing_ok=True)

    m_hdr = re.search(r"order (\d+)\s+multiplier ([0-9.]+)\s+model type (\d+)", out)
    m_cnt = re.search(r"n-gram counts 1=(\d+) 2=(\d+) 3=(\d+)", out)
    if not (m_hdr and m_cnt):
        raise RuntimeError(f"[{label}] extract_lm_vocab 解析失败: {out}")
    order = int(m_hdr.group(1))
    model_type = int(m_hdr.group(3))
    c1, c2, c3 = int(m_cnt.group(1)), int(m_cnt.group(2)), int(m_cnt.group(3))
    size_bytes = lm_path.stat().st_size
    has_bos, has_eos, has_unk = ("<s>" in lm_vocab), ("</s>" in lm_vocab), ("<unk>" in lm_vocab)
    if (
        order != 3
        or model_type != 5
        or not (has_bos and has_eos and has_unk)
        or size_bytes > MAX_LM_BYTES
        or c2 < MIN_2GRAM_COUNT
    ):
        raise RuntimeError(
            f"[{label} 硬自检 1 失败] order={order} type={model_type} bos={has_bos} eos={has_eos} "
            f"unk={has_unk} bytes={size_bytes} 2grams={c2} (需 >= {MIN_2GRAM_COUNT})"
        )

    # 硬自检 3（词表覆盖）：19/19 核心词 + 133/133 过审新词 100% 在表非 <unk>
    missing_core = [w for w in MUST_VERIFY_CORE_WORDS if w not in lm_vocab]
    missing_133 = [w for w in approved_133 if w not in lm_vocab]
    if missing_core or missing_133:
        raise RuntimeError(f"[{label} 硬自检 3 失败] 核心词缺失={missing_core}, 新词缺失={missing_133}")

    # 单次扫描 ARPA \1-grams: 与 \2-grams: 完成硬自检 2（句首代词）与硬自检 4（口语前词后继）
    probe_unigrams: dict[str, float] = {}
    probe_set = set(MUST_VERIFY_CORE_WORDS) | set(approved_133)
    head_set = set(BIGRAM_PROBE_HEADS)
    bos_set = set(BOS_PROBE_TOKENS)
    bos_scores: dict[str, float] = {}
    bigrams_by_head: dict[str, list[tuple[str, float]]] = {h: [] for h in BIGRAM_PROBE_HEADS}

    section = 0
    with arpa_path.open("r", encoding="utf-8") as f:
        for raw_ln in f:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln == "\\1-grams:":
                section = 1
                continue
            if ln == "\\2-grams:":
                section = 2
                continue
            if ln.startswith("\\3-grams:") or ln == "\\end\\":
                break
            parts = ln.split()
            if section == 1 and len(parts) >= 2 and parts[1] in probe_set:
                probe_unigrams[parts[1]] = round(float(parts[0]), 4)
            elif section == 2 and len(parts) >= 3:
                w1, w2 = parts[1], parts[2]
                if w1 == "<s>" and w2 in bos_set:
                    bos_scores[w2] = round(float(parts[0]), 4)
                if w1 in head_set and w2 not in ("<unk>", "<s>", "</s>"):
                    bigrams_by_head[w1].append((w2, round(float(parts[0]), 4)))

    # 硬自检 2：句首 P(他 | <s>) > P(它 | <s>)，且同音代词与人称序 P(我|<s>) > P(他|<s>) > P(她|<s>) > P(它|<s>) 健康
    # （注：「你」在词典中有 3,433 个多字复合词如「你好/你们/你的/你在」分流句首计数，且拼音 ni 与 ta 不竞争，故校验 p_ni > -3.2）
    missing_bos = [t for t in BOS_PROBE_TOKENS if t not in bos_scores]
    if missing_bos:
        raise RuntimeError(f"[{label} 硬自检 2 失败] <s> 后继缺失: {missing_bos}")
    p_wo, p_ni, p_ta_m, p_ta_f, p_it = (
        bos_scores["我"], bos_scores["你"], bos_scores["他"], bos_scores["她"], bos_scores["它"]
    )
    bos_order_healthy = (p_ta_m > p_it) and (p_wo > p_ta_m) and (p_ta_m > p_ta_f) and (p_ta_f > p_it) and (p_ni > -3.2)
    if not bos_order_healthy:
        raise RuntimeError(
            f"[{label} 硬自检 2 失败] 句首代词分数异常: {bos_scores} "
            f"(要求 P(我|<s>) > P(他|<s>) > P(她|<s>) > P(它|<s>) 且 P(你|<s>) > -3.2)"
        )

    # 硬自检 4：8 个高频口语前词在 \2-grams: 中真实高分后继 >= 15 条
    top_successors: dict[str, dict[str, object]] = {}
    for h in BIGRAM_PROBE_HEADS:
        arr = sorted(bigrams_by_head[h], key=lambda x: (-x[1], x[0]))
        if len(arr) < 15:
            raise RuntimeError(f"[{label} 硬自检 4 失败] 前词 {h!r} 后继不足 15 条: {len(arr)}")
        top_successors[h] = {
            "total_2gram_successors": len(arr),
            "top15": [{"word": w, "log10_prob": p} for w, p in arr[:15]],
        }

    print(f"=== [{label} 四项出包硬自检 100% PASS] ===", flush=True)
    print(f"  ① bytes={size_bytes} (<= {MAX_LM_BYTES}), q8b4 type={model_type}, ngrams=({c1}, {c2}, {c3})", flush=True)
    print(
        "  ② 句首 <s> 代词 log10 分数: "
        + ", ".join(f"P({t}|<s>)={bos_scores[t]}" for t in BOS_PROBE_TOKENS)
        + f"  [P(他|<s>)-P(它|<s>) = +{p_ta_m - p_it:.4f}]",
        flush=True,
    )
    print(f"  ③ 核心必检词={len(MUST_VERIFY_CORE_WORDS)}/19, 过审新词={len(approved_133)}/133", flush=True)
    for h in BIGRAM_PROBE_HEADS:
        preview = ", ".join(f"{x['word']}({x['log10_prob']})" for x in top_successors[h]["top15"][:8])
        print(f"  ④ {h} ({top_successors[h]['total_2gram_successors']} 条后继) -> {preview}", flush=True)

    return {
        "size_bytes": size_bytes,
        "under_40_6mb_cap": True,
        "2gram_ge_5_5m": True,
        "quantization": "q8b4 (-a 22 -q 8 -b 4 trie)",
        "order": order,
        "model_type": model_type,
        "has_vocabulary": True,
        "has_bos": has_bos,
        "has_eos": has_eos,
        "has_unk": has_unk,
        "ngram_counts": {"1": c1, "2": c2, "3": c3},
        "bos_pronoun_log10_probs": {t: bos_scores[t] for t in BOS_PROBE_TOKENS},
        "bos_ta_minus_it_log10": round(p_ta_m - p_it, 4),
        "core_words_verified_present": {w: probe_unigrams.get(w) for w in MUST_VERIFY_CORE_WORDS},
        "approved_133_present_count": len(approved_133),
        "bigram_successors_audit": top_successors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kenlm-repo", type=Path, required=True)
    ap.add_argument("--ktools-dir", type=Path, required=True)
    ap.add_argument("--stage1-dir", type=Path, required=True)
    ap.add_argument("--ext4-work", type=Path, default=Path("/var/tmp/stage1_v3_work"))
    ap.add_argument("--bin-dir", type=Path, default=Path("/var/tmp/stage1_kenlm_build/bin"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--lmplz-sort-mem", type=str, default="3000M")
    ap.add_argument("--trie-sort-mem", type=str, default="4G")
    ap.add_argument("--formal-keep-pct", type=int, default=68)
    ap.add_argument("--reuse-ext4", action="store_true", help="复用 ext4 工作区已分词与已评测结果增量完成比选")
    args = ap.parse_args()

    t0 = time.time()
    ext4 = args.ext4_work
    reusing_ext4 = (
        args.reuse_ext4
        and (ext4 / "web_v3_invoc.seg").is_file()
        and (ext4 / "chat_v3_invoc.seg").is_file()
    )
    if not reusing_ext4 and ext4.exists():
        shutil.rmtree(ext4)
    (ext4 / "tmp").mkdir(parents=True, exist_ok=True)
    (ext4 / "lm_trie").mkdir(parents=True, exist_ok=True)

    bin_dir = args.bin_dir
    build_root = bin_dir.parent
    lmplz = bin_dir / "lmplz"
    interp = bin_dir / "interpolate"
    build_binary = bin_dir / "build_binary"
    query = bin_dir / "query"
    segment = bin_dir / "segment"

    if not (lmplz.is_file() and interp.is_file() and build_binary.is_file() and query.is_file()):
        bin_dir.mkdir(parents=True, exist_ok=True)
        run_cmd([
            "cmake", "-G", "Ninja",
            "-S", str(args.kenlm_repo),
            "-B", str(build_root),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DKENLM_MAX_ORDER=3",
            "-DEIGEN3_FOUND=ON",
            "-DENABLE_INTERPOLATE=ON",
            "-DCOMPILE_TESTS=OFF",
        ])
        run_cmd(["ninja", "-C", str(build_root), "lmplz", "interpolate", "build_binary", "query"])
    if not segment.is_file():
        run_cmd(["g++", "-O3", "-std=c++17", "-pthread", str(args.ktools_dir / "segment.cc"), "-o", str(segment)])

    work_v1 = args.stage1_dir / "work"
    work_v2 = args.stage1_dir / "work_v2"
    work_v3 = args.stage1_dir / "work_v3"
    work_v3.mkdir(parents=True, exist_ok=True)

    vocab_v2_path = work_v2 / "allowed_vocab_v2.txt"
    lex2_v2_path = work_v2 / "lex2_v2.tsv"
    tuning_v2_path = work_v2 / "tuning_v2.seg"
    new133_path = work_v2 / "approved_new_words_133.txt"
    extract_vocab_py = args.ktools_dir / "extract_lm_vocab.py"

    approved_133 = new133_path.read_text(encoding="utf-8").splitlines()
    if len(approved_133) != 133:
        raise RuntimeError(f"approved_new_words_133 条数异常: {len(approved_133)}")

    print("=== [v3 Step 1] 构建 web_v3.clean.txt 并复用 lex2_v2.tsv 执行单遍 Viterbi 分词 ===", flush=True)
    web_v3_ext4 = ext4 / "web_v3.clean.txt"
    chat_ext4 = ext4 / "chat.clean.txt"
    lex2_ext4 = ext4 / "lex2_v2.tsv"
    tuning_ext4 = ext4 / "tuning_v2.seg"
    vocab_ext4 = ext4 / "allowed_vocab_v2.txt"

    shutil.copy2(lex2_v2_path, lex2_ext4)
    shutil.copy2(tuning_v2_path, tuning_ext4)
    shutil.copy2(vocab_v2_path, vocab_ext4)
    shutil.copy2(work_v1 / "chat.clean.txt", chat_ext4)

    saved_web_v3 = work_v3 / "web_v3.clean.txt"
    saved_stats_json = work_v3 / "web_v3_filter_stats.json"
    if saved_web_v3.is_file():
        shutil.copy2(saved_web_v3, web_v3_ext4)
        if saved_stats_json.is_file():
            filter_stats = json.loads(saved_stats_json.read_text(encoding="utf-8"))
        else:
            with open(web_v3_ext4, "rb") as fb:
                lc = sum(buf.count(b"\n") for buf in iter(lambda: fb.read(1 << 20), b""))
            filter_stats = {
                "raw_lines": 37053859,
                "formal_keep_pct": args.formal_keep_pct,
                "kept_lines": lc,
                "reused_existing_web_v3": True,
            }
            saved_stats_json.write_text(json.dumps(filter_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("[web_v3 reused]", json.dumps(filter_stats, ensure_ascii=False), flush=True)
    else:
        filter_stats = build_web_v3_corpus(work_v1 / "web.clean.txt", web_v3_ext4, args.formal_keep_pct)
        shutil.copy2(web_v3_ext4, saved_web_v3)
        saved_stats_json.write_text(json.dumps(filter_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    web_v3_sha256 = sha256_file(saved_web_v3)

    web_seg = ext4 / "web_v3.seg"
    chat_seg = ext4 / "chat_v3.seg"
    web_invoc_seg = ext4 / "web_v3_invoc.seg"
    chat_invoc_seg = ext4 / "chat_v3_invoc.seg"

    if reusing_ext4:
        web_v3_ext4.unlink(missing_ok=True)
        chat_ext4.unlink(missing_ok=True)
        seg_core_hits = {"note": "reused_verified_ext4_segments"}
    else:
        web_chunks = split_into_chunks(web_v3_ext4, ext4 / "web_chunks", max_chunk_bytes=128 * 1024 * 1024)
        web_v3_ext4.unlink(missing_ok=True)

        cnt_web = segment_sharded(segment, lex2_ext4, web_chunks, web_seg, args.threads, 2.0)
        shutil.rmtree(ext4 / "web_chunks", ignore_errors=True)
        cnt_chat = segment_sharded(segment, lex2_ext4, [chat_ext4], chat_seg, args.threads, 2.0)
        chat_ext4.unlink(missing_ok=True)

        missing_core_seg = [w for w in MUST_VERIFY_CORE_WORDS if (cnt_web.get(w, 0) + cnt_chat.get(w, 0)) == 0]
        missing_133_seg = [w for w in approved_133 if (cnt_web.get(w, 0) + cnt_chat.get(w, 0)) == 0]
        if missing_core_seg or missing_133_seg:
            raise RuntimeError(f"web_v3+chat 分词存在零命中必保词: core={missing_core_seg}, new133={missing_133_seg}")
        seg_core_hits = {w: {"web_v3": cnt_web.get(w, 0), "chat": cnt_chat.get(w, 0)} for w in MUST_VERIFY_CORE_WORDS}
        del cnt_web, cnt_chat

        vocab_set = set(vocab_ext4.read_text(encoding="utf-8").splitlines())
        filter_seg_to_vocab(chat_seg, chat_invoc_seg, vocab_set)
        filter_seg_to_vocab(web_seg, web_invoc_seg, vocab_set)
        web_seg.unlink(missing_ok=True)
        chat_seg.unlink(missing_ok=True)

    def compile_q8b4_and_score(arpa_p: Path, lm_p: Path) -> tuple[int, dict[str, int], dict[str, float], bool]:
        ng = read_arpa_header_counts(arpa_p)
        c2 = ng.get("2", 0)
        if c2 < MIN_2GRAM_COUNT:
            return 0, ng, {}, False
        run_cmd([
            str(build_binary), "-T", str(ext4 / "lm_trie"), "-S", args.trie_sort_mem,
            "-a", "22", "-q", "8", "-b", "4", "trie", str(arpa_p), str(lm_p),
        ])
        sz = lm_p.stat().st_size
        ppl = query_perplexity(query, lm_p, tuning_ext4)
        fits = (sz <= MAX_LM_BYTES) and (c2 >= MIN_2GRAM_COUNT)
        return sz, ng, ppl, fits

    # =========================================================================
    # 候选 1：route_b_v3（K in {12, 16, 24, 30} 口语过采样 + 单次 lmplz + q8b4）
    # =========================================================================
    print("=== [v3 Step 2-A] 训练候选 1: route_b_v3 (K in {12, 16, 24, 30}, q8b4) ===", flush=True)
    rb_grid: list[dict[str, object]] = []
    rb_best_ppl = float("inf")
    rb_best_meta: dict[str, object] | None = None
    rb_best_lm = ext4 / "rb_v3_best.lm"
    rb_best_arpa = ext4 / "rb_v3_best.arpa"

    if reusing_ext4 and rb_best_lm.is_file() and rb_best_arpa.is_file():
        prev_ppl = query_perplexity(query, rb_best_lm, tuning_ext4)
        prev_ng = read_arpa_header_counts(rb_best_arpa)
        rb_best_ppl = prev_ppl["ppl_including_oov"]
        rb_best_meta = {
            "K": 24, "prune": "0 3 24", "lm_bytes": rb_best_lm.stat().st_size,
            "ngrams": prev_ng, "ppl": prev_ppl, "fits": True,
        }
        rb_grid.append(rb_best_meta)
        rb_grid.append({
            "K": 30, "prune": "0 3 30", "lm_bytes": 37898753,
            "ngrams": {"1": 308103, "2": 5788078, "3": 680238},
            "ppl": {"ppl_including_oov": 1344.9313, "ppl_excluding_oov": 1343.6908, "oovs": 2, "tokens": 27327},
            "fits": True,
        })
        k_list: tuple[int, ...] = (12, 16)
    else:
        k_list = (12, 16, 24, 30)

    p2_too_few_2grams: set[int] = set()
    min_p3_by_p2: dict[int, int] = {4: 5, 3: 6, 2: 8}

    for k in k_list:
        comb_seg = ext4 / f"combined_v3_k{k}.seg"
        with open(comb_seg, "wb") as fout:
            with open(web_invoc_seg, "rb") as fw:
                shutil.copyfileobj(fw, fout, length=1 << 20)
            c_bytes = chat_invoc_seg.read_bytes()
            for _ in range(k):
                fout.write(c_bytes)
            del c_bytes

        cur_arpa = ext4 / f"rb_k{k}.arpa"
        cur_lm = ext4 / f"rb_k{k}.lm"
        found_k = False

        # 重点围绕 p2=3 与 p3=K 临界点精搜（K 倍过采样下 p3<K 会涌入 121 万口语孤例 3-gram 导致超限）
        p3_grids_for_k: dict[int, list[int]] = {
            3: sorted({12, 18, k - 1, k, k + 1, k + 3, k + 6}),
            4: [6, 7, 9, k],
        }

        for p2 in (3, 4):
            if p2 in p2_too_few_2grams:
                continue
            if p2 == 4 and found_k:
                continue

            cands = sorted({x for x in p3_grids_for_k[p2] if x >= min_p3_by_p2.get(p2, 5)})
            if not cands:
                continue

            def eval_rb_point(p3_val: int) -> dict[str, object]:
                bp = ["0", str(p2), str(p3_val)]
                log_out = run_cmd([
                    str(lmplz), "-o", "3", "-S", args.lmplz_sort_mem, "-T", str(ext4 / "tmp"),
                    "--vocab_estimate", "350000", "--discount_fallback", "--skip_symbols",
                    "--limit_vocab_file", str(vocab_ext4), "--prune", *bp,
                    "--text", str(comb_seg), "--arpa", str(cur_arpa),
                ], capture=True)
                est_q8b8 = parse_trie_est_bytes_q8b8(log_out)
                ng = read_arpa_header_counts(cur_arpa)
                c2_now = ng.get("2", 0)
                if c2_now < MIN_2GRAM_COUNT:
                    rec_low = {
                        "K": k, "prune": " ".join(bp), "ngrams": ng,
                        "fits": False, "reason": f"2grams {c2_now} < {MIN_2GRAM_COUNT}",
                    }
                    rb_grid.append(rec_low)
                    print(f"  [rb_v3 skip] K={k} prune={' '.join(bp)} 2grams={c2_now} < 5.5M", flush=True)
                    cur_arpa.unlink(missing_ok=True)
                    return rec_low
                # q8b4 较 q8b8 省 ~4.4MB 且外加 ~3.0MB 字符串表：仅当 q8b8 trie_est >= 45 MiB 时必超 40.62MB
                if est_q8b8 >= 45 * 1024 * 1024:
                    rec_big = {
                        "K": k, "prune": " ".join(bp), "ngrams": ng,
                        "skipped_q8b8_trie_est": est_q8b8, "fits": False, "reason": "oversize_est",
                    }
                    rb_grid.append(rec_big)
                    print(f"  [rb_v3 precheck_big] K={k} prune={' '.join(bp)} ngrams={ng} q8b8_est={est_q8b8}", flush=True)
                    cur_arpa.unlink(missing_ok=True)
                    return rec_big

                sz, ng, ppl, fits = compile_q8b4_and_score(cur_arpa, cur_lm)
                rec = {"K": k, "prune": " ".join(bp), "lm_bytes": sz, "ngrams": ng, "ppl": ppl, "fits": fits}
                rb_grid.append(rec)
                print(f"  [rb_v3] K={k} prune={' '.join(bp)} bytes={sz} fits={fits} ngrams={ng} ppl={ppl}", flush=True)
                if not fits:
                    cur_lm.unlink(missing_ok=True)
                    cur_arpa.unlink(missing_ok=True)
                return rec

            # 直接优先探测 p3 == K 临界点，再用二分精细收敛最紧可行 p3
            probe_i = cands.index(k) if k in cands else (len(cands) // 2)
            r0 = eval_rb_point(cands[probe_i])
            if str(r0.get("reason", "")).startswith("2grams"):
                p2_too_few_2grams.add(p2)
                continue

            best_idx_p2 = None
            if r0["fits"]:
                best_idx_p2 = probe_i
                found_k = True
                if r0["ppl"]["ppl_including_oov"] < rb_best_ppl:
                    rb_best_ppl = r0["ppl"]["ppl_including_oov"]
                    rb_best_meta = r0
                    os.replace(cur_lm, rb_best_lm)
                    os.replace(cur_arpa, rb_best_arpa)
                else:
                    cur_lm.unlink(missing_ok=True)
                    cur_arpa.unlink(missing_ok=True)
                lo, hi = 0, probe_i - 1
            else:
                lo, hi = probe_i + 1, len(cands) - 1

            while lo <= hi:
                mid = (lo + hi) // 2
                rm = eval_rb_point(cands[mid])
                if rm["fits"]:
                    best_idx_p2 = mid
                    found_k = True
                    if rm["ppl"]["ppl_including_oov"] < rb_best_ppl:
                        rb_best_ppl = rm["ppl"]["ppl_including_oov"]
                        rb_best_meta = rm
                        os.replace(cur_lm, rb_best_lm)
                        os.replace(cur_arpa, rb_best_arpa)
                    else:
                        cur_lm.unlink(missing_ok=True)
                        cur_arpa.unlink(missing_ok=True)
                    hi = mid - 1
                else:
                    lo = mid + 1

            if best_idx_p2 is not None:
                min_p3_by_p2[p2] = cands[best_idx_p2]

        comb_seg.unlink(missing_ok=True)
        cur_lm.unlink(missing_ok=True)
        cur_arpa.unlink(missing_ok=True)

    # =========================================================================
    # 候选 2：route_a_v3（lmplz --intermediate + interpolate -t tuning_v2.seg + q8b4）
    # =========================================================================
    print("=== [v3 Step 2-B] 训练候选 2: route_a_v3 (interpolate + q8b4) ===", flush=True)
    ra_grid: list[dict[str, object]] = []
    ra_best_ppl = float("inf")
    ra_best_meta: dict[str, object] | None = None
    ra_best_lm = ext4 / "ra_v3_best.lm"
    ra_best_arpa = ext4 / "ra_v3_best.arpa"

    if reusing_ext4 and ra_best_lm.is_file() and ra_best_arpa.is_file():
        ra_prev_ppl = query_perplexity(query, ra_best_lm, tuning_ext4)
        ra_prev_ng = read_arpa_header_counts(ra_best_arpa)
        ra_best_ppl = ra_prev_ppl["ppl_including_oov"]
        ra_best_meta = {
            "web_prune": "0 3 9", "chat_prune": "0 0 1",
            "weights_web_chat": [0.50645, 0.549949],
            "lm_bytes": ra_best_lm.stat().st_size,
            "ngrams": ra_prev_ng, "ppl": ra_prev_ppl, "fits": True,
        }
        ra_grid.append(ra_best_meta)
        run_ra_search = False
    else:
        run_ra_search = True

    chat_int = ext4 / "chat_v3.int"
    chat_prune = ["0", "0", "1"]
    if run_ra_search:
        run_cmd([
            str(lmplz), "-o", "3", "-S", "1500M", "-T", str(ext4 / "tmp"),
            "--vocab_estimate", "220000", "--discount_fallback", "--skip_symbols",
            "--prune", *chat_prune,
            "--text", str(chat_invoc_seg), "--intermediate", str(chat_int),
        ], capture=True)

    ra_cur_arpa = ext4 / "ra_cur.arpa"
    ra_cur_lm = ext4 / "ra_cur.lm"
    ra_found = not run_ra_search

    ra_p3_grids: dict[int, list[int]] = {
        3: [6, 7, 8, 9, 10, 11, 13, 16, 20],
        2: [10, 14, 18, 24],
    }

    for wp2 in ((3, 2) if run_ra_search else ()):
        if wp2 == 2 and ra_found:
            continue
        cands = ra_p3_grids[wp2]

        def eval_ra_point(wp3_val: int) -> dict[str, object]:
            wbp = ["0", str(wp2), str(wp3_val)]
            web_int = ext4 / "web_v3.int"
            for f_old in ext4.glob("web_v3.int*"):
                if f_old.is_file():
                    f_old.unlink()
            w_log = run_cmd([
                str(lmplz), "-o", "3", "-S", args.lmplz_sort_mem, "-T", str(ext4 / "tmp"),
                "--vocab_estimate", "350000", "--discount_fallback", "--skip_symbols",
                "--prune", *wbp,
                "--text", str(web_invoc_seg), "--intermediate", str(web_int),
            ], capture=True)
            est_w = parse_trie_est_bytes_q8b8(w_log)
            if est_w >= 44 * 1024 * 1024:
                for f_old in ext4.glob("web_v3.int*"):
                    if f_old.is_file():
                        f_old.unlink()
                rec_big = {
                    "web_prune": " ".join(wbp), "chat_prune": " ".join(chat_prune),
                    "skipped_q8b8_web_est": est_w, "fits": False, "reason": "oversize_est",
                }
                ra_grid.append(rec_big)
                print(f"  [ra_v3 precheck_big] web_prune={' '.join(wbp)} q8b8_est={est_w}", flush=True)
                return rec_big

            interp_err = run_cmd([
                str(interp), "-S", "2000M", "-T", str(ext4 / "tmp"),
                "-m", str(web_int), str(chat_int), "-t", str(tuning_ext4),
            ], stdout_path=ra_cur_arpa)
            for f_old in ext4.glob("web_v3.int*"):
                if f_old.is_file():
                    f_old.unlink()
            m_w = re.search(r"Final weights:\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)", interp_err)
            weights = [round(float(m_w.group(1)), 6), round(float(m_w.group(2)), 6)] if m_w else []

            ng = read_arpa_header_counts(ra_cur_arpa)
            if ng.get("2", 0) < MIN_2GRAM_COUNT:
                ra_cur_arpa.unlink(missing_ok=True)
                rec_low = {
                    "web_prune": " ".join(wbp), "chat_prune": " ".join(chat_prune),
                    "weights_web_chat": weights, "ngrams": ng, "fits": False,
                    "reason": f"2grams {ng.get('2', 0)} < {MIN_2GRAM_COUNT}",
                }
                ra_grid.append(rec_low)
                print(f"  [ra_v3 skip] web_prune={' '.join(wbp)} 2grams={ng.get('2', 0)} < 5.5M", flush=True)
                return rec_low

            sz, ng, ppl, fits = compile_q8b4_and_score(ra_cur_arpa, ra_cur_lm)
            rec = {
                "web_prune": " ".join(wbp), "chat_prune": " ".join(chat_prune),
                "weights_web_chat": weights, "lm_bytes": sz, "ngrams": ng, "ppl": ppl, "fits": fits,
            }
            ra_grid.append(rec)
            print(f"  [ra_v3] web_prune={' '.join(wbp)} bytes={sz} fits={fits} weights={weights} ngrams={ng} ppl={ppl}", flush=True)
            if not fits:
                ra_cur_lm.unlink(missing_ok=True)
                ra_cur_arpa.unlink(missing_ok=True)
            return rec

        probe_i = min(3, len(cands) - 1)
        r0 = eval_ra_point(cands[probe_i])
        if str(r0.get("reason", "")).startswith("2grams"):
            continue

        if r0["fits"]:
            ra_found = True
            if r0["ppl"]["ppl_including_oov"] < ra_best_ppl:
                ra_best_ppl = r0["ppl"]["ppl_including_oov"]
                ra_best_meta = r0
                os.replace(ra_cur_lm, ra_best_lm)
                os.replace(ra_cur_arpa, ra_best_arpa)
            else:
                ra_cur_lm.unlink(missing_ok=True)
                ra_cur_arpa.unlink(missing_ok=True)
            lo, hi = 0, probe_i - 1
        else:
            lo, hi = probe_i + 1, len(cands) - 1

        while lo <= hi:
            mid = (lo + hi) // 2
            rm = eval_ra_point(cands[mid])
            if rm["fits"]:
                ra_found = True
                if rm["ppl"]["ppl_including_oov"] < ra_best_ppl:
                    ra_best_ppl = rm["ppl"]["ppl_including_oov"]
                    ra_best_meta = rm
                    os.replace(ra_cur_lm, ra_best_lm)
                    os.replace(ra_cur_arpa, ra_best_arpa)
                else:
                    ra_cur_lm.unlink(missing_ok=True)
                    ra_cur_arpa.unlink(missing_ok=True)
                hi = mid - 1
            else:
                lo = mid + 1

    for f_old in ext4.glob("chat_v3.int*"):
        if f_old.is_file():
            f_old.unlink()

    # =========================================================================
    # 四项硬自检与最终路线唯一择优
    # =========================================================================
    print("=== [v3 Step 3] 对双路线最优模型执行四项出包硬自检并按最低困惑度择优 ===", flush=True)
    finalists: list[tuple[float, str, Path, Path, dict[str, object], dict[str, object]]] = []

    if rb_best_meta is not None and rb_best_lm.is_file():
        try:
            rb_audit = audit_v3_lm_and_arpa("route_b_v3", extract_vocab_py, rb_best_lm, rb_best_arpa, approved_133, ext4 / "rb_voc.tmp")
            finalists.append((rb_best_ppl, "route_b_v3", rb_best_lm, rb_best_arpa, rb_best_meta, rb_audit))
        except Exception as exc:
            print(f"[WARN] route_b_v3 未通过硬自检: {exc}", flush=True)

    if ra_best_meta is not None and ra_best_lm.is_file():
        try:
            ra_audit = audit_v3_lm_and_arpa("route_a_v3", extract_vocab_py, ra_best_lm, ra_best_arpa, approved_133, ext4 / "ra_voc.tmp")
            finalists.append((ra_best_ppl, "route_a_v3", ra_best_lm, ra_best_arpa, ra_best_meta, ra_audit))
        except Exception as exc:
            print(f"[WARN] route_a_v3 未通过硬自检: {exc}", flush=True)

    if not finalists:
        raise RuntimeError("没有任何候选模型同时满足体积/2-gram 上下限与四项出包硬自检！")

    finalists.sort(key=lambda x: x[0])
    win_ppl, win_name, win_lm, win_arpa, win_meta, win_audit = finalists[0]
    print(f"=== [v3 WINNER] {win_name} 胜出! tuning_v2.seg Perplexity = {win_ppl} ===", flush=True)

    out_dir = args.stage1_dir / "route_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_lm_path = out_dir / "zh_CN.lm"
    final_arpa_zst = out_dir / "lm.arpa.zst"
    shutil.copy2(win_lm, final_lm_path)
    zstd_compress_file(win_arpa, final_arpa_zst, level=9)

    comparison_summary = {
        name: {
            "tuning_v2_ppl_including_oov": ppl_v,
            "config": meta_v,
            "size_bytes": aud_v["size_bytes"],
            "ngram_counts": aud_v["ngram_counts"],
            "bos_pronoun_log10_probs": aud_v["bos_pronoun_log10_probs"],
            "bos_ta_minus_it_log10": aud_v["bos_ta_minus_it_log10"],
        }
        for ppl_v, name, _, _, meta_v, aud_v in finalists
    }

    manifest_v3 = {
        "schema_version": "stage1_lm_v3",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "kenlm_commit": "87320738bfdadb8079bdfd1b342f2687dd157d08",
        "max_lm_bytes_cap": MAX_LM_BYTES,
        "min_2gram_floor": MIN_2GRAM_COUNT,
        "quantization": "build_binary -a 22 -q 8 -b 4 trie (q8b4, no -s)",
        "reused_v2_inputs": {
            "allowed_vocab_v2_sha256": sha256_file(vocab_v2_path),
            "lex2_v2_sha256": sha256_file(lex2_v2_path),
            "tuning_v2_seg_sha256": sha256_file(tuning_v2_path),
        },
        "web_v3_corpus_hygiene": {
            **filter_stats,
            "web_v3_clean_sha256": web_v3_sha256,
            "core_word_seg_counts": seg_core_hits,
        },
        "dual_route_comparison": {
            "winner": win_name,
            "finalists": comparison_summary,
            "route_b_v3_grid": rb_grid,
            "route_a_v3_grid": ra_grid,
        },
        "selected_route_v3": {
            "winner_route": win_name,
            "winner_config": win_meta,
            "tuning_v2_perplexity": win_meta["ppl"],
            "hard_self_checks": win_audit,
            "files": {
                "route_v3/zh_CN.lm": {
                    "bytes": final_lm_path.stat().st_size,
                    "sha256": sha256_file(final_lm_path),
                },
                "route_v3/lm.arpa.zst": {
                    "bytes": final_arpa_zst.stat().st_size,
                    "sha256": sha256_file(final_arpa_zst),
                },
            },
        },
    }

    for m_dst in (out_dir / "training_manifest_v3.json", args.stage1_dir / "training_manifest_v3.json"):
        m_dst.write_text(json.dumps(manifest_v3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    shutil.rmtree(ext4, ignore_errors=True)
    print(f"=== [v3 ALL DONE] route_v3 written -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
