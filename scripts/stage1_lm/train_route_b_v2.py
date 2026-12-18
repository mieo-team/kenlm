#!/usr/bin/env python3
"""阶段 1-A v2 两遍防塌缩 Viterbi 分词、放宽 2-gram 裁剪训练（route_b_v2）与三项出包硬自检脚本。"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

MAX_LM_BYTES = 40_623_879

MUST_VERIFY_CORE_WORDS = (
    "好的", "我的", "你的", "他的", "她的", "我不", "你不", "谢谢", "我想",
    "你好", "你在", "干嘛", "祝你", "下次", "再见", "明天见", "马上到", "大额存单", "公众号",
)

BIGRAM_PROBE_HEADS = (
    "好的", "我的", "谢谢", "我想", "你好", "祝你", "下次", "你在",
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


def run_cmd(cmd: list[str], *, capture: bool = False) -> str:
    print("$", " ".join(cmd), flush=True)
    if capture:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return (proc.stdout + proc.stderr).decode("utf-8", "replace")
    subprocess.run(cmd, check=True)
    return ""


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


def build_lex2_with_spoken_floor(
    vocab_words: list[str],
    p1_web_counts: dict[str, int],
    p1_chat_counts: dict[str, int],
    guard_words: set[str],
    must_beat_subsplit: set[str],
    out_lex2: Path,
    penalty: float = 2.0,
    alpha: float = 0.5,
) -> dict[str, int]:
    """合并 Pass-1 词频并对核心双字口语词与 133 条准入新词施加防塌缩保底。"""
    vocab_set = set(vocab_words)
    counts: dict[str, int] = {}
    floored_cnt = 0
    zero_p1_must = 0
    for w in vocab_words:
        c = p1_web_counts.get(w, 0) + 5 * p1_chat_counts.get(w, 0)
        if w in must_beat_subsplit and c == 0:
            c = 800
            zero_p1_must += 1
        elif w in guard_words and c < 30:
            c = 30
            floored_cnt += 1
        counts[w] = c

    denom = float(sum(counts.values())) + alpha * float(len(vocab_words))

    def cost_of(cnt: int) -> float:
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
                if sub in vocab_set:
                    c = cost_of(counts[sub]) + penalty
                elif j == i + 1:
                    c = 22.0 + penalty
                else:
                    continue
                if dp[i] + c < dp[j]:
                    dp[j] = dp[i] + c
        return dp[m]

    boosted_subsplit = 0
    for w in sorted(must_beat_subsplit):
        if w not in vocab_set:
            continue
        split_c = best_proper_split_cost(w)
        whole_c = cost_of(counts[w]) + penalty
        if whole_c >= split_c - 0.30:
            target_c = split_c - 0.35 - penalty
            need = int(math.exp(-target_c) * denom) + 10
            if need > counts[w]:
                denom += float(need - counts[w])
                counts[w] = need
                boosted_subsplit += 1

    denom = float(sum(counts.values())) + alpha * float(len(vocab_words))
    with out_lex2.open("w", encoding="utf-8", newline="\n") as f:
        for w in vocab_words:
            c = -math.log((float(counts[w]) + alpha) / denom)
            f.write(f"{w}\t{c:.6f}\n")

    print(
        f"[lex2_v2] wrote {len(vocab_words)} words, floored_guard={floored_cnt}, "
        f"zero_p1_must={zero_p1_must}, boosted_subsplit={boosted_subsplit}",
        flush=True,
    )
    return counts


def parse_trie_est_bytes(lmplz_log: str) -> int:
    m_unit = re.search(r"Memory estimate for binary LM:\s*type\s+(kB|MB|GB|B)", lmplz_log)
    m_val = re.search(r"trie\s+(\d+)\s+assuming -a 22 -q 8 -b 8", lmplz_log)
    if not (m_unit and m_val):
        return 0
    mult = {"B": 1, "kB": 1024, "MB": 1024 * 1024, "GB": 1024 * 1024 * 1024}[m_unit.group(1)]
    return int(m_val.group(1)) * mult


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


def audit_lm_and_arpa(
    extract_script: Path,
    lm_path: Path,
    arpa_path: Path,
    approved_133: list[str],
    tmp_vocab_out: Path,
) -> dict[str, object]:
    """执行三项出包硬自检，任一失败直接抛异常阻断落盘。"""
    # 硬自检 1：extract_lm_vocab.py 格式、体积与标记核验
    out = run_cmd([sys.executable, str(extract_script), str(lm_path), str(tmp_vocab_out)], capture=True)
    lm_vocab = set(tmp_vocab_out.read_text(encoding="utf-8").splitlines())
    tmp_vocab_out.unlink(missing_ok=True)

    m_hdr = re.search(r"order (\d+)\s+multiplier ([0-9.]+)\s+model type (\d+)", out)
    m_cnt = re.search(r"n-gram counts 1=(\d+) 2=(\d+) 3=(\d+)", out)
    if not (m_hdr and m_cnt):
        raise RuntimeError(f"extract_lm_vocab 解析失败: {out}")
    order = int(m_hdr.group(1))
    model_type = int(m_hdr.group(3))
    c1, c2, c3 = int(m_cnt.group(1)), int(m_cnt.group(2)), int(m_cnt.group(3))
    size_bytes = lm_path.stat().st_size
    has_bos, has_eos, has_unk = ("<s>" in lm_vocab), ("</s>" in lm_vocab), ("<unk>" in lm_vocab)
    if order != 3 or model_type != 5 or not (has_bos and has_eos and has_unk) or size_bytes > MAX_LM_BYTES:
        raise RuntimeError(
            f"[硬自检 1 失败] order={order} type={model_type} bos={has_bos} eos={has_eos} unk={has_unk} bytes={size_bytes}"
        )

    # 硬自检 2：全部必检核心口语词 + 133/133 条过审新词必须 100% 存在于二进制词表中（非 <unk>）
    missing_core = [w for w in MUST_VERIFY_CORE_WORDS if w not in lm_vocab]
    missing_133 = [w for w in approved_133 if w not in lm_vocab]
    if missing_core or missing_133:
        raise RuntimeError(f"[硬自检 2 失败] 核心词缺失={missing_core} (len={len(missing_core)}), 新词缺失={missing_133} (len={len(missing_133)})")

    # 硬自检 3：扫描 ARPA 核验必检词 unigram 分数及 8 个口语高频前词在 \2-grams: 中的真实高分后继
    probe_unigrams: dict[str, float] = {}
    probe_set = set(MUST_VERIFY_CORE_WORDS) | set(approved_133)
    head_set = set(BIGRAM_PROBE_HEADS)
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
            elif section == 2 and len(parts) >= 3 and parts[1] in head_set:
                w2 = parts[2]
                if w2 not in ("<unk>", "<s>", "</s>"):
                    bigrams_by_head[parts[1]].append((w2, round(float(parts[0]), 4)))

    top_successors: dict[str, dict[str, object]] = {}
    for h in BIGRAM_PROBE_HEADS:
        arr = sorted(bigrams_by_head[h], key=lambda x: (-x[1], x[0]))
        if len(arr) < 15:
            raise RuntimeError(f"[硬自检 3 失败] 前词 {h!r} 在 \\2-grams: 中后继词不足 15 条: 仅 {len(arr)} 条")
        top_successors[h] = {
            "total_2gram_successors": len(arr),
            "top15": [{"word": w, "log10_prob": p} for w, p in arr[:15]],
        }

    print("=== [三项出包硬自检 100% PASS] ===", flush=True)
    print(f"  1) binary bytes={size_bytes} (<= {MAX_LM_BYTES}), ngrams=({c1}, {c2}, {c3})", flush=True)
    print(f"  2) 核心必检词命中={len(MUST_VERIFY_CORE_WORDS)}/{len(MUST_VERIFY_CORE_WORDS)}, 过审新词命中={len(approved_133)}/{len(approved_133)}", flush=True)
    for h in BIGRAM_PROBE_HEADS:
        preview = ", ".join(f"{x['word']}({x['log10_prob']})" for x in top_successors[h]["top15"][:8])
        print(f"  3) {h} (共 {top_successors[h]['total_2gram_successors']} 条后继) -> {preview}", flush=True)

    return {
        "size_bytes": size_bytes,
        "under_40_6mb_cap": True,
        "order": order,
        "model_type": model_type,
        "has_vocabulary": True,
        "has_bos": has_bos,
        "has_eos": has_eos,
        "has_unk": has_unk,
        "ngram_counts": {"1": c1, "2": c2, "3": c3},
        "core_words_verified_present": {w: probe_unigrams.get(w) for w in MUST_VERIFY_CORE_WORDS},
        "approved_133_present_count": len(approved_133),
        "bigram_successors_audit": top_successors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kenlm-repo", type=Path, required=True)
    ap.add_argument("--ktools-dir", type=Path, required=True)
    ap.add_argument("--handover-dir", type=Path, required=True)
    ap.add_argument("--stage1-dir", type=Path, required=True)
    ap.add_argument("--ext4-work", type=Path, default=Path("/tmp/stage1_v2_work"))
    ap.add_argument("--bin-dir", type=Path, default=Path("/tmp/stage1_kenlm_build/bin"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--sort-mem", type=str, default="2800M")
    args = ap.parse_args()

    t0 = time.time()
    ext4 = args.ext4_work
    if ext4.exists():
        shutil.rmtree(ext4)
    (ext4 / "tmp").mkdir(parents=True, exist_ok=True)

    bin_dir = args.bin_dir
    build_root = bin_dir.parent
    lmplz = bin_dir / "lmplz"
    build_binary = bin_dir / "build_binary"
    query = bin_dir / "query"
    segment = bin_dir / "segment"

    if not (lmplz.is_file() and build_binary.is_file() and query.is_file()):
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
    vocab_v2_path = work_v2 / "allowed_vocab_v2.txt"
    lex1_v2_path = work_v2 / "lex1_v2.tsv"
    guard_path = work_v2 / "core_spoken_and_new_guard.txt"
    new133_path = work_v2 / "approved_new_words_133.txt"
    tuning_raw = args.handover_dir / "tuning.raw.txt"
    extract_vocab_py = args.ktools_dir / "extract_lm_vocab.py"

    vocab_words = vocab_v2_path.read_text(encoding="utf-8").splitlines()
    guard_words = set(guard_path.read_text(encoding="utf-8").splitlines())
    approved_133 = new133_path.read_text(encoding="utf-8").splitlines()
    must_beat_subsplit = set(approved_133) | set(MUST_VERIFY_CORE_WORDS)

    # 拷贝已清洗语料到原生 ext4 工作区加速分片分词
    web_clean = ext4 / "web.clean.txt"
    chat_clean = ext4 / "chat.clean.txt"
    shutil.copy2(work_v1 / "web.clean.txt", web_clean)
    shutil.copy2(work_v1 / "chat.clean.txt", chat_clean)
    lex1_ext4 = ext4 / "lex1_v2.tsv"
    lex2_ext4 = ext4 / "lex2_v2.tsv"
    shutil.copy2(lex1_v2_path, lex1_ext4)

    print("=== [v2 Step 1] 两遍防塌缩分片 Viterbi 分词 ===", flush=True)
    web_chunks = split_into_chunks(web_clean, ext4 / "web_chunks", max_chunk_bytes=128 * 1024 * 1024)
    web_clean.unlink(missing_ok=True)

    p1_web = segment_sharded(segment, lex1_ext4, web_chunks, ext4 / "web.p1.seg", args.threads, 2.0)
    (ext4 / "web.p1.seg").unlink(missing_ok=True)
    p1_chat = segment_sharded(segment, lex1_ext4, [chat_clean], ext4 / "chat.p1.seg", args.threads, 2.0)
    (ext4 / "chat.p1.seg").unlink(missing_ok=True)

    p1_core_hits = {w: {"web": p1_web.get(w, 0), "chat": p1_chat.get(w, 0)} for w in MUST_VERIFY_CORE_WORDS}
    print("[Pass-1 核心词真实切出计数]:", json.dumps(p1_core_hits, ensure_ascii=False), flush=True)

    build_lex2_with_spoken_floor(vocab_words, p1_web, p1_chat, guard_words, must_beat_subsplit, lex2_ext4, 2.0)
    shutil.copy2(lex2_ext4, work_v2 / "lex2_v2.tsv")
    del p1_web, p1_chat

    web_seg = ext4 / "web_v2.seg"
    chat_seg = ext4 / "chat_v2.seg"
    tuning_seg = ext4 / "tuning_v2.seg"
    p2_web = segment_sharded(segment, lex2_ext4, web_chunks, web_seg, args.threads, 2.0)
    shutil.rmtree(ext4 / "web_chunks", ignore_errors=True)
    p2_chat = segment_sharded(segment, lex2_ext4, [chat_clean], chat_seg, args.threads, 2.0)
    segment_sharded(segment, lex2_ext4, [tuning_raw], tuning_seg, args.threads, 2.0)

    t_lines = tuning_seg.read_text(encoding="utf-8").splitlines()
    if len(t_lines) != 4135 or any(tok in ("<s>", "</s>", "<unk>") for ln in t_lines for tok in ln.split()):
        raise RuntimeError("tuning_v2.seg 校验失败")
    shutil.copy2(tuning_seg, work_v2 / "tuning_v2.seg")

    p2_core_hits = {w: {"web": p2_web.get(w, 0), "chat": p2_chat.get(w, 0)} for w in MUST_VERIFY_CORE_WORDS}
    missing_core_p2 = [w for w in MUST_VERIFY_CORE_WORDS if (p2_web.get(w, 0) + p2_chat.get(w, 0)) == 0]
    missing_new133_p2 = [w for w in approved_133 if (p2_web.get(w, 0) + p2_chat.get(w, 0)) == 0]
    p2_new133_nonzero = len(approved_133) - len(missing_new133_p2)
    print("[Pass-2 核心词真实切出计数]:", json.dumps(p2_core_hits, ensure_ascii=False), flush=True)
    print(f"[Pass-2 133 条过审新词非零命中]: {p2_new133_nonzero}/{len(approved_133)}", flush=True)
    if missing_core_p2 or missing_new133_p2:
        raise RuntimeError(f"Pass-2 分词存在零命中必保词: core={missing_core_p2}, new133={missing_new133_p2}")
    del p2_web, p2_chat

    print("=== [v2 Step 2] 放宽 2-gram 自适应前沿搜索 route_b_v2 (K in {10, 12}) ===", flush=True)
    p3_grid_by_p2: dict[int, list[int]] = {
        3: [9, 11, 13, 15, 18],
        4: [7, 8, 9, 10, 11, 12, 14, 16, 18],
        5: [6, 7, 8, 9, 10, 11, 12, 13, 14, 16],
        6: [7, 8, 9, 10, 11, 12, 14],
    }
    # 跨 K 单调下界：K=12 语料计数严格 >= K=10，因此同一 p2 下 K=12 的最小可行 p3 >= K=10 的最小可行 p3
    min_viable_p3_floor: dict[int, int] = {3: 9, 4: 7, 5: 6, 6: 7}
    p2_permanently_infeasible: set[int] = set()

    grid_results: list[dict[str, object]] = []
    best_k = None
    best_prune = ""
    best_ppl_val = float("inf")
    best_lm = ext4 / "best_v2.lm"
    best_arpa = ext4 / "best_v2.arpa"

    def eval_prune_point(k: int, comb_seg: Path, p2: int, p3: int, out_arpa: Path, out_lm: Path) -> dict[str, object]:
        bp = ["0", str(p2), str(p3)]
        log_out = run_cmd([
            str(lmplz), "-o", "3", "-S", args.sort_mem, "-T", str(ext4 / "tmp"),
            "--vocab_estimate", "360000", "--discount_fallback", "--skip_symbols",
            "--limit_vocab_file", str(vocab_v2_path), "--prune", *bp,
            "--text", str(comb_seg), "--arpa", str(out_arpa),
        ], capture=True)
        trie_est = parse_trie_est_bytes(log_out)
        m_cnt = re.search(r"Statistics:\n1 (\d+).*\n2 (\d+).*\n3 (\d+)", log_out)
        ng = (
            {"1": int(m_cnt.group(1)), "2": int(m_cnt.group(2)), "3": int(m_cnt.group(3))}
            if m_cnt else {}
        )
        print(f"  [precheck] K={k} prune={' '.join(bp)} ngrams={ng} trie_est={trie_est}", flush=True)
        if trie_est >= 39 * 1024 * 1024:
            rec = {"K": k, "prune": " ".join(bp), "ngrams": ng, "skipped_trie_est_bytes": trie_est, "fits": False}
            grid_results.append(rec)
            out_arpa.unlink(missing_ok=True)
            return rec

        run_cmd([
            str(build_binary), "-T", str(ext4 / "tmp"), "-S", args.sort_mem,
            "-a", "22", "-q", "8", "-b", "8", "trie", str(out_arpa), str(out_lm),
        ])
        sz = out_lm.stat().st_size
        ppl = query_perplexity(query, out_lm, tuning_seg)
        fits = sz <= MAX_LM_BYTES
        rec = {"K": k, "prune": " ".join(bp), "lm_bytes": sz, "ngrams": ng, "ppl": ppl, "fits": fits}
        grid_results.append(rec)
        print(f"  [route_b_v2] K={k} prune={' '.join(bp)} bytes={sz} fits={fits} ngrams={ng} ppl={ppl}", flush=True)
        if not fits:
            out_lm.unlink(missing_ok=True)
            out_arpa.unlink(missing_ok=True)
        return rec

    for k in (10, 12):
        comb_seg = ext4 / f"combined_v2_k{k}.seg"
        with open(comb_seg, "wb") as fout:
            with open(web_seg, "rb") as fw:
                shutil.copyfileobj(fw, fout, length=1 << 20)
            c_bytes = chat_seg.read_bytes()
            for _ in range(k):
                fout.write(c_bytes)
            del c_bytes

        cur_arpa = ext4 / f"rb_v2_k{k}.arpa"
        cur_lm = ext4 / f"rb_v2_k{k}.lm"
        won_for_k = False

        # 先从 p2=4 探测，若 p2=4 极宽松仍远小于上限再试 p2=3；若 p2=4 需高 p3 或超限，同时评测 p2=5（必要时 p2=6）
        for p2 in (4, 3, 5, 6):
            if p2 in p2_permanently_infeasible:
                continue
            if p2 == 3 and min_viable_p3_floor.get(4, 99) > 8:
                # p2=4 已经紧贴或超出 40.62MB 上限，p2=3 必超限，无需浪费时间
                p2_permanently_infeasible.add(3)
                continue
            if p2 == 6 and won_for_k:
                # p2<=5 已有合规模型，不再退化到 p2=6
                continue

            cands = [x for x in p3_grid_by_p2[p2] if x >= min_viable_p3_floor[p2]]
            if not cands:
                p2_permanently_infeasible.add(p2)
                continue

            # 先探测中间偏紧点（或单调下界起点），再用二分锁定最小可行 p3（保留最多 3-gram）
            probe_idx = min(len(cands) // 2, 2) if k == 10 else 0
            rec_mid = eval_prune_point(k, comb_seg, p2, cands[probe_idx], cur_arpa, cur_lm)
            ng_mid = rec_mid.get("ngrams") or {}
            c1_mid, c2_mid = int(ng_mid.get("1", 0)), int(ng_mid.get("2", 0))
            # 即便 3-gram 裁到极少 (~700k, ~1.8MB)，1-gram(34.4B) + 2-gram(5.22B) 若仍超预算则该 p2 不可能装入 40.62MB
            if not rec_mid["fits"] and c1_mid > 0 and (34.4 * c1_mid + 5.22 * c2_mid + 1_800_000 > MAX_LM_BYTES + 400_000):
                print(f"  [skip_p2] K={k} p2={p2} 仅 1+2-gram 基数已超预算 (1g={c1_mid}, 2g={c2_mid})", flush=True)
                p2_permanently_infeasible.add(p2)
                continue

            best_fit_idx = None
            if rec_mid["fits"]:
                best_fit_idx = probe_idx
                won_for_k = True
                ppl_val = rec_mid["ppl"]["ppl_including_oov"]
                if ppl_val < best_ppl_val:
                    best_ppl_val = ppl_val
                    best_k, best_prune = k, rec_mid["prune"]
                    os.replace(cur_lm, best_lm)
                    os.replace(cur_arpa, best_arpa)
                else:
                    cur_lm.unlink(missing_ok=True)
                    cur_arpa.unlink(missing_ok=True)
                lo, hi = 0, probe_idx - 1
            else:
                lo, hi = probe_idx + 1, len(cands) - 1

            while lo <= hi:
                mid = (lo + hi) // 2
                rec = eval_prune_point(k, comb_seg, p2, cands[mid], cur_arpa, cur_lm)
                if rec["fits"]:
                    best_fit_idx = mid
                    won_for_k = True
                    ppl_val = rec["ppl"]["ppl_including_oov"]
                    if ppl_val < best_ppl_val:
                        best_ppl_val = ppl_val
                        best_k, best_prune = k, rec["prune"]
                        os.replace(cur_lm, best_lm)
                        os.replace(cur_arpa, best_arpa)
                    else:
                        cur_lm.unlink(missing_ok=True)
                        cur_arpa.unlink(missing_ok=True)
                    hi = mid - 1
                else:
                    lo = mid + 1

            if best_fit_idx is None:
                p2_permanently_infeasible.add(p2)
            else:
                min_viable_p3_floor[p2] = cands[best_fit_idx]
                # 若 p2=4 在 p3<=10 就轻松装入，说明无需牺牲 2-gram 去试 p2=5
                if p2 == 4 and cands[best_fit_idx] <= 10:
                    break

        comb_seg.unlink(missing_ok=True)
        cur_lm.unlink(missing_ok=True)
        cur_arpa.unlink(missing_ok=True)
        if not won_for_k:
            raise RuntimeError(f"K={k} 未在搜索空间内找到 <= {MAX_LM_BYTES} B 的模型")

    print(f"=== [v2 Step 3] 胜出配置 K={best_k}, prune={best_prune}, 执行三项出包硬自检 ===", flush=True)
    audit_res = audit_lm_and_arpa(extract_vocab_py, best_lm, best_arpa, approved_133, ext4 / "v2_vocab.tmp")
    final_ppl = query_perplexity(query, best_lm, tuning_seg)

    out_dir = args.stage1_dir / "route_b_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_lm_path = out_dir / "zh_CN.lm"
    final_arpa_zst = out_dir / "lm.arpa.zst"
    shutil.copy2(best_lm, final_lm_path)
    zstd_compress_file(best_arpa, final_arpa_zst, level=9)

    vocab_report = json.loads((work_v2 / "vocab_v2_report.json").read_text(encoding="utf-8"))
    manifest_v2 = {
        "schema_version": "stage1_lm_v2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "kenlm_commit": "87320738bfdadb8079bdfd1b342f2687dd157d08",
        "max_lm_bytes_cap": MAX_LM_BYTES,
        "vocab_and_priors_v2": vocab_report,
        "segmentation_v2": {
            "pass1_core_word_counts": p1_core_hits,
            "pass2_core_word_counts": p2_core_hits,
            "pass2_approved_133_nonzero": p2_new133_nonzero,
            "tuning_v2_seg_lines": 4135,
            "tuning_v2_seg_sha256": sha256_file(work_v2 / "tuning_v2.seg"),
        },
        "route_b_v2": {
            "selected_K": best_k,
            "selected_prune": best_prune,
            "tuning_v2_perplexity": final_ppl,
            "hard_self_checks": audit_res,
            "grid_results": grid_results,
            "files": {
                "route_b_v2/zh_CN.lm": {
                    "bytes": final_lm_path.stat().st_size,
                    "sha256": sha256_file(final_lm_path),
                },
                "route_b_v2/lm.arpa.zst": {
                    "bytes": final_arpa_zst.stat().st_size,
                    "sha256": sha256_file(final_arpa_zst),
                },
            },
        },
    }
    for m_dst in (out_dir / "training_manifest_v2.json", args.stage1_dir / "training_manifest_v2.json"):
        m_dst.write_text(json.dumps(manifest_v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    shutil.rmtree(ext4, ignore_errors=True)
    print(f"=== [v2 ALL DONE] route_b_v2 written -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
