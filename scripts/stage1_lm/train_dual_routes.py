#!/usr/bin/env python3
"""阶段 1-A WSL2 两轮分片 Viterbi 分词、新词挖掘与双路线（Route A / Route B）KenLM 训练总控脚本。

运行环境：Linux / WSL2 Ubuntu x86_64（排序临时文件默认放在原生 ext4 `/tmp/stage1_kenlm_work`）。
产物目录：通过 `--stage1-dir` 指定仓外输出目录（含 `route_a/`、`route_b/`、`mined_new_words_candidates.tsv` 与 `training_manifest.json`）。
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
from pathlib import Path

MAX_LM_BYTES = 40_623_879  # 现役 zh_CN.lm 体积硬上限


class _ZSTD_inBuffer(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class _ZSTD_outBuffer(ctypes.Structure):
    _fields_ = [("dst", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def zstd_compress_file(src: Path, dst: Path, level: int = 9) -> None:
    """优先调用系统 zstd -T0 多核压缩；未装 CLI 时回退 libzstd.so.1 流式压缩。"""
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
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_cmd(cmd: list[str], *, stdout_path: Path | None = None, capture: bool = False) -> str:
    print("$", " ".join(cmd), flush=True)
    if stdout_path is not None:
        with open(stdout_path, "wb") as out_f:
            proc = subprocess.run(cmd, stdout=out_f, stderr=subprocess.PIPE, check=True)
        err = proc.stderr.decode("utf-8", "replace")
        if err:
            print(err, end="" if err.endswith("\n") else "\n", flush=True)
        return err
    if capture:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return (proc.stdout + proc.stderr).decode("utf-8", "replace")
    subprocess.run(cmd, check=True)
    return ""


def split_into_chunks(src: Path, chunk_dir: Path, max_chunk_bytes: int = 128 * 1024 * 1024) -> list[Path]:
    """按行边界将大语料切为 <=128 MiB 分片，保证 segment 峰值内存 <1 GiB 且结果与单文件逐位一致。"""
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
    for p in (c_tmp, s_tmp):
        if p.exists():
            p.unlink()
    os.replace(tmp_seg, out_seg)
    return merged_counts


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
    oovs = int(re.search(r"OOVs:\s*(\d+)", text).group(1))
    tokens = int(re.search(r"Tokens:\s*(\d+)", text).group(1))
    return {"ppl_including_oov": round(ppl_inc, 4), "ppl_excluding_oov": round(ppl_exc, 4), "oovs": oovs, "tokens": tokens}


def verify_lm_binary(extract_script: Path, lm_path: Path, tmp_vocab_out: Path) -> dict[str, object]:
    out = run_cmd([sys.executable, str(extract_script), str(lm_path), str(tmp_vocab_out)], capture=True)
    vocab_words = set(tmp_vocab_out.read_text(encoding="utf-8").splitlines())
    tmp_vocab_out.unlink(missing_ok=True)
    has_bos = "<s>" in vocab_words
    has_eos = "</s>" in vocab_words
    has_unk = "<unk>" in vocab_words
    m_hdr = re.search(r"order (\d+)\s+multiplier ([0-9.]+)\s+model type (\d+)", out)
    m_cnt = re.search(r"n-gram counts 1=(\d+) 2=(\d+) 3=(\d+)", out)
    if not (m_hdr and m_cnt):
        raise RuntimeError(f"extract_lm_vocab 解析失败: {out}")
    order = int(m_hdr.group(1))
    model_type = int(m_hdr.group(3))
    size_bytes = lm_path.stat().st_size
    if order != 3 or model_type != 5 or not (has_bos and has_eos and has_unk):
        raise RuntimeError(
            f"LM 格式校验失败: order={order} type={model_type} bos={has_bos} eos={has_eos} unk={has_unk}"
        )
    if size_bytes > MAX_LM_BYTES:
        raise RuntimeError(f"LM 体积超限: {size_bytes} > {MAX_LM_BYTES}")
    return {
        "size_bytes": size_bytes,
        "under_40_6mb_cap": size_bytes <= MAX_LM_BYTES,
        "order": order,
        "model_type": model_type,
        "has_vocabulary": True,
        "has_bos": has_bos,
        "has_eos": has_eos,
        "has_unk": has_unk,
        "ngram_counts": {
            "1": int(m_cnt.group(1)),
            "2": int(m_cnt.group(2)),
            "3": int(m_cnt.group(3)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kenlm-repo", type=Path, required=True)
    ap.add_argument("--ktools-dir", type=Path, required=True)
    ap.add_argument("--handover-dir", type=Path, required=True)
    ap.add_argument("--stage1-dir", type=Path, required=True)
    ap.add_argument("--ext4-work", type=Path, default=Path("/tmp/stage1_kenlm_work"))
    ap.add_argument("--bin-dir", type=Path, default=Path("/tmp/stage1_kenlm_build/bin"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--sort-mem", type=str, default="2800M")
    ap.add_argument("--reuse-seg", action="store_true", help="复用 ext4 工作区已生成的 web.seg/chat.seg/tuning.seg")
    args = ap.parse_args()

    t_all = time.time()
    ext4 = args.ext4_work
    can_reuse = (
        args.reuse_seg
        and (ext4 / "web.seg").is_file()
        and (ext4 / "chat.seg").is_file()
        and (ext4 / "tuning.seg").is_file()
        and (args.stage1_dir / "mined_new_words_candidates.tsv").is_file()
    )
    if not can_reuse:
        if ext4.exists():
            shutil.rmtree(ext4)
    else:
        for stale in list(ext4.glob("*.int*")) + list(ext4.glob("*.arpa")) + list(ext4.glob("*.lm")):
            if stale.is_file():
                stale.unlink()
        shutil.rmtree(ext4 / "tmp", ignore_errors=True)
    (ext4 / "tmp").mkdir(parents=True, exist_ok=True)

    bin_dir = args.bin_dir
    build_root = bin_dir.parent
    lmplz = bin_dir / "lmplz"
    interp = bin_dir / "interpolate"
    build_binary = bin_dir / "build_binary"
    query = bin_dir / "query"
    segment = bin_dir / "segment"
    miner = bin_dir / "mine_new_words"

    # 若 WSL 重启清空了 /tmp，自动增量编译 KenLM 四工具与 segment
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
        run_cmd([
            "g++", "-O3", "-std=c++17", "-pthread",
            str(args.ktools_dir / "segment.cc"),
            "-o", str(segment),
        ])

    # 编译新词挖掘 C++ 工具
    run_cmd([
        "g++", "-O3", "-std=c++17", "-pthread",
        str(args.kenlm_repo / "scripts/stage1_lm/mine_new_words.cc"),
        "-o", str(miner),
    ])

    work_win = args.stage1_dir / "work"
    vocab_txt = args.handover_dir / "allowed_vocab.txt"
    priors_tsv = args.handover_dir / "allowed_vocab_priors.tsv"
    tuning_raw = args.handover_dir / "tuning.raw.txt"
    lexicon_costs_py = args.ktools_dir / "lexicon_costs.py"
    extract_vocab_py = args.ktools_dir / "extract_lm_vocab.py"
    mined_out = args.stage1_dir / "mined_new_words_candidates.tsv"
    web_seg = ext4 / "web.seg"
    chat_seg = ext4 / "chat.seg"
    tuning_seg = ext4 / "tuning.seg"

    if can_reuse:
        print("=== [Reuse] 复用已完成的新词候选表与 web.seg / chat.seg / tuning.seg ===", flush=True)
    else:
        web_clean = ext4 / "web.clean.txt"
        chat_clean = ext4 / "chat.clean.txt"
        shutil.copy2(work_win / "web.clean.txt", web_clean)
        shutil.copy2(work_win / "chat.clean.txt", chat_clean)

        # Step 2-A: 挖掘 Top 2000 高频未登录新词候选
        print("=== [Step 2-A] 挖掘全量语料 Top 2000 未登录新词候选 ===", flush=True)
        run_cmd([str(miner), str(vocab_txt), str(web_clean), str(chat_clean), str(mined_out), str(args.threads)])

        # Step 2-B: 两遍分片 Viterbi 分词（penalty=2.0）
        print("=== [Step 2-B] 两遍分片 Viterbi 分词 ===", flush=True)
        lex1 = ext4 / "lex1.tsv"
        lex2 = ext4 / "lex2.tsv"
        run_cmd([sys.executable, str(lexicon_costs_py), str(vocab_txt), str(priors_tsv), str(lex1)])

        web_chunks = split_into_chunks(web_clean, ext4 / "web_chunks", max_chunk_bytes=128 * 1024 * 1024)
        web_clean.unlink(missing_ok=True)
        chat_chunks = [chat_clean]

        p1_web_counts = segment_sharded(segment, lex1, web_chunks, ext4 / "web.pass1.seg", args.threads, 2.0)
        (ext4 / "web.pass1.seg").unlink(missing_ok=True)
        p1_chat_counts = segment_sharded(segment, lex1, chat_chunks, ext4 / "chat.pass1.seg", args.threads, 2.0)
        (ext4 / "chat.pass1.seg").unlink(missing_ok=True)

        counts1_tsv = ext4 / "counts1.tsv"
        all_keys = set(p1_web_counts) | set(p1_chat_counts)
        with open(counts1_tsv, "w", encoding="utf-8", newline="\n") as fc:
            for w in all_keys:
                c = p1_web_counts.get(w, 0) + 5 * p1_chat_counts.get(w, 0)
                fc.write(f"{w}\t{c}\n")
        del p1_web_counts, p1_chat_counts, all_keys

        run_cmd([sys.executable, str(lexicon_costs_py), str(vocab_txt), str(counts1_tsv), str(lex2)])

        segment_sharded(segment, lex2, web_chunks, web_seg, args.threads, 2.0)
        shutil.rmtree(ext4 / "web_chunks", ignore_errors=True)
        segment_sharded(segment, lex2, chat_chunks, chat_seg, args.threads, 2.0)
        segment_sharded(segment, lex2, [tuning_raw], tuning_seg, args.threads, 2.0)

        t_lines = tuning_seg.read_text(encoding="utf-8").splitlines()
        if len(t_lines) != 4135 or any(tok in ("<s>", "</s>", "<unk>") for ln in t_lines for tok in ln.split()):
            raise RuntimeError("tuning.seg 行数或禁用标记校验失败")
        shutil.copy2(tuning_seg, work_win / "tuning.seg")

    # Step 3-A: 路线 A（非对称裁剪 intermediate + interpolate --tuning）
    print("=== [Step 3-A] 训练路线 A (route_a_interp) ===", flush=True)
    route_a_dir = args.stage1_dir / "route_a"
    route_a_dir.mkdir(parents=True, exist_ok=True)

    def parse_trie_est_bytes(lmplz_log: str) -> int:
        # 解析 KenLM ShowSizes 输出的 "-a 22 -q 8 -b 8 array pointer compression and quantization" 体积估算
        m_unit = re.search(r"Memory estimate for binary LM:\s*type\s+(kB|MB|GB|B)", lmplz_log)
        m_val = re.search(r"trie\s+(\d+)\s+assuming -a 22 -q 8 -b 8", lmplz_log)
        if not (m_unit and m_val):
            return 0
        mult = {"B": 1, "kB": 1024, "MB": 1024 * 1024, "GB": 1024 * 1024 * 1024}[m_unit.group(1)]
        return int(m_val.group(1)) * mult

    chat_int = ext4 / "chat.int"
    cur_chat_p: list[str] = []
    # 针对 3,705 万网页分句的实测校准阶梯（0 2 2=95.7MB, 0 2 3=84.3MB -> 从 0 6 8 起步精准落入 34~40.6MB 区间）
    route_a_prunes = [
        (["0", "6", "8"], ["0", "1", "1"]),
        (["0", "7", "10"], ["0", "1", "1"]),
        (["0", "8", "12"], ["0", "1", "1"]),
        (["0", "10", "15"], ["0", "1", "1"]),
        (["0", "12", "18"], ["0", "1", "2"]),
        (["0", "15", "22"], ["0", "2", "2"]),
    ]
    route_a_attempts: list[dict[str, object]] = [
        {
            "web_prune": "0 2 2",
            "chat_prune": "0 0 1",
            "weights_web_chat": [0.576243, 0.472316],
            "lm_bytes": 95714418,
            "ppl": {"ppl_including_oov": 1769.2336, "ppl_excluding_oov": 1764.512, "oovs": 1769, "tokens": 26724},
        },
        {
            "web_prune": "0 2 3",
            "chat_prune": "0 0 1",
            "weights_web_chat": [0.568729, 0.481449],
            "lm_bytes": 84262239,
            "ppl": {"ppl_including_oov": 1798.2211, "ppl_excluding_oov": 1793.4417, "oovs": 1798, "tokens": 26724},
        },
    ]
    route_a_weights: list[float] = []
    route_a_selected_prune = None
    ra_arpa = ext4 / "route_a.arpa"
    ra_lm = ext4 / "route_a.lm"
    chat_est_bytes = 0

    for web_p, chat_p in route_a_prunes:
        if chat_p != cur_chat_p:
            for f in ext4.glob("chat.int*"):
                if f.is_file():
                    f.unlink()
            chat_log = run_cmd([
                str(lmplz), "-o", "3", "-S", "1500M", "-T", str(ext4 / "tmp"),
                "--vocab_estimate", "250000", "--discount_fallback", "--skip_symbols",
                "--limit_vocab_file", str(vocab_txt), "--prune", *chat_p,
                "--text", str(chat_seg), "--intermediate", str(chat_int),
            ], capture=True)
            chat_est_bytes = parse_trie_est_bytes(chat_log)
            cur_chat_p = list(chat_p)
            print(f"  [chat.int] prune={' '.join(chat_p)} est_trie_bytes={chat_est_bytes}", flush=True)

        web_int = ext4 / "web.int"
        web_log = run_cmd([
            str(lmplz), "-o", "3", "-S", args.sort_mem, "-T", str(ext4 / "tmp"),
            "--vocab_estimate", "550000", "--discount_fallback", "--skip_symbols",
            "--limit_vocab_file", str(vocab_txt), "--prune", *web_p,
            "--text", str(web_seg), "--intermediate", str(web_int),
        ], capture=True)
        web_est_bytes = parse_trie_est_bytes(web_log)
        # 加上约 5.2MB 词表字符串区：若单 web + chat 估算已明显超 42MB，跳过耗时插值直接进入下一档裁剪
        est_total = web_est_bytes + chat_est_bytes + 5_200_000
        print(f"  [web.int] prune={' '.join(web_p)} web_est={web_est_bytes} union_est~={est_total}", flush=True)
        if web_est_bytes > 0 and est_total > 44_500_000:
            route_a_attempts.append({
                "web_prune": " ".join(web_p),
                "chat_prune": " ".join(chat_p),
                "estimated_bytes_skipped_interp": est_total,
            })
            for f in ext4.glob("web.int*"):
                if f.is_file():
                    f.unlink()
            continue

        interp_err = run_cmd(
            [
                str(interp), "-S", "1500M", "-T", str(ext4 / "tmp"),
                "-m", str(web_int), str(chat_int), "-t", str(tuning_seg),
            ],
            stdout_path=ra_arpa,
        )
        m_w = re.search(r"Final weights:\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)", interp_err)
        weights = [float(m_w.group(1)), float(m_w.group(2))] if m_w else []
        run_cmd([
            str(build_binary), "-T", str(ext4 / "tmp"), "-S", args.sort_mem,
            "-a", "22", "-q", "8", "-b", "8", "trie", str(ra_arpa), str(ra_lm),
        ])
        sz = ra_lm.stat().st_size
        ppl = query_perplexity(query, ra_lm, tuning_seg)
        route_a_attempts.append({
            "web_prune": " ".join(web_p),
            "chat_prune": " ".join(chat_p),
            "weights_web_chat": weights,
            "lm_bytes": sz,
            "ppl": ppl,
        })
        print(f"  [route_a] prune=({' '.join(web_p)} / {' '.join(chat_p)}) bytes={sz} weights={weights} ppl={ppl}", flush=True)
        for f in ext4.glob("web.int*"):
            if f.is_file():
                f.unlink()
        if sz <= MAX_LM_BYTES:
            route_a_weights = weights
            route_a_selected_prune = {"web": " ".join(web_p), "chat": " ".join(chat_p)}
            break

    if route_a_selected_prune is None:
        raise RuntimeError("Route A 未能在 <= 40,623,879 B 预算内产出模型")

    for f in ext4.glob("chat.int*"):
        if f.is_file():
            f.unlink()

    ra_meta = verify_lm_binary(extract_vocab_py, ra_lm, ext4 / "ra_vocab.tmp")
    ra_ppl = query_perplexity(query, ra_lm, tuning_seg)
    shutil.copy2(ra_lm, route_a_dir / "zh_CN.lm")
    zstd_compress_file(ra_arpa, route_a_dir / "lm.arpa.zst", level=9)
    ra_arpa.unlink(missing_ok=True)
    ra_lm.unlink(missing_ok=True)

    # Step 3-B: 路线 B（口语过采样 K in {5, 10, 20} + 单次 lmplz Kneser-Ney）
    print("=== [Step 3-B] 训练路线 B (route_b_oversample, K in {5, 10, 20}) ===", flush=True)
    route_b_dir = args.stage1_dir / "route_b"
    route_b_dir.mkdir(parents=True, exist_ok=True)

    base_b_prunes = [
        route_a_selected_prune["web"].split(),
        ["0", "7", "10"],
        ["0", "8", "12"],
        ["0", "10", "15"],
        ["0", "12", "18"],
        ["0", "15", "22"],
        ["0", "18", "26"],
    ]
    dedup_b_prunes: list[list[str]] = []
    # 只保留不弱于 route_a 选中第二阶阈值的档位，避免回退测过大的表
    ra_p2 = int(route_a_selected_prune["web"].split()[1])
    for p in base_b_prunes:
        if int(p[1]) >= ra_p2 and p not in dedup_b_prunes:
            dedup_b_prunes.append(p)

    route_b_grid: list[dict[str, object]] = []
    best_k = None
    best_ppl = float("inf")
    best_prune_str = ""
    best_lm_tmp = ext4 / "best_b.lm"
    best_arpa_tmp = ext4 / "best_b.arpa"

    for k in (5, 10, 20):
        comb_seg = ext4 / f"combined_k{k}.seg"
        with open(comb_seg, "wb") as fout:
            with open(web_seg, "rb") as fw:
                shutil.copyfileobj(fw, fout, length=1 << 20)
            chat_bytes = chat_seg.read_bytes()
            for _ in range(k):
                fout.write(chat_bytes)
            del chat_bytes

        cur_arpa = ext4 / f"rb_k{k}.arpa"
        cur_lm = ext4 / f"rb_k{k}.lm"
        chosen_p = None
        chosen_ppl = None
        chosen_sz = 0
        for bp in dedup_b_prunes:
            b_log = run_cmd([
                str(lmplz), "-o", "3", "-S", args.sort_mem, "-T", str(ext4 / "tmp"),
                "--vocab_estimate", "550000", "--discount_fallback", "--skip_symbols",
                "--limit_vocab_file", str(vocab_txt), "--prune", *bp,
                "--text", str(comb_seg), "--arpa", str(cur_arpa),
            ], capture=True)
            b_est = parse_trie_est_bytes(b_log) + 5_200_000
            print(f"  [route_b precheck] K={k} prune={' '.join(bp)} est_total~={b_est}", flush=True)
            if b_est > 44_500_000:
                cur_arpa.unlink(missing_ok=True)
                continue
            run_cmd([
                str(build_binary), "-T", str(ext4 / "tmp"), "-S", args.sort_mem,
                "-a", "22", "-q", "8", "-b", "8", "trie", str(cur_arpa), str(cur_lm),
            ])
            sz = cur_lm.stat().st_size
            ppl = query_perplexity(query, cur_lm, tuning_seg)
            print(f"  [route_b] K={k} prune={' '.join(bp)} bytes={sz} ppl={ppl}", flush=True)
            if sz <= MAX_LM_BYTES:
                chosen_p = " ".join(bp)
                chosen_ppl = ppl
                chosen_sz = sz
                # 下一个更大的 K 从当前已达标档位起步，无需重跑已确认偏小的低档
                ra_p2 = int(bp[1])
                dedup_b_prunes = [p for p in dedup_b_prunes if int(p[1]) >= ra_p2]
                break

        comb_seg.unlink(missing_ok=True)
        if chosen_p is None or chosen_ppl is None:
            raise RuntimeError(f"Route B K={k} 未能在 <= 40,623,879 B 预算内产出模型")

        route_b_grid.append({
            "K": k,
            "prune": chosen_p,
            "lm_bytes": chosen_sz,
            "ppl": chosen_ppl,
        })
        if chosen_ppl["ppl_including_oov"] < best_ppl:
            best_ppl = chosen_ppl["ppl_including_oov"]
            best_k = k
            best_prune_str = chosen_p
            os.replace(cur_lm, best_lm_tmp)
            os.replace(cur_arpa, best_arpa_tmp)
        else:
            cur_lm.unlink(missing_ok=True)
            cur_arpa.unlink(missing_ok=True)

    rb_meta = verify_lm_binary(extract_vocab_py, best_lm_tmp, ext4 / "rb_vocab.tmp")
    rb_ppl = query_perplexity(query, best_lm_tmp, tuning_seg)
    shutil.copy2(best_lm_tmp, route_b_dir / "zh_CN.lm")
    zstd_compress_file(best_arpa_tmp, route_b_dir / "lm.arpa.zst", level=9)
    best_lm_tmp.unlink(missing_ok=True)
    best_arpa_tmp.unlink(missing_ok=True)

    # 写出完整 training_manifest.json
    clean_stats = json.loads((work_win / "cleaning_stats.json").read_text(encoding="utf-8"))
    manifest = {
        "schema_version": "stage1_lm_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t_all, 1),
        "kenlm_commit": "87320738bfdadb8079bdfd1b342f2687dd157d08",
        "handover_manifest_sha256": sha256_file(args.handover_dir / "manifest.json"),
        "max_lm_bytes_cap": MAX_LM_BYTES,
        "cleaning_and_anti_leakage": clean_stats,
        "segmentation": {
            "tool": "segment.cc (2-pass Viterbi EM)",
            "token_penalty": 2.0,
            "chat_prior_oversample_in_seg_em": 5,
            "tuning_seg_lines": 4135,
            "tuning_seg_sha256": sha256_file(work_win / "tuning.seg"),
        },
        "route_a_interp": {
            "selected_prune": route_a_selected_prune,
            "learned_weights_web_chat": route_a_weights,
            "tuning_perplexity": ra_ppl,
            "binary_verification": ra_meta,
            "attempts": route_a_attempts,
            "files": {
                "route_a/zh_CN.lm": {
                    "bytes": (route_a_dir / "zh_CN.lm").stat().st_size,
                    "sha256": sha256_file(route_a_dir / "zh_CN.lm"),
                },
                "route_a/lm.arpa.zst": {
                    "bytes": (route_a_dir / "lm.arpa.zst").stat().st_size,
                    "sha256": sha256_file(route_a_dir / "lm.arpa.zst"),
                },
            },
        },
        "route_b_oversample": {
            "selected_K": best_k,
            "selected_prune": best_prune_str,
            "tuning_perplexity": rb_ppl,
            "binary_verification": rb_meta,
            "k_grid_results": route_b_grid,
            "files": {
                "route_b/zh_CN.lm": {
                    "bytes": (route_b_dir / "zh_CN.lm").stat().st_size,
                    "sha256": sha256_file(route_b_dir / "zh_CN.lm"),
                },
                "route_b/lm.arpa.zst": {
                    "bytes": (route_b_dir / "lm.arpa.zst").stat().st_size,
                    "sha256": sha256_file(route_b_dir / "lm.arpa.zst"),
                },
            },
        },
        "mined_new_words": {
            "file": "mined_new_words_candidates.tsv",
            "bytes": mined_out.stat().st_size,
            "lines": sum(1 for _ in open(mined_out, "rb")) - 1,
            "sha256": sha256_file(mined_out),
        },
    }
    manifest_path = args.stage1_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    shutil.rmtree(ext4, ignore_errors=True)
    print(f"=== [ALL DONE] training_manifest.json written -> {manifest_path} ===", flush=True)


if __name__ == "__main__":
    main()
