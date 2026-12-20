#!/usr/bin/env python3
"""阶段 1-A v3 语言模型训练、粘词确定性拆解与 K in {1, 4, 12} 三档候选导出流水线（q8b4 量化）。

核心流程：
1. 复用受控词表 allowed_vocab_v2.txt（补回 507 个常见地名/人名并剔除 16 个旧异体/站点噪音词）与 lex2_v2.tsv；
2. 对 web_v3_invoc.seg 与 chat_v3_invoc.seg 在 filter_seg_to_vocab 后执行确定性拆词（--phrase 0.8 --rest 0.3），
   流式强制校验拆前与拆后去空白字节串 SHA-256 100% 一致（只改空格不改字）；
3. 统一采用 build_binary -a 22 -q 8 -b 4 trie（q8b4，不加 -s），对 K in {1, 4, 12} 三档分别锁定满足
   bytes <= 40,623,879 B 与 2-gram >= 5,500,000 的最密裁剪参数；
4. 废除按未拆词 tuning_v2.seg 困惑度自动挑选唯一模型：对 K = 1, 4, 12 三档逐一执行四项出包硬自检
   （含句首 P(我|<s>) > P(他|<s>) > P(她|<s>) > P(它|<s>)），将三档合格 (rb_k{K}.lm, rb_k{K}.arpa) 全部导出至仓外沙箱，
   交由鸿蒙 Step 4 真引擎评测按 7 条过关线选型。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unstick_words import load_split_table, unstick_segmented_file_verified  # noqa: E402

MAX_LM_BYTES = 40_623_879
MIN_2GRAM_COUNT = 5_500_000
MAX_Q8B8_PRECHECK_BYTES = 50 * 1024 * 1024
P2_SEARCH_ORDER: tuple[int, ...] = (3, 2, 4, 5, 6)
DEFAULT_K_LIST: tuple[int, ...] = (1, 4, 12)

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


def parse_k_list(raw: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not vals or any(k <= 0 for k in vals):
        raise ValueError(f"非法 --k-list: {raw!r}")
    if len(set(vals)) != len(vals):
        raise ValueError(f"--k-list 存在重复档位: {raw!r}")
    return vals


def build_pruning_grid_for_k(k: int) -> dict[int, list[int]]:
    """为指定过采样倍数 K 构建单调不降（p3 >= p2）的分层裁剪搜索网格。"""
    base_p3_by_p2: dict[int, tuple[int, ...]] = {
        2: (4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 42, 50, 60, 75, 96),
        3: (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 26, 32),
        4: (6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24),
        5: (6, 7, 8, 9, 10, 11, 12, 14, 18, 22),
        6: (7, 8, 10, 12, 16, 20),
    }
    out: dict[int, list[int]] = {}
    for p2, seeds in base_p3_by_p2.items():
        extra = (k - 1, k, k + 1, k + 2)
        out[p2] = sorted({x for x in (*seeds, *extra) if x >= p2})
    return out


def get_available_ram_gb() -> float:
    """跨平台查询当前系统可用空闲物理内存（GiB）。"""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        text = meminfo.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"(?m)^MemAvailable:\s*(\d+)\s*kB", text)
        if m:
            return int(m.group(1)) / (1024.0 * 1024.0)
    if sys.platform == "win32":
        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMSTAT()
        st.dwLength = ctypes.sizeof(_MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return float(st.ullAvailPhys) / float(1 << 30)
    return 0.0


def build_export_plan(export_dir: Path, k_list: tuple[int, ...]) -> dict[int, dict[str, str]]:
    return {
        k: {
            "lm": str(export_dir / f"rb_k{k}.lm"),
            "arpa": str(export_dir / f"rb_k{k}.arpa"),
        }
        for k in k_list
    }


def build_manifest_filename(k_list: tuple[int, ...]) -> str:
    if k_list == (1, 4, 12):
        return "candidates_manifest_k1412.json"
    return f"candidates_manifest_k{'_'.join(str(k) for k in k_list)}.json"


def build_default_export_subdir_name(k_list: tuple[int, ...]) -> str:
    if k_list == (1, 4, 12):
        return "candidates_k1412"
    return f"candidates_k{'_'.join(str(k) for k in k_list)}"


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


SEG_READY_FILENAME = ".seg_ready.json"


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def write_seg_ready_marker(
    ext4_dir: Path,
    *,
    unstick_enabled: bool,
    split_list_sha256: str | None,
    phrase_ratio: float,
    rest_ratio: float,
    vocab_v2_sha256: str,
    lex2_v2_sha256: str,
) -> Path:
    marker_path = ext4_dir / SEG_READY_FILENAME
    tmp_path = ext4_dir / (SEG_READY_FILENAME + ".tmp")
    payload = {
        "ready": True,
        "unstick_enabled": unstick_enabled,
        "split_list_sha256": split_list_sha256,
        "phrase_ratio": phrase_ratio,
        "rest_ratio": rest_ratio,
        "vocab_v2_sha256": vocab_v2_sha256,
        "lex2_v2_sha256": lex2_v2_sha256,
    }
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, marker_path)
    return marker_path


def can_reuse_ext4_segments(
    ext4_dir: Path,
    *,
    unstick_enabled: bool,
    split_list_sha256: str | None,
    phrase_ratio: float,
    rest_ratio: float,
    vocab_v2_sha256: str,
    lex2_v2_sha256: str,
) -> tuple[bool, str]:
    """核验 ext4 分词与原地拆词是否完整就绪且配置/名单 SHA-256 完全一致，防止中断残片二次拆词。"""
    if not ((ext4_dir / "web_v3_invoc.seg").is_file() and (ext4_dir / "chat_v3_invoc.seg").is_file()):
        return False, "missing_seg_files"
    marker_path = ext4_dir / SEG_READY_FILENAME
    if not marker_path.is_file():
        return False, "missing_seg_ready_marker"
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception:
        return False, "corrupt_seg_ready_marker"
    if not isinstance(data, dict) or data.get("ready") is not True:
        return False, "not_ready_in_marker"
    expected = {
        "unstick_enabled": unstick_enabled,
        "split_list_sha256": split_list_sha256,
        "phrase_ratio": phrase_ratio,
        "rest_ratio": rest_ratio,
        "vocab_v2_sha256": vocab_v2_sha256,
        "lex2_v2_sha256": lex2_v2_sha256,
    }
    for key, exp_val in expected.items():
        if data.get(key) != exp_val:
            return False, f"mismatch_{key}"
    return True, "ok"


def scan_arpa_bos_scores(arpa_path: Path) -> dict[str, float]:
    """从 ARPA \\2-grams: 段提取句首 <s> 后继代词 log10 概率（供未达标档位的 p2=3 诊断记录使用）。"""
    bos_set = set(BOS_PROBE_TOKENS)
    bos_scores: dict[str, float] = {}
    section = 0
    with arpa_path.open("r", encoding="utf-8") as f:
        for raw_ln in f:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln == "\\2-grams:":
                section = 2
                continue
            if ln.startswith("\\3-grams:") or ln == "\\end\\":
                break
            if section == 2:
                parts = ln.split()
                if len(parts) >= 3 and parts[1] == "<s>" and parts[2] in bos_set:
                    bos_scores[parts[2]] = round(float(parts[0]), 4)
    return bos_scores


def should_cleanup_ext4(
    *,
    keep_ext4: bool,
    expected_k_list: tuple[int, ...],
    exported_candidates: dict[str, object],
    unexported_diagnostics: dict[str, object],
) -> bool:
    """仅当未指定 --keep-ext4 且所有 K 档位均合格导出（零未达标诊断项）时才允许清理 ext4。"""
    if keep_ext4 or unexported_diagnostics:
        return False
    return all(str(k) in exported_candidates for k in expected_k_list)


def evaluate_prune_point_with_gates(
    *,
    k: int,
    p2: int,
    p3: int,
    diagnostic_only: bool,
    run_lmplz_cb,
    compile_and_score_cb,
    on_discard_arpa_cb,
    on_qualified_fit_cb,
    on_diagnostic_fit_cb,
    on_nonfit_compiled_cb,
) -> dict[str, object]:
    """执行单个 (0, p2, p3) 裁剪点的 2-gram 下限、50 MiB q8b8 预估与 q8b4 体积门禁判定。"""
    bp = ["0", str(p2), str(p3)]
    est_q8b8, ng = run_lmplz_cb(bp)
    c2_now = int(ng.get("2", 0))
    tag = "rb_v3_diag" if diagnostic_only else "rb_v3"
    if (not diagnostic_only) and (c2_now < MIN_2GRAM_COUNT):
        rec_low: dict[str, object] = {
            "K": k,
            "prune": " ".join(bp),
            "ngrams": ng,
            "fits": False,
            "reason": f"2grams {c2_now} < {MIN_2GRAM_COUNT}",
        }
        print(f"  [{tag} skip] K={k} prune={' '.join(bp)} 2grams={c2_now} < {MIN_2GRAM_COUNT}", flush=True)
        on_discard_arpa_cb()
        return rec_low
    if est_q8b8 >= MAX_Q8B8_PRECHECK_BYTES:
        rec_big: dict[str, object] = {
            "K": k,
            "prune": " ".join(bp),
            "ngrams": ng,
            "skipped_q8b8_trie_est": est_q8b8,
            "fits": False,
            "reason": "oversize_est",
        }
        if diagnostic_only:
            rec_big["diagnostic_only"] = True
        print(f"  [{tag} precheck_big] K={k} prune={' '.join(bp)} ngrams={ng} q8b8_est={est_q8b8}", flush=True)
        on_discard_arpa_cb()
        return rec_big

    sz, ppl = compile_and_score_cb()
    fits = (sz <= MAX_LM_BYTES) if diagnostic_only else ((sz <= MAX_LM_BYTES) and (c2_now >= MIN_2GRAM_COUNT))
    rec: dict[str, object] = {
        "K": k,
        "prune": " ".join(bp),
        "lm_bytes": sz,
        "ngrams": ng,
        "diagnostic_unsplit_tuning_ppl": ppl,
        "fits": fits,
    }
    print(f"  [{tag}] K={k} prune={' '.join(bp)} bytes={sz} fits={fits} ngrams={ng}", flush=True)
    if diagnostic_only:
        rec["diagnostic_only"] = True
        if fits:
            extra_diag = on_diagnostic_fit_cb()
            if extra_diag:
                rec.update(extra_diag)
        else:
            on_nonfit_compiled_cb()
        return rec

    if fits:
        on_qualified_fit_cb()
    else:
        on_nonfit_compiled_cb()
    return rec


class RequireP2EarlyStopError(RuntimeError):
    """当显式指定 --require-p2 时，任一 K 未能在该 p2 档位达标即触发的早停异常。"""

    def __init__(
        self,
        message: str,
        *,
        k: int,
        require_p2: int,
        detail: dict[str, object],
        rb_grid: list[dict[str, object]],
        exported_candidates: dict[str, dict[str, object]],
        unexported_diagnostics: dict[str, dict[str, object]],
    ) -> None:
        super().__init__(message)
        self.k = k
        self.require_p2 = require_p2
        self.detail = detail
        self.rb_grid = rb_grid
        self.exported_candidates = exported_candidates
        self.unexported_diagnostics = unexported_diagnostics


def run_multi_k_search(
    *,
    k_list: tuple[int, ...],
    prepare_k_cb,
    eval_point_cb,
    finalize_qualified_k_cb,
    remove_stale_exports_cb,
    cleanup_k_temp_cb,
    require_p2: int | None = None,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    """对 K 列表按 P2_SEARCH_ORDER 执行分层二分搜索；支持 --require-p2 早停及非单调 p2 序单调剪枝。"""
    if require_p2 is not None and require_p2 not in P2_SEARCH_ORDER:
        raise ValueError(f"非法 --require-p2={require_p2}，必须属于 {P2_SEARCH_ORDER}")

    active_p2_order: tuple[int, ...] = (require_p2,) if require_p2 is not None else P2_SEARCH_ORDER
    rb_grid: list[dict[str, object]] = []
    exported_candidates: dict[str, dict[str, object]] = {}
    unexported_diagnostics: dict[str, dict[str, object]] = {}

    min_p3_by_p2: dict[int, int] = {p2: p2 for p2 in P2_SEARCH_ORDER}
    prev_k: int | None = None

    def _collect_p2_3_diagnostic(k_val: int, cands_diag: list[int]) -> dict[str, object] | None:
        if not cands_diag:
            return None
        diag_probe = cands_diag.index(k_val) if k_val in cands_diag else (len(cands_diag) // 2)
        rd0 = eval_point_cb(k_val, 3, cands_diag[diag_probe], diagnostic_only=True)
        rb_grid.append(rd0)
        best_diag: dict[str, object] | None = None
        if rd0["fits"]:
            best_diag = rd0
            lo_d, hi_d = 0, diag_probe - 1
        else:
            lo_d, hi_d = diag_probe + 1, len(cands_diag) - 1
        while lo_d <= hi_d:
            mid_d = (lo_d + hi_d) // 2
            rdm = eval_point_cb(k_val, 3, cands_diag[mid_d], diagnostic_only=True)
            rb_grid.append(rdm)
            if rdm["fits"]:
                best_diag = rdm
                hi_d = mid_d - 1
            else:
                lo_d = mid_d + 1
        return best_diag

    def _raise_require_p2_early_stop(k_val: int, req_p2: int, failure_type: str, probe_rec: dict[str, object], msg: str) -> None:
        remove_stale_exports_cb(k_val)
        early_detail: dict[str, object] = {
            "K": k_val,
            "exported": False,
            "early_stopped_by_require_p2": req_p2,
            "failure_type": failure_type,
            "observed_probe": probe_rec,
        }
        unexported_diagnostics[str(k_val)] = early_detail
        print(f"=== {msg} ===", flush=True)
        raise RequireP2EarlyStopError(
            msg,
            k=k_val,
            require_p2=req_p2,
            detail=early_detail,
            rb_grid=rb_grid,
            exported_candidates=exported_candidates,
            unexported_diagnostics=unexported_diagnostics,
        )

    for k in k_list:
        if prev_k is not None and k < prev_k:
            min_p3_by_p2 = {p2: p2 for p2 in P2_SEARCH_ORDER}
        prev_k = k

        prepare_k_cb(k)
        try:
            # 2-gram 条数随 p2 增大单调不增：一旦某 p2 不足 5.5M，仅跳过 p2' >= p2（绝不误跳过更小的 p2=2！）
            min_failed_p2_for_2grams: int | None = None
            best_k_meta: dict[str, object] | None = None
            p3_grids_for_k = build_pruning_grid_for_k(k)
            fail_reasons: list[str] = []

            for p2 in active_p2_order:
                if min_failed_p2_for_2grams is not None and p2 >= min_failed_p2_for_2grams:
                    continue
                cands = [x for x in p3_grids_for_k[p2] if x >= min_p3_by_p2.get(p2, p2)]
                if not cands:
                    continue

                probe_i = len(cands) // 2
                r0 = eval_point_cb(k, p2, cands[probe_i], diagnostic_only=False)
                rb_grid.append(r0)
                if str(r0.get("reason", "")).startswith("2grams"):
                    min_failed_p2_for_2grams = (
                        p2 if min_failed_p2_for_2grams is None else min(min_failed_p2_for_2grams, p2)
                    )
                    fail_reasons.append(f"p2={p2}: {r0['reason']}")
                    if require_p2 is not None:
                        _raise_require_p2_early_stop(
                            k,
                            require_p2,
                            "2gram_below_floor_at_required_p2",
                            r0,
                            f"[EARLY-STOP --require-p2={require_p2}] K={k} 在 p2={p2} 首探点 ({r0.get('prune')}) "
                            f"实测 {r0.get('reason')}，立即早停（严禁滑落 p2=2 挤压 3-gram）",
                        )
                    continue

                best_idx_p2 = None
                if r0["fits"]:
                    best_idx_p2 = probe_i
                    best_k_meta = r0
                    lo, hi = 0, probe_i - 1
                else:
                    lo, hi = probe_i + 1, len(cands) - 1

                p2_hit_low_2g = False
                last_probe_rec = r0
                while lo <= hi:
                    mid = (lo + hi) // 2
                    rm = eval_point_cb(k, p2, cands[mid], diagnostic_only=False)
                    rb_grid.append(rm)
                    last_probe_rec = rm
                    if str(rm.get("reason", "")).startswith("2grams"):
                        min_failed_p2_for_2grams = (
                            p2 if min_failed_p2_for_2grams is None else min(min_failed_p2_for_2grams, p2)
                        )
                        fail_reasons.append(f"p2={p2}: {rm['reason']}")
                        p2_hit_low_2g = True
                        if require_p2 is not None:
                            _raise_require_p2_early_stop(
                                k,
                                require_p2,
                                "2gram_below_floor_at_required_p2",
                                rm,
                                f"[EARLY-STOP --require-p2={require_p2}] K={k} 在 p2={p2} 探点 ({rm.get('prune')}) "
                                f"实测 {rm.get('reason')}，立即早停（严禁滑落 p2=2 挤压 3-gram）",
                            )
                        break
                    if rm["fits"]:
                        best_idx_p2 = mid
                        best_k_meta = rm
                        hi = mid - 1
                    else:
                        lo = mid + 1

                if p2_hit_low_2g:
                    continue
                if best_idx_p2 is not None:
                    min_p3_by_p2[p2] = cands[best_idx_p2]
                    break
                fail_reasons.append(f"p2={p2}: min_bytes_at_p3={cands[-1]} exceeded {MAX_LM_BYTES} B")
                if require_p2 is not None:
                    _raise_require_p2_early_stop(
                        k,
                        require_p2,
                        "exceeded_max_bytes_at_required_p2",
                        last_probe_rec,
                        f"[EARLY-STOP --require-p2={require_p2}] K={k} 在 p2={p2} 最大 p3={cands[-1]} "
                        f"仍超出体积上限 {MAX_LM_BYTES} B，立即早停",
                    )

            if best_k_meta is not None:
                try:
                    exported_candidates[str(k)] = finalize_qualified_k_cb(k, best_k_meta)
                except Exception as exc:
                    remove_stale_exports_cb(k)
                    print(f"=== [UNEXPORTED K={k}] 硬自检未通过: {exc} -> 采集 p2=3 诊断数据 ===", flush=True)
                    diag_p2_3 = _collect_p2_3_diagnostic(k, p3_grids_for_k[3])
                    unexported_diagnostics[str(k)] = {
                        "K": k,
                        "exported": False,
                        "qualification_failure_reasons": [*fail_reasons, f"hard_self_check_failed: {exc}"],
                        "failed_candidate_meta": best_k_meta,
                        "p2_3_diagnostic_under_max_bytes": diag_p2_3,
                    }
            else:
                remove_stale_exports_cb(k)
                print(
                    f"=== [UNEXPORTED K={k}] 未同时满足 bytes <= {MAX_LM_BYTES} 与 2-gram >= {MIN_2GRAM_COUNT} "
                    f"-> 采集 p2=3 诊断点并继续后续 K ===",
                    flush=True,
                )
                diag_p2_3 = _collect_p2_3_diagnostic(k, p3_grids_for_k[3])
                unexported_diagnostics[str(k)] = {
                    "K": k,
                    "exported": False,
                    "qualification_failure_reasons": fail_reasons,
                    "p2_3_diagnostic_under_max_bytes": diag_p2_3,
                }
        finally:
            cleanup_k_temp_cb(k)

    return rb_grid, exported_candidates, unexported_diagnostics


def main() -> None:
    _ensure_utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--kenlm-repo", type=Path, required=True)
    ap.add_argument("--ktools-dir", type=Path, required=True)
    ap.add_argument("--stage1-dir", type=Path, required=True)
    ap.add_argument("--work-v2-dir", type=Path, default=None, help="受控词表与 lex2 目录（默认 <stage1-dir>/work_v2）")
    ap.add_argument(
        "--split-list",
        type=Path,
        default=Path(os.environ["STAGE1_SPLIT_LIST"]) if os.environ.get("STAGE1_SPLIT_LIST") else None,
        help="净化后的拆词名单 split_list_curated.tsv 路径（或通过环境变量 STAGE1_SPLIT_LIST 传入）",
    )
    ap.add_argument("--no-unstick", action="store_true", help="显式关闭分词后拆词步骤")
    ap.add_argument("--unstick-phrase", type=float, default=0.8, help="第 1 档短语拆开比例，默认 0.8")
    ap.add_argument("--unstick-rest", type=float, default=0.3, help="第 2 档短搭配拆开比例，默认 0.3")
    ap.add_argument("--k-list", type=str, default="1,4,12", help="对话语料倍数列表，默认 1,4,12")
    ap.add_argument(
        "--require-p2",
        type=int,
        default=None,
        help="强制锁定特定 p2 档位（如 --require-p2 3）：若任一 K 在该 p2 下 2-gram 不足或超体积上限则立即早停，禁止滑落其他 p2",
    )
    ap.add_argument("--export-dir", type=Path, default=None, help="多档候选 (rb_k{K}.lm, rb_k{K}.arpa) 仓外导出目录")
    ap.add_argument(
        "--ext4-work",
        "--ext4-dir",
        dest="ext4_work",
        type=Path,
        default=Path("/var/tmp/stage1_v3_work"),
        help="WSL2 ext4 分词拆词与训练工作区目录（不同拆词比例请使用独立目录以免覆盖）",
    )
    ap.add_argument("--bin-dir", type=Path, default=Path("/var/tmp/stage1_kenlm_build/bin"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--lmplz-sort-mem", type=str, default="3000M")
    ap.add_argument("--trie-sort-mem", type=str, default="4G")
    ap.add_argument("--formal-keep-pct", type=int, default=68)
    ap.add_argument("--min-free-ram-gb", type=float, default=6.0, help="启动训练前最小可用空闲物理内存门禁（GiB）")
    ap.add_argument("--skip-ram-gate", action="store_true", help="显式跳过空闲物理内存门禁")
    ap.add_argument("--dry-run", action="store_true", help="仅校验词表、拆词表、裁剪网格与导出计划，不启动重型训练")
    ap.add_argument("--reuse-ext4", action="store_true", help="复用 ext4 工作区已分词与已拆词文本")
    ap.add_argument("--keep-ext4", action="store_true", help="训练结束后保留 ext4 工作区（有未达标或早停档位时亦强制保留）")
    args = ap.parse_args()

    if args.require_p2 is not None and args.require_p2 not in P2_SEARCH_ORDER:
        raise ValueError(f"非法 --require-p2={args.require_p2}，必须属于 {P2_SEARCH_ORDER}")

    k_list = parse_k_list(args.k_list)
    work_v1 = args.stage1_dir / "work"
    work_v2 = args.work_v2_dir or (args.stage1_dir / "work_v2")
    work_v3 = args.stage1_dir / "work_v3"
    export_dir = args.export_dir or (args.stage1_dir / build_default_export_subdir_name(k_list))
    manifest_filename = build_manifest_filename(k_list)

    vocab_v2_path = work_v2 / "allowed_vocab_v2.txt"
    lex2_v2_path = work_v2 / "lex2_v2.tsv"
    tuning_v2_path = (work_v2 / "tuning_v2.seg") if (work_v2 / "tuning_v2.seg").is_file() else (args.stage1_dir / "work_v2" / "tuning_v2.seg")
    new133_path = work_v2 / "approved_new_words_133.txt"
    extract_vocab_py = args.ktools_dir / "extract_lm_vocab.py"

    for req_file in (vocab_v2_path, lex2_v2_path, new133_path):
        if not req_file.is_file():
            raise FileNotFoundError(f"缺少必需前置文件: {req_file}")

    approved_133 = new133_path.read_text(encoding="utf-8").splitlines()
    if len(approved_133) != 133:
        raise RuntimeError(f"approved_new_words_133 条数异常: {len(approved_133)}")

    vocab_set = set(vocab_v2_path.read_text(encoding="utf-8").splitlines())
    cur_vocab_sha = sha256_file(vocab_v2_path)
    cur_lex2_sha = sha256_file(lex2_v2_path)
    if not args.no_unstick:
        if args.split_list is None or not args.split_list.is_file():
            raise FileNotFoundError("未提供有效的 --split-list（净化后拆词名单 TSV），如需跳过请显式传 --no-unstick")
        cur_split_sha: str | None = sha256_file(args.split_list)
        split_table = load_split_table(args.split_list, args.unstick_phrase, args.unstick_rest, vocab_set=vocab_set)
    else:
        cur_split_sha = None
        split_table = {}

    avail_ram_gb = round(get_available_ram_gb(), 2)
    if args.dry_run:
        dry_plan = {
            "dry_run": True,
            "k_list": list(k_list),
            "p2_search_order": list(P2_SEARCH_ORDER),
            "require_p2": args.require_p2,
            "ext4_work": str(args.ext4_work),
            "max_lm_bytes": MAX_LM_BYTES,
            "min_2gram_count": MIN_2GRAM_COUNT,
            "max_q8b8_precheck_bytes": MAX_Q8B8_PRECHECK_BYTES,
            "keep_ext4": args.keep_ext4,
            "unstick_enabled": not args.no_unstick,
            "unstick_phrase_ratio": args.unstick_phrase,
            "unstick_rest_ratio": args.unstick_rest,
            "loaded_split_entries": len(split_table),
            "vocab_v2_count": len(vocab_set),
            "approved_133_count": len(approved_133),
            "available_ram_gb": avail_ram_gb,
            "min_free_ram_gb": args.min_free_ram_gb,
            "ram_gate_would_pass": avail_ram_gb >= args.min_free_ram_gb,
            "pruning_grids": {str(k): build_pruning_grid_for_k(k) for k in k_list},
            "planned_exports": {str(k): v for k, v in build_export_plan(export_dir, k_list).items()},
            "planned_manifest": str(export_dir / manifest_filename),
        }
        print(json.dumps(dry_plan, ensure_ascii=False, indent=2), flush=True)
        return

    if not args.skip_ram_gate and avail_ram_gb < args.min_free_ram_gb:
        raise RuntimeError(
            f"空闲物理内存门禁阻断：当前可用 {avail_ram_gb:.2f} GiB < 要求 {args.min_free_ram_gb:.2f} GiB；"
            f"请先关闭模拟器/高内存进程释放内存后再启动训练。"
        )

    t0 = time.time()
    work_v3.mkdir(parents=True, exist_ok=True)
    ext4 = args.ext4_work
    if args.reuse_ext4:
        reusing_ext4, reuse_reason = can_reuse_ext4_segments(
            ext4,
            unstick_enabled=not args.no_unstick,
            split_list_sha256=cur_split_sha,
            phrase_ratio=args.unstick_phrase,
            rest_ratio=args.unstick_rest,
            vocab_v2_sha256=cur_vocab_sha,
            lex2_v2_sha256=cur_lex2_sha,
        )
        if not reusing_ext4:
            print(f"[reuse_ext4 rejected] reason={reuse_reason} -> 清空 ext4 并从原始语料重跑分词与拆词", flush=True)
    else:
        reusing_ext4 = False
    if not reusing_ext4 and ext4.exists():
        shutil.rmtree(ext4)
    (ext4 / "tmp").mkdir(parents=True, exist_ok=True)
    (ext4 / "lm_trie").mkdir(parents=True, exist_ok=True)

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

    print("=== [v3 Step 1] 构建 web_v3.clean.txt、执行单遍 Viterbi 分词并确定性拆开粘词 ===", flush=True)
    web_v3_ext4 = ext4 / "web_v3.clean.txt"
    chat_ext4 = ext4 / "chat.clean.txt"
    lex2_ext4 = ext4 / "lex2_v2.tsv"
    tuning_ext4 = ext4 / "tuning_v2.seg"
    vocab_ext4 = ext4 / "allowed_vocab_v2.txt"

    shutil.copy2(lex2_v2_path, lex2_ext4)
    if tuning_v2_path.is_file():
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
        unstick_stats: dict[str, object] = {"note": "reused_verified_ext4_unstick_segments"}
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

        filter_seg_to_vocab(chat_seg, chat_invoc_seg, vocab_set)
        filter_seg_to_vocab(web_seg, web_invoc_seg, vocab_set)
        web_seg.unlink(missing_ok=True)
        chat_seg.unlink(missing_ok=True)

        if not args.no_unstick:
            print(
                f"=== [v3 Step 1-B] 确定性拆开粘词 (phrase={args.unstick_phrase}, rest={args.unstick_rest}, "
                f"entries={len(split_table)}) 并核验去空格 SHA-256 ===",
                flush=True,
            )
            chat_unstick = unstick_segmented_file_verified(chat_invoc_seg, chat_invoc_seg, split_table)
            print("  [unstick chat_v3_invoc.seg]", json.dumps(chat_unstick, ensure_ascii=False), flush=True)
            web_unstick = unstick_segmented_file_verified(web_invoc_seg, web_invoc_seg, split_table)
            print("  [unstick web_v3_invoc.seg]", json.dumps(web_unstick, ensure_ascii=False), flush=True)
            unstick_stats = {
                "enabled": True,
                "split_list_sha256": cur_split_sha,
                "phrase_ratio": args.unstick_phrase,
                "rest_ratio": args.unstick_rest,
                "loaded_entries": len(split_table),
                "chat": chat_unstick,
                "web_v3": web_unstick,
            }
        else:
            unstick_stats = {"enabled": False}
        write_seg_ready_marker(
            ext4,
            unstick_enabled=not args.no_unstick,
            split_list_sha256=cur_split_sha,
            phrase_ratio=args.unstick_phrase,
            rest_ratio=args.unstick_rest,
            vocab_v2_sha256=cur_vocab_sha,
            lex2_v2_sha256=cur_lex2_sha,
        )
    del split_table
    del vocab_set

    def compile_q8b4_raw(arpa_p: Path, lm_p: Path) -> tuple[int, dict[str, float]]:
        run_cmd([
            str(build_binary), "-T", str(ext4 / "lm_trie"), "-S", args.trie_sort_mem,
            "-a", "22", "-q", "8", "-b", "4", "trie", str(arpa_p), str(lm_p),
        ])
        sz = lm_p.stat().st_size
        ppl = query_perplexity(query, lm_p, tuning_ext4) if tuning_ext4.is_file() else {}
        return sz, ppl

    # =========================================================================
    # K in {1, 4, 12} 三档分别训练、四项硬自检与导出（未达标档采集 p2=3 诊断且不中断后续 K）
    # =========================================================================
    print(f"=== [v3 Step 2] 训练 K in {list(k_list)} 三档候选模型 (q8b4) 并全量采集/导出 ===", flush=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_k(k: int) -> None:
        comb_seg = ext4 / f"combined_v3_k{k}.seg"
        with open(comb_seg, "wb") as fout:
            with open(web_invoc_seg, "rb") as fw:
                shutil.copyfileobj(fw, fout, length=1 << 20)
            c_bytes = chat_invoc_seg.read_bytes()
            for _ in range(k):
                fout.write(c_bytes)
            del c_bytes

    def _cleanup_k_temp(k: int) -> None:
        for fname in (
            f"combined_v3_k{k}.seg",
            f"rb_k{k}.tmp.arpa",
            f"rb_k{k}.tmp.lm",
            f"rb_k{k}.best.arpa",
            f"rb_k{k}.best.lm",
            f"rb_k{k}_voc.tmp",
        ):
            (ext4 / fname).unlink(missing_ok=True)

    def _remove_stale_exports(k: int) -> None:
        (export_dir / f"rb_k{k}.lm").unlink(missing_ok=True)
        (export_dir / f"rb_k{k}.arpa").unlink(missing_ok=True)

    def _eval_point(k: int, p2: int, p3_val: int, *, diagnostic_only: bool = False) -> dict[str, object]:
        comb_seg = ext4 / f"combined_v3_k{k}.seg"
        cur_arpa = ext4 / f"rb_k{k}.tmp.arpa"
        cur_lm = ext4 / f"rb_k{k}.tmp.lm"
        best_k_arpa = ext4 / f"rb_k{k}.best.arpa"
        best_k_lm = ext4 / f"rb_k{k}.best.lm"

        def _run_lmplz(bp: list[str]) -> tuple[int, dict[str, int]]:
            log_out = run_cmd([
                str(lmplz), "-o", "3", "-S", args.lmplz_sort_mem, "-T", str(ext4 / "tmp"),
                "--vocab_estimate", "360000", "--discount_fallback", "--skip_symbols",
                "--limit_vocab_file", str(vocab_ext4), "--prune", *bp,
                "--text", str(comb_seg), "--arpa", str(cur_arpa),
            ], capture=True)
            return parse_trie_est_bytes_q8b8(log_out), read_arpa_header_counts(cur_arpa)

        def _on_diag_fit() -> dict[str, object]:
            bos = scan_arpa_bos_scores(cur_arpa)
            cur_lm.unlink(missing_ok=True)
            cur_arpa.unlink(missing_ok=True)
            out_d: dict[str, object] = {"bos_pronoun_log10_probs": bos}
            if "他" in bos and "它" in bos:
                out_d["bos_ta_minus_it_log10"] = round(bos["他"] - bos["它"], 4)
            return out_d

        def _on_qual_fit() -> None:
            os.replace(cur_lm, best_k_lm)
            os.replace(cur_arpa, best_k_arpa)

        def _on_nonfit() -> None:
            cur_lm.unlink(missing_ok=True)
            cur_arpa.unlink(missing_ok=True)

        return evaluate_prune_point_with_gates(
            k=k,
            p2=p2,
            p3=p3_val,
            diagnostic_only=diagnostic_only,
            run_lmplz_cb=_run_lmplz,
            compile_and_score_cb=lambda: compile_q8b4_raw(cur_arpa, cur_lm),
            on_discard_arpa_cb=lambda: cur_arpa.unlink(missing_ok=True),
            on_qualified_fit_cb=_on_qual_fit,
            on_diagnostic_fit_cb=_on_diag_fit,
            on_nonfit_compiled_cb=_on_nonfit,
        )

    def _finalize_qualified_k(k: int, best_k_meta: dict[str, object]) -> dict[str, object]:
        best_k_arpa = ext4 / f"rb_k{k}.best.arpa"
        best_k_lm = ext4 / f"rb_k{k}.best.lm"
        if not best_k_lm.is_file() or not best_k_arpa.is_file():
            raise RuntimeError(f"K={k} 缺少已选定的 best.lm / best.arpa 临时产物")
        audit_k = audit_v3_lm_and_arpa(
            f"rb_k{k}", extract_vocab_py, best_k_lm, best_k_arpa, approved_133, ext4 / f"rb_k{k}_voc.tmp"
        )
        dst_lm = export_dir / f"rb_k{k}.lm"
        dst_arpa = export_dir / f"rb_k{k}.arpa"
        shutil.copy2(best_k_lm, dst_lm)
        shutil.copy2(best_k_arpa, dst_arpa)
        best_k_lm.unlink(missing_ok=True)
        best_k_arpa.unlink(missing_ok=True)
        print(f"=== [EXPORTED K={k}] -> {dst_lm} ({dst_lm.stat().st_size} B) & {dst_arpa} ===", flush=True)
        return {
            "K": k,
            "selected_prune": best_k_meta["prune"],
            "diagnostic_unsplit_tuning_ppl": best_k_meta.get("diagnostic_unsplit_tuning_ppl", {}),
            "hard_self_checks": audit_k,
            "files": {
                f"rb_k{k}.lm": {
                    "bytes": dst_lm.stat().st_size,
                    "sha256": sha256_file(dst_lm),
                },
                f"rb_k{k}.arpa": {
                    "bytes": dst_arpa.stat().st_size,
                    "sha256": sha256_file(dst_arpa),
                },
            },
        }

    early_stop_err: RequireP2EarlyStopError | None = None
    try:
        rb_grid, exported_candidates, unexported_diagnostics = run_multi_k_search(
            k_list=k_list,
            prepare_k_cb=_prepare_k,
            eval_point_cb=_eval_point,
            finalize_qualified_k_cb=_finalize_qualified_k,
            remove_stale_exports_cb=_remove_stale_exports,
            cleanup_k_temp_cb=_cleanup_k_temp,
            require_p2=args.require_p2,
        )
    except RequireP2EarlyStopError as exc:
        early_stop_err = exc
        rb_grid = exc.rb_grid
        exported_candidates = exc.exported_candidates
        unexported_diagnostics = exc.unexported_diagnostics

    try:
        kenlm_commit = subprocess.check_output(
            ["git", "-C", str(args.kenlm_repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "1d79ab66aa64467b68460c09de64e0d22951b695"
    except Exception:
        kenlm_commit = "1d79ab66aa64467b68460c09de64e0d22951b695"

    manifest_payload: dict[str, object] = {
        "schema_version": "stage1_lm_v3_unstick_multi_k",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "kenlm_commit": kenlm_commit,
        "selection_policy": "export_all_k_for_harmony_step4_engine_eval (perplexity_auto_selection_abolished)",
        "k_list": list(k_list),
        "p2_search_order": list(P2_SEARCH_ORDER),
        "require_p2": args.require_p2,
        "max_lm_bytes_cap": MAX_LM_BYTES,
        "min_2gram_floor": MIN_2GRAM_COUNT,
        "max_q8b8_precheck_bytes": MAX_Q8B8_PRECHECK_BYTES,
        "quantization": "build_binary -a 22 -q 8 -b 4 trie (q8b4, no -s)",
        "inputs": {
            "allowed_vocab_v2_sha256": cur_vocab_sha,
            "lex2_v2_sha256": cur_lex2_sha,
            "tuning_v2_seg_sha256": sha256_file(tuning_v2_path) if tuning_v2_path.is_file() else None,
        },
        "web_v3_corpus_hygiene": {
            **filter_stats,
            "web_v3_clean_sha256": web_v3_sha256,
            "core_word_seg_counts": seg_core_hits,
        },
        "unstick_post_segmentation": unstick_stats,
        "search_grid_trace": rb_grid,
        "exported_candidates": exported_candidates,
        "unexported_diagnostics": unexported_diagnostics,
    }
    if early_stop_err is not None:
        manifest_payload["early_stopped_require_p2"] = early_stop_err.detail

    manifest_out = export_dir / manifest_filename
    manifest_out.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    if early_stop_err is None and should_cleanup_ext4(
        keep_ext4=args.keep_ext4,
        expected_k_list=k_list,
        exported_candidates=exported_candidates,
        unexported_diagnostics=unexported_diagnostics,
    ):
        shutil.rmtree(ext4, ignore_errors=True)
    else:
        print(
            f"[ext4 preserved] path={ext4} keep_ext4={args.keep_ext4} "
            f"early_stop={early_stop_err is not None} unexported={sorted(unexported_diagnostics.keys())}",
            flush=True,
        )

    if early_stop_err is not None:
        raise early_stop_err

    if unexported_diagnostics:
        raise RuntimeError(
            f"存在未同时满足硬门槛 (bytes <= {MAX_LM_BYTES}, 2-gram >= {MIN_2GRAM_COUNT}) 或硬自检失败的档位: "
            f"{sorted(unexported_diagnostics.keys())}；已完整写入诊断清单 {manifest_out}"
        )

    print(f"=== [v3 MULTI-K ALL DONE] exported K={list(k_list)} -> {export_dir} ===", flush=True)


if __name__ == "__main__":
    main()
