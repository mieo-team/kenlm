#!/usr/bin/env python3
"""阶段 1-A 合规公开语料拉取、双锁防泄漏剔除与简体清洗脚本。

严格遵守红线：
1. 开工强校验阶段 0 冻结移交六件套 SHA-256（任一不符立即中止）。
2. 仅使用 6 份固定 commit 合规公开语料（物理禁用 LCCC / 中文维基及各评测占用 split）。
3. 网页整站域名剔除（holdout_domains.txt）+ 整页繁体剔除（绝不繁转简）+ 整页黄赌黑垃圾词过滤 + 64-bit 全局精确去重。
4. 逐句 + 逐分句双哈希防泄漏剔除（holdout_sentences_sha256.txt：hash_a + NFKC 去空白标点符号 hash_b）。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

EXPECTED_HANDOVER = {
    "allowed_vocab.txt": (524207, "0ea5f6abffd5d8a26316c939311156460895c64298572b438eba93e760a79752"),
    "allowed_vocab_priors.tsv": (524207, "045bd81a31ecc720676c7cf9e460b91970f29ba5e309e6366d69d06ef77ecc9e"),
    "holdout_domains.txt": (1952, "92de06f428d637411f3c4e7b5348ffe10eb1c4cf05a9037da669cad7ae5e7b25"),
    "holdout_sentences_sha256.txt": (70490, "03c8bfef312bab50abd3144e23781fbe460a7473398c0892b2c9e89dea3b89b9"),
    "tuning.raw.txt": (4135, "a4522f445dcc5ef2e3d9fe6a4d3b7a3041e5914e6789210e2a6260b1126912c0"),
    "manifest.json": (-1, "125f6d3acf97d7c3516907ae9be8996bdbb14201ce7aea25cc666e6fd68606ae"),
}

FINEWEB2_COMMIT = "af9c13333eb981300149d5ca60a8e9d659b276b9"
FINEWEB2_BASE = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/{FINEWEB2_COMMIT}/data/cmn_Hani/train"
DUMP_MIN = "CC-MAIN-2022-05"
DUMP_MAX = "CC-MAIN-2024-18"

AISHELL1_SHA256 = "b5f33b9e0b47548e20a5ea4e504297f80df41d559133924c4e5b7b544c15b5c4"
CV17_TEST_SHA256 = "52f76e21956a2ff3efcb47b6e6a04dba2639c777f53d99c1df44cd781e9d1363"

# 整页垃圾词（黄赌黑产）与句级模板/联系方式/特殊标记正则
PAGE_SPAM_RE = re.compile(
    r"博彩|赌博|赌场|六合彩|时时彩|百家乐|棋牌官网|威尼斯人|葡京|澳门银河|太阳城|赌球|赔率|买码"
    r"|裸聊|约炮|成人视频|成人电影|无码|伦理片|乱伦|迷奸|强奸|黄色网站|色情网|丝袜美腿"
    r"|代孕|假证|办证刻章|代开发票|窃听器|定位器|催情|迷药|暗网"
)
SENT_NOISE_RE = re.compile(
    r"(?i)(?:</?s>|<unk>|https?://|www\.|\.com\b|\.cn\b|\.net\b|\.org\b|[a-z0-9._%+-]+@[a-z0-9.-]+|\d{5,}|[a-z0-9]{8,}|\ufffd)"
)
SENT_BOILERPLATE_RE = re.compile(
    r"版权所有|ICP备|公网安备|免责声明|转载请注明|上一篇|下一篇|点击查看|客服热线|扫码关注|登录注册|保留所有权利|隐私政策|使用条款"
)
SENT_SPLIT_RE = re.compile(r"[\r\n。！？!?；;…]+")
CLAUSE_SPLIT_RE = re.compile(r"[，,、：:——\-\s“”‘’\"'()（）《》〈〉【】\[\]「」『』·/\\|~～]+")
PURE_HAN_RE = re.compile(r"^[\u4e00-\u9fff〇]+$")
TRAD_HOST_SUFFIXES = (".tw", ".hk", ".mo", ".pixnet.net", ".udn.com", ".ettoday.net", ".lihkg.com")


def build_trad_only_chars() -> frozenset[str]:
    """从 Big5 一级常用字（5,401 字）剔除 GB2312 字符，得到零误伤简体语料的 2,073 个纯繁体特征字集合。"""
    chars: list[str] = []
    for hi in range(0xA4, 0xC6 + 1):
        for lo in list(range(0x40, 0x7E + 1)) + list(range(0xA1, 0xFE + 1)):
            try:
                ch = bytes([hi, lo]).decode("big5")
            except Exception:
                continue
            if not ("\u4e00" <= ch <= "\u9fff"):
                continue
            try:
                ch.encode("gb2312")
            except UnicodeEncodeError:
                chars.append(ch)
    return frozenset(chars)


TRAD_ONLY_CHARS = build_trad_only_chars()
TRAD_CHAR_RE = re.compile("[" + "".join(re.escape(c) for c in sorted(TRAD_ONLY_CHARS)) + "]")


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    lf = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            lf += chunk.count(b"\n")
    return h.hexdigest(), lf


def verify_handover(handover_dir: Path) -> None:
    for name, (exp_lines, exp_sha) in EXPECTED_HANDOVER.items():
        p = handover_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"缺少移交件: {p}")
        got_sha, got_lines = sha256_file(p)
        if got_sha != exp_sha:
            raise RuntimeError(f"移交件 SHA-256 不匹配 {name}: got={got_sha} != exp={exp_sha}")
        if exp_lines >= 0 and got_lines != exp_lines:
            raise RuntimeError(f"移交件行数不匹配 {name}: got={got_lines} != exp={exp_lines}")
    print("[handover] 6 件移交文件 SHA-256 与行数 100% 校验通过", flush=True)


def dual_hashes(text: str) -> tuple[str, str]:
    """与阶段 0 manifest.json rules.dual_hash 完全一致的双哈希计算。"""
    ha = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = "".join(
        ch for ch in nfkc
        if not (ch.isspace() or unicodedata.category(ch)[0] in ("Z", "C", "P", "S"))
    )
    hb = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
    return ha, hb


def is_holdout_sentence(text: str, holdout_set: set[str]) -> bool:
    ha, hb = dual_hashes(text)
    return (ha in holdout_set) or (hb in holdout_set)


def extract_host(url: str) -> str:
    if not url:
        return ""
    try:
        h = urllib.parse.urlsplit(url).hostname or ""
    except Exception:
        return ""
    return h.lower().rstrip(".")


def is_holdout_domain(host: str, domain_set: set[str]) -> bool:
    """O(labels) 判断 host == d or host.endswith('.' + d)。"""
    if not host:
        return False
    cur = host
    while True:
        if cur in domain_set:
            return True
        dot = cur.find(".")
        if dot < 0:
            return False
        cur = cur[dot + 1:]


class ExactDedupTable64:
    """定长开放寻址 64-bit 哈希去重表（支持 70% 负载因子自动扩容，彻底杜绝满表死循环）。"""

    def __init__(self, power: int = 26) -> None:
        self._init_power(power)

    def _init_power(self, power: int) -> None:
        self.power = power
        self.cap = 1 << power
        self.mask = self.cap - 1
        self._buf = bytearray(self.cap * 8)
        self._slots = memoryview(self._buf).cast("Q")
        self.size = 0
        self.grow_limit = int(self.cap * 0.70)

    def _grow(self) -> None:
        old_buf = self._buf
        old_slots = memoryview(old_buf).cast("Q")
        self._init_power(self.power + 1)
        slots = self._slots
        mask = self.mask
        for d in old_slots:
            if d != 0:
                idx = d & mask
                while slots[idx] != 0:
                    idx = (idx + 1) & mask
                slots[idx] = d
                self.size += 1
        old_slots.release()

    def add_if_new(self, text: str) -> bool:
        if self.size >= self.grow_limit:
            self._grow()
        digest = struct.unpack("<Q", hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest())[0]
        if digest == 0:
            digest = 1
        idx = digest & self.mask
        slots = self._slots
        mask = self.mask
        while True:
            cur = slots[idx]
            if cur == 0:
                slots[idx] = digest
                self.size += 1
                return True
            if cur == digest:
                return False
            idx = (idx + 1) & mask


def clean_clauses_from_text(
    raw_text: str,
    holdout_hashes: set[str],
    min_len: int,
    max_len: int,
    check_boilerplate: bool,
    stats: dict[str, int],
    dedup: ExactDedupTable64 | None = None,
    max_clauses_per_doc: int = 0,
) -> list[str]:
    out: list[str] = []
    for raw_sent in SENT_SPLIT_RE.split(raw_text):
        if max_clauses_per_doc > 0 and len(out) >= max_clauses_per_doc:
            break
        s = raw_sent.strip()
        if not s:
            continue
        if is_holdout_sentence(s, holdout_hashes):
            stats["dropped_holdout_hash"] += 1
            continue
        if SENT_NOISE_RE.search(s):
            stats["dropped_noisy"] += 1
            continue
        if check_boilerplate and SENT_BOILERPLATE_RE.search(s):
            stats["dropped_boilerplate"] += 1
            continue
        for clause in CLAUSE_SPLIT_RE.split(s):
            if max_clauses_per_doc > 0 and len(out) >= max_clauses_per_doc:
                break
            if not clause:
                continue
            n = len(clause)
            if n < min_len or n > max_len:
                stats["dropped_len"] += 1
                continue
            if not PURE_HAN_RE.match(clause):
                stats["dropped_non_han"] += 1
                continue
            if TRAD_CHAR_RE.search(clause):
                stats["dropped_trad_clause"] += 1
                continue
            # 纯汉字串 NFKC 可能把兼容汉字归一，严格执行完整双哈希校验
            ha = hashlib.sha256(clause.encode("utf-8")).hexdigest()
            if ha in holdout_hashes:
                stats["dropped_holdout_hash"] += 1
                continue
            nfkc_c = unicodedata.normalize("NFKC", clause)
            if nfkc_c != clause:
                hb = hashlib.sha256(nfkc_c.encode("utf-8")).hexdigest()
                if hb in holdout_hashes:
                    stats["dropped_holdout_hash"] += 1
                    continue
            if dedup is not None and not dedup.add_if_new(clause):
                stats["dropped_dup"] += 1
                continue
            out.append(clause)
    return out


def process_spoken_corpora(
    stage0_cache: Path,
    raw_spoken_dir: Path,
    holdout_hashes: set[str],
    out_chat_file: Path,
) -> dict[str, dict[str, int]]:
    spoken_stats: dict[str, dict[str, int]] = {}
    all_clauses: list[str] = []

    def make_counter() -> dict[str, int]:
        return {
            "raw_records": 0,
            "excluded_split": 0,
            "dropped_holdout_hash": 0,
            "dropped_noisy": 0,
            "dropped_boilerplate": 0,
            "dropped_len": 0,
            "dropped_non_han": 0,
            "dropped_trad_clause": 0,
            "dropped_dup": 0,
            "kept_clauses": 0,
        }

    # 1. CrossWOZ (train + val, 排除 test.json.zip)
    st = make_counter()
    for zname in ("crosswoz_train.json.zip", "crosswoz_val.json.zip"):
        with zipfile.ZipFile(raw_spoken_dir / zname) as zf:
            obj = json.loads(zf.read(zf.namelist()[0]).decode("utf-8"))
            for dial in obj.values():
                for msg in dial.get("messages", ()):
                    st["raw_records"] += 1
                    content = msg.get("content", "")
                    clauses = clean_clauses_from_text(content, holdout_hashes, 2, 50, False, st)
                    st["kept_clauses"] += len(clauses)
                    all_clauses.extend(clauses)
    spoken_stats["crosswoz"] = st

    # 2. KdConv ({film,music,travel}/{train,dev}.json, 排除 test.json)
    st = make_counter()
    for domain in ("film", "music", "travel"):
        for split in ("train", "dev"):
            arr = json.loads((raw_spoken_dir / f"kdconv_{domain}_{split}.json").read_text(encoding="utf-8"))
            for dial in arr:
                for msg in dial.get("messages", ()):
                    st["raw_records"] += 1
                    content = msg.get("message", "")
                    clauses = clean_clauses_from_text(content, holdout_hashes, 2, 50, False, st)
                    st["kept_clauses"] += len(clauses)
                    all_clauses.extend(clauses)
    spoken_stats["kdconv"] = st

    # 3. AISHELL-1 (校验缓存哈希，排除 speaker_num >= 764)
    st = make_counter()
    a1_path = stage0_cache / "aishell1_transcript_v0.8.txt"
    a1_sha, _ = sha256_file(a1_path)
    if a1_sha != AISHELL1_SHA256:
        raise RuntimeError(f"AISHELL-1 SHA-256 不匹配: {a1_sha}")
    with open(a1_path, encoding="utf-8") as f:
        for ln in f:
            parts = ln.strip().split()
            if len(parts) < 2:
                continue
            st["raw_records"] += 1
            utt = parts[0]
            s_idx = utt.find("S")
            if s_idx < 0 or not utt[s_idx + 1 : s_idx + 5].isdigit() or int(utt[s_idx + 1 : s_idx + 5]) >= 764:
                st["excluded_split"] += 1
                continue
            text = "".join(parts[1:])
            clauses = clean_clauses_from_text(text, holdout_hashes, 2, 50, False, st)
            st["kept_clauses"] += len(clauses)
            all_clauses.extend(clauses)
    spoken_stats["aishell1"] = st

    # 4. AISHELL-3 (仅 train/content.txt，排除 test/content.txt)
    st = make_counter()
    with open(raw_spoken_dir / "aishell3_train_content.txt", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or "\t" not in ln:
                continue
            st["raw_records"] += 1
            _, rhs = ln.split("\t", 1)
            toks = rhs.split()
            han_text = "".join(toks[0::2])
            clauses = clean_clauses_from_text(han_text, holdout_hashes, 2, 50, False, st)
            st["kept_clauses"] += len(clauses)
            all_clauses.extend(clauses)
    spoken_stats["aishell3"] = st

    # 5. Common Voice 17.0 (读取 test.tsv 构造物理黑名单，遍历 train/dev/validated 并按提示句去重)
    st = make_counter()
    cv_test_path = stage0_cache / "cv17_zh_cn_test.tsv"
    cv_test_sha, _ = sha256_file(cv_test_path)
    if cv_test_sha != CV17_TEST_SHA256:
        raise RuntimeError(f"CV17 test.tsv SHA-256 不匹配: {cv_test_sha}")
    test_paths: set[str] = set()
    test_sids: set[str] = set()
    test_sents: set[str] = set()
    test_hashes: set[str] = set()
    with open(cv_test_path, encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        i_path = hdr.index("path")
        i_sid = hdr.index("sentence_id")
        i_sent = hdr.index("sentence")
        for ln in f:
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) <= max(i_path, i_sid, i_sent):
                continue
            if cols[i_path]:
                test_paths.add(cols[i_path])
            if cols[i_sid]:
                test_sids.add(cols[i_sid])
            sent = cols[i_sent].strip()
            if sent:
                test_sents.add(sent)
                ha, hb = dual_hashes(sent)
                test_hashes.add(ha)
                test_hashes.add(hb)

    seen_cv_prompts: set[str] = set()
    for fname in ("cv17_zh_cn_train.tsv", "cv17_zh_cn_dev.tsv", "cv17_zh_cn_validated.tsv"):
        with open(raw_spoken_dir / fname, encoding="utf-8") as f:
            hdr = f.readline().rstrip("\r\n").split("\t")
            i_path = hdr.index("path")
            i_sid = hdr.index("sentence_id")
            i_sent = hdr.index("sentence")
            for ln in f:
                cols = ln.rstrip("\r\n").split("\t")
                if len(cols) <= max(i_path, i_sid, i_sent):
                    continue
                st["raw_records"] += 1
                sent = cols[i_sent].strip()
                if not sent:
                    continue
                ha, hb = dual_hashes(sent)
                if (
                    cols[i_path] in test_paths
                    or (cols[i_sid] and cols[i_sid] in test_sids)
                    or sent in test_sents
                    or ha in test_hashes
                    or hb in test_hashes
                ):
                    st["excluded_split"] += 1
                    continue
                if sent in seen_cv_prompts:
                    st["dropped_dup"] += 1
                    continue
                seen_cv_prompts.add(sent)
                clauses = clean_clauses_from_text(sent, holdout_hashes, 2, 50, False, st)
                st["kept_clauses"] += len(clauses)
                all_clauses.extend(clauses)
    spoken_stats["cv17"] = st

    out_chat_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_chat_file.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as out:
        for c in all_clauses:
            out.write(c + "\n")
    os.replace(tmp, out_chat_file)
    print(f"[spoken] 完成 5 份口语语料清洗: 共 {len(all_clauses)} 条分句 -> {out_chat_file}", flush=True)
    for k, v in spoken_stats.items():
        print(f"  - {k}: {v}", flush=True)
    return spoken_stats


def http_range_get(url: str, start: int, end_inclusive: int, retries: int = 6) -> bytes:
    expected = end_inclusive - start + 1
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end_inclusive}",
                    "User-Agent": "zcubed-stage1-lm/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(f"Range 长度不完整: got={len(data)} exp={expected}")
            return data
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(min(2.0 * attempt, 10.0))
    raise RuntimeError("unreachable")


class SparseParquetBuffer(io.RawIOBase):
    def __init__(self, file_size: int, segments: list[tuple[int, bytes]]) -> None:
        self.size = file_size
        self.pos = 0
        self.segments = sorted(segments, key=lambda x: x[0])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n < 0:
            n = self.size - self.pos
        p = self.pos
        for s, buf in self.segments:
            end = s + len(buf)
            if s <= p:
                if p + n <= end:
                    off = p - s
                    self.pos += n
                    return buf[off : off + n]
            else:
                break
        raise IOError(f"未映射的 Parquet 读取区间: pos={p}, len={n}")


def fetch_fineweb_shard_table(shard_idx: int, workers: int = 8) -> tuple[pa.Table, int]:
    shard_name = f"000_{shard_idx:05d}.parquet"
    url = f"{FINEWEB2_BASE}/{shard_name}"
    req0 = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "zcubed-stage1-lm/1.0"})
    with urllib.request.urlopen(req0, timeout=30) as resp:
        file_size = int(resp.headers["Content-Range"].split("/")[-1])

    tail8 = http_range_get(url, file_size - 8, file_size - 1)
    flen = struct.unpack("<I", tail8[:4])[0]
    footer_start = file_size - 8 - flen
    footer = http_range_get(url, footer_start, file_size - 1)
    md = pq.ParquetFile(io.BytesIO(b"PAR1" + footer)).metadata

    c_dump = next(i for i in range(md.num_columns) if md.row_group(0).column(i).path_in_schema == "dump")
    hit_rgs: list[int] = []
    spans: list[tuple[int, int]] = []
    for r in range(md.num_row_groups):
        st = md.row_group(r).column(c_dump).statistics
        if st.max >= DUMP_MIN and st.min <= DUMP_MAX:
            hit_rgs.append(r)
            rg = md.row_group(r)
            for c in range(md.num_columns):
                col = rg.column(c)
                if col.path_in_schema in ("text", "url", "dump"):
                    s = col.data_page_offset
                    if col.has_dictionary_page and col.dictionary_page_offset and col.dictionary_page_offset < s:
                        s = col.dictionary_page_offset
                    spans.append((s, s + col.total_compressed_size))

    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if not merged or s > merged[-1][1] + 131072:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)

    # 切分为 ~16 MiB 并行 Range 块以跑满带宽
    CHUNK = 16 * 1024 * 1024
    tasks: list[tuple[int, int]] = []
    for s, e in merged:
        cur = s
        while cur < e:
            nxt = min(cur + CHUNK, e)
            tasks.append((cur, nxt - 1))
            cur = nxt

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(lambda se: (se[0], http_range_get(url, se[0], se[1])), tasks))

    # 重新拼合相邻区间供 PyArrow 零拷贝读取
    by_merged: list[tuple[int, bytes]] = [(0, b"PAR1"), (footer_start, footer)]
    part_idx = 0
    for s, e in merged:
        bufs: list[bytes] = []
        cur = s
        while part_idx < len(parts) and parts[part_idx][0] < e:
            assert parts[part_idx][0] == cur
            b = parts[part_idx][1]
            bufs.append(b)
            cur += len(b)
            part_idx += 1
        by_merged.append((s, b"".join(bufs)))

    dl_bytes = sum(e - s for s, e in merged) + len(footer)
    spf = SparseParquetBuffer(file_size, by_merged)
    tbl = pq.ParquetFile(pa.PythonFile(spf, mode="r")).read_row_groups(hit_rgs, columns=["text", "url", "dump"])
    return tbl, dl_bytes


def process_fineweb2(
    holdout_domains: set[str],
    holdout_hashes: set[str],
    shards_dir: Path,
    out_web_file: Path,
    num_shards: int = 16,
    workers: int = 12,
    max_clauses_per_doc: int = 14,
    max_docs_per_host: int = 600,
) -> dict[str, object]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    dedup = ExactDedupTable64(power=26)  # 初始 67,108,864 槽，超 70% 自动扩容
    host_doc_counts: dict[str, int] = {}

    agg: dict[str, int] = {
        "downloaded_bytes": 0,
        "scanned_rows": 0,
        "dump_matched_docs": 0,
        "dropped_holdout_domain_docs": 0,
        "dropped_host_cap_docs": 0,
        "dropped_trad_host_docs": 0,
        "dropped_trad_page_docs": 0,
        "dropped_spam_page_docs": 0,
        "kept_docs": 0,
        "dropped_holdout_hash": 0,
        "dropped_noisy": 0,
        "dropped_boilerplate": 0,
        "dropped_len": 0,
        "dropped_non_han": 0,
        "dropped_trad_clause": 0,
        "dropped_dup": 0,
        "kept_clauses": 0,
    }
    per_shard: list[dict[str, object]] = []

    t_start = time.time()
    # 使用单线程预取池把下一分片的网络 I/O 与当前分片的 CPU 清洗流水线重叠
    with ThreadPoolExecutor(max_workers=1) as prefetch_pool, open(
        out_web_file.with_suffix(".tmp"), "w", encoding="utf-8", newline="\n"
    ) as out_f:
        next_future = prefetch_pool.submit(fetch_fineweb_shard_table, 0, workers) if num_shards > 0 else None
        for idx in range(num_shards):
            t0 = time.time()
            assert next_future is not None
            tbl, dl_bytes = next_future.result()
            if idx + 1 < num_shards:
                next_future = prefetch_pool.submit(fetch_fineweb_shard_table, idx + 1, workers)
            else:
                next_future = None

            agg["downloaded_bytes"] += dl_bytes
            texts = tbl["text"].to_pylist()
            urls = tbl["url"].to_pylist()
            dumps = tbl["dump"].to_pylist()
            del tbl

            shard_clauses = 0
            shard_docs = 0
            for text, url, dump in zip(texts, urls, dumps):
                agg["scanned_rows"] += 1
                if not dump or dump < DUMP_MIN or dump > DUMP_MAX:
                    continue
                agg["dump_matched_docs"] += 1
                host = extract_host(url)
                if is_holdout_domain(host, holdout_domains):
                    agg["dropped_holdout_domain_docs"] += 1
                    continue
                if host.endswith(TRAD_HOST_SUFFIXES):
                    agg["dropped_trad_host_docs"] += 1
                    continue
                if host:
                    hc = host_doc_counts.get(host, 0)
                    if hc >= max_docs_per_host:
                        agg["dropped_host_cap_docs"] += 1
                        continue
                if not text or len(text) < 12:
                    continue
                # 整页繁体检测：命中 >= 2 个纯繁体字或短页命中 1 个即整页丢弃
                trad_hits = len(TRAD_CHAR_RE.findall(text))
                if trad_hits >= 2 or (trad_hits == 1 and len(text) < 350):
                    agg["dropped_trad_page_docs"] += 1
                    continue
                if PAGE_SPAM_RE.search(text):
                    agg["dropped_spam_page_docs"] += 1
                    continue

                if host:
                    host_doc_counts[host] = host_doc_counts.get(host, 0) + 1
                agg["kept_docs"] += 1
                shard_docs += 1
                clauses = clean_clauses_from_text(
                    text,
                    holdout_hashes,
                    min_len=4,
                    max_len=50,
                    check_boilerplate=True,
                    stats=agg,
                    dedup=dedup,
                    max_clauses_per_doc=max_clauses_per_doc,
                )
                if clauses:
                    out_f.write("\n".join(clauses) + "\n")
                    shard_clauses += len(clauses)

            out_f.flush()
            agg["kept_clauses"] += shard_clauses
            dt = time.time() - t0
            elapsed = time.time() - t_start
            pct = int((idx + 1) * 100 / num_shards)
            rec = {
                "shard": f"000_{idx:05d}.parquet",
                "dl_mb": round(dl_bytes / 1e6, 2),
                "kept_docs": shard_docs,
                "kept_clauses": shard_clauses,
                "cum_clauses": agg["kept_clauses"],
                "sec": round(dt, 1),
            }
            per_shard.append(rec)
            print(
                f"AGY_PROGRESS {pct} | [fineweb2 {idx+1}/{num_shards}] {rec['shard']} "
                f"dl={rec['dl_mb']}MB docs={shard_docs} clauses=+{shard_clauses} "
                f"cum={agg['kept_clauses']} dt={rec['sec']}s total={elapsed:.0f}s",
                flush=True,
            )

    os.replace(out_web_file.with_suffix(".tmp"), out_web_file)
    return {"summary": agg, "shards": per_shard}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0-dir", type=Path, required=True)
    ap.add_argument("--stage1-dir", type=Path, required=True)
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    handover_dir = args.stage0_dir / "handover"
    stage0_cache = args.stage0_dir / "cache"
    raw_spoken_dir = args.stage1_dir / "raw_spoken"
    work_dir = args.stage1_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    verify_handover(handover_dir)

    holdout_domains = {
        ln.strip().lower().rstrip(".")
        for ln in (handover_dir / "holdout_domains.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    holdout_hashes = {
        ln.strip().lower()
        for ln in (handover_dir / "holdout_sentences_sha256.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    # 自检双哈希函数口径：验证 tuning.raw.txt 在 holdout_hashes 中的命中数
    tuning_lines = (handover_dir / "tuning.raw.txt").read_text(encoding="utf-8").splitlines()
    tuning_hits = sum(1 for ln in tuning_lines if is_holdout_sentence(ln, holdout_hashes))
    print(
        f"[audit] holdout_domains={len(holdout_domains)} holdout_hashes={len(holdout_hashes)} "
        f"tuning_self_test_hits={tuning_hits}/{len(tuning_lines)}",
        flush=True,
    )
    if tuning_hits != len(tuning_lines):
        raise RuntimeError(f"双哈希自检未全量命中 tuning.raw.txt: {tuning_hits}/{len(tuning_lines)}")

    chat_file = work_dir / "chat.clean.txt"
    web_file = work_dir / "web.clean.txt"

    spoken_stats = process_spoken_corpora(stage0_cache, raw_spoken_dir, holdout_hashes, chat_file)
    web_stats = process_fineweb2(
        holdout_domains, holdout_hashes, work_dir / "web_shards", web_file, args.num_shards, args.workers
    )

    chat_sha, chat_lines = sha256_file(chat_file)
    web_sha, web_lines = sha256_file(web_file)

    stats_out = {
        "handover_verified": True,
        "tuning_dual_hash_self_test": f"{tuning_hits}/{len(tuning_lines)}",
        "spoken": spoken_stats,
        "spoken_total_clauses": chat_lines,
        "spoken_clean_sha256": chat_sha,
        "fineweb2": web_stats,
        "web_total_clauses": web_lines,
        "web_clean_sha256": web_sha,
    }
    (work_dir / "cleaning_stats.json").write_text(
        json.dumps(stats_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[done] chat={chat_lines} lines, web={web_lines} lines -> cleaning_stats.json", flush=True)


if __name__ == "__main__":
    main()
