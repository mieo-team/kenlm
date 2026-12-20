#!/usr/bin/env python3
"""分词后确定性拆开粘词工具（集成附件《拆词.py》算法并附带流式零丢字 SHA-256 硬校验）。

算法与契约：
- 名单第 4 列为档位：1=短语（默认拆八成 --phrase 0.8），2=其余短搭配（默认拆三成 --rest 0.3）；
- 是否拆开由「整行标准空格拼接字节串 CRC32 + 词位黄金分割乘数」确定性决定，支持分片独立执行且结果 100% 可复现；
- 只改空格，不改字：流式核验输入与输出去空白字节串的 SHA-256 必须 100% 一致，任何单字节偏差立即抛异常阻断。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import zlib
from pathlib import Path

SplitTable = dict[bytes, tuple[bytes, int]]


def load_split_table(
    path: Path,
    phrase_ratio: float = 0.8,
    rest_ratio: float = 0.3,
    vocab_set: set[str] | None = None,
) -> SplitTable:
    if not (0.0 <= phrase_ratio <= 1.0 and 0.0 <= rest_ratio <= 1.0):
        raise ValueError(f"拆词比例必须在 [0, 1] 区间内: phrase={phrase_ratio}, rest={rest_ratio}")
    table: SplitTable = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw_ln in f:
            if raw_ln.startswith("#") or not raw_ln.strip():
                continue
            word, a, b, tier = raw_ln.rstrip("\r\n").split("\t")[:4]
            if not a or not b or a + b != word:
                raise ValueError(f"名单有误：{word!r} != {a!r} + {b!r}")
            if tier not in ("1", "2"):
                raise ValueError(f"名单档位非法：{word!r} tier={tier!r}")
            if vocab_set is not None and (a not in vocab_set or b not in vocab_set):
                continue
            ratio = phrase_ratio if tier == "1" else rest_ratio
            thresh = 0x100000000 if ratio >= 1.0 else int(ratio * 0x100000000)
            table[word.encode("utf-8")] = (f"{a} {b}".encode("utf-8"), thresh)
    return table


def rewrite_line_bytes(line: bytes, table: SplitTable) -> tuple[bytes, int, int]:
    """对单行分词字节串按确定性哈希拆开粘词，返回 (改写后无换行字节串, 总词数, 拆开次数)。"""
    tokens = line.split()
    total_toks = len(tokens)
    if not tokens:
        return b"", 0, 0
    seed = zlib.crc32(b" ".join(tokens))
    split_hits = 0
    for i, t in enumerate(tokens):
        hit = table.get(t)
        if hit is not None and zlib.crc32(t, (seed + i * 2654435761) & 0xFFFFFFFF) < hit[1]:
            tokens[i] = hit[0]
            split_hits += 1
    return b" ".join(tokens), total_toks, split_hits


def unstick_segmented_file_verified(
    src_path: Path,
    dst_path: Path,
    table: SplitTable,
) -> dict[str, object]:
    """流式拆开分词文件并强制校验拆前/拆后去空白字节串 SHA-256 100% 一致（O(1) 内存占用）。"""
    tmp_dst = dst_path.with_name(dst_path.name + ".unstick.tmp")
    h_in = hashlib.sha256()
    h_out = hashlib.sha256()
    line_count = 0
    in_token_count = 0
    split_count = 0

    try:
        with open(src_path, "rb") as fin, open(tmp_dst, "wb") as fout:
            for raw_line in fin:
                in_nospace = b"".join(raw_line.split())
                h_in.update(in_nospace + b"\n")

                rewritten, n_toks, n_splits = rewrite_line_bytes(raw_line, table)
                out_line = rewritten + b"\n"
                fout.write(out_line)

                out_nospace = b"".join(out_line.split())
                h_out.update(out_nospace + b"\n")

                line_count += 1
                in_token_count += n_toks
                split_count += n_splits

        sha_in = h_in.hexdigest()
        sha_out = h_out.hexdigest()
        if sha_in != sha_out:
            tmp_dst.unlink(missing_ok=True)
            raise RuntimeError(
                f"拆词零丢字校验失败 ({src_path.name}): 拆前去空格 SHA-256={sha_in} != 拆后={sha_out}"
            )
        os.replace(tmp_dst, dst_path)
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise

    return {
        "lines": line_count,
        "input_tokens": in_token_count,
        "unstick_rewritten_tokens": split_count,
        "output_tokens": in_token_count + split_count,
        "nospace_sha256_before": sha_in,
        "nospace_sha256_after": sha_out,
        "nospace_sha256_verified": True,
    }


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description="确定性拆开分词文本中的粘词并校验零丢字 SHA-256")
    ap.add_argument("list", type=Path, help="净化后的拆词名单 TSV")
    ap.add_argument("src", type=Path, help="输入 .seg 文件")
    ap.add_argument("dst", type=Path, help="输出 .seg 文件")
    ap.add_argument("--phrase", type=float, default=0.8, help="第 1 档（短语）拆开比例，默认 0.8")
    ap.add_argument("--rest", type=float, default=0.3, help="第 2 档（其余短搭配）拆开比例，默认 0.3")
    args = ap.parse_args()

    table = load_split_table(args.list, args.phrase, args.rest)
    stats = unstick_segmented_file_verified(args.src, args.dst, table)
    print(
        f"[unstick] {args.src.name} -> {args.dst.name}: lines={stats['lines']} "
        f"splits={stats['unstick_rewritten_tokens']}/{stats['input_tokens']} "
        f"nospace_sha256={stats['nospace_sha256_after']}"
    )


if __name__ == "__main__":
    main()
