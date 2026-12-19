#!/usr/bin/env python3
"""阶段 1-A 补词、拆词净化、零丢字 SHA-256 校验与 K=(1,4,12) 三档导出轻量单元测试。"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_vocab_v2 as bv  # noqa: E402
import curate_split_list as csl  # noqa: E402
import train_route_v3 as trv3  # noqa: E402
import unstick_words as uw  # noqa: E402


class TestStage1UnstickPrep(unittest.TestCase):
    def test_excluded_legacy_variants_exact_16(self) -> None:
        """核验 16 个旧异体/站点噪音剔除集（11 异体 + 5 站点后缀）精确无误。"""
        expected = {
            "做为", "好象", "什麽", "帐户", "帐号", "部份", "座落", "机率", "图象", "显着", "作好",
            "小说网", "文学城", "文学网", "网讯", "报讯",
        }
        self.assertEqual(len(bv.EXCLUDED_LEGACY_VARIANTS), 16)
        self.assertEqual(set(bv.EXCLUDED_LEGACY_VARIANTS), expected)

        # 模拟 523 词（507 正字常见词 + 16 剔除词）经过 old_unigram >= -5.6 与 EXCLUDED_LEGACY_VARIANTS 筛选
        synthetic_507 = [f"词{chr(0x4E00 + i)}" for i in range(507)]
        synthetic_all = synthetic_507 + sorted(expected)
        old_unigram = {w: -5.2 for w in synthetic_all}
        old_unigram["低频词"] = -5.61
        rescued = {
            w for w in (list(old_unigram.keys()))
            if old_unigram.get(w, -99.0) >= -5.6 and w not in bv.EXCLUDED_LEGACY_VARIANTS
        }
        self.assertEqual(len(rescued), 507)
        self.assertTrue(rescued.isdisjoint(expected))
        self.assertNotIn("低频词", rescued)

    def test_curate_split_list_three_rules_and_contracts(self) -> None:
        """核验三步拆词清洗规则：AA 叠词剔除、是一+X 扶正、不可拆保护词剔除与真短语/真搭配保留。"""
        raw_rows = [
            "#词\t前半\t后半\t档位\t常见度",
            "等等\t等\t等\t1\t-3.545",
            "看看\t看\t看\t1\t-4.100",
            "谢谢\t谢\t谢\t1\t-4.200",
            "狗狗\t狗\t狗\t2\t-4.300",
            "是一个\t是一\t个\t1\t-3.539",
            "是一种\t是一\t种\t1\t-3.588",
            "是一家\t是一\t家\t1\t-4.211",
            "是一名\t是一\t名\t1\t-4.406",
            "有一个\t有一\t个\t1\t-3.917",
            "这一领域\t这一\t领域\t1\t-5.184",
            "对不起\t对\t不起\t1\t-5.050",
            "不好意思\t不好\t意思\t1\t-5.010",
            "没关系\t没\t关系\t2\t-4.980",
            "生日\t生\t日\t2\t-4.480",
            "账号\t账\t号\t2\t-4.120",
            "优惠券\t优惠\t券\t1\t-4.650",
            "小说\t小\t说\t1\t-3.918",
            "人才\t人\t才\t1\t-3.940",
            "但是\t但\t是\t1\t-4.232",
            "于是\t于\t是\t1\t-4.673",
            "你在\t你\t在\t1\t-4.603",
            "晚安\t晚\t安\t2\t-5.327",
            "大额存单\t大额\t存单\t1\t-5.891",
            "华为\t华\t为\t1\t-4.305",
            "机动车\t机\t动车\t2\t-4.620",
            "生日快乐\t生日\t快乐\t1\t-5.229",
            "充电宝\t充电\t宝\t1\t-5.221",
            "二维码\t二维\t码\t1\t-4.472",
            "去公园\t去\t公园\t1\t-5.840",
            "明天早上\t明天\t早上\t1\t-5.967",
            "但是我\t但是\t我\t1\t-6.006",
            "吃饭\t吃\t饭\t2\t-4.445",
            "喝水\t喝\t水\t2\t-4.837",
            "打电话\t打\t电话\t2\t-4.501",
            "打球\t打\t球\t2\t-4.751",
            "发红包\t发\t红包\t2\t-5.369",
            "祝你\t祝\t你\t2\t-5.401",
            "我爱\t我\t爱\t2\t-5.193",
        ]
        vocab_set = {
            "是", "有", "一个", "一种", "一家", "一名", "这一", "领域", "一领域",
            "生日", "快乐", "充电", "宝", "二维", "码", "去", "公园", "明天", "早上", "但是", "我",
            "吃", "饭", "喝", "水", "打", "电话", "球", "发", "红包", "祝", "你", "爱",
        }
        curated, audit, summary = csl.curate_split_entries(raw_rows, vocab_set)
        csl.verify_curated_contracts(curated)

        cmap = {
            ln.split("\t")[0]: tuple(ln.split("\t")[1:4])
            for ln in curated
            if ln and not ln.startswith("#")
        }
        # 负例必须被剔除
        for w in (
            "等等", "看看", "谢谢", "狗狗", "对不起", "不好意思", "没关系", "生日", "账号",
            "优惠券", "小说", "人才", "但是", "于是", "你在", "晚安", "大额存单", "华为", "机动车",
        ):
            self.assertNotIn(w, cmap)
        # 规则 ② 修正且不误伤「这一领域」
        self.assertEqual(cmap["是一个"], ("是", "一个", "1"))
        self.assertEqual(cmap["是一种"], ("是", "一种", "1"))
        self.assertEqual(cmap["有一个"], ("有", "一个", "1"))
        self.assertEqual(cmap["这一领域"], ("这一", "领域", "1"))
        # 正例档位保持不变
        self.assertEqual(cmap["生日快乐"], ("生日", "快乐", "1"))
        self.assertEqual(cmap["吃饭"], ("吃", "饭", "2"))
        self.assertEqual(summary["removed_rule1_aa_count"], 4)
        self.assertEqual(summary["rewritten_rule2a_shiyi_count"], 4)
        self.assertEqual(summary["rewritten_rule2b_xyi_count"], 1)
        self.assertGreater(len(audit), 10)

    def test_unstick_zero_char_loss_sha256_and_determinism(self) -> None:
        """核验拆词流式去空格 SHA-256 100% 一致性、分片确定性及篡改阻断。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sp_file = td_p / "split.tsv"
            sp_file.write_text(
                "#词\t前半\t后半\t档位\n"
                "生日快乐\t生日\t快乐\t1\n"
                "但是我\t但是\t我\t1\n"
                "吃饭\t吃\t饭\t2\n"
                "祝你\t祝\t你\t2\n",
                encoding="utf-8",
                newline="\n",
            )
            table = uw.load_split_table(sp_file, phrase_ratio=0.8, rest_ratio=0.3)

            lines = [f"祝你 生日快乐 但是我 还没 吃饭 第{i}句\n" for i in range(60)]
            src = td_p / "in.seg"
            dst = td_p / "out.seg"
            src.write_text("".join(lines), encoding="utf-8", newline="\n")

            raw_before_nospace = hashlib.sha256(
                b"\n".join(b"".join(ln.encode("utf-8").split()) for ln in lines) + b"\n"
            ).hexdigest()

            stats = uw.unstick_segmented_file_verified(src, dst, table)
            self.assertTrue(stats["nospace_sha256_verified"])
            self.assertEqual(stats["nospace_sha256_before"], raw_before_nospace)
            self.assertEqual(stats["nospace_sha256_after"], raw_before_nospace)
            self.assertGreater(stats["unstick_rewritten_tokens"], 20)

            # 分两片分别拆词再拼接，必须与整份运行逐字节 100% 相同
            p1, p2 = td_p / "p1.seg", td_p / "p2.seg"
            o1, o2 = td_p / "o1.seg", td_p / "o2.seg"
            p1.write_text("".join(lines[:25]), encoding="utf-8", newline="\n")
            p2.write_text("".join(lines[25:]), encoding="utf-8", newline="\n")
            uw.unstick_segmented_file_verified(p1, o1, table)
            uw.unstick_segmented_file_verified(p2, o2, table)
            self.assertEqual(dst.read_bytes(), o1.read_bytes() + o2.read_bytes())

            # 若拆词映射表被恶意注入丢字条目，unstick_segmented_file_verified 必须立即抛异常并清理目标文件
            corrupt_table = {b"\xe5\x90\x83\xe9\xa5\xad": (b"\xe5\x90\x83 \xe6\xb0\xb4", 0x100000000)}
            bad_dst = td_p / "bad.seg"
            with self.assertRaises(RuntimeError):
                uw.unstick_segmented_file_verified(src, bad_dst, corrupt_table)
            self.assertFalse(bad_dst.exists())

    def test_k1412_pruning_grid_and_dry_run_export_plan(self) -> None:
        """核验 K=(1,4,12) 默认配置、KenLM 非递减裁剪约束 (p3>=p2) 及干跑导出计划。"""
        self.assertEqual(trv3.DEFAULT_K_LIST, (1, 4, 12))
        self.assertEqual(trv3.parse_k_list("1,4,12"), (1, 4, 12))
        self.assertEqual(trv3.MAX_LM_BYTES, 40_623_879)
        self.assertEqual(trv3.MIN_2GRAM_COUNT, 5_500_000)

        for k in (1, 4, 12):
            grids = trv3.build_pruning_grid_for_k(k)
            for p2, p3_list in grids.items():
                self.assertTrue(p3_list, f"K={k} p2={p2} 网格为空")
                self.assertEqual(p3_list, sorted(set(p3_list)))
                for p3 in p3_list:
                    self.assertGreaterEqual(p3, p2, f"K={k} 违反 KenLM p3>=p2 约束: p2={p2}, p3={p3}")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            s1 = td_p / "stage1"
            wv2 = td_p / "work_v2_custom"
            exp = td_p / "exports"
            ktools = td_p / "ktools"
            for d in (s1, wv2, ktools):
                d.mkdir(parents=True, exist_ok=True)

            vocab_words = ["是", "一个", "生日", "快乐", "生日快乐", "吃", "饭", "吃饭"] + [f"词{i}" for i in range(133)]
            (wv2 / "allowed_vocab_v2.txt").write_text("\n".join(vocab_words) + "\n", encoding="utf-8", newline="\n")
            (wv2 / "lex2_v2.tsv").write_text(
                "\n".join(f"{w}\t8.500000" for w in vocab_words) + "\n", encoding="utf-8", newline="\n"
            )
            (wv2 / "approved_new_words_133.txt").write_text(
                "\n".join(f"词{i}" for i in range(133)) + "\n", encoding="utf-8", newline="\n"
            )
            sp = td_p / "split_curated.tsv"
            sp.write_text("生日快乐\t生日\t快乐\t1\n吃饭\t吃\t饭\t2\n", encoding="utf-8", newline="\n")

            proc = subprocess.run(
                [
                    sys.executable, "-X", "utf8",
                    str(SCRIPT_DIR / "train_route_v3.py"),
                    "--kenlm-repo", str(SCRIPT_DIR.parent.parent),
                    "--ktools-dir", str(ktools),
                    "--stage1-dir", str(s1),
                    "--work-v2-dir", str(wv2),
                    "--split-list", str(sp),
                    "--export-dir", str(exp),
                    "--dry-run",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                text=True,
                encoding="utf-8",
            )
            plan = json.loads(proc.stdout)
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["k_list"], [1, 4, 12])
            self.assertEqual(plan["loaded_split_entries"], 2)
            self.assertEqual(set(plan["planned_exports"].keys()), {"1", "4", "12"})
            for k_str in ("1", "4", "12"):
                self.assertTrue(plan["planned_exports"][k_str]["lm"].endswith(f"rb_k{k_str}.lm"))
                self.assertTrue(plan["planned_exports"][k_str]["arpa"].endswith(f"rb_k{k_str}.arpa"))

            # 验证空闲内存门禁在极高阈值（99999 GiB）及未设 PYTHONUTF8 的裸进程下也能按 UTF-8 输出报错而不触发 cp936 崩溃
            bare_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
            for extra_py_flags in (["-X", "utf8"], []):
                proc_gate = subprocess.run(
                    [
                        sys.executable,
                        *extra_py_flags,
                        str(SCRIPT_DIR / "train_route_v3.py"),
                        "--kenlm-repo", str(SCRIPT_DIR.parent.parent),
                        "--ktools-dir", str(ktools),
                        "--stage1-dir", str(s1),
                        "--work-v2-dir", str(wv2),
                        "--split-list", str(sp),
                        "--min-free-ram-gb", "99999",
                    ],
                    env=bare_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                )
                self.assertNotEqual(proc_gate.returncode, 0)
                self.assertIsNotNone(proc_gate.stderr)
                self.assertIn("空闲物理内存门禁阻断", proc_gate.stderr)

    def test_ext4_seg_ready_marker_idempotency_guard(self) -> None:
        """核验 --reuse-ext4 对缺 .seg_ready.json 标记或拆词名单 SHA-256 变化的拒绝复用保护。"""
        with tempfile.TemporaryDirectory() as td:
            ext4 = Path(td)
            (ext4 / "web_v3_invoc.seg").write_text("我 爱\n", encoding="utf-8", newline="\n")
            (ext4 / "chat_v3_invoc.seg").write_text("你 好\n", encoding="utf-8", newline="\n")

            common_kw = dict(
                unstick_enabled=True,
                split_list_sha256="sha_split_v1",
                phrase_ratio=0.8,
                rest_ratio=0.3,
                vocab_v2_sha256="sha_vocab_v1",
                lex2_v2_sha256="sha_lex2_v1",
            )
            # 1) 仅有 .seg 文件但缺少 .seg_ready.json（模拟拆词中途中断）-> 必须拒绝复用
            ok, reason = trv3.can_reuse_ext4_segments(ext4, **common_kw)
            self.assertFalse(ok)
            self.assertEqual(reason, "missing_seg_ready_marker")

            # 2) 写入完整就绪标记 -> 允许复用
            trv3.write_seg_ready_marker(ext4, **common_kw)
            ok2, reason2 = trv3.can_reuse_ext4_segments(ext4, **common_kw)
            self.assertTrue(ok2)
            self.assertEqual(reason2, "ok")

            # 3) 拆词名单 SHA-256 变更 -> 必须拒绝复用
            ok3, reason3 = trv3.can_reuse_ext4_segments(
                ext4, **{**common_kw, "split_list_sha256": "sha_split_v2"}
            )
            self.assertFalse(ok3)
            self.assertEqual(reason3, "mismatch_split_list_sha256")

            # 4) 拆词开关变更 -> 必须拒绝复用
            ok4, reason4 = trv3.can_reuse_ext4_segments(
                ext4, **{**common_kw, "unstick_enabled": False, "split_list_sha256": None}
            )
            self.assertFalse(ok4)
            self.assertEqual(reason4, "mismatch_unstick_enabled")

            # 5) 标记文件损坏 -> 必须拒绝复用
            (ext4 / trv3.SEG_READY_FILENAME).write_text("{corrupt", encoding="utf-8")
            ok5, reason5 = trv3.can_reuse_ext4_segments(ext4, **common_kw)
            self.assertFalse(ok5)
            self.assertEqual(reason5, "corrupt_seg_ready_marker")

    @unittest.skipUnless(
        os.environ.get("STAGE1_VERIFY_EXTERNAL_DIR") and os.environ.get("STAGE1_MISSING_523_TSV"),
        "设置 STAGE1_VERIFY_EXTERNAL_DIR 与 STAGE1_MISSING_523_TSV 时加跑真实仓外产物核验",
    )
    def test_external_generated_artifacts_507_16_and_curated_split(self) -> None:
        ext_dir = Path(os.environ["STAGE1_VERIFY_EXTERNAL_DIR"])
        tsv_523 = Path(os.environ["STAGE1_MISSING_523_TSV"])
        vocab_set = set((ext_dir / "allowed_vocab_v2.txt").read_text(encoding="utf-8").splitlines())
        att_words = [
            ln.split("\t")[0]
            for ln in tsv_523.read_text(encoding="utf-8").splitlines()
            if ln and not ln.startswith("#")
        ]
        self.assertEqual(len(att_words), 523)
        present = [w for w in att_words if w in vocab_set]
        absent = [w for w in att_words if w not in vocab_set]
        self.assertEqual(len(present), 507)
        self.assertEqual(len(absent), 16)
        self.assertEqual(set(absent), set(bv.EXCLUDED_LEGACY_VARIANTS))

        curated_lines = (ext_dir / "split_list_curated.tsv").read_text(encoding="utf-8").splitlines()
        csl.verify_curated_contracts(curated_lines)


if __name__ == "__main__":
    unittest.main()
