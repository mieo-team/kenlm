# Stage 1-A 合规公开语料清洗、分词与双路线语言模型训练流水线

本目录存放鸿蒙输入法阶段 1-A 可复现 3-gram 语言模型（`zh_CN.lm` / `lm.arpa.zst`）与未登录新词挖掘（`mined_new_words_candidates.tsv`）工具链，不包含任何语料文本或二进制模型文件。

## 合规与防泄漏约束

1. **前置移交件哈希门禁**：启动时强制校验阶段 0-A（`#291`）冻结移交六件套（`allowed_vocab.txt`、`allowed_vocab_priors.tsv`、`holdout_domains.txt`、`holdout_sentences_sha256.txt`、`tuning.raw.txt`、`manifest.json`）的 SHA-256 与行数，并自检 `tuning.raw.txt` `4135/4135` 全量命中双哈希集合。
2. **仅限 6 份固定提交合规公开语料**（物理禁用 LCCC 与中文维基，排除全部评测 split）：
   - `HuggingFaceFW/fineweb-2`（`af9c13333eb981300149d5ca60a8e9d659b276b9`，仅 `data/cmn_Hani/train/000_00000..000_00015.parquet` 中 `CC-MAIN-2022-05 .. CC-MAIN-2024-18` 行组）
   - `thu-coai/CrossWOZ`（`df82c9fdff91b9b130f2d6b89110d3870ba6260e`，仅 `train` + `val`，排除 `test.json.zip`）
   - `thu-coai/KdConv`（`653db76432de09a004ba708a68f8bbd5500e6bec`，仅 `{film,music,travel}/{train,dev}.json`，排除 `test.json`）
   - `AISHELL/AISHELL-1`（`bbe295d530192a4cd41644b711c9aecd087df653`，仅文字稿且排除 `speaker_num >= 764`）
   - `AISHELL/AISHELL-3`（`f20d5db4a31fe779ef07bb1af4ea92da5c786622`，仅 `train/content.txt` 文字稿）
   - `fsicoli/common_voice_17_0`（`8262c16bf297c87a9cd88c51997c4758ed7a8ba2`，`zh-CN` 仅文字稿，物理剔除 `test.tsv` 覆盖条目）
3. **仅留简体与体积硬门禁**：
   - 基于 `Big5 一级字 \ GB2312`（2,073 个零误伤纯繁体特征字）+ `.tw/.hk/.mo` 域名整页丢弃繁体网页（绝不繁转简）；
   - 输出格式统一采用 `build_binary -a 22 -q 8 -b 4 trie`（`q8b4`，**不加 `-s`**，保留真实 `<s>` / `</s>`；早期 v1/v2 对照脚本使用 `-b 8`），体积硬上限 `<= 40,623,879 B`。

## 复现命令

1. 拉取并清洗语料（Windows / Linux Python 均可，需 `pyarrow`）：
   ```bash
   python scripts/stage1_lm/clean_and_extract.py \
     --stage0-dir <zc-deps-build>/stage0_eval \
     --stage1-dir <zc-deps-build>/stage1_lm \
     --num-shards 16 --workers 8
   ```
2. 在 Linux / WSL2 编译 `kenlm`（`zcubed@87320738`）与分词器并执行双路线训练：
   ```bash
   cmake -G Ninja -S . -B /tmp/stage1_kenlm_build \
     -DCMAKE_BUILD_TYPE=Release -DKENLM_MAX_ORDER=3 -DEIGEN3_FOUND=ON -DENABLE_INTERPOLATE=ON -DCOMPILE_TESTS=OFF
   ninja -C /tmp/stage1_kenlm_build lmplz interpolate build_binary query
   g++ -O3 -std=c++17 -pthread <language-model-kenlm>/segment.cc -o /tmp/stage1_kenlm_build/bin/segment

   python3 scripts/stage1_lm/train_dual_routes.py \
     --kenlm-repo . \
     --ktools-dir <language-model-kenlm> \
     --handover-dir <zc-deps-build>/stage0_eval/handover \
     --stage1-dir <zc-deps-build>/stage1_lm
   ```
3. **Stage 1-A v2 精准复训（修复冷启动双字词塌缩 + 精简词表释放 2-gram 预算）**：
   - 构建受控高质词表 `allowed_vocab_v2.txt` 与防塌缩口语先验 `lex1_v2.tsv`（复用已清洗语料，零联网）：
     ```bash
     python scripts/stage1_lm/build_vocab_v2.py \
       --harmony-tools <harmony>/tools \
       --harmony-libime-data <harmony>/data/libime \
       --spoken-sources <zc-deps>/spoken-sources \
       --handover-dir <zc-deps-build>/stage0_eval/handover \
       --review-tsv <zc-deps-build>/stage1_lm/mined_new_words_review.tsv \
       --out-dir <zc-deps-build>/stage1_lm/work_v2
     ```
   - 在 Linux / WSL2 执行两遍防塌缩分词、放宽 2-gram 自适应前沿搜索与三项出包硬自检（产出 `route_b_v2/`）：
     ```bash
     python3 scripts/stage1_lm/train_route_b_v2.py \
       --kenlm-repo . \
       --ktools-dir <language-model-kenlm> \
       --handover-dir <zc-deps-build>/stage0_eval/handover \
       --stage1-dir <zc-deps-build>/stage1_lm \
       --threads 16 --sort-mem 2800M
     ```
4. **Stage 1-A v3 最终版冲刺（`q8b4` 量化释放 4.4MB 容量 + `web_v3` 领域净化与句首代词修正 + 粘词确定性拆解 + `K ∈ {1, 4, 12}` 三档候选导出）**：
   - 第一步：补回现网旧版 `zh_CN.lm` 中 `old_unigram >= -5.6` 的 507 个常见地名/人名（剔除 16 个异体旧写/站点噪音词），并增量生成 `lex2_v2.tsv`：
     ```bash
     python scripts/stage1_lm/build_vocab_v2.py \
       --harmony-tools <harmony>/tools \
       --harmony-libime-data <harmony>/data/libime \
       --spoken-sources <zc-deps>/spoken-sources \
       --handover-dir <zc-deps-build>/stage0_eval/handover \
       --review-tsv <zc-deps-build>/stage1_lm/mined_new_words_review.tsv \
       --base-lex2 <zc-deps-build>/stage1_lm/work_v2/lex2_v2.tsv \
       --out-dir <zc-deps-build>/stage1_lm_1219
     ```
   - 第二步：对原始拆词名单执行三步确定性净化（删除二字 `AA` 叠词、修正 `是一+X -> 是+一X` 贪心错切、剔除必保整词前词及前 3,000 行不可拆原子词），产出仓外 `split_list_curated.tsv` 与 `split_list_audit.tsv`：
     ```bash
     python scripts/stage1_lm/curate_split_list.py \
       --raw-split-list <raw-split-list.tsv> \
       --vocab-file <zc-deps-build>/stage1_lm_1219/allowed_vocab_v2.txt \
       --out-dir <zc-deps-build>/stage1_lm_1219
     ```
   - 第三步（确认无模拟器运行且空闲物理内存 `>= 6 GiB` 后启动）：对分词后语料执行确定性拆词（`--phrase 0.8 --rest 0.3`，强制核验拆前/拆后去空格字节串 SHA-256 100% 一致），以 `-a 22 -q 8 -b 4 trie`（`q8b4`，不加 `-s`）训练 `K ∈ {1, 4, 12}` 三档并全量导出 `(rb_k{K}.lm, rb_k{K}.arpa)` 供鸿蒙真引擎选型：
     ```bash
     python3 scripts/stage1_lm/train_route_v3.py \
       --kenlm-repo . \
       --ktools-dir <language-model-kenlm> \
       --stage1-dir <zc-deps-build>/stage1_lm \
       --work-v2-dir <zc-deps-build>/stage1_lm_1219 \
       --split-list <zc-deps-build>/stage1_lm_1219/split_list_curated.tsv \
       --export-dir <zc-deps-build>/stage1_lm_1219/candidates_k1412 \
       --k-list 1,4,12 --threads 16 --lmplz-sort-mem 3000M --trie-sort-mem 4G
     ```
   - 轻量单元测试（无需大内存或编译工具）：
     ```bash
     python -m unittest discover -s scripts/stage1_lm -p "test_*.py" -v
     ```
