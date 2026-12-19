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
   - 输出格式固定为 `build_binary -a 22 -q 8 -b 8 trie`（**不加 `-s`**，保留真实 `<s>` / `</s>`），体积硬上限 `<= 40,623,879 B`。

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
4. **Stage 1-A v3 最终版冲刺（`q8b4` 量化释放 4.4MB 容量 + `web_v3` 领域净化与句首代词修正 + 双路线同场择优）**：
   - 直接复用 `work_v2/{allowed_vocab_v2.txt, lex2_v2.tsv, tuning_v2.seg}` 与 `work/{web.clean.txt, chat.clean.txt}`，构建 `web_v3.clean.txt`，以 `-a 22 -q 8 -b 4 trie`（`q8b4`，不加 `-s`）同场评测 `route_b_v3`（`K ∈ {24, 30}`）与 `route_a_v3`（`interpolate`），通过四项出包硬自检后按最低困惑度落盘 `route_v3/`：
     ```bash
     python3 scripts/stage1_lm/train_route_v3.py \
       --kenlm-repo . \
       --ktools-dir <language-model-kenlm> \
       --stage1-dir <zc-deps-build>/stage1_lm \
       --threads 16 --lmplz-sort-mem 3000M --trie-sort-mem 4G
     ```
