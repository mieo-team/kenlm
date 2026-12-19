// 高频未登录新词挖掘工具（纯 C++17 低内存三阶段扫描：峰值内存 < 300 MB，耗时 < 20 秒）。
// 用法：mine_new_words <allowed_vocab.txt> <web.clean.txt> <chat.clean.txt> <out_top2000.tsv> [threads]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

uint64_t fnv1a64(const char *data, size_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<unsigned char>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool isBoundaryStopChar(std::string_view ch) {
    static const std::unordered_set<std::string_view> kStops = {
        "的", "了", "吗", "呢", "吧", "啊", "呀", "哦", "嘛", "呐", "着", "过",
        "是", "在", "有", "和", "与", "及", "或", "把", "被", "让", "给", "从",
        "向", "往", "对", "于", "就", "都", "也", "还", "又", "很", "太", "更",
        "最", "这", "那", "你", "我", "他", "她", "它", "们", "个", "些", "但",
        "而", "并", "且", "若", "如", "因", "所", "可", "能", "会", "要", "想"
    };
    return kStops.find(ch) != kStops.end();
}

bool hasBadMidChar(const char *base, const std::vector<size_t> &offs, size_t i, size_t k) {
    for (size_t m = 1; m + 1 < k; ++m) {
        std::string_view cm(base + offs[i + m], offs[i + m + 1] - offs[i + m]);
        if (cm == "的" || cm == "了" || cm == "吗" || cm == "呢" || cm == "吧" || cm == "是") {
            return true;
        }
    }
    return false;
}

void utf8Offsets(const char *s, size_t len, std::vector<size_t> &offs) {
    offs.clear();
    for (size_t i = 0; i < len; ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            offs.push_back(i);
        }
    }
    offs.push_back(len);
}

uint32_t decodeFirstCodepoint(const char *p, size_t bytes) {
    if (bytes == 0) return 0;
    const unsigned char b0 = static_cast<unsigned char>(p[0]);
    if (bytes >= 3 && (b0 & 0xF0) == 0xE0) {
        return ((b0 & 0x0FU) << 12) |
               ((static_cast<unsigned char>(p[1]) & 0x3FU) << 6) |
               (static_cast<unsigned char>(p[2]) & 0x3FU);
    }
    return b0;
}

double calcEntropy(const std::unordered_map<uint32_t, uint32_t> &m) {
    uint64_t tot = 0;
    for (const auto &kv : m) tot += kv.second;
    if (tot == 0) return 0.0;
    double h = 0.0;
    const double inv = 1.0 / static_cast<double>(tot);
    for (const auto &kv : m) {
        const double p = static_cast<double>(kv.second) * inv;
        h -= p * std::log2(p);
    }
    return h;
}

struct CandDetail {
    uint64_t webFreq = 0;
    uint64_t chatFreq = 0;
    std::unordered_map<uint32_t, uint32_t> leftChars;
    std::unordered_map<uint32_t, uint32_t> rightChars;
    std::string sample;
};

} // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        std::cerr << "usage: mine_new_words <allowed_vocab.txt> <web.clean.txt> <chat.clean.txt> <out.tsv> [threads]\n";
        return 1;
    }

    // 用 64-bit 哈希集合保存已知词表（仅 ~8 MB 内存，比 string set 省 10 倍内存且查找更快）
    std::unordered_set<uint64_t> vocabHashes;
    vocabHashes.reserve(700000);
    {
        std::ifstream vf(argv[1]);
        if (!vf) { std::cerr << "cannot open vocab\n"; return 1; }
        std::string w;
        while (std::getline(vf, w)) {
            if (!w.empty() && w.back() == '\r') w.pop_back();
            if (!w.empty()) vocabHashes.insert(fnv1a64(w.data(), w.size()));
        }
    }
    std::cerr << "[mine] loaded vocab hashes=" << vocabHashes.size() << std::endl;

    // 阶段 1：128 MB 定长双哈希计数草图（Count-Min 2 hashes）初筛高频 OOV 2-4 字串
    constexpr size_t SKETCH_SIZE = 1ULL << 24; // 16M * 4B * 2 = 128 MB
    constexpr size_t SKETCH_MASK = SKETCH_SIZE - 1;
    std::vector<uint32_t> sketchA(SKETCH_SIZE, 0);
    std::vector<uint32_t> sketchB(SKETCH_SIZE, 0);
    std::unordered_map<std::string, uint64_t> subCounts;
    subCounts.reserve(30000);
    uint64_t totalChars = 0;

    auto pass1 = [&](const char *path, uint32_t weight) {
        std::ifstream in(path);
        if (!in) { std::cerr << "cannot open " << path << "\n"; std::exit(1); }
        std::string line;
        std::vector<size_t> offs;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            utf8Offsets(line.data(), line.size(), offs);
            const size_t n = offs.size() - 1;
            totalChars += n;
            for (size_t i = 0; i < n; ++i) {
                const std::string_view cFirst(line.data() + offs[i], offs[i + 1] - offs[i]);
                subCounts[std::string(cFirst)] += 1;
                if (isBoundaryStopChar(cFirst)) continue;
                const size_t maxK = std::min<size_t>(4, n - i);
                for (size_t k = 2; k <= maxK; ++k) {
                    const std::string_view cLast(line.data() + offs[i + k - 1], offs[i + k] - offs[i + k - 1]);
                    if (isBoundaryStopChar(cLast) || hasBadMidChar(line.data(), offs, i, k)) continue;
                    const char *ptr = line.data() + offs[i];
                    const size_t blen = offs[i + k] - offs[i];
                    const uint64_t h = fnv1a64(ptr, blen);
                    if (vocabHashes.find(h) != vocabHashes.end()) continue;
                    const size_t ia = h & SKETCH_MASK;
                    const size_t ib = ((h >> 24) ^ (h * 0x9E3779B97F4A7C15ULL)) & SKETCH_MASK;
                    if (sketchA[ia] < 0xFFFFFF00U) sketchA[ia] += weight;
                    if (sketchB[ib] < 0xFFFFFF00U) sketchB[ib] += weight;
                }
            }
        }
    };

    pass1(argv[3], 8);
    pass1(argv[2], 1);
    std::cerr << "[mine] stage 1 sketch done, totalChars=" << totalChars << std::endl;

    // 阶段 2：仅对双草图均 >= 220 的高频未登录词统计精确频次（轻量 pair<uint32,uint32>，无邻字 map），截断保留 Top 15,000
    constexpr uint32_t MIN_SKETCH = 220;
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> freqMap;
    freqMap.reserve(120000);

    auto pass2Freq = [&](const char *path, bool isChat) {
        std::ifstream in(path);
        std::string line;
        std::vector<size_t> offs;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            utf8Offsets(line.data(), line.size(), offs);
            const size_t n = offs.size() - 1;
            for (size_t i = 0; i < n; ++i) {
                const std::string_view cFirst(line.data() + offs[i], offs[i + 1] - offs[i]);
                if (isBoundaryStopChar(cFirst)) continue;
                const size_t maxK = std::min<size_t>(4, n - i);
                for (size_t k = 2; k <= maxK; ++k) {
                    const std::string_view cLast(line.data() + offs[i + k - 1], offs[i + k] - offs[i + k - 1]);
                    if (isBoundaryStopChar(cLast) || hasBadMidChar(line.data(), offs, i, k)) continue;
                    const char *ptr = line.data() + offs[i];
                    const size_t blen = offs[i + k] - offs[i];
                    const uint64_t h = fnv1a64(ptr, blen);
                    if (vocabHashes.find(h) != vocabHashes.end()) continue;
                    const uint32_t est = std::min(
                        sketchA[h & SKETCH_MASK],
                        sketchB[((h >> 24) ^ (h * 0x9E3779B97F4A7C15ULL)) & SKETCH_MASK]
                    );
                    if (est < MIN_SKETCH) continue;
                    auto &p = freqMap[std::string(ptr, blen)];
                    if (isChat) p.second++; else p.first++;
                }
            }
        }
    };

    pass2Freq(argv[3], true);
    pass2Freq(argv[2], false);
    // 释放 128 MB sketch
    std::vector<uint32_t>().swap(sketchA);
    std::vector<uint32_t>().swap(sketchB);

    std::vector<std::pair<uint64_t, std::string>> rankedFreq;
    rankedFreq.reserve(freqMap.size());
    for (const auto &kv : freqMap) {
        const uint64_t eff = static_cast<uint64_t>(kv.second.first) + 8ULL * kv.second.second;
        if (eff >= MIN_SKETCH) {
            rankedFreq.emplace_back(eff, kv.first);
        }
    }
    std::sort(rankedFreq.begin(), rankedFreq.end(), [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    if (rankedFreq.size() > 15000) rankedFreq.resize(15000);

    std::unordered_map<std::string, CandDetail> topCands;
    topCands.reserve(rankedFreq.size() * 2);
    std::unordered_set<std::string> neededParts;
    for (const auto &item : rankedFreq) {
        const auto &p = freqMap[item.second];
        auto &d = topCands[item.second];
        d.webFreq = p.first;
        d.chatFreq = p.second;
        std::vector<size_t> offs;
        utf8Offsets(item.second.data(), item.second.size(), offs);
        const size_t k = offs.size() - 1;
        for (size_t s = 1; s < k; ++s) {
            if (s >= 2) neededParts.emplace(item.second.data(), offs[s]);
            if (k - s >= 2) neededParts.emplace(item.second.data() + offs[s], offs[k] - offs[s]);
        }
    }
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>>().swap(freqMap);
    std::vector<std::pair<uint64_t, std::string>>().swap(rankedFreq);
    std::cerr << "[mine] stage 2 kept topCands=" << topCands.size() << " neededParts=" << neededParts.size() << std::endl;

    // 阶段 3：单遍仅针对 Top 15,000 候选统计左右邻字分布与内部 2-3 字子串频次（总内存 < 60 MB）
    auto pass3Detail = [&](const char *path) {
        std::ifstream in(path);
        std::string line;
        std::vector<size_t> offs;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            utf8Offsets(line.data(), line.size(), offs);
            const size_t n = offs.size() - 1;
            for (size_t i = 0; i < n; ++i) {
                const size_t maxK = std::min<size_t>(4, n - i);
                for (size_t k = 2; k <= maxK; ++k) {
                    std::string sub(line.data() + offs[i], offs[i + k] - offs[i]);
                    if (k <= 3 && neededParts.find(sub) != neededParts.end()) {
                        subCounts[sub] += 1;
                    }
                    auto it = topCands.find(sub);
                    if (it == topCands.end()) continue;
                    auto &st = it->second;
                    const uint32_t lcp = (i == 0)
                        ? (0x100000U + static_cast<uint32_t>(i + line.size()))
                        : decodeFirstCodepoint(line.data() + offs[i - 1], offs[i] - offs[i - 1]);
                    const uint32_t rcp = (i + k == n)
                        ? (0x200000U + static_cast<uint32_t>(i + line.size()))
                        : decodeFirstCodepoint(line.data() + offs[i + k], offs[i + k + 1] - offs[i + k]);
                    if (st.leftChars.size() < 128 || st.leftChars.count(lcp)) st.leftChars[lcp]++;
                    if (st.rightChars.size() < 128 || st.rightChars.count(rcp)) st.rightChars[rcp]++;
                    if (st.sample.empty() && n <= 28) st.sample = line;
                }
            }
        }
    };

    pass3Detail(argv[3]);
    pass3Detail(argv[2]);

    struct ScoredRow {
        std::string word;
        uint64_t totalFreq;
        uint64_t webFreq;
        uint64_t chatFreq;
        double minPmi;
        double lEnt;
        double rEnt;
        double rankScore;
        std::string sample;
    };
    std::vector<ScoredRow> rows;
    rows.reserve(topCands.size());
    const double logN = std::log2(std::max<double>(1.0, static_cast<double>(totalChars)));

    for (auto &kv : topCands) {
        const std::string &w = kv.first;
        const auto &st = kv.second;
        const uint64_t tot = st.webFreq + st.chatFreq;
        const double lEnt = calcEntropy(st.leftChars);
        const double rEnt = calcEntropy(st.rightChars);
        const double minEnt = std::min(lEnt, rEnt);
        if (minEnt < 1.35) continue;

        std::vector<size_t> offs;
        utf8Offsets(w.data(), w.size(), offs);
        const size_t k = offs.size() - 1;
        double minPmi = 1e9;
        for (size_t s = 1; s < k; ++s) {
            std::string lp(w.data(), offs[s]);
            std::string rp(w.data() + offs[s], offs[k] - offs[s]);
            const double cL = static_cast<double>(std::max<uint64_t>(1, subCounts[lp]));
            const double cR = static_cast<double>(std::max<uint64_t>(1, subCounts[rp]));
            const double pmi = std::log2(static_cast<double>(tot)) + logN - std::log2(cL) - std::log2(cR);
            minPmi = std::min(minPmi, pmi);
        }
        if (minPmi < 3.2) continue;

        const double effFreq = static_cast<double>(st.webFreq) + 8.0 * static_cast<double>(st.chatFreq);
        const double score = std::log2(effFreq) + 0.55 * std::min(minPmi, 12.0) + 0.65 * std::min(minEnt, 5.0);
        rows.push_back(ScoredRow{w, tot, st.webFreq, st.chatFreq, minPmi, lEnt, rEnt, score, st.sample});
    }

    std::sort(rows.begin(), rows.end(), [](const ScoredRow &a, const ScoredRow &b) {
        if (a.rankScore != b.rankScore) return a.rankScore > b.rankScore;
        return a.word < b.word;
    });
    if (rows.size() > 2000) rows.resize(2000);

    std::ofstream out(argv[4], std::ios::binary);
    out << "word\ttotal_freq\tweb_freq\tchat_freq\tmin_pmi\tleft_entropy\tright_entropy\trank_score\tsample_clause\n";
    out << std::fixed << std::setprecision(3);
    for (const auto &r : rows) {
        out << r.word << '\t' << r.totalFreq << '\t' << r.webFreq << '\t' << r.chatFreq << '\t'
            << r.minPmi << '\t' << r.lEnt << '\t' << r.rEnt << '\t' << r.rankScore << '\t'
            << r.sample << '\n';
    }
    std::cerr << "[mine] exported " << rows.size() << " candidates -> " << argv[4] << std::endl;
    return 0;
}
