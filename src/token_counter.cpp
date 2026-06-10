/**
 * token_counter.cpp — cl100k_base BPE Token Counter
 *
 * Simulates OpenAI's tiktoken cl100k_base encoding in pure C++.
 * Reads a text file, tokenizes it, and reports total token count
 * and per-paragraph token distribution.
 *
 * Usage: ./token_counter <text_file> [vocab_file]
 *   vocab_file defaults to ../cl100k_base.tiktoken
 *
 * Build:  make (requires C++17 compiler)
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// ====================================================================
// Tokenizer class — full cl100k_base BPE implementation
// ====================================================================
class Tokenizer {
public:
    bool loadVocab(const std::string& path);
    std::vector<int> encode(const std::string& text) const;

private:
    // Vocabulary: token bytes → token ID
    std::map<std::vector<uint8_t>, int> vocab_;
    // Merge ranks: pair of token IDs → rank (lower = merge first)
    std::map<std::pair<int, int>, int> merges_;

    // Base64 decoding
    static std::vector<uint8_t> base64Decode(const std::string& s);

    // UTF-8 helpers
    static uint32_t decodeUtf8(const std::string& s, size_t pos, size_t& advance);
    static size_t   utf8CharLen(uint8_t firstByte);

    // Unicode-aware character classification
    static bool isUnicodeLetter(uint32_t cp);
    static bool isUnicodeNumber(uint32_t cp);
    static bool isAsciiLetter(char c);
    static bool isAsciiDigit(char c);
    static bool isAsciiWhitespace(char c);

    // Pre-tokenization: splits text into chunks before BPE
    std::vector<std::string> pretokenize(const std::string& text) const;

    // Byte-Pair Encoding on a single chunk
    std::vector<int> bpeEncode(const std::vector<uint8_t>& bytes) const;
};

// --------------------------------------------------------------------
// Base64 decoder
// --------------------------------------------------------------------
std::vector<uint8_t> Tokenizer::base64Decode(const std::string& s) {
    static const std::string B64 =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    std::vector<uint8_t> out;
    out.reserve(s.size() * 3 / 4);
    int val = 0, bits = -8;

    for (char c : s) {
        if (c == '=' || c == '\n' || c == '\r') continue;
        int idx = static_cast<int>(B64.find(c));
        if (idx == static_cast<int>(std::string::npos)) continue;
        val = (val << 6) | idx;
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

// --------------------------------------------------------------------
// Load vocab file (tiktoken format: "<base64> <id>" per line)
// --------------------------------------------------------------------
bool Tokenizer::loadVocab(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open vocab file: " << path << "\n";
        return false;
    }

    std::string line;
    int lineCount = 0;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        ++lineCount;

        auto sp = line.find(' ');
        if (sp == std::string::npos) continue;

        std::string b64  = line.substr(0, sp);
        int         id   = std::stoi(line.substr(sp + 1));
        auto        bytes = base64Decode(b64);

        vocab_[bytes] = id;
    }

    // Reconstruct merge rules from the complete vocabulary.
    // For each multi-byte token, find all valid split points where
    // both halves are existing vocabulary entries. The merge rank
    // is the token's own ID (= when it was created during BPE training).
    for (const auto& [bytes, id] : vocab_) {
        if (bytes.size() < 2) continue;

        for (size_t i = 1; i < bytes.size(); ++i) {
            std::vector<uint8_t> left(bytes.begin(), bytes.begin() + static_cast<long>(i));
            std::vector<uint8_t> right(bytes.begin() + static_cast<long>(i), bytes.end());

            auto itL = vocab_.find(left);
            auto itR = vocab_.find(right);
            if (itL != vocab_.end() && itR != vocab_.end()) {
                auto key = std::make_pair(itL->second, itR->second);
                auto it = merges_.find(key);
                if (it == merges_.end() || id < it->second) {
                    merges_[key] = id;
                }
            }
        }
    }

    std::cerr << "  Loaded " << lineCount << " vocab entries, "
              << merges_.size() << " merge rules\n";
    return true;
}

// --------------------------------------------------------------------
// UTF-8 decoding: returns codepoint and sets advance = bytes consumed
// --------------------------------------------------------------------
uint32_t Tokenizer::decodeUtf8(const std::string& s, size_t pos, size_t& advance) {
    if (pos >= s.size()) { advance = 0; return 0; }

    uint8_t c = static_cast<uint8_t>(s[pos]);

    // Single-byte (ASCII)
    if (c < 0x80) {
        advance = 1;
        return c;
    }

    size_t len = utf8CharLen(c);
    if (pos + len > s.size()) { advance = 1; return c; } // truncated

    uint32_t cp = 0;
    switch (len) {
    case 2:
        cp = (c & 0x1F) << 6
           | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        break;
    case 3:
        cp = (c & 0x0F) << 12
           | (static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6
           | (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        break;
    case 4:
        cp = (c & 0x07) << 18
           | (static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12
           | (static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6
           | (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        break;
    default:
        advance = 1;
        return c;
    }
    advance = len;
    return cp;
}

size_t Tokenizer::utf8CharLen(uint8_t b) {
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 1; // invalid → treat as single byte
}

// --------------------------------------------------------------------
// Character classification
// --------------------------------------------------------------------
bool Tokenizer::isAsciiLetter(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool Tokenizer::isAsciiDigit(char c) {
    return c >= '0' && c <= '9';
}

bool Tokenizer::isAsciiWhitespace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r'
        || c == '\f' || c == '\v';
}

// Unicode Letter detection (covers Latin, Greek, Cyrillic, CJK, etc.)
bool Tokenizer::isUnicodeLetter(uint32_t cp) {
    // ASCII fast path
    if (cp < 0x80) return isAsciiLetter(static_cast<char>(cp));

    // Latin Extended
    if (cp >= 0x00C0 && cp <= 0x024F) return true;
    // Latin Extended Additional
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true;
    // IPA Extensions
    if (cp >= 0x0250 && cp <= 0x02AF) return true;
    // Greek and Coptic
    if (cp >= 0x0370 && cp <= 0x03FF) return true;
    // Cyrillic
    if (cp >= 0x0400 && cp <= 0x04FF) return true;
    if (cp >= 0x0500 && cp <= 0x052F) return true;
    // Armenian
    if (cp >= 0x0530 && cp <= 0x058F) return true;
    // Hebrew letters
    if (cp >= 0x05D0 && cp <= 0x05EA) return true;
    // Arabic letters
    if (cp >= 0x0620 && cp <= 0x064A) return true;
    if (cp >= 0x066E && cp <= 0x06D5) return true;
    // Devanagari
    if (cp >= 0x0900 && cp <= 0x097F) return true;
    // Thai
    if (cp >= 0x0E01 && cp <= 0x0E3A) return true;
    // Georgian
    if (cp >= 0x10A0 && cp <= 0x10FF) return true;
    // Hangul Jamo
    if (cp >= 0x1100 && cp <= 0x11FF) return true;
    // Hangul Syllables
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    // CJK Unified Ideographs
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    // CJK Extension A
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;
    // CJK Extension B
    if (cp >= 0x20000 && cp <= 0x2A6DF) return true;
    // CJK Compatibility Ideographs
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    // Hiragana
    if (cp >= 0x3040 && cp <= 0x309F) return true;
    // Katakana
    if (cp >= 0x30A0 && cp <= 0x30FF) return true;
    // Bopomofo
    if (cp >= 0x3100 && cp <= 0x312F) return true;
    // Hangul Compatibility Jamo
    if (cp >= 0x3130 && cp <= 0x318F) return true;
    // CJK Radicals Supplement
    if (cp >= 0x2E80 && cp <= 0x2EFF) return true;

    return false;
}

// Unicode Number detection (Nd, Nl, No categories — common ranges)
bool Tokenizer::isUnicodeNumber(uint32_t cp) {
    if (cp < 0x80) return isAsciiDigit(static_cast<char>(cp));

    // Arabic-Indic digits
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    // Extended Arabic-Indic digits
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    // Devanagari digits
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    // Bengali digits
    if (cp >= 0x09E6 && cp <= 0x09EF) return true;
    // Thai digits
    if (cp >= 0x0E50 && cp <= 0x0E59) return true;
    // Fullwidth digits
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    // Superscript digits
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9) return true;

    return false;
}

// --------------------------------------------------------------------
// Pre-tokenization: splits text into chunks
//
// Simulates the cl100k_base regex:
//   (?i:[sdmt]|ll|ve|re)
//   |[^\r\n\p{L}\p{N}]?+\p{L}++
//   |\p{N}{1,3}
//   | ?[^\s\p{L}\p{N}]++[\r\n]*
//   |\s*[\r\n]
//   |\s+(?!\S)
//   |\s+
// --------------------------------------------------------------------
std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<std::string> chunks;
    size_t pos = 0;
    const size_t N = text.size();

    while (pos < N) {
        char    c   = text[pos];
        size_t  start = pos;

        // ----------------------------------------------------------
        // Alt 1: Contraction suffixes — (?i:'[sdmt]|'ll|'ve|'re)
        // Must follow a letter; ASCII apostrophe only
        // ----------------------------------------------------------
        if (c == '\'' && pos > 0) {
            size_t prev = pos - 1;
            // Walk back past UTF-8 continuation bytes to find char start
            while (prev > 0 && (static_cast<uint8_t>(text[prev]) & 0xC0) == 0x80)
                --prev;

            size_t adv = 0;
            uint32_t prevCp = decodeUtf8(text, prev, adv);

            if (isUnicodeLetter(prevCp) && pos + 1 < N) {
                char nc = text[pos + 1];
                char nl = (nc >= 'A' && nc <= 'Z')
                        ? static_cast<char>(nc + 32) : nc;
                bool isContraction = false;

                if (nl == 's' || nl == 'd' || nl == 'm' || nl == 't') {
                    isContraction = true;
                } else if (pos + 2 < N) {
                    char nc2 = text[pos + 2];
                    char nl2 = (nc2 >= 'A' && nc2 <= 'Z')
                             ? static_cast<char>(nc2 + 32) : nc2;
                    if ((nl == 'l' && nl2 == 'l') ||
                        (nl == 'v' && nl2 == 'e') ||
                        (nl == 'r' && nl2 == 'e')) {
                        isContraction = true;
                    }
                }

                if (isContraction) {
                    // Determine contraction length:
                    // 's 'd 'm 't → 2 chars;  'll 've 're → 3 chars
                    size_t clen = 2;
                    char c1 = text[start + 1];
                    char c1l = (c1 >= 'A' && c1 <= 'Z')
                             ? static_cast<char>(c1 + 32) : c1;
                    if (c1l == 'l' || c1l == 'v' || c1l == 'r') {
                        clen = 3; // 'll, 've, 're
                    }
                    pos = start + clen;
                    chunks.push_back(text.substr(start, clen));
                    continue;
                }
            }
        }

        // ----------------------------------------------------------
        // Alt 2: Word — [^\r\n\p{L}\p{N}]?+ \p{L}++
        // Optional single non-letter/non-digit/non-newline char
        // followed by one or more Unicode letters
        // ----------------------------------------------------------
        {
            size_t p = pos;
            // Optional leading punctuation
            if (p < N && text[p] != '\r' && text[p] != '\n') {
                size_t adv = 0;
                uint32_t cp = decodeUtf8(text, p, adv);
                if (!isUnicodeLetter(cp) && !isUnicodeNumber(cp)) {
                    p += adv;
                }
            }
            // Require at least one Unicode letter
            if (p < N) {
                size_t adv = 0;
                uint32_t cp = decodeUtf8(text, p, adv);
                if (isUnicodeLetter(cp)) {
                    p += adv;
                    while (p < N) {
                        adv = 0;
                        cp = decodeUtf8(text, p, adv);
                        if (!isUnicodeLetter(cp)) break;
                        p += adv;
                    }
                    chunks.push_back(text.substr(start, p - start));
                    pos = p;
                    continue;
                }
            }
        }

        // ----------------------------------------------------------
        // Alt 3: Numbers — \p{N}{1,3}
        // Up to 3 Unicode digits
        // ----------------------------------------------------------
        {
            size_t adv = 0;
            uint32_t cp = decodeUtf8(text, pos, adv);
            if (isUnicodeNumber(cp)) {
                size_t p = pos;
                for (int i = 0; i < 3 && p < N; ++i) {
                    adv = 0;
                    cp = decodeUtf8(text, p, adv);
                    if (!isUnicodeNumber(cp)) break;
                    p += adv;
                }
                chunks.push_back(text.substr(start, p - start));
                pos = p;
                continue;
            }
        }

        // ----------------------------------------------------------
        // Alt 4: Punctuation run — ' '? punct++ [\r\n]*
        // Alt 5: Whitespace + newline — \s*[\r\n]
        // Alt 6: Trailing whitespace — \s+(?!\S)
        // Alt 7: General whitespace — \s+
        // ----------------------------------------------------------
        if (isAsciiWhitespace(c)) {
            size_t p = pos;
            bool hasNewline = false;

            // Consume all contiguous whitespace
            while (p < N && isAsciiWhitespace(text[p])) {
                if (text[p] == '\n' || text[p] == '\r')
                    hasNewline = true;
                ++p;
            }

            // Trailing whitespace (nothing non-ws after) → one chunk
            if (p >= N) {
                chunks.push_back(text.substr(start, p - start));
                pos = p;
                continue;
            }

            if (hasNewline) {
                // \s*[\r\n] — consume up to and including last newline
                size_t lastNl = start;
                for (size_t i = start; i < p; ++i) {
                    if (text[i] == '\n' || text[i] == '\r')
                        lastNl = i;
                }
                chunks.push_back(text.substr(start, lastNl - start + 1));
                pos = lastNl + 1;
            } else {
                // Pure spaces/tabs followed by non-whitespace
                chunks.push_back(text.substr(start, p - start));
                pos = p;
            }
            continue;
        }

        // ----------------------------------------------------------
        // Non-whitespace, non-letter, non-digit:
        // Alt 4 — punct++ [\r\n]*
        // ----------------------------------------------------------
        {
            size_t p = pos;
            while (p < N) {
                if (isAsciiWhitespace(text[p])) break;
                size_t adv = 0;
                uint32_t cp = decodeUtf8(text, p, adv);
                if (isUnicodeLetter(cp) || isUnicodeNumber(cp)) break;
                p += adv;
            }
            // Append any trailing \r or \n
            while (p < N && (text[p] == '\r' || text[p] == '\n'))
                ++p;

            chunks.push_back(text.substr(start, p - start));
            pos = p;
        }
    }

    return chunks;
}

// --------------------------------------------------------------------
// BPE encoding: greedy merge of lowest-rank byte pairs
// --------------------------------------------------------------------
std::vector<int> Tokenizer::bpeEncode(const std::vector<uint8_t>& bytes) const {
    if (bytes.empty()) return {};

    // Initialise: each byte is one piece
    struct Piece {
        std::vector<uint8_t> data;
        int tokenId;
    };
    std::vector<Piece> pieces;
    pieces.reserve(bytes.size());
    for (uint8_t b : bytes) {
        std::vector<uint8_t> single = {b};
        auto it = vocab_.find(single);
        int tid = (it != vocab_.end()) ? it->second : -1;
        pieces.push_back({single, tid});
    }

    // Greedy merge loop
    while (pieces.size() > 1) {
        int bestRank = INT32_MAX;
        size_t bestIdx = SIZE_MAX;

        for (size_t i = 0; i + 1 < pieces.size(); ++i) {
            if (pieces[i].tokenId < 0 || pieces[i + 1].tokenId < 0)
                continue;
            auto key = std::make_pair(pieces[i].tokenId, pieces[i + 1].tokenId);
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second < bestRank) {
                bestRank = it->second;
                bestIdx  = i;
            }
        }

        if (bestIdx == SIZE_MAX) break; // no mergeable pair

        // Merge pieces[bestIdx] and pieces[bestIdx+1]
        auto& left  = pieces[bestIdx];
        auto& right = pieces[bestIdx + 1];

        std::vector<uint8_t> merged = left.data;
        merged.insert(merged.end(), right.data.begin(), right.data.end());

        auto it = vocab_.find(merged);
        int newTid = (it != vocab_.end()) ? it->second : -1;

        left.data    = std::move(merged);
        left.tokenId = newTid;
        pieces.erase(pieces.begin() + static_cast<long>(bestIdx) + 1);
    }

    // Collect token IDs (skip pieces without valid IDs)
    std::vector<int> result;
    for (const auto& p : pieces) {
        if (p.tokenId >= 0)
            result.push_back(p.tokenId);
    }
    return result;
}

// --------------------------------------------------------------------
// Full encode: pre-tokenize then BPE each chunk
// --------------------------------------------------------------------
std::vector<int> Tokenizer::encode(const std::string& text) const {
    if (text.empty()) return {};

    std::vector<int> allTokens;
    auto chunks = pretokenize(text);

    for (const auto& chunk : chunks) {
        std::vector<uint8_t> bytes(chunk.begin(), chunk.end());
        auto tokens = bpeEncode(bytes);
        allTokens.insert(allTokens.end(), tokens.begin(), tokens.end());
    }
    return allTokens;
}

// ====================================================================
// Helper: split text into paragraphs by double-newline
// ====================================================================
static std::vector<std::string> splitParagraphs(const std::string& text) {
    std::vector<std::string> paragraphs;
    size_t start = 0;

    while (start < text.size()) {
        // Match \n\n, \r\n\r\n, or \r\r
        size_t sep = std::string::npos;
        size_t sepLen = 0;

        for (size_t i = start; i + 1 < text.size(); ++i) {
            if (text[i] == '\n' && text[i + 1] == '\n') {
                sep = i; sepLen = 2; break;
            }
            if (text[i] == '\r' && text[i + 1] == '\n' &&
                i + 3 < text.size() &&
                text[i + 2] == '\r' && text[i + 3] == '\n') {
                sep = i; sepLen = 4; break;
            }
            if (text[i] == '\r' && text[i + 1] == '\r') {
                sep = i; sepLen = 2; break;
            }
        }

        if (sep == std::string::npos) {
            std::string p = text.substr(start);
            if (!p.empty()) paragraphs.push_back(std::move(p));
            break;
        }

        std::string p = text.substr(start, sep - start);
        if (!p.empty()) paragraphs.push_back(std::move(p));
        start = sep + sepLen;
    }

    return paragraphs;
}

// ====================================================================
// Helper: trim whitespace from both ends
// ====================================================================
static std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r'))
        ++a;
    while (b > a && (s[b-1] == ' ' || s[b-1] == '\t' || s[b-1] == '\n' || s[b-1] == '\r'))
        --b;
    return s.substr(a, b - a);
}

// ====================================================================
// main
// ====================================================================
int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <text_file> [vocab_file]\n"
                  << "  vocab_file: path to cl100k_base.tiktoken\n"
                  << "              (default: ../cl100k_base.tiktoken)\n";
        return 1;
    }

    std::string textFile = argv[1];
    std::string vocabFile = (argc >= 3) ? argv[2] : "../cl100k_base.tiktoken";

    std::cout << "========================================\n"
              << "  Token Counter (cl100k_base)\n"
              << "========================================\n"
              << "  File:  " << textFile << "\n"
              << "  Vocab: " << vocabFile << "\n"
              << "========================================\n\n";

    // Load vocabulary
    Tokenizer tokenizer;
    std::cerr << "Loading vocab...\n";
    if (!tokenizer.loadVocab(vocabFile)) {
        std::cerr << "\nHint: download the vocab file with:\n"
                  << "  wget https://openaipublic.blob.core.windows.net/"
                     "encodings/cl100k_base.tiktoken\n";
        return 1;
    }
    std::cerr << "Vocab loaded.\n\n";

    // Read input file
    std::ifstream infile(textFile);
    if (!infile.is_open()) {
        std::cerr << "Error: cannot open file: " << textFile << "\n";
        return 1;
    }
    std::string text((std::istreambuf_iterator<char>(infile)),
                      std::istreambuf_iterator<char>());
    infile.close();

    if (text.empty()) {
        std::cout << "File is empty. 0 tokens total.\n";
        return 0;
    }

    // Split into paragraphs
    auto paragraphs = splitParagraphs(text);
    if (paragraphs.empty()) {
        std::cout << "No paragraphs found. 0 tokens total.\n";
        return 0;
    }

    // Encode each paragraph
    size_t totalTokens = 0;
    struct ParagraphStats {
        size_t      tokenCount;
        double      percentage;
        std::string preview;
    };
    std::vector<ParagraphStats> stats;
    stats.reserve(paragraphs.size());

    for (size_t i = 0; i < paragraphs.size(); ++i) {
        auto tokens = tokenizer.encode(paragraphs[i]);
        size_t count = tokens.size();
        totalTokens += count;

        // Build preview (first ~60 printable chars)
        std::string preview = trim(paragraphs[i]);
        if (preview.size() > 60)
            preview = preview.substr(0, 57) + "...";

        stats.push_back({count, 0.0, preview});
    }

    // Compute percentages
    for (auto& s : stats) {
        s.percentage = (totalTokens > 0)
                     ? (100.0 * s.tokenCount / totalTokens) : 0.0;
    }

    // Print results
    std::cout << std::left << std::setw(8) << "Para"
              << std::right << std::setw(10) << "Tokens"
              << std::setw(10) << "Ratio"
              << "  Preview\n"
              << std::string(65, '-') << "\n";

    for (size_t i = 0; i < stats.size(); ++i) {
        std::cout << std::left  << std::setw(8) << (i + 1)
                  << std::right << std::setw(10) << stats[i].tokenCount
                  << std::fixed << std::setprecision(1)
                  << std::setw(9) << stats[i].percentage << "%"
                  << "  " << stats[i].preview << "\n";
    }

    std::cout << std::string(65, '-') << "\n"
              << std::left  << std::setw(8)  << "Total"
              << std::right << std::setw(10) << totalTokens
              << std::setw(10) << "100.0%" << "\n";

    return 0;
}
