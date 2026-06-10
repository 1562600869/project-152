#ifndef TIKTOKEN_H
#define TIKTOKEN_H

#include <string>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace tiktoken {

// UTF-8 utility functions
namespace utf8 {

// Decode one UTF-8 codepoint from the string at position pos.
// Returns the codepoint and advances pos past the decoded bytes.
inline uint32_t decode_one(const std::string& s, size_t& pos) {
    if (pos >= s.size()) return 0;
    unsigned char c = static_cast<unsigned char>(s[pos]);
    uint32_t cp = 0;
    int bytes = 0;

    if (c < 0x80) {
        cp = c; bytes = 1;
    } else if ((c & 0xE0) == 0xC0) {
        cp = c & 0x1F; bytes = 2;
    } else if ((c & 0xF0) == 0xE0) {
        cp = c & 0x0F; bytes = 3;
    } else if ((c & 0xF8) == 0xF0) {
        cp = c & 0x07; bytes = 4;
    } else {
        pos++;
        return 0xFFFD; // replacement character
    }

    for (int i = 1; i < bytes && (pos + i) < s.size(); i++) {
        unsigned char cont = static_cast<unsigned char>(s[pos + i]);
        if ((cont & 0xC0) != 0x80) {
            pos++;
            return 0xFFFD;
        }
        cp = (cp << 6) | (cont & 0x3F);
    }
    pos += bytes;
    return cp;
}

// Count UTF-8 codepoints in a string
inline size_t codepoint_count(const std::string& s) {
    size_t count = 0;
    size_t pos = 0;
    while (pos < s.size()) {
        decode_one(s, pos);
        count++;
    }
    return count;
}

} // namespace utf8

// Unicode character classification
inline bool is_letter(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp >= 'a' && cp <= 'z') return true;
    // Latin extended
    if (cp >= 0x00C0 && cp <= 0x024F) return true;
    // CJK Unified Ideographs
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    // CJK Extension A
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;
    // CJK Compatibility Ideographs
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    // Hiragana
    if (cp >= 0x3040 && cp <= 0x309F) return true;
    // Katakana
    if (cp >= 0x30A0 && cp <= 0x30FF) return true;
    // Hangul Syllables
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    // General Unicode letters (simplified range)
    if (cp >= 0x0400 && cp <= 0x04FF) return true; // Cyrillic
    if (cp >= 0x0600 && cp <= 0x06FF) return true; // Arabic
    return false;
}

inline bool is_cjk(uint32_t cp) {
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    if (cp >= 0x3040 && cp <= 0x309F) return true;
    if (cp >= 0x30A0 && cp <= 0x30FF) return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    // Fullwidth punctuation
    if (cp >= 0xFF00 && cp <= 0xFFEF) return true;
    // CJK Symbols and Punctuation
    if (cp >= 0x3000 && cp <= 0x303F) return true;
    return false;
}

inline bool is_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

inline bool is_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

inline bool is_whitespace(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n'
        || cp == 0x00A0 || cp == 0x3000;
}

inline bool is_newline(uint32_t cp) {
    return cp == '\n' || cp == '\r';
}

// A single pre-tokenized piece with its type
enum class PieceType {
    WORD,           // letter sequence (possibly with leading space/punct)
    CJK_CHAR,      // single CJK character
    DIGITS,         // 1-3 digit group
    PUNCTUATION,    // punctuation / special characters
    WHITESPACE,     // whitespace group
    CONTRACTION,    // English contraction suffix ('s, 't, 're, etc.)
    NEWLINE         // newline sequence
};

struct Piece {
    std::string text;
    PieceType type;
};

// Simulated cl100k_base encoding
class Encoding {
public:
    explicit Encoding(const std::string& name) : name_(name) {
        if (name != "cl100k_base") {
            throw std::runtime_error("Unsupported encoding: " + name
                + ". Only cl100k_base is supported.");
        }
    }

    // Simulate encoding: returns estimated token count for the text
    size_t count_tokens(const std::string& text) const {
        auto pieces = pre_tokenize(text);
        size_t total = 0;
        for (const auto& piece : pieces) {
            total += estimate_tokens(piece);
        }
        return total;
    }

    // Simulate encode: returns a vector of pseudo-token-ids
    std::vector<int> encode(const std::string& text) const {
        auto pieces = pre_tokenize(text);
        std::vector<int> tokens;
        int next_id = 1;
        for (const auto& piece : pieces) {
            size_t n = estimate_tokens(piece);
            for (size_t i = 0; i < n; i++) {
                tokens.push_back(next_id++);
            }
        }
        return tokens;
    }

    const std::string& name() const { return name_; }

private:
    std::string name_;

    // Pre-tokenize text according to cl100k_base pattern:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    // |[^\r\n\p{L}\p{N}]?\p{L}+
    // |\p{N}{1,3}
    // | ?[^\s\p{L}\p{N}]+[\r\n]*
    // |\s*[\r\n]+
    // |\s+(?!\S)
    // |\s+
    std::vector<Piece> pre_tokenize(const std::string& text) const {
        std::vector<Piece> pieces;
        size_t pos = 0;

        while (pos < text.size()) {
            uint32_t cp = peek_codepoint(text, pos);

            // Rule 1: Try contraction ('s, 't, 're, 've, 'm, 'll, 'd)
            if ((cp == '\'' || cp == 0x2019) && pos + 1 < text.size()) {
                std::string contraction = try_contraction(text, pos);
                if (!contraction.empty()) {
                    pieces.push_back({contraction, PieceType::CONTRACTION});
                    continue;
                }
            }

            // Rule 5: Newline sequences (\s*[\r\n]+)
            if (is_newline(cp)) {
                std::string ws;
                size_t p = pos;
                // Collect any leading whitespace then newlines
                while (p < text.size()) {
                    size_t pp = p;
                    uint32_t c = utf8::decode_one(text, pp);
                    if (is_newline(c) || (is_whitespace(c) && !is_newline(c))) {
                        ws += text.substr(p, pp - p);
                        p = pp;
                    } else {
                        break;
                    }
                }
                pos = p;
                pieces.push_back({ws, PieceType::NEWLINE});
                continue;
            }

            // Rule 2: [^\r\n\p{L}\p{N}]?\p{L}+ (optional non-letter-digit then letters)
            if (is_letter(cp)) {
                // Just letters
                std::string word;
                size_t p = pos;
                while (p < text.size()) {
                    size_t pp = p;
                    uint32_t c = utf8::decode_one(text, pp);
                    if (is_cjk(c)) {
                        // CJK chars are split individually
                        if (!word.empty()) break;
                        pieces.push_back({text.substr(p, pp - p), PieceType::CJK_CHAR});
                        p = pp;
                        break;
                    }
                    if (is_letter(c)) {
                        word += text.substr(p, pp - p);
                        p = pp;
                    } else {
                        break;
                    }
                }
                pos = p;
                if (!word.empty()) {
                    pieces.push_back({word, PieceType::WORD});
                }
                continue;
            }

            // Handle space followed by letters (common pattern: " word")
            if (cp == ' ') {
                size_t p = pos;
                size_t pp = p;
                utf8::decode_one(text, pp); // skip space
                if (pp < text.size()) {
                    size_t ppp = pp;
                    uint32_t next_cp = utf8::decode_one(text, ppp);
                    if (is_letter(next_cp) && !is_cjk(next_cp)) {
                        // Space + letter sequence
                        std::string word = " ";
                        p = pp;
                        while (p < text.size()) {
                            size_t tp = p;
                            uint32_t c = utf8::decode_one(text, tp);
                            if (is_letter(c) && !is_cjk(c)) {
                                word += text.substr(p, tp - p);
                                p = tp;
                            } else {
                                break;
                            }
                        }
                        pos = p;
                        pieces.push_back({word, PieceType::WORD});
                        continue;
                    }
                }
            }

            // Rule 3: \p{N}{1,3} (1-3 digits)
            if (is_digit(cp)) {
                std::string digits;
                size_t p = pos;
                int count = 0;
                while (p < text.size() && count < 3) {
                    size_t pp = p;
                    uint32_t c = utf8::decode_one(text, pp);
                    if (is_digit(c)) {
                        digits += text.substr(p, pp - p);
                        p = pp;
                        count++;
                    } else {
                        break;
                    }
                }
                pos = p;
                pieces.push_back({digits, PieceType::DIGITS});
                continue;
            }

            // Rule 6/7: Whitespace
            if (is_whitespace(cp)) {
                std::string ws;
                size_t p = pos;
                while (p < text.size()) {
                    size_t pp = p;
                    uint32_t c = utf8::decode_one(text, pp);
                    if (is_whitespace(c) && !is_newline(c)) {
                        ws += text.substr(p, pp - p);
                        p = pp;
                    } else {
                        break;
                    }
                }
                pos = p;
                pieces.push_back({ws, PieceType::WHITESPACE});
                continue;
            }

            // Rule 4: Punctuation and special characters
            {
                std::string punct;
                size_t p = pos;
                size_t pp = p;
                uint32_t c = utf8::decode_one(text, pp);

                // CJK punctuation - treat individually
                if (is_cjk(c)) {
                    pieces.push_back({text.substr(p, pp - p), PieceType::CJK_CHAR});
                    pos = pp;
                    continue;
                }

                punct += text.substr(p, pp - p);
                p = pp;
                // Collect consecutive non-letter, non-digit, non-whitespace chars
                while (p < text.size()) {
                    pp = p;
                    c = utf8::decode_one(text, pp);
                    if (!is_letter(c) && !is_digit(c) && !is_whitespace(c)
                        && !is_newline(c) && !is_cjk(c)) {
                        punct += text.substr(p, pp - p);
                        p = pp;
                    } else {
                        break;
                    }
                }
                pos = p;
                pieces.push_back({punct, PieceType::PUNCTUATION});
            }
        }

        return pieces;
    }

    // Estimate how many BPE tokens a pre-tokenized piece becomes
    // in cl100k_base encoding
    size_t estimate_tokens(const Piece& piece) const {
        switch (piece.type) {
            case PieceType::CJK_CHAR:
                // Most common CJK characters = 1 token in cl100k_base
                // Less common ones might be 2, but 1 is a good average
                return 1;

            case PieceType::CONTRACTION:
                // Contractions like 's, 't, 're = 1 token each
                return 1;

            case PieceType::DIGITS:
                // 1-3 digits = 1 token
                return 1;

            case PieceType::NEWLINE:
                // Newline = 1 token
                return 1;

            case PieceType::WHITESPACE:
                // Whitespace group typically 1 token
                return 1;

            case PieceType::WORD: {
                // For words (possibly with leading space):
                // cl100k_base has ~100k tokens covering most common
                // English words. Estimation based on byte length:
                size_t len = piece.text.size();
                // Strip leading space from length consideration
                // (space+word is often 1 token for common words)
                bool has_leading_space = (!piece.text.empty()
                    && piece.text[0] == ' ');
                size_t effective_len = has_leading_space ? len - 1 : len;

                if (effective_len <= 4) return 1;       // common short words
                if (effective_len <= 7) return 1;       // most English words
                if (effective_len <= 10) return 2;      // longer words
                if (effective_len <= 14) return 3;      // complex words
                return static_cast<size_t>(
                    std::ceil(static_cast<double>(effective_len) / 4.5));
            }

            case PieceType::PUNCTUATION: {
                // Each punctuation character is typically 1 token
                size_t count = utf8::codepoint_count(piece.text);
                return std::max(count, static_cast<size_t>(1));
            }

            default:
                return 1;
        }
    }

    // Peek at the next codepoint without advancing position
    uint32_t peek_codepoint(const std::string& s, size_t pos) const {
        size_t p = pos;
        return utf8::decode_one(s, p);
    }

    // Try to match an English contraction at the current position
    // Returns the matched contraction string, or empty if no match
    std::string try_contraction(const std::string& text, size_t& pos) const {
        if (pos >= text.size()) return "";

        unsigned char c = static_cast<unsigned char>(text[pos]);
        // Check for apostrophe (ASCII or Unicode right single quote)
        bool is_apostrophe = (c == '\'');
        size_t apos_len = 1;

        if (!is_apostrophe) {
            // Check for Unicode right single quotation mark (U+2019): E2 80 99
            if (pos + 2 < text.size()
                && c == 0xE2
                && static_cast<unsigned char>(text[pos + 1]) == 0x80
                && static_cast<unsigned char>(text[pos + 2]) == 0x99) {
                is_apostrophe = true;
                apos_len = 3;
            }
        }

        if (!is_apostrophe) return "";

        size_t after_apos = pos + apos_len;
        if (after_apos >= text.size()) return "";

        // Check for two-char contractions: 'll, 're, 've
        if (after_apos + 1 < text.size()) {
            char c1 = std::tolower(text[after_apos]);
            char c2 = std::tolower(text[after_apos + 1]);
            if ((c1 == 'l' && c2 == 'l')
                || (c1 == 'r' && c2 == 'e')
                || (c1 == 'v' && c2 == 'e')) {
                std::string result = text.substr(pos, apos_len + 2);
                pos = after_apos + 2;
                return result;
            }
        }

        // Check for one-char contractions: 's, 't, 'm, 'd
        char c1 = std::tolower(text[after_apos]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            // Make sure next char is not a letter (to avoid matching
            // words starting with apostrophe)
            if (after_apos + 1 < text.size()) {
                size_t np = after_apos + 1;
                uint32_t next = utf8::decode_one(text, np);
                if (is_ascii_letter(next)) return "";
            }
            std::string result = text.substr(pos, apos_len + 1);
            pos = after_apos + 1;
            return result;
        }

        return "";
    }
};

// Factory function to get an encoding by name (mirrors tiktoken API)
inline Encoding get_encoding(const std::string& encoding_name) {
    return Encoding(encoding_name);
}

} // namespace tiktoken

#endif // TIKTOKEN_H
