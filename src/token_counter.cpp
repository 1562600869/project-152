#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <iomanip>

#include "tiktoken.h"

// Split text into paragraphs (separated by one or more blank lines)
std::vector<std::string> split_paragraphs(const std::string& text) {
    std::vector<std::string> paragraphs;
    std::istringstream stream(text);
    std::string line;
    std::string current_paragraph;

    while (std::getline(stream, line)) {
        // Check if line is blank (empty or only whitespace)
        bool is_blank = true;
        for (char c : line) {
            if (c != ' ' && c != '\t' && c != '\r') {
                is_blank = false;
                break;
            }
        }

        if (is_blank) {
            if (!current_paragraph.empty()) {
                paragraphs.push_back(current_paragraph);
                current_paragraph.clear();
            }
        } else {
            if (!current_paragraph.empty()) {
                current_paragraph += "\n";
            }
            current_paragraph += line;
        }
    }

    // Don't forget the last paragraph
    if (!current_paragraph.empty()) {
        paragraphs.push_back(current_paragraph);
    }

    return paragraphs;
}

// Read entire file into a string
std::string read_file(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <text_file>" << std::endl;
        std::cerr << "Example: " << argv[0] << " sample.txt" << std::endl;
        return 1;
    }

    std::string filepath = argv[1];

    // Read file
    std::string content;
    try {
        content = read_file(filepath);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    if (content.empty()) {
        std::cout << "File is empty. Total tokens: 0" << std::endl;
        return 0;
    }

    // Initialize tiktoken with cl100k_base encoding
    tiktoken::Encoding enc = tiktoken::get_encoding("cl100k_base");

    std::cout << "========================================" << std::endl;
    std::cout << "  Token Counter (cl100k_base encoding)" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "File: " << filepath << std::endl;
    std::cout << "Encoding: " << enc.name() << std::endl;
    std::cout << std::endl;

    // Split into paragraphs
    std::vector<std::string> paragraphs = split_paragraphs(content);

    // Count tokens for each paragraph
    std::vector<size_t> paragraph_tokens;
    size_t total_tokens = 0;

    for (const auto& para : paragraphs) {
        size_t count = enc.count_tokens(para);
        paragraph_tokens.push_back(count);
        total_tokens += count;
    }

    // Output total
    std::cout << "Total tokens: " << total_tokens << std::endl;
    std::cout << "Paragraphs:   " << paragraphs.size() << std::endl;
    std::cout << std::endl;

    // Output per-paragraph breakdown
    std::cout << "----------------------------------------" << std::endl;
    std::cout << std::left << std::setw(12) << "Paragraph"
              << std::right << std::setw(8) << "Tokens"
              << std::setw(10) << "Ratio"
              << "  Preview" << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    for (size_t i = 0; i < paragraphs.size(); i++) {
        double ratio = (total_tokens > 0)
            ? (static_cast<double>(paragraph_tokens[i]) / total_tokens * 100.0)
            : 0.0;

        // Create a short preview of the paragraph (first 40 chars)
        std::string preview = paragraphs[i];
        // Truncate at first newline for preview
        size_t nl = preview.find('\n');
        if (nl != std::string::npos) {
            preview = preview.substr(0, nl);
        }
        if (preview.size() > 40) {
            // Find a safe UTF-8 truncation point
            size_t trunc = 40;
            while (trunc > 0
                   && (static_cast<unsigned char>(preview[trunc]) & 0xC0) == 0x80) {
                trunc--;
            }
            preview = preview.substr(0, trunc) + "...";
        }

        std::cout << std::left << std::setw(12) << ("#" + std::to_string(i + 1))
                  << std::right << std::setw(8) << paragraph_tokens[i]
                  << std::setw(9) << std::fixed << std::setprecision(1) << ratio
                  << "%"
                  << "  " << preview << std::endl;
    }

    std::cout << "----------------------------------------" << std::endl;
    std::cout << std::left << std::setw(12) << "Total"
              << std::right << std::setw(8) << total_tokens
              << std::setw(9) << std::fixed << std::setprecision(1) << 100.0
              << "%" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}
