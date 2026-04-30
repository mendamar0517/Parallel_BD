#ifndef COMMON_H
#define COMMON_H

#include <vector>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <iomanip>
#include <cassert>

// ============================================================
//  Өгөгдөл үүсгэх функц — бүх гишүүн ижил өгөгдөл ашиглана
// ============================================================

/**
 * @brief Санамсаргүй double тоон массив үүсгэнэ [0.0, 1.0)
 * @param n  Элементийн тоо
 * @param seed  Санамсаргүй тоо үүсгэгчийн seed (default 42)
 */
inline std::vector<double> generate_data(size_t n, unsigned seed = 42) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<double> data(n);
    for (auto& x : data) x = dist(rng);
    return data;
}

// ============================================================
//  Цаг хэмжих туслах класс
// ============================================================

class Timer {
public:
    void start() {
        t0_ = std::chrono::high_resolution_clock::now();
    }
    // Millisecond буцаана
    double stop() {
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0_).count();
    }
private:
    std::chrono::high_resolution_clock::time_point t0_;
};

// ============================================================
//  Зөв эрэмбэлэгдсэн эсэхийг шалгах
// ============================================================

inline bool is_sorted_correct(const std::vector<double>& v) {
    for (size_t i = 1; i < v.size(); i++)
        if (v[i] < v[i-1]) return false;
    return true;
}

// ============================================================
//  Хэмжилтийн үр дүн хэвлэх
// ============================================================

inline void print_result(const std::string& name, size_t n,
                         double ms, double baseline_ms = -1.0) {
    std::cout << std::left << std::setw(28) << name
              << "  n=" << std::setw(10) << n
              << "  time=" << std::setw(10) << std::fixed
              << std::setprecision(3) << ms << " ms";
    if (baseline_ms > 0.0)
        std::cout << "  SpeedUp=" << std::setprecision(2)
                  << baseline_ms / ms << "x";
    std::cout << "\n";
}

// ============================================================
//  Туршилтын өгөгдлийн хэмжээнүүд
// ============================================================

constexpr size_t SIZE_SMALL  =    10'000;   // 10k
constexpr size_t SIZE_MEDIUM =   100'000;   // 100k
constexpr size_t SIZE_LARGE  = 1'000'000;   // 1M

#endif // COMMON_H