//
//  benchmark.cpp — Г гишүүний хэмжилтийн файл
//
//  Compile (Mac):
//    g++ -O2 -Xpreprocessor -fopenmp -std=c++17 benchmark.cpp -o benchmark \
//      -I/opt/homebrew/opt/libomp/include \
//      -L/opt/homebrew/opt/libomp/lib -lomp
//

#include "common.h"
#include <omp.h>
#include <cmath>
#include <functional>

// ============================================================
//  Sequential Bucket Sort (baseline)
// ============================================================
void bucket_sort_sequential(std::vector<double>& arr) {
    int n = (int)arr.size();
    if (n <= 1) return;
    int nb = (int)std::sqrt((double)n);

    std::vector<std::vector<double>> buckets(nb);
    for (int i = 0; i < n; i++) {
        int idx = (int)(arr[i] * nb);
        if (idx >= nb) idx = nb - 1;
        buckets[idx].push_back(arr[i]);
    }
    for (int i = 0; i < nb; i++)
        std::sort(buckets[i].begin(), buckets[i].end());
    int pos = 0;
    for (int i = 0; i < nb; i++)
        for (double val : buckets[i])
            arr[pos++] = val;
}

// ============================================================
//  OpenMP v2 — thread-private + parallel merge (хурдан хувилбар)
// ============================================================
void bucket_sort_openmp_v2(std::vector<double>& arr, int num_threads) {
    int n = (int)arr.size();
    if (n <= 1) return;
    int nb = (int)std::sqrt((double)n);
    omp_set_num_threads(num_threads);

    // 1. Thread-private хуваарилалт (lock-free)
    std::vector<std::vector<std::vector<double>>>
        bp(num_threads, std::vector<std::vector<double>>(nb));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        #pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            int idx = (int)(arr[i] * nb);
            if (idx >= nb) idx = nb - 1;
            bp[tid][idx].push_back(arr[i]);
        }
    }

    // 2. Prefix sum — bucket бүрийн эхлэх байрлал
    std::vector<int> bucket_size(nb, 0);
    std::vector<int> bucket_start(nb, 0);
    for (int i = 0; i < nb; i++)
        for (int t = 0; t < num_threads; t++)
            bucket_size[i] += (int)bp[t][i].size();
    for (int i = 1; i < nb; i++)
        bucket_start[i] = bucket_start[i-1] + bucket_size[i-1];

    // 3. Parallel нэгтгэлт + эрэмбэлэлт — шууд arr-д бичнэ
    #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
    for (int i = 0; i < nb; i++) {
        int pos = bucket_start[i];
        for (int t = 0; t < num_threads; t++)
            for (double val : bp[t][i])
                arr[pos++] = val;
        std::sort(arr.begin() + bucket_start[i],
                  arr.begin() + bucket_start[i] + bucket_size[i]);
    }
}

// ============================================================
//  Дундаж хэмжилт (3 удаа давтана)
// ============================================================
double measure_avg(std::function<void()> fn, int repeat = 3) {
    double total = 0;
    for (int i = 0; i < repeat; i++) {
        Timer t; t.start(); fn(); total += t.stop();
    }
    return total / repeat;
}

void print_header() {
    std::cout << std::left
              << std::setw(32) << "Хувилбар"
              << std::setw(12) << "n"
              << std::setw(14) << "Цаг (ms)"
              << std::setw(10) << "SpeedUp"
              << "\n" << std::string(68, '-') << "\n";
}

void print_row(const std::string& name, size_t n, double ms, double base) {
    std::cout << std::left
              << std::setw(32) << name
              << std::setw(12) << n
              << std::setw(14) << std::fixed << std::setprecision(3) << ms
              << std::setw(10) << std::setprecision(2) << base / ms << "x"
              << "\n";
}

// ============================================================
//  main
// ============================================================
int main() {
    std::cout << "\n========================================\n";
    std::cout << "   Bucket Sort — Харьцуулсан Benchmark\n";
    std::cout << "========================================\n";
    std::cout << "CPU thread тоо: " << omp_get_max_threads() << "\n";

    const int THREADS[] = {2, 4, 8};

    for (size_t n : {SIZE_SMALL, SIZE_MEDIUM, SIZE_LARGE}) {
        int nb = (int)std::sqrt((double)n);
        std::cout << "\n--- n=" << n << "  bucket=" << nb << " ---\n";
        print_header();

        auto orig = generate_data(n);

        // Sequential baseline
        auto d = orig;
        double ms_seq = measure_avg([&](){ d = orig; bucket_sort_sequential(d); });
        assert(is_sorted_correct(d));
        print_row("Sequential (baseline)", n, ms_seq, ms_seq);

        // OpenMP v2 — thread тоогоор
        for (int th : THREADS) {
            auto d2 = orig;
            double ms = measure_avg([&](){ d2 = orig; bucket_sort_openmp_v2(d2, th); });
            assert(is_sorted_correct(d2));
            print_row("OpenMP v2 (" + std::to_string(th) + " thread)", n, ms, ms_seq);
        }
    }

    std::cout << "\n========================================\n";
    std::cout << "  SpeedUp = T_sequential / T_parallel\n";
    std::cout << "  SpeedUp > 1 => параллел хувилбар хурдан\n";
    std::cout << "========================================\n\n";
    return 0;
}