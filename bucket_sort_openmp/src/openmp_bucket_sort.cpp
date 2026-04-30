#include "common.h"
#include <omp.h>
#include <cmath>
#include <functional>

// ============================================================
//  Sequential Bucket Sort
// ============================================================
void bucket_sort_sequential(std::vector<double>& arr, int num_buckets = -1) {
    int n = (int)arr.size();
    if (n <= 1) return;
    if (num_buckets <= 0) num_buckets = (int)std::sqrt((double)n);

    std::vector<std::vector<double>> buckets(num_buckets);
    for (int i = 0; i < n; i++) {
        int idx = (int)(arr[i] * num_buckets);
        if (idx >= num_buckets) idx = num_buckets - 1;
        buckets[idx].push_back(arr[i]);
    }
    for (int i = 0; i < num_buckets; i++)
        std::sort(buckets[i].begin(), buckets[i].end());
    int pos = 0;
    for (int i = 0; i < num_buckets; i++)
        for (double val : buckets[i])
            arr[pos++] = val;
}

// ============================================================
//  OpenMP v1 — critical section (overhead их, харьцуулалтад)
// ============================================================
void bucket_sort_openmp_v1(std::vector<double>& arr, int num_threads = 0) {
    int n = (int)arr.size();
    if (n <= 1) return;
    int num_buckets = (int)std::sqrt((double)n);
    if (num_threads > 0) omp_set_num_threads(num_threads);

    std::vector<std::vector<double>> buckets(num_buckets);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        int idx = (int)(arr[i] * num_buckets);
        if (idx >= num_buckets) idx = num_buckets - 1;
        #pragma omp critical
        { buckets[idx].push_back(arr[i]); }
    }
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < num_buckets; i++)
        std::sort(buckets[i].begin(), buckets[i].end());

    int pos = 0;
    for (int i = 0; i < num_buckets; i++)
        for (double val : buckets[i])
            arr[pos++] = val;
}

// ============================================================
//  OpenMP v2 — thread-private + parallel merge
//
//  Өмнөх хувилбарын асуудал:
//    merge алхам sequential байсан => том n-д bottleneck
//
//  Засвар:
//    - prefix sum ашиглан output position тооцно
//    - parallel memcpy-р эцсийн нэгтгэлт хийнэ
// ============================================================
void bucket_sort_openmp_v2(std::vector<double>& arr, int num_threads = 0) {
    int n = (int)arr.size();
    if (n <= 1) return;

    if (num_threads <= 0) num_threads = omp_get_max_threads();
    int num_buckets = (int)std::sqrt((double)n);
    omp_set_num_threads(num_threads);

    // 1. Thread-private хуваарилалт (lock-free)
    std::vector<std::vector<std::vector<double>>>
        bp(num_threads, std::vector<std::vector<double>>(num_buckets));

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        #pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            int idx = (int)(arr[i] * num_buckets);
            if (idx >= num_buckets) idx = num_buckets - 1;
            bp[tid][idx].push_back(arr[i]);
        }
    }

    // 2. Bucket бүрийн нэгдсэн хэмжээг тооцно (prefix sum)
    std::vector<int> bucket_size(num_buckets, 0);
    std::vector<int> bucket_start(num_buckets, 0);
    for (int i = 0; i < num_buckets; i++) {
        for (int t = 0; t < num_threads; t++)
            bucket_size[i] += (int)bp[t][i].size();
    }
    for (int i = 1; i < num_buckets; i++)
        bucket_start[i] = bucket_start[i-1] + bucket_size[i-1];

    // 3. Parallel: нэгтгэж эрэмбэлж, шууд arr-д бичнэ
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < num_buckets; i++) {
        int pos = bucket_start[i];
        for (int t = 0; t < num_threads; t++)
            for (double val : bp[t][i])
                arr[pos++] = val;
        std::sort(arr.begin() + bucket_start[i],
                  arr.begin() + bucket_start[i] + bucket_size[i]);
    }
}

// ============================================================
//  Дундаж хэмжилт (3 удаа)
// ============================================================
double measure_avg(std::function<void()> fn, int repeat = 3) {
    double total = 0;
    for (int i = 0; i < repeat; i++) {
        Timer t; t.start(); fn(); total += t.stop();
    }
    return total / repeat;
}

// ============================================================
//  main
// ============================================================
int main() {
    std::cout << "=== OpenMP Bucket Sort (Г гишүүн) ===\n\n";
    std::cout << "CPU thread тоо: " << omp_get_max_threads() << "\n\n";

    for (size_t n : {SIZE_SMALL, SIZE_MEDIUM, SIZE_LARGE}) {
        int nb = (int)std::sqrt((double)n);
        std::cout << "--- n=" << n << "  bucket=" << nb << " ---\n";

        auto orig = generate_data(n);

        // Sequential baseline
        auto d = orig;
        double ms_seq = measure_avg([&](){ d = orig; bucket_sort_sequential(d); });
        assert(is_sorted_correct(d));
        print_result("Sequential", n, ms_seq);

        // OpenMP v1
        auto d1 = orig;
        double ms_v1 = measure_avg([&](){ d1 = orig; bucket_sort_openmp_v1(d1); });
        assert(is_sorted_correct(d1));
        print_result("OpenMP v1 (critical)", n, ms_v1, ms_seq);

        // OpenMP v2
        auto d2 = orig;
        double ms_v2 = measure_avg([&](){ d2 = orig; bucket_sort_openmp_v2(d2); });
        assert(is_sorted_correct(d2));
        print_result("OpenMP v2 (private+parallel)", n, ms_v2, ms_seq);

        std::cout << "\n";
    }
    return 0;
}