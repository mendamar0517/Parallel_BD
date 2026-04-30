#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

// run: g++ -O2 -std=c++17 -pthread bucket_std.cpp -o bucket_std.exe
//     .\bucket_std

using Clock = std::chrono::steady_clock;

static std::vector<int> generate_data(size_t n, unsigned int seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 1'000'000);
    std::vector<int> data(n);
    for (size_t i = 0; i < n; ++i)
        data[i] = dist(rng);
    return data;
}

static bool is_sorted_non_decreasing(const std::vector<int>& a)
{
    for (size_t i = 1; i < a.size(); ++i)
    {
        if (a[i - 1] > a[i])
            return false;
    }
    return true;
}

static long long checksum64(const std::vector<int>& a)
{
    long long s = 0;
    for (int x : a)
        s += x;
    return s;
}

static size_t bucket_index(int x, int min_val, double range, size_t bucket_count)
{
    size_t idx = static_cast<size_t>(
        ((static_cast<double>(x) - static_cast<double>(min_val)) / range) * bucket_count
    );
    if (idx >= bucket_count)
        idx = bucket_count - 1;
    return idx;
}

static void bucket_sort_std(std::vector<int>& a, int thread_count)
{
    if (a.size() <= 1)
        return;

    auto [min_it, max_it] = std::minmax_element(a.begin(), a.end());
    int min_val = *min_it;
    int max_val = *max_it;

    if (min_val == max_val)
        return;

    size_t n = a.size();
    if (thread_count < 1)
        thread_count = 1;

    size_t bucket_count = std::max<size_t>(
        static_cast<size_t>(thread_count) * 4,
        static_cast<size_t>(std::sqrt(static_cast<double>(n)))
    );

    double range = static_cast<double>(max_val) - static_cast<double>(min_val) + 1.0;

    // thread бүр өөрийн local bucket-ууд дээр бичнэ
    // ингэснээр push_back дээр mutex хэрэггүй
    std::vector<std::vector<std::vector<int>>> local_buckets(
        thread_count,
        std::vector<std::vector<int>>(bucket_count)
    );

    std::vector<std::thread> workers;
    workers.reserve(thread_count);

    size_t chunk = n / static_cast<size_t>(thread_count);

    // 1-р үе шат: өгөгдлийг thread бүр local bucket-ууд руу тараах ба өгөгдөл бүрийн харгалзах bucket idx олж тараана 
    for (int t = 0; t < thread_count; ++t)
    {
        workers.emplace_back([&, t]()
        {
            size_t begin = static_cast<size_t>(t) * chunk;
            size_t end = (t == thread_count - 1) ? n : begin + chunk;

            for (size_t i = begin; i < end; ++i)
            {
                size_t idx = bucket_index(a[i], min_val, range, bucket_count);
                local_buckets[t][idx].push_back(a[i]);
            }
        });
    }

    for (auto& th : workers)
        th.join();

    // 2-р үе шат: local bucket-уудыг global bucket-ууд руу нэгтгэнэ
    std::vector<std::vector<int>> buckets(bucket_count);

    for (size_t b = 0; b < bucket_count; ++b)
    {
        size_t total_size = 0;
        for (int t = 0; t < thread_count; ++t)
            total_size += local_buckets[t][b].size();

        buckets[b].reserve(total_size);

        for (int t = 0; t < thread_count; ++t)
        {
            auto& src = local_buckets[t][b];
            buckets[b].insert(buckets[b].end(), src.begin(), src.end());
        }
    }

    // 3-р үе шат: bucket-уудыг параллелаар sort хийнэ
    workers.clear();

    size_t bucket_chunk = bucket_count / static_cast<size_t>(thread_count);
    if (bucket_chunk == 0)
        bucket_chunk = 1;

    for (int t = 0; t < thread_count; ++t)
    {
        workers.emplace_back([&, t]()
        {
            size_t begin_b = static_cast<size_t>(t) * bucket_chunk;
            size_t end_b = (t == thread_count - 1)
                               ? bucket_count
                               : std::min(bucket_count, begin_b + bucket_chunk);

            for (size_t b = begin_b; b < end_b; ++b)
                // bucket дотор std sort ашиглан эрэмбэлнэ
                std::sort(buckets[b].begin(), buckets[b].end());
        });
    }

    for (auto& th : workers)
        th.join();

    // 4-р үе шат: буцааж нэг массивт нийлүүлэх
    size_t pos = 0;
    for (const auto& bucket : buckets)
    {
        for (int x : bucket)
            a[pos++] = x;
    }
}

int main()
{
    const std::vector<size_t> sizes = {10'000, 100'000, 1'000'000};
    const int WARMUPS = 3;
    const int RUNS = 10;

    unsigned int hw = std::thread::hardware_concurrency();
    int max_threads = (hw == 0) ? 8 : static_cast<int>(hw);
    if (max_threads > 16)
        max_threads = 16;

    std::ofstream csv("bucket_std.csv");
    csv << "workload,impl,threads,size,run_i,elapsed_ms,notes\n";

    for (size_t n : sizes)
    {
        for (int threads = 1; threads <= max_threads; ++threads)
        {
            // warmup
            for (int w = 0; w < WARMUPS; ++w)
            {
                std::vector<int> warm = generate_data(
                    n,
                    5000u + static_cast<unsigned int>(n) + static_cast<unsigned int>(threads * 100) + w
                );
                bucket_sort_std(warm, threads);
            }

            for (int run = 0; run < RUNS; ++run)
            {
                unsigned int seed =
                    2026u + static_cast<unsigned int>(n) * 31u + static_cast<unsigned int>(run);

                std::vector<int> data = generate_data(n, seed);

                auto start = Clock::now();
                bucket_sort_std(data, threads);
                auto end = Clock::now();

                double elapsed_ms =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / 1e6;

                bool ok = is_sorted_non_decreasing(data);
                long long sum = checksum64(data);

                csv << "bucket_sort,std,"
                    << threads << ","
                    << n << ","
                    << run << ","
                    << elapsed_ms << ","
                    << "sorted=" << (ok ? 1 : 0) << ";checksum=" << sum
                    << "\n";

                std::cout << "[std] size=" << n
                          << " threads=" << threads
                          << " run=" << run
                          << " elapsed_ms=" << elapsed_ms
                          << " sorted=" << ok
                          << "\n";
            }
        }
    }

    return 0;
}