// ============================================================
//  bucket_sort_cuda.cu  —  Bucket Sort: CUDA хувилбар
//  F.CSM306  Параллел ба хуваарилагдсан тооцоолол
//  Багийн дугаар: 8
// ============================================================
//
//  Хэрэгжүүлэлтийн гол санаа:
//    1. HOST → DEVICE  өгөгдөл дамжуулна
//    2. Kernel 1 (assign_buckets):
//         Элемент бүрийг thread бүр тооцоолж, аль bucket-т
//         харьяалагдахыг тодорхойлно → bucket_ids[], bucket_counts[]
//    3. CPU дээр prefix-sum (exclusive scan) хийж offset тооцоолно
//    4. Kernel 2 (scatter):
//         Элемент бүрийг зөв bucket offset руу байрлуулна
//    5. CPU дээр bucket бүрийг std::sort-аар эрэмбэлнэ
//         (жижиг bucket → CPU sort хангалттай)
//    6. DEVICE → HOST  үр дүнг буцаана
//
//  Хэмжилт:
//    • transfer_time  : H→D + D→H нийт дамжуулалтын хугацаа
//    • compute_time   : зөвхөн GPU kernel-ийн хугацаа
//    • total_time     : transfer + compute
// ============================================================

#include "common.h"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cmath>
#include <numeric>
#include <stdexcept>
#include <cstdio>

// ============================================================
//  CUDA алдааг шалгах макро
// ============================================================
#define CUDA_CHECK(call)                                               \
    do                                                                 \
    {                                                                  \
        cudaError_t err = (call);                                      \
        if (err != cudaSuccess)                                        \
        {                                                              \
            std::fprintf(stderr, "CUDA error %s:%d  %s\n",             \
                         __FILE__, __LINE__, cudaGetErrorString(err)); \
            throw std::runtime_error(cudaGetErrorString(err));         \
        }                                                              \
    } while (0)

// ============================================================
//  Тохиргооны тогтмолууд
// ============================================================
static constexpr int BLOCK_SIZE = 256;   // Thread-ийн тоо нэг блок дотор
static constexpr int NUM_BUCKETS = 1024; // Bucket-ийн нийт тоо

// ============================================================
//  Kernel 1: assign_buckets
//  Зорилго: массивын элемент бүрт bucket индекс оноох
//
//  Параметр:
//    d_data   — оролтын массив (device)
//    d_ids    — элемент бүрийн bucket индекс (гаралт, device)
//    d_counts — bucket бүрийн элементийн тоо (atomic, device)
//    n        — нийт элементийн тоо
//    min_val  — массивын хамгийн бага утга
//    range    — max_val - min_val
//    B        — bucket-ийн тоо
// ============================================================
__global__ void assign_buckets(const double *__restrict__ d_data,
                               int *__restrict__ d_ids,
                               int *__restrict__ d_counts,
                               int n,
                               double min_val,
                               double range,
                               int B)
{
    // Global thread индекс
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    // Bucket индекс тооцоолох  (Томьёо: floor((x - min)/range * B))
    double normalized = (d_data[idx] - min_val) / range;
    int bid = static_cast<int>(normalized * B);

    // Хязгаарын шалгалт — floating-point дугуйрлаас хамгаалах
    if (bid >= B)
        bid = B - 1;
    if (bid < 0)
        bid = 0;

    d_ids[idx] = bid;

    // Bucket-ийн тоолуурыг atomic-аар нэмэгдүүлнэ
    // (олон thread ижил bucket руу зэрэг бичих үед аюулгүй)
    atomicAdd(&d_counts[bid], 1);
}

// ============================================================
//  Kernel 2: scatter
//  Зорилго: элемент бүрийг bucket-ийн эхлэх offset дагуу
//           гаралтын массивт байрлуулах
//
//  Параметр:
//    d_data    — оролтын массив (device)
//    d_ids     — assign_buckets-аас гарсан bucket индексүүд
//    d_offsets — prefix-sum-аар тооцоолсон bucket эхлэлүүд
//    d_pos     — bucket бүрийн одоогийн бичих байрлал (atomic)
//    d_out     — гаралтын массив (device)
//    n         — нийт элементийн тоо
// ============================================================
__global__ void scatter(const double *__restrict__ d_data,
                        const int *__restrict__ d_ids,
                        const int *__restrict__ d_offsets,
                        int *__restrict__ d_pos,
                        double *__restrict__ d_out,
                        int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    int bid = d_ids[idx];

    // Bucket дотор байрлуулах индексийг atomic-аар авна
    int local_pos = atomicAdd(&d_pos[bid], 1);

    // Глобал байрлал = bucket эхлэл + локал байрлал
    d_out[d_offsets[bid] + local_pos] = d_data[idx];
}

// ============================================================
//  Sequential Bucket Sort — baseline хэмжилтэд ашиглана
//  common.h-ийн generate_data()-тай ижил өгөгдөл ашигладаг
// ============================================================
static double sequential_bucket_sort(const std::vector<double> &data)
{
    const int B = NUM_BUCKETS;
    const int n = static_cast<int>(data.size());

    double min_val = *std::min_element(data.begin(), data.end());
    double max_val = *std::max_element(data.begin(), data.end());
    double range = max_val - min_val;
    if (range == 0.0)
        range = 1.0;

    std::vector<std::vector<double>> buckets(B);
    for (int i = 0; i < n; i++)
    {
        int bid = static_cast<int>((data[i] - min_val) / range * B);
        if (bid >= B)
            bid = B - 1;
        buckets[bid].push_back(data[i]);
    }
    for (int i = 0; i < B; i++)
        if (buckets[i].size() > 1)
            std::sort(buckets[i].begin(), buckets[i].end());

    // Үр дүнг нэгтгэх (хэмжилтэнд орно)
    std::vector<double> out;
    out.reserve(n);
    for (int i = 0; i < B; i++)
        for (double v : buckets[i])
            out.push_back(v);

    return 0.0; // хугацааг гаднаас Timer-аар хэмжинэ
}

// 3 warm-up + 10 хэмжилтийн дундаж sequential хугацаа (ms)
static double benchmark_sequential(const std::vector<double> &data)
{
    // 3 warm-up
    for (int i = 0; i < 3; i++)
        sequential_bucket_sort(data);

    constexpr int RUNS = 10;
    double total = 0.0;
    for (int r = 0; r < RUNS; r++)
    {
        Timer t;
        t.start();
        sequential_bucket_sort(data);
        total += t.stop();
    }
    return total / RUNS;
}

// ============================================================
//  Хэмжилтийн бүтэц
// ============================================================
struct CudaTimings
{
    double transfer_h2d_ms = 0.0; // Host → Device
    double transfer_d2h_ms = 0.0; // Device → Host
    double kernel_ms = 0.0;       // GPU kernel цаг
    double cpu_sort_ms = 0.0;     // Bucket-дотор CPU sort (D→H дараа)
    double total_ms = 0.0;        // Нийт хугацаа
    long long total_ops = 0;      // Нийт үйлдлийн тоо
    double bandwidth_gbs = 0.0;   // Achievable bandwidth (GB/s)
};

// ============================================================
//  bucket_sort_cuda_once
//  Нэг удаагийн бүрэн гүйцэтгэл (warm-up болон хэмжилтэнд хоёуланд)
// ============================================================
static CudaTimings bucket_sort_cuda_once(const std::vector<double> &host_in,
                                         std::vector<double> &host_out)
{
    CudaTimings t;
    const int n = static_cast<int>(host_in.size());
    const int B = NUM_BUCKETS;

    // ── Массивын хамгийн бага, их утга (CPU дээр) ──────────────
    double min_val = *std::min_element(host_in.begin(), host_in.end());
    double max_val = *std::max_element(host_in.begin(), host_in.end());
    double range = max_val - min_val;
    // Бүх элемент ижил утгатай онцгой тохиолдол
    if (range == 0.0)
        range = 1.0;

    // ── Device санах ой хуваарилах ──────────────────────────────
    double *d_data = nullptr; // Оролт
    double *d_out = nullptr;  // Гаралт
    int *d_ids = nullptr;     // Bucket индексүүд
    int *d_counts = nullptr;  // Bucket-ийн тоолуур
    int *d_pos = nullptr;     // Scatter-ийн позиц (atomic)
    int *d_offsets = nullptr; // Prefix-sum offset

    CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ids, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pos, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_offsets, B * sizeof(int)));

    // CUDA Event-ээр нарийн хугацаа хэмжих
    cudaEvent_t ev0, ev1, ev2, ev3;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2));
    CUDA_CHECK(cudaEventCreate(&ev3));

    // ── H → D дамжуулалт ────────────────────────────────────────
    CUDA_CHECK(cudaEventRecord(ev0));
    CUDA_CHECK(cudaMemcpy(d_data, host_in.data(), n * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_counts, 0, B * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_pos, 0, B * sizeof(int)));
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_h2d = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_h2d, ev0, ev1));
    t.transfer_h2d_ms = ms_h2d;

    // ── Kernel 1: assign_buckets ─────────────────────────────────
    int grid = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    CUDA_CHECK(cudaEventRecord(ev0));
    assign_buckets<<<grid, BLOCK_SIZE>>>(d_data, d_ids, d_counts,
                                         n, min_val, range, B);
    CUDA_CHECK(cudaGetLastError());

    // ── CPU: prefix-sum (exclusive scan) ────────────────────────
    // Device → Host-д counts татаж, CPU дээр scan хийнэ
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev1));

    std::vector<int> h_counts(B), h_offsets(B);
    CUDA_CHECK(cudaMemcpy(h_counts.data(), d_counts, B * sizeof(int),
                          cudaMemcpyDeviceToHost));

    // Exclusive prefix-sum: offset[i] = sum(counts[0..i-1])
    h_offsets[0] = 0;
    for (int i = 1; i < B; i++)
        h_offsets[i] = h_offsets[i - 1] + h_counts[i - 1];

    CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), B * sizeof(int),
                          cudaMemcpyHostToDevice));

    // ── Kernel 2: scatter ────────────────────────────────────────
    scatter<<<grid, BLOCK_SIZE>>>(d_data, d_ids, d_offsets, d_pos, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev2));
    CUDA_CHECK(cudaEventSynchronize(ev2));

    float ms_kernel = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_kernel, ev0, ev2));
    t.kernel_ms = ms_kernel;

    // ── D → H дамжуулалт (CUDA Event-ээр тусад нь хэмжинэ) ──────
    host_out.resize(n);
    CUDA_CHECK(cudaEventRecord(ev2));
    CUDA_CHECK(cudaMemcpy(host_out.data(), d_out, n * sizeof(double),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev3));
    CUDA_CHECK(cudaEventSynchronize(ev3));
    float ms_d2h = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_d2h, ev2, ev3));
    t.transfer_d2h_ms = ms_d2h;

    // ── CPU: bucket бүрийг эрэмбэлэх (D→H-аас тусад нь) ────────
    // Өгөгдөл host дээр байгаа тул зөвхөн sort-ийн хугацааг хэмжинэ
    Timer cpu_timer;
    cpu_timer.start();
    for (int i = 0; i < B; i++)
    {
        if (h_counts[i] > 1)
        {
            std::sort(host_out.begin() + h_offsets[i],
                      host_out.begin() + h_offsets[i] + h_counts[i]);
        }
    }
    t.cpu_sort_ms = cpu_timer.stop();

    t.total_ms = t.transfer_h2d_ms + t.kernel_ms + t.cpu_sort_ms + t.transfer_d2h_ms;

    // ── Цэвэрлэх ────────────────────────────────────────────────
    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_offsets));

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaEventDestroy(ev2));
    CUDA_CHECK(cudaEventDestroy(ev3));

    return t;
}

// ============================================================
//  benchmark_cuda
//  3 warm-up + 10 хэмжилтийн дундажийг буцаана
//  common.h-тай нийцсэн интерфэйс
// ============================================================
CudaTimings benchmark_cuda(const std::vector<double> &data)
{
    std::vector<double> out;

    // 3 warm-up (GPU-ийн JIT compile болон cache дулаацуулалт)
    for (int i = 0; i < 3; i++)
        bucket_sort_cuda_once(data, out);

    // 10 хэмжилт
    CudaTimings sum{};
    constexpr int RUNS = 10;
    for (int r = 0; r < RUNS; r++)
    {
        CudaTimings t = bucket_sort_cuda_once(data, out);
        sum.transfer_h2d_ms += t.transfer_h2d_ms;
        sum.transfer_d2h_ms += t.transfer_d2h_ms;
        sum.kernel_ms += t.kernel_ms;
        sum.cpu_sort_ms += t.cpu_sort_ms;
        sum.total_ms += t.total_ms;
    }

    // Дундаж
    CudaTimings avg;
    avg.transfer_h2d_ms = sum.transfer_h2d_ms / RUNS;
    avg.transfer_d2h_ms = sum.transfer_d2h_ms / RUNS;
    avg.kernel_ms = sum.kernel_ms / RUNS;
    avg.cpu_sort_ms = sum.cpu_sort_ms / RUNS;
    avg.total_ms = sum.total_ms / RUNS;

    // Нийт үйлдэл: assign (n*3 ops) + scatter (n*2 ops) + cpu_sort (n*log2(n/B) per bucket)
    long long assign_ops = (long long)data.size() * 3;
    long long scatter_ops = (long long)data.size() * 2;
    long long sort_ops = (long long)data.size() * (long long)std::ceil(std::log2((double)data.size() / NUM_BUCKETS + 1));
    avg.total_ops = assign_ops + scatter_ops + sort_ops;

    // Achievable bandwidth: нийт байт шилжүүлсэн / kernel хугацаа
    // Kernel уншина + бичнэ: d_data(read) + d_ids(write) + d_counts(rw) + d_out(write)
    double bytes_transferred = (double)data.size() * sizeof(double) * 2 // d_data read, d_out write
                               + (double)data.size() * sizeof(int) * 2; // d_ids write, d_counts atomic
    avg.bandwidth_gbs = (bytes_transferred / 1e9) / (avg.kernel_ms / 1e3);

    // Сүүлийн warm-up үр дүн зөв эрэмбэлэгдсэн эсэхийг шалгана
    if (!is_sorted_correct(out))
        throw std::runtime_error("CUDA Bucket Sort: буруу үр дүн гарлаа!");

    return avg;
}

// ============================================================
//  main — Туршилтын гол урсгал
// ============================================================
int main()
{
    std::printf("=== Bucket Sort: CUDA хувилбар ===\n");
    std::printf("Bucket тоо : %d\n", NUM_BUCKETS);
    std::printf("Block хэмжээ: %d thread\n\n", BLOCK_SIZE);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s  (SM: %d.%d, VRAM: %.0f MB)\n\n",
                prop.name, prop.major, prop.minor,
                prop.totalGlobalMem / 1048576.0);

    // Header — зөвхөн нэг удаа хэвлэнэ
    std::printf("%-10s | %8s | %8s | %8s | %8s | %8s | %8s | %7s | %12s | %10s\n",
                "N", "Seq(ms)", "H2D(ms)", "Kern(ms)", "Sort(ms)", "D2H(ms)",
                "Tot(ms)", "SpeedUp", "TotalOps", "BW(GB/s)");
    std::printf("%s\n", std::string(110, '-').c_str());

    const size_t sizes[] = {SIZE_SMALL, SIZE_MEDIUM, SIZE_LARGE};

    for (int s = 0; s < 3; s++)
    {
        size_t n = sizes[s];
        auto data = generate_data(n);

        double seq_ms = benchmark_sequential(data);
        CudaTimings t = benchmark_cuda(data);
        double speedup = seq_ms / t.total_ms;

        // Row — loop дотор
        std::printf("%-10zu | %8.3f | %8.3f | %8.3f | %8.3f | %8.3f | %8.3f | %6.2fx | %12lld | %10.2f\n",
                    n, seq_ms,
                    t.transfer_h2d_ms, t.kernel_ms, t.cpu_sort_ms, t.transfer_d2h_ms,
                    t.total_ms, speedup, t.total_ops, t.bandwidth_gbs);
    }

    std::printf("\n[OK] Бүх хэмжилт амжилттай дууслаа.\n");
    return 0;
}
