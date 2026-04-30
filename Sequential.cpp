#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>

using namespace std;
using namespace std::chrono;

void sequentialBucketSort(vector<float>& arr) {
    int n = arr.size();
    if (n <= 0) return;

    // 1. Хувингуудыг үүсгэх
    vector<vector<float>> buckets(n);

    // 2. Индекс тооцоолж, хувин руу хийх
    for (int i = 0; i < n; i++) {
        int bucketIndex = (int)(n * arr[i]);
        
        // Хэрэв arr[i] нь яг 1.0 бол индекс n болно. Үүнийг n-1 рүү шилжүүлнэ.
        if (bucketIndex >= n) {
            bucketIndex = n - 1;
        }
        
        buckets[bucketIndex].push_back(arr[i]);
    }

    // 3. Хувин бүрийг эрэмбэлэх
    for (int i = 0; i < n; i++) {
        sort(buckets[i].begin(), buckets[i].end());
    }

    // 4. Нэгтгэх
    int index = 0;
    for (int i = 0; i < n; i++) {
        for (float val : buckets[i]) {
            arr[index++] = val;
        }
    }
}

void runTest(int size) {
    // vector-г static байдлаар үүсгэхгүй бол Stack Overflow болох магадлалтай (1M тохиолдолд)
    vector<float> data;
    data.reserve(size);
    
    for (int i = 0; i < size; i++) {
        data.push_back((float)rand() / (float)RAND_MAX);
    }

    cout << "Elements: " << size << " | Sorting...";
    
    auto start = high_resolution_clock::now();
    sequentialBucketSort(data);
    auto stop = high_resolution_clock::now();

    auto duration = duration_cast<milliseconds>(stop - start);
    cout << " Done! Time: " << duration.count() << " ms" << endl;
}

int main() {
    srand(time(0));
    cout << "--- Fixed Bucket Sort (Sequential) ---" << endl;
    
    runTest(10000);    // 10k
    runTest(100000);   // 100k
    runTest(1000000);  // 1M
    
    return 0;
}