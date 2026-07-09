#ifndef MY_MPI_SQ_H
#define MY_MPI_SQ_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include "my_simd.h"
#include "my_multithread.h"

// 距离量化范围（内积距离 = 1 - dot，dot∈[-1,1]，所以距离∈[0,2]）
static const float SQ_MIN_VAL = 0.0f;
static const float SQ_MAX_VAL = 2.0f;
static const float SQ_SCALE = 65535.0f / (SQ_MAX_VAL - SQ_MIN_VAL);  // 改为 16 位

// 使用 uint16_t 替代 uint8_t
inline uint16_t quantize_dist(float d) {
    float t = (d - SQ_MIN_VAL) * SQ_SCALE;
    if (t < 0.0f) t = 0.0f;
    if (t > 65535.0f) t = 65535.0f;
    return (uint16_t)(t + 0.5f);
}

inline float dequantize_dist(uint16_t q) {
    return (float)q / 65535.0f * (SQ_MAX_VAL - SQ_MIN_VAL) + SQ_MIN_VAL;
}

// 新的MPI搜索函数：通信时压缩距离为uint16_t
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_ivf_pq_search_sq(
    float* local_base,
    int local_n,
    int start_global,
    const float* query,
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& local_codes,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int vecdim, int k, int p_pq, int nprobe,
    int rank, int nprocs)
{
    // ★ 关键修改：把 k 换成 p_pq，让本地返回 p_pq 个候选 ★
    auto local_pq = ivf_pq_search_singlethread(
        local_base, query, codebook, local_codes,
        centroids, local_lists,
        vecdim, p_pq, p_pq, nprobe);

    // 转全局索引，并量化距离（使用 uint16_t）
    std::vector<uint16_t> local_dist_quant;
    std::vector<uint32_t> local_idx;
    while (!local_pq.empty()) {
        auto item = local_pq.top();
        local_pq.pop();
        local_dist_quant.push_back(quantize_dist(item.first));
        local_idx.push_back(start_global + item.second);
    }
    int local_cnt = local_dist_quant.size();

    // 收集数量
    std::vector<int> recv_counts(nprocs);
    MPI_Gather(&local_cnt, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    // 分配接收缓冲区
    std::vector<uint16_t> all_dist_quant;
    std::vector<uint32_t> all_idx;
    std::vector<int> displs_gather(nprocs, 0);
    if (rank == 0) {
        for (int i = 1; i < nprocs; ++i)
            displs_gather[i] = displs_gather[i-1] + recv_counts[i-1];
        int total = displs_gather[nprocs-1] + recv_counts[nprocs-1];
        all_dist_quant.resize(total);
        all_idx.resize(total);
    }

    // ★ MPI 数据类型改为 MPI_UINT16_T ★
    MPI_Gatherv(local_dist_quant.data(), local_cnt, MPI_UINT16_T,
                all_dist_quant.data(), recv_counts.data(), displs_gather.data(), MPI_UINT16_T,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);

    // rank 0 解压并归并
    std::priority_queue<std::pair<float, uint32_t>> global_heap;
    if (rank == 0) {
        for (size_t i = 0; i < all_dist_quant.size(); ++i) {
            float d = dequantize_dist(all_dist_quant[i]);
            uint32_t idx = all_idx[i];
            if (global_heap.size() < k) {
                global_heap.push({d, idx});
            } else if (d < global_heap.top().first) {
                global_heap.push({d, idx});
                global_heap.pop();
            }
        }
    }
    return global_heap;
}

#endif