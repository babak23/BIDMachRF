/*
 * BIDMachRF – GPU Random Forest
 * Faithful CUDA implementation of:
 *   Derrick Cheng & John F. Canny,
 *   "Optimizing Random Forests on GPU", UCB/EECS-2014-205, December 2014.
 *
 * Pipeline (Section 4):
 *   Pack → Sort (Thrust radix) → Compress → [mini-batch loop] →
 *   Aggregate (CPU merge) → Impurity Reduction → Update treesData → Tree Step
 *
 * Bit layout of the 64-bit packed value (Section 4.4):
 *   [63..56] tree index       (8 bits)
 *   [55..44] node index       (12 bits)
 *   [43..36] feature sample   (8 bits)
 *   [35..20] feature index    (16 bits)
 *   [19..FV] feature value    (fv bits, default 8)
 *   [ lo ]   category value   (remaining bits)
 *
 * Parameters mirror the paper's notation:
 *   n   = # data points
 *   f   = # features
 *   t   = # trees
 *   ns  = # feature samples per node  (maps to mtry for comparison)
 *   c   = # categories
 *   d   = max depth
 *   fv  = bits for feature value (default 8 → 256 bins)
 *
 * Changes from the original reconstruction for the six-dataset benchmark:
 *   1. CSV loader: heap-allocated line buffer (handles Toxic's ~4000-char
 *      rows without truncation), float-label normalisation (HIGGS stores
 *      labels as "1.000000"/"0.000000"), explicit \r stripping.
 *   2. CLI: --mtry flag added (maps to ns; accepts sqrt/log2/all/<int>)
 *      so the canonical benchmark invocation works identically across tools.
 *      --ns still works as a direct integer override.
 *   3. Tree-node accounting: the old code counted every slot in the
 *      pre-allocated max_nodes array regardless of occupancy, producing
 *      inflated node/leaf counts identical across all trees.  The new code
 *      walks the BFS tree structure to count only reachable nodes.
 *   4. Results section: restructured to match the 7.1–7.6 format used by
 *      cudarf_v2.cu and gpurf.cu. CPU/GPU speedup is computed externally
 *      by the benchmark script; this executable reports GPU timing only.
 */

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <vector>
#include <numeric>
#include <climits>
#include <string>
#include <chrono>
#include <cctype>
#include <strings.h>   /* strcasecmp */

/* =========================================================
 * Constants / compile-time parameters
 * ========================================================= */
#define FV_BITS   8
#define FV_BINS   (1 << FV_BITS)

/* Bit-field widths in the packed long (Section 4.4)
 * BITS_CAT raised from paper's 4 (max 16 classes) to 5 (max 32 classes)
 * so Letter Recognition (26 classes A-Z) is handled correctly.
 * Total bits used: 5+8+16+8+12+8 = 57 of 64 -- still fits in uint64. */
#define BITS_CAT   5
#define BITS_FV    FV_BITS
#define BITS_FIDX  16
#define BITS_FSAMP 8
#define BITS_NODE  12
#define BITS_TREE  8

#define SHIFT_CAT   0
#define SHIFT_FV    (SHIFT_CAT  + BITS_CAT)
#define SHIFT_FIDX  (SHIFT_FV   + BITS_FV)
#define SHIFT_FSAMP (SHIFT_FIDX + BITS_FIDX)
#define SHIFT_NODE  (SHIFT_FSAMP+ BITS_FSAMP)
#define SHIFT_TREE  (SHIFT_NODE + BITS_NODE)

#define MASK(b)   ((1ULL << (b)) - 1ULL)

/* =========================================================
 * GPU error checking helper
 * ========================================================= */
#define CUDA_CHECK(call)                                                  \
  do {                                                                    \
    cudaError_t _e = (call);                                              \
    if (_e != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s:%d  %s\n",                          \
              __FILE__, __LINE__, cudaGetErrorString(_e));                \
      exit(1);                                                            \
    }                                                                     \
  } while (0)

/* =========================================================
 * treesData layout  (Section 4.2 / Algorithm 1)
 * ========================================================= */
struct TreesData {
    int   *split_feat;
    float *split_thresh;
    int   *majority_cat;
    int   *is_leaf;
    int    t, max_nodes;
};

/* =========================================================
 * Pack kernel (Section 4.4)
 * ========================================================= */
__device__ __forceinline__
unsigned int hash3(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int h = 2166136261u;
    h ^= a; h *= 16777619u;
    h ^= b; h *= 16777619u;
    h ^= c; h *= 16777619u;
    return h;
}

__global__ void kernel_pack(
        const float * __restrict__ feat_mat,
        const int   * __restrict__ categories,
        const int   * __restrict__ treenodes,
        unsigned long long * __restrict__ packed_out,
        int n, int f, int t, int ns,
        const float * __restrict__ feat_min,
        const float * __restrict__ feat_max)
{
    int dp   = blockIdx.x * blockDim.x + threadIdx.x;
    int tree = blockIdx.y;
    int fsamp= blockIdx.z * blockDim.z + threadIdx.z;

    if (dp >= n || tree >= t || fsamp >= ns) return;

    int node  = treenodes[tree * n + dp];
    int cat   = categories[dp];

    unsigned int feat_idx = hash3((unsigned)tree, (unsigned)node,
                                   (unsigned)fsamp) % (unsigned)f;

    float fval  = feat_mat[feat_idx * n + dp];
    float fmin  = feat_min[feat_idx];
    float fmax  = feat_max[feat_idx];
    float range = fmax - fmin + 1e-9f;
    unsigned int qval = (unsigned int)(((fval - fmin) / range) *
                                        (FV_BINS - 1));
    qval = min(qval, (unsigned int)(FV_BINS - 1));

    unsigned long long packed =
          ((unsigned long long)(tree  & MASK(BITS_TREE))  << SHIFT_TREE)
        | ((unsigned long long)(node  & MASK(BITS_NODE))  << SHIFT_NODE)
        | ((unsigned long long)(fsamp & MASK(BITS_FSAMP)) << SHIFT_FSAMP)
        | ((unsigned long long)(feat_idx & MASK(BITS_FIDX)) << SHIFT_FIDX)
        | ((unsigned long long)(qval  & MASK(BITS_FV))    << SHIFT_FV)
        | ((unsigned long long)(cat   & MASK(BITS_CAT))   << SHIFT_CAT);

    int out_idx = dp * (t * ns) + tree * ns + fsamp;
    packed_out[out_idx] = packed;
}

/* =========================================================
 * Compression (Section 4.6)
 * ========================================================= */
struct CompressedArray {
    thrust::device_vector<unsigned long long> keys;
    thrust::device_vector<int>                counts;
    int size;
};

void compress_sorted(thrust::device_vector<unsigned long long>& sorted,
                     CompressedArray& out)
{
    int M = (int)sorted.size();
    out.keys.resize(M);
    out.counts.resize(M);

    thrust::device_vector<int> ones(M, 1);
    auto end = thrust::reduce_by_key(
                    thrust::device,
                    sorted.begin(), sorted.end(),
                    ones.begin(),
                    out.keys.begin(),
                    out.counts.begin());

    out.size = (int)(end.first - out.keys.begin());
    out.keys.resize(out.size);
    out.counts.resize(out.size);
}

/* =========================================================
 * Aggregation (Section 4.7)
 * ========================================================= */
struct CompressedCPU {
    std::vector<unsigned long long> keys;
    std::vector<int>                counts;
};

CompressedCPU aggregate_blocks(std::vector<CompressedCPU>& blocks) {
    if (blocks.empty()) return {};
    CompressedCPU result = blocks[0];

    for (int b = 1; b < (int)blocks.size(); b++) {
        CompressedCPU& other = blocks[b];
        CompressedCPU merged;
        size_t i = 0, j = 0;
        while (i < result.keys.size() && j < other.keys.size()) {
            if (result.keys[i] < other.keys[j]) {
                merged.keys.push_back(result.keys[i]);
                merged.counts.push_back(result.counts[i]);
                i++;
            } else if (result.keys[i] > other.keys[j]) {
                merged.keys.push_back(other.keys[j]);
                merged.counts.push_back(other.counts[j]);
                j++;
            } else {
                merged.keys.push_back(result.keys[i]);
                merged.counts.push_back(result.counts[i] + other.counts[j]);
                i++; j++;
            }
        }
        while (i < result.keys.size()) {
            merged.keys.push_back(result.keys[i]);
            merged.counts.push_back(result.counts[i]);
            i++;
        }
        while (j < other.keys.size()) {
            merged.keys.push_back(other.keys[j]);
            merged.counts.push_back(other.counts[j]);
            j++;
        }
        result = std::move(merged);
    }
    return result;
}

/* =========================================================
 * Impurity Reduction (Section 4.8)
 * ========================================================= */
static inline float gini(int* hist, int total) {
    if (total == 0) return 0.f;
    float g = 1.f;
    int cat_max = 1 << BITS_CAT;  /* 32 with BITS_CAT=5 */
    for (int ci = 0; ci < cat_max; ci++) {
        float p = (float)hist[ci] / (float)total;
        g -= p * p;
    }
    return g;
}

void impurity_reduction(
        const CompressedCPU& merged,
        int t, int max_nodes, int ns, int c,
        int* best_feat,
        float* best_thresh,
        float imp_threshold = 1e-4f)
{
    int total_nodes = t * max_nodes;
    std::fill(best_feat,   best_feat   + total_nodes, -1);
    std::fill(best_thresh, best_thresh + total_nodes, 0.f);
    std::vector<float> best_gain(total_nodes, 0.f);

    int N = (int)merged.keys.size();
    int i = 0;

    while (i < N) {
        unsigned long long k0 = merged.keys[i];
        int tree0  = (int)((k0 >> SHIFT_TREE)  & MASK(BITS_TREE));
        int node0  = (int)((k0 >> SHIFT_NODE)  & MASK(BITS_NODE));
        int fsamp0 = (int)((k0 >> SHIFT_FSAMP) & MASK(BITS_FSAMP));
        int feat0  = (int)((k0 >> SHIFT_FIDX)  & MASK(BITS_FIDX));

        int j = i;
        unsigned long long group_mask =
              (MASK(BITS_TREE)  << SHIFT_TREE)
            | (MASK(BITS_NODE)  << SHIFT_NODE)
            | (MASK(BITS_FSAMP) << SHIFT_FSAMP);
        unsigned long long group_key = k0 & group_mask;

        while (j < N && (merged.keys[j] & group_mask) == group_key)
            j++;

        int hist_total[1 << BITS_CAT] = {};
        int total_count = 0;
        for (int ii = i; ii < j; ii++) {
            int cat  = (int)((merged.keys[ii] >> SHIFT_CAT) & MASK(BITS_CAT));
            hist_total[cat] += merged.counts[ii];
            total_count     += merged.counts[ii];
        }

        int hist_left[1 << BITS_CAT] = {};
        int cnt_left = 0;
        float parent_gini = gini(hist_total, total_count);

        int prev_fv = -1;
        for (int ii = i; ii < j; ii++) {
            int fv  = (int)((merged.keys[ii] >> SHIFT_FV)  & MASK(BITS_FV));
            int cat = (int)((merged.keys[ii] >> SHIFT_CAT) & MASK(BITS_CAT));
            int cnt = merged.counts[ii];

            if (fv != prev_fv && prev_fv >= 0 && cnt_left > 0) {
                int cnt_right = total_count - cnt_left;
                if (cnt_right > 0) {
                    int hist_right[1 << BITS_CAT];
                    for (int ci = 0; ci < (1 << BITS_CAT); ci++)
                        hist_right[ci] = hist_total[ci] - hist_left[ci];

                    float PL = (float)cnt_left  / (float)total_count;
                    float PR = (float)cnt_right / (float)total_count;
                    float reduction = parent_gini
                                    - PL * gini(hist_left,  cnt_left)
                                    - PR * gini(hist_right, cnt_right);

                    int node_idx = tree0 * max_nodes + node0;
                    if (reduction > best_gain[node_idx] + imp_threshold) {
                        best_gain[node_idx]   = reduction;
                        best_feat[node_idx]   = feat0;
                        best_thresh[node_idx] = (float)(prev_fv + fv) * 0.5f
                                              / (float)(FV_BINS - 1);
                    }
                }
            }
            hist_left[cat] += cnt;
            cnt_left       += cnt;
            prev_fv         = fv;
        }
        i = j;
        (void)fsamp0; /* suppress unused warning */
    }
}

/* =========================================================
 * Update treesData (Section 4.8 tail)
 * ========================================================= */
void update_trees_data(
        TreesData& td,
        const int*   best_feat,
        const float* best_thresh,
        int t, int max_nodes,
        int* treenodes,
        const int* cats,
        int n, int c,
        int cur_depth, int max_depth)
{
    int num_nodes_at_depth = 1 << cur_depth;

    for (int tree = 0; tree < t; tree++) {
        for (int nd = 0; nd < num_nodes_at_depth; nd++) {
            int node_bfs = (1 << cur_depth) - 1 + nd;
            if (node_bfs >= max_nodes) continue;

            int idx = tree * max_nodes + node_bfs;
            int feat = best_feat[idx];

            if (feat < 0 || cur_depth >= max_depth - 1) {
                td.is_leaf[idx]    = 1;
                td.split_feat[idx] = -1;
            } else {
                td.split_feat[idx]   = feat;
                td.split_thresh[idx] = best_thresh[idx];
                td.is_leaf[idx]      = 0;
            }

            int hist[1 << BITS_CAT] = {};
            for (int dp = 0; dp < n; dp++) {
                if (treenodes[tree * n + dp] == node_bfs)
                    hist[cats[dp]]++;
            }
            int maj = 0;
            for (int ci = 1; ci < c; ci++)
                if (hist[ci] > hist[maj]) maj = ci;
            td.majority_cat[idx] = maj;
        }
    }
}

/* =========================================================
 * Tree Step (Section 4.9)
 * ========================================================= */
void tree_step(
        int*         treenodes,
        const float* feat_mat,
        const TreesData& td,
        int n, int t)
{
    int max_nodes = td.max_nodes;
    for (int tree = 0; tree < t; tree++) {
        for (int dp = 0; dp < n; dp++) {
            int node = treenodes[tree * n + dp];
            int idx  = tree * max_nodes + node;
            if (td.is_leaf[idx]) continue;

            int   feat   = td.split_feat[idx];
            float thresh = td.split_thresh[idx];
            float fval   = feat_mat[feat * n + dp];

            treenodes[tree * n + dp] = (fval <= thresh)
                                     ? 2 * node + 1
                                     : 2 * node + 2;
        }
    }
}

/* =========================================================
 * Classification (Section 4.10) -- CPU, as in the paper
 * ========================================================= */
int classify_one(const TreesData& td, const float* sample,
                 int t, int d, int c)
{
    int max_nodes = td.max_nodes;
    int votes[1 << BITS_CAT] = {};

    for (int tree = 0; tree < t; tree++) {
        int node = 0;
        for (int depth = 0; depth <= d; depth++) {
            int idx = tree * max_nodes + node;
            if (td.is_leaf[idx] || td.split_feat[idx] < 0) break;
            float fval   = sample[td.split_feat[idx]];
            float thresh = td.split_thresh[idx];
            node = (fval <= thresh) ? 2 * node + 1 : 2 * node + 2;
        }
        int idx = tree * max_nodes + node;
        votes[td.majority_cat[idx]]++;
    }
    return (int)(std::max_element(votes, votes + c) - votes);
}

/* =========================================================
 * Top-level training function (Algorithm 1)
 * ========================================================= */
void bidmachrf_train(
        const float* h_feat,
        const int*   h_cats,
        int n, int f, int c,
        int t, int ns, int d,
        TreesData& td,
        int block_size_n = 0)
{
    int max_nodes = (1 << (d + 1)) - 1;
    td.t         = t;
    td.max_nodes = max_nodes;
    td.split_feat   = new int  [t * max_nodes]();
    td.split_thresh = new float[t * max_nodes]();
    td.majority_cat = new int  [t * max_nodes]();
    td.is_leaf      = new int  [t * max_nodes]();

    int* treenodes = new int[t * n]();

    std::vector<float> feat_min(f,  1e30f);
    std::vector<float> feat_max(f, -1e30f);
    for (int fi = 0; fi < f; fi++) {
        for (int dp = 0; dp < n; dp++) {
            float v = h_feat[fi * n + dp];
            feat_min[fi] = std::min(feat_min[fi], v);
            feat_max[fi] = std::max(feat_max[fi], v);
        }
    }

    float *d_feat, *d_fmin, *d_fmax;
    int   *d_cats, *d_treenodes;

    CUDA_CHECK(cudaMalloc(&d_feat,      sizeof(float) * f * n));
    CUDA_CHECK(cudaMalloc(&d_fmin,      sizeof(float) * f));
    CUDA_CHECK(cudaMalloc(&d_fmax,      sizeof(float) * f));
    CUDA_CHECK(cudaMalloc(&d_cats,      sizeof(int)   * n));
    CUDA_CHECK(cudaMalloc(&d_treenodes, sizeof(int)   * t * n));

    CUDA_CHECK(cudaMemcpy(d_feat, h_feat,
               sizeof(float)*f*n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fmin, feat_min.data(),
               sizeof(float)*f,   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fmax, feat_max.data(),
               sizeof(float)*f,   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cats, h_cats,
               sizeof(int)*n,     cudaMemcpyHostToDevice));

    if (block_size_n <= 0) {
        size_t free_mem, total_mem;
        cudaMemGetInfo(&free_mem, &total_mem);
        long long bytes_per_dp = (long long)t * ns * 8 * 3;
        block_size_n = (int)std::min((long long)n,
                                      (long long)(free_mem * 0.5 / bytes_per_dp));
        block_size_n = std::max(block_size_n, 1);
        printf("[BIDMachRF] auto block_size_n = %d  (free GPU mem = %.1f MB)\n",
               block_size_n, free_mem / 1e6);
    }

    unsigned long long* d_packed;
    CUDA_CHECK(cudaMalloc(&d_packed,
               sizeof(unsigned long long) * (long long)block_size_n * t * ns));

    std::vector<int>   best_feat  (t * max_nodes, -1);
    std::vector<float> best_thresh(t * max_nodes, 0.f);

    /* How many mini-batches per depth level (for progress display) */
    int n_batches = (n + block_size_n - 1) / block_size_n;
    if (n_batches < 1) n_batches = 1;

    auto train_t0 = std::chrono::high_resolution_clock::now();

    for (int depth = 0; depth < d; depth++) {
        auto depth_t0 = std::chrono::high_resolution_clock::now();

        /* Phase header */
        printf("\n[BIDMachRF] depth %d/%d  (%d mini-batch%s, %d train instances)\n",
               depth + 1, d, n_batches,
               n_batches == 1 ? "" : "es", n);
        fflush(stdout);

        std::fill(best_feat.begin(),   best_feat.end(),   -1);
        std::fill(best_thresh.begin(), best_thresh.end(), 0.f);

        CUDA_CHECK(cudaMemcpy(d_treenodes, treenodes,
                   sizeof(int)*t*n, cudaMemcpyHostToDevice));

        std::vector<CompressedCPU> blocks_compressed;
        int batch_idx = 0;

        for (int block_start = 0; block_start < n;
             block_start += block_size_n, batch_idx++)
        {
            int block_n = std::min(block_size_n, n - block_start);
            long long pack_size = (long long)block_n * t * ns;
            int pct = (int)(100LL * (block_start + block_n) / n);

            /* -- Pack -- */
            printf("  [Pack   ] batch %d/%d  instances %d-%d  %3d%%  ... ",
                   batch_idx + 1, n_batches,
                   block_start, block_start + block_n - 1, pct);
            fflush(stdout);
            auto s0 = std::chrono::high_resolution_clock::now();

            dim3 block3d(32, 1, 4);
            dim3 grid3d((block_n + 31) / 32, t, (ns + 3) / 4);
            kernel_pack<<<grid3d, block3d>>>(
                d_feat, d_cats + block_start, d_treenodes, d_packed,
                block_n, f, t, ns, d_fmin, d_fmax);
            CUDA_CHECK(cudaDeviceSynchronize());
            double pack_ms = std::chrono::duration<double,std::milli>(
                std::chrono::high_resolution_clock::now() - s0).count();
            printf("%.1f ms\n", pack_ms);
            fflush(stdout);

            /* -- Sort -- */
            printf("  [Sort   ] batch %d/%d  %lld keys  ... ",
                   batch_idx + 1, n_batches, pack_size);
            fflush(stdout);
            s0 = std::chrono::high_resolution_clock::now();
            thrust::device_ptr<unsigned long long> dp_packed(d_packed);
            thrust::sort(thrust::device, dp_packed, dp_packed + pack_size);
            double sort_ms = std::chrono::duration<double,std::milli>(
                std::chrono::high_resolution_clock::now() - s0).count();
            printf("%.1f ms\n", sort_ms);
            fflush(stdout);

            /* -- Compress -- */
            printf("  [Compress] batch %d/%d  ... ", batch_idx + 1, n_batches);
            fflush(stdout);
            s0 = std::chrono::high_resolution_clock::now();
            thrust::device_vector<unsigned long long> d_sorted(
                    dp_packed, dp_packed + pack_size);
            CompressedArray gpu_compressed;
            compress_sorted(d_sorted, gpu_compressed);
            double comp_ms = std::chrono::duration<double,std::milli>(
                std::chrono::high_resolution_clock::now() - s0).count();
            printf("%d unique keys  %.1f ms\n", gpu_compressed.size, comp_ms);
            fflush(stdout);

            CompressedCPU cpu_block;
            cpu_block.keys.resize(gpu_compressed.size);
            cpu_block.counts.resize(gpu_compressed.size);
            thrust::copy(gpu_compressed.keys.begin(), gpu_compressed.keys.end(),
                         cpu_block.keys.begin());
            thrust::copy(gpu_compressed.counts.begin(), gpu_compressed.counts.end(),
                         cpu_block.counts.begin());
            blocks_compressed.push_back(std::move(cpu_block));
        }

        /* -- Aggregate -- */
        printf("  [Aggregate] merging %d block(s) on CPU  ... ", n_batches);
        fflush(stdout);
        auto s0 = std::chrono::high_resolution_clock::now();
        CompressedCPU merged = aggregate_blocks(blocks_compressed);
        double agg_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now() - s0).count();
        printf("%zu merged keys  %.1f ms\n", merged.keys.size(), agg_ms);
        fflush(stdout);

        /* -- Impurity reduction -- */
        printf("  [Impurity ] scanning splits  ... ");
        fflush(stdout);
        s0 = std::chrono::high_resolution_clock::now();
        impurity_reduction(merged, t, max_nodes, ns, c,
                           best_feat.data(), best_thresh.data());
        double imp_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now() - s0).count();
        printf("%.1f ms\n", imp_ms);
        fflush(stdout);

        /* -- Update tree structure -- */
        printf("  [Update   ] writing splits to treesData  ... ");
        fflush(stdout);
        s0 = std::chrono::high_resolution_clock::now();
        update_trees_data(td, best_feat.data(), best_thresh.data(),
                          t, max_nodes, treenodes, h_cats, n, c, depth, d);
        double upd_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now() - s0).count();
        printf("%.1f ms\n", upd_ms);
        fflush(stdout);

        /* -- Tree step (route samples to children) -- */
        printf("  [TreeStep ] routing %d instances to children  ... ", n);
        fflush(stdout);
        s0 = std::chrono::high_resolution_clock::now();
        tree_step(treenodes, h_feat, td, n, t);
        double step_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now() - s0).count();
        printf("%.1f ms\n", step_ms);
        fflush(stdout);

        double depth_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now() - depth_t0).count();
        printf("  depth %d/%d complete  %.2f s elapsed total  %.2f s this level\n",
               depth + 1, d,
               std::chrono::duration<double>(
                   std::chrono::high_resolution_clock::now() - train_t0).count(),
               depth_ms / 1000.0);
        fflush(stdout);
    }

    /* Final pass: mark all active leaf nodes */
    printf("\n[BIDMachRF] Marking leaf nodes  ... ");
    fflush(stdout);
    for (int tree = 0; tree < t; tree++)
        for (int dp = 0; dp < n; dp++) {
            int node = treenodes[tree * n + dp];
            int idx  = tree * max_nodes + node;
            td.is_leaf[idx] = 1;
        }
    printf("done\n");

    double total_train_s = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - train_t0).count();
    printf("[BIDMachRF] Training complete  total %.2f s\n\n", total_train_s);
    fflush(stdout);

    cudaFree(d_feat);
    cudaFree(d_fmin);
    cudaFree(d_fmax);
    cudaFree(d_cats);
    cudaFree(d_treenodes);
    cudaFree(d_packed);
    delete[] treenodes;
}

/* =========================================================
 * SHARED SPLIT ROUTINE -- pasted byte-identical into every
 * implementation in this project.
 * ========================================================= */
static unsigned long long g_splitmix64_state;

static void seed_splitmix64(unsigned long long seed) {
    g_splitmix64_state = seed;
}

static unsigned long long splitmix64_next(void) {
    unsigned long long z = (g_splitmix64_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int splitmix64_below(int n) {
    return (int)(splitmix64_next() % (unsigned long long)n);
}

static void shared_shuffle_indices(int *idx, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = splitmix64_below(i + 1);
        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
}

static void stratified_split(const int *labels, int n, int num_classes,
                              double train_frac, unsigned long long seed,
                              int *train_idx, int *train_count,
                              int *test_idx,  int *test_count)
{
    seed_splitmix64(seed);

    int *class_count = (int *)calloc((size_t)num_classes, sizeof(int));
    for (int i = 0; i < n; i++) class_count[labels[i]]++;

    int **class_idx = (int **)malloc((size_t)num_classes * sizeof(int *));
    int *fill_pos = (int *)calloc((size_t)num_classes, sizeof(int));
    for (int c = 0; c < num_classes; c++)
        class_idx[c] = (int *)malloc((size_t)class_count[c] * sizeof(int));
    for (int i = 0; i < n; i++) {
        int c = labels[i];
        class_idx[c][fill_pos[c]++] = i;
    }
    free(fill_pos);

    *train_count = 0;
    *test_count  = 0;
    for (int c = 0; c < num_classes; c++) {
        shared_shuffle_indices(class_idx[c], class_count[c]);
        int n_train_c = (int)(train_frac * class_count[c] + 0.5);
        if (n_train_c > class_count[c]) n_train_c = class_count[c];
        for (int i = 0; i < class_count[c]; i++) {
            if (i < n_train_c) train_idx[(*train_count)++] = class_idx[c][i];
            else                test_idx[(*test_count)++]  = class_idx[c][i];
        }
        free(class_idx[c]);
    }
    free(class_idx);
    free(class_count);
}
/* ================= END SHARED SPLIT ROUTINE ================ */

/* =========================================================
 * Dataset container
 * ========================================================= */
#define MAX_CLASSES_CSV    32
#define MAX_ATTRS_CSV      4096   /* increased from 2048: covers Toxic (1203 features) */

struct Dataset {
    int n_instances  = 0;
    int n_attributes = 0;
    int n_classes    = 0;
    std::vector<float> data;
    std::vector<int>   labels;
    std::vector<std::string> class_names;
};

/* =========================================================
 * CSV loader
 *   - heap-allocated line buffer (handles Toxic's ~4000-char rows)
 *   - float-label normalisation (HIGGS: "1.000000" → "1")
 *   - explicit \r stripping
 *   - matches baseline_rf.cpp loader exactly
 * ========================================================= */
static void str_trim(char *s) {
    int i = 0;
    while (s[i] && isspace((unsigned char)s[i])) i++;
    memmove(s, s + i, strlen(s) - i + 1);
    int len = (int)strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) s[--len] = '\0';
}

static int is_numeric_field(const char *s) {
    if (*s == '\0') return 0;
    char *end = NULL;
    strtod(s, &end);
    while (*end && isspace((unsigned char)*end)) end++;
    return *end == '\0';
}

static int split_csv_line(char *line, char **fields, int max_fields) {
    int n = 0;
    char *saveptr = NULL;
    char *tok = strtok_r(line, ",", &saveptr);
    while (tok && n < max_fields) {
        str_trim(tok);
        fields[n++] = tok;
        tok = strtok_r(NULL, ",", &saveptr);
    }
    return n;
}

static bool csv_load(const char *path, Dataset &out,
                     bool force_header, bool force_no_header) {
    FILE *fp = fopen(path, "r");
    if (!fp) { perror(path); return false; }

    /* Heap-allocated line buffer: Toxic rows are ~4000 chars */
    const int MAX_LINE_LEN = 1 << 20;   /* 1 MB */
    std::vector<char *> raw_lines;
    char *line = (char *)malloc(MAX_LINE_LEN);

    while (fgets(line, MAX_LINE_LEN, fp)) {
        int len = (int)strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r'))
            line[--len] = '\0';
        char *p = line;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0' || *p == '#') continue;
        raw_lines.push_back(strdup(p));
    }
    fclose(fp);
    free(line);

    if (raw_lines.empty()) {
        fprintf(stderr, "csv_load: no data in %s\n", path);
        return false;
    }

    int start_row = 0;
    if (force_header) {
        start_row = 1;
    } else if (!force_no_header) {
        /* heap-allocate probe to avoid truncating wide header rows */
        size_t probe_len = strlen(raw_lines[0]) + 1;
        char *probe = (char *)malloc(probe_len);
        memcpy(probe, raw_lines[0], probe_len);
        char *fields[MAX_ATTRS_CSV + 1];
        int nf = split_csv_line(probe, fields, MAX_ATTRS_CSV + 1);
        bool looks_like_header = false;
        for (int i = 0; i < nf - 1; i++)
            if (!is_numeric_field(fields[i])) { looks_like_header = true; break; }
        free(probe);
        if (looks_like_header) start_row = 1;
    }
    if (start_row == 1) free(raw_lines[0]);

    int data_count = (int)raw_lines.size() - start_row;
    if (data_count <= 0) {
        fprintf(stderr, "csv_load: no data rows in %s\n", path);
        return false;
    }

    /* Determine column count from first data row */
    int n_attrs, n_input;
    {
        size_t probe_len = strlen(raw_lines[start_row]) + 1;
        char *probe = (char *)malloc(probe_len);
        memcpy(probe, raw_lines[start_row], probe_len);
        char *pf[MAX_ATTRS_CSV + 1];
        n_attrs = split_csv_line(probe, pf, MAX_ATTRS_CSV + 1);
        free(probe);
        if (n_attrs < 2) {
            fprintf(stderr, "csv_load: need at least 1 feature + 1 label column\n");
            return false;
        }
        n_input = n_attrs - 1;
    }

    out.n_instances  = data_count;
    out.n_attributes = n_input;
    out.data.assign((size_t)data_count * n_input, 0.0f);
    out.labels.assign(data_count, 0);

    std::vector<std::string> class_names_seen;
    std::vector<int> missing((size_t)data_count * n_input, 0);

    for (int row = 0; row < data_count; row++) {
        char *raw = raw_lines[start_row + row];
        std::vector<char *> fields(n_attrs + 1);
        int nf = split_csv_line(raw, fields.data(), n_attrs + 1);

        if (nf != n_attrs) {
            fprintf(stderr, "csv_load: line %d has %d fields, expected %d\n",
                    start_row + row + 1, nf, n_attrs);
            free(raw); continue;
        }

        for (int col = 0; col < n_input; col++) {
            const char *f = fields[col];
            if (f[0] == '\0' || strcmp(f, "?") == 0) {
                out.data[(size_t)row * n_input + col] = 0.0f;
                missing[(size_t)row * n_input + col]  = 1;
            } else {
                out.data[(size_t)row * n_input + col] = (float)atof(f);
            }
        }

        /* Float-label normalisation: HIGGS stores "1.000000"/"0.000000".
         * Parse as float, round to int, convert back to string so that
         * "1.000000", "1.0", and "1" all map to the same class-map key. */
        const char *raw_label = fields[n_input];
        std::string label_str(raw_label);
        /* strip \r that strtok_r may leave on the last field */
        if (!label_str.empty() && label_str.back() == '\r')
            label_str.pop_back();
        try {
            float fv = std::stof(label_str);
            label_str = std::to_string((int)std::round(fv));
        } catch (...) { /* non-numeric string label -- keep as-is */ }

        int found = -1;
        for (size_t ci = 0; ci < class_names_seen.size(); ci++)
            if (label_str == class_names_seen[ci]) { found = (int)ci; break; }
        if (found < 0) {
            if ((int)class_names_seen.size() < MAX_CLASSES_CSV) {
                class_names_seen.push_back(label_str);
                found = (int)class_names_seen.size() - 1;
            } else { found = 0; }
        }
        out.labels[row] = found;
        free(raw);
    }

    out.n_classes    = (int)class_names_seen.size();
    out.class_names  = class_names_seen;

    /* impute missing values with column mean */
    for (int j = 0; j < n_input; j++) {
        double sum = 0.0; int cnt = 0;
        for (int i = 0; i < data_count; i++)
            if (!missing[(size_t)i * n_input + j])
                { sum += out.data[(size_t)i * n_input + j]; cnt++; }
        float mean = cnt > 0 ? (float)(sum / cnt) : 0.0f;
        for (int i = 0; i < data_count; i++)
            if (missing[(size_t)i * n_input + j])
                out.data[(size_t)i * n_input + j] = mean;
    }
    return true;
}

/* =========================================================
 * Tree-shape accounting: walk BFS tree to count reachable nodes.
 *
 * The old approach counted every slot in the pre-allocated max_nodes
 * array, which always gave t * max_nodes nodes and (max_nodes+1)/2
 * leaves -- identical numbers across all trees regardless of depth.
 * This function counts only nodes reachable from the root via the
 * BFS parent → child(2n+1, 2n+2) addressing scheme.
 * ========================================================= */
static void count_tree_shape(const TreesData& td, int tree,
                              int &node_count, int &leaf_count, int &max_depth)
{
    node_count = 0; leaf_count = 0; max_depth = 0;
    int max_nodes = td.max_nodes;

    /* BFS queue: (node_bfs_id, depth) */
    std::vector<std::pair<int,int>> queue;
    queue.push_back({0, 0});

    for (size_t qi = 0; qi < queue.size(); qi++) {
        int nid   = queue[qi].first;
        int depth = queue[qi].second;
        if (nid >= max_nodes) continue;

        int idx = tree * max_nodes + nid;
        node_count++;
        if (depth > max_depth) max_depth = depth;

        if (td.is_leaf[idx] || td.split_feat[idx] < 0) {
            leaf_count++;
        } else {
            queue.push_back({2 * nid + 1, depth + 1});
            queue.push_back({2 * nid + 2, depth + 1});
        }
    }
}

/* =========================================================
 * CLI
 * ========================================================= */
struct Args {
    std::string data;
    int    trees    = 100;
    int    ns       = -1;    /* -1 = compute from mtrySpec */
    std::string mtrySpec = "sqrt"; /* sqrt | log2 | all | <int> */
    int    depth    = 6;
    unsigned long long seed = 42;
    double trainFrac = 0.8;
    bool   forceHeader   = false;
    bool   forceNoHeader = false;
};

static int resolveMtry(const std::string &spec, int nFeatures) {
    if (spec == "sqrt") return std::max(1, (int)std::round(std::sqrt((double)nFeatures)));
    if (spec == "log2") return std::max(1, (int)std::round(std::log2((double)nFeatures + 1)));
    if (spec == "all")  return nFeatures;
    try {
        int v = std::stoi(spec);
        return std::max(1, std::min(v, nFeatures));
    } catch (...) {
        return std::max(1, (int)std::round(std::sqrt((double)nFeatures)));
    }
}

static Args parseArgs(int argc, char **argv) {
    Args a;
    if (argc < 2) {
        printf("Usage: %s <data.csv> [--trees N] [--mtry sqrt|log2|all|<int>] "
               "[--ns N] [--depth N] [--seed N] [--trainfrac F] "
               "[--header] [--no-header]\n", argv[0]);
        exit(EXIT_SUCCESS);
    }
    a.data = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", flag);
                exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if      (s == "--trees")     a.trees     = std::stoi(next("--trees"));
        else if (s == "--mtry")      a.mtrySpec  = next("--mtry");
        else if (s == "--ns")        a.ns        = std::stoi(next("--ns"));
        else if (s == "--depth")     a.depth     = std::stoi(next("--depth"));
        else if (s == "--seed")      a.seed      = std::stoull(next("--seed"));
        else if (s == "--trainfrac") a.trainFrac = std::stod(next("--trainfrac"));
        else if (s == "--header")    a.forceHeader   = true;
        else if (s == "--no-header") a.forceNoHeader = true;
        else if (s == "--help") {
            printf("Usage: %s <data.csv> [--trees N] [--mtry sqrt|log2|all|<int>] "
                   "[--ns N] [--depth N] [--seed N] [--trainfrac F] "
                   "[--header] [--no-header]\n", argv[0]);
            exit(EXIT_SUCCESS);
        } else {
            fprintf(stderr, "Unknown argument: %s (--help for usage)\n", s.c_str());
            exit(EXIT_FAILURE);
        }
    }
    return a;
}

/* =========================================================
 * main
 * ========================================================= */
int main(int argc, char **argv) {
    auto wallStart = std::chrono::high_resolution_clock::now();
    Args args = parseArgs(argc, argv);

    /* ---- Load dataset ---- */
    Dataset ds;
    if (!csv_load(args.data.c_str(), ds, args.forceHeader, args.forceNoHeader)) {
        fprintf(stderr, "Failed to load %s\n", args.data.c_str());
        return EXIT_FAILURE;
    }
    if (ds.n_classes > (1 << BITS_CAT)) {
        fprintf(stderr, "BIDMachRF supports up to %d classes (BITS_CAT=%d); "
                "dataset has %d.\n", 1 << BITS_CAT, BITS_CAT, ds.n_classes);
        return EXIT_FAILURE;
    }

    /* Resolve ns (feature samples per node = mtry in RF parlance) */
    int ns = (args.ns > 0) ? args.ns : resolveMtry(args.mtrySpec, ds.n_attributes);

    printf("=== BIDMachRF (Cheng & Canny 2014 reconstruction) ===\n");
    printf("Loaded %s: %d instances, %d attributes, %d classes\n",
           args.data.c_str(), ds.n_instances, ds.n_attributes, ds.n_classes);
    printf("Config: trees=%d mtry=%d (%s) depth=%d seed=%llu trainFrac=%.2f\n",
           args.trees, ns, args.mtrySpec.c_str(), args.depth, args.seed, args.trainFrac);

    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("GPU: %s (SM %d.%d, %d multiprocessors)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    int runtimeVer = 0, driverVer = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVer));
    CUDA_CHECK(cudaDriverGetVersion(&driverVer));
    printf("CUDA runtime %d.%d, driver %d.%d\n",
           runtimeVer / 1000, (runtimeVer % 100) / 10,
           driverVer / 1000, (driverVer % 100) / 10);
    printf("Split RNG: shared splitmix64 (identical across every tool, given "
           "--seed) | Feature-sample hash: FNV-1a (this tool only)\n");

    /* ---- Shared stratified split ---- */
    std::vector<int> trainIdx(ds.n_instances), testIdx(ds.n_instances);
    int trainCount = 0, testCount = 0;
    stratified_split(ds.labels.data(), ds.n_instances, ds.n_classes,
                     args.trainFrac, args.seed,
                     trainIdx.data(), &trainCount,
                     testIdx.data(),  &testCount);
    trainIdx.resize(trainCount);
    testIdx.resize(testCount);
    printf("Train instances=%d  Test instances=%d "
           "(shared stratified split, seed=%llu)\n",
           trainCount, testCount, args.seed);

    const int n = trainCount;
    const int f = ds.n_attributes;
    const int c = ds.n_classes;
    const int t = args.trees;
    const int d = args.depth;

    /* ---- Build column-major feature matrix for training set ---- */
    std::vector<float> feat_train((size_t)f * n);
    std::vector<int>   cats_train(n);
    for (int i = 0; i < n; i++) {
        int rec = trainIdx[i];
        cats_train[i] = ds.labels[rec];
        for (int fi = 0; fi < f; fi++)
            feat_train[(size_t)fi * n + i] = ds.data[(size_t)rec * f + fi];
    }

    /* ---- H2D transfer timing ---- */
    float *d_feat_tmp;
    CUDA_CHECK(cudaMalloc(&d_feat_tmp, sizeof(float) * (size_t)f * n));
    auto h2dT0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(d_feat_tmp, feat_train.data(),
               sizeof(float) * (size_t)f * n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto h2dT1 = std::chrono::high_resolution_clock::now();
    double h2dMs = std::chrono::duration<double, std::milli>(h2dT1 - h2dT0).count();
    cudaFree(d_feat_tmp);

    /* ---- Train ---- */
    cudaEvent_t evBuild0, evBuild1;
    CUDA_CHECK(cudaEventCreate(&evBuild0));
    CUDA_CHECK(cudaEventCreate(&evBuild1));
    CUDA_CHECK(cudaEventRecord(evBuild0));

    TreesData td;
    bidmachrf_train(feat_train.data(), cats_train.data(),
                    n, f, c, t, ns, d, td);

    CUDA_CHECK(cudaEventRecord(evBuild1));
    CUDA_CHECK(cudaEventSynchronize(evBuild1));
    float buildMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&buildMs, evBuild0, evBuild1));
    CUDA_CHECK(cudaEventDestroy(evBuild0));
    CUDA_CHECK(cudaEventDestroy(evBuild1));

    /* ---- Evaluate train accuracy (CPU inference, as per paper) ---- */
    printf("[Train accuracy]  (%d instances, CPU inference)\n", n);
    fflush(stdout);
    int trainCorrect = 0;
    {
        auto tr_t0 = std::chrono::high_resolution_clock::now();
        int report = std::max(1, n / 10);
        for (int i = 0; i < n; i++) {
            std::vector<float> sample(f);
            for (int fi = 0; fi < f; fi++)
                sample[fi] = feat_train[(size_t)fi * n + i];
            int pred = classify_one(td, sample.data(), t, d, c);
            if (pred == cats_train[i]) trainCorrect++;
            bool is_last = (i + 1 == n);
            if ((i + 1) % report == 0 || is_last) {
                int pct = (int)(100LL * (i + 1) / n);
                double el = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - tr_t0).count();
                printf("  [Train] %7d/%d  %3d%%  elapsed %.1fs%s\n",
                       i + 1, n, pct, el, is_last ? "  DONE" : "");
                fflush(stdout);
            }
        }
    }
    float trainAcc = n > 0 ? 100.0f * trainCorrect / n : 0.0f;

    /* ---- Evaluate test accuracy ---- */
    printf("\n[Test accuracy]  (%d instances, CPU inference)\n", testCount);
    fflush(stdout);
    auto predT0 = std::chrono::high_resolution_clock::now();
    int testCorrect = 0;
    {
        int report = std::max(1, testCount / 10);
        for (int i = 0; i < testCount; i++) {
            int rec = testIdx[i];
            std::vector<float> sample(f);
            for (int fi = 0; fi < f; fi++)
                sample[fi] = ds.data[(size_t)rec * f + fi];
            int pred = classify_one(td, sample.data(), t, d, c);
            if (pred == ds.labels[rec]) testCorrect++;
            bool is_last = (i + 1 == testCount);
            if ((i + 1) % report == 0 || is_last) {
                int pct = (int)(100LL * (i + 1) / testCount);
                double el = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - predT0).count();
                printf("  [Test]  %7d/%d  %3d%%  elapsed %.1fs%s\n",
                       i + 1, testCount, pct, el, is_last ? "  DONE" : "");
                fflush(stdout);
            }
        }
    }
    auto predT1 = std::chrono::high_resolution_clock::now();
    double predMs = std::chrono::duration<double, std::milli>(predT1 - predT0).count();
    float testAcc = testCount > 0 ? 100.0f * testCorrect / testCount : 0.0f;

    /* ---- Tree shape metrics (BFS walk, not slot-count) ---- */
    long long totalNodes = 0, totalLeaves = 0, totalDepth = 0;
    int minNodes  = INT_MAX, maxNodes  = INT_MIN;
    int minLeaves = INT_MAX, maxLeaves = INT_MIN;
    for (int tree = 0; tree < t; tree++) {
        int nc, lc, md;
        count_tree_shape(td, tree, nc, lc, md);
        totalNodes  += nc;
        totalLeaves += lc;
        totalDepth  += md;
        if (nc < minNodes)  minNodes  = nc;
        if (nc > maxNodes)  maxNodes  = nc;
        if (lc < minLeaves) minLeaves = lc;
        if (lc > maxLeaves) maxLeaves = lc;
    }
    double avgNodes  = t > 0 ? (double)totalNodes  / t : 0.0;
    double avgLeaves = t > 0 ? (double)totalLeaves / t : 0.0;
    double avgDepth  = t > 0 ? (double)totalDepth  / t : 0.0;
    double avgSamplesPerLeaf = totalLeaves > 0
                             ? ((double)n * t) / totalLeaves : 0.0;
    double predThroughputKSps = predMs > 0.0
        ? (testCount / (predMs / 1000.0)) / 1000.0 : 0.0;

    /* ---- GPU memory snapshot ---- */
    size_t gpuFree = 0, gpuTotal = 0;
    cudaMemGetInfo(&gpuFree, &gpuTotal);

    /* Total GPU Train = H2D + GPU build (pack+sort+compress+impurity).
     * BIDMachRF inference is CPU-only; D2H is 0 for the training pipeline.
     * CPU/GPU speedup is computed externally by the benchmark script. */
    double totalGpuTrainMs = h2dMs + (double)buildMs;

    auto wallEnd = std::chrono::high_resolution_clock::now();
    double totalWallMs =
        std::chrono::duration<double, std::milli>(wallEnd - wallStart).count();

    /* ================================================================
     * FINAL REPORT  (7.1–7.6 structured format)
     * ================================================================ */
    printf("\n=== BIDMachRF Results ===\n");
    printf("Dataset: %s  Instances=%d  Features=%d  Classes=%d\n",
           args.data.c_str(), ds.n_instances, ds.n_attributes, ds.n_classes);
    printf("Config: trees=%d mtry=%d (%s) depth=%d seed=%llu trainFrac=%.2f\n",
           t, ns, args.mtrySpec.c_str(), d, args.seed, args.trainFrac);
    printf("Criterion: Gini index (paper-specified)\n");
    printf("Split: train=%d test=%d (shared stratified split, seed=%llu)\n",
           trainCount, testCount, args.seed);

    printf("\n================================================================\n");
    printf("7.1 Correctness and Reconstruction Validation\n");
    printf("================================================================\n");
    printf("Build/Run Status:      SUCCESS\n");
    printf("Train accuracy:        %.2f%%\n", trainAcc);
    printf("OOB accuracy:          N/A (BIDMachRF does not track OOB sets)\n");
    printf("Test accuracy:         %.2f%%\n", testAcc);
    printf("Degenerate-tree check: %s\n",
           (totalNodes > t) ? "PASS" : "FAIL (degenerate -- check training pipeline)");

    printf("\n================================================================\n");
    printf("7.2 Training Performance\n");
    printf("================================================================\n");
    printf("H2D:                   %.3f ms  (training data upload)\n", h2dMs);
    printf("GPU Build:             %.3f ms  (pack+sort+compress+impurity, all depths)\n",
           (double)buildMs);
    printf("D2H:                   N/A  (BIDMachRF inference is CPU-only)\n");
    printf("Total GPU Train:       %.3f ms  (H2D + GPU Build)\n", totalGpuTrainMs);
    printf("CPU Train / Speedup:   computed externally by the benchmark script\n");

    printf("\n================================================================\n");
    printf("7.3 Prediction Performance\n");
    printf("================================================================\n");
    printf("Inference Time:        %.3f ms  (%d test instances)\n",
           predMs, testCount);
    printf("Throughput:            %.2f KSps\n", predThroughputKSps);
    printf("Implementation notes:  CPU-only classification (paper's design);\n");
    printf("                       tree traversal via BFS node addressing\n");
    printf("                       (2*node+1 / 2*node+2 left/right children).\n");
    printf("                       No GPU prediction kernel -- speedup comparison\n");
    printf("                       is training-only, consistent with Section 6.6.\n");

    printf("\n================================================================\n");
    printf("7.4 Tree Structure Analysis\n");
    printf("================================================================\n");
    printf("Trees:                 %d\n", t);
    printf("Total Nodes:           %lld\n", totalNodes);
    printf("Avg Nodes/Tree:        %.1f  (min %d, max %d)\n",
           avgNodes, minNodes, maxNodes);
    printf("Total Leaves:          %lld\n", totalLeaves);
    printf("Avg Leaves/Tree:       %.1f  (min %d, max %d)\n",
           avgLeaves, minLeaves, maxLeaves);
    printf("Avg Depth:             %.1f\n", avgDepth);
    printf("Depth Cap:             %d\n", d);
    printf("Avg Samples/Leaf:      %.2f\n", avgSamplesPerLeaf);

    printf("\n================================================================\n");
    printf("7.5 How Tree Structure Affects GPU Behaviour\n");
    printf("================================================================\n");
    printf("Parallelism:           Sample-level (pack kernel: 1 thread per\n");
    printf("                       data-point x tree x feature-sample triple);\n");
    printf("                       Thrust radix sort across entire level pool.\n");
    printf("Construction:          BFS level-by-level with mini-batching;\n");
    printf("                       CPU aggregation of compressed blocks.\n");
    printf("Criterion:             Gini impurity via histogram accumulation\n");
    printf("                       (bin-quantised to %d bins per feature).\n", FV_BINS);
    printf("Memory:                Column-major feature matrix (feat[f*n+dp]);\n");
    printf("                       64-bit packed encoding (tree|node|fsamp|fidx|fv|cat).\n");
    printf("                       Mini-batching ensures GPU fit across large datasets.\n");

    printf("\n================================================================\n");
    printf("7.6 Memory Consumption and Resource Requirements\n");
    printf("================================================================\n");
    {
        double usedMB  = (double)(gpuTotal - gpuFree) / (1024.0 * 1024.0);
        double totalMB = (double)gpuTotal / (1024.0 * 1024.0);
        double utilPct = totalMB > 0.0 ? 100.0 * usedMB / totalMB : 0.0;
        double trainMB = (double)f * n * sizeof(float) / (1024.0 * 1024.0);
        int    max_nodes_val = (1 << (d + 1)) - 1;
        double forestMB = (double)t * max_nodes_val *
                          (sizeof(int)*3 + sizeof(float)) / (1024.0 * 1024.0);
        printf("Peak GPU Memory:       %.2f MB used / %.2f MB total\n",
               usedMB, totalMB);
        printf("Peak Memory Util.:     %.2f %%\n", utilPct);
        printf("Training Data (GPU):   %.2f MB  (%d features x %d instances)\n",
               trainMB, f, n);
        printf("Forest Memory (host):  %.2f MB  (%d trees x %d max nodes/tree)\n",
               forestMB, t, max_nodes_val);
        printf("Note: BIDMachRF does not maintain per-tree GPU forest arrays;\n");
        printf("      treesData lives in host memory after training.\n");
    }

    printf("\n----------------------------------------------------------------\n");
    printf("Total wall-clock time: %.3f ms  (load+split+transfer+build+predict)\n",
           totalWallMs);
    printf("----------------------------------------------------------------\n");

    /* Cleanup */
    delete[] td.split_feat;
    delete[] td.split_thresh;
    delete[] td.majority_cat;
    delete[] td.is_leaf;
    return 0;
}
