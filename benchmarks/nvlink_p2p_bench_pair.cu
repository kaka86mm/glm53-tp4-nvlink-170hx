#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void fill_pattern(uint32_t *buf, size_t n, uint32_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] = (uint32_t)(idx * 2654435761u) ^ seed;
}

__global__ void verify_pattern(const uint32_t *buf, size_t n, uint32_t seed, unsigned long long *err_cnt) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint32_t exp = (uint32_t)(idx * 2654435761u) ^ seed;
        if (buf[idx] != exp) atomicAdd(err_cnt, 1ULL);
    }
}

__global__ void p2p_direct_copy(uint4 *dst_remote, const uint4 *src_local, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst_remote[i] = src_local[i];
    }
}

int main(int argc, char **argv) {
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    printf("CUDA devices: %d\n", ndev);
    printf("CanAccessPeer matrix:\n    ");
    for (int j = 0; j < ndev; j++) printf(" G%d", j);
    printf("\n");
    for (int i = 0; i < ndev; i++) {
        printf("G%d: ", i);
        for (int j = 0; j < ndev; j++) {
            if (i == j) { printf("  -"); continue; }
            int can = 0;
            CHECK(cudaDeviceCanAccessPeer(&can, i, j));
            printf("  %d", can);
        }
        printf("\n");
    }

    int d0 = (argc > 2) ? atoi(argv[1]) : 2; int d1 = (argc > 2) ? atoi(argv[2]) : 3;
    int can23 = 0, can32 = 0;
    CHECK(cudaDeviceCanAccessPeer(&can23, d0, d1));
    CHECK(cudaDeviceCanAccessPeer(&can32, d1, d0));
    if (!can23 || !can32) {
        printf("ERROR: P2P not available between GPU %d and GPU %d!\n", d0, d1);
        return 2;
    }

    CHECK(cudaSetDevice(d0));
    CHECK(cudaDeviceEnablePeerAccess(d1, 0));
    CHECK(cudaSetDevice(d1));
    CHECK(cudaDeviceEnablePeerAccess(d0, 0));

    const size_t bytes = 256ULL * 1024 * 1024; // 256 MiB
    const size_t n_u32 = bytes / sizeof(uint32_t);
    const int iters = 60;

    uint32_t *a0 = nullptr, *b0 = nullptr, *a1 = nullptr, *b1 = nullptr;
    unsigned long long *err0 = nullptr, *err1 = nullptr;
    cudaStream_t s0, s1;
    cudaEvent_t ev0_s, ev0_e, ev1_s, ev1_e;

    CHECK(cudaSetDevice(d0));
    CHECK(cudaMalloc(&a0, bytes));
    CHECK(cudaMalloc(&b0, bytes));
    CHECK(cudaMalloc(&err0, sizeof(*err0)));
    CHECK(cudaStreamCreate(&s0));
    CHECK(cudaEventCreate(&ev0_s));
    CHECK(cudaEventCreate(&ev0_e));

    CHECK(cudaSetDevice(d1));
    CHECK(cudaMalloc(&a1, bytes));
    CHECK(cudaMalloc(&b1, bytes));
    CHECK(cudaMalloc(&err1, sizeof(*err1)));
    CHECK(cudaStreamCreate(&s1));
    CHECK(cudaEventCreate(&ev1_s));
    CHECK(cudaEventCreate(&ev1_e));

    // Fill distinct patterns
    CHECK(cudaSetDevice(d0));
    fill_pattern<<<(n_u32+255)/256, 256, 0, s0>>>(a0, n_u32, 0xA5A55A5Au);
    CHECK(cudaMemsetAsync(b0, 0, bytes, s0));
    CHECK(cudaStreamSynchronize(s0));

    CHECK(cudaSetDevice(d1));
    fill_pattern<<<(n_u32+255)/256, 256, 0, s1>>>(a1, n_u32, 0x3C3CC3C3u);
    CHECK(cudaMemsetAsync(b1, 0, bytes, s1));
    CHECK(cudaStreamSynchronize(s1));

    // 1. Unidirectional GPU2 -> GPU3 (cudaMemcpyPeerAsync)
    CHECK(cudaSetDevice(d0));
    CHECK(cudaMemcpyPeerAsync(b1, d1, a0, d0, bytes, s0)); // warmup
    CHECK(cudaStreamSynchronize(s0));
    CHECK(cudaEventRecord(ev0_s, s0));
    for (int i = 0; i < iters; i++)
        CHECK(cudaMemcpyPeerAsync(b1, d1, a0, d0, bytes, s0));
    CHECK(cudaEventRecord(ev0_e, s0));
    CHECK(cudaEventSynchronize(ev0_e));
    float ms23 = 0;
    CHECK(cudaEventElapsedTime(&ms23, ev0_s, ev0_e));

    // Verify GPU2 -> GPU3 byte-for-byte
    CHECK(cudaSetDevice(d1));
    CHECK(cudaMemset(err1, 0, sizeof(*err1)));
    verify_pattern<<<(n_u32+255)/256, 256>>>(b1, n_u32, 0xA5A55A5Au, err1);
    unsigned long long h_err1 = 999;
    CHECK(cudaMemcpy(&h_err1, err1, sizeof(h_err1), cudaMemcpyDeviceToHost));
    printf("Unidir GPU2->GPU3 (cudaMemcpyPeer): %.2f GB/s (%.2f ms for %d x 256 MiB), verify errors=%llu\n",
           (double)bytes * iters / (ms23 * 1e6), ms23, iters, h_err1);

    // 2. Unidirectional GPU3 -> GPU2
    CHECK(cudaSetDevice(d1));
    CHECK(cudaMemcpyPeerAsync(b0, d0, a1, d1, bytes, s1)); // warmup
    CHECK(cudaStreamSynchronize(s1));
    CHECK(cudaEventRecord(ev1_s, s1));
    for (int i = 0; i < iters; i++)
        CHECK(cudaMemcpyPeerAsync(b0, d0, a1, d1, bytes, s1));
    CHECK(cudaEventRecord(ev1_e, s1));
    CHECK(cudaEventSynchronize(ev1_e));
    float ms32 = 0;
    CHECK(cudaEventElapsedTime(&ms32, ev1_s, ev1_e));

    CHECK(cudaSetDevice(d0));
    CHECK(cudaMemset(err0, 0, sizeof(*err0)));
    verify_pattern<<<(n_u32+255)/256, 256>>>(b0, n_u32, 0x3C3CC3C3u, err0);
    unsigned long long h_err0 = 999;
    CHECK(cudaMemcpy(&h_err0, err0, sizeof(h_err0), cudaMemcpyDeviceToHost));
    printf("Unidir GPU3->GPU2 (cudaMemcpyPeer): %.2f GB/s (%.2f ms for %d x 256 MiB), verify errors=%llu\n",
           (double)bytes * iters / (ms32 * 1e6), ms32, iters, h_err0);

    // 3. Bidirectional simultaneous GPU2 <-> GPU3
    CHECK(cudaSetDevice(d0)); CHECK(cudaMemset(b0, 0, bytes));
    CHECK(cudaSetDevice(d1)); CHECK(cudaMemset(b1, 0, bytes));
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaSetDevice(d0)); CHECK(cudaEventRecord(ev0_s, s0));
    CHECK(cudaSetDevice(d1)); CHECK(cudaEventRecord(ev1_s, s1));
    for (int i = 0; i < iters; i++) {
        CHECK(cudaMemcpyPeerAsync(b1, d1, a0, d0, bytes, s0));
        CHECK(cudaMemcpyPeerAsync(b0, d0, a1, d1, bytes, s1));
    }
    CHECK(cudaSetDevice(d0)); CHECK(cudaEventRecord(ev0_e, s0));
    CHECK(cudaSetDevice(d1)); CHECK(cudaEventRecord(ev1_e, s1));
    CHECK(cudaEventSynchronize(ev0_e));
    CHECK(cudaEventSynchronize(ev1_e));
    float msb0 = 0, msb1 = 0;
    CHECK(cudaEventElapsedTime(&msb0, ev0_s, ev0_e));
    CHECK(cudaEventElapsedTime(&msb1, ev1_s, ev1_e));
    float msb = msb0 > msb1 ? msb0 : msb1;

    CHECK(cudaSetDevice(d1)); CHECK(cudaMemset(err1, 0, sizeof(*err1)));
    verify_pattern<<<(n_u32+255)/256, 256>>>(b1, n_u32, 0xA5A55A5Au, err1);
    CHECK(cudaMemcpy(&h_err1, err1, sizeof(h_err1), cudaMemcpyDeviceToHost));
    CHECK(cudaSetDevice(d0)); CHECK(cudaMemset(err0, 0, sizeof(*err0)));
    verify_pattern<<<(n_u32+255)/256, 256>>>(b0, n_u32, 0x3C3CC3C3u, err0);
    CHECK(cudaMemcpy(&h_err0, err0, sizeof(h_err0), cudaMemcpyDeviceToHost));
    printf("Bidir  GPU2<->GPU3 (cudaMemcpyPeer): %.2f GB/s agg (2->3 %.2f ms, 3->2 %.2f ms), verify errors=%llu/%llu\n",
           2.0 * (double)bytes * iters / (msb * 1e6), msb0, msb1, h_err1, h_err0);

    // 4. Direct SM kernel P2P write GPU2 -> GPU3 (UVA / load-store over NVLink)
    CHECK(cudaSetDevice(d1)); CHECK(cudaMemset(b1, 0, bytes)); CHECK(cudaDeviceSynchronize());
    CHECK(cudaSetDevice(d0));
    CHECK(cudaEventRecord(ev0_s, s0));
    for (int i = 0; i < 20; i++)
        p2p_direct_copy<<<512, 256, 0, s0>>>((uint4*)b1, (const uint4*)a0, bytes / sizeof(uint4));
    CHECK(cudaEventRecord(ev0_e, s0));
    CHECK(cudaEventSynchronize(ev0_e));
    float msk = 0;
    CHECK(cudaEventElapsedTime(&msk, ev0_s, ev0_e));
    CHECK(cudaSetDevice(d1)); CHECK(cudaMemset(err1, 0, sizeof(*err1)));
    verify_pattern<<<(n_u32+255)/256, 256>>>(b1, n_u32, 0xA5A55A5Au, err1);
    CHECK(cudaMemcpy(&h_err1, err1, sizeof(h_err1), cudaMemcpyDeviceToHost));
    printf("Direct SM P2P write GPU2->GPU3:     %.2f GB/s (%.2f ms for 20 x 256 MiB), verify errors=%llu\n",
           (double)bytes * 20 / (msk * 1e6), msk, h_err1);

    return (h_err0 || h_err1) ? 3 : 0;
}
