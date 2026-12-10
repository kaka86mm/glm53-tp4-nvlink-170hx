#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void fill_pat(uint32_t *p, size_t n, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}
__global__ void check_pat(const uint32_t *p, size_t n, uint32_t seed, unsigned long long *err) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && p[i] != ((uint32_t)(i * 2654435761u) ^ seed)) atomicAdd(err, 1ULL);
}
__global__ void p2p_atomic_inc(unsigned long long *remote_counter, int n_ops) {
    for (int i = 0; i < n_ops; i++) atomicAdd_system(remote_counter, 1ULL);
}

int main() {
    int d0 = 2, d1 = 3;
    CHECK(cudaSetDevice(d0)); CHECK(cudaDeviceEnablePeerAccess(d1, 0));
    CHECK(cudaSetDevice(d1)); CHECK(cudaDeviceEnablePeerAccess(d0, 0));

    // 1. P2P atomic test (GPU2 atomically incrementing GPU3 memory)
    unsigned long long *cnt = nullptr;
    CHECK(cudaSetDevice(d1));
    CHECK(cudaMalloc(&cnt, sizeof(*cnt)));
    CHECK(cudaMemset(cnt, 0, sizeof(*cnt)));
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaSetDevice(d0));
    p2p_atomic_inc<<<64, 256>>>(cnt, 100);
    CHECK(cudaDeviceSynchronize());

    unsigned long long h_cnt = 0;
    CHECK(cudaSetDevice(d1));
    CHECK(cudaMemcpy(&h_cnt, cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost));
    printf("P2P atomicAdd_system GPU2->GPU3: got=%llu expected=%llu %s\n",
           h_cnt, 64ULL*256*100, h_cnt == 64ULL*256*100 ? "PASS" : "FAIL");
    if (h_cnt != 64ULL*256*100) return 2;

    // 2. Sustained ~8s bidirectional stress (~1.5 TB total over NVLink!)
    const size_t bytes = 512ULL * 1024 * 1024; // 512 MiB
    const size_t n32 = bytes / 4;
    uint32_t *a0, *b0, *a1, *b1;
    unsigned long long *e0, *e1;
    cudaStream_t s0, s1;
    CHECK(cudaSetDevice(d0));
    CHECK(cudaMalloc(&a0, bytes)); CHECK(cudaMalloc(&b0, bytes)); CHECK(cudaMalloc(&e0, 8));
    CHECK(cudaStreamCreate(&s0));
    CHECK(cudaSetDevice(d1));
    CHECK(cudaMalloc(&a1, bytes)); CHECK(cudaMalloc(&b1, bytes)); CHECK(cudaMalloc(&e1, 8));
    CHECK(cudaStreamCreate(&s1));

    auto t0 = std::chrono::steady_clock::now();
    int rounds = 0;
    unsigned long long total_errs = 0;
    for (int r = 0; r < 40; r++) {
        uint32_t seed0 = 0x11110000u + r;
        uint32_t seed1 = 0x22220000u + r;
        CHECK(cudaSetDevice(d0)); fill_pat<<<(n32+255)/256, 256, 0, s0>>>(a0, n32, seed0);
        CHECK(cudaSetDevice(d1)); fill_pat<<<(n32+255)/256, 256, 0, s1>>>(a1, n32, seed1);
        CHECK(cudaSetDevice(d0)); CHECK(cudaStreamSynchronize(s0));
        CHECK(cudaSetDevice(d1)); CHECK(cudaStreamSynchronize(s1));

        for (int k = 0; k < 20; k++) {
            CHECK(cudaSetDevice(d0)); CHECK(cudaMemcpyPeerAsync(b1, d1, a0, d0, bytes, s0));
            CHECK(cudaSetDevice(d1)); CHECK(cudaMemcpyPeerAsync(b0, d0, a1, d1, bytes, s1));
        }
        CHECK(cudaSetDevice(d0)); CHECK(cudaStreamSynchronize(s0));
        CHECK(cudaSetDevice(d1)); CHECK(cudaStreamSynchronize(s1));

        CHECK(cudaSetDevice(d1)); CHECK(cudaMemset(e1, 0, 8));
        check_pat<<<(n32+255)/256, 256>>>(b1, n32, seed0, e1);
        unsigned long long he1 = 0, he0 = 0;
        CHECK(cudaMemcpy(&he1, e1, 8, cudaMemcpyDeviceToHost));
        CHECK(cudaSetDevice(d0)); CHECK(cudaMemset(e0, 0, 8));
        check_pat<<<(n32+255)/256, 256>>>(b0, n32, seed1, e0);
        CHECK(cudaMemcpy(&he0, e0, 8, cudaMemcpyDeviceToHost));
        total_errs += he0 + he1;
        rounds++;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double total_gb = (double)rounds * 20 * 2 * bytes / 1e9;
    printf("Sustained stress: %d rounds (%.1f GB moved in %.2f s, eff %.1f GB/s incl fill+verify), total_errs=%llu\n",
           rounds, total_gb, sec, total_gb / sec, total_errs);
    return total_errs ? 3 : 0;
}
