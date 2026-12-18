#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int argc, char ** argv) {
    const bool hybrid = argc > 1 && strcmp(argv[1], "hybrid") == 0;
    ggml_cpu_init();
    auto pp = ggml_threadpool_params_default(4);
    auto pool = ggml_threadpool_new(&pp);
    for (int n : {64, 128, 256, 512}) {
        for (int t : {1, 4, 5, 512, 2048}) {
            if (!hybrid && t == 5) { continue; }
            for (int b : {1, 8}) {
                auto ctx = ggml_init({1 << 20, nullptr, true});
                auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 1024, 2048, n);
                auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, b, t);
                auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, t);
                auto g = ggml_new_graph(ctx);
                ggml_build_forward_expand(g, ggml_mul_mat_id(ctx, w, x, ids));
                printf("PLAN %d %d %d %zu\n", n, t, b, ggml_graph_plan(g, 4, pool).work_size);
                ggml_free(ctx);
            }
        }
    }

    for (int n : {64, 256}) {
        for (int t : {1, 3, 4, 5, 8, 128, 512}) {
            if (!hybrid && (t == 3 || t == 5 || t == 8)) { continue; }
            for (int b : {1, 8}) {
                int k = 256, m = 128;
                auto ctx = ggml_init({96ull << 20, nullptr, false});
                auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, k, m, n);
                auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, b, t);
                auto storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 11, t);
                auto ids = ggml_view_2d(ctx, storage, 8, t, storage->nb[1], 4);
                auto y = ggml_mul_mat_id(ctx, w, x, ids);
                auto g = ggml_new_graph(ctx);
                ggml_build_forward_expand(g, y);
                auto plan = ggml_graph_plan(g, 4, pool);
                std::vector<uint8_t> mem(plan.work_size + 128, 0xad);
                plan.work_data = mem.data();
                std::vector<float> v(k * m);
                for (int a = 0; a < n; a++) {
                    for (int i = 0; i < k * m; i++) {
                        v[i] = float((i * 37 + a * 11) % 179 - 89) / 89;
                    }
                    ggml_quantize_chunk(GGML_TYPE_Q4_K, v.data(), (char *)w->data + a * w->nb[2], 0, m, k, nullptr);
                }
                for (int i = 0; i < k * b * t; i++) {
                    ((float *)x->data)[i] = float(i % 23 - 11) / 13;
                }
                for (int mode = 0; mode < 4; mode++) {
                    for (int i = 0; i < t; i++) {
                        for (int j = 0; j < 8; j++) {
                            int id = mode == 0   ? (i * 11 + j) % n
                                     : mode == 1 ? (j % 4 == 0 ? (i * 3 + j) % n : -1)
                                     : mode == 2 ? (i % 4 ? 0 : n - 1)
                                                 : -1;
                            ((int32_t *)storage->data)[i * 11 + j + 1] = id;
                        }
                    }
                    memset(y->data, 0xff, ggml_nbytes(y));
                    if (ggml_graph_compute(g, &plan) != GGML_STATUS_SUCCESS) {
                        abort();
                    }

                    uint64_t hash = 14695981039346656037ull;
                    for (size_t i = 0; i < ggml_nbytes(y); i++) {
                        hash = (hash ^ ((uint8_t *)y->data)[i]) * 1099511628211ull;
                    }
                    printf("HASH %d %d %d %d %llx\n", n, t, b, mode, (unsigned long long)hash);
                    if (mode < 2) {
                        const int reps = hybrid ? std::max(12, 2048 / t) : std::max(3, 512 / t);
                        const auto start = std::chrono::steady_clock::now();
                        for (int i = 0; i < reps; ++i) {
                            if (ggml_graph_compute(g, &plan) != GGML_STATUS_SUCCESS) {
                                abort();
                            }
                        }
                        const double us =
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                                .count() /
                            reps;
                        printf("TIME %d %d %d %d %.6f\n", n, t, b, mode, us);
                    }
                }
                for (size_t i = plan.work_size; i < mem.size(); i++) {
                    if (mem[i] != 0xad) {
                        abort();
                    }
                }
                ggml_free(ctx);
            }
        }
    }
    ggml_threadpool_free(pool);
}
