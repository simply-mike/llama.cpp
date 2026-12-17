// Fixed-input decode. Reload the model only when expert placement changes.
#include "llama.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

constexpr int max_streams = 8;
constexpr int max_steps = 128;
constexpr size_t mib = 1 << 20;
constexpr size_t reserve = 1536;

struct setting {
    int cache;
    int share;
    bool graph;
    int streams = 4;
};

static size_t available(ggml_backend_dev_t dev) {
    size_t free_bytes, total;
    ggml_backend_dev_memory(dev, &free_bytes, &total);
    return free_bytes / mib;
}

static bool measure(llama_model * model, const llama_token tokens[][max_steps], setting cfg, bool matrix, const char * dump) {
    const int streams = cfg.streams;
    const int steps = matrix ? max_steps : 64;
    const int warm = matrix ? 64 : 24;
    setenv("LLAMA_MOE_CACHE_IN_GRAPH", cfg.graph ? "1" : "0", 1);
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_seq_max = streams;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.moe_cache_size = cfg.cache * mib;
    cp.moe_cache_cpu_share = cfg.share / 100.0f;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return false;
    }
    std::ofstream logits;
    if (dump) {
        logits.open(std::string(dump) + "/" + std::to_string(streams) + "-" + std::to_string(cfg.share), std::ios::binary);
        const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        logits.write((const char *) &vocab, sizeof(vocab));
    }
    auto * batch = llama_batch_ext_init(ctx);
    bool ok = batch != nullptr;
    std::vector<double> times;
    uint64_t hash = 14695981039346656037ull;
    for (llama_pos pos = 0; ok && pos < steps; ++pos) {
        llama_batch_ext_clear(batch);
        for (int seq = 0; seq < streams; ++seq) {
            const int idx = llama_batch_ext_add_token(batch, seq, tokens[seq][pos]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                    !llama_batch_ext_set_output_logits(batch, idx, true)) {
                ok = false;
                break;
            }
        }
        const auto start = std::chrono::steady_clock::now();
        if (!ok || llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            ok = false;
            break;
        }
        llama_synchronize(ctx);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (pos >= warm) {
            times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        }
        if (dump || pos == steps - 1) {
            const size_t bytes = sizeof(float) * llama_vocab_n_tokens(llama_model_get_vocab(model));
            for (int seq = 0; seq < streams; ++seq) {
                const auto * data = (const unsigned char *) llama_get_logits_ith(ctx, seq);
                if (!data) {
                    ok = false;
                    break;
                }
                if (dump) {
                    const int32_t target = pos + 1 < steps ? tokens[seq][pos + 1] : -1;
                    logits.write((const char *) &tokens[seq][pos], sizeof(int32_t));
                    logits.write((const char *) &target, sizeof(target));
                    logits.write((const char *) data, bytes);
                    if (pos != steps - 1) {
                        continue;
                    }
                }
                for (size_t j = 0; j < bytes; ++j) {
                    hash = (hash ^ data[j]) * 1099511628211ull;
                }
            }
        }
    }
    if (dump) {
        logits.close();
        ok = ok && logits.good();
    }
    if (batch) {
        llama_batch_ext_free(batch);
    }
    llama_free(ctx); // flush the cache counters before the result marker
    if (ok) {
        fprintf(stderr, "\nPLACEMENT_TIMES %llx", (unsigned long long) hash);
        for (double ms : times) {
            fprintf(stderr, " %.6f", ms);
        }
        fprintf(stderr, "\n");
    }
    return ok;
}

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 6) {
        return 1;
    }
    const int layers = atoi(argv[2]);
    const bool quick = std::string(argv[3]) == "quick";
    const bool matrix = std::string(argv[3]) == "matrix";
    const char * dump = argc == 6 ? argv[5] : nullptr;
    const bool alternate = argc >= 5 && std::string(argv[4]) == "alternate";
    if (layers < 1 || layers > 48) {
        return 1;
    }
    unsetenv("LLAMA_MOE_CACHE_TRACE");
    setenv("LLAMA_MOE_CACHE_DIAG", "1", 1);
    ggml_backend_load_all();
    auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (!dev) {
        return 2;
    }
    fprintf(stderr, "PLACEMENT_DEVICE %s\n", ggml_backend_dev_name(dev));
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    for (int i = 0; i < layers; ++i) {
        patterns.push_back("blk\\." + std::to_string(i) + R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)");
    }
    for (const auto & pattern : patterns) {
        overrides.push_back({pattern.c_str(), ggml_backend_cpu_buffer_type()});
    }
    overrides.push_back({});
    auto mp = llama_model_default_params();
    mp.tensor_buft_overrides = overrides.data();
    mp.n_gpu_layers = 99;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_layer(model) < layers) {
        return 3;
    }
    const int streams = matrix ? max_streams : 4;
    const int steps = matrix ? max_steps : 64;
    const char * prompts[max_streams] = {
        "The ship entered the harbor before sunrise. On the pier a sailor unfolded a map and marked the location of the lighthouse. ",
        "def merge(a, b):\n    while a and b:\n        yield a.pop() if a[-1] > b[-1] else b.pop()\n",
        "To make a loaf of bread, combine flour and water in a bowl. Let the dough rest before adding salt and yeast. ",
        "A charged particle moving in a magnetic field experiences a force perpendicular to its velocity. Consider a laboratory experiment. ",
        "A network packet arrives at the edge router. The router checks its destination address and chooses the longest matching prefix. ",
        "In the early spring the valley is covered in wild flowers. Snow is still visible on the northern slopes of the mountains. ",
        "SELECT customer_id, COUNT(*) AS orders FROM sales WHERE price > 0 GROUP BY customer_id ORDER BY orders DESC; ",
        "The first movement opens with a quiet theme for the strings. Two measures later the woodwinds repeat the melody in a different key. ",
    };
    const char * extra[max_streams] = {
        "The archive contains travel notes from expeditions to distant islands. Each envelope bears the date of arrival and the name of its author. ",
        "A balanced tree keeps the longest path from the root to a leaf close to the shortest path, so lookup remains efficient. ",
        "When measuring the distance to a nearby star, astronomers compare its apparent position six months apart against the background sky. ",
        "Before the concert the pianist asked the technician to check the pedal and tune the upper register of the instrument. ",
        "The first prototype used a small motor to lift the arm, while a second motor adjusted the position of the sensor. ",
        "Water moves from the roots into the leaves through a system of vessels. Evaporation at the leaf surface helps sustain this flow. ",
        "A compiler can eliminate a redundant load when it proves that no intervening instruction modifies the same memory location. ",
        "At the end of the market day the merchant counted the coins and recorded each sale in a small leather notebook. ",
    };
    llama_token tokens[max_streams][max_steps];
    for (int seq = 0; seq < streams; ++seq) {
        std::string text;
        for (int i = 0; i < (matrix ? 12 : 6); ++i) {
            text += alternate ? extra[(seq + i) % max_streams] : prompts[seq];
        }
        llama_token ids[1024];
        if (llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(), ids, 1024, true, false) < steps) {
            return 4;
        }
        std::copy_n(ids, steps, tokens[seq]);
    }
    const size_t free_mib = available(dev);
    fprintf(stderr, "PLACEMENT_FREE %zu\n", free_mib);
    std::set<int> sizes = {512};
    if (!matrix && !quick && free_mib > reserve) {
        const int cap = (int) std::min<size_t>(8192, (free_mib - reserve) / 512 * 512);
        if (cap >= 512) {
            sizes.insert(cap);
        }
        if (cap > 4096) {
            sizes.insert(4096);
        }
    }
    std::vector<setting> plan;
    if (matrix) {
        int batch, share, cache;
        while (std::cin >> batch >> share >> cache) {
            if (batch < 1 || batch > max_streams || share < 0 || share > 100 || cache < 64 || cache > 8192) {
                return 1;
            }
            plan.push_back({cache, share, true, batch});
        }
        sizes.clear();
    }
    for (int size : sizes) {
        for (int share : {0, 50, 90}) {
            if (quick && share != 50) {
                continue;
            }
            const bool first = (plan.size() / 2) % 2 == 0;
            plan.push_back({size, share, first});
            plan.push_back({size, share, !first});
        }
    }
    for (int round = 0; round < (matrix ? 1 : 2); ++round) {
        for (const auto & cfg : plan) {
            const size_t room = available(dev);
            fprintf(stderr, "\nPLACEMENT_BEGIN %d %d %d %d %zu\n", round, cfg.cache, cfg.share, cfg.graph, room);
            if (matrix) {
                fprintf(stderr, "MATRIX_BATCH %d\n", cfg.streams);
            }
            if (room < cfg.cache + reserve) {
                fprintf(stderr, "PLACEMENT_END skip\n");
                continue;
            }
            const bool ok = measure(model, tokens, cfg, matrix, dump);
            fprintf(stderr, "\nPLACEMENT_END %s\n", ok ? "ok" : "error");
            if (!ok) {
                return 5;
            }
        }
        std::reverse(plan.begin(), plan.end());
    }
    llama_model_free(model);
    llama_backend_free();
}
