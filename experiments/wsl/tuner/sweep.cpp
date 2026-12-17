#include "llama.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const int unit = std::atoi(argv[2]);
    if (unit <= 0 || unit > 1048576) return 1;
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    llama_model_tensor_buft_override overrides[]={{R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)",ggml_backend_cpu_buffer_type()},{}};
    mp.tensor_buft_overrides=overrides;
    mp.n_gpu_layers=99;
    mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;
    auto model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 2;
    const auto *vocab=llama_model_get_vocab(model);
    struct setting {int size; float share;};
    std::vector<setting> settings={{1,0},{3,.95f},{1,.5f},{3,0},{1,.95f},{3,.5f}};
    for (float s:{.8f,0.f,.95f,1.f/3,.5f,.98f,2.f/3,.9f}) settings.push_back({2,s});
    const std::string texts[]={
        "In a small port on the northern coast the fishermen recorded every storm in a shared notebook. One evening they noticed that the tide had started to turn earlier each week. They asked a visiting astronomer to check the dates against the phases of the moon and the direction of the wind. She studied the notes for several days and then drew a chart for the town council.",
        "def merge_sorted(a, b):\n    i = j = 0\n    result = []\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            result.append(a[i])\n            i += 1\n        else:\n            result.append(b[j])\n            j += 1\n    return result + a[i:] + b[j:]\n"};
    printf("round,size,share,step,token,ms,hash\n");
    for(int round=-1;round<2;round++){
        if(round==1) std::reverse(settings.begin(),settings.end());
        for(auto cfg:settings){
            if(round==-1 && (cfg.share!=0 || cfg.size!=1)) continue;
            const int workload=round<0 ? 0 : cfg.size==2;
            if(round<0) setenv("LLAMA_MOE_CACHE_TRACE","story.mct",1);
            else unsetenv("LLAMA_MOE_CACHE_TRACE");
            auto cp=llama_context_default_params();
            cp.n_ctx=512; cp.n_threads=cp.n_threads_batch=4;
            cp.moe_cache_size=size_t(unit*cfg.size)<<20;
            cp.moe_cache_cpu_share=cfg.share;
            auto ctx=llama_init_from_model(model,cp);
            if(!ctx) return 3;
            for(int w=workload; w<=(round<0?1:workload);w++){
                if(round<0 && w==1){
                    llama_free(ctx);
                    setenv("LLAMA_MOE_CACHE_TRACE","code.mct",1);
                    ctx=llama_init_from_model(model,cp);
                    if(!ctx) return 3;
                }
                llama_token ids[256];
                int n=llama_tokenize(vocab,texts[w].data(),texts[w].size(),ids,256,true,false);
                if(n<48) return 4;
                auto * batch=llama_batch_ext_init(ctx);
                if(!batch) return 5;
                for(int step=0;step<48;step++){
                    llama_batch_ext_clear(batch);
                    const llama_pos pos=step;
                    const int idx=llama_batch_ext_add_token(batch,0,ids[step]);
                    if(idx<0 || !llama_batch_ext_set_pos(batch,idx,&pos) || !llama_batch_ext_set_output_logits(batch,idx,true)) return 5;
                    auto start=std::chrono::steady_clock::now();
                    if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)) return 5;
                    llama_synchronize(ctx);
                    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                    auto data=(const unsigned char*)llama_get_logits(ctx);
                    unsigned long long hash=14695981039346656037ull;
                    for(size_t j=0;j<4ull*llama_vocab_n_tokens(vocab);j++) hash=(hash^data[j])*1099511628211ull;
                    printf("%d,%d,%.9g,%d,%d,%.6f,%llx\n",round,unit*cfg.size,cfg.share,step,ids[step],ms,hash);
                }
                llama_batch_ext_free(batch);
                fflush(stdout);
            }
            llama_free(ctx);
        }
    }
    llama_model_free(model); llama_backend_free();
}
