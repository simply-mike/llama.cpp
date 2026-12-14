#include <string>
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
extern "C" int mmid_trial;
using namespace std;
void check(bool ok) { if (!ok) abort(); }
int main(int argc,char **argv) {
    int nth = argc>1 ? atoi(argv[1]) : 4;
    bool focus = argc > 2;
    bool gate = focus && std::string(argv[2])=="gate";
    ggml_cpu_init();
    auto pp=ggml_threadpool_params_default(nth);
    auto pool=ggml_threadpool_new(&pp);
    mt19937 gen(37);
    uniform_real_distribution<float> randf(-1,1);
    vector<int32_t> fixed;
    ifstream f("fixed.txt");
    int id;
    while(f>>id) fixed.push_back(id);
    check(fixed.size()==32768);
    printf("threads,type,rows,batch,mask,round,base_us,trial_us\n");
    for(auto typ:{GGML_TYPE_Q4_K,GGML_TYPE_Q6_K}) for(int rows:{8,1}) {
        if(focus && rows!=(gate?1:8)) continue;
        int K=rows==8?1024:2048,N=rows==8?2048:1024;
        auto ctx=ggml_init({180ull<<20,nullptr,false});
        auto w=ggml_new_tensor_3d(ctx,typ,K,N,64);
        vector<float> src(K*N);
        for(auto &x:src) x=randf(gen);
        for(int i=0;i<64;i++){
            src[i]=randf(gen);
            check(ggml_quantize_chunk(typ,src.data(),(char*)w->data+i*w->nb[2],0,N,K,nullptr)==w->nb[2]);
        }
        for(int batch:{1,4,8}) {
            auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,K,rows,batch);
            auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,8,batch);
            auto y=ggml_mul_mat_id(ctx,w,x,ids);
            auto graph=ggml_new_graph(ctx);
            ggml_build_forward_expand(graph,y);
            auto plan=ggml_graph_plan(graph,nth,pool);
            vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            vector<uint8_t> expected(ggml_nbytes(y));
            for(int i=0;i<ggml_nelements(x);i++) ((float*)x->data)[i]=randf(gen);
            for(int active:{0,2,8,-1}) {
                if(focus && (batch!=4 || (active!=-1 && active!=8 && !(gate && active==0)))) continue;
                if(active==-1 && batch!=4) continue;
                if(rows==1 && batch==8) continue;
                int count=batch*8;
                vector<int32_t> masks;
                if(active==-1) masks=fixed;
                else for(int a=0;a<128;a++) for(int t=0;t<batch;t++)
                    for(int e=0;e<8;e++) masks.push_back((e+t+a)%8<active?(e+7*t+13*a)%64:-1);
                int nm=masks.size()/count;
                auto compute=[&](int i){
                    memcpy(ids->data,masks.data()+(i%nm)*count,count*sizeof(int32_t));
                    check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
                };
                for(int i=0;i<nm;i+=focus?1:(active==-1?17:11)){
                    for(int v:{0,1}){
                        mmid_trial=v;
                        memset(work.data(),v?0x55:0xaa,work.size());
                        memset(y->data,0xff,expected.size());
                        compute(i);
                        if(!v) memcpy(expected.data(),y->data,expected.size());
                        else check(!memcmp(expected.data(),y->data,expected.size()));
                        for(int j=0;j<count;j++) if(((int*)ids->data)[j]<0)
                            for(int z=0;z<N;z++) check(((float*)y->data)[j*N+z]==0);
                    }
                }
                int reps=active==0?128:max(4,96/(batch*(active<0?2:active)));
                if(focus && active!=0) reps=active==-1?64:12;
                for(int r=-2;r<(focus?16:12);r++){
                    double us[2]={};
                    for(int v:{0,1,1,0}){
                        mmid_trial=v^(r&1);
                        auto start=chrono::steady_clock::now();
                        for(int k=0;k<reps;k++) compute((r+2)*reps+k);
                        us[mmid_trial]+=chrono::duration<double,micro>(chrono::steady_clock::now()-start).count()/(2*reps);
                    }
                    if(r>=0)printf("%d,%s,%d,%d,%d,%d,%.5f,%.5f\n",nth,ggml_type_name(typ),rows,batch,active,r,us[0],us[1]);
                }
                fflush(stdout);
            }
        }
        ggml_free(ctx);
    }
    ggml_threadpool_free(pool);
}
