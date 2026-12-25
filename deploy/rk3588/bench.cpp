#include <rknn_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int W=160, H=90, HW=W*H;
#ifdef OCC_E3_PLAIN
constexpr int GridX=100, GridY=100, DepthBins=100;
#else
constexpr int GridX=64, GridY=80, DepthBins=64;
#endif
constexpr int Voxels=32*GridX*GridY;
using Clock=std::chrono::steady_clock;

template<class T>
void read(const std::string& path,T* data,size_t count) {
    if(!std::ifstream(path,std::ios::binary).read(reinterpret_cast<char*>(data),count*sizeof(T)))
        throw std::runtime_error(path);
}

template<class T>
void write(const std::string& path,const T* data,size_t count) {
    if(!std::ofstream(path,std::ios::binary).write(reinterpret_cast<const char*>(data),count*sizeof(T)))
        throw std::runtime_error(path);
}

void check(int status,const char* stage) {
    if(status)throw std::runtime_error(std::string(stage)+" "+std::to_string(status));
}

struct Model {
    rknn_context ctx{};
    std::vector<rknn_output> outputs;
    std::vector<std::vector<float>> nhwc;
    Model(const char* path,int core,int count,bool profile):outputs(count) {
        check(rknn_init(&ctx,const_cast<char*>(path),0,profile?RKNN_FLAG_COLLECT_PERF_MASK:0,nullptr),path);
        check(rknn_set_core_mask(ctx,(rknn_core_mask)core),"set core");
    }
    ~Model(){rknn_destroy(ctx);}
    struct Input { const float* data; int channels, height, width; };
    void run(std::initializer_list<Input> tensors) {
        std::vector<rknn_input> inputs;
        nhwc.resize(tensors.size());
        for(auto [address,channels,height,width]:tensors){
            rknn_input i{};
            i.index=inputs.size();
            int plane=height*width, elements=channels*plane;
            auto& buffer=nhwc[i.index];
            buffer.resize(elements);
            #pragma omp parallel for
            for(int px=0;px<plane;px++)
                for(int c=0;c<channels;c++)buffer[px*channels+c]=address[c*plane+px];
            i.buf=buffer.data();
            i.size=elements*sizeof(float);
            i.type=RKNN_TENSOR_FLOAT32;
            i.fmt=RKNN_TENSOR_NHWC;
            inputs.push_back(i);
        }
        check(rknn_inputs_set(ctx,inputs.size(),inputs.data()),"inputs");
        check(rknn_run(ctx,nullptr),"run");
        for(unsigned i=0;i<outputs.size();i++){
            outputs[i]={};
            outputs[i].want_float=1;
            outputs[i].index=i;
        }
        check(rknn_outputs_get(ctx,outputs.size(),outputs.data(),nullptr),"outputs");
    }
    float* data(int index,int size) {
        if(outputs[index].size!=size*sizeof(float))throw std::runtime_error("output size");
        return static_cast<float*>(outputs[index].buf);
    }
    void release(){check(rknn_outputs_release(ctx,outputs.size(),outputs.data()),"release");}
    void profile(const char* path) {
        rknn_perf_detail detail{};
        check(rknn_query(ctx,RKNN_QUERY_PERF_DETAIL,&detail,sizeof detail),"profile");
        write(path,detail.perf_data,detail.data_len);
    }
};

// 每眼每像素按组归一化，沿水平轴计算 32 个候选的相关体。
void correlate(const float* matching,float* norm,float* corr) {
    #pragma omp parallel for
    for(int group=0;group<8;group++){
        const float* src=matching+group*8*HW;
        float* dst=norm+group*8*HW;
        for(int i=0;i<HW;i++){
            float sum=0;
            for(int c=0;c<8;c++)sum+=src[c*HW+i]*src[c*HW+i];
            float inv=1/std::max(1e-12f,std::sqrt(sum));
            for(int c=0;c<8;c++)dst[c*HW+i]=src[c*HW+i]*inv;
        }
    }
    #pragma omp parallel for
    for(int channel=0;channel<128;channel++){
        int group=channel/32, d=channel%32;
        const float* left=norm+group*8*HW;
        const float* right=left+32*HW;
        float* score=corr+channel*HW;
        for(int y=0;y<H;y++){
            std::fill_n(score+y*W,d,0.f);
            #pragma omp simd
            for(int x=d;x<W;x++){
                int i=y*W+x;
                float sum=0;
                for(int c=0;c<8;c++)sum+=left[c*HW+i]*right[c*HW+i-d];
                score[i]=sum;
            }
        }
    }
}

struct Projection {
    std::vector<int> offsets=std::vector<int>(Voxels+1);
    std::vector<int> sources;
    std::vector<float> probability=std::vector<float>(DepthBins*HW);
    std::vector<float> farther;
    std::vector<float> pixel_context=std::vector<float>(16*HW);
    std::vector<float> lift=std::vector<float>(16*Voxels);
    std::vector<float> geometry;
    std::vector<float> metrics=std::vector<float>(2*HW);
    explicit Projection(bool use_geometry):farther(use_geometry?DepthBins*HW:0),geometry(use_geometry?2*Voxels:0){
        std::ifstream f("projection.bin",std::ios::binary);
        f.read(reinterpret_cast<char*>(offsets.data()),offsets.size()*sizeof(int));
        sources.resize(offsets.back());
        f.read(reinterpret_cast<char*>(sources.data()),sources.size()*sizeof(int));
        if(!f)throw std::runtime_error("projection.bin");
    }
    // 保持超范围桶质量，量程内峰值低于 0.5 时使用 0.70 温度。
    template<bool UseGeometry, bool HasProbabilities=false>
    void project(const float* context,const float* logits){
        #pragma omp parallel for
        for(int i=0;i<HW;i++){
            if constexpr(HasProbabilities){
                float weight=0.f, mean=0.f;
                for(int k=0;k<DepthBins;k++){
                    int at=k*HW+i;
                    float p=logits[at];
                    probability[at]=p;
                    weight+=p;
                    mean+=p*((k+.5f)*.03f);
                }
                for(int c=0;c<16;c++)pixel_context[i*16+c]=context[c*HW+i];
                metrics[i]=weight>0?mean/weight:0.f;
                metrics[HW+i]=logits[DepthBins*HW+i];
                continue;
            }
            float top=logits[i];
            for(int k=1;k<DepthBins;k++)top=std::max(top,logits[k*HW+i]);
            float conditional[DepthBins], sum=0.f;
            for(int k=0;k<DepthBins;k++){conditional[k]=std::exp(logits[k*HW+i]-top); sum+=conditional[k];}
            float inner=top+std::log(sum), overflow=logits[DepthBins*HW+i];
            float p_out=1/(1+std::exp(inner-overflow));
#ifndef OCC_PLAIN_192
            if(sum>2.f){
                sum=0.f;
                for(int k=0;k<DepthBins;k++){conditional[k]=std::exp((logits[k*HW+i]-top)/.7f);sum+=conditional[k];}
            }
#endif
            float p_far=p_out, mean=0.f;
            for(int k=DepthBins-1;k>=0;k--){
                float p=conditional[k]/sum;
                mean+=p*((k+.5f)*.03f);
                int at=k*HW+i;
                probability[at]=p*(1-p_out);
                if constexpr(UseGeometry){
                    farther[at]=p_far;
                    p_far+=probability[at];
                }
            }
            for(int c=0;c<16;c++)pixel_context[i*16+c]=context[c*HW+i];
            metrics[i]=mean; metrics[HW+i]=p_out;
        }
        // 按体素分段归约，外观累加，命中/穿过概率按射线数平均。
        #pragma omp parallel for
        for(int voxel=0;voxel<Voxels;voxel++){
            float app[16]={}, hit=0, pass=0;
            int begin=offsets[voxel], end=offsets[voxel+1];
            for(int j=begin;j<end;j++){
                int source=sources[j];
                float p=probability[source];
                const float* ctx=pixel_context.data()+16*(source%HW);
                #pragma omp simd
                for(int c=0;c<16;c++)app[c]+=p*ctx[c];
                if constexpr(UseGeometry){
                    hit+=p;
                    pass+=farther[source];
                }
            }
            for(int c=0;c<16;c++)lift[c*Voxels+voxel]=app[c];
            if constexpr(UseGeometry){
                int count=std::max(1,end-begin);
                geometry[voxel]=hit/count;
                geometry[Voxels+voxel]=pass/count;
            }
        }
    }
};

