#include <cstdint>
#include <cstring>
#define OCC_REUSE_PIPELINE
#define OCC_PLAIN_192
#include "bench.cpp"

constexpr int Width=640, Height=360, Pixels=Width*Height;
constexpr int RawWidth=2560, RawHeight=720;
struct Sample { int index; float x, y; };

// 标定表把每个校正像素映射到对应目原图，索引包含左右拼接的偏移。
std::vector<Sample> load_map(int eye) {
    std::vector<float> coords(2*Pixels);
    read("map"+std::to_string(eye+1)+".bin", coords.data(), coords.size());
    std::vector<Sample> result(Pixels);
    for(int i=0;i<Pixels;++i) {
        float x=coords[2*i], y=coords[2*i+1];
        if(!(x>=0 && x<RawWidth/2-1 && y>=0 && y<RawHeight-1)) {
            result[i]={-1,0,0};
            continue;
        }
        int u=int(x), v=int(y);
        result[i]={3*(v*RawWidth+u+eye*(RawWidth/2)),x-u,y-v};
    }
    return result;
}

// 复用板测的 RKNN 执行器和 CPU 体素投影。几何证据紧跟 16 路外观特征。
struct Pipeline {
    Model stereo, bev;
    Projection projection{true};
    std::vector<float> lift=std::vector<float>(18*Voxels);
    std::vector<uint8_t> labels=std::vector<uint8_t>(Voxels);
    Pipeline(int core):stereo("stereo.rknn",core,2,false),bev("bev.rknn",core,1,false){}
    void predict(const float* left,const float* right) {
        stereo.run({{left,3,Height,Width},{right,3,Height,Width}});
        projection.project<true>(stereo.data(0,16*HW),stereo.data(1,(DepthBins+1)*HW));
        stereo.release();
        std::copy(projection.lift.begin(),projection.lift.end(),lift.begin());
        std::copy(projection.geometry.begin(),projection.geometry.end(),lift.begin()+16*Voxels);
        bev.run({{lift.data(),576,GridX,GridY}});
        const float* scores=bev.data(0,5*Voxels);
        // 与参考网页一致，先合并三类障碍分数，再给障碍体素分配 2、3 或 4。
        #pragma omp parallel for
        for(int i=0;i<Voxels;++i) {
            float empty=scores[i], ground=scores[Voxels+i];
            float fixed=scores[2*Voxels+i], furniture=scores[3*Voxels+i], loose=scores[4*Voxels+i];
            float top=std::max({fixed,furniture,loose});
            float obstacle=top+std::log(std::exp(fixed-top)+std::exp(furniture-top)+std::exp(loose-top));
            labels[i]=obstacle>std::max(empty,ground)?(fixed==top?2:furniture==top?3:4):uint8_t(ground>empty);
        }
    }
    void finish(){bev.release();}
};

int main(int argc,char** argv) {
    Pipeline inference(argc>1?std::atoi(argv[1]):1);
    std::vector<float> pair(2*3*Pixels);
    // 读取已校正样本，用于核对板端和训练模型输出。
    if(argc==3) {
        read(argv[2],pair.data(),pair.size());
        inference.predict(pair.data(),pair.data()+3*Pixels);
        write("reference_board_occ.bin",inference.labels.data(),Voxels);
        write("reference_board_logits.bin",inference.bev.data(0,5*Voxels),5*Voxels);
        inference.finish();
        return 0;
    }

    const std::array maps={load_map(0),load_map(1)};
    std::vector<uint8_t> raw(RawWidth*RawHeight*3), left_rgb(Pixels*3);
    constexpr float mean[]={.485f,.456f,.406f}, stddev[]={.229f,.224f,.225f};
    while(std::fread(raw.data(),1,raw.size(),stdin)==raw.size()) {
        auto start=Clock::now();
        // 同一校正帧供模型输入和浏览器背景，避免叠图与相机帧错位。
        #pragma omp parallel for
        for(int p=0;p<2*Pixels;++p) {
            int eye=p/Pixels, i=p%Pixels;
            auto [index,x,y]=maps[eye][i];
            for(int c=0;c<3;++c) {
                float value=0;
                if(index>=0) {
                    const uint8_t* pixel=raw.data()+index+c;
                    value=std::round((pixel[0]*(1-x)+pixel[3]*x)*(1-y)
                                 +(pixel[3*RawWidth]*(1-x)+pixel[3*RawWidth+3]*x)*y);
                }
                pair[(eye*3+c)*Pixels+i]=(value/255.f-mean[c])/stddev[c];
                if(eye==0)left_rgb[3*i+c]=uint8_t(value);
            }
        }
        inference.predict(pair.data(),pair.data()+3*Pixels);
        float ms=std::chrono::duration<float,std::milli>(Clock::now()-start).count();
        inference.finish();
        if(std::fwrite(&ms,sizeof(ms),1,stdout)!=1 ||
           std::fwrite(left_rgb.data(),1,left_rgb.size(),stdout)!=left_rgb.size() ||
           std::fwrite(inference.labels.data(),1,Voxels,stdout)!=Voxels ||
           std::fflush(stdout)!=0)break;
    }
}
