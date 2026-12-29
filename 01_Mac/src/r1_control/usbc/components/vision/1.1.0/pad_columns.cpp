// Float32 per-column gradient reduction only. The checked input is finite,
// row-major [>=244,280]. Output rows/valid/peaks have exactly 2*n elements.
#include <algorithm>
#include <cstdint>
#include <cmath>
extern "C" int pad_columns(const float* g, int height, int width, int fine,
                           int n, int64_t* rows, uint8_t* valid, double* peaks) {
    if (!g || !rows || !valid || !peaks || width!=280 || height<244 ||
        (fine!=0 && fine!=1) || n!=(fine?120:53)) return 0;
    const int stride=fine?1:2, start=fine?10:22;
    for (int side=0;side<2;side++) for (int i=0;i<n;i++) {
        const int x=side?279-(start+stride*i):start+stride*i;
        const float* col=g+x;
        const int k=side*n+i;
        float best=0;
        int y=64,count=0;
        float values[174];
        int indices[174];
        for(int j=64;j<=237;j++){
            const auto p=col+j*280;
            const float d=p[280]-p[-280];
            if (!(d>4.f && p[-6*280]<59.f && p[6*280]-p[-6*280]>16.f &&
                  p[-22*280]<80.f && p[-15*280]<80.f && p[-27*280]<80.f)) continue;
            const float strength=d-0.033f*p[-6*280];
            if (strength>best){best=strength;y=j;}
            if(fine && j!=64 && j!=237 && d>=p[0]-p[-2*280] && d>p[2*280]-p[0]){
                values[count]=strength;
                indices[count++]=j;
            }
        }
        bool found=best>0;
        if(fine){
            found=false;
            for(int j=0;j<count;j++) if(values[j]>0.15f*best){
                y=indices[j];found=true;break;
            }
            if(!found)y=64;
        }
        valid[k]=found;
        rows[k]=y;
        auto p=col+std::clamp(y,65,236)*280;
        const float a=p[0]-p[-560], b=p[280]-p[-280], c=p[560]-p[0];
        const float shift=0.5f*(a-c)/std::min(a+c-2.f*b,-1.e-6f);
        peaks[k]=double(y)+double(std::clamp(shift,-0.5f,0.5f));
    }
    return 1;
}
