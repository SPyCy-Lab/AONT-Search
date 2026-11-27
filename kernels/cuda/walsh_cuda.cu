// Build: nvcc -O3 -std=c++17 -arch=sm_120 kernels/cuda/walsh_cuda.cu -o walsh_cuda
// Run:   ./walsh_cuda stats|search --q 11 --s 4 [options]
// Unified CUDA Walsh experiments: port of unified Metal Rader variants.
// sm_120 CUDA 12.8+, Float32 GPU, Float64 CPU winner verification.
// CUDA port of walsh_metal_rader_twiddle_grid.swift (GF(47)^4, Float32).
// Algorithm: packed phase + first Rader DFT, three rotated-layout passes,
// paired 23-point DFT with expanded twiddle grid, fused final maximum.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <limits>
#include <random>
#include <array>
#include <numeric>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <memory>
#include <utility>

constexpr int P=47, S=4, N=4879681, L=N/P, TOTAL=(N-1)/2, BLOCK=128;
struct Result { float squared; uint32_t a; };
__constant__ float2 C_ROOTS[P];
__constant__ float2 C_H[46];
__constant__ uint32_t C_POW[46];
__constant__ float2 C_W23[23*23];
__constant__ float2 C_W46[46];

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) {fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);} } while(0)

__device__ __forceinline__ float2 add2(float2 a,float2 b){return make_float2(a.x+b.x,a.y+b.y);}
__device__ __forceinline__ float2 sub2(float2 a,float2 b){return make_float2(a.x-b.x,a.y-b.y);}
__device__ __forceinline__ float2 scale2(float2 a,float s){return make_float2(a.x*s,a.y*s);}
__device__ __forceinline__ float2 cmul(float2 a,float2 b){return make_float2(fmaf(a.x,b.x,-a.y*b.y),fmaf(a.x,b.y,a.y*b.x));}
__device__ __forceinline__ float norm2(float2 a){return fmaf(a.x,a.x,a.y*a.y);}

// Same paired-input expression and accumulation order as the Metal implementation.
__device__ __forceinline__ void dft23_pair(const float2* v,int parity,bool inverse,float2* stage){
    float2 dc=v[parity];
    for(int n=1;n<=11;++n) dc=add2(dc,add2(v[parity+2*n],v[parity+2*(23-n)]));
    stage[parity*23]=dc;
    for(int k=1;k<=11;++k){
        float2 plus=v[parity], minus=v[parity];
        for(int n=1;n<=11;++n){
            float2 a=v[parity+2*n], b=v[parity+2*(23-n)];
            float2 sum=add2(a,b), dif=sub2(a,b);
            float2 w=C_W23[k*23+n];
            float sine=inverse?-w.y:w.y;
            float2 even=scale2(sum,w.x);
            float2 odd=make_float2(-dif.y*sine,dif.x*sine);
            plus=add2(plus,add2(even,odd));
            minus=add2(minus,sub2(even,odd));
        }
        float2 wk=C_W46[(k*parity)%46],wr=C_W46[((23-k)*parity)%46];
        if(inverse){wk.y=-wk.y;wr.y=-wr.y;}
        stage[parity*23+k]=cmul(plus,wk);
        stage[parity*23+23-k]=cmul(minus,wr);
    }
}
__device__ __forceinline__ void fft46(float2* v,bool inverse){
    float2 stage[46];
    dft23_pair(v,0,inverse,stage);
    dft23_pair(v,1,inverse,stage);
    for(int k=0;k<23;++k){
        float2 a=stage[k],b=stage[23+k];
        v[k]=add2(a,b);v[23+k]=sub2(a,b);
    }
    if(inverse)for(int i=0;i<46;++i)v[i]=scale2(v[i],1.0f/46.0f);
}
__device__ __forceinline__ float2 phase_at(const uint32_t* packed,uint32_t packedB,int index){
    uint32_t y=packed[index],b=packedB;
    uint32_t sum=(y&255u)*(b&255u);
    sum+=((y>>8)&255u)*((b>>8)&255u);
    sum+=((y>>16)&255u)*((b>>16)&255u);
    sum+=((y>>24)&255u)*((b>>24)&255u);
    return C_ROOTS[sum%47u];
}

__global__ void phase_rader_rotated(const uint32_t* packed,float2* dst,uint32_t packedB){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=L)return;
    int base=line*47;
    float2 v[46];
    float2 x0=phase_at(packed,packedB,base),dc=x0;
    for(int i=0;i<46;++i){float2 z=phase_at(packed,packedB,base+C_POW[i]);v[i]=z;dc=add2(dc,z);}
    fft46(v,false);
    for(int i=0;i<46;++i)v[i]=cmul(v[i],C_H[i]);
    fft46(v,true);
    dst[line]=dc;
    for(int l=0;l<46;++l){int index=C_POW[(46-l)%46];dst[line+index*L]=add2(x0,v[l]);}
}
__global__ void rader_rotated(const float2* src,float2* dst){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=L)return;
    int base=line*47;
    float2 v[46];float2 x0=src[base],dc=x0;
    for(int i=0;i<46;++i){float2 z=src[base+C_POW[i]];v[i]=z;dc=add2(dc,z);}
    fft46(v,false);
    for(int i=0;i<46;++i)v[i]=cmul(v[i],C_H[i]);
    fft46(v,true);
    dst[line]=dc;
    for(int l=0;l<46;++l){int index=C_POW[(46-l)%46];dst[line+index*L]=add2(x0,v[l]);}
}
__device__ __forceinline__ bool better(float sq,uint32_t a,float best,uint32_t bestA){
    return sq>best||(sq==best&&a<bestA);
}
// Warp shuffle reduction for 128 threads. CUDA warp width is 32.
__device__ __forceinline__ void warp_max(float &v,uint32_t &a){
    for(int offset=16;offset>0;offset>>=1){
        float other=__shfl_down_sync(0xffffffff,v,offset);
        uint32_t oi=__shfl_down_sync(0xffffffff,a,offset);
        if((threadIdx.x&31)+offset<32 && better(other,oi,v,a)){v=other;a=oi;}
    }
}
__global__ void rader_final_rotated(const float2* src,Result* partial){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    float best=-1.0f;uint32_t bestA=0xffffffffu;
    if(line<L){
        int base=line*47;
        float2 v[46];float2 x0=src[base],dc=x0;
        for(int i=0;i<46;++i){float2 z=src[base+C_POW[i]];v[i]=z;dc=add2(dc,z);}
        fft46(v,false);
        for(int i=0;i<46;++i)v[i]=cmul(v[i],C_H[i]);
        fft46(v,true);
        best=norm2(dc);bestA=line; // original a for physical index base
        for(int l=0;l<46;++l){
            uint32_t index=C_POW[(46-l)%46];
            uint32_t a=(uint32_t)line+index*(uint32_t)L;
            float sq=norm2(add2(x0,v[l]));
            if(better(sq,a,best,bestA)){best=sq;bestA=a;}
        }
    }
    warp_max(best,bestA);
    __shared__ Result warpBest[4];
    if((threadIdx.x&31)==0)warpBest[threadIdx.x>>5]={best,bestA};
    __syncthreads();
    if(threadIdx.x==0){
        Result r=warpBest[0];
        for(int i=1;i<4;++i)if(better(warpBest[i].squared,warpBest[i].a,r.squared,r.a))r=warpBest[i];
        partial[blockIdx.x]=r;
    }
}
__global__ void reduce_partial(const Result* partial,Result* results,int groups,int slot){
    float best=-1.0f;uint32_t bestA=0xffffffffu;
    for(int i=threadIdx.x;i<groups;i+=256){Result r=partial[i];if(better(r.squared,r.a,best,bestA)){best=r.squared;bestA=r.a;}}
    for(int offset=16;offset>0;offset>>=1){
        float other=__shfl_down_sync(0xffffffff,best,offset);
        uint32_t oi=__shfl_down_sync(0xffffffff,bestA,offset);
        if((threadIdx.x&31)+offset<32&&better(other,oi,best,bestA)){best=other;bestA=oi;}
    }
    __shared__ Result warpBest[8];
    if((threadIdx.x&31)==0)warpBest[threadIdx.x>>5]={best,bestA};
    __syncthreads();
    if(threadIdx.x==0){Result r=warpBest[0];for(int i=1;i<8;++i)if(better(warpBest[i].squared,warpBest[i].a,r.squared,r.a))r=warpBest[i];results[slot]=r;}
}

uint32_t packedDigits(int value){
    int digits[4];for(int i=3;i>=0;--i){digits[i]=value%47;value/=47;}
    return (uint32_t)digits[0]|((uint32_t)digits[1]<<8)|((uint32_t)digits[2]<<16)|((uint32_t)digits[3]<<24);
}
int negateMask(int value){int result=0,place=1;for(int i=0;i<4;++i){int d=value%47;result+=(d?47-d:0)*place;value/=47;place*=47;}return result;}
std::string digitsString(int v){int d[4];for(int i=3;i>=0;--i){d[i]=v%47;v/=47;}char buf[128];snprintf(buf,sizeof(buf),"[%d, %d, %d, %d]",d[0],d[1],d[2],d[3]);return buf;}
struct Best {float sq=-1.0f;int a=0,b=0;void merge(Result r,int mask){if(r.squared>sq||(r.squared==sq&&(mask<b||(mask==b&&(int)r.a<a)))){sq=r.squared;a=r.a;b=mask;}}};
double cpuCheck(const std::vector<uint32_t>& map,int a,int b){
    int ad[4],bd[4];for(int i=3;i>=0;--i){ad[i]=a%47;a/=47;bd[i]=b%47;b/=47;}
    double re=0,im=0;double real[47],imag[47];
    for(int i=0;i<47;++i){real[i]=cos(2.0*M_PI*i/47);imag[i]=sin(2.0*M_PI*i/47);}
    for(int x=0;x<N;++x){int xx=x,yy=map[x],e=0;for(int i=3;i>=0;--i){e+=bd[i]*(yy%47)-ad[i]*(xx%47);xx/=47;yy/=47;}e=(e%47+47)%47;re+=real[e];im+=imag[e];}
    return hypot(re,im);
}
void initConstants(){
    float2 roots[47],h[46],hFreq[46],w23[529],w46[46];uint32_t powers[46];
    for(int i=0;i<47;++i)roots[i]=make_float2((float)cos(2*M_PI*i/47),(float)sin(2*M_PI*i/47));
    int v=1;for(int i=0;i<46;++i){powers[i]=v;v=v*5%47;}
    for(int i=0;i<46;++i){int exp=powers[(46-i)%46];double angle=-2*M_PI*exp/47;h[i]=make_float2((float)cos(angle),(float)sin(angle));}
    for(int k=0;k<46;++k){double re=0,im=0;for(int j=0;j<46;++j){double theta=-2*M_PI*((k*j)%46)/46;re+=(double)h[j].x*cos(theta)-(double)h[j].y*sin(theta);im+=(double)h[j].x*sin(theta)+(double)h[j].y*cos(theta);}hFreq[k]=make_float2((float)re,(float)im);}
    float2 baseW23[23];for(int i=0;i<23;++i){double angle=-2*M_PI*i/23;baseW23[i]=make_float2((float)cos(angle),(float)sin(angle));}
    for(int k=0;k<23;++k)for(int n=0;n<23;++n)w23[k*23+n]=baseW23[(k*n)%23];
    for(int i=0;i<46;++i){double angle=-2*M_PI*i/46;w46[i]=make_float2((float)cos(angle),(float)sin(angle));}
    CUDA_OK(cudaMemcpyToSymbol(C_ROOTS,roots,sizeof(roots)));
    CUDA_OK(cudaMemcpyToSymbol(C_H,hFreq,sizeof(hFreq)));
    CUDA_OK(cudaMemcpyToSymbol(C_POW,powers,sizeof(powers)));
    CUDA_OK(cudaMemcpyToSymbol(C_W23,w23,sizeof(w23)));
    CUDA_OK(cudaMemcpyToSymbol(C_W46,w46,sizeof(w46)));
}


// ===== Generic mixed-radix Rader backends (ported from unified Metal) =====
struct MixedStage {uint32_t radix,span,twOffset,butterflyOffset;};
__constant__ float2 G_ROOTS[257];
__constant__ float2 G_H[256];
__constant__ uint32_t G_POWERS[256];
__constant__ uint32_t G_PERM[256];
__constant__ MixedStage G_STAGES[8];
__constant__ float2 G_STAGE_TW[512];
__constant__ float2 G_BUTTERFLY[192];
__constant__ int G_STAGES_COUNT;
__constant__ int G_Q;
__constant__ int G_S;

// Same mixed-radix digit reversal, stages and twiddle conventions as Metal.
template<int LEN>
__device__ __forceinline__ void mixedFFT(float2 (&v)[LEN], bool inverse) {
    float2 reordered[LEN];
    for(int i=0;i<LEN;++i)reordered[i]=v[G_PERM[i]];
    for(int i=0;i<LEN;++i)v[i]=reordered[i];
    for(int st=0;st<G_STAGES_COUNT;++st) {
        MixedStage d=G_STAGES[st];
        int r=d.radix,m=d.span,size=r*m;
        for(int base=0;base<LEN;base+=size)for(int k=0;k<m;++k){
            float2 items[7],outs[7];
            for(int j=0;j<r;++j){
                float2 w=G_STAGE_TW[d.twOffset+j*m+k];
                if(inverse)w.y=-w.y;
                items[j]=cmul(v[base+j*m+k],w);
            }
            for(int l=0;l<r;++l){
                float2 sum=make_float2(0.f,0.f);
                for(int j=0;j<r;++j){
                    float2 w=G_BUTTERFLY[d.butterflyOffset+j*r+l];
                    if(inverse)w.y=-w.y;
                    sum=add2(sum,cmul(items[j],w));
                }
                outs[l]=sum;
            }
            for(int l=0;l<r;++l)v[base+l*m+k]=outs[l];
        }
    }
    if(inverse)for(int i=0;i<LEN;++i)v[i]=scale2(v[i],1.f/(float)LEN);
}
// q=13: fixed, fully unrolled 12-point FFT (radices 3 then 4).
// Same twiddle tables and transform convention as mixedFFT<12>,
// but no runtime stage descriptor, stage count, or dynamic radix loops.
template<int R,int M,int TW,int BW,bool INV>
__device__ __forceinline__ void fft12Stage(float2 (&v)[12]) {
    constexpr int SIZE=R*M;
    #pragma unroll
    for(int base=0;base<12;base+=SIZE) {
        #pragma unroll
        for(int k=0;k<M;++k) {
            float2 items[R], outs[R];
            #pragma unroll
            for(int j=0;j<R;++j) {
                float2 w=G_STAGE_TW[TW+j*M+k];
                if constexpr(INV)w.y=-w.y;
                items[j]=cmul(v[base+j*M+k],w);
            }
            #pragma unroll
            for(int l=0;l<R;++l) {
                float2 sum=make_float2(0.f,0.f);
                #pragma unroll
                for(int j=0;j<R;++j) {
                    float2 w=G_BUTTERFLY[BW+j*R+l];
                    if constexpr(INV)w.y=-w.y;
                    sum=add2(sum,cmul(items[j],w));
                }
                outs[l]=sum;
            }
            #pragma unroll
            for(int l=0;l<R;++l)v[base+l*M+k]=outs[l];
        }
    }
}
template<bool INV>
__device__ __forceinline__ void fft12Fixed(float2 (&v)[12]) {
    // Mixed-radix digit reversal for factors {3,4}; exactly G_PERM for q=13.
    constexpr int perm[12]={0,4,8,1,5,9,2,6,10,3,7,11};
    float2 reordered[12];
    #pragma unroll
    for(int i=0;i<12;++i)reordered[i]=v[perm[i]];
    #pragma unroll
    for(int i=0;i<12;++i)v[i]=reordered[i];
    fft12Stage<3,1,0,0,INV>(v);
    fft12Stage<4,3,3,9,INV>(v);
    if constexpr(INV) {
        #pragma unroll
        for(int i=0;i<12;++i)v[i]=scale2(v[i],1.f/12.f);
    }
}

// Fixed-size Rader convolution FFTs for q=31 (30=2*3*5) and
// q=43 (42=2*3*7). Stage offsets correspond to radicesFor() and
// initGenericTables(). This preserves the original transform convention.
template<int LEN,int R,int M,int TW,int BW,bool INV>
__device__ __forceinline__ void fixedMixedStage(float2 (&v)[LEN]) {
    constexpr int SIZE=R*M;
    #pragma unroll
    for(int base=0;base<LEN;base+=SIZE) {
        #pragma unroll
        for(int k=0;k<M;++k) {
            float2 items[R],outs[R];
            #pragma unroll
            for(int j=0;j<R;++j) {
                float2 w=G_STAGE_TW[TW+j*M+k];
                if constexpr(INV) w.y=-w.y;
                items[j]=cmul(v[base+j*M+k],w);
            }
            #pragma unroll
            for(int l=0;l<R;++l) {
                float2 sum=make_float2(0.f,0.f);
                #pragma unroll
                for(int j=0;j<R;++j) {
                    float2 w=G_BUTTERFLY[BW+j*R+l];
                    if constexpr(INV) w.y=-w.y;
                    sum=add2(sum,cmul(items[j],w));
                }
                outs[l]=sum;
            }
            #pragma unroll
            for(int l=0;l<R;++l)v[base+l*M+k]=outs[l];
        }
    }
}
template<int LEN,bool INV>
__device__ __forceinline__ void fixedMixedFFT(float2 (&v)[LEN]) {
    float2 reordered[LEN];
    #pragma unroll
    for(int i=0;i<LEN;++i)reordered[i]=v[G_PERM[i]];
    #pragma unroll
    for(int i=0;i<LEN;++i)v[i]=reordered[i];
    // stage 0: radix 2, span 1, twiddle offset 0, butterfly offset 0
    fixedMixedStage<LEN,2,1,0,0,INV>(v);
    // stage 1: radix 3, span 2, twiddle offset 2, butterfly offset 4
    fixedMixedStage<LEN,3,2,2,4,INV>(v);
    if constexpr(LEN==30) {
        // stage 2: radix 5, span 6, twiddle offset 8, butterfly offset 13
        fixedMixedStage<LEN,5,6,8,13,INV>(v);
    } else {
        // stage 2: radix 7, span 6, twiddle offset 8, butterfly offset 13
        fixedMixedStage<LEN,7,6,8,13,INV>(v);
    }
    if constexpr(INV) {
        #pragma unroll
        for(int i=0;i<LEN;++i)v[i]=scale2(v[i],1.f/(float)LEN);
    }
}
template<int Q>
__device__ __forceinline__ void raderGeneric(float2 (&v)[Q-1]){
    if constexpr(Q==13) fft12Fixed<false>(v);
    else if constexpr(Q==31 || Q==43) fixedMixedFFT<Q-1,false>(v);
    else mixedFFT<Q-1>(v,false);
    #pragma unroll
    for(int i=0;i<Q-1;++i)v[i]=cmul(v[i],G_H[i]);
    if constexpr(Q==13) fft12Fixed<true>(v);
    else if constexpr(Q==31 || Q==43) fixedMixedFFT<Q-1,true>(v);
    else mixedFFT<Q-1>(v,true);
}
__device__ __forceinline__ float2 genericPhase(const uint32_t *mapping,int index,int b){
    uint32_t y=mapping[index];int sum=0;
    #pragma unroll 1
    for(int j=0;j<G_S;++j){sum+=(int)(y%G_Q)*(b%G_Q);y/=G_Q;b/=G_Q;}
    return G_ROOTS[sum%G_Q];
}
// q=13 phase: avoid dynamic G_Q/G_S divisions and repeated b decoding.
template<int S>
__device__ __forceinline__ float2 phase13(const uint32_t *mapping,int index,const int (&bd)[S]) {
    uint32_t y=mapping[index];int sum=0;
    #pragma unroll
    for(int j=S-1;j>=0;--j) {
        sum+=(int)(y%13u)*bd[j];
        y/=13u;
    }
    return G_ROOTS[sum%13];
}
template<int S>
__global__ void phase13Rotated(const uint32_t* mapping,float2* dst,int b,int lineCount){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lineCount)return;
    int bd[S];
    #pragma unroll
    for(int j=S-1;j>=0;--j){bd[j]=b%13;b/=13;}
    constexpr int Q=13;
    int base=line*Q;
    float2 v[12];float2 x0=phase13<S>(mapping,base,bd),dc=x0;
    #pragma unroll
    for(int i=0;i<12;++i){float2 z=phase13<S>(mapping,base+G_POWERS[i],bd);v[i]=z;dc=add2(dc,z);}
    raderGeneric<13>(v);
    dst[line]=dc;
    #pragma unroll
    for(int i=0;i<12;++i){int pos=G_POWERS[i==0?0:12-i];dst[line+pos*lineCount]=add2(x0,v[i]);}
}
// Dedicated q=13 middle/final passes with fully unrolled 12-element gathers.
__global__ void axis13Rotated(const float2* src,float2* dst,int lineCount){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lineCount)return;
    int base=line*13;
    float2 v[12],x0=src[base],dc=x0;
    #pragma unroll
    for(int i=0;i<12;++i){float2 z=src[base+G_POWERS[i]];v[i]=z;dc=add2(dc,z);}
    raderGeneric<13>(v);
    dst[line]=dc;
    #pragma unroll
    for(int i=0;i<12;++i){int pos=G_POWERS[i==0?0:12-i];dst[line+pos*lineCount]=add2(x0,v[i]);}
}
__global__ void final13Rotated(const float2* src,Result* partial,int lineCount){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    float best=-1.f;uint32_t bestA=0xffffffffu;
    if(line<lineCount){
        int base=line*13;
        float2 v[12],x0=src[base],dc=x0;
        #pragma unroll
        for(int i=0;i<12;++i){float2 z=src[base+G_POWERS[i]];v[i]=z;dc=add2(dc,z);}
        raderGeneric<13>(v);
        best=norm2(dc);bestA=line;
        #pragma unroll
        for(int i=0;i<12;++i){
            uint32_t pos=G_POWERS[i==0?0:12-i];
            uint32_t a=line+pos*(uint32_t)lineCount;
            float sq=norm2(add2(x0,v[i]));
            if(better(sq,a,best,bestA)){best=sq;bestA=a;}
        }
    }
    warp_max(best,bestA);
    __shared__ Result warpBest[4];
    if((threadIdx.x&31)==0)warpBest[threadIdx.x>>5]={best,bestA};
    __syncthreads();
    if(threadIdx.x==0){
        Result r=warpBest[0];
        for(int i=1;i<4;++i)if(better(warpBest[i].squared,warpBest[i].a,r.squared,r.a))r=warpBest[i];
        partial[blockIdx.x]=r;
    }
}

// Dedicated q=31/43 kernels. Q and S are compile-time constants,
// eliminating generic runtime division, stage loops and mask decoding.
template<int Q,int S>
__device__ __forceinline__ float2 fixedPrimePhase(
        const uint32_t* mapping,int index,const int (&bd)[S]) {
    uint32_t y=mapping[index];int sum=0;
    #pragma unroll
    for(int j=S-1;j>=0;--j) {
        sum+=(int)(y%(uint32_t)Q)*bd[j];
        y/=(uint32_t)Q;
    }
    return G_ROOTS[sum%Q];
}
template<int Q,int S>
__global__ void fixedPrimePhaseRotated(
        const uint32_t* mapping,float2* dst,int b,int lineCount) {
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lineCount)return;
    int bd[S];
    #pragma unroll
    for(int j=S-1;j>=0;--j){bd[j]=b%Q;b/=Q;}
    int base=line*Q;
    float2 v[Q-1];
    float2 x0=fixedPrimePhase<Q,S>(mapping,base,bd),dc=x0;
    #pragma unroll
    for(int i=0;i<Q-1;++i) {
        float2 z=fixedPrimePhase<Q,S>(mapping,base+G_POWERS[i],bd);
        v[i]=z;dc=add2(dc,z);
    }
    raderGeneric<Q>(v);
    dst[line]=dc;
    #pragma unroll
    for(int i=0;i<Q-1;++i) {
        int pos=G_POWERS[i==0?0:Q-1-i];
        dst[line+pos*lineCount]=add2(x0,v[i]);
    }
}
template<int Q>
__global__ void fixedPrimeAxisRotated(
        const float2* src,float2* dst,int lineCount) {
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lineCount)return;
    int base=line*Q;
    float2 v[Q-1],x0=src[base],dc=x0;
    #pragma unroll
    for(int i=0;i<Q-1;++i) {
        float2 z=src[base+G_POWERS[i]];
        v[i]=z;dc=add2(dc,z);
    }
    raderGeneric<Q>(v);
    dst[line]=dc;
    #pragma unroll
    for(int i=0;i<Q-1;++i) {
        int pos=G_POWERS[i==0?0:Q-1-i];
        dst[line+pos*lineCount]=add2(x0,v[i]);
    }
}
template<int Q>
__global__ void fixedPrimeFinalRotated(
        const float2* src,Result* partial,int lineCount) {
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    float best=-1.f;uint32_t bestA=0xffffffffu;
    if(line<lineCount) {
        int base=line*Q;
        float2 v[Q-1],x0=src[base],dc=x0;
        #pragma unroll
        for(int i=0;i<Q-1;++i) {
            float2 z=src[base+G_POWERS[i]];
            v[i]=z;dc=add2(dc,z);
        }
        raderGeneric<Q>(v);
        best=norm2(dc);bestA=line;
        #pragma unroll
        for(int i=0;i<Q-1;++i) {
            uint32_t pos=G_POWERS[i==0?0:Q-1-i];
            uint32_t a=line+pos*(uint32_t)lineCount;
            float sq=norm2(add2(x0,v[i]));
            if(better(sq,a,best,bestA)){best=sq;bestA=a;}
        }
    }
    warp_max(best,bestA);
    __shared__ Result warpBest[4];
    if((threadIdx.x&31)==0)warpBest[threadIdx.x>>5]={best,bestA};
    __syncthreads();
    if(threadIdx.x==0) {
        Result r=warpBest[0];
        for(int i=1;i<4;++i)
            if(better(warpBest[i].squared,warpBest[i].a,r.squared,r.a))r=warpBest[i];
        partial[blockIdx.x]=r;
    }
}
template<int Q>
void launchFixedPrime(int axis,int s,const uint32_t* map,float2* src,
                      float2* dst,Result* partial,int b,int lines,int grid) {
    if(axis==0)fixedPrimePhaseRotated<Q,4><<<grid,BLOCK>>>(map,dst,b,lines);
    else if(axis==s-1)fixedPrimeFinalRotated<Q><<<grid,BLOCK>>>(src,partial,lines);
    else fixedPrimeAxisRotated<Q><<<grid,BLOCK>>>(src,dst,lines);
}
template<int Q>
__global__ void genericPhaseRotated(const uint32_t* mapping,float2* dst,int b,int lineCount){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lineCount)return;
    const int base=line*Q;
    float2 v[Q-1];float2 x0=genericPhase(mapping,base,b),dc=x0;
    for(int i=0;i<Q-1;++i){float2 z=genericPhase(mapping,base+G_POWERS[i],b);v[i]=z;dc=add2(dc,z);}
    raderGeneric<Q>(v);
    dst[line]=dc;
    for(int i=0;i<Q-1;++i){int pos=G_POWERS[(Q-1-i)%(Q-1)];dst[line+pos*lineCount]=add2(x0,v[i]);}
}
template<int Q>
__global__ void genericAxisRotated(const float2* src,float2* dst,int lineCount){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lineCount)return;
    int base=line*Q;
    float2 v[Q-1],x0=src[base],dc=x0;
    for(int i=0;i<Q-1;++i){float2 z=src[base+G_POWERS[i]];v[i]=z;dc=add2(dc,z);}
    raderGeneric<Q>(v);
    dst[line]=dc;
    for(int i=0;i<Q-1;++i){int pos=G_POWERS[(Q-1-i)%(Q-1)];dst[line+pos*lineCount]=add2(x0,v[i]);}
}
template<int Q>
__global__ void genericFinalRotated(const float2* src,Result* partial,int lineCount){
    int line=blockIdx.x*blockDim.x+threadIdx.x;
    float best=-1.f;uint32_t bestA=0xffffffffu;
    if(line<lineCount){
        int base=line*Q;
        float2 v[Q-1],x0=src[base],dc=x0;
        for(int i=0;i<Q-1;++i){float2 z=src[base+G_POWERS[i]];v[i]=z;dc=add2(dc,z);}
        raderGeneric<Q>(v);
        best=norm2(dc);bestA=line;
        for(int i=0;i<Q-1;++i){
            uint32_t pos=G_POWERS[(Q-1-i)%(Q-1)];
            uint32_t a=line+pos*(uint32_t)lineCount;
            float sq=norm2(add2(x0,v[i]));
            if(better(sq,a,best,bestA)){best=sq;bestA=a;}
        }
    }
    warp_max(best,bestA);
    __shared__ Result warpBest[4];
    if((threadIdx.x&31)==0)warpBest[threadIdx.x>>5]={best,bestA};
    __syncthreads();
    if(threadIdx.x==0){
        Result r=warpBest[0];
        for(int i=1;i<4;++i)if(better(warpBest[i].squared,warpBest[i].a,r.squared,r.a))r=warpBest[i];
        partial[blockIdx.x]=r;
    }
}

struct Params {int q,s,n,total,lines;};
Params makeParams(int q,int s){
    static const std::pair<int,int> allowed[]={{11,4},{11,5},{13,4},{13,5},{13,6},{17,4},{31,4},{43,4},{47,4},{257,2}};
    bool found=false;for(auto t:allowed)if(t.first==q&&t.second==s)found=true;
    if(!found)throw std::runtime_error("Unsupported (q,s): choose 11^4, 11^5, 13^4, 13^5, 13^6, 17^4, 31^4, 43^4, 47^4 or 257^2");
    int n=1;for(int i=0;i<s;++i)n*=q;
    return {q,s,n,(n-1)/2,n/q};
}
int modpow(int b,int e,int p){int v=1;for(;e;e>>=1,b=(long long)b*b%p)if(e&1)v=(long long)v*b%p;return v;}
int primitiveRoot(int p){
    std::vector<int>fac;int n=p-1;
    for(int d=2;d*d<=n;++d)if(n%d==0){fac.push_back(d);while(n%d==0)n/=d;}
    if(n>1)fac.push_back(n);
    for(int g=2;g<p;++g){bool good=true;for(int f:fac)if(modpow(g,(p-1)/f,p)==1){good=false;break;}if(good)return g;}
    throw std::runtime_error("No primitive root");
}
std::vector<int> radicesFor(int q){
    switch(q){case 11:return {2,5};case 13:return {3,4};case 17:return {2,2,2,2};case 31:return {2,3,5};case 43:return {2,3,7};case 257:return {2,2,2,2,2,2,2,2};default:throw std::runtime_error("No generic FFT for q");}
}
float2 zexp(double angle){return make_float2((float)cos(angle),(float)sin(angle));}
void initGenericTables(const Params&p){
    int q=p.q,L=q-1,g=primitiveRoot(q);
    auto radices=radicesFor(q);
    std::vector<uint32_t>powers(L),perm(L);
    std::vector<float2>roots(q),h(L),hFreq(L),stageTw,radixTw;
    std::vector<MixedStage>stages;
    for(int i=0;i<q;++i)roots[i]=zexp(2*M_PI*i/q);
    int v=1;for(int i=0;i<L;++i){powers[i]=v;v=(long long)v*g%q;}
    for(int i=0;i<L;++i)h[i]=zexp(-2*M_PI*(int)powers[(L-i)%L]/q);
    for(int k=0;k<L;++k){double re=0,im=0;
        for(int j=0;j<L;++j){double a=-2*M_PI*((k*j)%L)/L;re+=(double)h[j].x*cos(a)-(double)h[j].y*sin(a);im+=(double)h[j].x*sin(a)+(double)h[j].y*cos(a);}
        hFreq[k]=make_float2((float)re,(float)im);
    }
    for(int pos=0;pos<L;++pos){int value=pos,divisor=L,original=0;
        for(int r:radices){int digit=value%r;value/=r;divisor/=r;original+=digit*divisor;}
        perm[pos]=original;
    }
    int span=1;
    for(int r:radices){
        stages.push_back({(uint32_t)r,(uint32_t)span,(uint32_t)stageTw.size(),(uint32_t)radixTw.size()});
        for(int j=0;j<r;++j)for(int k=0;k<span;++k)stageTw.push_back(zexp(-2*M_PI*((j*k)%(span*r))/(span*r)));
        for(int j=0;j<r;++j)for(int l=0;l<r;++l)radixTw.push_back(zexp(-2*M_PI*((j*l)%r)/r));
        span*=r;
    }
    if(span!=L||stageTw.size()>512||radixTw.size()>192)throw std::runtime_error("FFT table sizing error");
    int stagesCount=(int)stages.size();
    CUDA_OK(cudaMemcpyToSymbol(G_ROOTS,roots.data(),q*sizeof(float2)));
    CUDA_OK(cudaMemcpyToSymbol(G_H,hFreq.data(),L*sizeof(float2)));
    CUDA_OK(cudaMemcpyToSymbol(G_POWERS,powers.data(),L*sizeof(uint32_t)));
    CUDA_OK(cudaMemcpyToSymbol(G_PERM,perm.data(),L*sizeof(uint32_t)));
    CUDA_OK(cudaMemcpyToSymbol(G_STAGES,stages.data(),stages.size()*sizeof(MixedStage)));
    CUDA_OK(cudaMemcpyToSymbol(G_STAGE_TW,stageTw.data(),stageTw.size()*sizeof(float2)));
    CUDA_OK(cudaMemcpyToSymbol(G_BUTTERFLY,radixTw.data(),radixTw.size()*sizeof(float2)));
    CUDA_OK(cudaMemcpyToSymbol(G_STAGES_COUNT,&stagesCount,sizeof(int)));
    CUDA_OK(cudaMemcpyToSymbol(G_Q,&q,sizeof(int)));
    CUDA_OK(cudaMemcpyToSymbol(G_S,&p.s,sizeof(int)));
}
template<int Q>
void launchGeneric(int axis,int s,const uint32_t*map,float2*src,float2*dst,Result* partial,int b,int lines,int grid){
    if(axis==0)genericPhaseRotated<Q><<<grid,BLOCK>>>(map,dst,b,lines);
    else if(axis==s-1)genericFinalRotated<Q><<<grid,BLOCK>>>(src,partial,lines);
    else genericAxisRotated<Q><<<grid,BLOCK>>>(src,dst,lines);
}
void dispatchGeneric(int q,int axis,int s,const uint32_t*map,float2*src,float2*dst,Result*partial,int b,int lines,int grid){
    switch(q){
        case 11:launchGeneric<11>(axis,s,map,src,dst,partial,b,lines,grid);break;
        case 13:
            if(axis==0){
                if(s==4)phase13Rotated<4><<<grid,BLOCK>>>(map,dst,b,lines);
                else if(s==5)phase13Rotated<5><<<grid,BLOCK>>>(map,dst,b,lines);
                else phase13Rotated<6><<<grid,BLOCK>>>(map,dst,b,lines);
            }else if(axis==s-1)final13Rotated<<<grid,BLOCK>>>(src,partial,lines);
            else axis13Rotated<<<grid,BLOCK>>>(src,dst,lines);
            break;
        case 17:launchGeneric<17>(axis,s,map,src,dst,partial,b,lines,grid);break;
        case 31:launchFixedPrime<31>(axis,s,map,src,dst,partial,b,lines,grid);break;
        case 43:launchFixedPrime<43>(axis,s,map,src,dst,partial,b,lines,grid);break;
        case 257:launchGeneric<257>(axis,s,map,src,dst,partial,b,lines,grid);break;
        default:throw std::runtime_error("Unsupported general Rader backend");
    }
}
int negMask(int v,const Params&p){int r=0,t=1;for(int i=0;i<p.s;++i){int d=v%p.q;r+=(d?p.q-d:0)*t;v/=p.q;t*=p.q;}return r;}
std::string decodeMask(int value,const Params&p){
    std::ostringstream out;out<<'[';
    std::vector<int> ds(p.s);for(int i=p.s-1;i>=0;--i){ds[i]=value%p.q;value/=p.q;}
    for(int i=0;i<p.s;++i)out<<(i?", ":"")<<ds[i];out<<']';return out.str();
}
struct DynamicPermutations {std::vector<std::vector<int>> tau,pi;};
DynamicPermutations makeRandomPerms(std::mt19937_64&rng,const Params&p){
    DynamicPermutations v;v.tau.resize(p.s);v.pi.resize(p.s);
    for(int i=0;i<p.s;++i){v.tau[i].resize(p.q);v.pi[i].resize(p.q);std::iota(v.tau[i].begin(),v.tau[i].end(),0);std::iota(v.pi[i].begin(),v.pi[i].end(),0);std::shuffle(v.tau[i].begin(),v.tau[i].end(),rng);}
    for(int i=0;i<p.s;++i)std::shuffle(v.pi[i].begin(),v.pi[i].end(),rng);
    return v;
}
std::vector<std::vector<int>> makeMatrix(const Params&p){
    std::vector<std::vector<int>>m(p.s,std::vector<int>(p.s));
    for(int i=0;i<p.s;++i)for(int j=0;j<p.s;++j)m[i][j]=modpow((i+p.q-p.s-j)%p.q,p.q-2,p.q);
    return m;
}
void makeMapping(const Params&p,const std::vector<std::vector<int>>&m,const DynamicPermutations&perms,std::vector<uint32_t>&encoded,std::vector<uint32_t>&packed){
    const int q=p.q,s=p.s;
    #pragma omp parallel for schedule(static)
    for(int x=0;x<p.n;++x){
        int z=x,in[6],v[6];
        for(int j=s-1;j>=0;--j){in[j]=z%q;z/=q;}
        for(int j=0;j<s;++j)v[j]=perms.tau[j][in[j]];
        uint32_t y=0,bytes=0;
        for(int j=0;j<s;++j){int w=0;for(int i=0;i<s;++i)w+=v[i]*m[i][j];
            int out=perms.pi[j][w%q];y=y*q+out;
            if(q==47)bytes|=(uint32_t)out<<(8*j);
        }
        encoded[x]=y;
        if(q==47)packed[x]=bytes;
    }
}
std::string permsText(const DynamicPermutations&p){
    std::ostringstream out;out<<"Input permutations:\n";
    for(size_t i=0;i<p.tau.size();++i){out<<"  tau["<<i<<"] = [";for(size_t j=0;j<p.tau[i].size();++j)out<<(j?", ":"")<<p.tau[i][j];out<<"]\n";}
    out<<"Output permutations:\n";
    for(size_t i=0;i<p.pi.size();++i){out<<"  pi["<<i<<"] = [";for(size_t j=0;j<p.pi[i].size();++j)out<<(j?", ":"")<<p.pi[i][j];out<<"]\n";}
    return out.str();
}
std::vector<int> reps(const Params&p){std::vector<int>m;m.reserve(p.total);for(int b=1;b<p.n;++b)if(b<negMask(b,p))m.push_back(b);
    if((int)m.size()!=p.total)throw std::runtime_error("Representative count mismatch");return m;
}
double checkCPU(const std::vector<uint32_t>&map,int a,int b,const Params&p){
    int ad[6],bd[6];for(int i=p.s-1;i>=0;--i){ad[i]=a%p.q;a/=p.q;bd[i]=b%p.q;b/=p.q;}
    std::vector<double>re(p.q),im(p.q);
    for(int i=0;i<p.q;++i){re[i]=cos(2*M_PI*i/p.q);im[i]=sin(2*M_PI*i/p.q);}
    double real=0,imag=0;
    for(int x=0;x<p.n;++x){int xx=x,yy=map[x],e=0;
        for(int i=p.s-1;i>=0;--i){e+=bd[i]*(yy%p.q)-ad[i]*(xx%p.q);xx/=p.q;yy/=p.q;}
        e=(e%p.q+p.q)%p.q;real+=re[e];imag+=im[e];
    }
    return hypot(real,imag);
}
struct RunBest {float sq=-1.f;int a=0,b=0;
    void merge(Result r,int mask){if(r.squared>sq||(r.squared==sq&&(mask<b||(mask==b&&(int)r.a<a)))){sq=r.squared;a=r.a;b=mask;}}
};
struct RunEvaluation{RunBest best;size_t masks=0;bool aborted=false;double seconds=0;};
class UnifiedGPU {
    Params p;int batch,grid;
    uint32_t* dMap=nullptr;float2 *bufA=nullptr,*bufB=nullptr;Result *partial=nullptr,*results=nullptr;
    std::vector<Result>host;
public:
    UnifiedGPU(Params p_,int batch_):p(p_),batch(batch_),grid((p.lines+BLOCK-1)/BLOCK),host(batch_){
        if(batch<1||batch>256)throw std::runtime_error("--batch must be 1..256");
        CUDA_OK(cudaMalloc((void**)&dMap,(size_t)p.n*sizeof(uint32_t)));
        CUDA_OK(cudaMalloc((void**)&bufA,(size_t)p.n*sizeof(float2)));
        CUDA_OK(cudaMalloc((void**)&bufB,(size_t)p.n*sizeof(float2)));
        CUDA_OK(cudaMalloc((void**)&partial,grid*sizeof(Result)));
        CUDA_OK(cudaMalloc((void**)&results,batch*sizeof(Result)));
        if(p.q==47)initConstants();else initGenericTables(p);
    }
    ~UnifiedGPU(){cudaFree(dMap);cudaFree(bufA);cudaFree(bufB);cudaFree(partial);cudaFree(results);}
    void setMap(const std::vector<uint32_t>&m){CUDA_OK(cudaMemcpy(dMap,m.data(),(size_t)p.n*sizeof(uint32_t),cudaMemcpyHostToDevice));}
    RunEvaluation evaluate(const std::vector<int>&masks,double cutoff=INFINITY,int progress=0){
        RunEvaluation e;auto start=std::chrono::steady_clock::now();
        for(size_t done=0;done<masks.size();){
            int count=std::min((size_t)batch,masks.size()-done);
            for(int slot=0;slot<count;++slot){int b=masks[done+slot];
                if(p.q==47){
                    uint32_t packedB=packedDigits(b);
                    phase_rader_rotated<<<grid,BLOCK>>>(dMap,bufA,packedB);
                    rader_rotated<<<grid,BLOCK>>>(bufA,bufB);
                    rader_rotated<<<grid,BLOCK>>>(bufB,bufA);
                    rader_final_rotated<<<grid,BLOCK>>>(bufA,partial);
                }else{
                    float2*src=nullptr,*dst=bufA;
                    for(int axis=0;axis<p.s;++axis){
                        dispatchGeneric(p.q,axis,p.s,dMap,src,dst,partial,b,p.lines,grid);
                        src=dst;dst=(dst==bufA)?bufB:bufA;
                    }
                }
                reduce_partial<<<1,256>>>(partial,results,grid,slot);
            }
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaMemcpy(host.data(),results,count*sizeof(Result),cudaMemcpyDeviceToHost));
            for(int k=0;k<count;++k)e.best.merge(host[k],masks[done+k]);
            done+=count;e.masks=done;
            if(std::isfinite(cutoff)&&sqrt((double)e.best.sq)>=cutoff){e.aborted=true;break;}
            if(progress>0&&(done%progress<(size_t)count||done==masks.size())){
                fprintf(stderr,"    GPU masks %zu/%zu best=%.9f\n",done,masks.size(),sqrt((double)e.best.sq));fflush(stderr);
            }
        }
        e.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();return e;
    }
};
void saveMap(const std::string&path,const std::vector<uint32_t>&map){std::ofstream out(path,std::ios::binary);if(!out)throw std::runtime_error("Cannot write "+path);out.write((char*)map.data(),map.size()*sizeof(uint32_t));if(!out)throw std::runtime_error("Error writing "+path);}
struct UnifiedOptions{std::string command,output,bestMap;int q=11,s=4,trials=100,batch=48,sampleMasks=1000,progress=10000;uint64_t seed=12345;double modeBin=1.;bool verify=false;};
UnifiedOptions parseUnified(int argc,char**argv){
    if(argc<2)throw std::runtime_error("Usage: program stats|search --q 11 --s 4 [options]");
    UnifiedOptions o;o.command=argv[1];if(o.command!="stats"&&o.command!="search")throw std::runtime_error("Use stats or search");
    for(int i=2;i<argc;++i){std::string k=argv[i];if(k=="--verify-winner"){o.verify=true;continue;}
        if(i+1==argc)throw std::runtime_error("Missing value after "+k);std::string v=argv[++i];
        if(k=="--q")o.q=std::stoi(v);else if(k=="--s")o.s=std::stoi(v);else if(k=="--trials")o.trials=std::stoi(v);
        else if(k=="--batch")o.batch=std::stoi(v);else if(k=="--sample-masks")o.sampleMasks=std::stoi(v);
        else if(k=="--progress")o.progress=std::stoi(v);else if(k=="--seed")o.seed=std::stoull(v);
        else if(k=="--mode-bin")o.modeBin=std::stod(v);else if(k=="--output")o.output=v;
        else if(k=="--best-mapping")o.bestMap=v;else throw std::runtime_error("Unknown option "+k);
    }
    Params p=makeParams(o.q,o.s);
    if(o.trials<1||o.batch<1||o.batch>256||o.progress<0||o.sampleMasks<1||!std::isfinite(o.modeBin)||o.modeBin<=0)throw std::runtime_error("Invalid numeric parameter");
    if(o.output.empty())o.output="walsh_cuda_"+std::to_string(o.q)+"_"+std::to_string(o.s)+(o.command=="stats"?"_stats.txt":"_search.txt");
    if(o.bestMap.empty())o.bestMap="walsh_cuda_"+std::to_string(o.q)+"_"+std::to_string(o.s)+"_best.bin";
    return o;
}
double since(std::chrono::steady_clock::time_point t){return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
std::string fmtDouble(double v,int precision=9){std::ostringstream o;o<<std::fixed<<std::setprecision(precision)<<v;return o.str();}
void doStats(const UnifiedOptions&o,const Params&p){
    auto matrix=makeMatrix(p);std::mt19937_64 rng(o.seed);
    std::vector<uint32_t>map(p.n),packed(p.q==47?p.n:0);
    auto masks=reps(p);UnifiedGPU gpu(p,o.batch);
    std::ofstream out(o.output),csv(o.output+".csv");if(!out||!csv)throw std::runtime_error("Cannot open output files");
    out<<"Walsh Maximum Experiment\nq = "<<p.q<<"\ns = "<<p.s<<"\nTrials = "<<o.trials<<"\nCUDA batch size = "<<o.batch
       <<"\nSeed = "<<o.seed<<"\nCauchy a = [";
    for(int i=0;i<p.s;++i)out<<(i?", ":"")<<i;
    out<<"]\nCauchy b = [";for(int i=0;i<p.s;++i)out<<(i?", ":"")<<(i+p.s);
    out<<"]\nMode bin width = "<<o.modeBin<<"\n\n";
    csv<<"trial,wmax_f32,a_encoded,b_encoded,elapsed_seconds\n";
    auto started=std::chrono::steady_clock::now();
    std::vector<double>values;values.reserve(o.trials);
    double lowest=INFINITY;int lowestTrial=0;DynamicPermutations lowestPerms;RunBest lowestBest;
    for(int trial=1;trial<=o.trials;++trial){auto t=std::chrono::steady_clock::now();
        auto perms=makeRandomPerms(rng,p);makeMapping(p,matrix,perms,map,packed);
        gpu.setMap(p.q==47?packed:map);
        auto e=gpu.evaluate(masks,INFINITY,o.progress);double w=sqrt((double)e.best.sq);values.push_back(w);
        double elapsed=since(t);double cpu=0;
        if(o.verify)cpu=checkCPU(map,e.best.a,e.best.b,p);
        if(w<lowest){lowest=w;lowestTrial=trial;lowestPerms=perms;lowestBest=e.best;saveMap(o.bestMap,map);}
        out<<"================================\nTrial "<<trial<<"\nWalsh maximum: "<<fmtDouble(w)
           <<"\nBest input mask: "<<decodeMask(e.best.a,p)<<"\nBest output mask: "<<decodeMask(e.best.b,p)<<"\n"<<permsText(perms);
        if(o.verify)out<<"CPU Float64 winner check: "<<fmtDouble(cpu)<<"\n";
        out<<"Elapsed: "<<fmtDouble(elapsed,3)<<" seconds\n\n";out.flush();
        csv<<trial<<","<<fmtDouble(w,15)<<","<<e.best.a<<","<<e.best.b<<","<<fmtDouble(elapsed,6)<<"\n";csv.flush();
        printf("[%d/%d] Wmax=%.9f min=%.9f trial=%.2fs elapsed=%.1fs\n",trial,o.trials,w,lowest,elapsed,since(started));fflush(stdout);
    }
    auto sorted=values;std::sort(sorted.begin(),sorted.end());double mean=std::accumulate(values.begin(),values.end(),0.)/values.size();
    double median=(sorted[(sorted.size()-1)/2]+sorted[sorted.size()/2])/2;
    double var=0;for(double x:values)var+=(x-mean)*(x-mean);double sd=values.size()>1?sqrt(var/(values.size()-1)):0;
    std::map<long long,int>hist;for(double x:values)++hist[std::llround(x/o.modeBin)];
    int modeFreq=0;for(auto [k,v]:hist)modeFreq=std::max(modeFreq,v);
    std::vector<double>modes;for(auto [k,v]:hist)if(v==modeFreq)modes.push_back(k*o.modeBin);
    out<<"================================\nFINAL STATISTICS\n================================\n"
       <<"Mean: "<<fmtDouble(mean)<<"\nSample std dev: "<<fmtDouble(sd)<<"\nMedian: "<<fmtDouble(median)
       <<"\nMinimum: "<<fmtDouble(sorted.front())<<"\nMaximum: "<<fmtDouble(sorted.back())
       <<"\nMode (rounded to nearest "<<o.modeBin<<"): [";
    for(size_t i=0;i<modes.size();++i)out<<(i?", ":"")<<modes[i];
    out<<"]\nMode frequency: "<<modeFreq<<"\nLowest trial: "<<lowestTrial
       <<"\nLowest trial best input mask: "<<decodeMask(lowestBest.a,p)
       <<"\nLowest trial best output mask: "<<decodeMask(lowestBest.b,p)
       <<"\nAll Walsh maxima: [";
    for(size_t i=0;i<values.size();++i)out<<(i?", ":"")<<fmtDouble(values[i]);
    out<<"]\nTotal elapsed: "<<fmtDouble(since(started),3)<<" seconds\nLowest mapping: "<<o.bestMap<<"\n\nLowest trial permutations:\n"<<permsText(lowestPerms);
    printf("FINAL mean=%.9f median=%.9f minimum=%.9f maximum=%.9f lowest_trial=%d report=%s\n",mean,median,lowest,sorted.back(),lowestTrial,o.output.c_str());
}
void doSearch(const UnifiedOptions&o,const Params&p){
    auto matrix=makeMatrix(p);std::mt19937_64 rng(o.seed);
    std::vector<uint32_t>map(p.n),packed(p.q==47?p.n:0);
    auto sampled=reps(p);std::shuffle(sampled.begin(),sampled.end(),rng);sampled.resize(std::min((size_t)o.sampleMasks,sampled.size()));
    UnifiedGPU gpu(p,o.batch);
    std::ofstream out(o.output);if(!out)throw std::runtime_error("Cannot open output report");
    out<<"Walsh Preliminary-Sampling Search\nq="<<p.q<<" s="<<p.s<<" trials="<<o.trials<<" seed="<<o.seed<<" sample_masks="<<sampled.size()<<"\nSampled masks: [";
    for(size_t i=0;i<sampled.size();++i)out<<(i?", ":"")<<sampled[i];out<<"]\n";
    double bestSample=INFINITY;DynamicPermutations bestPerms;
    int improvements=0,aborted=0,fully=0;uint64_t totalSpectra=0;
    auto started=std::chrono::steady_clock::now();
    for(int trial=1;trial<=o.trials;++trial){
        auto perms=makeRandomPerms(rng,p);makeMapping(p,matrix,perms,map,packed);
        gpu.setMap(p.q==47?packed:map);
        auto e=gpu.evaluate(sampled,bestSample);totalSpectra+=e.masks;
        if(e.aborted)++aborted;else ++fully;
        double w=sqrt((double)e.best.sq);
        if(!e.aborted&&w<bestSample){bestSample=w;bestPerms=perms;++improvements;saveMap(o.bestMap,map);
            out<<"\nIMPROVEMENT "<<improvements<<" trial="<<trial<<" sampled_Wmax="<<fmtDouble(w)<<" a="<<decodeMask(e.best.a,p)<<" b="<<decodeMask(e.best.b,p)<<"\n"<<permsText(perms);out.flush();
            printf("IMPROVEMENT %d trial=%d sampled_Wmax=%.9f\n",improvements,trial,w);fflush(stdout);
        }
        if(trial%100==0||trial==o.trials){printf("[%d/%d] best_sampled=%.9f aborted=%d fully_sampled=%d spectra=%llu elapsed=%.1fs\n",trial,o.trials,bestSample,aborted,fully,(unsigned long long)totalSpectra,since(started));fflush(stdout);}
    }
    double searchSeconds=since(started);
    if(improvements==0)throw std::runtime_error("No surviving candidate");
    printf("Sampling done. Full verification of selected winner...\n");
    makeMapping(p,matrix,bestPerms,map,packed);gpu.setMap(p.q==47?packed:map);
    auto fullMasks=reps(p);auto exact=gpu.evaluate(fullMasks,INFINITY,o.progress);
    double exactW=sqrt((double)exact.best.sq);
    out<<"\nFINAL sampled_Wmax="<<fmtDouble(bestSample)<<" exact_Wmax="<<fmtDouble(exactW)
       <<" exact_a="<<exact.best.a<<" exact_b="<<exact.best.b<<"\n"
       <<"Exact input mask: "<<decodeMask(exact.best.a,p)<<"\nExact output mask: "<<decodeMask(exact.best.b,p)<<"\n"
       <<"improvements="<<improvements<<" aborted="<<aborted<<" fully_sampled="<<fully<<" sampled_mask_spectra="<<totalSpectra
       <<" search_seconds="<<fmtDouble(searchSeconds,3)<<" verify_seconds="<<fmtDouble(exact.seconds,3)<<"\n"<<permsText(bestPerms);
    if(o.verify){double cpu=checkCPU(map,exact.best.a,exact.best.b,p);out<<"CPU Float64 winner check: "<<fmtDouble(cpu)<<"\n";
        printf("WINNER_CHECK cpu_f64=%.12f gpu_f32=%.12f relative_error=%.8g\n",cpu,exactW,std::abs(cpu-exactW)/std::max(cpu,1e-30));}
    out.flush();
    printf("FINAL sampled_Wmax=%.12f exact_Wmax=%.12f a=%s b=%s\n",bestSample,exactW,decodeMask(exact.best.a,p).c_str(),decodeMask(exact.best.b,p).c_str());
    printf("SEARCH improvements=%d aborted=%d fully_sampled=%d sampled_mask_spectra=%llu search=%.2fs verify=%.2fs\n",improvements,aborted,fully,(unsigned long long)totalSpectra,searchSeconds,exact.seconds);
    printf("Best mapping: %s | Report: %s\n",o.bestMap.c_str(),o.output.c_str());
}
int main(int argc,char**argv){try{
    auto o=parseUnified(argc,argv);auto p=makeParams(o.q,o.s);
    int id;CUDA_OK(cudaGetDevice(&id));cudaDeviceProp prop{};CUDA_OK(cudaGetDeviceProperties(&prop,id));
    printf("Device: %s | GF(%d)^%d | N=%d | masks=%d | backend=%s\n",prop.name,p.q,p.s,p.n,p.total,p.q==47?"specialized FFT46 twiddle-grid":"mixed-radix Rader");
    printf("Seed=%llu batch=%d\n",(unsigned long long)o.seed,o.batch);
    if(o.command=="stats")doStats(o,p);else doSearch(o,p);
    CUDA_OK(cudaDeviceSynchronize());return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR: %s\n",e.what());return 1;}}
