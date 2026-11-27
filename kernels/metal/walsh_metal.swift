import Foundation
import Metal

// DFT23 twiddle-grid experiment based on rotated phase-fused paired DFT23.
// Fast GPU verifier of max_{a, b != 0} |W_F(a,b)| for F: GF(p)^s -> GF(p)^s.
// Input: N little-endian UInt32 entries mapping[x] = base-p encoded F(x),
// most significant coordinate first (same as walsh_export_mapping.rs).
//
// Build: swiftc -O -g -framework Metal kernels/metal/walsh_metal.swift -o walsh_metal
// Run:   ./walsh_metal stats|search|linear-test --q 11 --s 4 [--trials 100] [--batch 16] ...
//
// For p=47, optimized kernels use precomputed DFT twiddles, no GPU trig,
// p=47 specialization, packed output digits, kernel fusion and GPU reduction.
// All results use Float32 on GPU. Independent winner check uses Float64 CPU.

let metalSource = #"""
#include <metal_stdlib>
using namespace metal;

struct Config {
    uint n, p, s, packedB;
    uint b, stride, groups, slot;
};
struct Partial { float squared; uint a; };

// Mapping entries are packed as up to four base-p digits in four bytes.
// For p=47, s=4, all output symbols fit in 8 bits.
kernel void phase_packed(device const uint *packed [[buffer(0)]],
                         device float2 *out [[buffer(1)]],
                         constant float2 *roots [[buffer(2)]],
                         constant Config &c [[buffer(3)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= c.n) return;
    uint y = packed[id];
    uint b = c.packedB;
    uint sum = (y & 255u) * (b & 255u);
    if (c.s > 1u) sum += ((y >> 8u) & 255u) * ((b >> 8u) & 255u);
    if (c.s > 2u) sum += ((y >> 16u) & 255u) * ((b >> 16u) & 255u);
    if (c.s > 3u) sum += ((y >> 24u) & 255u) * ((b >> 24u) & 255u);
    out[id] = roots[sum % c.p];
}

// Fallback for arbitrary odd prime p / s (within mapping size constraints).
kernel void phase_generic(device const uint *mapping [[buffer(0)]],
                          device float2 *out [[buffer(1)]],
                          constant float2 *roots [[buffer(2)]],
                          constant Config &c [[buffer(3)]],
                          uint id [[thread_position_in_grid]]) {
    if (id >= c.n) return;
    uint y = mapping[id], b = c.b, sum = 0u;
    for (uint i=0; i<c.s; ++i) {
        sum += (y % c.p) * (b % c.p);
        y /= c.p;
        b /= c.p;
    }
    out[id] = roots[sum % c.p];
}

inline float2 multiply_add(float2 acc, float2 z, float2 w) {
    return float2(fma(z.x, w.x, fma(-z.y, w.y, acc.x)),
                  fma(z.x, w.y, fma( z.y, w.x, acc.y)));
}

// Generic p-point direct DFT using precomputed twiddle table T[k*p+j].
// This is also the low-overhead, coalesced scalar kernel for p=47.
kernel void axis_precomputed(device const float2 *src [[buffer(0)]],
                             device float2 *dst [[buffer(1)]],
                             constant float2 *tw [[buffer(2)]],
                             constant Config &c [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= c.n) return;
    uint k = (id / c.stride) % c.p;
    uint base = id - k * c.stride;
    uint offset = k * c.p;
    float2 acc = float2(0.0f);
    for (uint j=0; j<c.p; ++j)
        acc = multiply_add(acc, src[base + j*c.stride], tw[offset+j]);
    dst[id] = acc;
}

// Specialization: the modulus and loop length are compile-time constants.
kernel void axis47(device const float2 *src [[buffer(0)]],
                   device float2 *dst [[buffer(1)]],
                   constant float2 *tw [[buffer(2)]],
                   constant Config &c [[buffer(3)]],
                   uint id [[thread_position_in_grid]]) {
    if (id >= c.n) return;
    const uint k = (id / c.stride) % 47u;
    const uint base = id - k*c.stride;
    const uint offset = k*47u;
    float2 acc = float2(0.0f);
    for (uint j=0u; j<47u; ++j)
        acc = multiply_add(acc, src[base+j*c.stride], tw[offset+j]);
    dst[id] = acc;
}

// Four independent 47-point lines per 256-thread group. Stage-local
// on-chip input reuse removes repeated global loads (but may hurt coalescing
// on highly strided axes; benchmark mode=tile-first vs tile-all).
kernel void axis47_tiled(device const float2 *src [[buffer(0)]],
                         device float2 *dst [[buffer(1)]],
                         constant float2 *tw [[buffer(2)]],
                         constant Config &c [[buffer(3)]],
                         uint lid [[thread_index_in_threadgroup]],
                         uint gid [[threadgroup_position_in_grid]]) {
    threadgroup float2 local[256];
    uint lane = lid & 63u;
    uint lineInGroup = lid >> 6u;
    uint line = gid*4u + lineInGroup;
    uint lines = c.n / 47u;
    uint base = 0u;
    bool valid = (line < lines && lane < 47u);
    if (valid) {
        base = (line / c.stride)*(47u*c.stride) + line % c.stride;
        local[lid] = src[base + lane*c.stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
        float2 acc = float2(0.0f);
        uint offset = lane*47u;
        uint row = lid & ~63u;
        for (uint j=0u; j<47u; ++j)
            acc = multiply_add(acc, local[row+j], tw[offset+j]);
        dst[base+lane*c.stride] = acc;
    }
}

// Final axis also computes the 256-element group maximum. No full last-axis
// output is written to device memory. This is the most useful fusion here.
kernel void axis_final(device const float2 *src [[buffer(0)]],
                       device Partial *partial [[buffer(1)]],
                       constant float2 *tw [[buffer(2)]],
                       constant Config &c [[buffer(3)]],
                       uint lid [[thread_index_in_threadgroup]],
                       uint gid [[threadgroup_position_in_grid]],
                       uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup float values[256];
    threadgroup uint indices[256];
    uint id = gid*256u + lid;
    float sq = -1.0f;
    if (id < c.n) {
        uint k = (id / c.stride) % c.p;
        uint base = id - k*c.stride;
        uint offset = k*c.p;
        float2 acc = float2(0.0f);
        for (uint j=0u; j<c.p; ++j)
            acc = multiply_add(acc, src[base+j*c.stride], tw[offset+j]);
        sq = fma(acc.x, acc.x, acc.y*acc.y);
    }
    // SIMD-group reductions use hardware collectives; only eight values
    // normally cross SIMD groups (M4 width 32). One barrier instead of eight.
    float simdBest=simd_max(sq);
    uint simdA=simd_min((sq==simdBest) ? id : 0xffffffffu);
    uint lane=lid%simdWidth, group=lid/simdWidth;
    if (lane==0u) {values[group]=simdBest;indices[group]=simdA;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid==0u) {
        float best=-1.0f;uint a=0xffffffffu;
        for (uint i=0u;i<256u/simdWidth;++i) {
            float v=values[i];uint candidate=indices[i];
            if (v>best || (v==best && candidate<a)) {best=v;a=candidate;}
        }
        partial[gid]=Partial{best,a};
    }
}

kernel void axis47_final(device const float2 *src [[buffer(0)]],
                         device Partial *partial [[buffer(1)]],
                         constant float2 *tw [[buffer(2)]],
                         constant Config &c [[buffer(3)]],
                         uint lid [[thread_index_in_threadgroup]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup float values[256];
    threadgroup uint indices[256];
    uint id = gid*256u+lid;
    float sq=-1.0f;
    if (id < c.n) {
        uint k=(id/c.stride)%47u;
        uint base=id-k*c.stride;
        uint offset=k*47u;
        float2 acc=float2(0.0f);
        for (uint j=0u; j<47u; ++j)
            acc=multiply_add(acc,src[base+j*c.stride],tw[offset+j]);
        sq=fma(acc.x,acc.x,acc.y*acc.y);
    }
    // SIMD-group reductions use hardware collectives; only eight values
    // normally cross SIMD groups (M4 width 32). One barrier instead of eight.
    float simdBest=simd_max(sq);
    uint simdA=simd_min((sq==simdBest) ? id : 0xffffffffu);
    uint lane=lid%simdWidth, group=lid/simdWidth;
    if (lane==0u) {values[group]=simdBest;indices[group]=simdA;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid==0u) {
        float best=-1.0f;uint a=0xffffffffu;
        for (uint i=0u;i<256u/simdWidth;++i) {
            float v=values[i];uint candidate=indices[i];
            if (v>best || (v==best && candidate<a)) {best=v;a=candidate;}
        }
        partial[gid]=Partial{best,a};
    }
}

// Device-side second-stage reduction: one result per output mask, eliminating
// CPU scans of ~19,000 partials and most CPU/GPU synchronization.
kernel void reduce_partial(device const Partial *partials [[buffer(0)]],
                           device Partial *results [[buffer(1)]],
                           constant Config &c [[buffer(2)]],
                           uint lid [[thread_index_in_threadgroup]],
                           uint simdWidth [[threads_per_simdgroup]]) {
    threadgroup float values[256];
    threadgroup uint indices[256];
    float best=-1.0f;
    uint bestA=0xffffffffu;
    for (uint i=lid; i<c.groups; i+=256u) {
        Partial v=partials[i];
        if (v.squared>best || (v.squared==best && v.a<bestA)) {
            best=v.squared; bestA=v.a;
        }
    }
    float simdBest=simd_max(best);
    uint simdA=simd_min((best==simdBest) ? bestA : 0xffffffffu);
    uint lane=lid%simdWidth, group=lid/simdWidth;
    if (lane==0u) { values[group]=simdBest; indices[group]=simdA; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid==0u) {
        float globalBest=-1.0f;uint globalA=0xffffffffu;
        for (uint i=0u;i<256u/simdWidth;++i) {
            float v=values[i];uint candidate=indices[i];
            if (v>globalBest || (v==globalBest && candidate<globalA)) {
                globalBest=v;globalA=candidate;
            }
        }
        results[c.slot]=Partial{globalBest,globalA};
    }
}

// Rader 47-point transform using a 46-point cyclic convolution.
// The 46-point FFT uses radix 2 x 23. One GPU thread owns a whole
// 47-element line, allowing an independent algorithmic comparison.
inline float2 cmul47(float2 a, float2 b) {
    return float2(fma(a.x,b.x,-a.y*b.y),fma(a.x,b.y,a.y*b.x));
}
// Pair-symmetric 23-point DFT. The 23 input values are split into
// x[n] + x[23-n] and x[n] - x[23-n]. For k=1..11, compute k and 23-k
// together. Preserves Float32 and the original FFT46 output layout.
inline void dft23_pair(thread const float2 *v,
                       uint parity,
                       constant float2 *tw23,
                       constant float2 *tw46,
                       bool inverse,
                       thread float2 *stage) {
    float2 dc = v[parity];
    for (uint n=1u; n<=11u; ++n)
        dc += v[parity+2u*n] + v[parity+2u*(23u-n)];
    stage[parity*23u] = dc;

    for (uint k=1u; k<=11u; ++k) {
        float2 plus = v[parity];
        float2 minus = v[parity];
        for (uint n=1u; n<=11u; ++n) {
            float2 a = v[parity+2u*n];
            float2 b = v[parity+2u*(23u-n)];
            float2 sum = a+b;
            float2 dif = a-b;
            float2 w = tw23[k*23u+n];
            float sine = inverse ? -w.y : w.y;
            // w.real*(a+b) +/- i*w.imag*(a-b)
            float2 even = sum*w.x;
            float2 odd = float2(-dif.y*sine,dif.x*sine);
            plus += even+odd;
            minus += even-odd;
        }
        // The radix-2 DIT stage has a twiddle for parity 1.
        float2 wk = tw46[(k*parity)%46u];
        float2 wr = tw46[((23u-k)*parity)%46u];
        if (inverse) {wk.y=-wk.y;wr.y=-wr.y;}
        stage[parity*23u+k]=cmul47(plus,wk);
        stage[parity*23u+23u-k]=cmul47(minus,wr);
    }
}

inline void fft46(thread float2 *v, constant float2 *tw23, constant float2 *tw46, bool inverse) {
    // Same radix 2 x 23 Cooley-Tukey decomposition as baseline.
    float2 stage[46];
    dft23_pair(v,0u,tw23,tw46,inverse,stage);
    dft23_pair(v,1u,tw23,tw46,inverse,stage);
    for (uint k2=0u;k2<23u;++k2) {
        float2 a=stage[k2], b=stage[23u+k2];
        v[k2]=a+b;
        v[23u+k2]=a-b;
    }
    if (inverse) for(uint i=0u;i<46u;++i) v[i]*=(1.0f/46.0f);
}

kernel void axis47_rader(device const float2 *src [[buffer(0)]],
                         device float2 *dst [[buffer(1)]],
                         constant float2 *raderH [[buffer(2)]],
                         constant uint *powers [[buffer(3)]],
                         constant float2 *tw23 [[buffer(4)]],
                         constant float2 *tw46 [[buffer(5)]],
                         constant Config &c [[buffer(6)]],
                         uint line [[thread_position_in_grid]]) {
    uint lineCount=c.n/47u;
    if(line>=lineCount) return;
    uint base=(line/c.stride)*(47u*c.stride)+(line%c.stride);
    float2 v[46];
    float2 dc=src[base];
    for(uint i=0u;i<46u;++i) {
        float2 z=src[base+powers[i]*c.stride];
        v[i]=z;
        dc+=z;
    }
    fft46(v,tw23,tw46,false);
    for(uint i=0u;i<46u;++i) v[i]=cmul47(v[i],raderH[i]);
    fft46(v,tw23,tw46,true);
    float2 x0=src[base];
    dst[base]=dc;
    for(uint l=0u;l<46u;++l) {
        uint index=powers[(46u-l)%46u];
        dst[base+index*c.stride]=x0+v[l];
    }
}

// Fuse packed phase generation with the first (stride=1) Rader axis.
// This avoids the full 39 MB complex phase buffer write/read.
// Applies only to the p=47 packed representation and Rader-fused mode.
inline float2 packed_phase_at(device const uint *packed,
                              constant float2 *roots,
                              constant Config &c,
                              uint index) {
    uint y = packed[index];
    uint b = c.packedB;
    uint sum = (y & 255u) * (b & 255u);
    if (c.s > 1u) sum += ((y >> 8u) & 255u) * ((b >> 8u) & 255u);
    if (c.s > 2u) sum += ((y >> 16u) & 255u) * ((b >> 16u) & 255u);
    if (c.s > 3u) sum += ((y >> 24u) & 255u) * ((b >> 24u) & 255u);
    return roots[sum % c.p];
}

kernel void axis47_rader_phase_fused(device const uint *packed [[buffer(0)]],
                                     device float2 *dst [[buffer(1)]],
                                     constant float2 *roots [[buffer(2)]],
                                     constant float2 *raderH [[buffer(3)]],
                                     constant uint *powers [[buffer(4)]],
                                     constant float2 *tw23 [[buffer(5)]],
                                     constant float2 *tw46 [[buffer(6)]],
                                     constant Config &c [[buffer(7)]],
                                     uint line [[thread_position_in_grid]]) {
    uint lineCount = c.n / 47u;
    if (line >= lineCount) return;
    // First axis only: c.stride == 1, so each 47-element line is contiguous.
    uint base = line * 47u;
    float2 v[46];
    float2 x0 = packed_phase_at(packed, roots, c, base);
    float2 dc = x0;
    for (uint i=0u; i<46u; ++i) {
        float2 z = packed_phase_at(packed, roots, c, base + powers[i]);
        v[i] = z;
        dc += z;
    }
    fft46(v, tw23, tw46, false);
    for (uint i=0u; i<46u; ++i) v[i] = cmul47(v[i], raderH[i]);
    fft46(v, tw23, tw46, true);
    dst[base] = dc;
    for (uint l=0u; l<46u; ++l) {
        uint index = powers[(46u-l)%46u];
        dst[base + index] = x0 + v[l];
    }
}

// Fused Rader final axis: one thread handles one full 47-point line.
// No full final transform buffer: retain the best coefficient per line,
// then reduce 128 lines per threadgroup into one Partial.
kernel void axis47_rader_final(device const float2 *src [[buffer(0)]],
                               device Partial *partial [[buffer(1)]],
                               constant float2 *raderH [[buffer(2)]],
                               constant uint *powers [[buffer(3)]],
                               constant float2 *tw23 [[buffer(4)]],
                               constant float2 *tw46 [[buffer(5)]],
                               constant Config &c [[buffer(6)]],
                               uint lid [[thread_index_in_threadgroup]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint simdWidth [[threads_per_simdgroup]]) {
    constexpr uint TG = 128u;
    uint line = gid*TG + lid;
    uint lineCount = c.n/47u;
    float bestSq = -1.0f;
    uint bestA = 0xffffffffu;
    if (line < lineCount) {
        uint base=(line/c.stride)*(47u*c.stride)+(line%c.stride);
        float2 v[46];
        float2 x0=src[base];
        float2 dc=x0;
        for (uint i=0u;i<46u;++i) {
            float2 z=src[base+powers[i]*c.stride];
            v[i]=z;
            dc+=z;
        }
        fft46(v,tw23,tw46,false);
        for(uint i=0u;i<46u;++i) v[i]=cmul47(v[i],raderH[i]);
        fft46(v,tw23,tw46,true);
        bestSq=fma(dc.x,dc.x,dc.y*dc.y);
        bestA=base;
        for(uint l=0u;l<46u;++l) {
            uint index=powers[(46u-l)%46u];
            uint a=base+index*c.stride;
            float2 z=x0+v[l];
            float sq=fma(z.x,z.x,z.y*z.y);
            if(sq>bestSq || (sq==bestSq && a<bestA)) {
                bestSq=sq;
                bestA=a;
            }
        }
    }
    threadgroup float values[4];
    threadgroup uint indices[4];
    float simdBest=simd_max(bestSq);
    uint simdA=simd_min((bestSq==simdBest) ? bestA : 0xffffffffu);
    uint lane=lid%simdWidth, group=lid/simdWidth;
    if(lane==0u) {values[group]=simdBest; indices[group]=simdA;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lid==0u) {
        float groupBest=-1.0f;
        uint groupA=0xffffffffu;
        for(uint i=0u;i<TG/simdWidth;++i) {
            float sq=values[i];
            if(sq>groupBest || (sq==groupBest && indices[i]<groupA)) {
                groupBest=sq;
                groupA=indices[i];
            }
        }
        partial[gid]=Partial{groupBest,groupA};
    }
}

// Rotating layout experiment: after each of the first three axes,
// map physical index (line*47 + k) -> (line + k*(N/47)).
// Thus the next axis is contiguous, but stores are strided.
kernel void axis47_rader_rotated(device const float2 *src [[buffer(0)]],
                         device float2 *dst [[buffer(1)]],
                         constant float2 *raderH [[buffer(2)]],
                         constant uint *powers [[buffer(3)]],
                         constant float2 *tw23 [[buffer(4)]],
                         constant float2 *tw46 [[buffer(5)]],
                         constant Config &c [[buffer(6)]],
                         uint line [[thread_position_in_grid]]) {
    uint lineCount=c.n/47u;
    if(line>=lineCount) return;
    uint base=line*47u;
    float2 v[46];
    float2 dc=src[base];
    for(uint i=0u;i<46u;++i) {
        float2 z=src[base+powers[i]];
        v[i]=z;
        dc+=z;
    }
    fft46(v,tw23,tw46,false);
    for(uint i=0u;i<46u;++i) v[i]=cmul47(v[i],raderH[i]);
    fft46(v,tw23,tw46,true);
    float2 x0=src[base];
    dst[line]=dc;
    for(uint l=0u;l<46u;++l) {
        uint index=powers[(46u-l)%46u];
        dst[line+index*lineCount]=x0+v[l];
    }
}


// Experimental tiled-load variant for the two middle axes.
// Each 32-thread group owns 32 contiguous 47-element input lines.
// Global input loads are contiguous across the SIMD group, then
// each thread computes its own 47-point Rader FFT from shared memory.
// Output layout is identical to axis47_rader_rotated.
kernel void axis47_rader_rotated_tiled(device const float2 *src [[buffer(0)]],
                         device float2 *dst [[buffer(1)]],
                         constant float2 *raderH [[buffer(2)]],
                         constant uint *powers [[buffer(3)]],
                         constant float2 *tw23 [[buffer(4)]],
                         constant float2 *tw46 [[buffer(5)]],
                         constant Config &c [[buffer(6)]],
                         uint lid [[thread_index_in_threadgroup]],
                         uint gid [[threadgroup_position_in_grid]]) {
    constexpr uint TG=32u;
    constexpr uint P=47u;
    uint lineCount=c.n/P;
    uint firstLine=gid*TG;
    uint line=firstLine+lid;
    // 32*47*8 = 12,032 bytes of threadgroup storage.
    threadgroup float2 tile[TG*P];
    uint available=min(TG, lineCount-firstLine);
    uint total=available*P;
    for(uint offset=lid;offset<total;offset+=TG) {
        tile[offset]=src[firstLine*P+offset];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(line>=lineCount) return;
    uint base=lid*P;
    float2 v[46];
    float2 x0=tile[base];
    float2 dc=x0;
    for(uint i=0u;i<46u;++i) {
        float2 z=tile[base+powers[i]];
        v[i]=z;
        dc+=z;
    }
    fft46(v,tw23,tw46,false);
    for(uint i=0u;i<46u;++i) v[i]=cmul47(v[i],raderH[i]);
    fft46(v,tw23,tw46,true);
    dst[line]=dc;
    for(uint l=0u;l<46u;++l) {
        uint index=powers[(46u-l)%46u];
        dst[line+index*lineCount]=x0+v[l];
    }
}


kernel void axis47_rader_phase_rotated(device const uint *packed [[buffer(0)]],
                                     device float2 *dst [[buffer(1)]],
                                     constant float2 *roots [[buffer(2)]],
                                     constant float2 *raderH [[buffer(3)]],
                                     constant uint *powers [[buffer(4)]],
                                     constant float2 *tw23 [[buffer(5)]],
                                     constant float2 *tw46 [[buffer(6)]],
                                     constant Config &c [[buffer(7)]],
                                     uint line [[thread_position_in_grid]]) {
    uint lineCount = c.n / 47u;
    if (line >= lineCount) return;
    // First axis only: c.stride == 1, so each 47-element line is contiguous.
    uint base = line * 47u;
    float2 v[46];
    float2 x0 = packed_phase_at(packed, roots, c, base);
    float2 dc = x0;
    for (uint i=0u; i<46u; ++i) {
        float2 z = packed_phase_at(packed, roots, c, base + powers[i]);
        v[i] = z;
        dc += z;
    }
    fft46(v, tw23, tw46, false);
    for (uint i=0u; i<46u; ++i) v[i] = cmul47(v[i], raderH[i]);
    fft46(v, tw23, tw46, true);
    dst[line] = dc;
    for (uint l=0u; l<46u; ++l) {
        uint index = powers[(46u-l)%46u];
        dst[line + index * lineCount] = x0 + v[l];
    }
}


kernel void axis47_rader_final_rotated(device const float2 *src [[buffer(0)]],
                               device Partial *partial [[buffer(1)]],
                               constant float2 *raderH [[buffer(2)]],
                               constant uint *powers [[buffer(3)]],
                               constant float2 *tw23 [[buffer(4)]],
                               constant float2 *tw46 [[buffer(5)]],
                               constant Config &c [[buffer(6)]],
                               uint lid [[thread_index_in_threadgroup]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint simdWidth [[threads_per_simdgroup]]) {
    constexpr uint TG = 128u;
    uint line = gid*TG + lid;
    uint lineCount = c.n/47u;
    float bestSq = -1.0f;
    uint bestA = 0xffffffffu;
    if (line < lineCount) {
        uint base=line*47u;
        float2 v[46];
        float2 x0=src[base];
        float2 dc=x0;
        for (uint i=0u;i<46u;++i) {
            float2 z=src[base+powers[i]];
            v[i]=z;
            dc+=z;
        }
        fft46(v,tw23,tw46,false);
        for(uint i=0u;i<46u;++i) v[i]=cmul47(v[i],raderH[i]);
        fft46(v,tw23,tw46,true);
        bestSq=fma(dc.x,dc.x,dc.y*dc.y);
        bestA=(base/47u)+(base%47u)*lineCount;
        for(uint l=0u;l<46u;++l) {
            uint index=powers[(46u-l)%46u];
            uint physical=base+index;
            uint a=(physical/47u)+(physical%47u)*lineCount;
            float2 z=x0+v[l];
            float sq=fma(z.x,z.x,z.y*z.y);
            if(sq>bestSq || (sq==bestSq && a<bestA)) {
                bestSq=sq;
                bestA=a;
            }
        }
    }
    threadgroup float values[4];
    threadgroup uint indices[4];
    float simdBest=simd_max(bestSq);
    uint simdA=simd_min((bestSq==simdBest) ? bestA : 0xffffffffu);
    uint lane=lid%simdWidth, group=lid/simdWidth;
    if(lane==0u) {values[group]=simdBest; indices[group]=simdA;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lid==0u) {
        float groupBest=-1.0f;
        uint groupA=0xffffffffu;
        for(uint i=0u;i<TG/simdWidth;++i) {
            float sq=values[i];
            if(sq>groupBest || (sq==groupBest && indices[i]<groupA)) {
                groupBest=sq;
                groupA=indices[i];
            }
        }
        partial[gid]=Partial{groupBest,groupA};
    }
}


// --- General prime-field Rader FFT backends (11,13,17,31,43,257) ---
// One thread handles one complete q-point line. Stage-specific FFT twiddles
// and radix butterfly factors are pre-expanded on the CPU.
struct MixedStage { uint radix; uint span; uint twOffset; uint butterflyOffset; };

inline float2 mulMixed(float2 a, float2 b) {
    return float2(fma(a.x,b.x,-a.y*b.y), fma(a.x,b.y,a.y*b.x));
}

template<uint L>
inline void mixedFFT(thread float2 (&v)[L],
                     constant uint *perm,
                     constant MixedStage *stages,
                     constant float2 *stageTw,
                     constant float2 *butterfly,
                     uint stageCount, bool inverse) {
    float2 reordered[L];
    for (uint i=0u;i<L;++i) reordered[i]=v[perm[i]];
    for (uint i=0u;i<L;++i) v[i]=reordered[i];
    for (uint st=0u;st<stageCount;++st) {
        MixedStage desc=stages[st];
        uint r=desc.radix, m=desc.span, size=m*r;
        for (uint base=0u;base<L;base+=size) {
            for (uint k=0u;k<m;++k) {
                float2 items[7], outs[7];
                for (uint j=0u;j<r;++j) {
                    float2 w=stageTw[desc.twOffset+j*m+k];
                    if (inverse) w.y=-w.y;
                    items[j]=mulMixed(v[base+j*m+k],w);
                }
                for (uint l=0u;l<r;++l) {
                    float2 sum=float2(0.0f);
                    for (uint j=0u;j<r;++j) {
                        float2 w=butterfly[desc.butterflyOffset+j*r+l];
                        if (inverse) w.y=-w.y;
                        sum+=mulMixed(items[j],w);
                    }
                    outs[l]=sum;
                }
                for (uint l=0u;l<r;++l) v[base+l*m+k]=outs[l];
            }
        }
    }
    if (inverse) for (uint i=0u;i<L;++i) v[i]*=1.0f/float(L);
}

inline float2 generalPhaseAt(device const uint *mapping, constant float2 *roots,
                             constant Config &c, uint index) {
    if (c.p <= 255u && c.s <= 4u) return packed_phase_at(mapping,roots,c,index);
    uint y=mapping[index], b=c.b, sum=0u;
    for (uint i=0u;i<c.s;++i) {sum+=(y%c.p)*(b%c.p);y/=c.p;b/=c.p;}
    return roots[sum%c.p];
}

template<uint P>
inline void raderTransform(thread float2 (&v)[P-1u],
                           constant float2 *hFreq, constant uint *perm,
                           constant MixedStage *stages,
                           constant float2 *stageTw,
                           constant float2 *butterfly,
                           uint stageCount) {
    mixedFFT<P-1u>(v,perm,stages,stageTw,butterfly,stageCount,false);
    for (uint i=0u;i<P-1u;++i) v[i]=mulMixed(v[i],hFreq[i]);
    mixedFFT<P-1u>(v,perm,stages,stageTw,butterfly,stageCount,true);
}

template<uint P>
inline void generalPhaseKernel(device const uint *mapping,
                               device float2 *dst,
                               constant float2 *roots,
                               constant float2 *hFreq,
                               constant uint *powers,
                               constant uint *perm,
                               constant MixedStage *stages,
                               constant float2 *stageTw,
                               constant float2 *butterfly,
                               constant Config &c, uint line) {
    constexpr uint L=P-1u;
    uint lineCount=c.n/P;
    if (line>=lineCount) return;
    uint base=line*P;
    float2 v[L];
    float2 x0=generalPhaseAt(mapping,roots,c,base);
    float2 dc=x0;
    for (uint i=0u;i<L;++i) {
        float2 z=generalPhaseAt(mapping,roots,c,base+powers[i]);
        v[i]=z;dc+=z;
    }
    raderTransform<P>(v,hFreq,perm,stages,stageTw,butterfly,c.stride);
    dst[line]=dc;
    for (uint l=0u;l<L;++l) {
        uint index=powers[(L-l)%L];
        dst[line+index*lineCount]=x0+v[l];
    }
}

template<uint P>
inline void generalAxisKernel(device const float2 *src,
                              device float2 *dst,
                              constant float2 *hFreq,
                              constant uint *powers,
                              constant uint *perm,
                              constant MixedStage *stages,
                              constant float2 *stageTw,
                              constant float2 *butterfly,
                              constant Config &c,uint line) {
    constexpr uint L=P-1u;
    uint lineCount=c.n/P;
    if (line>=lineCount) return;
    uint base=line*P;
    float2 v[L];float2 x0=src[base],dc=x0;
    for (uint i=0u;i<L;++i) {float2 z=src[base+powers[i]];v[i]=z;dc+=z;}
    raderTransform<P>(v,hFreq,perm,stages,stageTw,butterfly,c.stride);
    dst[line]=dc;
    for (uint l=0u;l<L;++l) {
        uint index=powers[(L-l)%L];
        dst[line+index*lineCount]=x0+v[l];
    }
}

template<uint P>
inline void generalFinalKernel(device const float2 *src,
                               device Partial *partial,
                               constant float2 *hFreq,
                               constant uint *powers,
                               constant uint *perm,
                               constant MixedStage *stages,
                               constant float2 *stageTw,
                               constant float2 *butterfly,
                               constant Config &c,
                               uint line,
                               thread float &bestSq,thread uint &bestA) {
    constexpr uint L=P-1u;
    uint lineCount=c.n/P;
    bestSq=-1.0f;bestA=0xffffffffu;
    if (line<lineCount) {
        uint base=line*P;
        float2 v[L];float2 x0=src[base],dc=x0;
        for(uint i=0u;i<L;++i){float2 z=src[base+powers[i]];v[i]=z;dc+=z;}
        raderTransform<P>(v,hFreq,perm,stages,stageTw,butterfly,c.stride);
        bestSq=fma(dc.x,dc.x,dc.y*dc.y);
        bestA=line;
        for(uint l=0u;l<L;++l) {
            uint idx=powers[(L-l)%L];
            uint a=line+idx*lineCount;
            float2 z=x0+v[l];
            float sq=fma(z.x,z.x,z.y*z.y);
            if(sq>bestSq || (sq==bestSq && a<bestA)){bestSq=sq;bestA=a;}
        }
    }

}

#define DECLARE_MIXED_RADER(P) \
kernel void rader_phase_##P(device const uint *mapping [[buffer(0)]], \
    device float2 *dst [[buffer(1)]], constant float2 *roots [[buffer(2)]], \
    constant float2 *hFreq [[buffer(3)]], constant uint *powers [[buffer(4)]], \
    constant uint *perm [[buffer(5)]], constant MixedStage *stages [[buffer(6)]], \
    constant float2 *stageTw [[buffer(7)]], constant float2 *butterfly [[buffer(8)]], \
    constant Config &c [[buffer(9)]], uint line [[thread_position_in_grid]]) { \
    generalPhaseKernel<P>(mapping,dst,roots,hFreq,powers,perm,stages,stageTw,butterfly,c,line); \
} \
kernel void rader_axis_##P(device const float2 *src [[buffer(0)]], \
    device float2 *dst [[buffer(1)]], constant float2 *hFreq [[buffer(2)]], \
    constant uint *powers [[buffer(3)]], constant uint *perm [[buffer(4)]], \
    constant MixedStage *stages [[buffer(5)]], constant float2 *stageTw [[buffer(6)]], \
    constant float2 *butterfly [[buffer(7)]], constant Config &c [[buffer(8)]], \
    uint line [[thread_position_in_grid]]) { \
    generalAxisKernel<P>(src,dst,hFreq,powers,perm,stages,stageTw,butterfly,c,line); \
} \
kernel void rader_final_##P(device const float2 *src [[buffer(0)]], \
    device Partial *partial [[buffer(1)]], constant float2 *hFreq [[buffer(2)]], \
    constant uint *powers [[buffer(3)]], constant uint *perm [[buffer(4)]], \
    constant MixedStage *stages [[buffer(5)]], constant float2 *stageTw [[buffer(6)]], \
    constant float2 *butterfly [[buffer(7)]], constant Config &c [[buffer(8)]], \
    uint lid [[thread_index_in_threadgroup]],uint gid [[threadgroup_position_in_grid]], \
    uint simdWidth [[threads_per_simdgroup]]) { \
    constexpr uint TG=128u; \
    float bestSq=-1.0f;uint bestA=0xffffffffu; \
    generalFinalKernel<P>(src,partial,hFreq,powers,perm,stages,stageTw,butterfly,c,gid*TG+lid,bestSq,bestA); \
    threadgroup float values[4];threadgroup uint indices[4]; \
    float simdBest=simd_max(bestSq); \
    uint simdA=simd_min((bestSq==simdBest)?bestA:0xffffffffu); \
    uint lane=lid%simdWidth,group=lid/simdWidth; \
    if(lane==0u){values[group]=simdBest;indices[group]=simdA;} \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if(lid==0u) { \
        float groupBest=-1.0f;uint groupA=0xffffffffu; \
        for(uint i=0u;i<TG/simdWidth;++i) { \
            if(values[i]>groupBest || (values[i]==groupBest && indices[i]<groupA)) { \
                groupBest=values[i];groupA=indices[i]; \
            } \
        } \
        partial[gid]=Partial{groupBest,groupA}; \
    } \
}

DECLARE_MIXED_RADER(11)
DECLARE_MIXED_RADER(13)
DECLARE_MIXED_RADER(17)
DECLARE_MIXED_RADER(31)
DECLARE_MIXED_RADER(43)
DECLARE_MIXED_RADER(257)
#undef DECLARE_MIXED_RADER

"""#

struct Config {
    var n: UInt32
    var p: UInt32
    var s: UInt32
    var packedB: UInt32
    var b: UInt32
    var stride: UInt32
    var groups: UInt32
    var slot: UInt32
}
struct GPUResult { var squared: Float; var a: UInt32 }
enum Mode: String, CaseIterable { case scalar = "scalar", tileFirst = "tile-first", tileAll = "tile-all", rader = "rader", raderFused = "rader-fused", raderRotate = "rader-rotate", raderRotateTiled = "rader-rotate-tiled" }

func fail(_ message: String) -> Never {
    fputs("Error: \(message)\n", stderr)
    exit(1)
}
func negation(_ value: Int, p: Int, s: Int) -> Int {
    var b=value, result=0, place=1
    for _ in 0..<s {
        let digit=b%p
        result += (digit==0 ? 0 : p-digit)*place
        b /= p
        place *= p
    }
    return result
}
func decode(_ value: Int, p: Int, s: Int) -> [Int] {
    var x=value, digits=[Int](repeating:0,count:s)
    for i in (0..<s).reversed() { digits[i]=x%p; x /= p }
    return digits
}
func packedDigits(_ value: Int, p: Int, s: Int) -> UInt32 {
    let digits=decode(value,p:p,s:s)
    var packed:UInt32=0
    for (i,d) in digits.enumerated() { packed |= UInt32(d) << UInt32(8*i) }
    return packed
}
func isOddPrime(_ p: Int) -> Bool {
    if p<3 || p%2==0 {return false}
    if p>=9 {for d in 3...Int(Double(p).squareRoot()) where d%2==1 {if p%d==0 {return false}}}
    return true
}
func buffer(_ device:MTLDevice, _ bytes:Int, _ storage:MTLResourceOptions = .storageModePrivate) -> MTLBuffer {
    guard bytes>0, let result=device.makeBuffer(length:bytes,options:storage) else {fail("Cannot allocate \(bytes) bytes")}
    return result
}
func kernel(_ device:MTLDevice, _ library:MTLLibrary, _ name:String) -> MTLComputePipelineState {
    guard let fn=library.makeFunction(name:name) else {fail("No Metal kernel \(name)")}
    do {return try device.makeComputePipelineState(function:fn)}
    catch {fail("Could not compile \(name): \(error)")}
}
func encode(_ command:MTLCommandBuffer, _ pipe:MTLComputePipelineState,
            _ bindings:[MTLBuffer], _ config:inout Config,
            _ count:Int, threads:Int=256, tiled:Bool=false, label:String="") {
    guard let encoder=command.makeComputeCommandEncoder() else {fail("Compute encoder creation failed")}
    encoder.label = label.isEmpty ? (pipe.label ?? "Metal compute") : label
    encoder.setComputePipelineState(pipe)
    for (i,b) in bindings.enumerated() {encoder.setBuffer(b,offset:0,index:i)}
    encoder.setBytes(&config,length:MemoryLayout<Config>.stride,index:bindings.count)
    if tiled {
        // 4 independent lines per 256-thread group.
        let groupCount = (count+3)/4
        encoder.dispatchThreadgroups(MTLSize(width:groupCount,height:1,depth:1),
                                     threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
    } else {
        encoder.dispatchThreads(MTLSize(width:count,height:1,depth:1),
                                threadsPerThreadgroup:MTLSize(width:threads,height:1,depth:1))
    }
    encoder.endEncoding()
}

struct Best {
    var squared:Float = -1
    var a:Int = 0
    var b:Int = 0
    mutating func merge(_ candidate:GPUResult, b:Int) {
        let a=Int(candidate.a)
        if candidate.squared>squared ||
            (candidate.squared==squared && (b,a)<(self.b,self.a)) {
            self.squared=candidate.squared
            self.a=a
            self.b=b
        }
    }
}


struct MixedRadixStage {
    var radix:UInt32
    var span:UInt32
    var twOffset:UInt32
    var butterflyOffset:UInt32
}
func mixedRadices(for q:Int) -> [Int] {
    switch q {
    case 11:return [2,5]
    case 13:return [3,4]
    case 17:return [2,2,2,2]
    case 31:return [2,3,5]
    case 43:return [2,3,7]
    case 257:return Array(repeating:2,count:8)
    default:fail("No specialized mixed-radix transform for q=\(q)")
    }
}
func primitiveRoot(_ p:Int)->Int {
    var factors=[Int]()
    var residual=p-1, candidate=2
    while candidate*candidate<=residual {
        if residual%candidate == 0 {
            factors.append(candidate)
            while residual%candidate == 0 {residual/=candidate}
        }
        candidate+=1
    }
    if residual>1 {factors.append(residual)}
    func power(_ base:Int,_ exponent:Int)->Int {
        var a=base,n=exponent,r=1
        while n>0 {if n&1 != 0 {r=r*a%p};a=a*a%p;n >>= 1}
        return r
    }
    for g in 2..<p where factors.allSatisfy({power(g,(p-1)/$0) != 1}) {return g}
    fail("No primitive root for q=\(p)")
}

final class Verifier {
    let device:MTLDevice
    let queue:MTLCommandQueue
    let n:Int, p:Int, s:Int, batch:Int, groups:Int
    let mapping:MTLBuffer, tempA:MTLBuffer, tempB:MTLBuffer, roots:MTLBuffer, twiddles:MTLBuffer
    let partial:MTLBuffer, results:MTLBuffer
    let phasePipe:MTLComputePipelineState, scalarPipe:MTLComputePipelineState
    let tilePipe:MTLComputePipelineState, finalPipe:MTLComputePipelineState
    let reducePipe:MTLComputePipelineState
    let rotatePhasePipe:MTLComputePipelineState, rotateRaderPipe:MTLComputePipelineState, rotateTiledPipe:MTLComputePipelineState, rotateFinalPipe:MTLComputePipelineState
    let phaseRaderPipe:MTLComputePipelineState
    let raderPipe:MTLComputePipelineState, raderFinalPipe:MTLComputePipelineState, raderH:MTLBuffer, raderPowers:MTLBuffer, raderTw23:MTLBuffer, raderTw46:MTLBuffer
    let generalPhasePipe:MTLComputePipelineState?
    let generalAxisPipe:MTLComputePipelineState?
    let generalFinalPipe:MTLComputePipelineState?
    let generalH:MTLBuffer?,generalPowers:MTLBuffer?,generalPerm:MTLBuffer?
    let generalStages:MTLBuffer?,generalTw:MTLBuffer?,generalButterfly:MTLBuffer?
    let generalStageCount:Int
    let usePacking:Bool
    let captureURL:URL?
    var captureFinished=false

    init(device:MTLDevice, source:[UInt32], p:Int, s:Int, batch:Int, captureURL:URL?=nil) {
        self.device=device; self.n=source.count; self.p=p; self.s=s; self.batch=batch
        self.captureURL=captureURL
        groups=(n+255)/256
        usePacking=p<=255 && s<=4
        guard let queue=device.makeCommandQueue() else {fail("Cannot make Metal queue")}
        self.queue=queue
        let opts=MTLCompileOptions()
        opts.fastMathEnabled=true
        let library:MTLLibrary
        do {library=try device.makeLibrary(source:metalSource,options:opts)}
        catch {fail("Metal shader compilation error:\n\(error)")}
        phasePipe=kernel(device,library,usePacking ? "phase_packed":"phase_generic")
        scalarPipe=kernel(device,library,p==47 ? "axis47":"axis_precomputed")
        tilePipe=kernel(device,library,"axis47_tiled")
        finalPipe=kernel(device,library,p==47 ? "axis47_final":"axis_final")
        reducePipe=kernel(device,library,"reduce_partial")

        if p == 47 {
            generalPhasePipe=nil;generalAxisPipe=nil;generalFinalPipe=nil
        } else {
            generalPhasePipe=kernel(device,library,"rader_phase_\(p)")
            generalAxisPipe=kernel(device,library,"rader_axis_\(p)")
            generalFinalPipe=kernel(device,library,"rader_final_\(p)")
        }

        phaseRaderPipe=kernel(device,library,"axis47_rader_phase_fused")
        rotatePhasePipe=kernel(device,library,"axis47_rader_phase_rotated")
        rotateRaderPipe=kernel(device,library,"axis47_rader_rotated")
        rotateTiledPipe=kernel(device,library,"axis47_rader_rotated_tiled")
        rotateFinalPipe=kernel(device,library,"axis47_rader_final_rotated")
        raderPipe=kernel(device,library,"axis47_rader")
        raderFinalPipe=kernel(device,library,"axis47_rader_final")
        for pipe in [phasePipe,scalarPipe,tilePipe,finalPipe,reducePipe] {
            if pipe.maxTotalThreadsPerThreadgroup<256 {fail("Pipeline \(pipe.label ?? "?") supports fewer than 256 threads")}
        }

        // Pack output digits on the CPU once, reducing every per-mask GPU phase
        // evaluation to up to four byte-extractions, four products, and one mod.
        var words=source
        if usePacking {
            for i in 0..<n {words[i]=packedDigits(Int(source[i]),p:p,s:s)}
        }
        let byteCount = source.count * MemoryLayout<UInt32>.stride
        let staging=buffer(device,byteCount,.storageModeShared)
        words.withUnsafeBytes { raw in
            staging.contents().copyMemory(from: raw.baseAddress!, byteCount: byteCount)
        }
        mapping=buffer(device,n*4)
        guard let copy=queue.makeCommandBuffer(), let blit=copy.makeBlitCommandEncoder() else {fail("Blit creation failed")}
        blit.copy(from:staging,sourceOffset:0,to:mapping,destinationOffset:0,size:n*4)
        blit.endEncoding(); copy.commit(); copy.waitUntilCompleted()
        if copy.status != .completed {fail("Mapping upload failed: \(String(describing:copy.error))")}

        tempA=buffer(device,n*MemoryLayout<SIMD2<Float>>.stride)
        tempB=buffer(device,n*MemoryLayout<SIMD2<Float>>.stride)
        partial=buffer(device,groups*MemoryLayout<GPUResult>.stride)
        results=buffer(device,batch*MemoryLayout<GPUResult>.stride,.storageModeShared)

        var rootsCPU=[SIMD2<Float>](repeating:SIMD2<Float>(0,0),count:p)
        var twCPU=[SIMD2<Float>](repeating:SIMD2<Float>(0,0),count:p*p)
        for e in 0..<p {
            let angle=2*Double.pi*Double(e)/Double(p)
            rootsCPU[e]=SIMD2<Float>(Float(cos(angle)),Float(sin(angle)))
        }
        for k in 0..<p {
            for j in 0..<p {
                // FFT has negative sign in exponent; no normalization.
                let angle = -2*Double.pi*Double((k*j)%p)/Double(p)
                twCPU[k*p+j]=SIMD2<Float>(Float(cos(angle)),Float(sin(angle)))
            }
        }
        // Rader: primitive root 5 modulo 47. H[l] = omega^(5^(-l)).
        // All convolution Fourier factors are precomputed once on the CPU.
        var powers=[UInt32](repeating:0,count:46)
        var val=1
        for i in 0..<46 {powers[i]=UInt32(val);val=(val*5)%47}
        var h=[SIMD2<Float>](repeating:SIMD2<Float>(0,0),count:46)
        for i in 0..<46 {
            let exponent=Int(powers[(46-i)%46])
            let angle = -2.0*Double.pi*Double(exponent)/47.0
            h[i]=SIMD2<Float>(Float(cos(angle)),Float(sin(angle)))
        }
        func fft46CPU(_ x:[SIMD2<Float>]) -> [SIMD2<Float>] {
            (0..<46).map { k in
                var re=0.0, im=0.0
                for j in 0..<46 {
                    let angle = -2.0*Double.pi*Double((k*j)%46)/46.0
                    let cr=cos(angle), ci=sin(angle)
                    re += Double(x[j].x)*cr-Double(x[j].y)*ci
                    im += Double(x[j].x)*ci+Double(x[j].y)*cr
                }
                return SIMD2<Float>(Float(re),Float(im))
            }
        }
        let hFreq=fft46CPU(h)
        // Pre-expand the 23-point twiddle table into a k,n lookup grid.
        // Eliminates the integer remainder in the innermost paired DFT loop.
        // The original table values and Float32 precision are preserved.
        let baseW23=(0..<23).map { k -> SIMD2<Float> in
            let theta = -2.0*Double.pi*Double(k)/23.0
            return SIMD2<Float>(Float(cos(theta)),Float(sin(theta)))
        }
        let w23=(0..<23).flatMap { k in
            (0..<23).map { n in baseW23[(k*n)%23] }
        }
        let w46=(0..<46).map { k -> SIMD2<Float> in
            let theta = -2.0*Double.pi*Double(k)/46.0
            return SIMD2<Float>(Float(cos(theta)),Float(sin(theta)))
        }
        func sharedBuffer<T>(_ values:[T]) -> MTLBuffer {
            let byteCount=values.count*MemoryLayout<T>.stride
            let b=buffer(device,byteCount,.storageModeShared)
            values.withUnsafeBytes { raw in
                b.contents().copyMemory(from:raw.baseAddress!,byteCount:byteCount)
            }
            return b
        }

        // Precompute all mixed-radix Rader tables once, with no inner-loop
        // trigonometry or modular-twiddle indexing in the GPU FFT stages.
        if p != 47 {
            let L=p-1
            let radices=mixedRadices(for:p)
            let g=primitiveRoot(p)
            var powersGen=[UInt32](repeating:0,count:L)
            var x=1
            for i in 0..<L {powersGen[i]=UInt32(x);x=x*g%p}
            var hGen=[SIMD2<Float>](repeating:SIMD2<Float>(0,0),count:L)
            for i in 0..<L {
                let exponent=Int(powersGen[(L-i)%L])
                let angle = -2*Double.pi*Double(exponent)/Double(p)
                hGen[i]=SIMD2<Float>(Float(cos(angle)),Float(sin(angle)))
            }
            // CPU reference DFT is executed once during initialization.
            let hFreqGen=(0..<L).map {k -> SIMD2<Float> in
                var re=0.0,im=0.0
                for j in 0..<L {
                    let angle = -2*Double.pi*Double((k*j)%L)/Double(L)
                    re+=Double(hGen[j].x)*cos(angle)-Double(hGen[j].y)*sin(angle)
                    im+=Double(hGen[j].x)*sin(angle)+Double(hGen[j].y)*cos(angle)
                }
                return SIMD2<Float>(Float(re),Float(im))
            }
            var permutation=[UInt32](repeating:0,count:L)
            for position in 0..<L {
                var value=position,divisor=L,original=0
                for r in radices {
                    let digit=value%r
                    value/=r
                    divisor/=r
                    original+=digit*divisor
                }
                permutation[position]=UInt32(original)
            }
            var desc=[MixedRadixStage]()
            var stageTw=[SIMD2<Float>](),radixTw=[SIMD2<Float>]()
            var span=1
            for r in radices {
                desc.append(MixedRadixStage(radix:UInt32(r),span:UInt32(span),
                    twOffset:UInt32(stageTw.count),butterflyOffset:UInt32(radixTw.count)))
                for j in 0..<r {for k in 0..<span {
                    let angle = -2*Double.pi*Double((j*k)%(span*r))/Double(span*r)
                    stageTw.append(SIMD2<Float>(Float(cos(angle)),Float(sin(angle))))
                }}
                for j in 0..<r {for l in 0..<r {
                    let angle = -2*Double.pi*Double((j*l)%r)/Double(r)
                    radixTw.append(SIMD2<Float>(Float(cos(angle)),Float(sin(angle))))
                }}
                span*=r
            }
            guard span==L else {fail("Invalid radix factorization")}
            generalStageCount=desc.count
            generalH=sharedBuffer(hFreqGen)
            generalPowers=sharedBuffer(powersGen)
            generalPerm=sharedBuffer(permutation)
            generalStages=sharedBuffer(desc)
            generalTw=sharedBuffer(stageTw)
            generalButterfly=sharedBuffer(radixTw)
        } else {
            generalStageCount=0
            generalH=nil;generalPowers=nil;generalPerm=nil
            generalStages=nil;generalTw=nil;generalButterfly=nil
        }

        raderH=sharedBuffer(hFreq)
        raderPowers=sharedBuffer(powers)
        raderTw23=sharedBuffer(w23)
        raderTw46=sharedBuffer(w46)
        roots=buffer(device,p*8,.storageModeShared)
        twiddles=buffer(device,p*p*8,.storageModeShared)
        rootsCPU.withUnsafeBytes {raw in memcpy(roots.contents(),raw.baseAddress!,p*8)}
        twCPU.withUnsafeBytes {raw in memcpy(twiddles.contents(),raw.baseAddress!,p*p*8)}
    }

    // Replace the mapping without rebuilding GPU pipelines or temporary buffers.
    func setMapping(_ source:[UInt32]) {
        precondition(source.count == n)
        var words=source
        if usePacking {
            for i in 0..<n { words[i]=packedDigits(Int(source[i]),p:p,s:s) }
        }
        let bytes=n*MemoryLayout<UInt32>.stride
        let staging=buffer(device,bytes,.storageModeShared)
        words.withUnsafeBytes { raw in
            staging.contents().copyMemory(from:raw.baseAddress!,byteCount:bytes)
        }
        guard let cmd=queue.makeCommandBuffer(),let blit=cmd.makeBlitCommandEncoder() else {fail("Mapping update command failed")}
        blit.copy(from:staging,sourceOffset:0,to:mapping,destinationOffset:0,size:bytes)
        blit.endEncoding();cmd.commit();cmd.waitUntilCompleted()
        if cmd.status != .completed {fail("Mapping update failed: \(String(describing:cmd.error))")}
    }

    func evaluate(_ masks:ArraySlice<Int>, mode:Mode) -> (Best,Double) {
        if masks.isEmpty {return (Best(),0)}
        // Capture exactly the first evaluation batch, after pipeline compilation
        // and mapping upload. Capture begins before command encoding/commit.
        let shouldCapture = captureURL != nil && !captureFinished
        let manager = MTLCaptureManager.shared()
        if shouldCapture, let url=captureURL {
            let descriptor=MTLCaptureDescriptor()
            descriptor.captureObject=queue
            descriptor.destination = .gpuTraceDocument
            descriptor.outputURL=url
            do {
                try manager.startCapture(with:descriptor)
                print("GPU_CAPTURE started: \(url.path)")
                fflush(stdout)
            } catch {
                fail("GPU capture could not start: \(error). Try running under Xcode with Metal capture enabled.")
            }
        }
        guard let cmd=queue.makeCommandBuffer() else {fail("Cannot make command buffer")}
        cmd.label = "Walsh \(mode.rawValue): \(masks.count) output masks"
        let count=masks.count
        // Config values copied into command encoders by setBytes; safe for
        // asynchronous batched execution with one wait per batch.
        var cfg=Config(n:UInt32(n),p:UInt32(p),s:UInt32(s),packedB:0,
                       b:0,stride:1,groups:UInt32(groups),slot:0)
        for (slot,b) in masks.enumerated() {
            cfg.slot=UInt32(slot)
            cfg.b=UInt32(b)
            cfg.packedB=usePacking ? packedDigits(b,p:p,s:s) : 0
            cfg.stride=1
            if p != 47 && mode == .raderRotate {
                let common:[MTLBuffer]=[generalH!,generalPowers!,generalPerm!,generalStages!,generalTw!,generalButterfly!]
                // Here c.stride is repurposed for the number of mixed-radix stages.
                cfg.stride=UInt32(generalStageCount)
                encode(cmd,generalPhasePipe!,[mapping,tempA,roots]+common,&cfg,n/p,threads:128,
                       label:"rader_phase_\(p) b=\(b)")
                var src=tempA,dst=tempB
                for axis in 1..<s {
                    if axis==s-1 {
                        cfg.groups=UInt32((n/p+127)/128)
                        encode(cmd,generalFinalPipe!,[src,partial]+common,&cfg,n/p,threads:128,
                               label:"rader_final_\(p) axis=\(axis) b=\(b)")
                    } else {
                        encode(cmd,generalAxisPipe!,[src,dst]+common,&cfg,n/p,threads:128,
                               label:"rader_axis_\(p) axis=\(axis) b=\(b)")
                        swap(&src,&dst)
                    }
                }
            } else {
            let rotate = (mode == .raderRotate || mode == .raderRotateTiled)
            let fusePhase = (mode == .raderFused || rotate) && p == 47 && usePacking && s >= 2
            if fusePhase {
                encode(cmd,rotate ? rotatePhasePipe : phaseRaderPipe,[mapping,tempA,roots,raderH,raderPowers,raderTw23,raderTw46],&cfg,n/47,threads:128,label:"axis47_rader_phase_\(rotate ? "rotated" : "fused") axis=0 b=\(b)")
            } else {
                encode(cmd,phasePipe,[mapping,tempA,roots],&cfg,n,label:"phase_packed/generic b=\(b)")
            }
            if fusePhase { cfg.stride = rotate ? 1 : UInt32(p) }
            var src=tempA, dst=tempB
            for axis in (fusePhase ? 1 : 0)..<s {
                if axis==s-1 {
                    if mode == .raderFused || rotate {
                        cfg.groups=UInt32((n/47+127)/128)
                        encode(cmd,rotate ? rotateFinalPipe : raderFinalPipe,[src,partial,raderH,raderPowers,raderTw23,raderTw46],&cfg,n/47,threads:128,label:"axis47_rader_final\(rotate ? "_rotated" : "") axis=\(axis) b=\(b)")
                    } else {
                        cfg.groups=UInt32(groups)
                        encode(cmd,finalPipe,[src,partial,twiddles],&cfg,n,label:"axis47_final + reduction axis=\(axis) b=\(b)")
                    }
                } else {
                    let tiled=p==47 && (mode == .tileAll || (mode == .tileFirst && axis==0))
                    if mode == .rader || mode == .raderFused || rotate {
                        encode(cmd,mode == .raderRotateTiled ? rotateTiledPipe : (rotate ? rotateRaderPipe : raderPipe),[src,dst,raderH,raderPowers,raderTw23,raderTw46],&cfg,n/47,threads:mode == .raderRotateTiled ? 32 : 128,label:"axis47_rader\(mode == .raderRotateTiled ? "_rotated_tiled" : (rotate ? "_rotated" : "")) axis=\(axis) b=\(b)")
                    } else if tiled {
                        encode(cmd,tilePipe,[src,dst,twiddles],&cfg,n/47,tiled:true,label:"axis47_tiled axis=\(axis) b=\(b)")
                    } else {
                        encode(cmd,scalarPipe,[src,dst,twiddles],&cfg,n,label:"axis47_scalar axis=\(axis) b=\(b)")
                    }
                    swap(&src,&dst)
                }
                if !rotate { cfg.stride *= UInt32(p) }
            }
            }
            encode(cmd,reducePipe,[partial,results],&cfg,256,label:"reduce_partial b=\(b)")
        }
        let begin=ProcessInfo.processInfo.systemUptime
        cmd.commit(); cmd.waitUntilCompleted()
        if shouldCapture {
            manager.stopCapture()
            captureFinished=true
            print("GPU_CAPTURE saved: \(captureURL!.path)")
            fflush(stdout)
        }
        if cmd.status != .completed {fail("GPU execution failed: \(String(describing:cmd.error))")}
        let elapsed=ProcessInfo.processInfo.systemUptime-begin
        let ptr=results.contents().bindMemory(to:GPUResult.self,capacity:batch)
        var best=Best()
        for (slot,b) in masks.enumerated() {best.merge(ptr[slot],b:b)}
        assert(count<=batch)
        return (best,elapsed)
    }
}

func doubleCheck(_ map:[UInt32], p:Int, s:Int, a:Int, b:Int) -> Double {
    let av=decode(a,p:p,s:s), bv=decode(b,p:p,s:s)
    let real=(0..<p).map {cos(2*Double.pi*Double($0)/Double(p))}
    let imag=(0..<p).map {sin(2*Double.pi*Double($0)/Double(p))}
    var re=0.0, im=0.0
    for x in 0..<map.count {
        var xx=x, yy=Int(map[x]), expo=0
        for i in (0..<s).reversed() {
            expo += bv[i]*(yy%p)-av[i]*(xx%p)
            xx /= p; yy /= p
        }
        let e=((expo%p)+p)%p
        re += real[e]; im += imag[e]
    }
    return hypot(re,im)
}


// --------------------- Multi-field experiment driver ---------------------
// Supported prime powers: q^s <= UInt32.max. The specifically requested
// configurations are enforced below. Generic direct-DFT is a baseline;
// GF(47)^4 retains the existing measured optimized Rader/rotate path.

struct ExperimentOptions {
    var command="stats", q=11, s=4, trials=100, batch=16, sampleMasks=1000
    var seed:UInt64=12345
    var modeBin=1.0, output="", bestMapping="", progress=1000
    var verifyWinner=false
}

func parseOptions() -> ExperimentOptions {
    let a=CommandLine.arguments
    if a.count<2 || !["stats", "search", "linear-test"].contains(a[1]) {
        fail("Usage: walsh_metal_unified_rader stats|search|linear-test --q 11 --s 4 [--trials 100] [--batch 16] [--sample-masks 1000] [--seed 12345] [--mode-bin 1] [--output report.txt] [--best-mapping best.bin] [--progress 1000] [--verify-winner]")
    }
    var o=ExperimentOptions();o.command=a[1]
    var i=2
    while i<a.count {
        let flag=a[i]
        if flag == "--verify-winner" {o.verifyWinner=true;i+=1;continue}
        guard i+1<a.count else {fail("Missing argument for \(flag)")}
        let value=a[i+1]
        switch flag {
        case "--q":o.q=Int(value) ?? -1
        case "--s":o.s=Int(value) ?? -1
        case "--trials":o.trials=Int(value) ?? -1
        case "--batch":o.batch=Int(value) ?? -1
        case "--sample-masks":o.sampleMasks=Int(value) ?? -1
        case "--seed":o.seed=UInt64(value) ?? 0
        case "--mode-bin":o.modeBin=Double(value) ?? -1
        case "--output":o.output=value
        case "--best-mapping":o.bestMapping=value
        case "--progress":o.progress=Int(value) ?? -1
        default:fail("Unknown option \(flag)")
        }
        i+=2
    }
    let allowed:Set<String>=["11:4","11:5","13:4","13:5","13:6","17:4","31:4","43:4","47:4","257:2"]
    guard allowed.contains("\(o.q):\(o.s)") else {fail("Unsupported (q,s) pair: \(o.q),\(o.s)")}
    guard o.trials>0 && o.batch>0 && o.batch<=256 && o.sampleMasks>0 && o.modeBin>0 && o.progress>=0 else {fail("Invalid trial/batch/sample/mode-bin/progress values")}
    if o.output.isEmpty {o.output=o.command == "stats" ? "walsh_\(o.q)_\(o.s)_stats.txt" : (o.command == "linear-test" ? "walsh_\(o.q)_\(o.s)_linear_test.txt" : "walsh_\(o.q)_\(o.s)_search.txt")}
    if o.bestMapping.isEmpty {o.bestMapping="walsh_\(o.q)_\(o.s)_best.bin"}
    return o
}

// Deterministic PRNG; seed is reproducible in this Metal program.
struct RandomStream:RandomNumberGenerator {
    var state:UInt64
    init(seed:UInt64) {state=seed}
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z=state
        z=(z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z=(z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
struct CoordinatePermutations {
    var tau:[[Int]]
    var pi:[[Int]]
}
func randomPermutations(q:Int,s:Int,rng:inout RandomStream) -> CoordinatePermutations {
    var tau=[[Int]](),pi=[[Int]]()
    for _ in 0..<s {var row=Array(0..<q);row.shuffle(using:&rng);tau.append(row)}
    for _ in 0..<s {var row=Array(0..<q);row.shuffle(using:&rng);pi.append(row)}
    return CoordinatePermutations(tau:tau,pi:pi)
}
func cauchyMatrix(q:Int,s:Int) -> [[Int]] {
    func inverse(_ x:Int) -> Int {
        for k in 1..<q {if x*k % q == 1 {return k}}
        fail("No modular inverse for \(x) modulo \(q)")
    }
    return (0..<s).map {i in (0..<s).map {j in inverse((i+q-s-j)%q)}}
}
func generateMap(q:Int,s:Int,n:Int,matrix:[[Int]],perms:CoordinatePermutations) -> [UInt32] {
    // Input/output coordinate 0 is most significant, matching mapping.bin.
    var result=[UInt32](repeating:0,count:n)
    let positions=(0..<s).map {i in Int(pow(Double(q),Double(s-1-i)))}
    // Avoid a giant additional input-digit table.
    for x in 0..<n {
        var t=[Int](repeating:0,count:s)
        for i in 0..<s {t[i]=perms.tau[i][(x/positions[i])%q]}
        var y=0
        for j in 0..<s {
            var v=0
            for i in 0..<s {v+=t[i]*matrix[i][j]}
            y=y*q+perms.pi[j][v%q]
        }
        result[x]=UInt32(y)
    }
    return result
}
func renderPerms(_ p:CoordinatePermutations) -> String {
    var out="Input permutations:\n"
    for (i,row) in p.tau.enumerated(){out += "  tau[\(i)] = [\(row.map(String.init).joined(separator:", "))]\n"}
    out += "Output permutations:\n"
    for (i,row) in p.pi.enumerated(){out += "  pi[\(i)] = [\(row.map(String.init).joined(separator:", "))]\n"}
    return out
}
func saveMapping(_ map:[UInt32],path:String) {
    let data=map.withUnsafeBytes {Data($0)}
    do {try data.write(to:URL(fileURLWithPath:path),options:.atomic)}
    catch {fail("Cannot write mapping: \(error)")}
}
final class TextReport {
    let handle:FileHandle
    init(_ path:String) {
        guard FileManager.default.createFile(atPath:path,contents:Data()) else {fail("Cannot create \(path)")}
        do {handle=try FileHandle(forWritingTo:URL(fileURLWithPath:path))}
        catch {fail("Cannot open \(path): \(error)")}
    }
    func append(_ value:String) {
        handle.write(Data(value.utf8))
        handle.synchronizeFile()
    }
    deinit {handle.closeFile()}
}
func representatives(n:Int,q:Int,s:Int)->[Int] {
    var masks=[Int]();masks.reserveCapacity((n-1)/2)
    for b in 1..<n where b<negation(b,p:q,s:s) {masks.append(b)}
    return masks
}
struct Evaluation {
    var best=Best()
    var evaluated=0,aborted=false
    var seconds=0.0
}
func evaluate(verifier:Verifier,masks:[Int],batch:Int,mode:Mode,cutoff:Double=Double.infinity,progress:Int=0) -> Evaluation {
    var answer=Evaluation()
    let start=ProcessInfo.processInfo.systemUptime
    while answer.evaluated<masks.count {
        let stop=min(masks.count,answer.evaluated+batch)
        let (part,_) = verifier.evaluate(masks[answer.evaluated..<stop],mode:mode)
        if part.squared>=0 {answer.best.merge(GPUResult(squared:part.squared,a:UInt32(part.a)),b:part.b)}
        answer.evaluated=stop
        if Double(answer.best.squared)>=cutoff*cutoff {answer.aborted=true;break}
        if progress>0 && (answer.evaluated%progress<batch || stop==masks.count) {
            print(String(format:"    [%d/%d] best=%.6f",stop,masks.count,sqrt(Double(answer.best.squared))))
            fflush(stdout)
        }
    }
    answer.seconds=ProcessInfo.processInfo.systemUptime-start
    return answer
}
func linearExpectedMask(b:Int,matrix:[[Int]],q:Int,s:Int)->Int {
    // generateMap uses y_j = sum_i x_i * matrix[i][j], so
    // a_i = sum_j matrix[i][j] * b_j (A^T b in column-vector notation).
    let bd=decode(b,p:q,s:s)
    var a=0
    for i in 0..<s {
        var v=0
        for j in 0..<s {v += matrix[i][j]*bd[j]}
        a=a*q+(v%q)
    }
    return a
}
func runLinearTest(verifier:Verifier,q:Int,s:Int,n:Int,matrix:[[Int]],
                   masks:[Int],batch:Int,mode:Mode,output:String,
                   mappingPath:String,progress:Int) {
    let identity=CoordinatePermutations(
        tau:(0..<s).map{_ in Array(0..<q)},
        pi:(0..<s).map{_ in Array(0..<q)})
    let map=generateMap(q:q,s:s,n:n,matrix:matrix,perms:identity)
    verifier.setMapping(map)
    saveMapping(map,path:mappingPath)
    print("LINEAR TEST GF(\(q))^\(s) expected Wmax=\(n) masks=\(masks.count)")
    fflush(stdout)
    let result=evaluate(verifier:verifier,masks:masks,batch:batch,mode:mode,progress:progress)
    let measured=sqrt(Double(result.best.squared))
    let predictedA=linearExpectedMask(b:result.best.b,matrix:matrix,q:q,s:s)
    let magnitudeError=abs(measured-Double(n))
    // Float32 kernels have different accumulation orders; allow 0.01% relative
    // error, but never silently accept a large absolute discrepancy.
    let tolerance=max(0.1, Double(n)*1.0e-4)
    let magnitudeOK=magnitudeError<=tolerance
    let relationOK=result.best.b != 0 && result.best.a==predictedA
    let cpu=doubleCheck(map,p:q,s:s,a:result.best.a,b:result.best.b)
    let cpuError=abs(cpu-measured)
    let cpuOK=abs(cpu-Double(n))<=max(0.01,Double(n)*1.0e-9)
    let passed=magnitudeOK && relationOK && cpuOK
    let status=passed ? "PASS" : "FAIL"
    let report="""
    Linear Walsh Test
    q = \(q)
    s = \(s)
    N = \(n)
    CUDA/Metal backend = Metal rader-rotate
    Output mask representatives = \(masks.count)
    Cauchy a = \(Array(0..<s))
    Cauchy b = \(Array(s..<(2*s)))
    Cauchy matrix (input i, output j): \(matrix)

    Expected Wmax: \(n)
    GPU Wmax: \(fmt(measured))
    CPU Float64 winner: \(fmt(cpu))
    Absolute GPU error vs N: \(fmt(magnitudeError))
    Absolute GPU/CPU winner error: \(fmt(cpuError))
    Allowed GPU error vs N: \(fmt(tolerance))
    Winning output b: \(decode(result.best.b,p:q,s:s))
    Winning input a: \(decode(result.best.a,p:q,s:s))
    Expected input A^T b: \(decode(predictedA,p:q,s:s))
    Magnitude check: \(magnitudeOK ? "PASS" : "FAIL")
    Linear mask relation: \(relationOK ? "PASS" : "FAIL")
    Independent CPU winner: \(cpuOK ? "PASS" : "FAIL")
    Elapsed: \(String(format:"%.3f",result.seconds)) seconds
    RESULT: \(status)
    Mapping: \(mappingPath)
    """ + "\n"
    do {try report.write(toFile:output,atomically:true,encoding:.utf8)}
    catch {fail("Cannot write linear test report: \(error)")}
    print("LINEAR_TEST \(status) GPU=\(fmt(measured)) expected=\(n) CPU=\(fmt(cpu))")
    print("a=\(decode(result.best.a,p:q,s:s)) b=\(decode(result.best.b,p:q,s:s)) expected_a=\(decode(predictedA,p:q,s:s))")
    print("Report: \(output) | Linear mapping: \(mappingPath)")
    fflush(stdout)
    if !passed {exit(2)}
}

func fmt(_ x:Double)->String {String(format:"%.9f",x)}

let opts=parseOptions()
let q=opts.q,s=opts.s
var n=1
for _ in 0..<s {n *= q}
let m=cauchyMatrix(q:q,s:s)
var rng=RandomStream(seed:opts.seed)
let masks=representatives(n:n,q:q,s:s)
let mode:Mode = .raderRotate
print("Device initialization | GF(\(q))^\(s) | N=\(n) | representatives=\(masks.count) | backend=\(mode.rawValue)")
if q != 47 {print("NOTE: mixed-radix Rader FFT backend; correctness and throughput require on-device validation for q=\(q)")}
guard let device=MTLCreateSystemDefaultDevice() else {fail("Metal unavailable")}
// Reuse the same GPU evaluator across all independent candidate mappings.
let initial=[UInt32](repeating:0,count:n)
let gpu=Verifier(device:device,source:initial,p:q,s:s,batch:opts.batch)
if opts.command == "linear-test" {
    runLinearTest(verifier:gpu,q:q,s:s,n:n,matrix:m,masks:masks,
                  batch:opts.batch,mode:mode,output:opts.output,
                  mappingPath:opts.bestMapping,progress:opts.progress)
    exit(0)
}
let report=TextReport(opts.output)
let allStart=ProcessInfo.processInfo.systemUptime
if opts.command=="stats" {
    report.append("Walsh Maximum Experiment\nq = \(q)\ns = \(s)\nTrials = \(opts.trials)\nMetal batch size = \(opts.batch)\nSeed = \(opts.seed)\nCauchy a = \(Array(0..<s))\nCauchy b = \(Array(s..<(2*s)))\nMode bin = \(opts.modeBin)\n\n")
    var values=[Double](),bestW=Double.infinity,bestTrial=0
    var lowestPerms:CoordinatePermutations?=nil
    for trial in 1...opts.trials {
        let start=ProcessInfo.processInfo.systemUptime
        let perms=randomPermutations(q:q,s:s,rng:&rng)
        let map=generateMap(q:q,s:s,n:n,matrix:m,perms:perms)
        gpu.setMapping(map)
        let e=evaluate(verifier:gpu,masks:masks,batch:opts.batch,mode:mode,progress:opts.progress)
        let w=sqrt(Double(e.best.squared)),seconds=ProcessInfo.processInfo.systemUptime-start
        values.append(w)
        if w<bestW {bestW=w;bestTrial=trial;lowestPerms=perms;saveMapping(map,path:opts.bestMapping)}
        var block="================================\nTrial \(trial)\nWalsh maximum: \(fmt(w))\nBest input mask: \(decode(e.best.a,p:q,s:s))\nBest output mask: \(decode(e.best.b,p:q,s:s))\n"
        block+=renderPerms(perms)
        if opts.verifyWinner {block+="CPU Float64 winner check: \(fmt(doubleCheck(map,p:q,s:s,a:e.best.a,b:e.best.b)))\n"}
        block+=String(format:"Elapsed: %.3f seconds\n\n",seconds)
        report.append(block)
        print(String(format:"[%d/%d] Wmax=%.9f min=%.9f elapsed=%.2fs",trial,opts.trials,w,bestW,seconds));fflush(stdout)
    }
    let sorted=values.sorted(),mean=values.reduce(0,+)/Double(values.count)
    let median=(sorted[(sorted.count-1)/2]+sorted[sorted.count/2])/2
    let sd=values.count>1 ? sqrt(values.reduce(0){$0+pow($1-mean,2)}/Double(values.count-1)):0
    var histogram=[Int64:Int]()
    for x in values {histogram[Int64((x/opts.modeBin).rounded()) ,default:0]+=1}
    let freq=histogram.values.max() ?? 0
    let modalBins=histogram.filter{$0.value==freq}.keys.sorted().map{Double($0)*opts.modeBin}
    var tail="================================\nFINAL STATISTICS\n================================\nMean: \(fmt(mean))\nSample std dev: \(fmt(sd))\nMedian: \(fmt(median))\nMinimum: \(fmt(sorted.first!))\nMaximum: \(fmt(sorted.last!))\nMode (rounded to nearest \(opts.modeBin)): \(modalBins)\nMode frequency: \(freq)\nLowest trial: \(bestTrial)\nAll Walsh maxima: \(values.map(fmt))\n"
    tail+=String(format:"Total elapsed: %.3f seconds\n",ProcessInfo.processInfo.systemUptime-allStart)
    if let lowestPerms=lowestPerms {tail+="\nLowest trial permutations:\n"+renderPerms(lowestPerms)}
    report.append(tail)
    print("FINAL min=\(fmt(sorted.first!)) mean=\(fmt(mean)) median=\(fmt(median)) mode=\(modalBins) report=\(opts.output) mapping=\(opts.bestMapping)")
} else {
    var sampled=masks
    sampled.shuffle(using:&rng)
    sampled=Array(sampled.prefix(min(opts.sampleMasks,sampled.count)))
    var bestSample=Double.infinity,bestPerms:CoordinatePermutations?=nil
    var improved=0,aborted=0,fullySampled=0,totalSpectra=0
    report.append("Walsh Preliminary-Sampling Search\nq=\(q) s=\(s) trials=\(opts.trials) seed=\(opts.seed) sample_masks=\(sampled.count)\nSampled masks: \(sampled)\n")
    for trial in 1...opts.trials {
        let perms=randomPermutations(q:q,s:s,rng:&rng)
        let map=generateMap(q:q,s:s,n:n,matrix:m,perms:perms)
        gpu.setMapping(map)
        let e=evaluate(verifier:gpu,masks:sampled,batch:opts.batch,mode:mode,cutoff:bestSample)
        totalSpectra+=e.evaluated
        if e.aborted {aborted+=1} else {fullySampled+=1}
        let w=sqrt(Double(e.best.squared))
        if !e.aborted && w<bestSample {
            bestSample=w;bestPerms=perms;improved+=1
            report.append("\nIMPROVEMENT \(improved) trial=\(trial) sampled_Wmax=\(fmt(w)) a=\(decode(e.best.a,p:q,s:s)) b=\(decode(e.best.b,p:q,s:s))\n"+renderPerms(perms))
            saveMapping(map,path:opts.bestMapping)
            print("IMPROVEMENT \(improved) trial=\(trial) sampled_Wmax=\(fmt(w))")
        }
        if trial%100==0 || trial==opts.trials {print("[\(trial)/\(opts.trials)] best_sampled=\(fmt(bestSample)) aborted=\(aborted) fully_sampled=\(fullySampled) spectra=\(totalSpectra)");fflush(stdout)}
    }
    guard let bestPerms=bestPerms else {fail("No candidate passed screening")}
    print("Sampling completed; full-mask evaluation of winning sampled candidate...")
    let map=generateMap(q:q,s:s,n:n,matrix:m,perms:bestPerms)
    gpu.setMapping(map)
    let exact=evaluate(verifier:gpu,masks:masks,batch:opts.batch,mode:mode,progress:opts.progress)
    let w=sqrt(Double(exact.best.squared))
    var end="\nFINAL sampled_Wmax=\(fmt(bestSample)) exact_Wmax=\(fmt(w)) exact_a=\(exact.best.a) exact_b=\(exact.best.b)\n"
    end+="Exact input mask: \(decode(exact.best.a,p:q,s:s))\nExact output mask: \(decode(exact.best.b,p:q,s:s))\n"
    end+="improvements=\(improved) aborted=\(aborted) fully_sampled=\(fullySampled) sampled_mask_spectra=\(totalSpectra)\n"+renderPerms(bestPerms)
    if opts.verifyWinner {end+="CPU Float64 winner check: \(fmt(doubleCheck(map,p:q,s:s,a:exact.best.a,b:exact.best.b)))\n"}
    end+=String(format:"Total elapsed: %.3f seconds\n",ProcessInfo.processInfo.systemUptime-allStart)
    report.append(end)
    print("FINAL sampled_Wmax=\(fmt(bestSample)) exact_Wmax=\(fmt(w)) exact_a=\(decode(exact.best.a,p:q,s:s)) exact_b=\(decode(exact.best.b,p:q,s:s))")
    print("Report: \(opts.output) | Best mapping: \(opts.bestMapping)")
}
