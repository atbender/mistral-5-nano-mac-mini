"""Decode directly from the original interleaved W1/S1/W2/S2 records."""

import mlx.core as mx
from nemochonk_mlx.kernels import clamped_relu2_metal

HEADER = """
constant float vals[16]={0.0f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
inline float unpack(const uint x) {
    return vals[x&15u];
}
"""
BODY = """
    const uint lane = thread_index_in_simdgroup;
    const uint expert = thread_position_in_grid.y;
    const uint row = (thread_position_in_grid.x >> 5) * ROWS;
    const device uchar* wb = records + slots[expert] * 3342336 + (UP ? 0 : 1671168);
    const device uchar* sb = wb + 1572864;
    const device T* v = inp + (UP ? 0 : expert * K);
    float sums[ROWS] = {0};
    #pragma clang loop unroll(disable)
    for (uint j=lane*V; j<K; j+=32*V) {
        float x[V];
        #pragma unroll
        for(uint i=0;i<V;i++) x[i]=float(v[j+i]);
        #pragma unroll
        for(uint a=0;a<ROWS;a++){
            const uint offset=(row+a)*K+j;
            float scale=as_type<float>(uint(sb[offset>>5])<<23);
            const device uint* w=(const device uint*)(wb+(offset>>1));
            float part=0;
            #pragma unroll
            for(uint z=0; z<V/8;z++){
                uint b=w[z]; uint h=z*8;
                part += x[h]*unpack(b)+x[h+1]*unpack(b>>4)+x[h+2]*unpack(b>>8)+x[h+3]*unpack(b>>12);
                part += x[h+4]*unpack(b>>16)+x[h+5]*unpack(b>>20)+x[h+6]*unpack(b>>24)+x[h+7]*unpack(b>>28);
            }
            sums[a] += part*scale;
        }
    }
    #pragma unroll
    for(uint a=0;a<ROWS;a++){
        float acc=simd_sum(sums[a]);
        if(lane==0) out[expert*N+row+a]=T(acc);
    }
"""
kernel = mx.fast.metal_kernel(
    name="nano_record",
    input_names=["records", "inp", "slots"],
    output_names=["out"],
    header=HEADER,
    source=BODY,
)


def project(records, x, slots, up, rows=2, v=0):
    K, N = (768, 4096) if up else (4096, 768)
    v = v or (8 if up else 16)
    assert K % (32 * v) == 0
    return kernel(
        inputs=[records, x, slots],
        template=[
            ("T", x.dtype),
            ("K", K),
            ("N", N),
            ("UP", up),
            ("ROWS", rows),
            ("V", v),
        ],
        grid=(32 * N // rows, slots.size, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(slots.size, N)],
        output_dtypes=[x.dtype],
    )[0]


def expert(records, x, slots):
    u = project(records, x, slots, True)
    h = clamped_relu2_metal(u, 16.0)
    return project(records, h, slots, False).reshape(1, 1, -1, 768)
