"""Optional affine 3-bit banks. Normalized indices for both prefill and decode."""

import mlx.core as mx
from nemochonk_mlx.kernels import clamped_relu2_metal

import stream

W3 = 1179648
S3 = 98304
R3 = 2 * (W3 + 2 * S3)


def setup():
    stream.R = R3

    def load(folder, reader, raw):
        return stream.load(folder, reader, "experts3")

    import run

    run.load = load


def apply(arr, x, slots):
    def q(z, off, n, k):
        w = arr[:, off : off + W3].view(mx.uint32).reshape(-1, n, k * 3 // 32)
        s = arr[:, off + W3 : off + W3 + S3].view(mx.bfloat16).reshape(-1, n, k // 64)
        b = (
            arr[:, off + W3 + S3 : off + W3 + 2 * S3]
            .view(mx.bfloat16)
            .reshape(-1, n, k // 64)
        )
        return mx.gather_qmm(z, w, s, b, rhs_indices=slots, group_size=64, bits=3)

    h = q(mx.expand_dims(x, (-2, -3)), 0, 4096, 768)
    return q(clamped_relu2_metal(h, 16.0), R3 // 2, 768, 4096).squeeze(-2)


def prefill(self, x, indices):
    raw = indices.reshape(-1).tolist()
    unique = list(dict.fromkeys(raw))
    self.reader.routes += len(raw)
    table = {v: i for i, v in enumerate(unique)}
    local = mx.array([table[i] for i in raw], mx.uint32).reshape(indices.shape)
    data = self.reader.load(self.fd, self._lru, unique)
    return apply(data, x, local)


src = """
    const uint lane=thread_index_in_simdgroup;
    const uint e=thread_position_in_grid.y;
    const uint row=(thread_position_in_grid.x>>5)*ROWS;
    const device uchar *w=records+slots[e]*2752512+(UP?0:1376256);
    const device bfloat *scale=(const device bfloat*)(w+1179648);
    const device bfloat *bias=scale+49152;
    const device T *v=inp+(UP?0:e*K);
    float acc[ROWS]={0};
    #pragma clang loop unroll(disable)
    for(uint j=lane*8;j<K;j+=256){
        float x[8];
        float sum=0;
        #pragma unroll
        for(uint i=0;i<8;i++) {x[i]=float(v[j+i]); sum+=x[i];}
        #pragma unroll
        for(uint a=0;a<ROWS;a++){
            const uint start=(row+a)*K+j;
            const device uchar *p=w+(start>>3)*3;
            const uint bits=uint(p[0])|(uint(p[1])<<8)|(uint(p[2])<<16);
            float t=0;
            #pragma unroll
            for(uint i=0;i<8;i++) t+=x[i]*float((bits>>(3*i))&7u);
            acc[a]+=float(scale[start/64])*t+float(bias[start/64])*sum;
        }
    }
    #pragma unroll
    for(uint a=0;a<ROWS;a++){
        float dot=simd_sum(acc[a]);
        if(lane==0)out[e*N+row+a]=T(dot);
    }
"""
kernel = mx.fast.metal_kernel(
    name="affine_three",
    input_names=["records", "inp", "slots"],
    output_names=["out"],
    source=src,
)


def proj(arr, x, slots, up, rows=2):
    k, n = (768, 4096) if up else (4096, 768)
    return kernel(
        inputs=[arr, x, slots],
        template=[("T", x.dtype), ("UP", up), ("K", k), ("N", n), ("ROWS", rows)],
        grid=(32 * n // rows, slots.size, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(slots.size, n)],
        output_dtypes=[x.dtype],
    )[0]


def expert(arr, x, slots):
    return proj(
        arr, clamped_relu2_metal(proj(arr, x, slots, True), 16.0), slots, False
    ).reshape(1, 1, -1, 768)
