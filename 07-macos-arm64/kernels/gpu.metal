// gpu.metal — Metal compute kernels for 07-macos-arm64 (M3).
// Compiled at run time by engine/metal.S (newLibraryWithSource, MTLMathModeSafe),
// so the binary does not need the downloadable Metal toolchain.
// Numerics follow the CPU --exact path: Q8_0 weights x FP32 activations; Q4_0 /
// Q4_K weights (.asmbin v4, M5.3b) x FP32 activations likewise.
#include <metal_stdlib>
using namespace metal;

// M3 smoke test: out[tid] = tid * 3 + base (n not a multiple of the group width)
kernel void smoke(device uint *out [[buffer(0)]],
                  constant uint &base [[buffer(1)]],
                  constant uint &n [[buffer(2)]],
                  uint tid [[thread_position_in_grid]])
{
    if (tid < n) out[tid] = tid * 3 + base;
}

// Weight types (template / macro argument WT): 0 = Q8_0 (fp16 scales, .asmbin
// v2), 1 = Q4_0, 2 = Q4_K (.asmbin v4, see scripts/export_weights.py).
//   Q8_0 row: [K int8][K/32 half]                      stride K + K/16
//   Q4_0 row: [K/2 packed][K/32 half], w = (c - 8) * d   stride K/2 + K/16
//   Q4_K row: [K/2 packed][K/256 x 16 B headers]         stride K/2 + K/16
//     header: half d, half dmin, 8 B low 4 bits of (sc | mn << 4) per 32-block,
//     u32 high 2 bits (sc at 2j, mn at 16 + 2j); w = c * (d*sc) - dmin*mn
// Packed group g (32 bytes) = weights 64g..64g+63: byte j low nibble -> weight
// 64g+j (block 2g), high nibble -> 64g+32+j (block 2g+1). So block b is the 32
// bytes of group b/2, nibble (b & 1). Activations stay FP32 (= CPU --exact for
// Q8_0; for Q4 there is no CPU --exact, the reference is tests/verify_q4.py
// --f32-act). K % 64 == 0 (Q4_K: K % 256 == 0); every row is 4-byte aligned.
template <int WT> static inline ulong row_bytes(uint K) { return WT == 0 ? K + K / 16 : K / 2 + K / 16; }

// Q4_K block j (0..7) of the super-block header h: effective scale and min
static inline void q4k_sm(device const char *h, uint j, thread float &sc, thread float &mn)
{
    float d = float(*(device const half *)h), dm = float(*(device const half *)(h + 2));
    uint lo = ((device const uchar *)h)[4 + j];
    uint hi = *(device const uint *)(h + 12);
    sc = d * float((lo & 15) | (((hi >> (2 * j)) & 3) << 4));
    mn = dm * float((lo >> 4) | (((hi >> (16 + 2 * j)) & 3) << 4));
}

// sum_j w[32b + j] * x[32b + j] over weight block b of row p; xs = the block's
// 32 x values, sx = their sum (Q4_K min term)
template <int WT>
static inline float block_dot(device const char *p, uint K, uint b, thread const float4 *xs, float sx)
{
    float d = 0.0f;
    if (WT == 0) {
        device const char4 *q = (device const char4 *)(p + b * 32);
        for (uint j = 0; j < 8; j++) d += dot(float4(q[j]), xs[j]);
        return d * float(((device const half *)(p + K))[b]);
    }
    device const uchar4 *q = (device const uchar4 *)(p + (b >> 1) * 32);
    uchar sh = uchar((b & 1) * 4);
    if (WT == 1) {
        for (uint j = 0; j < 8; j++) d += dot(float4((q[j] >> sh) & uchar4(15)) - 8.0f, xs[j]);
        return d * float(((device const half *)(p + K / 2))[b]);
    }
    for (uint j = 0; j < 8; j++) d += dot(float4((q[j] >> sh) & uchar4(15)), xs[j]);
    float sc, mn;
    q4k_sm(p + K / 2 + (b / 8) * 16, b % 8, sc, mn);
    return sc * d - mn * sx;
}

// one weight (embedding lookups): Q8_0 or Q4_0
template <int WT> static inline float weight_at(device const char *row, uint K, uint i)
{
    if (WT == 0) return float(row[i]) * float(((device const half *)(row + K))[i / 32]);
    uchar c = ((device const uchar *)row)[(i / 64) * 32 + i % 32];
    c = (i & 32) ? (c >> 4) : (c & 15);
    return (float(c) - 8.0f) * float(((device const half *)(row + K / 2))[i / 32]);
}

// out[r] = sum_b block_dot(row r, b). Each simdgroup does MV_R consecutive
// rows: lane strides the 32-wide blocks, one simd_sum per row. A threadgroup
// of nsg simdgroups covers nsg * MV_R rows (host: GPU_MV_SG, GPU_MV_R in gpu.h).
#define MV_R 2

template <int WT>
static inline void mv_rows(device const char *W, uint K, uint M, uint row0,
                           device const float *x, uint lane, thread float *acc)
{
    ulong rb = row_bytes<WT>(K);
    device const float4 *xv = (device const float4 *)x;
    for (uint r = 0; r < MV_R; r++) acc[r] = 0.0f;
    for (uint b = lane; b < K / 32; b += 32) {
        float4 xs[8];
        for (uint j = 0; j < 8; j++) xs[j] = xv[b * 8 + j];
        float sx = 0.0f;
        if (WT == 2)
            for (uint j = 0; j < 8; j++) sx += xs[j].x + xs[j].y + xs[j].z + xs[j].w;
        for (uint r = 0; r < MV_R; r++)
            acc[r] += block_dot<WT>(W + (ulong)min(row0 + r, M - 1) * rb, K, b, xs, sx);
    }
    for (uint r = 0; r < MV_R; r++) acc[r] = simd_sum(acc[r]);
}

// g = silu(g) * u, overflow-free form of the x86 / NumPy reference
static inline float silu_mul_f(float x, float u)
{
    float e = precise::exp(-fabs(x));
    float num = x < 0.0f ? e : 1.0f;
    return (x * num) / (1.0f + e) * u;
}

// Per weight type T (q8, q4_0, q4k):
//   matvec_T      out = W x
//   matvec_T_add  out = out + W x  (residual add fused; same arithmetic as vec_add)
//   matvec_T_qkv  q, k, v projections in one dispatch: threadgroups [0, nq) -> q
//                 (Mq rows), [nq, nq+nk) -> k, [nq+nk, nq+2nk) -> v (Mkv rows
//                 each); nq, nk = ceil(M / rows per tg)
//   matvec_T_glu  out = silu(Wg x) * (Wu x)  (gate, up and silu_mul in one dispatch)
#define MV_KERNELS(WT, T)                                                              \
kernel void matvec_##T(device const char  *W   [[buffer(0)]],                          \
                       device const float *x   [[buffer(1)]],                          \
                       device float       *out [[buffer(2)]],                          \
                       constant uint      &K   [[buffer(3)]],                          \
                       constant uint      &M   [[buffer(4)]],                          \
                       uint tg   [[threadgroup_position_in_grid]],                     \
                       uint sg   [[simdgroup_index_in_threadgroup]],                   \
                       uint nsg  [[simdgroups_per_threadgroup]],                       \
                       uint lane [[thread_index_in_simdgroup]])                        \
{                                                                                      \
    uint row0 = (tg * nsg + sg) * MV_R;                                                \
    if (row0 >= M) return;                                                             \
    float acc[MV_R];                                                                   \
    mv_rows<WT>(W, K, M, row0, x, lane, acc);                                          \
    if (lane == 0)                                                                     \
        for (uint r = 0; r < MV_R && row0 + r < M; r++) out[row0 + r] = acc[r];        \
}                                                                                      \
kernel void matvec_##T##_add(device const char  *W   [[buffer(0)]],                    \
                             device const float *x   [[buffer(1)]],                    \
                             device float       *out [[buffer(2)]],                    \
                             constant uint      &K   [[buffer(3)]],                    \
                             constant uint      &M   [[buffer(4)]],                    \
                             uint tg   [[threadgroup_position_in_grid]],               \
                             uint sg   [[simdgroup_index_in_threadgroup]],             \
                             uint nsg  [[simdgroups_per_threadgroup]],                 \
                             uint lane [[thread_index_in_simdgroup]])                  \
{                                                                                      \
    uint row0 = (tg * nsg + sg) * MV_R;                                                \
    if (row0 >= M) return;                                                             \
    float acc[MV_R];                                                                   \
    mv_rows<WT>(W, K, M, row0, x, lane, acc);                                          \
    if (lane == 0)                                                                     \
        for (uint r = 0; r < MV_R && row0 + r < M; r++)                                \
            out[row0 + r] = out[row0 + r] + acc[r];                                    \
}                                                                                      \
kernel void matvec_##T##_qkv(device const char  *Wq  [[buffer(0)]],                    \
                             device const char  *Wk  [[buffer(1)]],                    \
                             device const char  *Wv  [[buffer(2)]],                    \
                             device const float *x   [[buffer(3)]],                    \
                             device float       *oq  [[buffer(4)]],                    \
                             device float       *ok  [[buffer(5)]],                    \
                             device float       *ov  [[buffer(6)]],                    \
                             constant uint      &K   [[buffer(7)]],                    \
                             constant uint      &Mq  [[buffer(8)]],                    \
                             constant uint      &Mkv [[buffer(9)]],                    \
                             uint tg   [[threadgroup_position_in_grid]],               \
                             uint sg   [[simdgroup_index_in_threadgroup]],             \
                             uint nsg  [[simdgroups_per_threadgroup]],                 \
                             uint lane [[thread_index_in_simdgroup]])                  \
{                                                                                      \
    uint rpt = nsg * MV_R;                                                             \
    uint nq = (Mq + rpt - 1) / rpt, nk = (Mkv + rpt - 1) / rpt;                        \
    device const char *W = Wq;                                                         \
    device float *out = oq;                                                            \
    uint M = Mq;                                                                       \
    if (tg >= nq + nk)  { tg -= nq + nk; W = Wv; out = ov; M = Mkv; }                  \
    else if (tg >= nq) { tg -= nq;      W = Wk; out = ok; M = Mkv; }                   \
    uint row0 = (tg * nsg + sg) * MV_R;                                                \
    if (row0 >= M) return;                                                             \
    float acc[MV_R];                                                                   \
    mv_rows<WT>(W, K, M, row0, x, lane, acc);                                          \
    if (lane == 0)                                                                     \
        for (uint r = 0; r < MV_R && row0 + r < M; r++) out[row0 + r] = acc[r];        \
}                                                                                      \
kernel void matvec_##T##_glu(device const char  *Wg  [[buffer(0)]],                    \
                             device const char  *Wu  [[buffer(1)]],                    \
                             device const float *x   [[buffer(2)]],                    \
                             device float       *out [[buffer(3)]],                    \
                             constant uint      &K   [[buffer(4)]],                    \
                             constant uint      &M   [[buffer(5)]],                    \
                             uint tg   [[threadgroup_position_in_grid]],               \
                             uint sg   [[simdgroup_index_in_threadgroup]],             \
                             uint nsg  [[simdgroups_per_threadgroup]],                 \
                             uint lane [[thread_index_in_simdgroup]])                  \
{                                                                                      \
    uint row0 = (tg * nsg + sg) * MV_R;                                                \
    if (row0 >= M) return;                                                             \
    float g[MV_R], u[MV_R];                                                            \
    mv_rows<WT>(Wg, K, M, row0, x, lane, g);                                           \
    mv_rows<WT>(Wu, K, M, row0, x, lane, u);                                           \
    if (lane == 0)                                                                     \
        for (uint r = 0; r < MV_R && row0 + r < M; r++)                                \
            out[row0 + r] = silu_mul_f(g[r], u[r]);                                    \
}
MV_KERNELS(0, q8)
MV_KERNELS(1, q4_0)
MV_KERNELS(2, q4k)

// ---------------------------------------------------------------------------
// Decoder ops (one token). Same formulas and op order as scripts/verify_ref.py
// and the CPU path (engine/forward.S).
// ---------------------------------------------------------------------------

// x[i] = w[i]   (one embedding row: embed_q8 / embed_q4_0)
#define EMBED_KERNEL(WT, T)                                                            \
kernel void embed_##T(device const char *row [[buffer(0)]],                            \
                      device float      *x   [[buffer(1)]],                            \
                      constant uint     &K   [[buffer(2)]],                            \
                      uint i [[thread_position_in_grid]])                              \
{                                                                                      \
    if (i >= K) return;                                                                \
    x[i] = weight_at<WT>(row, K, i);                                                   \
}
EMBED_KERNEL(0, q8)
EMBED_KERNEL(1, q4_0)

// threadgroup-wide reductions (<= 32 simdgroups); every thread gets the result
static float tg_sum(float v, threadgroup float *buf, uint sg, uint lane, uint nsg)
{
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) buf[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = lane < nsg ? buf[lane] : 0.0f;
    return simd_sum(v);
}

static float tg_max(float v, threadgroup float *buf, uint sg, uint lane, uint nsg)
{
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) buf[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = lane < nsg ? buf[lane] : -INFINITY;
    return simd_max(v);
}

// out_r = x_r * (1 / sqrt(mean(x_r^2) + eps)) * w, one threadgroup per row r
// (rows of n floats; in place allowed). Final/layer norms: 1 row; QK-norm: 1 row per head.
kernel void rmsnorm(device const float *x   [[buffer(0)]],
                    device float       *out [[buffer(1)]],
                    device const float *w   [[buffer(2)]],
                    constant uint      &n   [[buffer(3)]],
                    constant float     &eps [[buffer(4)]],
                    uint row  [[threadgroup_position_in_grid]],
                    uint t    [[thread_position_in_threadgroup]],
                    uint nt   [[threads_per_threadgroup]],
                    uint sg   [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[32];
    device const float *xr = x + (ulong)row * n;
    device float *o = out + (ulong)row * n;
    float ss = 0.0f;
    for (uint i = t; i < n; i += nt) ss += xr[i] * xr[i];
    ss = tg_sum(ss, buf, sg, lane, (nt + 31) / 32);
    float inv = 1.0f / precise::sqrt(ss / float(n) + eps);
    for (uint i = t; i < n; i += nt) o[i] = xr[i] * inv * w[i];
}

// Decode: QK-norm + RoPE for every q and k head, and the KV cache store, in one
// dispatch. Threadgroup h < nh: q head h, normed and rotated in place. h >= nh:
// kv head h - nh, normed and rotated K and raw V go straight to kc/vc at pos.
// Same formulas as rmsnorm (strided sum of squares, tg_sum) + rope + kv_store;
// 128 threads (host), hd <= 256. RoPE on the first rot dims (pairs i, i + rot/2;
// Qwen3: rot = hd); dims rot..hd-1 are normed only.
static inline void qk_head_impl(device float *q, device const float *k, device const float *v,
                                device const float *wq, device const float *wk,
                                device const float *c, device const float *s,
                                device float *kc, device float *vc, uint hd, uint ctx, uint pos,
                                uint nh, float eps, uint rot, uint h, uint t, uint nt, uint sg,
                                uint lane, threadgroup float *buf, threadgroup float *tmp)
{
    bool isq = h < nh;
    uint kh = h - nh;
    device const float *xr = isq ? q + (ulong)h * hd : k + (ulong)kh * hd;
    device const float *w = isq ? wq : wk;
    float ss = 0.0f;
    for (uint i = t; i < hd; i += nt) ss += xr[i] * xr[i];
    ss = tg_sum(ss, buf, sg, lane, (nt + 31) / 32);
    float inv = 1.0f / precise::sqrt(ss / float(hd) + eps);
    for (uint i = t; i < hd; i += nt) tmp[i] = xr[i] * inv * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong off = ((ulong)kh * ctx + pos) * hd;
    device float *o = isq ? q + (ulong)h * hd : kc + off;
    uint half_ = rot / 2;
    for (uint i = t; i < half_; i += nt) {
        float x1 = tmp[i], x2 = tmp[i + half_];
        o[i]         = fma(-x2, s[i], x1 * c[i]);
        o[i + half_] = fma(x1, s[i], x2 * c[i]);
    }
    for (uint i = rot + t; i < hd; i += nt) o[i] = tmp[i];
    if (!isq)
        for (uint i = t; i < hd; i += nt) vc[off + i] = v[(ulong)kh * hd + i];
}

kernel void qk_head(device float       *q   [[buffer(0)]],
                    device const float *k   [[buffer(1)]],
                    device const float *v   [[buffer(2)]],
                    device const float *wq  [[buffer(3)]],
                    device const float *wk  [[buffer(4)]],
                    device const float *c   [[buffer(5)]],
                    device const float *s   [[buffer(6)]],
                    device float       *kc  [[buffer(7)]],
                    device float       *vc  [[buffer(8)]],
                    constant uint      &hd  [[buffer(9)]],
                    constant uint      &ctx [[buffer(10)]],
                    constant uint      &pos [[buffer(11)]],
                    constant uint      &nh  [[buffer(12)]],
                    constant float     &eps [[buffer(13)]],
                    uint h    [[threadgroup_position_in_grid]],
                    uint t    [[thread_position_in_threadgroup]],
                    uint nt   [[threads_per_threadgroup]],
                    uint sg   [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[32];
    threadgroup float tmp[256];
    qk_head_impl(q, k, v, wq, wk, c, s, kc, vc, hd, ctx, pos, nh, eps, hd, h, t, nt, sg, lane, buf, tmp);
}

// qk_head with partial RoPE (Qwen3.5: rot = rot_dim < hd)
kernel void qk_head_rot(device float       *q   [[buffer(0)]],
                        device const float *k   [[buffer(1)]],
                        device const float *v   [[buffer(2)]],
                        device const float *wq  [[buffer(3)]],
                        device const float *wk  [[buffer(4)]],
                        device const float *c   [[buffer(5)]],
                        device const float *s   [[buffer(6)]],
                        device float       *kc  [[buffer(7)]],
                        device float       *vc  [[buffer(8)]],
                        constant uint      &hd  [[buffer(9)]],
                        constant uint      &ctx [[buffer(10)]],
                        constant uint      &pos [[buffer(11)]],
                        constant uint      &nh  [[buffer(12)]],
                        constant float     &eps [[buffer(13)]],
                        constant uint      &rot [[buffer(14)]],
                        uint h    [[threadgroup_position_in_grid]],
                        uint t    [[thread_position_in_threadgroup]],
                        uint nt   [[threads_per_threadgroup]],
                        uint sg   [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[32];
    threadgroup float tmp[256];
    qk_head_impl(q, k, v, wq, wk, c, s, kc, vc, hd, ctx, pos, nh, eps, rot, h, t, nt, sg, lane, buf, tmp);
}

// GQA attention, split along t (flash-decoding) and batched over tokens.
// Threadgroup (kvh, p, b), 256 threads: token b sits at position pos0 + b and
// attends to t = 0..n-1, n = pos0 + b + 1; part p covers t in
// [p*plen, min((p+1)*plen, n)). All `group` query heads of kv head kvh are done
// in one pass over K/V (h = kvh*group + g). Online softmax over tiles of AT
// positions; writes the unnormalised partial {acc[hd], m, l} per (b, h, p):
//   s[t] = dot(q_h, K[t]) * scale, m = max s, l = sum exp(s - m),
//   acc = sum exp(s - m) V[t]
// attn_merge combines the parts in order p = 0..np-1 (no atomics: bit-stable).
// np == 1: the part is the whole row, so acc / l goes straight to out (row
// stride qstr) and the host skips attn_merge.
// Limits (gpu_check): group <= 8, group*hd <= 2048, hd <= 256.
#define AT 64
kernel void attn_part(device const float *q     [[buffer(0)]],
                      device const float *kc    [[buffer(1)]],
                      device const float *vc    [[buffer(2)]],
                      device float       *part  [[buffer(3)]],
                      constant uint      &hd    [[buffer(4)]],
                      constant uint      &ctx   [[buffer(5)]],
                      constant uint      &pos0  [[buffer(6)]],
                      constant uint      &group [[buffer(7)]],
                      constant float     &scale [[buffer(8)]],
                      constant uint      &plen  [[buffer(9)]],
                      constant uint      &qstr  [[buffer(10)]],
                      device float       *out   [[buffer(11)]],
                      uint3 tg   [[threadgroup_position_in_grid]],
                      uint3 ntg  [[threadgroups_per_grid]],
                      uint t     [[thread_index_in_threadgroup]],
                      uint sg    [[simdgroup_index_in_threadgroup]],
                      uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float qs[2048];
    threadgroup float s[8 * AT];
    threadgroup float corr[8];
    threadgroup float lsum[8];
    const uint NT = 256, NSG = 8;
    uint kvh = tg.x, p = tg.y, b = tg.z, nh = ntg.x * group, np = ntg.y;
    uint n = pos0 + b + 1, j0 = p * plen, j1 = min(j0 + plen, n);
    uint G = group, GH = G * hd;
    device const float *qb = q + (ulong)b * qstr + kvh * GH;
    device const float *K = kc + (ulong)kvh * ctx * hd;
    device const float *V = vc + (ulong)kvh * ctx * hd;
    for (uint i = t; i < GH; i += NT) qs[i] = qb[i];
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.0f;          // valid in simdgroup g < G
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint jt = j0; jt < j1; jt += AT) {
        uint nt = min((uint)AT, j1 - jt);
        // scores: one simdgroup per position, all G heads per K row
        for (uint jj = sg; jj < nt; jj += NSG) {
            device const float *kr = K + (ulong)(jt + jj) * hd;
            float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint i = lane; i < hd; i += 32) {
                float kv = kr[i];
                for (uint g = 0; g < G; g++) d[g] += qs[g * hd + i] * kv;
            }
            for (uint g = 0; g < G; g++) {
                float v = simd_sum(d[g]);
                if (lane == 0) s[g * AT + jj] = v * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax, simdgroup g owns head g
        if (sg < G) {
            float tm = -INFINITY;
            for (uint jj = lane; jj < nt; jj += 32) tm = max(tm, s[sg * AT + jj]);
            tm = simd_max(tm);
            float mn = max(m, tm), ts = 0.0f;
            for (uint jj = lane; jj < nt; jj += 32) {
                float e = precise::exp(s[sg * AT + jj] - mn);
                s[sg * AT + jj] = e;
                ts += e;
            }
            ts = simd_sum(ts);
            float c = precise::exp(m - mn);  // 0 on the first tile (m = -inf)
            l = l * c + ts;
            m = mn;
            if (lane == 0) corr[sg] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // acc[o] = acc[o] * corr + sum_j e[j] V[j][i], o = g*hd + i
        for (uint r = 0, o = t; o < GH; r++, o += NT) {
            uint g = o / hd, i = o - g * hd;
            float a = acc[r] * corr[g];
            device const float *vr = V + (ulong)jt * hd + i;
            for (uint jj = 0; jj < nt; jj++) a += s[g * AT + jj] * vr[(ulong)jj * hd];
            acc[r] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (np == 1) {
        if (sg < G && lane == 0) lsum[sg] = l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0, o = t; o < GH; r++, o += NT)
            out[(ulong)b * qstr + kvh * GH + o] = acc[r] / lsum[o / hd];
        return;
    }
    // part layout: [(b*nh + h)*np + p][hd + 2]
    for (uint r = 0, o = t; o < GH; r++, o += NT) {
        uint g = o / hd, i = o - g * hd;
        part[((ulong)(b * nh + kvh * G + g) * np + p) * (hd + 2) + i] = acc[r];
    }
    if (sg < G && lane == 0) {
        device float *pp = part + ((ulong)(b * nh + kvh * G + sg) * np + p) * (hd + 2) + hd;
        pp[0] = m;
        pp[1] = l;
    }
}

// Prefill attention (B > 1): same partials as attn_part, flash-attention style.
// Threadgroup (kvh, p, qb), NS simdgroups (32*NS threads), 8*NS query rows
// R = tb*G + g (tokens b0+tb, QT = 8*NS/G tokens per block); simdgroup sg owns
// rows 8sg..8sg+7. Per tile of FT = 32 positions, K then V is staged in
// threadgroup memory once for all rows; S = Q K^T and O += P V use
// simdgroup_float8x8 (FP32). Row R attends to t < pos0 + b + 1 (causal).
// Specialised on head_dim (HD = 64, 128) so Q/O stay in registers; threadgroup
// rows are padded (+4 floats) against bank conflicts. Host: (8*NS) % group == 0.
#define FT 32
static_assert(FT == 32, "softmax: 4 lanes x 8 positions per row");
#define SP (FT + 4)
#define NS 8
template <uint HD>
kernel void attn_prefill(device const float *q     [[buffer(0)]],
                         device const float *kc    [[buffer(1)]],
                         device const float *vc    [[buffer(2)]],
                         device float       *part  [[buffer(3)]],
                         constant uint      &hd_   [[buffer(4)]],
                         constant uint      &ctx   [[buffer(5)]],
                         constant uint      &pos0  [[buffer(6)]],
                         constant uint      &group [[buffer(7)]],
                         constant float     &scale [[buffer(8)]],
                         constant uint      &plen  [[buffer(9)]],
                         constant uint      &qstr  [[buffer(10)]],
                         constant uint      &B     [[buffer(11)]],
                         uint3 tg   [[threadgroup_position_in_grid]],
                         uint3 ntg  [[threadgroups_per_grid]],
                         uint t     [[thread_index_in_threadgroup]],
                         uint sg    [[simdgroup_index_in_threadgroup]],
                         uint lane  [[thread_index_in_simdgroup]])
{
    constexpr uint HP = HD + 4, ND = HD / 8, NR = 8 * NS, NT = 32 * NS;
    threadgroup float KV[32 * HP];          // Q / O staging (32 rows at a time), K / V tile
    threadgroup float Ss[NR * SP];          // scores -> probabilities, [row][pos]
    threadgroup float Dg[NS * 64];          // diag(corr) per simdgroup
    uint kvh = tg.x, p = tg.y, G = group, QT = NR / G;
    uint nh = ntg.x * G, np = ntg.y;
    uint b0 = tg.z * QT, bend = min(b0 + QT, B);
    uint j0 = p * plen, jend = min(j0 + plen, pos0 + bend);
    device const float *K = kc + (ulong)kvh * ctx * HD;
    device const float *V = vc + (ulong)kvh * ctx * HD;
    for (uint e = lane; e < 64; e += 32) Dg[sg * 64 + e] = 0.0f;
    simdgroup_float8x8 Q[ND], O[ND];
    for (uint k = 0; k < ND; k++) O[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint hf = 0; hf < NR / 32; hf++) {  // Q rows 32hf..32hf+31
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = t; e < 32 * HD; e += NT) {
            uint r = 32 * hf + e / HD, d = e % HD, tb = r / G, g = r - tb * G;
            KV[(e / HD) * HP + d] = b0 + tb < B ? q[(ulong)(b0 + tb) * qstr + (kvh * G + g) * HD + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg / 4 == hf)
            for (uint k = 0; k < ND; k++) simdgroup_load(Q[k], KV + (sg % 4) * 8 * HP + k * 8, HP);
    }
    // softmax state: lane handles row sr = lane / 4 of this simdgroup's 8 rows,
    // positions 8 * (lane % 4) .. +7 of each FT-wide tile (4 lanes per row)
    uint sr = lane / 4, sc = 8 * (lane % 4), SR = sg * 8 + sr;
    float m = -INFINITY, l = 0.0f;
    uint nr = b0 + SR / G < B ? pos0 + b0 + SR / G + 1 : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint jt = j0; jt < jend; jt += FT) {
        uint nt = min((uint)FT, jend - jt);
        for (uint e = t; e < FT * HD / 4; e += NT) {
            uint r = e / (HD / 4), d = (e % (HD / 4)) * 4;
            float4 v = r < nt ? *(device const float4 *)(K + (ulong)(jt + r) * HD + d) : float4(0.0f);
            *(threadgroup float4 *)(KV + r * HP + d) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < FT / 8; c++) {
            simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), Kt;
            for (uint k = 0; k < ND; k++) {
                simdgroup_load(Kt, KV + c * 8 * HP + k * 8, HP, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S, Q[k], Kt, S);
            }
            simdgroup_store(S, Ss + sg * 8 * SP + c * 8, SP);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup float *sp = Ss + SR * SP + sc;
            float v[8], e[8];
            float mx = -INFINITY;
            for (uint i = 0; i < 8; i++) {
                bool ok = sc + i < nt && jt + sc + i < nr;
                v[i] = ok ? sp[i] * scale : -INFINITY;
                mx = max(mx, v[i]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            float mn = max(m, mx);
            float sum = 0.0f;
            for (uint i = 0; i < 8; i++) {
                e[i] = v[i] == -INFINITY ? 0.0f : precise::exp(v[i] - mn);
                sum += e[i];
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            float c = mn == -INFINITY ? 1.0f : precise::exp(m - mn);
            l = l * c + sum;
            m = mn;
            for (uint i = 0; i < 8; i++) sp[i] = e[i];
            if (lane % 4 == 0) Dg[sg * 64 + sr * 9] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 D;
        simdgroup_load(D, Dg + sg * 64, 8);
        for (uint k = 0; k < ND; k++) {
            simdgroup_float8x8 o = O[k];
            simdgroup_multiply(O[k], D, o);
        }
        for (uint e = t; e < FT * HD / 4; e += NT) {
            uint r = e / (HD / 4), d = (e % (HD / 4)) * 4;
            float4 v = r < nt ? *(device const float4 *)(V + (ulong)(jt + r) * HD + d) : float4(0.0f);
            *(threadgroup float4 *)(KV + r * HP + d) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0; kb < FT / 8; kb++) {
            simdgroup_float8x8 P, Vb;
            simdgroup_load(P, Ss + sg * 8 * SP + kb * 8, SP);
            for (uint k = 0; k < ND; k++) {
                simdgroup_load(Vb, KV + kb * 8 * HP + k * 8, HP);
                simdgroup_multiply_accumulate(O[k], P, Vb, O[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint hf = 0; hf < NR / 32; hf++) {  // O rows 32hf..32hf+31
        if (sg / 4 == hf) {
            for (uint k = 0; k < ND; k++) simdgroup_store(O[k], KV + (sg % 4) * 8 * HP + k * 8, HP);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 8 * HD; e += 32) {
                uint r = e / HD, d = e % HD, R = sg * 8 + r, tb = R / G, b = b0 + tb;
                if (b < B)
                    part[((ulong)(b * nh + kvh * G + R - tb * G) * np + p) * (HD + 2) + d] =
                        KV[((sg % 4) * 8 + r) * HP + d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        uint tb = SR / G, b = b0 + tb;
        if (lane % 4 == 0 && b < B) {
            device float *pp = part + ((ulong)(b * nh + kvh * G + SR - tb * G) * np + p) * (HD + 2) + HD;
            pp[0] = m;
            pp[1] = l;
        }
    }
}
#define ATTN_PREFILL(hd) \
    template [[host_name("attn_prefill_" #hd)]] kernel void attn_prefill<hd>( \
        device const float *, device const float *, device const float *, device float *, \
        constant uint &, constant uint &, constant uint &, constant uint &, constant float &, \
        constant uint &, constant uint &, constant uint &, uint3, uint3, uint, uint, uint);
ATTN_PREFILL(128)
ATTN_PREFILL(64)

// out[b*qstr + h*hd + i] = sum_p acc_p[i] e^(m_p - M) / sum_p l_p e^(m_p - M)
// threadgroup (h, b), hd threads; part 0 is never empty so M is finite.
kernel void attn_merge(device const float *part [[buffer(0)]],
                       device float       *out  [[buffer(1)]],
                       constant uint      &hd   [[buffer(2)]],
                       constant uint      &np   [[buffer(3)]],
                       constant uint      &qstr [[buffer(4)]],
                       uint2 tg   [[threadgroup_position_in_grid]],
                       uint2 ntg  [[threadgroups_per_grid]],
                       uint i     [[thread_index_in_threadgroup]])
{
    uint h = tg.x, b = tg.y, nh = ntg.x;
    device const float *pp = part + (ulong)(b * nh + h) * np * (hd + 2);
    float M = -INFINITY;
    for (uint p = 0; p < np; p++) M = max(M, pp[p * (hd + 2) + hd]);
    float a = 0.0f, l = 0.0f;
    for (uint p = 0; p < np; p++) {
        device const float *x = pp + p * (hd + 2);
        float e = precise::exp(x[hd] - M);
        a += x[i] * e;
        l += x[hd + 1] * e;
    }
    out[(ulong)b * qstr + h * hd + i] = a / l;
}

// ---------------------------------------------------------------------------
// Batched prefill (B tokens at positions pos0 .. pos0+B-1)
// ---------------------------------------------------------------------------

// 16 weights k0 + 16*lh .. +16 of a row, dequantised (one Q8_0 / Q4 block k0/32)
template <int WT>
static inline void wload16(device const char *row, uint K, uint k0, uint lh, thread float4 *w)
{
    uint b = k0 / 32;
    if (WT == 0) {
        float sc = float(((device const half *)(row + K))[b]);
        device const char4 *q = (device const char4 *)(row + k0 + 16 * lh);
        for (uint u = 0; u < 4; u++) w[u] = float4(q[u]) * sc;
        return;
    }
    device const uchar4 *q = (device const uchar4 *)(row + (b >> 1) * 32 + 16 * lh);
    uchar sh = uchar((b & 1) * 4);
    if (WT == 1) {
        float sc = float(((device const half *)(row + K / 2))[b]);
        for (uint u = 0; u < 4; u++) w[u] = (float4((q[u] >> sh) & uchar4(15)) - 8.0f) * sc;
        return;
    }
    float sc, mn;
    q4k_sm(row + K / 2 + (b / 8) * 16, b % 8, sc, mn);
    for (uint u = 0; u < 4; u++) w[u] = float4((q[u] >> sh) & uchar4(15)) * sc - mn;
}

// out[b][r] = sum_k W[r][k] x[b][k]   (x, out row-major; matmul_q8 / matmul_q4_0 /
// matmul_q4k: Q8_0 / Q4_0 / Q4_K rows, see row_bytes / wload16)
// Threadgroup tile: 64 rows x 32 tokens, 128 threads = 4 simdgroups, each
// 16 rows x 32 tokens = 4 x 2 simdgroup_float8x8 accumulators. K steps by one
// weight block (32): the block is dequantised (wload16) into threadgroup memory.
// FP32 throughout. Rows >= M and tokens >= B are zero-filled / not stored.
// Grid: (ceil(M/64), ceil(B/32)). K % 32 == 0.
template <int WT>
kernel void matmul_w(device const char  *W   [[buffer(0)]],
                      device const float *x   [[buffer(1)]],
                      device float       *out [[buffer(2)]],
                      constant uint      &K   [[buffer(3)]],
                      constant uint      &M   [[buffer(4)]],
                      constant uint      &B   [[buffer(5)]],
                      uint2 tg   [[threadgroup_position_in_grid]],
                      uint t     [[thread_index_in_threadgroup]],
                      uint sg    [[simdgroup_index_in_threadgroup]])
{
    // Tiles in 8x8-blocked layout (each 8x8 block = 64 contiguous floats, so
    // simdgroup_load has stride 8: no bank conflicts, no transposed load).
    // Same scheme as llama.cpp kernel_mul_mm (prec_f32), kept in FP32.
    //   Wb: block (kb, rb) at 64*(8*kb + rb), element [k%8][row%8]  (k x row)
    //   Xb: block (kb, tb) at 64*(4*kb + tb), element [tok%8][k%8]  (tok x k)
    threadgroup float Wb[64 * 32];
    threadgroup float Xb[32 * 32];
    uint r0 = tg.x * 64, b0 = tg.y * 32;
    uint nr = min(64u, M - r0), nb = min(32u, B - b0);
    ulong rs = row_bytes<WT>(K);
    // W loader: row lr (clamped into the tile), 16 k's from 16*lh
    uint lr = min(t / 2, nr - 1), lh = t % 2;
    device const char *wrow = W + (ulong)(r0 + lr) * rs;
    // x loader: token lt (clamped), 8 k's from 8*lk
    uint lt = min(t / 4, nb - 1), lk = t % 4;
    device const float *xrow = x + (ulong)(b0 + lt) * K + 8 * lk;
    threadgroup float *wdst = Wb + 64 * (8 * (2 * lh) + lr / 8) + lr % 8;
    threadgroup float *xdst = Xb + 64 * (4 * lk + lt / 8) + 8 * (lt % 8);
    // simdgroup sg: rows 32*(sg&1) .. +32, tokens 16*(sg>>1) .. +16
    threadgroup const float *wsg = Wb + 4 * 64 * (sg & 1);
    threadgroup const float *xsg = Xb + 2 * 64 * (sg >> 1);
    simdgroup_float8x8 acc[8];                  // acc[i]: tokens 8*(i/4), rows 8*(i%4)
    for (uint i = 0; i < 8; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < K; k0 += 32) {
        float4 w[4];
        wload16<WT>(wrow, K, k0, lh, w);
        device const float4 *x4 = (device const float4 *)(xrow + k0);
        float4 xa = x4[0], xc = x4[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 16; i++)           // k = 16*lh + i -> block kb = 2*lh + i/8
            wdst[64 * 8 * (i / 8) + 8 * (i % 8)] = w[i / 4][i % 4];
        *(threadgroup float4 *)(xdst)     = xa;
        *(threadgroup float4 *)(xdst + 4) = xc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wl = wsg, *xl = xsg;
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 ma[4], mb[2];
            for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], wl + 64 * i, 8);
            for (uint i = 0; i < 2; i++) simdgroup_load(mb[i], xl + 64 * i, 8);
            for (uint i = 0; i < 8; i++) simdgroup_multiply_accumulate(acc[i], mb[i / 4], ma[i % 4], acc[i]);
            wl += 8 * 64;
            xl += 4 * 64;
        }
    }
    uint rr = 32 * (sg & 1), bb = 16 * (sg >> 1);
    if (nr == 64 && nb == 32) {
        device float *C = out + (ulong)(b0 + bb) * M + r0 + rr;
        for (uint i = 0; i < 8; i++)
            simdgroup_store(acc[i], C + 8 * (i % 4) + (ulong)8 * M * (i / 4), M);
        return;
    }
    // partial tile: stage [token][row] in Wb, then bounds-checked copy
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; i++)
        simdgroup_store(acc[i], Wb + (bb + 8 * (i / 4)) * 64 + rr + 8 * (i % 4), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < 32 * 64; e += 128) {
        uint eb = e / 64, er = e % 64;
        if (eb < nb && er < nr) out[(ulong)(b0 + eb) * M + r0 + er] = Wb[e];
    }
}

#define MATMUL_INST(WT, T) template [[host_name("matmul_" #T)]] kernel void matmul_w<WT>( \
    device const char *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]], \
    constant uint &K [[buffer(3)]], constant uint &M [[buffer(4)]], constant uint &B [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]);
MATMUL_INST(0, q8)
MATMUL_INST(1, q4_0)
MATMUL_INST(2, q4k)

// x[b][i] = emb[ids[b]][i]  (row stride rs bytes: embed_q8_b / embed_q4_0_b)
// grid (ceil(K/256), B) x 256
#define EMBEDB_KERNEL(WT, T)                                                           \
kernel void embed_##T##_b(device const char *emb [[buffer(0)]],                        \
                          device const uint *ids [[buffer(1)]],                        \
                          device float      *x   [[buffer(2)]],                        \
                          constant uint     &K   [[buffer(3)]],                        \
                          constant uint     &rs  [[buffer(4)]],                        \
                          uint2 tg [[threadgroup_position_in_grid]],                   \
                          uint t   [[thread_index_in_threadgroup]])                    \
{                                                                                      \
    uint i = tg.x * 256 + t, b = tg.y;                                                 \
    if (i >= K) return;                                                                \
    x[(ulong)b * K + i] = weight_at<WT>(emb + (ulong)ids[b] * rs, K, i);               \
}
EMBEDB_KERNEL(0, q8)
EMBEDB_KERNEL(1, q4_0)

// split-half RoPE, token b uses cos/sin row b (hd/2 each); v rows of `str`
// floats, `n` = heads * hd/2 pairs per token. grid (ceil(n/64), B) x 64
kernel void rope_b(device float       *v   [[buffer(0)]],
                   device const float *c   [[buffer(1)]],
                   device const float *s   [[buffer(2)]],
                   constant uint      &hd  [[buffer(3)]],
                   constant uint      &n   [[buffer(4)]],
                   constant uint      &str [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint t   [[thread_index_in_threadgroup]])
{
    uint id = tg.x * 64 + t, b = tg.y;
    if (id >= n) return;
    uint half_ = hd / 2, h = id / half_, i = id % half_;
    device float *p = v + (ulong)b * str + h * hd;
    device const float *cb = c + b * half_, *sb = s + b * half_;
    float x1 = p[i], x2 = p[i + half_];
    p[i]         = fma(-x2, sb[i], x1 * cb[i]);
    p[i + half_] = fma(x1, sb[i], x2 * cb[i]);
}

// cache[h][pos0+b][i] = k/v[b][h*hd + i]; grid (ceil(n/128), B) x 128, n = kv_dim
kernel void kv_store_b(device const float *k    [[buffer(0)]],
                       device const float *v    [[buffer(1)]],
                       device float       *kc   [[buffer(2)]],
                       device float       *vc   [[buffer(3)]],
                       constant uint      &hd   [[buffer(4)]],
                       constant uint      &ctx  [[buffer(5)]],
                       constant uint      &pos0 [[buffer(6)]],
                       constant uint      &n    [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint t   [[thread_index_in_threadgroup]])
{
    uint id = tg.x * 128 + t, b = tg.y;
    if (id >= n) return;
    uint h = id / hd, i = id % hd;
    ulong off = ((ulong)h * ctx + pos0 + b) * hd + i;
    kc[off] = k[(ulong)b * n + id];
    vc[off] = v[(ulong)b * n + id];
}

// x += y
kernel void vec_add(device float       *x [[buffer(0)]],
                    device const float *y [[buffer(1)]],
                    constant uint      &n [[buffer(2)]],
                    uint i [[thread_position_in_grid]])
{
    if (i < n) x[i] += y[i];
}

// g = silu(g) * u (batched prefill)
kernel void silu_mul(device float       *g [[buffer(0)]],
                     device const float *u [[buffer(1)]],
                     constant uint      &n [[buffer(2)]],
                     uint i [[thread_position_in_grid]])
{
    if (i < n) g[i] = silu_mul_f(g[i], u[i]);
}

// out[0] = argmax x[0..n) (first index of the maximum, like the CPU
// _argmax_f32). One threadgroup; thread t scans t, t+nt, .. in order with a
// strict >, then (value, index) pairs reduce with ties to the smaller index.
static inline void am_pick(thread float &v, thread uint &i, float v2, uint i2)
{
    if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
}

kernel void argmax_f32(device const float *x   [[buffer(0)]],
                       constant uint      &n   [[buffer(1)]],
                       device uint        *out [[buffer(2)]],
                       uint t    [[thread_position_in_threadgroup]],
                       uint nt   [[threads_per_threadgroup]],
                       uint sg   [[simdgroup_index_in_threadgroup]],
                       uint nsg  [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float bv[32];
    threadgroup uint bi[32];
    float v = -INFINITY;
    uint idx = 0xffffffffu;
    if (t < n) { v = x[t]; idx = t; }
    for (uint i = t + nt; i < n; i += nt) {
        float y = x[i];
        if (y > v) { v = y; idx = i; }
    }
    for (ushort o = 16; o > 0; o /= 2) am_pick(v, idx, simd_shuffle_xor(v, o), simd_shuffle_xor(idx, o));
    if (lane == 0) { bv[sg] = v; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        v = lane < nsg ? bv[lane] : -INFINITY;
        idx = lane < nsg ? bi[lane] : 0xffffffffu;
        for (ushort o = 16; o > 0; o /= 2) am_pick(v, idx, simd_shuffle_xor(v, o), simd_shuffle_xor(idx, o));
        if (lane == 0) out[0] = idx;
    }
}

// ---------------------------------------------------------------------------
// Qwen3.5 (.asmbin v3, M6.2): same formulas as kernels/deltanet.S and
// engine/forward35.S (CPU), FP32 throughout (the CPU computes softplus, the
// decay and beta in f64; Metal has no f64, so here they are f32 precise::).
// ---------------------------------------------------------------------------

// x *= sigmoid(g): e = exp(-|g|), num = (g < 0) ? e : 1, x * num / (1 + e)
kernel void sigmoid_mul(device float       *x [[buffer(0)]],
                        device const float *g [[buffer(1)]],
                        constant uint      &n [[buffer(2)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float gv = g[i], e = precise::exp(-fabs(gv));
    float num = gv < 0.0f ? e : 1.0f;
    x[i] = x[i] * num / (1.0f + e);
}

// One Gated DeltaNet step of every head of a layer: threadgroup h = head, 128
// threads (Dk = Dv = 128); thread j owns channel j of the head's q, k, v, z and
// column j of its state S[key][value] (S rows of 128 floats, so the 128
// threads read one row together).
//   a = W_a[h] . xb, b = W_b[h] . xb
//   y = silu(((h0*w0 + h1*w1) + h2*w2) + x*w3) per conv channel, history <- [h1, h2, x]
//   q = l2norm(q) * qs, k = l2norm(k)          (l2norm: 1 / sqrt(sum + 1e-6))
//   sp = a + dt_bias, softplus = sp > 20 ? sp : log(1 + exp(sp))
//   dec = exp(softplus * negExpA), beta = 1 / (1 + exp(-b))
//   kv = S^T k, delta = (v - dec*kv) * beta, S = dec*S + k (x) delta, o = S^T q
//   out = silu(z) * (rmsnorm(o) * gnorm_w)
// p = [q | k | v (convd = 3 * H * 128) | z (H * 128)] projections of this token.
kernel void deltanet_step(device const float *p    [[buffer(0)]],
                          device const float *xb   [[buffer(1)]],
                          device const float *wa   [[buffer(2)]],
                          device const float *wb   [[buffer(3)]],
                          device const float *cw   [[buffer(4)]],
                          device float       *hist [[buffer(5)]],
                          device const float *nega [[buffer(6)]],
                          device const float *dtb  [[buffer(7)]],
                          device const float *gw   [[buffer(8)]],
                          device float       *S    [[buffer(9)]],
                          device float       *out  [[buffer(10)]],
                          constant uint      &dim  [[buffer(11)]],
                          constant uint      &convd [[buffer(12)]],
                          constant float     &qs   [[buffer(13)]],
                          constant float     &eps  [[buffer(14)]],
                          uint h    [[threadgroup_position_in_grid]],
                          uint j    [[thread_position_in_threadgroup]],
                          uint sg   [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]])
{
    const uint D = 128, NSG = 4;
    threadgroup float buf[32];
    threadgroup float qv[D], kv[D];
    uint vald = convd / 3;
    float da = 0.0f, db = 0.0f;
    device const float *ra = wa + (ulong)h * dim, *rb = wb + (ulong)h * dim;
    for (uint i = j; i < dim; i += D) {
        float x = xb[i];
        da += ra[i] * x;
        db += rb[i] * x;
    }
    float a = tg_sum(da, buf, sg, lane, NSG);
    float b = tg_sum(db, buf, sg, lane, NSG);
    float y[3];
    for (uint r = 0; r < 3; r++) {
        uint ch = r * vald + h * D + j;
        float h0 = hist[ch], h1 = hist[convd + ch], h2 = hist[2 * convd + ch], x = p[ch];
        float acc = ((h0 * cw[ch] + h1 * cw[convd + ch]) + h2 * cw[2 * convd + ch]) + x * cw[3 * convd + ch];
        hist[ch] = h1;
        hist[convd + ch] = h2;
        hist[2 * convd + ch] = x;
        y[r] = silu_mul_f(acc, 1.0f);
    }
    float sq = tg_sum(y[0] * y[0], buf, sg, lane, NSG);
    float sk = tg_sum(y[1] * y[1], buf, sg, lane, NSG);
    qv[j] = (y[0] * (1.0f / precise::sqrt(sq + 1e-6f))) * qs;
    kv[j] = y[1] * (1.0f / precise::sqrt(sk + 1e-6f));
    float sp = a + dtb[h];
    float soft = sp > 20.0f ? sp : precise::log(1.0f + precise::exp(sp));
    float dec = precise::exp(soft * nega[h]);
    float beta = 1.0f / (1.0f + precise::exp(-b));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *Sc = S + (ulong)h * D * D + j;
    float kvs = 0.0f;
    for (uint i = 0; i < D; i++) kvs += Sc[i * D] * kv[i];
    float delta = (y[2] - dec * kvs) * beta;
    float o = 0.0f;
    for (uint i = 0; i < D; i++) {
        float sv = dec * Sc[i * D] + kv[i] * delta;
        Sc[i * D] = sv;
        o += sv * qv[i];
    }
    float so = tg_sum(o * o, buf, sg, lane, NSG);
    float on = o * (1.0f / precise::sqrt(so / float(D) + eps)) * gw[j];
    out[h * D + j] = silu_mul_f(p[convd + h * D + j], on);
}
