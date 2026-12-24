"""GPU-only fused CUDA kernels for channel estimation and equalization."""
import math
from ..common.backend import xp

_SRC = r'''
#define CUDART_INF_F __int_as_float(0x7f800000)
#define CUDART_PI_F 3.14159265358979323846f

__device__ inline float to_bf16(float v) {
    if (!isfinite(v)) return v;
    unsigned int bits = __float_as_uint(v);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    bits &= 0xFFFF0000u;
    return __uint_as_float(bits);
}

__device__ inline float2 to_cbf16(float2 v) {
    return make_float2(to_bf16(v.x), to_bf16(v.y));
}

__device__ inline float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ inline float2 cmul_conj(float2 a, float2 b) {
    // a * conj(b)
    return make_float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

extern "C" __global__ void eq_1xn_kernel(
    const float2* __restrict__ rx,
    const float2* __restrict__ ch,
    const float* __restrict__ nvar,
    float2* __restrict__ out_sym,
    float* __restrict__ out_nv,
    int nof_ports,
    int nof_re,
    double tx_scaling
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nof_re) return;

    bool ok = true;
    double ch_mod_sq = 0.0;
    double nvar_acc = 0.0;
    double re_x = 0.0;
    double re_y = 0.0;

    for (int p = 0; p < nof_ports; ++p) {
        double nv_p = (double)nvar[p];
        float2 h_raw = ch[p * nof_re + idx];
        float2 y_raw = rx[p * nof_re + idx];
        if (!(isfinite(nv_p) && nv_p > 0.0 && isfinite(h_raw.x) && isfinite(h_raw.y))) {
            ok = false;
            break;
        }
        float2 h_f = to_cbf16(h_raw);
        float2 y_f = to_cbf16(y_raw);
        double hx = (double)h_f.x, hy = (double)h_f.y;
        double yx = (double)y_f.x, yy = (double)y_f.y;
        double h_norm = hx * hx + hy * hy;
        ch_mod_sq += h_norm;
        nvar_acc += h_norm * nv_p;
        re_x += yx * hx + yy * hy;
        re_y += yy * hx - yx * hy;
    }

    double d_pinv = tx_scaling * ch_mod_sq;
    if (ok && isfinite(d_pinv) && d_pinv > 0.0) {
        double d_rcp = 1.0 / d_pinv;
        out_sym[idx] = make_float2((float)(re_x * d_rcp), (float)(re_y * d_rcp));
        float nv_out = (float)(nvar_acc * d_rcp * d_rcp);
        out_nv[idx] = isfinite(nv_out) ? nv_out : CUDART_INF_F;
    } else {
        out_sym[idx] = make_float2(0.0f, 0.0f);
        out_nv[idx] = CUDART_INF_F;
    }
}

extern "C" __global__ void eq_2xn_kernel(
    const float2* __restrict__ rx,
    const float2* __restrict__ ch,
    const float* __restrict__ nvar,
    float2* __restrict__ out_sym,
    float* __restrict__ out_nv,
    int nof_ports,
    int nof_re,
    double tx_scaling
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nof_re) return;

    bool ok = true;
    double2 h0_arr[4];
    double2 h1_arr[4];
    double nv_arr[4];

    double h0_norm_sq = 0.0;
    double h1_norm_sq = 0.0;
    double xi_x = 0.0, xi_y = 0.0;
    double m0_x = 0.0, m0_y = 0.0;
    double m1_x = 0.0, m1_y = 0.0;

    for (int p = 0; p < nof_ports; ++p) {
        double nv_p = (double)nvar[p];
        float2 h0_raw = ch[(p * 2 + 0) * nof_re + idx];
        float2 h1_raw = ch[(p * 2 + 1) * nof_re + idx];
        float2 y_raw = rx[p * nof_re + idx];
        if (!(isfinite(nv_p) && nv_p > 0.0 &&
              isfinite(h0_raw.x) && isfinite(h0_raw.y) &&
              isfinite(h1_raw.x) && isfinite(h1_raw.y))) {
            ok = false;
            break;
        }
        float2 h0_f = to_cbf16(h0_raw);
        float2 h1_f = to_cbf16(h1_raw);
        float2 y_f = to_cbf16(y_raw);

        double h0x = (double)h0_f.x, h0y = (double)h0_f.y;
        double h1x = (double)h1_f.x, h1y = (double)h1_f.y;
        double yx = (double)y_f.x, yy = (double)y_f.y;

        h0_arr[p] = make_double2(h0x, h0y);
        h1_arr[p] = make_double2(h1x, h1y);
        nv_arr[p] = nv_p;

        h0_norm_sq += h0x * h0x + h0y * h0y;
        h1_norm_sq += h1x * h1x + h1y * h1y;

        // xi += conj(h0) * h1
        xi_x += h0x * h1x + h0y * h1y;
        xi_y += h0x * h1y - h0y * h1x;

        // m0 += conj(h0) * y
        m0_x += h0x * yx + h0y * yy;
        m0_y += h0x * yy - h0y * yx;

        // m1 += conj(h1) * y
        m1_x += h1x * yx + h1y * yy;
        m1_y += h1x * yy - h1y * yx;
    }

    double xi_mod_sq = xi_x * xi_x + xi_y * xi_y;
    double d_pinv = tx_scaling * (h0_norm_sq * h1_norm_sq - xi_mod_sq);

    if (ok && isfinite(d_pinv) && d_pinv > 0.0) {
        double d_rcp = 1.0 / d_pinv;

        // xi * m1
        double xm1_x = xi_x * m1_x - xi_y * m1_y;
        double xm1_y = xi_x * m1_y + xi_y * m1_x;
        double s0_x = (h1_norm_sq * m0_x - xm1_x) * d_rcp;
        double s0_y = (h1_norm_sq * m0_y - xm1_y) * d_rcp;

        // conj(xi) * m0
        double xic_x = xi_x, xic_y = -xi_y;
        double xcm0_x = xic_x * m0_x - xic_y * m0_y;
        double xcm0_y = xic_x * m0_y + xic_y * m0_x;
        double s1_x = (h0_norm_sq * m1_x - xcm0_x) * d_rcp;
        double s1_y = (h0_norm_sq * m1_y - xcm0_y) * d_rcp;

        double nv0 = 0.0;
        double nv1 = 0.0;
        for (int p = 0; p < nof_ports; ++p) {
            double ch0x = h0_arr[p].x, ch0y = -h0_arr[p].y;
            double ch1x = h1_arr[p].x, ch1y = -h1_arr[p].y;

            double xch1_x = xi_x * ch1x - xi_y * ch1y;
            double xch1_y = xi_x * ch1y + xi_y * ch1x;
            double w0x = (h1_norm_sq * ch0x - xch1_x) * d_rcp;
            double w0y = (h1_norm_sq * ch0y - xch1_y) * d_rcp;

            double xch0_x = xic_x * ch0x - xic_y * ch0y;
            double xch0_y = xic_x * ch0y + xic_y * ch0x;
            double w1x = (h0_norm_sq * ch1x - xch0_x) * d_rcp;
            double w1y = (h0_norm_sq * ch1y - xch0_y) * d_rcp;

            nv0 += (w0x * w0x + w0y * w0y) * nv_arr[p];
            nv1 += (w1x * w1x + w1y * w1y) * nv_arr[p];
        }

        out_sym[idx] = make_float2((float)s0_x, (float)s0_y);
        out_sym[nof_re + idx] = make_float2((float)s1_x, (float)s1_y);
        float nv0_f = (float)nv0;
        float nv1_f = (float)nv1;
        out_nv[idx] = isfinite(nv0_f) ? nv0_f : CUDART_INF_F;
        out_nv[nof_re + idx] = isfinite(nv1_f) ? nv1_f : CUDART_INF_F;
    } else {
        out_sym[idx] = make_float2(0.0f, 0.0f);
        out_sym[nof_re + idx] = make_float2(0.0f, 0.0f);
        out_nv[idx] = CUDART_INF_F;
        out_nv[nof_re + idx] = CUDART_INF_F;
    }
}

extern "C" __global__ void edge_fit_kernel(
    const float2* __restrict__ ls,
    float4* __restrict__ left_fit,
    float4* __restrict__ right_fit,
    int rows,
    int width,
    int nvirtual
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const float2* r_ls = ls + row * width;
    float center = 0.5f * (float)(nvirtual - 1);
    float denom = 0.0f;
    for (int i = 0; i < nvirtual; ++i) {
        float c = (float)i - center;
        denom += c * c;
    }

    // Left edge: [0 .. nvirtual-1], Right edge: [width-nvirtual .. width-1]
    for (int side = 0; side < 2; ++side) {
        int base_idx = (side == 0) ? 0 : (width - nvirtual);
        float amp_sum = 0.0f, amp_c = 0.0f;
        float ph_sum = 0.0f, ph_c = 0.0f;
        float prev_raw = 0.0f;
        float cur_ph = 0.0f;

        for (int i = 0; i < nvirtual; ++i) {
            float2 v = r_ls[base_idx + i];
            float amp = hypotf(v.x, v.y);
            float raw = atan2f(v.y, v.x);
            if (i == 0) {
                cur_ph = raw;
            } else {
                float diff = raw - prev_raw;
                diff = fmodf(diff + CUDART_PI_F, 2.0f * CUDART_PI_F);
                if (diff < 0.0f) diff += 2.0f * CUDART_PI_F;
                diff -= CUDART_PI_F;
                cur_ph += diff;
            }
            prev_raw = raw;
            float c = (float)i - center;
            amp_sum += amp;
            amp_c += amp * c;
            ph_sum += cur_ph;
            ph_c += cur_ph * c;
        }
        float4 fit = make_float4(amp_sum / (float)nvirtual, amp_c / denom,
                                 ph_sum / (float)nvirtual, ph_c / denom);
        if (side == 0) left_fit[row] = fit;
        else right_fit[row] = fit;
    }
}

extern "C" __global__ void smooth_freq_kernel(
    const float2* __restrict__ ls,
    const float4* __restrict__ left_fit,
    const float4* __restrict__ right_fit,
    const float* __restrict__ coefs,
    float2* __restrict__ filtered,
    int rows,
    int width,
    int nvirtual,
    int ncoefs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (i >= width || row >= rows) return;

    const float2* r_ls = ls + row * width;
    int half_c = ncoefs / 2;
    float center = 0.5f * (float)(nvirtual - 1);
    float4 lf = left_fit[row];
    float4 rf = right_fit[row];

    float2 acc = make_float2(0.0f, 0.0f);
    for (int t = 0; t < ncoefs; ++t) {
        // numpy.convolve(enlarged, coefs, 'same') at index (nvirtual + i)
        int src = i + half_c - t;
        float2 sample;
        if (src >= 0 && src < width) {
            sample = r_ls[src];
        } else if (src < 0) {
            // Virtual left: src in [-nvirtual, -1]
            if (src >= -nvirtual) {
                float off = (float)src - center;
                float amp = lf.x + lf.y * off;
                float ph = lf.z + lf.w * off;
                sample = make_float2(amp * cosf(ph), amp * sinf(ph));
            } else {
                sample = make_float2(0.0f, 0.0f);
            }
        } else {
            // Virtual right: src in [width, width + nvirtual - 1]
            int r_idx = src - width;
            if (r_idx < nvirtual) {
                float off = (float)(nvirtual + r_idx) - center;
                float amp = rf.x + rf.y * off;
                float ph = rf.z + rf.w * off;
                sample = make_float2(amp * cosf(ph), amp * sinf(ph));
            } else {
                sample = make_float2(0.0f, 0.0f);
            }
        }
        float c = coefs[t];
        acc.x += sample.x * c;
        acc.y += sample.y * c;
    }
    filtered[row * width + i] = acc;
}

extern "C" __global__ void interp_expand_kernel(
    const float2* __restrict__ filtered,
    const float* __restrict__ epochs,
    const float* __restrict__ cfo,
    float2* __restrict__ h_full,
    int rows,
    int width,
    int n_sym,
    int n_sc,
    int l0,
    int s_alloc,
    int k0,
    int enable_cbf16
) {
    int k_rel = blockIdx.x * blockDim.x + threadIdx.x;
    int s_rel = blockIdx.y;
    int row = blockIdx.z;
    int k_alloc = width * 2;
    if (k_rel >= k_alloc || s_rel >= s_alloc || row >= rows) return;

    const float2* r_filt = filtered + row * width;
    float2 val;
    if ((k_rel & 1) == 0) {
        val = r_filt[k_rel >> 1];
    } else {
        int idx = k_rel >> 1;
        if (idx + 1 < width) {
            float2 a = r_filt[idx];
            float2 b = r_filt[idx + 1];
            val = make_float2(a.x + (b.x - a.x) * 0.5f, a.y + (b.y - a.y) * 0.5f);
        } else {
            val = r_filt[width - 1];
        }
    }
    if (enable_cbf16) {
        val = to_cbf16(val);
    }

    int l_abs = l0 + s_rel;
    float angle = 2.0f * CUDART_PI_F * epochs[l_abs] * cfo[row];
    float2 rot = make_float2(cosf(angle), sinf(angle));
    float2 out_val = cmul(rot, val);
    if (enable_cbf16) {
        out_val = to_cbf16(out_val);
    }

    h_full[((row * n_sym + l_abs) * n_sc) + (k0 + k_rel)] = out_val;
}

__device__ inline float2 load_ls_prod(
    const float2* __restrict__ grid,
    const float2* __restrict__ pilots,
    const int* __restrict__ pl,
    const int* __restrict__ pk,
    int rx,
    int layer,
    int m,
    int w,
    int nof_layers,
    int n_sym,
    int n_sc,
    int count,
    int width
) {
    int sym = pl[m];
    int row_off = (rx * n_sym + sym) * n_sc;
    int p_base = (layer * count + m) * width;
    if (nof_layers == 1) {
        float2 y = grid[row_off + pk[w]];
        float2 p = pilots[p_base + w];
        float pe = p.x * p.x + p.y * p.y;
        float2 prod = cmul_conj(y, p);
        return make_float2(prod.x / pe, prod.y / pe);
    } else {
        int w0 = w & ~1;
        int w1 = w0 + 1;
        float2 y0 = grid[row_off + pk[w0]];
        float2 p0 = pilots[p_base + w0];
        float pe0 = p0.x * p0.x + p0.y * p0.y;
        float2 pr0 = cmul_conj(y0, p0);

        float2 y1 = grid[row_off + pk[w1]];
        float2 p1 = pilots[p_base + w1];
        float pe1 = p1.x * p1.x + p1.y * p1.y;
        float2 pr1 = cmul_conj(y1, p1);

        return make_float2(0.5f * (pr0.x / pe0 + pr1.x / pe1),
                           0.5f * (pr0.y / pe0 + pr1.y / pe1));
    }
}

extern "C" __global__ void ls_cfo_kernel(
    const float2* __restrict__ grid,
    const float2* __restrict__ pilots,
    const int* __restrict__ pl,
    const int* __restrict__ pk,
    const float* __restrict__ epochs,
    float2* __restrict__ ls,
    float* __restrict__ cfo,
    int nof_layers,
    int n_sym,
    int n_sc,
    int count,
    int width
) {
    int row = blockIdx.x;
    int rx = row / nof_layers;
    int layer = row % nof_layers;
    int tid = threadIdx.x;

    __shared__ float s_re[128];
    __shared__ float s_im[128];
    __shared__ float s_cfo;

    if (count > 1) {
        float cr = 0.0f;
        float ci = 0.0f;
        for (int w = tid; w < width; w += 128) {
            float2 p0 = load_ls_prod(grid, pilots, pl, pk, rx, layer, 0, w, nof_layers, n_sym, n_sc, count, width);
            float2 p1 = load_ls_prod(grid, pilots, pl, pk, rx, layer, 1, w, nof_layers, n_sym, n_sc, count, width);
            float2 corr = cmul_conj(p1, p0);
            cr += corr.x;
            ci += corr.y;
        }
        s_re[tid] = cr;
        s_im[tid] = ci;
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_re[tid] += s_re[tid + stride];
                s_im[tid] += s_im[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float phase = atan2f(s_im[0], s_re[0]);
            float dt = epochs[pl[1]] - epochs[pl[0]];
            s_cfo = phase / (2.0f * CUDART_PI_F * dt);
            cfo[row] = s_cfo;
        }
    } else {
        if (tid == 0) {
            s_cfo = 0.0f;
            cfo[row] = 0.0f;
        }
    }
    __syncthreads();

    float inv_count = 1.0f / (float)count;
    float local_cfo = s_cfo;
    for (int w = tid; w < width; w += 128) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int m = 0; m < count; ++m) {
            float2 pr = load_ls_prod(grid, pilots, pl, pk, rx, layer, m, w, nof_layers, n_sym, n_sc, count, width);
            float angle = -2.0f * CUDART_PI_F * epochs[pl[m]] * local_cfo;
            float2 rot = make_float2(cosf(angle), sinf(angle));
            float2 v = cmul(pr, rot);
            acc.x += v.x;
            acc.y += v.y;
        }
        ls[row * width + w] = make_float2(acc.x * inv_count, acc.y * inv_count);
    }
}

extern "C" __global__ void noise_est_kernel(
    const float2* __restrict__ grid,
    const float2* __restrict__ filtered,
    const float2* __restrict__ pilots,
    const float* __restrict__ cfo,
    const int* __restrict__ pl,
    const int* __restrict__ pk,
    const float* __restrict__ epochs,
    float* __restrict__ noise_vars,
    int nof_layers,
    int n_sym,
    int n_sc,
    int count,
    int width,
    float noise_floor
) {
    int rx = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float s_res[128];
    __shared__ float s_h2[128];
    __shared__ float s_pe[128];

    float local_res = 0.0f;
    float local_h2 = 0.0f;
    float local_pe = 0.0f;

    for (int w = tid; w < width; w += 128) {
        for (int l = 0; l < nof_layers; ++l) {
            float2 h = filtered[(rx * nof_layers + l) * width + w];
            local_h2 += h.x * h.x + h.y * h.y;
        }
        for (int m = 0; m < count; ++m) {
            int sym = pl[m];
            float t_ep = epochs[sym];
            float2 y = grid[(rx * n_sym + sym) * n_sc + pk[w]];
            float2 pred = make_float2(0.0f, 0.0f);
            for (int l = 0; l < nof_layers; ++l) {
                int row = rx * nof_layers + l;
                float2 h = filtered[row * width + w];
                float2 p = pilots[(l * count + m) * width + w];
                local_pe += p.x * p.x + p.y * p.y;
                float angle = 2.0f * CUDART_PI_F * t_ep * cfo[row];
                float2 rot_conj = make_float2(cosf(angle), sinf(angle));
                float2 hp = cmul(h, p);
                float2 pr = cmul(hp, rot_conj);
                pred.x += pr.x;
                pred.y += pr.y;
            }
            float rx_diff = y.x - pred.x;
            float ry_diff = y.y - pred.y;
            local_res += rx_diff * rx_diff + ry_diff * ry_diff;
        }
    }

    s_res[tid] = local_res;
    s_h2[tid] = local_h2;
    s_pe[tid] = local_pe;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_res[tid] += s_res[tid + stride];
            s_h2[tid] += s_h2[tid + stride];
            s_pe[tid] += s_pe[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int dof = count * width - nof_layers;
        if (dof < 1) dof = 1;
        float raw_noise = s_res[0] / (float)dof;
        float mean_h2_sum = s_h2[0] / (float)width;
        float mean_pe = s_pe[0] / (float)(nof_layers * count * width);
        float rsrp = mean_h2_sum * mean_pe;
        noise_vars[rx] = (isnan(raw_noise) || isnan(rsrp))
            ? (raw_noise + rsrp)
            : fmaxf(fmaxf(raw_noise, rsrp * 1.0e-10f), noise_floor);
    }
}
'''

_KERNELS = {}


def _get_kernel(name: str):
    dev_id = xp.cuda.runtime.getDevice()
    key = (dev_id, name)
    k = _KERNELS.get(key)
    if k is None:
        k = xp.RawKernel(_SRC, name)
        _KERNELS[key] = k
    return k


def equalize_1xn_gpu(rx_2d, ch_3d, nvar_arr, tx_scaling: float):
    """单次 GPU kernel 完成 1xN 均衡。"""
    nof_ports, nof_re = rx_2d.shape
    rx_c = xp.ascontiguousarray(rx_2d, dtype=xp.complex64)
    ch_c = xp.ascontiguousarray(ch_3d[:, 0, :], dtype=xp.complex64)
    nv_c = xp.ascontiguousarray(nvar_arr, dtype=xp.float32)

    out_sym = xp.empty((1, nof_re), dtype=xp.complex64)
    out_nv = xp.empty((1, nof_re), dtype=xp.float32)

    threads = 256
    blocks = (nof_re + threads - 1) // threads
    _get_kernel("eq_1xn_kernel")(
        (blocks,), (threads,),
        (rx_c, ch_c, nv_c, out_sym, out_nv, nof_ports, nof_re, xp.float64(tx_scaling)),
    )
    return out_sym, out_nv


def equalize_2xn_gpu(rx_2d, ch_3d, nvar_arr, tx_scaling: float):
    """单次 GPU kernel 完成 2xN ZF 均衡。"""
    nof_ports, nof_re = rx_2d.shape
    rx_c = xp.ascontiguousarray(rx_2d, dtype=xp.complex64)
    ch_c = xp.ascontiguousarray(ch_3d, dtype=xp.complex64)
    nv_c = xp.ascontiguousarray(nvar_arr, dtype=xp.float32)

    out_sym = xp.empty((2, nof_re), dtype=xp.complex64)
    out_nv = xp.empty((2, nof_re), dtype=xp.float32)

    threads = 256
    blocks = (nof_re + threads - 1) // threads
    _get_kernel("eq_2xn_kernel")(
        (blocks,), (threads,),
        (rx_c, ch_c, nv_c, out_sym, out_nv, nof_ports, nof_re, xp.float64(tx_scaling)),
    )
    return out_sym, out_nv


def smooth_frequency_gpu(ls, coefs, nvirtual: int):
    """在 GPU 上融合带边线性外推与升余弦频域卷积（无 Python 循环）。"""
    orig_shape = ls.shape
    width = orig_shape[-1]
    ls_2d = xp.ascontiguousarray(ls.reshape(-1, width), dtype=xp.complex64)
    rows = ls_2d.shape[0]
    coefs_c = xp.ascontiguousarray(coefs, dtype=xp.float32)

    left_fit = xp.empty((rows, 4), dtype=xp.float32)
    right_fit = xp.empty((rows, 4), dtype=xp.float32)
    filtered = xp.empty((rows, width), dtype=xp.complex64)

    t_rows = 64
    b_rows = (rows + t_rows - 1) // t_rows
    _get_kernel("edge_fit_kernel")(
        (b_rows,), (t_rows,),
        (ls_2d, left_fit, right_fit, rows, width, nvirtual),
    )

    t_w = 128
    b_w = (width + t_w - 1) // t_w
    _get_kernel("smooth_freq_kernel")(
        (b_w, rows), (t_w, 1),
        (ls_2d, left_fit, right_fit, coefs_c, filtered, rows, width, nvirtual, coefs_c.size),
    )
    return filtered.reshape(orig_shape)


def interp_and_expand_gpu(filtered, epochs, cfo, n_sym: int, n_sc: int, l0: int, s_alloc: int, k0: int, enable_cbf16: bool):
    """融合频域线性插值、两次 cbf16 舍入与时域 CFO 旋转写入 [Rx, L, S, K]。"""
    nof_rx, nof_layers, width = filtered.shape
    rows = nof_rx * nof_layers
    filt_2d = xp.ascontiguousarray(filtered.reshape(rows, width), dtype=xp.complex64)
    cfo_1d = xp.ascontiguousarray(cfo.reshape(rows), dtype=xp.float32)
    h_full = xp.zeros((nof_rx, nof_layers, n_sym, n_sc), dtype=xp.complex64)

    k_alloc = width * 2
    t_k = 128
    b_k = (k_alloc + t_k - 1) // t_k
    _get_kernel("interp_expand_kernel")(
        (b_k, s_alloc, rows), (t_k, 1, 1),
        (filt_2d, epochs, cfo_1d, h_full, rows, width, n_sym, n_sc, l0, s_alloc, k0, 1 if enable_cbf16 else 0),
    )
    return h_full


def ls_and_cfo_gpu(grid, pilots, pl, pk, epochs):
    """单次 GPU kernel 完成 DMRS 提取、LS/FD-OCC 解复用、CFO 估计与相位旋转平均。"""
    nof_rx, n_sym, n_sc = grid.shape
    nof_layers, count, width = pilots.shape
    rows = nof_rx * nof_layers

    grid_c = xp.ascontiguousarray(grid, dtype=xp.complex64)
    pilots_c = xp.ascontiguousarray(pilots, dtype=xp.complex64)
    pl_c = xp.ascontiguousarray(pl, dtype=xp.int32)
    pk_c = xp.ascontiguousarray(pk, dtype=xp.int32)
    ep_c = xp.ascontiguousarray(epochs, dtype=xp.float32)
    ls = xp.empty((nof_rx, nof_layers, width), dtype=xp.complex64)
    cfo = xp.empty((nof_rx, nof_layers), dtype=xp.float32)

    _get_kernel("ls_cfo_kernel")(
        (rows,), (128,),
        (grid_c, pilots_c, pl_c, pk_c, ep_c, ls, cfo, nof_layers, n_sym, n_sc, count, width),
    )
    return ls, cfo


def noise_estimate_gpu(grid, filtered, pilots, cfo, pl, pk, epochs, noise_floor: float):
    """单次 GPU kernel 完成多流重构残差噪声方差估计与 RSRP 下限保护。"""
    nof_rx, n_sym, n_sc = grid.shape
    nof_layers, count, width = pilots.shape

    grid_c = xp.ascontiguousarray(grid, dtype=xp.complex64)
    filt_c = xp.ascontiguousarray(filtered, dtype=xp.complex64)
    pilots_c = xp.ascontiguousarray(pilots, dtype=xp.complex64)
    cfo_c = xp.ascontiguousarray(cfo, dtype=xp.float32)
    pl_c = xp.ascontiguousarray(pl, dtype=xp.int32)
    pk_c = xp.ascontiguousarray(pk, dtype=xp.int32)
    ep_c = xp.ascontiguousarray(epochs, dtype=xp.float32)
    noise_vars = xp.empty((nof_rx,), dtype=xp.float32)

    _get_kernel("noise_est_kernel")(
        (nof_rx,), (128,),
        (grid_c, filt_c, pilots_c, cfo_c, pl_c, pk_c, ep_c, noise_vars,
         nof_layers, n_sym, n_sc, count, width, xp.float32(noise_floor)),
    )
    return noise_vars
