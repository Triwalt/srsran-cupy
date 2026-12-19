"""双后端批量接收前端，信号输入仅由函数参数传入。

信道估计沿用 rfai_sch._rx_dsp 的运算，包括两次 BF16 舍入、逐端口带边拟合
以及 CFO/噪声归约（AGPL-3.0-or-later）。不额外读取参考输出。
"""

import math

from ..common.backend import xp as cp, GPU, to_host
if GPU:
    try:
        from cupy._math.misc import _choose_conv_method
    except ImportError:
        _choose_conv_method = None
    from cupyx.scipy.fft import next_fast_len
else:
    _choose_conv_method = None
from ._ul_dsp import _RC, _symbol_epochs
from ._public_estimation import estimate as public_estimate


def _virtual(edge, at_start):
    n = edge.shape[-1]
    x = cp.arange(n, dtype=cp.float32)
    centered = x - cp.float32((n - 1) / 2)
    denominator = cp.sum(centered * centered)
    amplitude = cp.abs(edge)
    phase = cp.unwrap(cp.angle(edge), axis=-1).astype(cp.float32)
    offsets = x + cp.float32(-n if at_start else n)
    result = []
    for values in (amplitude, phase):
        mean = cp.mean(values, axis=-1, keepdims=True)
        slope = cp.sum(values * centered, axis=-1, keepdims=True) / denominator
        result.append(mean + slope * (offsets - cp.float32((n - 1) / 2)))
    return (result[0] * cp.exp(cp.complex64(1j) * result[1])).astype(cp.complex64)


def estimate_ports(grid, cfg, pilots, pl, pk, noise_floor):
    """调用 5 号公开估计器，并保留原有逐端口审计阶段。

    审计阶段沿用原计算顺序；公开接口结果直接驱动均衡与译码。
    """
    ports = cfg.rx_ports
    public = public_estimate(grid[cp.asarray(ports)], vars(cfg), pilots, noise_floor)
    count, width = len(cfg.dmrs_symbols), cfg.rb_count * 6
    received = grid[cp.asarray(ports)[:, None], pl[None, :], pk[None, :]].reshape(len(ports), count, width)
    reference = pilots.reshape(count, width)
    pilot_energy = reference.real * reference.real + reference.imag * reference.imag
    products = received * cp.conj(reference) / pilot_energy
    epochs = _symbol_epochs(cfg.numerology)
    dmrs_epochs = epochs[cp.asarray(cfg.dmrs_symbols, dtype=cp.int32)]
    cfo = cp.zeros(len(ports), dtype=cp.float32)
    if count > 1:
        phase = cp.angle(cp.sum(products[:, 1] * cp.conj(products[:, 0]), axis=-1))
        cfo = (phase / (cp.float32(2 * math.pi) * (dmrs_epochs[1] - dmrs_epochs[0]))).astype(cp.float32)
    rotations = cp.exp(-cp.complex64(2j * math.pi) * dmrs_epochs[None, :] * cfo[:, None]).astype(cp.complex64)
    ls = cp.mean(products * rotations[:, :, None], axis=1).astype(cp.complex64)
    half = (min(cfg.rb_count, 3) * 10 + 1) // 2 // 2
    coefs = cp.asarray(_RC[15 - half * 2:15 + half * 2 + 1:2], dtype=cp.float32)
    coefs /= cp.sum(coefs)
    nvirtual = 6 if cfg.rb_count == 1 else min(12, half)
    enlarged = cp.concatenate((_virtual(ls[:, :nvirtual], True), ls,
                               _virtual(ls[:, -nvirtual:], False)), axis=1)
    if _choose_conv_method is not None and _choose_conv_method(enlarged[0], coefs, 'same') == 'fft':
        fft_size = next_fast_len(enlarged.shape[-1] + coefs.size - 1)
        spectrum = cp.fft.fft(enlarged, fft_size, axis=-1)
        filter_spectrum = cp.fft.fft(coefs, fft_size)
        convolution = cp.fft.ifft(spectrum * filter_spectrum, fft_size, axis=-1)
        filtered = convolution[:, half + nvirtual:half + nvirtual + width].astype(cp.complex64)
    else:
        filtered = cp.stack([cp.convolve(edge, coefs, 'same')[nvirtual:nvirtual + width]
                             for edge in enlarged]).astype(cp.complex64)
    predicted = filtered[:, None, :] * reference * cp.conj(rotations[:, :, None])
    residual = received - predicted
    raw_noise = (cp.sum(cp.abs(residual) ** 2, axis=(1, 2)) / cp.float32(count * width - 1)).astype(cp.float32)
    rsrp = (cp.mean(cp.abs(filtered) ** 2, axis=-1) * cp.mean(pilot_energy)).astype(cp.float32)
    upstream_noise = cp.maximum(raw_noise, rsrp * cp.float32(1e-10))
    noise = public.noise_variances
    # 公开接口不暴露 LS/滤波中间量；以上仅独立重算原有审计阶段。
    # 真正送入后级的信道和噪声均来自公开返回值，不能以私有结果修正。
    frequency = cp.empty((len(ports), width * 2), dtype=cp.complex64)
    frequency[:, ::2] = filtered
    frequency[:, 1:-1:2] = filtered[:, :-1] + (filtered[:, 1:] - filtered[:, :-1]) * cp.float32(.5)
    frequency[:, -1] = filtered[:, -1]
    h = public.channel_estimates[:, 0]
    cfo = public.cfo_normalized[:, 0]
    h_before_dc = h.copy()
    if cfg.direction == 'pusch' and cfg.dc_position is not None:
        # DC 只将信道置零；保留 RE 位置及 G，供后续以擦除处理。
        h[:, :, cfg.dc_position] = 0
    stages = {}
    for i, port in enumerate(ports):
        per_port = dict(dmrs_received=received[i].ravel(), dmrs_reference=pilots,
                        dmrs_pilot_energy=pilot_energy.ravel(), dmrs_ls=ls[i], dmrs_filtered=filtered[i],
                        estimator_filter=coefs, channel_frequency_complex64=frequency[i],
                        channel_before_dc=h_before_dc[i:i + 1], channel_estimate=h[i:i + 1],
                        noise_raw=raw_noise[i], noise_upstream=upstream_noise[i],
                        noise_variance=noise[i], rsrp=rsrp[i], cfo_normalized=cfo[i],
                        dmrs_residual=residual[i].ravel())
        # NumPy 的索引会产生 scalar，统一包成 0 维数组，保持阶段数组契约。
        stages.update({f'rx_port{port}_{key}': cp.asarray(value) for key, value in per_port.items()})
    return h, noise, stages


_DEMAP = {}


def soft_demodulate_fast(symbols, variance, qm):
    """一次 kernel 启动完成 float32 max-log 软解调和 int8 量化，半整数向远离零的方向舍入。"""
    kernel = _DEMAP.get(qm)
    if kernel is None:
        axis_bits = qm // 2
        norm = float(cp.float32(1 / math.sqrt({2: 2, 4: 10, 6: 42, 8: 170}[qm])))
        # 这里只生成固定星座系数，与本次接收的样本无关。
        amplitudes = []
        for label in range(1 << axis_bits):
            signs = [1 - 2 * ((label >> (axis_bits - bit - 1)) & 1) for bit in range(axis_bits)]
            value = 1
            for level in range(axis_bits - 1, 0, -1):
                value = 2 ** (axis_bits - level) - signs[level] * value
            amplitudes.append(value * signs[0])
        table = ', '.join(f'{value}.0f' for value in amplitudes)
        kernel = cp.ElementwiseKernel(
            'raw complex64 symbols, raw float32 variance, int32 scalar_variance',
            'float32 llr, int8 quantized',
            f'''
            const int bit = (i % {qm}) / 2;
            const int symbol = i / {qm};
            const float value = (i % 2) ? symbols[symbol].imag() : symbols[symbol].real();
            const float coefficients[{1 << axis_bits}] = {{{table}}};
            float d0 = __int_as_float(0x7f800000), d1 = __int_as_float(0x7f800000);
            for (int label = 0; label < {1 << axis_bits}; ++label) {{
                float amplitude = coefficients[label] * {norm:.17g}f;
                float delta = value - amplitude;
                // CuPy float32 ** 2 uses powf, whose rounding differs from
                // multiplication on some samples. Preserve that operation.
                float distance = powf(delta, 2.0f);
                if ((label >> ({axis_bits} - bit - 1)) & 1) d1 = fminf(d1, distance);
                else d0 = fminf(d0, distance);
            }}
            if (isnan(value)) {{ d0 = value; d1 = value; }}
            const float v = variance[scalar_variance ? 0 : symbol];
            const float inv = isfinite(v) && v > 0 ? 1.0f / v : 0.0f;
            llr = (d1 - d0) * inv;
            float scaled = llr * {5 if qm == 2 else 6}.0f;
            scaled = scaled > 120.0f ? 120.0f : (scaled < -120.0f ? -120.0f : scaled);
            quantized = (signed char)(copysignf(floorf(fabsf(scaled) + 0.5f), scaled));
            ''', name=f'rf51_front_soft_qm{qm}', options=('--fmad=false',))
        _DEMAP[qm] = kernel
    return kernel(symbols, variance, cp.int32(variance.ndim == 0), size=symbols.size * qm)
