"""双后端批量接收前端，信号输入仅由函数参数传入。

信道估计沿用 rfai_sch._rx_dsp 的运算，包括两次 BF16 舍入、逐端口带边拟合
以及 CFO/噪声归约（AGPL-3.0-or-later）。不额外读取参考输出。
"""

import math
from threading import local

from ..common.backend import xp as cp, GPU, to_host
if GPU:
    # 功率只按导频算一次，各接收端口广播使用。两次平方各自舍入，
    # 避免融合乘加改变 LS 的分母。复数除法沿用 CuPy 的运算符。
    _pilot_terms = cp.ElementwiseKernel(
        'complex64 p', 'float32 energy, complex64 conjugate',
        'energy = __fmul_rn(p.real(), p.real()) + __fmul_rn(p.imag(), p.imag());'
        'conjugate = conj(p);', 'group9_pilot_terms')
    # 单导频符号没有跨符号求和。复除与单位旋转沿用 CuPy 的 complex64
    # 运算，最后加正零以保留 mean 从零开始累加时的带符号零约定。
    _single_symbol_ls = cp.ElementwiseKernel(
        'complex64 y, complex64 conjugate, float32 energy', 'complex64 ls',
        '''
        complex<float> h = (y * conjugate) / complex<float>(energy, 0);
        h *= complex<float>(1.f, -0.f);
        ls = complex<float>(__fadd_rn(h.real(), 0.f), __fadd_rn(h.imag(), 0.f));
        ''', 'group9_single_symbol_ls')
    _audit_rotation = cp.ElementwiseKernel(
        'complex64 correlation, float32 epoch, raw float32 epochs, float32 tau',
        'complex64 rotation',
        '''
        float phase = atan2f(correlation.imag(), correlation.real());
        float cfo = phase / (tau * (epochs[1] - epochs[0]));
        rotation = exp(-complex<float>(0, tau) * epoch * cfo);
        ''', 'group9_audit_rotation')
    _pilot_residual = cp.ElementwiseKernel(
        'complex64 y, complex64 h, complex64 rotation',
        'complex64 residual, float32 power',
        '''
        complex<float> predicted = h * rotation;
        residual = complex<float>(__fsub_rn(y.real(), predicted.real()),
                                  __fsub_rn(y.imag(), predicted.imag()));
        power = powf(abs(residual), 2.0f);
        ''', 'group9_pilot_residual')
    _power = cp.ElementwiseKernel(
        'complex64 x', 'float32 power', 'power = powf(abs(x), 2.0f);', 'group9_audit_power')
    _noise_stats = cp.ElementwiseKernel(
        'float32 total, float32 divisor, float32 mean_power, float32 pilot_power',
        'float32 raw, float32 upstream, float32 rsrp',
        '''
        raw = total / divisor;
        rsrp = mean_power * pilot_power;
        float floor_power = rsrp * 1e-10f;
        upstream = isnan(raw) || raw > floor_power ? raw : floor_power;
        ''', 'group9_audit_noise_stats')
    # 每端只有 5～7 个点，一次取出两端并直接写成 [幅相, 左右, 端口, 点]。
    _edge_samples = cp.ElementwiseKernel(
        'raw complex64 ls, int32 width, int32 n, int32 ports', 'float32 sample',
        '''
        int row = i / n;
        int col = i % n + ((row / ports) % 2 ? width - n : 0);
        complex<float> h = ls[(row % ports) * width + col];
        sample = row < 2 * ports ? abs(h) : atan2f(h.imag(), h.real());
        ''', 'group9_edge_samples')
    _edge_predict = cp.ElementwiseKernel(
        'float32 a, float32 p, float32 da, float32 dp, float32 offset', 'complex64 value',
        '''
        float amplitude = a + __fmul_rn(da, offset);
        float phase = p + __fmul_rn(dp, offset);
        // 与 CuPy 的类型提升一致，保留复乘时零值的符号。
        value = complex<float>(amplitude, 0) * exp(complex<float>(0, 1) * complex<float>(phase, 0));
        ''', 'group9_edge_predict')
    # 直接写入 FFT 输入，把两端的虚拟导频拼接和尾部补零合为一次。
    _pad_edges = cp.ElementwiseKernel(
        'raw complex64 ls, raw complex64 edges, int32 width, int32 n, int32 ports, int32 pitch',
        'complex64 sample',
        '''
        int row = i / pitch;
        int col = i % pitch;
        if (col < n) sample = edges[row * n + col];
        else if (col < n + width) sample = ls[row * width + col - n];
        else if (col < 2 * n + width) sample = edges[(ports + row) * n + col - width - n];
        else sample = complex<float>(0, 0);
        ''', 'group9_pad_edges')
    try:
        from cupy._math.misc import _choose_conv_method
    except ImportError:
        _choose_conv_method = None
    from cupyx.scipy.fft import next_fast_len
else:
    _choose_conv_method = None
from ._ul_dsp import _RC, _symbol_epochs
from ._public_estimation import estimate as public_estimate


if GPU:
    # 输入是 angle 的主值，相邻差最多 2π。按 unwrap 的 float32 运算顺序
    # 处理 ±π 边界，前缀和仍交给 CuPy，避免改变多次折返时的舍入。
    _phase_delta = cp.ElementwiseKernel(
        'float32 left, float32 right, float32 pi', 'float32 correction',
        '''
        float d = right - left;
        float x = d + pi;
        float period = 2 * pi;
        float y = x < 0 ? x + period : (x >= period ? x - period : x);
        float wrapped = y - pi;
        if (wrapped == -pi && d > 0) wrapped = pi;
        correction = fabsf(d) < pi ? 0.0f : wrapped - d;
        ''', 'group9_audit_phase_delta')
    _interpolate = cp.ElementwiseKernel(
        'raw complex64 h, int32 width', 'complex64 value',
        '''
        int k = i / 2;
        value = h[k];
        if ((i & 1) && (k + 1) % width != 0) {
            complex<float> d = h[k + 1] - value;
            value += complex<float>(__fmul_rn(d.real(), 0.5f), __fmul_rn(d.imag(), 0.5f));
        }
        ''', 'group9_audit_interpolate')


def _unwrap_edges(phase):
    if not GPU:
        return cp.unwrap(phase, axis=-1).astype(cp.float32)
    delta = _phase_delta(phase[..., :-1], phase[..., 1:], cp.float32(math.pi))
    phase[..., 1:] += cp.cumsum(delta, axis=-1)
    return phase


def _edge_constants(n):
    x = cp.arange(n, dtype=cp.float32)
    centered = x - cp.float32((n - 1) / 2)
    denominator = cp.sum(centered * centered)
    offsets = cp.stack((centered - n, centered + n))[:, None, :]
    return centered, denominator, offsets


def _virtual_edges(ls, n, geometry=None):
    """同时外推左右两端的虚拟导频，返回 [带边, 端口, 导频]。"""
    if not 2 <= n <= ls.shape[-1]:
        raise ValueError('invalid virtual pilot count')
    centered, denominator, offsets = geometry or _edge_constants(n)
    if GPU and ls.dtype == cp.complex64:
        ports, width = ls.shape
        values = _edge_samples(ls, width, n, ports, size=4 * ports * n).reshape(2, 2, ports, n)
        _unwrap_edges(values[1])
    else:
        edge = cp.stack((ls[:, :n], ls[:, -n:]))
        values = cp.stack((cp.abs(edge), _unwrap_edges(cp.angle(edge))))
    # 只沿导频轴展开相位和拟合，避免两端或不同端口相互影响。
    mean = cp.mean(values, axis=-1, keepdims=True)
    slope = cp.sum(values * centered, axis=-1, keepdims=True) / denominator
    if GPU and ls.dtype == cp.complex64:
        return _edge_predict(mean[0], mean[1], slope[0], slope[1], offsets)
    result = mean + slope * offsets
    return (result[0] * cp.exp(cp.complex64(1j) * result[1])).astype(cp.complex64)


def _audit_constants(cfg):
    epochs = _symbol_epochs(cfg.numerology)
    dmrs_epochs = epochs[cp.asarray(cfg.dmrs_symbols, dtype=cp.int32)]
    half = (min(cfg.rb_count, 3) * 10 + 1) // 2 // 2
    coefs = cp.asarray(_RC[15 - half * 2:15 + half * 2 + 1:2], dtype=cp.float32)
    coefs /= cp.sum(coefs)
    return dmrs_epochs, half, coefs


_last_geometry = local()


def _gpu_geometry(cfg):
    """每线程只保留最近一组固定参数。换设备或流时重建，避免跨流读取。"""
    stream = cp.cuda.get_current_stream()
    key = (cp.cuda.Device().id, cfg.numerology, tuple(cfg.dmrs_symbols), cfg.rb_count)
    if (getattr(_last_geometry, 'stream', None) is not stream or
            _last_geometry.key != key):
        constants = _audit_constants(cfg)
        half = constants[1]
        edges = _edge_constants(6 if cfg.rb_count == 1 else min(12, half))
        # 滤波器频谱只与几何有关，实际收到的导频和信道从不缓存。
        _last_geometry.value = constants, edges, {}
        _last_geometry.key = key
        _last_geometry.stream = stream
    return _last_geometry.value


def _audit_ls(received, reference, dmrs_epochs):
    """按导频符号计算 LS，返回功率、平均信道和残差所需的反向旋转。"""
    count = received.shape[1]
    if GPU:
        pilot_energy, conjugate = _pilot_terms(reference)
        if count == 1:
            ls = _single_symbol_ls(received[:, 0], conjugate, pilot_energy)
            return pilot_energy, ls, cp.complex64(1)
        products = received * conjugate / pilot_energy
    else:
        pilot_energy = reference.real * reference.real + reference.imag * reference.imag
        products = received * cp.conj(reference) / pilot_energy
    if GPU and count > 1:
        # 保持互相关的求和次序，只合并归约后的逐端口相位运算。
        correlation = cp.sum(products[:, 1] * cp.conj(products[:, 0]), axis=-1)
        rotations = _audit_rotation(correlation[:, None], dmrs_epochs, dmrs_epochs,
                                    cp.float32(2 * math.pi))
    elif count > 1:
        phase = cp.angle(cp.sum(products[:, 1] * cp.conj(products[:, 0]), axis=-1))
        cfo = (phase / (cp.float32(2 * math.pi) * (dmrs_epochs[1] - dmrs_epochs[0]))).astype(cp.float32)
        rotations = cp.exp(-cp.complex64(2j * math.pi) * dmrs_epochs[None, :] * cfo[:, None]).astype(cp.complex64)
    if count == 1:
        # 单符号不估 CFO。保留原来的复乘和带符号零，省去常数数组和共轭核。
        rotation = cp.complex64(complex(1., -0.))
        inverse = cp.complex64(1)
    else:
        rotation = rotations[:, :, None]
        inverse = cp.conj(rotation)
    ls = cp.mean(products * rotation, axis=1).astype(cp.complex64, copy=False)
    return pilot_energy, ls, inverse


def _audit_arrays(received, cfg, pilots, constants, plan=None, *, geometry=None, spectra=None):
    """重算公开估计器未返回的中间量，按端口批量保留。"""
    ports = cfg.rx_ports
    count, width = len(cfg.dmrs_symbols), cfg.rb_count * 6
    dmrs_epochs, half, coefs = constants
    # 按端口连续存放，保持 NumPy 在导频轴上的归约顺序。
    received = cp.ascontiguousarray(received).reshape(len(ports), count, width)
    reference = pilots.reshape(count, width)
    pilot_energy, ls, inverse = _audit_ls(received, reference, dmrs_epochs)
    nvirtual = 6 if cfg.rb_count == 1 else min(12, half)
    edges = _virtual_edges(ls, nvirtual, geometry)
    span = width + 2 * nvirtual
    # 选择卷积方法只需形状和类型。未提供选择器时沿用逐端口 convolve。
    if (_choose_conv_method is not None and
            _choose_conv_method(cp.broadcast_to(ls[0, :1], (span,)), coefs, 'same') == 'fft'):
        fft_size = next_fast_len(span + coefs.size - 1)
        enlarged = _pad_edges(ls, edges, width, nvirtual, len(ports), fft_size,
                              size=len(ports) * fft_size).reshape(len(ports), fft_size)
        if plan is None:
            spectrum = cp.fft.fft(enlarged, fft_size, axis=-1)
            filter_spectrum = spectra.get(fft_size) if spectra is not None else None
            if filter_spectrum is None:
                filter_spectrum = cp.fft.fft(coefs, fft_size)
                if spectra is not None:
                    spectra[fft_size] = filter_spectrum
            convolution = cp.fft.ifft(spectrum * filter_spectrum, fft_size, axis=-1)
        else:
            with plan:
                spectrum = cp.fft.fft(enlarged, fft_size, axis=-1)
                convolution = cp.fft.ifft(spectrum * spectra[fft_size], fft_size, axis=-1)
        filtered = convolution[:, half + nvirtual:half + nvirtual + width].astype(cp.complex64)
    else:
        enlarged = cp.concatenate((edges[0], ls, edges[1]), axis=1)
        filtered = cp.stack([cp.convolve(edge, coefs, 'same')[nvirtual:nvirtual + width]
                             for edge in enlarged]).astype(cp.complex64, copy=False)
    if GPU:
        residual, residual_power = _pilot_residual(
            received, filtered[:, None, :] * reference, inverse)
        # 只融合逐点计算，求和与求均值保留 CuPy 的归约顺序。
        raw_noise, upstream_noise, rsrp = _noise_stats(
            cp.sum(residual_power, axis=(1, 2)), cp.float32(count * width - 1),
            cp.mean(_power(filtered), axis=-1), cp.mean(pilot_energy))
        frequency = _interpolate(filtered, width, size=filtered.size * 2).reshape(len(ports), -1)
    else:
        predicted = filtered[:, None, :] * reference * inverse
        residual = received - predicted
        raw_noise = (cp.sum(cp.abs(residual) ** 2, axis=(1, 2)) / cp.float32(count * width - 1)).astype(cp.float32)
        rsrp = (cp.mean(cp.abs(filtered) ** 2, axis=-1) * cp.mean(pilot_energy)).astype(cp.float32)
        upstream_noise = cp.maximum(raw_noise, rsrp * cp.float32(1e-10))
        frequency = cp.empty((len(ports), width * 2), dtype=cp.complex64)
        frequency[:, ::2] = filtered
        frequency[:, 1:-1:2] = filtered[:, :-1] + (filtered[:, 1:] - filtered[:, :-1]) * cp.float32(.5)
        frequency[:, -1] = filtered[:, -1]
    return received, pilot_energy, ls, filtered, coefs, frequency, raw_noise, upstream_noise, rsrp, residual


def _audit_ports(received, cfg, pilots, stages):
    """常规调用不建图，只有显式作用域内匹配的配置会重放。"""
    arrays = None
    if GPU:
        from ._audit_graph import replay_if_active
        arrays = replay_if_active(received, cfg, pilots)
        if arrays is None:
            constants, geometry, spectra = _gpu_geometry(cfg)
            epochs, half, coefs = constants
            # 滤波系数会作为可写阶段交给调用方，不能暴露缓存本体。
            arrays = _audit_arrays(received, cfg, pilots, (epochs, half, coefs.copy()),
                                   geometry=geometry, spectra=spectra)
    if arrays is None:
        arrays = _audit_arrays(received, cfg, pilots, _audit_constants(cfg))
    received, pilot_energy, ls, filtered, coefs, frequency, raw_noise, upstream_noise, rsrp, residual = arrays
    for i, port in enumerate(cfg.rx_ports):
        per_port = dict(dmrs_received=received[i].ravel(), dmrs_reference=pilots,
                        dmrs_pilot_energy=pilot_energy.ravel(), dmrs_ls=ls[i], dmrs_filtered=filtered[i],
                        estimator_filter=coefs, channel_frequency_complex64=frequency[i],
                        noise_raw=raw_noise[i], noise_upstream=upstream_noise[i], rsrp=rsrp[i],
                        dmrs_residual=residual[i].ravel())
        stages.update({f'rx_port{port}_{key}': cp.asarray(value) for key, value in per_port.items()})


def estimate_ports(selected, cfg, pilots, received, noise_floor, *, audit=True):
    """输入已按 rx_ports 排列。两种模式都只用公共接口结果驱动均衡。"""
    public = public_estimate(selected, vars(cfg), pilots, noise_floor)
    noise = public.noise_variances
    h = public.channel_estimates[:, 0]
    cfo = public.cfo_normalized[:, 0]
    h_before_dc = h.copy()
    if cfg.direction == 'pusch' and cfg.dc_position is not None:
        # DC 只将信道置零；保留 RE 位置及 G，供后续以擦除处理。
        h[:, :, cfg.dc_position] = 0
    stages = {}
    if audit:
        _audit_ports(received, cfg, pilots, stages)
    for i, port in enumerate(cfg.rx_ports):
        per_port = dict(channel_before_dc=h_before_dc[i:i + 1], channel_estimate=h[i:i + 1],
                        noise_variance=noise[i], cfo_normalized=cfo[i])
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
