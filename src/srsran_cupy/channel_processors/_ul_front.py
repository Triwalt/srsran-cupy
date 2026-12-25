"""双后端单层 PUSCH 接收前端，输入为未经改写的 Point A 网格。

4 号生成 DMRS，5 号负责估计与均衡。审计阶段沿用 release_24_10（AGPL-3.0）的
lib/phy/upper/signal_processors/dmrs_pusch_estimator_impl.cpp。
本模块不读取测试向量或预期载荷。
"""

import math
from types import SimpleNamespace

from ..common.backend import xp as cp, GPU, to_host

from .modem import _all_finite, bf16_compatible, gold_bits, public_soft_demodulate, descramble_llr
from ._public_estimation import equalize as public_equalize
from ._pilots import generate_dmrs
from .. import precoding
from ._ul_front_fast import estimate_ports, soft_demodulate_fast

_QM = {'QPSK': 2, '16QAM': 4, '64QAM': 6, '256QAM': 8}

if GPU:
    from .modem import _finite_complex

    # 数据和对应信道共用同一组绝对坐标。raw 数组按逻辑下标访问，保留视图步长。
    _gather_data = cp.ElementwiseKernel(
        'raw complex64 grid, raw complex64 h, raw int32 symbols, raw int32 carriers, '
        'int32 width, int32 count',
        'complex64 data, complex64 channel',
        '''
        int re = i % count;
        int pos = (i / count * 14 + symbols[re]) * width + carriers[re];
        data = grid[pos];
        channel = h[pos];
        ''', 'group9_gather_data')
    _gather_pilots = cp.ElementwiseKernel(
        'raw complex64 grid, raw int32 symbols, raw int32 carriers, int32 width, int32 count',
        'complex64 sample',
        'int re = i % count; '
        'sample = grid[(i / count * 14 + symbols[re]) * width + carriers[re]];',
        'group9_gather_pilots')
    # SINR 与各端口噪声都是诊断标量，按原精度计算后一起读回。
    _radio_stats = cp.ElementwiseKernel(
        'raw T sinr, raw float32 noise', 'float64 out',
        'out = i == 0 ? (double)sinr[0] : (double)noise[i - 1];',
        'group9_radio_stats')
    # 按行去掉一个已知的 DC 擦除点，保持布尔索引的顺序。若该位置实际有效，
    # 让临时均值失效，随后按真实的有限值掩码重算。原始方差始终保留。
    _skip_dc = cp.ElementwiseKernel(
        'raw float32 variance, int32 width, int32 dc', 'float32 observed',
        '''
        int row = i / (width - 1);
        int col = i % (width - 1);
        int start = row * width;
        observed = (col == 0 && isfinite(variance[start + dc]))
            ? __int_as_float(0x7fc00000) : variance[start + col + (col >= dc)];
        ''', 'group9_skip_dc')
    _input_flags = cp.ReductionKernel(
        'complex64 x, int32 finite', 'int32 flags',
        '(abs(x) > 0.0f ? 1 : 0) | (finite ? 0 : 2)',
        'a | b', 'flags = a', '0', 'group9_input_flags')


def gather_data(grid, h, symbols, carriers):
    """按相同的 RE 顺序取出各端口的信号和估计值，供上下行单层均衡使用。"""
    if not GPU:
        return grid[:, symbols, carriers], h[:, symbols, carriers]
    shape = (grid.shape[0], symbols.size)
    data, channel = _gather_data(grid, h, symbols, carriers, grid.shape[-1], symbols.size,
                                 size=grid.shape[0] * symbols.size)
    return data.reshape(shape), channel.reshape(shape)


def _plan(cfg):
    """按 Point A 坐标提取数据和导频位置，数据 RE 保留 UCI 和 DC 所占位置。"""
    from .resources import plan_resources
    plan = plan_resources(cfg)
    return plan.data_l, plan.data_k, plan.dmrs_l, plan.dmrs_k[0]


def _pilots(cfg):
    # 先按单位幅度生成复数导频，再按 CDM 约定施加幅度增益。
    beta = cp.float32(10 ** ((3.0 if cfg['cdm_groups_without_data'] == 2 else 0.0) / 20))
    return generate_dmrs(cfg).value * beta


def soft_demodulate(symbols, variance, modulation):
    """按 I/Q 轴分别求 NR Gray-QAM 的 max-log LLR，量化范围为 +/-120。

    正值表示比特 0，I/Q 比特交替排列；星座标记遵循 TS 38.211 的嵌套 Gray 幅度。
    complex64/float32 输入路径将最小距离计算和量化合并到一次 GPU 启动中。
    """
    qm = _QM[modulation]
    if (GPU and isinstance(symbols, cp.ndarray) and symbols.dtype == cp.complex64 and symbols.ndim == 1
            and isinstance(variance, cp.ndarray) and variance.dtype == cp.float32
            and variance.shape in ((), symbols.shape)):
        return soft_demodulate_fast(symbols, variance, qm)
    axis_bits = qm // 2
    ids = cp.arange(1 << axis_bits, dtype=cp.uint32)
    shifts = cp.arange(axis_bits - 1, -1, -1, dtype=cp.int32).astype(cp.uint32)
    labels = ((ids[:, None] >> shifts) & 1).astype(cp.uint8)
    signs = 1 - 2 * labels.astype(cp.float32)
    amplitudes = cp.ones(ids.size, cp.float32)
    for level in range(axis_bits - 1, 0, -1):
        amplitudes = cp.float32(2 ** (axis_bits - level)) - signs[:, level] * amplitudes
    amplitudes *= signs[:, 0] * cp.float32(1 / math.sqrt({2: 2, 4: 10, 6: 42, 8: 170}[qm]))
    valid = cp.isfinite(variance) & (variance > 0)
    inv = cp.where(valid, 1 / cp.where(valid, variance, cp.float32(1)), cp.float32(0))
    output = cp.empty((symbols.size, qm), cp.float32)
    for axis, values in enumerate((symbols.real, symbols.imag)):
        distances = (values[:, None] - amplitudes[None, :]) ** 2
        for bit in range(axis_bits):
            d0 = cp.min(cp.where(labels[None, :, bit] == 0, distances, cp.float32(cp.inf)), axis=1)
            d1 = cp.min(cp.where(labels[None, :, bit] == 1, distances, cp.float32(cp.inf)), axis=1)
            output[:, 2 * bit + axis] = (d1 - d0) * inv
    # 沿用上游量化范围：QPSK 为 +/-24，更高阶 QAM 为 +/-20，统一映射到 +/-120。
    gain = cp.float32(120 / (24 if qm == 2 else 20))
    scaled = cp.clip(output.ravel() * gain, -120, 120)
    quantized = (cp.sign(scaled) * cp.floor(cp.abs(scaled) + cp.float32(.5))).astype(cp.int8)
    return output.ravel(), cp.ascontiguousarray(quantized)


def _validate(grid, cfg):
    if not isinstance(cfg, dict):
        raise TypeError('cfg must be an ordinary dict')
    if not isinstance(grid, cp.ndarray) or grid.dtype != cp.complex64 or grid.ndim != 3:
        raise TypeError('grid must be complex64 [port,14,k] on the selected backend')
    ports = cfg['rx_ports']
    if grid.shape[1:] != (14, 12 * cfg['grid_n_rb']) or not ports or max(ports) >= grid.shape[0] or min(ports) < 0:
        raise ValueError('grid dimensions / receive ports disagree with cfg')
    if len(ports) not in (1, 2, 4) or len(set(ports)) != len(ports):
        raise ValueError('one, two or four distinct receive ports required')
    if cfg['cp'] != 'normal' or cfg['nof_layers'] != 1 or cfg['dmrs_type'] != 1:
        raise NotImplementedError('normal CP, one layer, DMRS type1 required')
    if cfg['modulation'] not in _QM or cfg['cdm_groups_without_data'] not in (1, 2):
        raise ValueError('invalid modulation or CDM groups')
    if cfg['transform_precoding'] and (cfg['low_papr_n_id'] is None or cfg['cdm_groups_without_data'] != 2):
        raise ValueError('transform precoding requires low PAPR N_ID and CDM2')
    if cfg.get('dmrs_reference', 'CRB0') != 'CRB0':
        raise ValueError('PUSCH DMRS must reference CRB0')
    if not 0 <= cfg['rb_start'] < cfg['rb_start'] + cfg['rb_count'] <= cfg['bwp_size_rb']:
        raise ValueError('RB allocation outside BWP')
    if cfg['bwp_start_rb'] < 0 or cfg['bwp_start_rb'] + cfg['bwp_size_rb'] > cfg['grid_n_rb']:
        raise ValueError('BWP outside grid')
    if not 0 <= cfg['start_symbol'] < cfg['start_symbol'] + cfg['nof_symbols'] <= 14:
        raise ValueError('invalid symbol allocation')
    if not cfg['dmrs_symbols'] or sorted(set(cfg['dmrs_symbols'])) != cfg['dmrs_symbols'] or any(
            not cfg['start_symbol'] <= s < cfg['start_symbol'] + cfg['nof_symbols'] for s in cfg['dmrs_symbols']):
        raise ValueError('invalid DMRS symbols')


def _radio_summary(variance, noise, cfg):
    """统计有效 RE，常规 GPU 输入只在回读最终诊断时同步。"""
    if GPU:
        width = 12 * cfg['rb_count']
        dc = cfg['dc_position']
        first = 12 * (cfg['bwp_start_rb'] + cfg['rb_start'])
        if (dc is not None and first <= dc < first + width and
                cfg['cdm_groups_without_data'] == 2 and not cfg.get('reserved') and
                variance.size % width == 0):
            observed = _skip_dc(variance, width, dc - first,
                                size=variance.size - variance.size // width)
        else:
            # 与布尔索引的紧凑结果保持相同的归约顺序。常规均衡输出已连续。
            observed = cp.ascontiguousarray(variance)
        # 额外擦除会使均值非有限。保留原来的 CuPy 归约和 log10 舍入。
        sinr = -10 * cp.log10(cp.mean(observed))
        sinr, *port_noise = to_host(_radio_stats(sinr, noise, size=noise.size + 1)).tolist()
        if math.isfinite(sinr):
            return sinr, observed.size, port_noise
    observed = variance[cp.isfinite(variance)]
    if not observed.size:
        raise ValueError('PUSCH channel estimate has no usable data RE')
    sinr = -10 * cp.log10(cp.mean(observed))
    return float(sinr), observed.size, port_noise if GPU else noise.tolist()


def receive(grid, cfg, *, allow_empty=False, audit=True):
    """返回 (解扰后的 int8 LLR, uint8 Gold, 所选后端阶段数组, JSON 诊断信息)。

    数据 RE 保留 UCI 占位和 DC 位置，按符号、子载波、比特顺序展开，比特索引变化最快。
    单比特 UCI 的特殊占位修正留给后续解复用器。
    """
    _validate(grid, cfg)
    # 有限性检查覆盖整个原始网格，导频能量按 BF16 舍入后的选定端口判断。
    # GPU 上两项状态一起回读，避免在提取导频前等待一次。
    if GPU:
        finite_grid = _finite_complex(grid)
    elif not _all_finite(grid):
        raise ValueError('grid contains nonfinite samples')
    dl, dk, pl, pk = _plan(cfg)
    if not dl.size:
        raise ValueError('allocation contains no data')
    ports = cfg['rx_ports']
    rounded = bf16_compatible(grid)
    # 常规整组端口直接复用网格。子集或乱序端口只重排一次。
    selected = rounded if tuple(ports) == tuple(range(rounded.shape[0])) else rounded[cp.asarray(ports)]
    if GPU:
        # 沿端口广播坐标，直接写为 [端口, 导频]，避免高级索引的临时数组。
        received = _gather_pilots(selected, pl, pk, selected.shape[-1], pl.size,
                                   size=len(ports) * pl.size).reshape(len(ports), pl.size)
        flags = int(_input_flags(received, finite_grid))
        if flags & 2:
            raise ValueError('grid contains nonfinite samples')
        present = flags & 1
    else:
        received = selected[:, pl, pk]
        present = bool(cp.any(cp.abs(received) > 0))
    pilots = _pilots(cfg)
    if not present:
        if allow_empty and not bool(cp.any(grid)):
            # 无参考能量时不能估计信道。每个数据位保留位置、不给置信度，
            # 后续照常执行 UCI 解复用、短块检测与 UL-SCH 译码。
            total = int(dl.size) * _QM[cfg['modulation']]
            llr = cp.zeros(total, dtype=cp.int8)
            gold = gold_bits((cfg['rnti'] << 15) + cfg['n_id'], total)
            stages = dict(rx_grid_complex64=grid, rx_grid_bf16=rounded,
                          rx_data_l=dl, rx_data_k=dk, rx_dmrs_l=pl, rx_dmrs_k=pk,
                          rx_gold=gold, rx_llr_descrambled=llr)
            radio = dict(sinr_db=float('-inf'), sinr_valid_re_count=0,
                         erased_data_re_count=int(dl.size), nof_data_re=int(dl.size),
                         G=total, rx_observation_valid=False, host_payload_fallback=False)
            return llr, gold, stages, radio
        raise ValueError('PUSCH has no received DMRS energy')
    stages = {'rx_grid_complex64': grid, 'rx_grid_bf16': rounded,
              'rx_data_l': dl, 'rx_data_k': dk, 'rx_dmrs_l': pl, 'rx_dmrs_k': pk}
    protocol = SimpleNamespace(**cfg)
    h, noise, est = estimate_ports(selected, protocol, pilots, received, 1e-6, audit=audit)
    stages.update(est)
    data, channel = gather_data(selected, h, dl, dk)
    equalized, variance = public_equalize(data, channel, noise)
    before_idft = equalized.copy()
    if cfg['transform_precoding']:
        equalized = precoding.deprecode_ofdm_symbol(equalized, M_rb=cfg['rb_count'])
    demodulator = public_soft_demodulate if cfg['modulation'] == 'QPSK' else soft_demodulate
    llr_float, quantized = demodulator(equalized, variance, cfg['modulation'])
    gold = gold_bits((cfg['rnti'] << 15) + cfg['n_id'], int(quantized.size))
    descrambled = descramble_llr(quantized, gold)
    sinr, count, port_noise = _radio_summary(variance, noise, cfg)
    stages.update(rx_channel_data=channel, rx_noise_variance=noise, rx_data_re=data,
                  rx_equalized_frequency=before_idft, rx_equalized_symbols=equalized,
                  rx_equalized_noise_variance=variance, rx_llr_float=llr_float,
                  rx_llr_quantized=quantized, rx_gold=gold, rx_llr_descrambled=descrambled)
    diagnostics = dict(sinr_db=sinr, sinr_valid_re_count=count,
                       erased_data_re_count=int(dl.size - count), G=int(descrambled.size),
                       nof_data_re=int(dl.size), nof_rx_ports=len(ports),
                       noise_variance_per_port=port_noise,
                       transform_precoding=bool(cfg['transform_precoding']),
                       dc_position=cfg['dc_position'], dc_policy='zero channel; preserve RE and G',
                       channel_estimator='DMRS LS/CFO average, raised-cosine virtual pilots, linear frequency interpolation',
                       channel_estimation_interface='channel_estimation.estimate_channel',
                       equalization_interface='channel_estimation.equalize',
                       equalizer='single-layer multiport ZF with matched-filter combining',
                       soft_demodulator=('modulation.DemodulationMapper' if cfg['modulation'] == 'QPSK'
                                         else 'channel_processors.soft_demodulate'),
                       audit_only=('LS, filter, residual and frequency interpolation recomputed separately'
                                   if audit else 'independent estimator audit omitted'),
                       llr_convention='log(P0/P1), positive=0', llr_quantization='round away from zero; clip +/-120',
                       payload_backend='CuPy CUDA' if GPU else 'NumPy CPU', host_payload_fallback=False,
                       bf16_compatibility=True, rx_observation_valid=True)
    return descrambled, gold, stages, diagnostics
