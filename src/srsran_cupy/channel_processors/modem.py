"""用选定的 NumPy/CuPy 后端完成加扰、QAM、LLR 量化和 BF16 舍入。

迁移自本地 channel_processors_交付/src/rfai_sch/modem.py，沿用项目 AGPL-3.0 许可。
两端的 Gold 序列由 4 号提供，2 号使用外部序列加扰和解扰。"""

import math


from ..common.backend import xp as cp
from ..modulation import (
    DemodulationMapper, Descrambler, ModulationMapper, ModulationScheme, Scrambler,
)

from ..sequences import gold_bits as _public_gold_bits

_QM = {'QPSK': 2, '16QAM': 4, '64QAM': 6, '256QAM': 8}


def require_array(value, dtype, ndim=1, name='array'):
    if not isinstance(value, cp.ndarray) or value.dtype != cp.dtype(dtype) or value.ndim != ndim:
        raise TypeError(f'{name} must be selected-backend {cp.dtype(dtype)} with ndim={ndim}')
    return value


def gold_bits(c_init, length):
    """调用公共 Gold 生成器，并保持 9 号的范围和返回类型检查。"""
    if type(c_init) is not int or not 0 <= c_init < 2**31 or type(length) is not int or not 0 <= length <= 2**30:
        raise ValueError('invalid Gold initialization/length')
    out = _public_gold_bits(c_init, length)
    require_array(out, cp.uint8, name='public Gold output')
    if out.size != length:
        raise ValueError('public Gold output has wrong length')
    return out


def modulate(bits, modulation):
    require_array(bits, cp.uint8, name='bits')
    if modulation not in _QM:
        raise NotImplementedError('unsupported modulation')
    qm = _QM[modulation]
    if bits.size % qm or bool(cp.any(bits > 1)):
        raise ValueError('bits must be 0/1 and divisible by Qm')
    # 每次在当前设备上创建常量表，避免跨设备复用设备数组。
    return ModulationMapper().modulate(bits, ModulationScheme(qm))


def _require_gold(gold, length):
    require_array(gold, cp.uint8, name='gold')
    if gold.size != length or bool(cp.any(gold > 1)):
        raise ValueError('gold must contain 0/1 and match the input length')


def scramble_bits(bits, gold):
    """由正式 2 号接口加扰，外部 Gold 序列仍由 4 号模块提供。"""
    require_array(bits, cp.uint8, name='bits')
    _require_gold(gold, bits.size)
    if bool(cp.any(bits > 1)):
        raise ValueError('bits must contain 0/1')
    return Scrambler().scramble_bits(bits, sequence=gold)


def descramble_llr(llr, gold):
    """由正式 2 号接口翻转 int8 LLR 符号，保持原有有限范围。"""
    require_array(llr, cp.int8, name='llr')
    _require_gold(gold, llr.size)
    if bool(cp.any((llr < -120) | (llr > 120))):
        raise ValueError('LLR must be within the finite range [-120, 120]')
    return Descrambler().descramble_soft(llr, sequence=gold)


def public_soft_demodulate(symbols, variance, modulation):
    """返回真实 QPSK float32 LLR 与正式解调器产生的 int8 LLR。

    正式接口仅返回量化值，物理 LLR 保留独立解析公式，不能反量化重建。
    仅对精确半整数保留本模块原有的远离零舍入；范围仍为 +/-24 到 +/-120。
    更高阶 QAM 的旧分段 LLR 量纲尚未映射到正式接口，必须由调用端保留。
    """
    require_array(symbols, cp.complex64, name='symbols')
    if modulation != 'QPSK':
        raise NotImplementedError('public soft-demodulation bridge supports QPSK only')
    if isinstance(variance, cp.ndarray):
        if variance.dtype != cp.float32 or variance.shape not in ((), symbols.shape):
            raise TypeError('variance must be float32 scalar or per-symbol selected-backend array')
        noise = variance
    elif isinstance(variance, (int, float)):
        noise = cp.asarray(variance, dtype=cp.float32)
    else:
        raise TypeError('invalid variance')
    # 接收链将非正或非有限方差视为擦除，尤其保留 DC 的 +inf 方差语义。
    valid = cp.isfinite(noise) & (noise > 0)
    safe_noise = cp.where(valid, noise, cp.float32(cp.inf))
    floating = demap(symbols, safe_noise, modulation)
    noise = cp.ascontiguousarray(cp.broadcast_to(safe_noise, symbols.shape))
    quantized = DemodulationMapper().demodulate_soft(
        symbols, noise, ModulationScheme.QPSK)
    scaled = cp.clip(floating, -24, 24) * cp.float32(5)
    magnitude = cp.abs(scaled)
    midpoint = magnitude - cp.floor(magnitude) == cp.float32(.5)
    away = cp.sign(scaled) * cp.floor(magnitude + cp.float32(.5))
    quantized = cp.where(midpoint, away, quantized).astype(cp.int8)
    return floating, cp.ascontiguousarray(quantized)


def demap(symbols, noise_var, modulation):
    """QPSK 软解调，返回 float32 LLR；正值表示比特 0，当前不支持更高阶 QAM。"""
    require_array(symbols, cp.complex64, name='symbols')
    if modulation != 'QPSK':
        raise NotImplementedError('reference demapper currently supports QPSK only')
    if isinstance(noise_var, cp.ndarray):
        if noise_var.dtype != cp.float32 or noise_var.shape not in ((), symbols.shape):
            raise TypeError('noise_var must be float32 scalar or per-symbol selected-backend array')
        var = noise_var
    elif isinstance(noise_var, (int, float)):
        var = cp.asarray(noise_var, dtype=cp.float32)
    else:
        raise TypeError('invalid noise_var')
    if bool(cp.any(cp.isnan(var))) or bool(cp.any(var < 0)) or not bool(cp.all(cp.isfinite(symbols))):
        raise ValueError('invalid symbols or noise variance')
    inv = cp.where(var > 0, 1/cp.where(var > 0, var, cp.float32(1)), cp.float32(0))
    out = cp.empty((symbols.size, 2), cp.float32)
    gain = cp.float32(2*math.sqrt(2))
    out[:,0] = gain * symbols.real * inv
    out[:,1] = gain * symbols.imag * inv
    return out.ravel()


def quantize_reference_llr(llr_float, modulation):
    """按参考 QPSK 范围 +/-24 缩放到 int8 的 +/-120，半整数向远离零的方向舍入。"""
    require_array(llr_float, cp.float32, name='llr_float')
    if modulation != 'QPSK':
        raise NotImplementedError('reference LLR scaling is frozen for QPSK only')
    if bool(cp.any(cp.isnan(llr_float))):
        raise ValueError('NaN LLR')
    scaled = cp.clip(llr_float, -24, 24) * cp.float32(120/24)
    return (cp.sign(scaled)*cp.floor(cp.abs(scaled)+cp.float32(0.5))).astype(cp.int8)


def hard_bits(llr):
    """按 LLR 判决 uint8 比特；沿用参考约定，LLR 为零时判为 1。"""
    if not isinstance(llr, cp.ndarray) or llr.dtype not in (cp.float32, cp.int8):
        raise TypeError('LLR must be selected-backend float32 or int8')
    return (llr <= 0).astype(cp.uint8)


def bf16_compatible(values):
    """将各 float32 分量按 nearest even 舍入到 BF16 精度，返回时保持原存储 dtype。"""
    if not isinstance(values, cp.ndarray) or values.dtype not in (cp.float32, cp.complex64):
        raise TypeError('BF16 adapter requires selected-backend float32/complex64')
    contiguous = cp.ascontiguousarray(values)
    raw = contiguous.view(cp.float32).view(cp.uint32)
    rounded = (raw + cp.uint32(0x7fff) + ((raw >> 16) & 1)) & cp.uint32(0xffff0000)
    return rounded.view(cp.float32).view(values.dtype).reshape(values.shape)
