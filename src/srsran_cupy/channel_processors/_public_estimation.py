"""9 号接收链到 5 号公开信道估计/均衡接口的设备端适配。"""

from ..common.backend import xp
from .. import channel_estimation


def estimate(grid, cfg, pilots, noise_floor, enable_cbf16=True):
    """传递实际接收网格与已知导频，不改变功率、噪声或导频坐标。"""
    config = channel_estimation.ChannelEstimatorConfig(
        numerology=cfg['numerology'], rb_start=cfg['rb_start'],
        rb_count=cfg['rb_count'], bwp_start_rb=cfg['bwp_start_rb'],
        start_symbol=cfg['start_symbol'], nof_symbols=cfg['nof_symbols'],
        dmrs_symbols=tuple(cfg['dmrs_symbols']), noise_floor=noise_floor,
        enable_cbf16=enable_cbf16)
    result = channel_estimation.estimate_channel(
        grid, pilots.reshape(len(cfg['dmrs_symbols']), 6 * cfg['rb_count']), config)
    h = result.channel_estimates
    noise = result.noise_variances
    if (not isinstance(h, xp.ndarray) or h.dtype != xp.complex64
            or h.shape != (grid.shape[0], 1, *grid.shape[1:])):
        raise ValueError('public channel estimator returned an invalid channel tensor')
    if (not isinstance(noise, xp.ndarray) or noise.dtype != xp.float32
            or noise.shape != (grid.shape[0],)):
        raise ValueError('public channel estimator returned invalid port noise')
    if not bool(xp.all(xp.isfinite(h))) or not bool(xp.any(xp.abs(h) > 0)):
        raise ValueError('public channel estimator returned no usable finite channel')
    if not bool(xp.all(xp.isfinite(noise) & (noise > 0))):
        raise ValueError('public channel estimator returned nonpositive or nonfinite noise')
    return result


def equalize(data, channel, noise):
    """单层 ZF，采用公开接口返回的符号和等效噪声；错误直接传播。"""
    # 9 号原判据在 float32 中计算，公开均衡器内部使用 float64。
    # 在接口边界保留原擦除门限，避免极小/溢出功率被视为可用 RE。
    power = xp.sum(xp.abs(channel) ** 2, axis=0)
    valid = xp.isfinite(power) & (power > xp.finfo(xp.float32).tiny)
    channel = xp.where(valid[None, :], channel, xp.complex64(0))
    symbols, variance = channel_estimation.equalize(
        data, channel[:, None, :], noise, algorithm='ZF', tx_scaling=1.0)
    shape = (1, data.shape[-1])
    if (not isinstance(symbols, xp.ndarray) or symbols.dtype != xp.complex64
            or symbols.shape != shape or not isinstance(variance, xp.ndarray)
            or variance.dtype != xp.float32 or variance.shape != shape):
        raise ValueError('public equalizer returned invalid single-layer arrays')
    return xp.ascontiguousarray(symbols[0]), xp.ascontiguousarray(variance[0])
