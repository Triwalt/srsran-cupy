"""NR DMRS 信道与噪声估计、频域滤波与时频插值模块（NumPy / CuPy 双后端统一实现）.

基于 srsRAN Project (port_channel_estimator) 与 3GPP TS 38.211 DMRS 物理模型实现：
1. 支持单层 (SISO/SIMO) 与选定 2x2 MIMO（基于相邻 RE FD-OCC 正交解复用）；
2. LS 导频估计 + 多 DMRS 符号频偏 (CFO) 估计与相位补偿；
3. 升余弦窗 (_RC) 频域平滑滤波与带边线性拟合外推；
4. 残差噪声方差估计（含 RSRP 数值下限保护）；
5. 频域线性插值、cbf16 精度对齐与时域扩展，输出符合 RFC 0001 的 [Rx, L, S, K] 信道张量。
"""

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Tuple

from ..common.backend import GPU, xp
from .equalization import apply_cbf16

# srsRAN port_channel_estimator_average_impl.cpp 升余弦滤波器常数
_RC_TAPS = (
    -0.0641253, -0.0660711, -0.0611526, -0.0485918, -0.0281126, 0.0,
    0.0348830, 0.0751249, 0.1188406, 0.1637874, 0.2075139, 0.2475302,
    0.2814857, 0.3073415, 0.3235207, 0.3290274, 0.3235207, 0.3073415,
    0.2814857, 0.2475302, 0.2075139, 0.1637874, 0.1188406, 0.0751249,
    0.0348830, 0.0, -0.0281126, -0.0485918, -0.0611526, -0.0660711,
    -0.0641253,
)


@dataclass
class ChannelEstimatorConfig:
    """DMRS 信道估计器配置参数。"""

    numerology: int = 1
    rb_start: int = 0
    rb_count: int = 1
    bwp_start_rb: int = 0
    start_symbol: int = 0
    nof_symbols: int = 14
    dmrs_symbols: Tuple[int, ...] = (2,)
    noise_floor: float = 0.0
    enable_cbf16: bool = True


@dataclass
class ChannelEstimateResult:
    """信道与噪声估计输出结果（RFC 0001）。

    Attributes:
        channel_estimates: 信道矩阵，形状 [nof_rx_ports, nof_layers, S, K]，complex64。
        noise_variances: 每接收端口估计噪声方差，形状 [nof_rx_ports]，float32。
        cfo_normalized: 归一化频偏估计，形状 [nof_rx_ports, nof_layers]，float32。
    """

    channel_estimates: Any
    noise_variances: Any
    cfo_normalized: Any


_EPOCHS_CACHE = {}
_COEF_CACHE = {}
_PK_CACHE = {}
_PL_CACHE = {}


def _dev_id() -> int:
    return int(xp.cuda.runtime.getDevice()) if GPU else -1


def _symbol_epochs(numerology: int, nof_slot_symbols: int = 14) -> Any:
    """计算 TS 38.211 normal CP 各 OFDM 符号中心时刻（按设备缓存，避免重复上传）。"""
    key = (_dev_id(), numerology, nof_slot_symbols)
    cached = _EPOCHS_CACHE.get(key)
    if cached is not None:
        return cached
    normal = 144.0 / 2048.0
    long_extra = (16.0 * (1 << numerology)) / 2048.0
    epochs = []
    current = 0.0
    period = 7 * (1 << numerology)
    for l in range(nof_slot_symbols):
        current += normal + (long_extra if l % period == 0 else 0.0)
        epochs.append(current)
        current += 1.0
    arr = xp.asarray(epochs, dtype=xp.float32)
    _EPOCHS_CACHE[key] = arr
    return arr


def _rc_coefs(half: int) -> Any:
    """按设备缓存归一化升余弦平滑系数。"""
    key = (_dev_id(), half)
    cached = _COEF_CACHE.get(key)
    if cached is not None:
        return cached
    coefs = xp.asarray(_RC_TAPS[15 - half * 2 : 15 + half * 2 + 1 : 2], dtype=xp.float32)
    coefs = coefs / xp.sum(coefs)
    _COEF_CACHE[key] = coefs
    return coefs


def _pilot_subcarriers(k0: int, width: int) -> Any:
    """按设备缓存 Type 1 DMRS 偶子载波索引。"""
    key = (_dev_id(), k0, width)
    cached = _PK_CACHE.get(key)
    if cached is not None:
        return cached
    pk = xp.arange(k0, k0 + width * 2, 2, dtype=xp.int32)
    _PK_CACHE[key] = pk
    return pk


def _dmrs_symbol_indices(dmrs_symbols: Sequence[int]) -> Any:
    """按设备缓存 DMRS 符号索引，避免每次调用重复 H2D 上传。"""
    syms = tuple(int(s) for s in dmrs_symbols)
    key = (_dev_id(), syms)
    cached = _PL_CACHE.get(key)
    if cached is not None:
        return cached
    pl = xp.asarray(syms, dtype=xp.int32)
    _PL_CACHE[key] = pl
    return pl


def _virtual_edge(edge: Any, at_start: bool) -> Any:
    """对带边子载波的幅度与解卷绕相位做线性拟合外推，抑制频域滤波边界失真。"""
    n = edge.shape[-1]
    if n <= 1:
        return edge
    x = xp.arange(n, dtype=xp.float32)
    centered = x - xp.float32((n - 1) / 2.0)
    denom = xp.sum(centered * centered)
    amp = xp.abs(edge)
    # 沿最后一轴计算相邻相位差并累加实现双后端统一的相位解卷绕
    raw_phase = xp.angle(edge).astype(xp.float32)
    diff = raw_phase[..., 1:] - raw_phase[..., :-1]
    diff_wrapped = (diff + xp.float32(math.pi)) % xp.float32(2.0 * math.pi) - xp.float32(math.pi)
    phase = xp.concatenate(
        [raw_phase[..., :1], raw_phase[..., :1] + xp.cumsum(diff_wrapped, axis=-1)],
        axis=-1,
    )

    offsets = x + xp.float32(-n if at_start else n)
    out_parts = []
    for values in (amp, phase):
        mean = xp.mean(values, axis=-1, keepdims=True)
        slope = xp.sum(values * centered, axis=-1, keepdims=True) / denom
        out_parts.append(mean + slope * (offsets - xp.float32((n - 1) / 2.0)))
    return (out_parts[0] * xp.exp(xp.complex64(1j) * out_parts[1])).astype(xp.complex64)


def _smooth_frequency(ls: Any, rb_count: int) -> Any:
    """使用 srsRAN 升余弦窗对导频 LS 估计做频域平滑。"""
    width = ls.shape[-1]
    half = (min(rb_count, 3) * 10 + 1) // 2 // 2
    if half == 0 or width <= 2:
        return ls
    coefs = _rc_coefs(half)
    nvirtual = 6 if rb_count == 1 else min(12, half)
    nvirtual = min(nvirtual, width)
    if GPU:
        from . import _cuda
        return _cuda.smooth_frequency_gpu(ls, coefs, nvirtual)

    enlarged = xp.concatenate(
        (_virtual_edge(ls[..., :nvirtual], True), ls, _virtual_edge(ls[..., -nvirtual:], False)),
        axis=-1,
    )
    # 沿最后维度做逐行 1D 卷积，保证 NumPy 结果一致
    flat = enlarged.reshape(-1, enlarged.shape[-1])
    rows = [xp.convolve(flat[i], coefs, mode="same")[nvirtual : nvirtual + width] for i in range(flat.shape[0])]
    return xp.stack(rows, axis=0).reshape(ls.shape).astype(xp.complex64)


def estimate_channel(
    rx_grid: Any,
    pilots: Any,
    cfg: ChannelEstimatorConfig,
    dmrs_subcarriers: Optional[Sequence[int]] = None,
) -> ChannelEstimateResult:
    """基于 DMRS 执行信道估计、噪声方差估计与时频插值。

    Args:
        rx_grid: 接收资源网格，形状 [nof_rx_ports, S, K]，complex64。
        pilots: 参考 DMRS 符号，形状 [nof_layers, M, W] 或 [M, W]（单层），complex64。
            当 nof_layers == 2 时，假定两层在同一 CDM 组内采用相邻 RE FD-OCC 正交码。
        cfg: 信道估计器配置。
        dmrs_subcarriers: 导频子载波索引序列；默认按 Type 1 偶子载波间隔生成。

    Returns:
        ChannelEstimateResult，包含 [nof_rx_ports, nof_layers, S, K] 信道与每端口噪声方差。
    """
    grid = xp.asarray(rx_grid, dtype=xp.complex64)
    if grid.ndim != 3:
        raise ValueError(f"rx_grid 必须为 3D [Rx, S, K]，当前为 {grid.ndim}D")

    nof_rx_ports, n_sym, n_sc = grid.shape
    p_arr = xp.asarray(pilots, dtype=xp.complex64)
    if p_arr.ndim == 2:
        p_arr = p_arr[xp.newaxis, :, :]
    elif p_arr.ndim != 3:
        raise ValueError(f"pilots 必须为 2D 或 3D，当前为 {p_arr.ndim}D")

    nof_layers, count, width = p_arr.shape
    if nof_layers not in (1, 2):
        raise ValueError(f"当前支持 1 层 (SISO/SIMO) 与 2 层 (2x2 MIMO)，收到 {nof_layers} 层")
    if len(cfg.dmrs_symbols) != count:
        raise ValueError("cfg.dmrs_symbols 长度必须与 pilots 的符号维一致")

    k0 = 12 * (cfg.bwp_start_rb + cfg.rb_start)
    if dmrs_subcarriers is None:
        pk = _pilot_subcarriers(k0, width)
    else:
        pk = xp.asarray(dmrs_subcarriers, dtype=xp.int32)
        if pk.ndim != 1 or pk.shape[0] != width:
            raise ValueError(f"dmrs_subcarriers 必须为长度为 {width} 的 1D 数组，当前形状为 {pk.shape}")
    pl = _dmrs_symbol_indices(cfg.dmrs_symbols)
    epochs = _symbol_epochs(cfg.numerology, n_sym)

    if nof_layers == 2 and width % 2 != 0:
        raise ValueError("2 层 FD-OCC DMRS 子载波数必须为偶数")

    l0, l1 = cfg.start_symbol, cfg.start_symbol + cfg.nof_symbols
    if GPU:
        from . import _cuda
        ls, cfo = _cuda.ls_and_cfo_gpu(grid, p_arr, pl, pk, epochs)
        filtered = _smooth_frequency(ls, cfg.rb_count)
        noise_vars = _cuda.noise_estimate_gpu(
            grid, filtered, p_arr, cfo, pl, pk, epochs, cfg.noise_floor
        )
        h_full = _cuda.interp_and_expand_gpu(
            filtered, epochs, cfo, n_sym, n_sc, l0, l1 - l0, k0, cfg.enable_cbf16
        )
        return ChannelEstimateResult(
            channel_estimates=h_full,
            noise_variances=noise_vars,
            cfo_normalized=cfo,
        )

    # 提取 DMRS 位置接收符号: [Rx, M, W]
    received = grid[:, pl[:, None], pk[None, :]]
    pilot_energy = p_arr.real * p_arr.real + p_arr.imag * p_arr.imag  # [L, M, W]
    dmrs_epochs = epochs[pl]

    # 1. LS 信道估计（单层直接相除；双层利用相邻一对 RE 的 FD-OCC 正交解复用）
    if nof_layers == 1:
        products = received[:, None, :, :] * xp.conj(p_arr[None, :, :, :]) / pilot_energy[None, :, :, :]
    else:
        raw_prod = received[:, None, :, :] * xp.conj(p_arr[None, :, :, :]) / pilot_energy[None, :, :, :]
        pair_avg = xp.float32(0.5) * (raw_prod[..., 0::2] + raw_prod[..., 1::2])
        # 复原到全部导频子载波位置（同一 CDM 对内共享解复用结果）
        products = xp.repeat(pair_avg, 2, axis=-1)

    # 2. CFO 估计与补偿
    cfo = xp.zeros((nof_rx_ports, nof_layers), dtype=xp.float32)
    if count > 1:
        phase = xp.angle(xp.sum(products[:, :, 1, :] * xp.conj(products[:, :, 0, :]), axis=-1))
        cfo = (phase / (xp.float32(2.0 * math.pi) * (dmrs_epochs[1] - dmrs_epochs[0]))).astype(xp.float32)

    rotations = xp.exp(
        -xp.complex64(2j * math.pi) * dmrs_epochs[None, None, :] * cfo[:, :, None]
    ).astype(xp.complex64)  # [Rx, L, M]

    ls = xp.mean(products * rotations[:, :, :, None], axis=2).astype(xp.complex64)  # [Rx, L, W]

    # 3. 频域升余弦平滑滤波
    filtered = _smooth_frequency(ls, cfg.rb_count)  # [Rx, L, W]

    # 4. 噪声方差估计（多流叠加重构信号后计算残差能量）
    predicted_per_layer = filtered[:, :, None, :] * p_arr[None, :, :, :] * xp.conj(rotations[:, :, :, None])
    predicted_sum = xp.sum(predicted_per_layer, axis=1)  # [Rx, M, W]
    residual = received - predicted_sum
    dof = max(1, count * width - nof_layers)
    raw_noise = (xp.sum(xp.abs(residual) ** 2, axis=(1, 2)) / xp.float32(dof)).astype(xp.float32)
    rsrp = (xp.sum(xp.mean(xp.abs(filtered) ** 2, axis=-1), axis=-1) * xp.mean(pilot_energy)).astype(xp.float32)
    noise_vars = xp.maximum(
        xp.maximum(raw_noise, rsrp * xp.float32(1e-10)),
        xp.float32(cfg.noise_floor),
    ).astype(xp.float32)

    # 5-6. 频域线性插值、cbf16 对齐与时域 CFO 相位旋转扩展到 [Rx, L, S, K]
    freq = xp.empty((nof_rx_ports, nof_layers, width * 2), dtype=xp.complex64)
    freq[:, :, ::2] = filtered
    freq[:, :, 1:-1:2] = filtered[:, :, :-1] + (filtered[:, :, 1:] - filtered[:, :, :-1]) * xp.float32(0.5)
    freq[:, :, -1] = filtered[:, :, -1]

    base = apply_cbf16(freq) if cfg.enable_cbf16 else freq

    h_full = xp.zeros((nof_rx_ports, nof_layers, n_sym, n_sc), dtype=xp.complex64)
    time_rot = xp.exp(
        xp.complex64(2j * math.pi) * epochs[None, None, l0:l1] * cfo[:, :, None]
    ).astype(xp.complex64)  # [Rx, L, S_alloc]

    h_alloc = time_rot[:, :, :, None] * base[:, :, None, :]
    h_full[:, :, l0:l1, k0 : k0 + width * 2] = apply_cbf16(h_alloc) if cfg.enable_cbf16 else h_alloc

    return ChannelEstimateResult(
        channel_estimates=h_full,
        noise_variances=noise_vars,
        cfo_normalized=cfo,
    )
