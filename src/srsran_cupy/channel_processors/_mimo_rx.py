"""Private two-layer QPSK PDSCH experiment using the public receive chain.

The optional effective channel is already in receive-port/layer coordinates.
The DMRS path has no access to precoding weights or a physical channel.
"""

import math
from types import SimpleNamespace

from ..common.backend import xp, GPU
from .. import channel_estimation, precoding
from . import ul
from .api import SchConfig
from ._pilots import generate_dmrs
from .resources import plan_resources
from .modem import gold_bits, public_soft_demodulate, descramble_llr


def _array(value, shape, dtype, name):
    if not isinstance(value, xp.ndarray) or value.dtype != dtype:
        raise TypeError(name + ' must use the selected backend and required dtype')
    if value.shape != shape:
        raise ValueError(name + ' has an invalid shape')
    if GPU and value.device.id != xp.cuda.Device().id:
        raise ValueError(name + ' belongs to another CUDA device')
    return value


def receive(grid, cfg, *, effective=None, noise_floor=0.125):
    """Decode a two-Rx/two-layer type-1 ports-0/1 PDSCH experiment.

    Both modes use module 5 ZF and module 8 layer demapping. Symbols and
    variances share RE-major/codeword order. No payload arrays leave the device.
    This private scope requires normal CP, QPSK, zero-dB ratios and no PTRS.
    """
    if type(cfg) is not dict:
        raise TypeError('cfg must be an ordinary dict')
    if cfg['direction'] != 'pdsch':
        raise ValueError('expected direction=pdsch')
    if (type(cfg['nof_layers']) is not int or cfg['nof_layers'] != 2
            or type(cfg.get('nof_ports')) is not int or cfg['nof_ports'] != 2
            or cfg['modulation'] != 'QPSK' or cfg['dmrs_type'] != 1):
        raise NotImplementedError('requires two layers, two ports, QPSK and type-1 DMRS')
    if any(cfg.get(k, 0.0) != 0.0 for k in ('data_to_sss_db', 'dmrs_to_sss_db')) or cfg.get('ptrs') is not None:
        raise NotImplementedError('requires zero-dB power ratios and no PTRS')
    if type(noise_floor) not in (int, float) or not math.isfinite(noise_floor) or noise_floor <= 0:
        raise ValueError('noise_floor must be finite and positive')
    # Reuse the public radio bounds validation without changing its single-layer
    # contract. Coding receives the original two-layer metadata below.
    radio = {k: cfg[k] for k in ul.RADIO}
    SchConfig.from_dict(dict(radio, nof_layers=1))
    actual = SimpleNamespace(**radio)
    shape = (2, 14, 12 * actual.grid_n_rb)
    _array(grid, shape, xp.complex64, 'grid')
    if not grid.flags.c_contiguous or not bool(xp.all(xp.isfinite(grid))):
        raise ValueError('grid must be contiguous and finite')
    plan = plan_resources(cfg)
    if effective is not None:
        _array(effective, (2, 2), xp.complex64, 'effective')
        if not bool(xp.all(xp.isfinite(effective))):
            raise ValueError('effective channel must be finite')
        channel = xp.broadcast_to(effective[:, :, None, None], (2, 2, *shape[1:])).copy()
        noise = xp.full(2, noise_floor, dtype=xp.float32)
        front = {}
        mode = 'known effective channel'
    else:
        pilots = generate_dmrs(cfg).value
        _array(pilots, (2 * plan.dmrs_l.size,), xp.complex64, 'DMRS reference')
        pilots = pilots.reshape(2, len(cfg['dmrs_symbols']), 6 * cfg['rb_count'])
        config = channel_estimation.ChannelEstimatorConfig(
            numerology=cfg['numerology'], rb_start=cfg['rb_start'],
            rb_count=cfg['rb_count'], bwp_start_rb=cfg['bwp_start_rb'],
            start_symbol=cfg['start_symbol'], nof_symbols=cfg['nof_symbols'],
            dmrs_symbols=tuple(cfg['dmrs_symbols']), noise_floor=noise_floor)
        estimate = channel_estimation.estimate_channel(grid, pilots, config)
        channel, noise = estimate.channel_estimates, estimate.noise_variances
        front = dict(dmrs_reference=pilots, dmrs_l=plan.dmrs_l, dmrs_k=plan.dmrs_k,
                     dmrs_received=grid[:, plan.dmrs_l, plan.dmrs_k[0]],
                     cfo_normalized=estimate.cfo_normalized)
        mode = 'DMRS estimated effective channel'
    _array(channel, (2, 2, *shape[1:]), xp.complex64, 'channel estimate')
    _array(noise, (2,), xp.float32, 'port noise')
    if not bool(xp.all(xp.isfinite(channel))) or not bool(xp.all(xp.isfinite(noise) & (noise > 0))):
        raise ValueError('invalid channel estimate or port noise')
    symbols, variance = channel_estimation.equalize(
        grid[:, plan.data_l, plan.data_k], channel[:, :, plan.data_l, plan.data_k],
        noise, algorithm='ZF', tx_scaling=1.0)
    layer_shape = (2, plan.data_l.size)
    _array(symbols, layer_shape, xp.complex64, 'equalized layers')
    _array(variance, layer_shape, xp.float32, 'equalized layer variances')
    equalized, = precoding.demap_layers(symbols, num_codewords=1, input_layout='layer_first')
    equalized_variance, = precoding.demap_layers(variance, num_codewords=1, input_layout='layer_first')
    _array(equalized, (2 * plan.data_l.size,), xp.complex64, 'equalized symbols')
    _array(equalized_variance, equalized.shape, xp.float32, 'equalized variance')
    floating, quantized = public_soft_demodulate(equalized, equalized_variance, 'QPSK')
    gold = gold_bits((cfg['rnti'] << 15) + cfg['n_id'], plan.total_bits)
    llr = descramble_llr(quantized, gold)
    tb, ok, coding, diag = ul.decode_transport_block(llr, actual, plan.total_bits)
    stages = dict(input_grid=grid, channel_estimate=channel, noise_variances=noise,
                  equalized_symbols=equalized, equalized_variance=equalized_variance,
                  data_l=plan.data_l, data_k=plan.data_k, data_llr_float=floating,
                  data_llr_quantized=quantized, data_gold=gold, data_llr=llr,
                  **front, **coding)
    diagnostics = dict(coding=diag, direction='pdsch', nof_layers=2, nof_rx_ports=2,
                       modulation='QPSK', G=plan.total_bits, data_re=int(plan.data_l.size),
                       channel_mode=mode, equalization_interface='channel_estimation.equalize',
                       channel_estimation_interface=None if effective is not None else 'channel_estimation.estimate_channel',
                       layer_demapping_interface='precoding.demap_layers',
                       payload_backend='CuPy CUDA' if GPU else 'NumPy CPU',
                       host_payload_fallback=False, scope='private two-layer QPSK experiment')
    return ul.PdschOfflineResult(tb, bool(ok), stages, diagnostics)
