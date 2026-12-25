"""单层及双层 PUSCH 接收：将校验后的 OFDM 资源网格译码为 UL-SCH 和 UCI。

模块输入不包含文件名、预期输出或测试用例编号。
"""

from dataclasses import dataclass, fields
from types import SimpleNamespace
import math
from ..common.backend import xp as cp, GPU, to_host
from .api import SchConfig
from ._coding import decode_transport_block

QMS={'QPSK':2,'16QAM':4,'64QAM':6,'256QAM':8}
RADIO={f.name for f in fields(SchConfig)}
EXTRA={'target_code_rate','alpha','beta_harq','beta_csi1','beta_csi2','low_papr_n_id'}


@dataclass
class PuschResult:
    tb_bytes: cp.ndarray
    tb_crc_ok: bool
    harq: cp.ndarray
    csi1: cp.ndarray
    csi2: cp.ndarray
    status: dict
    stages: dict
    diagnostics: dict


def validate(cfg):
    """检查当前 PUSCH 支持范围和配置一致性，返回所需网格 shape。"""
    if type(cfg) is not dict or set(cfg)!=RADIO|EXTRA:
        raise ValueError('Expected PUSCH config dictionary with all declared fields only')
    if cfg['direction']!='pusch' or cfg['modulation'] not in QMS:
        raise ValueError('Expected PUSCH and QPSK/16QAM/64QAM/256QAM')
    if type(cfg['rx_ports']) is not list or len(cfg['rx_ports']) not in (1,2,4) or any(
        type(v) is not int or v!=i for i,v in enumerate(cfg['rx_ports'])):
        raise ValueError('Expected consecutive receive ports starting at 0')
    if cfg['reserved']!=[] or cfg['cdm_groups_without_data']!=2:
        raise NotImplementedError('No extra reservations, CDM2 required')
    if type(cfg['transform_precoding']) is not bool:
        raise TypeError('transform_precoding must be bool')
    low=cfg['low_papr_n_id']
    if cfg['transform_precoding']:
        if type(low) is not int or not 0<=low<=1007 or low!=cfg['dmrs_scrambling_id'] or cfg['n_scid']!=0:
            raise ValueError('inconsistent transform DMRS identity')
    elif low is not None:
        raise ValueError('unexpected low PAPR identity')
    for key,values in [('uci_harq_bits',(0,1,10)),('uci_csi1_bits',(0,4,5)),('uci_csi2_bits',(0,1))]:
        if type(cfg[key]) is not int or cfg[key] not in values:
            raise NotImplementedError('unsupported UCI size: '+key)
    if (cfg['uci_csi1_bits'],cfg['uci_csi2_bits']) not in ((0,0),(4,0),(5,1)):
        raise NotImplementedError('unsupported CSI part sizes')
    for key in EXTRA-{'low_papr_n_id'}:
        v=cfg[key]
        if type(v) not in (float,int) or not math.isfinite(v) or v<=0:
            raise ValueError('Invalid '+key)
    if cfg['target_code_rate']>1024 or cfg['alpha']>1:
        raise ValueError('target_code_rate is scaled by 1024; alpha must not exceed one')
    # 这里只复用基础单层配置的网格边界校验，实际信号处理仍使用原始配置。
    bounds={k:cfg[k] for k in RADIO}
    bounds.update(modulation='QPSK',rx_ports=[0],uci_harq_bits=0,uci_csi1_bits=0,uci_csi2_bits=0,
                  transform_precoding=False)
    SchConfig.from_dict(bounds)
    if len(cfg['dmrs_symbols'])>=cfg['nof_symbols']:
        raise ValueError('No UL data symbols')
    return len(cfg['rx_ports']),14,12*cfg['grid_n_rb']


def dual_uplink_config(cfg):
    """单层校验只负责公共字段，实际规划和编解码始终使用两层。"""
    from dataclasses import replace
    if type(cfg) is not dict or set(cfg) != RADIO | EXTRA | {'tpmi'}:
        raise ValueError('expected PUSCH fields and tpmi')
    if type(cfg['tpmi']) is not int or cfg['tpmi'] not in range(3):
        raise ValueError('expected TPMI 0/1/2')
    if (type(cfg['nof_layers']) is not int or cfg['nof_layers'] != 2
            or cfg['rx_ports'] != [0, 1] or cfg['rv'] != 0 or cfg['new_data'] is not True
            or cfg['modulation'] != 'QPSK' or cfg['transform_precoding']
            or any(cfg[k] for k in ('uci_harq_bits', 'uci_csi1_bits', 'uci_csi2_bits'))):
        raise NotImplementedError('expected two-layer QPSK RV0 new data without UCI or transform')
    single = dict(cfg, nof_layers=1)
    del single['tpmi']
    validate(single)
    bounds = SchConfig.from_dict(dict({k: single[k] for k in RADIO}, rx_ports=[0]))
    return replace(bounds, nof_layers=2, rx_ports=(0, 1))


def pusch_rx(grid,cfg):
    """依次完成接收前端、UCI 解复用及 UL-SCH 译码，保留各阶段数组和诊断信息。"""
    if isinstance(cfg, dict) and cfg.get('nof_layers') == 2:
        from ._mimo_rx import receive
        return receive(grid, cfg, uplink=True, noise_floor=1e-6)
    return _pusch_rx(grid, cfg, allow_empty=False)


if GPU:
    # 三段 UCI 合计最多 16 位。只回读一次错误标记，空段不取值。
    _uci_flags = cp.ElementwiseKernel(
        'raw uint8 ack, raw uint8 first, raw uint8 second', 'int32 flags',
        '''
        flags = 0;
        for (int j = 0; j < ack.size(); ++j) if (ack[j] > 1) flags |= 1;
        for (int j = 0; j < first.size(); ++j) if (first[j] > 1) flags |= 2;
        for (int j = 0; j < second.size(); ++j) if (second[j] > 1) flags |= 4;
        ''', 'group9_uci_flags')


def _validate_uci(cfg, harq, c1, c2):
    parts = (('harq', harq), ('csi1', c1), ('csi2', c2))
    for key, bits in parts:
        if bits.shape != (cfg['uci_' + key + '_bits'],) or bits.dtype != cp.uint8:
            raise ValueError('Bad UCI bits ' + key)
    if GPU:
        if not (harq.size or c1.size or c2.size):
            return
        flags = int(_uci_flags(harq, c1, c2, size=1)[0])
        for i, (key, _) in enumerate(parts):
            if flags & (1 << i):
                raise ValueError('Bad UCI bits ' + key)
    else:
        for key, bits in parts:
            if bits.size and cp.any(bits > 1):
                raise ValueError('Bad UCI bits ' + key)


def _pusch_rx(grid, cfg, *, allow_empty, audit=True):
    """上游空接收对照可把全零网格当作完整擦除，公共入口仍严格拒绝。"""
    # 仅内部性能实验可省略独立重算，公共入口始终要求完整审计。
    if type(audit) is not bool:
        raise TypeError('audit must be bool')
    shape=validate(cfg)
    if not isinstance(grid,cp.ndarray) or grid.dtype!=cp.complex64:
        raise TypeError('PUSCH grid must be complex64 on the selected backend')
    if grid.shape!=shape or not grid.flags.c_contiguous or (GPU and grid.device.id!=cp.cuda.Device().id):
        raise ValueError('Invalid grid layout or device')
    # receive 会先检查整个网格的有限性，再提取 RE，避免遗漏未分配区域的非法值。
    from ._ul_front import receive
    from .uci import demux_decode
    llr,gold,front,radio=receive(grid,cfg,allow_empty=allow_empty,audit=audit)
    qm=QMS[cfg['modulation']]
    total=12*cfg['rb_count']*(cfg['nof_symbols']-len(cfg['dmrs_symbols']))*qm
    if llr.shape!=(total,) or gold.shape!=(total,) or llr.dtype!=cp.int8 or gold.dtype!=cp.uint8:
        raise ValueError('Bad PUSCH demapper output')
    sch,harq,c1,c2,demux,control=demux_decode(llr,gold,cfg)
    _validate_uci(cfg, harq, c1, c2)
    tb,ok,coding,diag=decode_transport_block(sch,SimpleNamespace(**cfg),int(sch.size))
    stages={'input_grid':grid,'data_llr':llr,'data_gold':gold,'harq':harq,'csi1':c1,'csi2':c2,**coding}
    for prefix,group in (('front',front),('uci',demux)):
        stages.update({prefix+'_'+k:v for k,v in group.items()})
    diagnostics={'front':radio,'uci':control,'coding':diag,'G_total':total,'G_ulsch':int(sch.size)}
    return PuschResult(tb,bool(ok),harq,c1,c2,control['status'],stages,diagnostics)


@dataclass
class PdschOfflineResult:
    tb_bytes: cp.ndarray
    tb_crc_ok: bool
    stages: dict
    diagnostics: dict


if GPU:
    # 低两位记录 LS 非有限和非零状态，第三位记录整张输入网格的异常。
    _ls_flags = cp.ReductionKernel(
        'complex64 x, int32 finite', 'int32 flags',
        '(finite ? 0 : 4) | '
        '((!isfinite(x.real()) || !isfinite(x.imag())) ? 1 : (abs(x) > 0 ? 2 : 0))',
        'a | b', 'flags = a', '0', 'group9_dl_ls_flags')
    _valid_power = cp.ReductionKernel(
        'complex64 h, float32 tiny', 'int32 ok',
        'isfinite(powf(abs(h), 2.0f)) && powf(abs(h), 2.0f) > tiny',
        'a & b', 'ok = a', '1', 'group9_dl_valid_power')


def _usable_ls(ls, finite_grid=1):
    if GPU:
        flags = int(_ls_flags(ls, finite_grid))
        if flags & 4:
            raise ValueError('grid contains nonfinite samples')
        return flags == 2
    return bool(cp.all(cp.isfinite(ls))) and bool(cp.any(cp.abs(ls) > 0))


def _usable_channel(channel):
    tiny = cp.finfo(cp.float32).tiny
    if GPU:
        return bool(_valid_power(channel, tiny))
    power = cp.abs(channel) ** 2
    return bool(cp.all(cp.isfinite(power) & (power > tiny)))


def pdsch_rx_offline(grid, cfg):
    """单层 QPSK 无噪声离线对端：从 DMRS 估计信道，再恢复实际接收的 TB。

    不读取发送端阶段或预期载荷。支持 full51 字典的 Point A 坐标、预留 RE
    和 CRB0/PRB0 导频原点；当前范围不包含多层分离及有噪信道验收。
    """
    from .resources import plan_resources
    from .modem import _all_finite, gold_bits, public_soft_demodulate, descramble_llr
    from ._pilots import generate_dmrs
    from ._ul_front import gather_data
    from ._public_estimation import estimate as public_estimate, equalize as public_equalize

    if type(cfg) is not dict:
        raise TypeError('cfg must be an ordinary dict')
    if cfg['direction'] != 'pdsch':
        raise ValueError('expected direction=pdsch')
    if cfg['nof_layers'] != 1 or cfg['modulation'] != 'QPSK':
        raise NotImplementedError('offline PDSCH peer supports one QPSK layer')
    actual = SchConfig.from_dict({k: cfg[k] for k in RADIO})
    if not isinstance(grid, cp.ndarray) or grid.dtype != cp.complex64:
        raise TypeError('grid must be complex64 on the selected backend')
    if grid.shape != (1, 14, 12 * actual.grid_n_rb) or not grid.flags.c_contiguous:
        raise ValueError('invalid offline PDSCH grid layout')
    if GPU and grid.device.id != cp.cuda.Device().id:
        raise ValueError('grid belongs to another CUDA device')
    finite_grid = 1
    if GPU:
        from .modem import _finite_complex
        finite_grid = _finite_complex(grid)
    elif not _all_finite(grid):
        raise ValueError('grid contains nonfinite samples')
    if any(cfg.get(k, 0.0) != 0.0 for k in ('data_to_sss_db', 'dmrs_to_sss_db')) or cfg.get('ptrs') is not None:
        raise NotImplementedError('offline peer requires zero-dB power ratios and no PTRS')
    plan = plan_resources(cfg)
    pl, pk = plan.dmrs_l, plan.dmrs_k[0]
    pilots = generate_dmrs(cfg).value
    received = grid[0, pl, pk]
    ls = received / pilots
    if not _usable_ls(ls, finite_grid):
        raise ValueError('PDSCH has no usable received DMRS')
    ls = ls.reshape(len(cfg['dmrs_symbols']), -1)
    public = public_estimate(grid, cfg, pilots, 1e-6, enable_cbf16=False)
    channel_grid = public.channel_estimates[0, 0]
    data, channel = gather_data(grid, channel_grid[None], plan.data_l, plan.data_k)
    if not _usable_channel(channel):
        raise ValueError('PDSCH has an unusable data channel estimate')
    equalized, equalized_variance = public_equalize(data, channel, public.noise_variances)
    llr_float, quantized = public_soft_demodulate(equalized, equalized_variance, 'QPSK')
    gold = gold_bits((cfg['rnti'] << 15) + cfg['n_id'], plan.total_bits)
    llr = descramble_llr(quantized, gold)
    tb, ok, coding, diag = decode_transport_block(llr, actual, plan.total_bits)
    stages = dict(input_grid=grid, data_l=plan.data_l, data_k=plan.data_k,
                  dmrs_l=pl, dmrs_k=pk, dmrs_reference=pilots, dmrs_received=received,
                  dmrs_ls=ls, channel_estimate=channel_grid, equalized_symbols=equalized,
                  data_llr_float=llr_float, data_llr_quantized=quantized, data_gold=gold,
                  data_llr=llr, **coding)
    diagnostics = dict(coding=diag, direction='pdsch', nof_layers=1,
                       modulation='QPSK', G=plan.total_bits, data_re=int(plan.data_l.size),
                       equalizer='DMRS LS/CFO average, raised-cosine smoothing, single-layer ZF',
                       channel_estimation_interface='channel_estimation.estimate_channel',
                       equalization_interface='channel_estimation.equalize',
                       scope='single-layer QPSK noiseless offline peer',
                       payload_backend='CuPy CUDA' if GPU else 'NumPy CPU', host_payload_fallback=False)
    return PdschOfflineResult(tb, bool(ok), stages, diagnostics)
