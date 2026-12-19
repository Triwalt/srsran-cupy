"""双后端 PDSCH 发送器，支持单码字、1--4 层、normal CP 和 type-1 DMRS。

迁移自本地 channel_processors_交付/full51/rf51/dl.py，沿用项目 AGPL-3.0 许可。
复用本包编码器、调制器和公共资源规划；GPU 信号数组始终留在设备上。
运行时不读取上游源码、测试向量或 QA 产物。
"""

from dataclasses import asdict, fields, replace
import math
from ..common.backend import GPU, xp as cp
from .api import SchConfig, TxResult
from ._coding import encode_transport_block
from .modem import require_array, gold_bits, modulate, bf16_compatible, scramble_bits

from .resources import plan_resources
from .. import precoding, sequences
from ._pilots import generate_dmrs

_QM = {'QPSK': 2, '16QAM': 4, '64QAM': 6, '256QAM': 8}
def _identity(layers, scale):
    return cp.eye(layers, dtype=cp.complex64) * scale


def _public_weights(weights):
    """9 号保留 [P,L] 阶段记录，8 号构造函数接收 [L,P]。"""
    ports, layers = weights.shape
    return precoding.PrecodingWeightMatrix(layers, ports, weights.T)


def _data_plan(cfg):
    """复用公共资源坐标，再补齐历史发送阶段需要的掩码。"""
    plan = plan_resources(asdict(cfg))
    width = cfg.grid_n_rb * 12
    k0 = (cfg.bwp_start_rb + cfg.rb_start) * 12
    kend = k0 + cfg.rb_count * 12
    symbol = cp.arange(14)[:, None]
    carrier = cp.arange(width)[None, :]
    in_rb = (carrier >= k0) & (carrier < kend)
    allocation = in_rb & (symbol >= cfg.start_symbol) & (symbol < cfg.start_symbol + cfg.nof_symbols)
    is_dmrs = cp.zeros((14, 1), cp.bool_)
    is_dmrs[cp.asarray(cfg.dmrs_symbols, dtype=cp.int32), 0] = True
    dmrs_reserved = in_rb & is_dmrs & ((cfg.cdm_groups_without_data == 2) | ((carrier & 1) == 0))
    reserved = cp.zeros((14, width), cp.bool_)
    for pattern in cfg.reserved:
        for l in pattern.symbols:
            for re in pattern.re_offsets:
                reserved[l, 12*pattern.rb_begin+re:12*pattern.rb_end:12*pattern.rb_stride] = True
    data = cp.zeros_like(reserved)
    data[plan.data_l, plan.data_k] = True
    return plan.data_l, plan.data_k, dict(allocation=allocation, reserved=reserved & allocation,
                                         dmrs_reserved=dmrs_reserved, data=data)


def _configuration(cfg):
    if not isinstance(cfg, dict):
        raise TypeError('cfg must be a plain dictionary')
    names = {f.name for f in fields(SchConfig)}
    missing = names - cfg.keys()
    if missing:
        raise ValueError('missing configuration fields: ' + ', '.join(sorted(missing)))
    d = {name: cfg[name] for name in names}
    if type(d['modulation']) is not str:
        raise TypeError('modulation must be a string')
    if d['modulation'] not in _QM:
        raise NotImplementedError('supported modulation: QPSK/16QAM/64QAM/256QAM')
    layers = d['nof_layers']
    if type(layers) is not int:
        raise TypeError('nof_layers must be an integer')
    if not 1 <= layers <= 4:
        raise NotImplementedError('one codeword with 1--4 layers is supported')
    if d['direction'] != 'pdsch':
        raise ValueError('pdsch_tx requires direction=pdsch')
    if d['cdm_groups_without_data'] < (layers + 1)//2:
        raise ValueError('insufficient CDM groups for sequential DMRS ports')
    for key in ('data_to_sss_db', 'dmrs_to_sss_db'):
        if cfg.get(key, 0.0) != 0.0:
            raise NotImplementedError('only zero-dB power ratios supported')
    if cfg.get('ptrs') is not None:
        raise NotImplementedError('PTRS is unsupported')
    # 借用固定 API 的网格、类型和标识校验。geom 仅用于资源网格规划；
    # 编码和调制使用恢复了真实调制方式及层数的 actual。
    geom = SchConfig.from_dict(dict(d, modulation='QPSK', nof_layers=1))
    actual = replace(geom, modulation=d['modulation'], nof_layers=layers)
    return actual, geom


def _weights(cfg, layers):
    # srsRAN 的 make_identity 使用 I/sqrt(L)，数据和 DMRS 均采用该归一化。
    scale = cp.float32(1.0 / math.sqrt(layers))
    supplied = cfg.get('precoding_weights')
    if supplied is None:
        return _identity(layers, scale), scale
    if isinstance(supplied, list) and all(isinstance(row, list) for row in supplied):
        # JSON 权重属于配置元数据，上传前在主机端按 float32 解释并校验，
        # 避免每次发送都为标量归约和 item() 同步 GPU。其他输入仍走设备校验路径。
        if len(supplied) != layers or any(len(row) != layers for row in supplied):
            raise ValueError('weights require [port,layer,[real,imag]]')
        if all(isinstance(value, list) and len(value) == 2
               and all(type(x) in (int, float, bool) for x in value)
               for row in supplied for value in row):
            values = [[(cp.float32(v[0]), cp.float32(v[1])) for v in row] for row in supplied]
            if any(not math.isfinite(x) for row in values for pair in row for x in pair):
                raise ValueError('invalid precoding weights')
            # CUDA 复数运算可能将次正规数分量冲为零。只要任一实部或虚部含这类数值，
            # 包括非对角元素，就保留原设备校验，避免改变权重的接受范围。
            if not any(0 < abs(x) < 2**-126 for row in values for pair in row for x in pair):
                coefficient, imag = values[0][0]
                if imag != 0 or coefficient <= 0:
                    raise NotImplementedError('scaled identity requires a positive real coefficient')
                if any(imag != 0 or real != (coefficient if port == layer else 0)
                       for port, row in enumerate(values) for layer, (real, imag) in enumerate(row)):
                    raise NotImplementedError('only positive scaled identity precoding supported')
                return _identity(layers, coefficient), coefficient
    if supplied is not None:
        if isinstance(supplied, cp.ndarray):
            require_array(supplied, cp.complex64, ndim=2, name='precoding_weights')
            candidate = supplied
        else:
            raw = cp.asarray(supplied, dtype=cp.float32)
            if raw.shape != (layers, layers, 2):
                raise ValueError('weights require [port,layer,[real,imag]]')
            candidate = raw[..., 0] + cp.complex64(1j)*raw[..., 1]
        if candidate.shape != (layers, layers) or not bool(cp.all(cp.isfinite(candidate))):
            raise ValueError('invalid precoding weights')
        coefficient = candidate[0, 0]
        if not bool((coefficient.imag == 0) & (coefficient.real > 0)):
            raise NotImplementedError('scaled identity requires a positive real coefficient')
        if not bool(cp.all(candidate == cp.eye(layers, dtype=cp.complex64)*coefficient)):
            raise NotImplementedError('only positive scaled identity precoding supported')
        w = candidate.astype(cp.complex64, copy=True)
        scale = cp.float32(coefficient.real.item())
    return w, scale


def pdsch_tx(tb, cfg):
    """编码打包的 uint8 TB，返回带阶段数组的 TxResult。

    cfg 是原 full51 字典；权重支持正实数缩放的单位矩阵。省略时为 I/sqrt(L)，
    官方归档向量使用显式 I。grid 为 complex64 [port,14,12*grid_n_rb]。
    """
    actual, geom = _configuration(cfg)
    return _transmit(tb, cfg, actual, geom)


def _pdsch_tx_2x2(tb, cfg):
    """Private two-layer QPSK experiment with explicit [port, layer] weights.

    Data and co-located type-1 DMRS layers use the same public precoder,
    without an additional identity normalization or cbf16 quantization.
    Public transmitters retain their scaled-identity-only contract.
    """
    actual, geom = _configuration(cfg)
    if actual.nof_layers != 2 or actual.modulation != 'QPSK':
        raise NotImplementedError('private 2x2 PDSCH requires two QPSK layers')
    if type(cfg.get('nof_ports')) is not int or cfg['nof_ports'] != 2:
        raise ValueError('private 2x2 PDSCH requires nof_ports=2')
    weights = cfg.get('precoding_weights')
    require_array(weights, cp.complex64, ndim=2, name='precoding_weights')
    if weights.shape != (2, 2) or not bool(cp.all(cp.isfinite(weights))):
        raise ValueError('precoding_weights must be finite complex64 [2,2]')
    # Normalize in complex128 only for validation, avoiding complex64
    # determinant overflow/underflow without altering transmitted weights.
    magnitude = cp.max(cp.abs(weights.astype(cp.complex128)))
    if not bool(magnitude > 0):
        raise ValueError('precoding_weights must be nonsingular')
    normalized = weights.astype(cp.complex128) / magnitude
    determinant = normalized[0, 0]*normalized[1, 1] - normalized[0, 1]*normalized[1, 0]
    if not bool(cp.abs(determinant) > 0):
        raise ValueError('precoding_weights must be nonsingular')
    return _transmit(tb, cfg, actual, geom, _mimo_weights=weights.copy())


def pusch_tx_offline(tb, cfg):
    """生成 UL0 类无噪单层 QPSK 网格；CDM2 导频幅度为 10**(3/20)。

    不支持 UCI、变换预编码或 HARQ 合并，cfg 沿用 full51 的上行字典。
    """
    if not isinstance(cfg, dict):
        raise TypeError('cfg must be a plain dictionary')
    names = {f.name for f in fields(SchConfig)}
    missing = names - cfg.keys()
    if missing:
        raise ValueError('missing configuration fields: ' + ', '.join(sorted(missing)))
    actual = SchConfig.from_dict({name: cfg[name] for name in names})
    if actual.direction != 'pusch':
        raise ValueError('pusch_tx_offline requires direction=pusch')
    for key in ('data_to_sss_db', 'dmrs_to_sss_db'):
        if cfg.get(key, 0.0) != 0.0:
            raise NotImplementedError('only zero-dB power ratios supported')
    if cfg.get('ptrs') is not None or cfg.get('precoding_weights') is not None:
        raise NotImplementedError('offline PUSCH uses unit precoding without PTRS')
    boost = 3.0 if actual.cdm_groups_without_data == 2 else 0.0
    return _transmit(tb, cfg, actual, actual, dmrs_boost_db=boost)


def _transmit(tb, cfg, actual, geom, *, dmrs_boost_db=0.0, _mimo_weights=None):
    require_array(tb, cp.uint8, name='packed TB')
    if not tb.flags.c_contiguous:
        raise ValueError('packed TB must be contiguous')
    if tb.size*8 != actual.tbs_bits:
        raise ValueError('packed TB size differs from tbs_bits')
    weights, scale = (_weights(cfg, actual.nof_layers) if _mimo_weights is None
                      else (_mimo_weights, cp.float32(1.0)))
    data_l, data_k, masks = _data_plan(geom)
    nre = int(data_l.size)
    G = nre * _QM[actual.modulation] * actual.nof_layers
    encoded, stages, diagnostics = encode_transport_block(tb, actual, G)
    require_array(encoded, cp.uint8, name='rate matched bits')
    if encoded.size != G:
        raise ValueError('encoder output length differs from resource G')
    init = (actual.rnti << 15) + actual.n_id
    gold = gold_bits(init, G)
    scrambled = scramble_bits(encoded, gold)
    qam = modulate(scrambled, actual.modulation)
    layers = precoding.map_layers([qam], actual.nof_layers)
    # 配置和阶段记录是 [P,L]，8 号构造函数收 [L,P]。这里只转置，不共轭。
    matrix = _public_weights(weights)
    ports = precoding.apply_precoding(layers, matrix, quantize_cbf16=False)
    grid = cp.zeros((actual.nof_layers, 14, actual.grid_n_rb*12), cp.complex64)
    grid[:, data_l, data_k] = ports

    start_rb = actual.bwp_start_rb + actual.rb_start
    reference = actual.bwp_start_rb if actual.dmrs_reference == 'PRB0' else 0
    slot = actual.slot_index % (10*(1 << actual.numerology))
    refs = generate_dmrs(cfg)
    pilot_layers = refs.value.reshape(actual.nof_layers, -1)
    if _mimo_weights is None:
        # 公共入口仅接受缩放单位阵，不跨不同子载波上的 CDM 组混合。
        pilots = pilot_layers * (scale * cp.float32(10 ** (dmrs_boost_db / 20)))
    else:
        # 两层 type-1 端口 1000/1001 共享 RE，以频域 OCC 区分。
        pilot_l = refs.symbol.reshape(2, -1)
        pilot_k = refs.subcarrier.reshape(2, -1)
        if not bool(cp.all(pilot_l[0] == pilot_l[1]) & cp.all(pilot_k[0] == pilot_k[1])):
            raise ValueError('private 2x2 DMRS layers must share coordinates')
        pilots = precoding.apply_precoding(pilot_layers, matrix, quantize_cbf16=False)
    mapped = sequences.ReferenceSignals(refs.port, refs.symbol, refs.subcarrier, pilots.ravel())
    sequences.map_reference(mapped, grid)
    dmrs_mask = cp.zeros_like(grid, dtype=cp.bool_)
    dmrs_mask[refs.port, refs.symbol, refs.subcarrier] = True
    pl = refs.symbol.reshape(actual.nof_layers, -1)[0]
    pilot_k = refs.subcarrier.reshape(actual.nof_layers, -1)

    # 4 号只返回实际占用的导频。阶段记录还需从参考 RB 起的完整 Gold 比特。
    dmrs_bits, dmrs_inits = [], []
    for symbol in actual.dmrs_symbols:
        cinit = ((14*slot+symbol+1)*(2*actual.dmrs_scrambling_id+1)*(1 << 17)
                 + 2*actual.dmrs_scrambling_id + actual.n_scid) % (1 << 31)
        dmrs_bits.append(gold_bits(cinit, 12*(start_rb + actual.rb_count - reference)))
        dmrs_inits.append(cinit)
    stages = dict(stages)
    stages.update(gold=gold, scrambled_bits=scrambled, qam=qam,
                  layer_symbols=layers, port_symbols=ports, precoding_weights=weights,
                  dmrs_gold_bits=cp.concatenate(dmrs_bits),
                  dmrs_c_init=cp.asarray(dmrs_inits, cp.uint32),
                  dmrs_base=pilot_layers[0].copy(), dmrs_layer_symbols=pilot_layers, dmrs=pilots,
                  data_l=data_l, data_k=data_k,
                  dmrs_l=pl, dmrs_k=pilot_k,
                  allocation_mask=masks['allocation'], data_mask=masks['data'],
                  reserved_mask=masks['reserved'],
                  dmrs_reserved_mask=masks['dmrs_reserved'], dmrs_mask=dmrs_mask,
                  grid_complex64=grid, grid_bf16_compatible=bf16_compatible(grid))
    diagnostics = dict(diagnostics)
    diagnostics.update(direction=actual.direction, modulation=actual.modulation,
                       nof_ports=actual.nof_layers, data_re_per_port=nre,
                       pilot_re_per_port=int(pl.size), data_c_init=init,
                       identity_scale=float(scale), data_to_sss_db=0.0, dmrs_to_sss_db=0.0,
                       dmrs_ports=list(range(1000, 1000+actual.nof_layers)) if actual.direction == 'pdsch' else [0],
                       dmrs_boost_db=dmrs_boost_db, dmrs_scale=float(scale) * 10 ** (dmrs_boost_db / 20),
                       vendor_identity_scale=1.0/math.sqrt(actual.nof_layers),
                       precoding=('explicit scaled identity' if cfg.get('precoding_weights') is not None
                                  else 'vendor make_identity: I/sqrt(nof_layers)'),
                       implementation_revision='group9-public-tx-v2',
                       precoder='precoding.apply_precoding', dmrs_generator='sequences.dmrs_generate',
                       grid_dtype='complex64',
                       bf16_stage='nearest-even per float32 component; complex64 storage',
                       gold_execution='sequences.gold_bits',
                       scrambler='modulation.Scrambler', mapper='modulation.ModulationMapper',
                       payload_backend=('cupy-cuda' if GPU else 'numpy'),
                       host_payload_fallback=False)
    if _mimo_weights is not None:
        diagnostics.update(
            nof_layers=2, nof_ports=2, identity_scale=None, dmrs_scale=None,
            precoding='explicit 2x2 [port,layer], no additional scaling',
            dmrs_precoder='precoding.apply_precoding',
            dmrs_mapping='co-located type1 layers, frequency OCC, then port precoding',
            implementation_revision='group9-private-pdsch-2x2-v1')
    return TxResult(grid, stages, diagnostics)
