"""发射和接收共享 4 号 DMRS 配置，功率在调用侧施加一次。"""

from .. import sequences


def generate_dmrs(cfg):
    first = cfg['bwp_start_rb'] + cfg['rb_start']
    reference = cfg['bwp_start_rb'] if cfg['dmrs_reference'] == 'PRB0' else 0
    transform = cfg['transform_precoding']
    return sequences.dmrs_generate(
        cfg['direction'], slot=cfg['slot_index'] % (10 << cfg['numerology']),
        symbols=cfg['dmrs_symbols'], rbs=range(first, first + cfg['rb_count']),
        reference_rb=reference, layers=cfg['nof_layers'], dmrs_type=cfg['dmrs_type'],
        n_id=None if transform else cfg['dmrs_scrambling_id'], n_scid=cfg['n_scid'],
        n_rs_id=cfg['low_papr_n_id'] if transform else None)
