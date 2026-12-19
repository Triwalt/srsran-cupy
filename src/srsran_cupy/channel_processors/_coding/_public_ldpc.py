"""Adapt module 6 contracts without changing module 9 trace coordinates.

The public decoder uses integer messages and normalization 0.8. It is not the
legacy 0.75 extrinsic decoder. Eligibility is decided before decoding; a failed
public decode is returned as a failure, never retried with the legacy decoder.
"""

from ...common.backend import xp
from ...channel_coding import ldpc


_MODULATION = {2: 'QPSK', 4: 'QAM16', 6: 'QAM64', 8: 'QAM256'}


def segmenter_config(meta):
    return ldpc.SegmenterConfig(
        base_graph=meta['base_graph'], nof_ch_symbols=meta['G']//meta['Qm'],
        nof_layers=meta['nof_layers'], rv=meta['rv'],
        modulation=_MODULATION[meta['Qm']], nref=meta['Nref'])


def tx_restriction(meta):
    # The public rate matcher advances past filler_stop before wrapping. A
    # shortened circular buffer ending inside/before filler is not supported.
    if meta['Ncb'] < meta['K']-2*meta['Zc']:
        return 'LBRM buffer ends before the public filler-skip boundary'
    return None


def validate_metadata(public, meta, cb):
    expected = dict(base_graph=meta['base_graph'], lifting_size=meta['Zc'],
        rv=meta['rv'], nref=meta['Nref'], cw_length=meta['G'],
        full_length=meta['N'], rm_length=cb['E'], nof_filler_bits=meta['F'],
        cw_offset=cb['cw_offset'],
        nof_crc_bits=meta['cb_crc_bits'] or meta['tb_crc_bits'])
    for key, value in expected.items():
        if getattr(public, key) != value:
            raise ValueError('public LDPC metadata differs at '+key)
    if public.modulation.q_m != meta['Qm']:
        raise ValueError('public LDPC modulation order differs')


def encode(bits, meta):
    """Return actual public TX output and legacy-compatible stage arrays."""
    segmented = ldpc.segment_tx(bits, segmenter_config(meta))
    if (len(segmented.codeblocks) != meta['C'] or
            segmented.tb_crc_bits != meta['tb_crc_bits'] or
            segmented.zero_pad_bits != meta['zero_pad'] or
            segmented.segment_length != meta['K'] or
            segmented.cw_length != meta['G']):
        raise ValueError('public LDPC segmentation differs from SCH metadata')
    stages = {}; pieces = []; outputs = []
    config = ldpc.EncoderConfig(meta['base_graph'], meta['Zc'], nref=meta['Nref'])
    for block, cb in zip(segmented.codeblocks, meta['codeblocks']):
        validate_metadata(block.metadata, meta, cb)
        r = cb['index']
        encoded = ldpc.encode(block.bits, config).bits
        matched = ldpc.rate_match(encoded, block.metadata).bits
        # Public segmentation marks fillers as 254; module 9's CB trace records
        # their known-zero encoder value, while both represent the same message.
        stages[f'cb_{r}_bits'] = xp.where(
            block.bits == ldpc.FILLER_BIT, xp.uint8(0), block.bits)
        stages[f'cb_{r}_encoded'] = encoded
        stages[f'cb_{r}_rate_matched'] = matched
        if meta['C'] > 1:
            stages[f'cb_{r}_crc_bits'] = block.bits[meta['Kprime']-24:meta['Kprime']]
        pieces.append(block.bits[:meta['cb_info_bits']])
        outputs.append(matched)
    stages['tb_with_crc'] = xp.concatenate(pieces)[:meta['B']]
    stages['tb_crc_bits'] = stages['tb_with_crc'][-meta['tb_crc_bits']:]
    return xp.concatenate(outputs), stages


def decode_restriction(meta, nonzero, nfixed):
    if nfixed:
        return 'public decoder clamps fixed +/-127 observations to finite +/-64'
    if not nonzero:
        return 'zero-information input retains legacy hard-decision semantics'
    if meta['rv'] != 0:
        return 'public integer decoder is qualified for RV0 only'
    if tx_restriction(meta):
        return tx_restriction(meta)
    return None


def recovery_restriction(llr, meta):
    """Prove repeated sums cannot saturate, using only device arithmetic.

    With sum(abs(observations)) <=120 at every selected position, ordered
    saturation, CPU +/-127 saturation and GPU final clipping are identical.
    This is an input qualification, not a second rate-recovery computation.
    """
    z, k, kp, ncb = (meta[x] for x in ('Zc', 'K', 'Kprime', 'Ncb'))
    unique = ncb - (min(ncb, max(0, k-2*z))-min(ncb, max(0, kp-2*z)))
    for cb in meta['codeblocks']:
        if cb['E'] <= unique:
            continue
        start = cb['cw_offset']
        values = llr[start:start+cb['E']].reshape(-1, meta['Qm']).T.ravel()
        sums = xp.zeros(unique, dtype=xp.int64)
        for offset in range(0, values.size, unique):
            chunk = values[offset:offset+unique].astype(xp.int16)
            sums[:chunk.size] += xp.abs(chunk)
        if bool(xp.any(sums > 120).item()):
            return 'repeated observations may saturate; retain ordered +/-120 recovery'
    return None


def recover(llr, meta):
    blocks = ldpc.segment_rx(llr, meta['A'], segmenter_config(meta))
    if len(blocks) != meta['C']:
        raise ValueError('public LDPC receive segment count differs')
    recovered = xp.zeros((meta['C'], meta['N']+2*meta['Zc']), dtype=xp.float32)
    for block, cb in zip(blocks, meta['codeblocks']):
        validate_metadata(block.metadata, meta, cb)
        # new_data=True prevents cross-call combining. Module 6 nevertheless
        # retains a copy in its own HARQ cache; this adapter never consumes it.
        result = ldpc.rate_dematch(block.llrs, block.metadata, new_data=True)
        recovered[cb['index'], 2*meta['Zc']:] = result.llrs
    return recovered


def decode(recovered, meta, maxiter, early):
    config = ldpc.DecoderConfig(meta['base_graph'], meta['Zc'],
        nof_filler_bits=meta['F'],
        nof_crc_bits=meta['cb_crc_bits'] or meta['tb_crc_bits'],
        max_iterations=maxiter, early_termination=early)
    # Single-codeblock calls preserve independent stopping and iteration counts.
    results = tuple(ldpc.decode(row[2*meta['Zc']:].astype(xp.int8), config)
                    for row in recovered)
    return xp.stack([result.bits for result in results]), results
