from __future__ import annotations

import sys

import numpy as np
import pytest

from srsran_cupy.channel_coding import crc_check, crc_append, ldpc
from srsran_cupy.channel_coding.ldpc import (
    BaseGraph,
    CodeBlockMetadata,
    ContractError,
    DecoderConfig,
    EncoderConfig,
    SegmenterConfig,
)
from srsran_cupy.channel_coding.ldpc._tables import base_graph_rows
from srsran_cupy.common import backend


def _host(value):
    return backend.to_host(value)


def test_public_backend_and_llr_dtype():
    xp = backend.xp
    expected = "cupy" if backend.GPU else "numpy"
    assert ldpc.backend_name() == expected
    if not backend.GPU:
        assert "cupy" not in sys.modules
    result = ldpc.rate_dematch(
        xp.ones(277, dtype=xp.int8),
        CodeBlockMetadata(
            base_graph=BaseGraph.BG1,
            lifting_size=14,
            rv=0,
            modulation="BPSK",
            full_length=924,
            rm_length=277,
        ),
    )
    assert isinstance(result.llrs, xp.ndarray)
    assert result.llrs.dtype == xp.int8


@pytest.mark.parametrize(
    ("base_graph", "lifting_size"),
    ((BaseGraph.BG1, 128), (BaseGraph.BG2, 128)),
    ids=("BG1-128", "BG2-128"),
)
def test_independent_parity_check(base_graph, lifting_size):
    rng = np.random.default_rng(6122026)
    parameters = {BaseGraph.BG1: (22, 46, 68), BaseGraph.BG2: (10, 42, 52)}[base_graph]
    k, m, n = parameters
    z = lifting_size
    message = rng.integers(0, 2, size=k * z, dtype=np.uint8)
    encoded = _host(ldpc.encode(backend.xp.asarray(message), EncoderConfig(base_graph, z)).bits)
    full = np.concatenate((message, encoded[(k - 2) * z :]))
    matrix = np.asarray(base_graph_rows(int(base_graph), z))
    lifted = full.reshape(n, z)
    offsets = np.arange(z)
    for check_node in range(m):
        parity = np.zeros(z, dtype=np.uint8)
        for var_node in np.flatnonzero(matrix[check_node] >= 0):
            shift = int(matrix[check_node, var_node]) % z
            parity ^= lifted[var_node][(offsets + shift) % z]
        assert not parity.any(), f"nonzero syndrome at row {check_node}"


def test_noiseless_chain_through_public_crc():
    rng = np.random.default_rng(20261212)
    transport_block = rng.integers(0, 2, size=600, dtype=np.uint8)
    config = SegmenterConfig(BaseGraph.BG2, nof_ch_symbols=1800, modulation="QPSK")
    segmentation = ldpc.segment_tx(transport_block, config)
    codeblock = segmentation.codeblocks[0]
    encoded = ldpc.encode(
        codeblock.bits,
        EncoderConfig(BaseGraph.BG2, codeblock.metadata.lifting_size),
    )
    matched = ldpc.rate_match(encoded.bits, codeblock.metadata)
    llrs = backend.xp.where(matched.bits == 0, 10, -10).astype(backend.xp.int8)
    dematched = ldpc.rate_dematch(llrs, codeblock.metadata, new_data=True)
    decoded = ldpc.decode(
        dematched.llrs,
        DecoderConfig(
            BaseGraph.BG2,
            codeblock.metadata.lifting_size,
            nof_filler_bits=codeblock.metadata.nof_filler_bits,
            max_iterations=1,
            min_iterations=0,
            early_termination=False,
        ),
    )
    significant = 22 * codeblock.metadata.lifting_size - codeblock.metadata.nof_filler_bits
    bits = _host(decoded.bits[:significant])
    np.testing.assert_array_equal(bits[:600], transport_block)
    assert bool(crc_check(bits, "CRC16"))


def test_harq_soft_combining_both_backends():
    ldpc.clear_cache()
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=277,
        nof_filler_bits=28,
    )
    xp = backend.xp
    first = _host(
        ldpc.rate_dematch(xp.ones(277, dtype=xp.int8), metadata, new_data=True).llrs
    )
    np.testing.assert_array_equal(first[252:280], 127)
    combined = ldpc.rate_dematch(xp.full(277, 2, dtype=xp.int8), metadata, new_data=False)
    result = _host(combined.llrs)
    assert combined.combined_with_previous
    np.testing.assert_array_equal(result[:252], 3)
    np.testing.assert_array_equal(result[252:280], 127)
    np.testing.assert_array_equal(result[280:305], 3)


def test_rate_dematch_combines_repeated_buffer_positions_both_backends():
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=1848,
    )
    result = ldpc.rate_dematch(
        backend.xp.ones(1848, dtype=backend.xp.int8),
        metadata,
        new_data=True,
    )
    np.testing.assert_array_equal(_host(result.llrs), np.full(924, 2, dtype=np.int8))


@pytest.mark.parametrize(("mode", "length"), (("repetition", 1848), ("HARQ", 924)))
@pytest.mark.parametrize("value", (1, 60, 61, 64, -64))
def test_rate_dematch_finite_llr_saturation_both_backends(value, mode, length):
    ldpc.clear_cache()
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=length,
        nof_filler_bits=0,
    )
    llrs = backend.xp.full(length, value, dtype=backend.xp.int8)
    result = ldpc.rate_dematch(llrs, metadata, new_data=True)
    if mode == "HARQ":
        result = ldpc.rate_dematch(llrs, metadata, new_data=False)
        assert result.combined_with_previous
    expected = np.full(924, np.clip(2 * value, -120, 120), dtype=np.int8)
    np.testing.assert_array_equal(_host(result.llrs), expected)


def test_rate_dematch_sequential_clipping_and_fixed_markers_both_backends():
    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=2772,
        nof_filler_bits=0,
    )
    mixed = np.concatenate(
        (
            np.full(924, 100, dtype=np.int8),
            np.full(924, 100, dtype=np.int8),
            np.full(924, -100, dtype=np.int8),
        )
    )
    result = ldpc.rate_dematch(
        backend.xp.asarray(mixed), metadata, new_data=True
    )
    np.testing.assert_array_equal(_host(result.llrs), np.full(924, 20, dtype=np.int8))

    ldpc.clear_cache()
    harq_metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG1,
        lifting_size=14,
        rv=0,
        modulation="BPSK",
        full_length=924,
        rm_length=924,
        nof_filler_bits=0,
    )
    for value, new_data, expected in ((100, True, 100), (100, False, 120), (-100, False, 20)):
        result = ldpc.rate_dematch(
            backend.xp.full(924, value, dtype=backend.xp.int8),
            harq_metadata,
            new_data=new_data,
        )
        np.testing.assert_array_equal(_host(result.llrs), np.full(924, expected, dtype=np.int8))

    ldpc.clear_cache()
    result = ldpc.rate_dematch(
        backend.xp.full(924, -100, dtype=backend.xp.int8),
        harq_metadata,
        new_data=False,
    )
    np.testing.assert_array_equal(_host(result.llrs), np.full(924, -100, dtype=np.int8))

    for value in (127, -127):
        ldpc.clear_cache()
        result = ldpc.rate_dematch(
            backend.xp.full(2772, value, dtype=backend.xp.int8),
            metadata,
            new_data=True,
        )
        np.testing.assert_array_equal(_host(result.llrs), np.full(924, value, dtype=np.int8))

    ldpc.clear_cache()
    conflicting = np.concatenate(
        (
            np.full(924, 127, dtype=np.int8),
            np.full(924, 127, dtype=np.int8),
            np.full(924, -127, dtype=np.int8),
        )
    )
    result = ldpc.rate_dematch(
        backend.xp.asarray(conflicting), metadata, new_data=True
    )
    np.testing.assert_array_equal(_host(result.llrs), np.zeros(924, dtype=np.int8))


def test_rate_match_dematch_reject_buffer_ending_inside_filler_both_backends():
    for nref in (252, 256):
        metadata = CodeBlockMetadata(
            base_graph=BaseGraph.BG1,
            lifting_size=14,
            rv=0,
            modulation="QPSK",
            nref=nref,
            full_length=924,
            rm_length=258,
            nof_filler_bits=28,
        )
        with pytest.raises(ContractError, match="filler region"):
            ldpc.rate_match(backend.xp.zeros(924, dtype=backend.xp.uint8), metadata)
        with pytest.raises(ContractError, match="filler region"):
            ldpc.rate_dematch(
                backend.xp.zeros(258, dtype=backend.xp.int8),
                metadata,
                new_data=True,
            )


def test_rate_match_dematch_short_buffers_wrap_by_effective_length_both_backends():
    config = SegmenterConfig(
        BaseGraph.BG2,
        nof_ch_symbols=255,
        rv=0,
        modulation="QPSK",
        nref=263,
    )
    received = ldpc.segment_rx(
        backend.xp.ones(510, dtype=backend.xp.int8),
        336,
        config,
    )[0]
    result = _host(ldpc.rate_dematch(received.llrs, received.metadata, new_data=True).llrs)
    np.testing.assert_array_equal(result[:247], 2)
    np.testing.assert_array_equal(result[247:263], 1)
    assert result[263] == 0
    np.testing.assert_array_equal(result[264:352], 127)
    np.testing.assert_array_equal(result[352:], 0)

    metadata = CodeBlockMetadata(
        base_graph=BaseGraph.BG2,
        lifting_size=2,
        rv=0,
        modulation="QPSK",
        nref=8,
        full_length=100,
        rm_length=12,
        nof_filler_bits=0,
    )
    result = _host(
        ldpc.rate_dematch(
            backend.xp.ones(12, dtype=backend.xp.int8),
            metadata,
            new_data=True,
        ).llrs
    )
    np.testing.assert_array_equal(result[:4], 2)
    np.testing.assert_array_equal(result[4:8], 1)
    np.testing.assert_array_equal(result[8:], 0)

    codeblock = np.zeros(100, dtype=np.uint8)
    codeblock[:8] = np.array([1, 0, 0, 1, 1, 1, 0, 0], dtype=np.uint8)
    codeblock[8:12] = 1
    selected = np.array([1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1], dtype=np.uint8)
    interleaved = selected.reshape(2, 6).T.reshape(-1)
    matched = ldpc.rate_match(backend.xp.asarray(codeblock), metadata)
    np.testing.assert_array_equal(_host(matched.bits), interleaved)
    llrs = np.where(interleaved == 0, 10, -10).astype(np.int8)
    recovered = ldpc.rate_dematch(
        backend.xp.asarray(llrs),
        metadata,
        new_data=True,
    )
    expected = np.zeros(100, dtype=np.int16)
    deinterleaved = llrs.reshape(6, 2).T.reshape(-1)
    np.add.at(expected, np.concatenate((np.arange(8), np.arange(4))), deinterleaved)
    np.testing.assert_array_equal(_host(recovered.llrs)[:8], expected[:8])


def test_early_termination_honors_minimum_iterations_both_backends():
    rng = np.random.default_rng(6122026)
    message = rng.integers(0, 2, size=22 * 128, dtype=np.uint8)
    encoded = ldpc.encode(
        backend.xp.asarray(message),
        EncoderConfig(BaseGraph.BG1, 128),
    ).bits
    result = ldpc.decode(
        backend.xp.where(encoded == 0, 10, -10).astype(backend.xp.int8),
        DecoderConfig(
            BaseGraph.BG1,
            128,
            max_iterations=3,
            min_iterations=2,
            early_termination=True,
        ),
    )
    assert result.success is True
    assert result.iterations >= 2
    np.testing.assert_array_equal(_host(result.bits)[: message.size], message)


def test_noisy_layered_decoder_replaces_previous_layer_messages_both_backends():
    ldpc.clear_cache()
    tbc = 336
    rate_matched_length = 510
    packed = (37 * np.arange(tbc // 8) + 19).astype(np.uint8)
    message = np.unpackbits(packed)
    segmenter = SegmenterConfig(
        BaseGraph.BG2,
        nof_ch_symbols=rate_matched_length // 2,
        modulation="QPSK",
    )
    codeblock = ldpc.segment_tx(backend.xp.asarray(message), segmenter).codeblocks[0]
    encoded = ldpc.encode(
        codeblock.bits,
        EncoderConfig(BaseGraph.BG2, codeblock.metadata.lifting_size),
    )
    matched = ldpc.rate_match(encoded.bits, codeblock.metadata)
    noise = np.random.default_rng(7601).normal(0, 50, rate_matched_length)
    llrs = np.where(_host(matched.bits), -80, 80) + noise
    recovered = ldpc.rate_dematch(
        backend.xp.asarray(np.clip(np.rint(llrs), -120, 120).astype(np.int8)),
        codeblock.metadata,
        new_data=True,
    )
    result = ldpc.decode(
        recovered.llrs,
        DecoderConfig(
            BaseGraph.BG2,
            codeblock.metadata.lifting_size,
            nof_filler_bits=codeblock.metadata.nof_filler_bits,
            nof_crc_bits=16,
            max_iterations=20,
            early_termination=True,
        ),
    )
    assert result.success is True
    assert result.converged is True
    assert result.iterations == 5
    np.testing.assert_array_equal(_host(result.bits)[:tbc], message)


def test_public_zero_llr_failure():
    result = ldpc.decode(
        backend.xp.zeros(66 * 2, dtype=backend.xp.int8),
        DecoderConfig(BaseGraph.BG1, 2, max_iterations=1, min_iterations=0, early_termination=False),
    )
    assert result.success is False
    np.testing.assert_array_equal(_host(result.bits), np.ones(44, dtype=np.uint8))
