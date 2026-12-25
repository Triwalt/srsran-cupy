"""Unit tests for pure-NumPy and optional-CuPy RF DSP primitives (tools/rf/dsp.py)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rf import dsp, framing  # noqa: E402


# ---------------------------------------------------------------------------
# firwin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window", ["hamming", "hann", "boxcar", ("kaiser", 5.0)])
def test_firwin_lowpass_symmetry_and_dc_unity(window):
    h = dsp.firwin(65, 0.25, window=window)
    assert h.shape == (65,)
    assert h.dtype == np.float64
    assert np.all(np.isfinite(h))
    np.testing.assert_allclose(h, h[::-1], atol=1e-15)
    np.testing.assert_allclose(np.sum(h), 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "pass_zero,cutoff",
    [
        ("lowpass", 0.2),
        ("highpass", 0.35),
        ("bandpass", [0.2, 0.4]),
        ("bandstop", [0.2, 0.4]),
    ],
)
def test_firwin_filter_types_response(pass_zero, cutoff):
    h = dsp.firwin(101, cutoff, window="hamming", pass_zero=pass_zero)
    np.testing.assert_allclose(h, h[::-1], atol=1e-15)
    w = np.linspace(0.0, 1.0, 2049)  # normalized to Nyquist
    n = np.arange(len(h))
    resp = np.abs(np.exp(-1j * np.pi * np.outer(w, n)) @ h)
    if pass_zero == "lowpass":
        assert resp[0] == pytest.approx(1.0, abs=1e-12)
        assert resp[-1] < 1e-2
    elif pass_zero == "highpass":
        assert resp[0] < 1e-2
        assert resp[-1] == pytest.approx(1.0, abs=1e-12)
    elif pass_zero == "bandpass":
        assert resp[0] < 1e-2
        assert resp[-1] < 1e-2
        assert resp[np.argmin(np.abs(w - 0.3))] == pytest.approx(1.0, abs=1e-2)
    else:
        assert resp[0] == pytest.approx(1.0, abs=1e-2)
        assert resp[-1] == pytest.approx(1.0, abs=1e-2)
        assert resp[np.argmin(np.abs(w - 0.3))] < 1e-2


def test_firwin_ul_search_193_tap_filter():
    fs = 61_440_000
    h = dsp.firwin(193, 2.0e6, fs=fs)
    assert h.shape == (193,)
    np.testing.assert_allclose(h, h[::-1], atol=1e-15)
    np.testing.assert_allclose(np.sum(h), 1.0, atol=1e-12)
    freqs = np.array([0.0, 1.0e6, 10.0e6, 20.0e6])
    n = np.arange(len(h)) - 96
    mag = np.abs(np.exp(-2j * np.pi * np.outer(freqs, n) / fs) @ h)
    assert mag[0] == pytest.approx(1.0, abs=1e-12)
    assert mag[1] > 0.99
    assert mag[2] < 1e-2
    assert mag[3] < 1e-2


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(numtaps=0, cutoff=0.2),
        dict(numtaps=True, cutoff=0.2),
        dict(numtaps=16, cutoff=0.3, pass_zero="highpass"),
        dict(numtaps=31, cutoff=[0.4, 0.2], pass_zero="bandpass"),
        dict(numtaps=31, cutoff=1.0),
        dict(numtaps=31, cutoff=0.2, fs=0.0),
        dict(numtaps=31, cutoff=0.2, pass_zero="invalid"),
        dict(numtaps=31, cutoff=0.2, window="unknown"),
    ],
)
def test_firwin_invalid_args(kwargs):
    with pytest.raises(ValueError):
        dsp.firwin(**kwargs)


# ---------------------------------------------------------------------------
# oaconvolve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize(
    "dtype,atol",
    [
        (np.float32, 1e-4),
        (np.float64, 1e-11),
        (np.complex64, 1e-4),
        (np.complex128, 1e-11),
    ],
)
def test_oaconvolve_1d_matches_np_convolve(mode, dtype, atol):
    rng = np.random.default_rng(101)
    if np.issubdtype(dtype, np.complexfloating):
        a = (rng.standard_normal(1027) + 1j * rng.standard_normal(1027)).astype(dtype)
        b = (rng.standard_normal(33) + 1j * rng.standard_normal(33)).astype(dtype)
    else:
        a = rng.standard_normal(1027).astype(dtype)
        b = rng.standard_normal(33).astype(dtype)
    actual = dsp.oaconvolve(a, b, mode=mode, backend="numpy")
    expected = np.convolve(a, b, mode=mode)
    assert actual.dtype == np.dtype(dtype)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("dtype,atol", [(np.complex64, 1e-4), (np.complex128, 1e-11)])
def test_oaconvolve_2d_axes_1(mode, dtype, atol):
    rng = np.random.default_rng(202)
    x = (rng.standard_normal((3, 513)) + 1j * rng.standard_normal((3, 513))).astype(dtype)
    h = (rng.standard_normal((1, 19)) + 1j * rng.standard_normal((1, 19))).astype(dtype)
    actual = dsp.oaconvolve(x, h, mode=mode, axes=1, backend="numpy")
    expected = np.stack([np.convolve(x[r], h[0], mode=mode) for r in range(x.shape[0])])
    assert actual.dtype == np.dtype(dtype)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


# ---------------------------------------------------------------------------
# correlate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("method", ["fft", "direct"])
@pytest.mark.parametrize("dtype,atol", [(np.complex64, 1e-4), (np.complex128, 1e-11)])
def test_correlate_matches_np_correlate(mode, method, dtype, atol):
    rng = np.random.default_rng(303)
    a = (rng.standard_normal(400) + 1j * rng.standard_normal(400)).astype(dtype)
    b = (rng.standard_normal(57) + 1j * rng.standard_normal(57)).astype(dtype)
    actual = dsp.correlate(a, b, mode=mode, method=method, backend="numpy")
    expected = np.correlate(a, b, mode=mode)
    assert actual.shape == expected.shape
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_correlate_same_when_in1_shorter():
    rng = np.random.default_rng(304)
    a = (rng.standard_normal(21) + 1j * rng.standard_normal(21)).astype(np.complex128)
    b = (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(np.complex128)
    c_fft = dsp.correlate(a, b, mode="same", method="fft", backend="numpy")
    c_dir = dsp.correlate(a, b, mode="same", method="direct", backend="numpy")
    assert c_fft.shape == (21,)
    np.testing.assert_allclose(c_fft, c_dir, atol=1e-11)


# ---------------------------------------------------------------------------
# resample_poly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "up,down",
    [(32, 1), (1, 32), (4, 1), (1, 4), (16, 1), (1, 16), (3, 2), (1, 1)],
)
def test_resample_poly_1d_and_2d_shapes_and_tone(up, down):
    n_in = 192
    f_norm = 0.01  # low enough to remain in passband for all tested ratios
    t = np.arange(n_in, dtype=np.float64)
    tone = np.exp(2j * np.pi * f_norm * t).astype(np.complex128)
    x_2d = np.stack([tone, 0.5 * tone * np.exp(0.7j)])

    y1 = dsp.resample_poly(tone, up, down, backend="numpy")
    y2 = dsp.resample_poly(x_2d, up, down, axis=1, backend="numpy")
    expected_len = (n_in * up + down - 1) // down
    assert y1.shape == (expected_len,)
    assert y2.shape == (2, expected_len)
    np.testing.assert_allclose(y2[0], y1, atol=1e-12)

    if (up, down) == (1, 1):
        np.testing.assert_array_equal(y1, tone)
        return

    # Check interior samples preserve amplitude and phase of the low-frequency tone.
    margin = max(24, 12 * max(up, down) // down + 8)
    t_out = np.arange(expected_len, dtype=np.float64) * (down / up)
    ref_out = np.exp(2j * np.pi * f_norm * t_out)
    if expected_len > 2 * margin:
        sl = slice(margin, expected_len - margin)
        np.testing.assert_allclose(y1[sl], ref_out[sl], atol=2e-2)


@pytest.mark.parametrize("ratio", [(4, 1), (1, 4), (3, 2), (16, 1), (1, 16), (32, 1), (1, 32)])
def test_resample_poly_impulse_zero_phase(ratio):
    up, down = ratio
    n_in = 640
    idx = 320  # divisible by 32 so downsampled peak falls on exact integer index
    x = np.zeros(n_in, dtype=np.complex128)
    x[idx] = 1.0 + 0.0j
    y = dsp.resample_poly(x, up, down, backend="numpy")
    expected_peak = (idx * up) // down
    assert int(np.argmax(np.abs(y))) == expected_peak
    # Real impulse response should stay symmetric around the peak.
    np.testing.assert_allclose(np.imag(y), 0.0, atol=1e-14)
    w = min(expected_peak, len(y) - 1 - expected_peak, 16)
    np.testing.assert_allclose(
        y[expected_peak - w : expected_peak + w + 1],
        y[expected_peak - w : expected_peak + w + 1][::-1],
        atol=1e-12,
    )


@pytest.mark.parametrize("factor", [4, 16, 32])
def test_resample_poly_up_down_roundtrip(factor):
    n_bb = 256
    t = np.arange(n_bb, dtype=np.float64)
    x = (
        0.7 * np.exp(2j * np.pi * 0.05 * t)
        + 0.3 * np.exp(-2j * np.pi * 0.09 * t + 0.4j)
    ).astype(np.complex128)
    up_sig = dsp.resample_poly(x, factor, 1, backend="numpy")
    rt = dsp.resample_poly(up_sig, 1, factor, backend="numpy")
    assert rt.shape == x.shape
    sl = slice(32, n_bb - 32)
    np.testing.assert_allclose(rt[sl], x[sl], atol=2e-2)


@pytest.mark.parametrize("padtype", ["constant", "mean", "median", "minimum", "maximum", "edge", "symmetric", "reflect", "wrap"])
def test_resample_poly_padtypes(padtype):
    x = np.linspace(1.0, 5.0, 128, dtype=np.float64)
    y = dsp.resample_poly(x, 2, 1, padtype=padtype, backend="numpy")
    assert y.shape == (256,)
    assert np.all(np.isfinite(y))
    if padtype == "mean":
        const_y = dsp.resample_poly(np.full(64, 3.0), 3, 2, padtype=padtype, backend="numpy")
        np.testing.assert_allclose(const_y, 3.0, atol=1e-12)
    elif padtype in ("edge", "symmetric", "reflect"):
        # Polyphase Kaiser prototype has ~0.06% per-phase DC gain ripple for up=3, down=2.
        const_y = dsp.resample_poly(np.full(64, 3.0), 3, 2, padtype=padtype, backend="numpy")
        np.testing.assert_allclose(const_y, 3.0, atol=5e-3)


# ---------------------------------------------------------------------------
# Metadata & backend resolution
# ---------------------------------------------------------------------------


def test_resample_and_bandpass_metadata_rfc0008():
    meta = dsp.resample_poly_metadata(32, guard_bb=32, backend="numpy")
    assert meta["function"] == "tools.rf.dsp.resample_poly"
    assert meta["dsp_backend"] == "numpy"
    assert meta["cupy_version"] is None
    assert meta["up"] == 1
    assert meta["down"] == 32
    assert meta["window"] == ["kaiser", 5.0]
    assert meta["cutoff_rel_nyquist"] == pytest.approx(1.0 / 32.0)
    assert meta["half_len"] == 320
    assert meta["fir_taps"] == 641
    assert meta["nominal_group_delay_rf_before_trim"] == 320.0
    assert meta["zero_phase_after_trim"] is True
    assert meta["net_group_delay_samples"] == 0.0
    assert meta["guard_bb"] == 32
    assert meta["guard_rf"] == 1024

    bp = dsp.search_bandpass_metadata(61_440_000, numtaps=193, cutoff_hz=2.0e6, center_hz=21.06e6)
    assert bp["function"] == "tools.rf.dsp.firwin+oaconvolve"
    assert bp["fs_hz"] == 61_440_000
    assert bp["numtaps"] == 193
    assert bp["window"] == "hamming"
    assert bp["cutoff_hz"] == 2.0e6
    assert bp["center_hz"] == 21.06e6
    assert bp["mode"] == "same"
    assert bp["half_len"] == 96
    assert bp["nominal_group_delay_samples_before_trim"] == 96.0
    assert bp["zero_phase_after_trim"] is True
    assert bp["net_group_delay_samples"] == 0.0
    assert bp["applied_on_search_branch_only"] is True


def test_resolve_dsp_backend_invalid_and_forced_cupy_blocked(monkeypatch):
    for bad in ("invalid", "", 123, None):
        with pytest.raises(ValueError):
            dsp.resolve_dsp_backend(bad)  # type: ignore[arg-type]

    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(RuntimeError, match="unavailable"):
        dsp.resolve_dsp_backend("cupy")
    with pytest.raises(RuntimeError, match="unavailable"):
        dsp.resample_poly(np.ones(8, dtype=np.complex64), 4, 1, backend="cupy")

    monkeypatch.setenv("SRSRAN_CUPY_BACKEND", "cupy")
    monkeypatch.setitem(sys.modules, "srsran_cupy", None)
    monkeypatch.setitem(sys.modules, "srsran_cupy.common", None)
    monkeypatch.setitem(sys.modules, "srsran_cupy.common.backend", None)
    with pytest.raises(RuntimeError, match="unavailable"):
        dsp.resolve_dsp_backend("auto")


def test_resample_poly_tuple_taps():
    x = np.linspace(-1.0, 1.0, 32, dtype=np.float64)
    taps = (0.25, 0.5, 0.25)
    y_tuple = dsp.resample_poly(x, 2, 1, window=taps, backend="numpy")
    y_list = dsp.resample_poly(x, 2, 1, window=list(taps), backend="numpy")
    y_arr = dsp.resample_poly(x, 2, 1, window=np.array(taps), backend="numpy")
    np.testing.assert_array_equal(y_tuple, y_list)
    np.testing.assert_array_equal(y_tuple, y_arr)

    y_kaiser = dsp.resample_poly(x, 2, 1, window=("kaiser", 5.0), backend="numpy")
    assert y_kaiser.shape == (64,)

    with pytest.raises(ValueError, match="non-empty 1-D"):
        dsp.resample_poly(x, 2, 1, window=(), backend="numpy")


@pytest.mark.cpu
def test_numpy_subprocess_does_not_import_cupy_or_scipy():
    code = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tools.rf import dsp, framing\n"
        "assert dsp.resolve_dsp_backend('auto') == 'numpy'\n"
        "assert dsp.resolve_dsp_backend('numpy') == 'numpy'\n"
        "x = np.ones(64, dtype=np.complex64)\n"
        "_ = dsp.firwin(33, 0.25)\n"
        "_ = dsp.oaconvolve(x, np.ones(5, dtype=np.complex64), mode='same')\n"
        "_ = dsp.correlate(x, np.ones(5, dtype=np.complex64), mode='valid')\n"
        "_ = dsp.resample_poly(x, 4, 1)\n"
        "_ = framing.prepare_search_signal(x, 61_440_000, narrowband=True)\n"
        "assert 'cupy' not in sys.modules, 'cupy imported on numpy backend'\n"
        "assert 'scipy' not in sys.modules, 'scipy imported'\n"
    )
    env = dict(os.environ, SRSRAN_CUPY_BACKEND="numpy")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# GPU / CuPy parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("up,down", [(32, 1), (1, 32), (4, 1), (1, 4), (3, 2)])
@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("dtype,tol", [(np.complex64, 1e-5), (np.complex128, 1e-11)])
def test_gpu_resample_poly_parity(up, down, ndim, dtype, tol):
    import cupy as cp

    rng = np.random.default_rng(701)
    shape = (256,) if ndim == 1 else (2, 256)
    x_np = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    axis = -1 if ndim == 1 else 1
    ref = dsp.resample_poly(x_np, up, down, axis=axis, backend="numpy")

    out_host = dsp.resample_poly(x_np, up, down, axis=axis, backend="cupy")
    assert isinstance(out_host, np.ndarray)
    np.testing.assert_allclose(out_host, ref, rtol=0, atol=tol)

    x_cp = cp.asarray(x_np)
    out_dev = dsp.resample_poly(x_cp, up, down, axis=axis)
    assert isinstance(out_dev, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(out_dev), ref, rtol=0, atol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,rtol,atol", [(np.complex64, 1e-5, 1e-5), (np.complex128, 0.0, 1e-11)])
def test_gpu_oaconvolve_and_correlate_parity(dtype, rtol, atol):
    import cupy as cp

    rng = np.random.default_rng(702)
    a_np = (rng.standard_normal(1024) + 1j * rng.standard_normal(1024)).astype(dtype)
    b_np = (rng.standard_normal(41) + 1j * rng.standard_normal(41)).astype(dtype)

    for mode in ("full", "same", "valid"):
        ref_conv = dsp.oaconvolve(a_np, b_np, mode=mode, backend="numpy")
        out_conv_h = dsp.oaconvolve(a_np, b_np, mode=mode, backend="cupy")
        out_conv_d = dsp.oaconvolve(cp.asarray(a_np), cp.asarray(b_np), mode=mode)
        assert isinstance(out_conv_h, np.ndarray)
        assert isinstance(out_conv_d, cp.ndarray)
        np.testing.assert_allclose(out_conv_h, ref_conv, rtol=rtol, atol=atol)
        np.testing.assert_allclose(cp.asnumpy(out_conv_d), ref_conv, rtol=rtol, atol=atol)

        ref_corr = dsp.correlate(a_np, b_np, mode=mode, method="fft", backend="numpy")
        out_corr_h = dsp.correlate(a_np, b_np, mode=mode, method="fft", backend="cupy")
        out_corr_d = dsp.correlate(cp.asarray(a_np), cp.asarray(b_np), mode=mode, method="fft")
        assert isinstance(out_corr_h, np.ndarray)
        assert isinstance(out_corr_d, cp.ndarray)
        np.testing.assert_allclose(out_corr_h, ref_corr, rtol=rtol, atol=atol)
        np.testing.assert_allclose(cp.asnumpy(out_corr_d), ref_corr, rtol=rtol, atol=atol)


@pytest.mark.gpu
def test_gpu_prepare_search_signal_parity():
    import cupy as cp

    rng = np.random.default_rng(703)
    x_np = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64)
    ref = framing.prepare_search_signal(x_np, 61_440_000, narrowband=True, backend="numpy")
    out_h = framing.prepare_search_signal(x_np, 61_440_000, narrowband=True, backend="cupy")
    out_d = framing.prepare_search_signal(cp.asarray(x_np), 61_440_000, narrowband=True)
    assert isinstance(out_h, np.ndarray)
    assert isinstance(out_d, cp.ndarray)
    np.testing.assert_allclose(out_h, ref, rtol=0, atol=1e-5)
    np.testing.assert_allclose(cp.asnumpy(out_d), ref, rtol=0, atol=1e-5)
