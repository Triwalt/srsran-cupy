"""Unit tests for offline 2x2 MIMO probe, Stage 2 decoding, replay, OTA matrix, and CLI."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import typing

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rf import cli, mimo  # noqa: E402


@pytest.fixture(scope="module")
def mimo_runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("mimo_stage2")
    results = {}
    for cfg_name in ("pdsch", "pusch_tpmi0", "pusch_tpmi1"):
        results[cfg_name] = mimo.run_mimo_config(
            "sim",
            cfg_name,
            base / cfg_name,
            warm=2,
            count=42,
            keep_raw=True,
        )
    return base, results


# ---------------------------------------------------------------------------
# Stage 1 dual-channel probe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", ["pdsch", "pusch"])
def test_mimo_probe_sim(tmp_path, direction):
    summary = mimo.run_mimo_probe(
        "sim",
        tmp_path / f"probe_{direction}",
        direction=direction,
        warm=2,
        count=42,
        sim_dt=142,
        sim_startup_gap=2000,
    )
    assert summary["synced"] is True
    assert summary["port_order_ok"] is True
    assert summary["port_order_tdm_ok"] is True
    assert summary["port_order_fdm_ok"] is True
    assert summary["device_aligned_valid"] is True
    assert summary["captured_subframes"] >= 1
    assert summary["tdm_iso_tx0_db_mean"] > 15.0
    assert summary["tdm_iso_tx1_db_mean"] > 15.0
    assert summary["fdm_iso_tx0_db_mean"] > 15.0
    assert summary["fdm_iso_tx1_db_mean"] > 15.0
    assert summary["resample_metadata"]["function"] == "tools.rf.dsp.resample_poly"
    assert summary["first_cp_comparison"] is not None
    if direction == "pusch":
        assert summary["search_bandpass_metadata"] is not None
        assert summary["search_bandpass_metadata"]["numtaps"] == 193
    else:
        assert summary["search_bandpass_metadata"] is None


# ---------------------------------------------------------------------------
# Stage 2 dual-layer decoding, replay, and batch summary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cfg_name,expected_erased", [("pdsch", 0), ("pusch_tpmi0", 13), ("pusch_tpmi1", 13)])
def test_mimo_stage2_configs(mimo_runs, cfg_name, expected_erased):
    _base, results = mimo_runs
    res = results[cfg_name]
    rep = res["report"]
    assert rep["status"] == "passed"
    assert rep["planned"] == 5
    assert rep["software_passed"] == 5
    assert rep["crc_ok"] == 5
    assert rep["tb_match"] == 5
    assert rep["passed"] == 5
    assert rep["failed"] == 0
    assert rep["device_aligned_valid"] is True

    for row in res["rows"]:
        assert row["crc_ok"] is True
        assert row["error_bits"] == 0
        assert row["erased"] == expected_erased
        assert row["dc_erased_all_zero"] is True
        assert row["dc_var_all_posinf"] is True
        assert len(row["noise_variances"]) == 2
        assert all(np.isfinite(v) and v >= 0.0 for v in row["noise_variances"])
        assert row["eq_var_layer0_p50_min_max"][0] is not None
        assert row["eq_var_layer1_p50_min_max"][0] is not None


def test_mimo_replay_and_summarize_batch(mimo_runs, tmp_path):
    base, results = mimo_runs
    run_dir = Path(results["pdsch"]["run_dir"])
    replay_dir = tmp_path / "replay_pdsch"
    rep_sum = mimo.replay_mimo_run(run_dir, replay_dir)
    assert rep_sum["compared_tbs"] == 5
    assert rep_sum["all_rx_sha_match"] is True
    assert rep_sum["all_crc_match"] is True
    assert rep_sum["all_error_bits_match"] is True
    assert rep_sum["all_decoded_sha_match"] is True
    assert rep_sum["all_eq_var_posinf_match"] is True
    assert rep_sum["all_eq_var_finite_match"] is True
    assert rep_sum["all_eq_var_nan_match"] is True
    assert rep_sum["max_abs_diff_h_eff"] == 0.0
    assert rep_sum["max_abs_diff_noise_variances"] == 0.0
    assert rep_sum["max_abs_diff_eq_var"] == 0.0
    assert rep_sum["max_abs_diff_data_llr"] == 0.0

    summary = mimo.summarize_mimo_batch(base, replay_dir=replay_dir)
    assert set(summary["stage2_decoding"].keys()) == {"pdsch", "pusch_tpmi0", "pusch_tpmi1"}
    assert len(summary["dual_backend_replay"]) == 1
    assert (base / "summary.json").is_file()
    assert (base / "README.md").is_file()


# ---------------------------------------------------------------------------
# Bootstrap CI & tiny 1-round OTA matrix sweep/evaluator
# ---------------------------------------------------------------------------


def test_burst_bootstrap_95_ci():
    assert mimo.burst_bootstrap_95_ci([], []) is None
    assert mimo.burst_bootstrap_95_ci([0, 0], [5, 5], samples=200) == [0.0, 0.0]
    assert mimo.burst_bootstrap_95_ci([5, 5], [5, 5], samples=200) == [1.0, 1.0]
    lo, hi = mimo.burst_bootstrap_95_ci([0, 1, 2, 0, 1], [5, 5, 5, 5, 5], samples=1000, seed=42)
    assert 0.0 <= lo <= 0.16 <= hi <= 1.0
    with pytest.raises(ValueError):
        mimo.burst_bootstrap_95_ci([6], [5], samples=100)


def test_ota_matrix_sim_and_corruption_detection(tmp_path):
    matrix_path = tmp_path / "matrix.json"
    matrix_cfg = {
        "rounds": 1,
        "max_seconds": 300,
        "att_db": 10.0,
        "gain_db": 26.0,
        "peak": 3072,
        "warm": 2,
        "count": 42,
        "shuffle_seed": 760_000,
        "base_seed": 3_000_000,
        "pdsch": {"config_name": "pdsch", "lo": 2_450_000_000, "back": [0.0]},
        "pusch": {"config_name": "pusch_tpmi0", "lo": 2_440_000_000, "back": [0.0]},
    }
    matrix_path.write_text(json.dumps(matrix_cfg), encoding="utf-8")
    out_dir = tmp_path / "sweep"
    sweep = mimo.run_ota_matrix(matrix_path, out_dir, mode="sim", min_free_gb=0.0)
    assert sweep["completed"] == 2
    assert sweep["invalid"] == 0
    assert sweep["stopped_reason"] is None

    eval_ok = mimo.evaluate_ota_matrix(out_dir, verify_board_files=True, bootstrap_samples=200)
    assert eval_ok["records_count"] == 10
    assert eval_ok["invalid_count"] == 0
    assert eval_ok["unique_payloads"] == 10
    assert eval_ok["total_passed"] == 10
    assert (out_dir / "quality.csv").is_file()

    # Corrupt rx.npy in a copied directory and confirm verify_board_files detects it.
    corrupt_dir = tmp_path / "sweep_corrupt"
    shutil.copytree(out_dir, corrupt_dir)
    rx_file = next((corrupt_dir / "formal").glob("pdsch-*/0/rx.npy"))
    arr = np.load(rx_file, allow_pickle=False)
    arr[0, 0] += 1.0
    np.save(rx_file, arr, allow_pickle=False)
    with pytest.raises(ValueError, match="rx.npy verification failed"):
        mimo.evaluate_ota_matrix(corrupt_dir, verify_board_files=True, bootstrap_samples=100)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_ota_matrix_round2_archive_integrity(tmp_path):
    matrix_path = tmp_path / "matrix.json"
    matrix_cfg = {
        "rounds": 1,
        "max_seconds": 300,
        "att_db": 10.0,
        "gain_db": 26.0,
        "peak": 3072,
        "warm": 2,
        "count": 42,
        "shuffle_seed": 760_000,
        "base_seed": 3_100_000,
        "pdsch": {"config_name": "pdsch", "lo": 2_450_000_000, "back": [0.0]},
        "pusch": {"config_name": "pusch_tpmi0", "lo": 2_440_000_000, "back": [0.0]},
    }
    matrix_path.write_text(json.dumps(matrix_cfg), encoding="utf-8")
    base_dir = tmp_path / "sweep_base"
    mimo.run_ota_matrix(matrix_path, base_dir, mode="sim", min_free_gb=0.0)

    def _clone(name: str) -> tuple[Path, Path]:
        dst = tmp_path / name
        shutil.copytree(base_dir, dst)
        dl_dir = next((dst / "formal").glob("pdsch-*"))
        return dst, dl_dir

    # 1a: Legitimate producer-format unsynced DL archive passes with DL BLER=1.0.
    dst, dl_dir = _clone("unsynced_valid")
    sync = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
    sync.update(synced=False, gain_rf=None, slot_rf_ranges=[])
    (dl_dir / "sync.json").write_text(json.dumps(sync), encoding="utf-8")
    rows = _read_jsonl(dl_dir / "rows.jsonl")
    unsynced_rows = [
        {
            "id": r["id"],
            "seed": r["seed"],
            "payload_sha256": r["payload_sha256"],
            "synced": False,
            "state": "missing",
            "missing": True,
            "crc_ok": False,
            "error_bits": None,
            "tb_match": False,
            "ok": False,
        }
        for r in rows
    ]
    _write_jsonl(dl_dir / "rows.jsonl", unsynced_rows)
    eval_unsynced = mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)
    assert eval_unsynced["planned_jobs"] == 2
    assert eval_unsynced["invalid_jobs"] == 0
    assert eval_unsynced["records_count"] == 10
    assert eval_unsynced["total_passed"] == 5
    q_by_dir = {q["d"]: q for q in eval_unsynced["quality"]}
    assert q_by_dir["pdsch"]["bler"] == 1.0
    assert q_by_dir["pdsch"]["missing"] == 5
    assert q_by_dir["pusch"]["passed"] == 5

    # 1b: Flipping only synced=False while keeping state="complete"/ok=True must be rejected.
    dst, dl_dir = _clone("unsynced_complete_contradiction")
    sync = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
    sync["synced"] = False
    (dl_dir / "sync.json").write_text(json.dumps(sync), encoding="utf-8")
    rows = _read_jsonl(dl_dir / "rows.jsonl")
    for r in rows:
        r["synced"] = False
    _write_jsonl(dl_dir / "rows.jsonl", rows)
    with pytest.raises(ValueError):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # 1b-row: Valid unsynced sync.json paired with a synced=False/state="complete" row hits row check directly.
    dst, dl_dir = _clone("unsynced_valid_sync_complete_row")
    sync = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
    sync.update(synced=False, gain_rf=None, slot_rf_ranges=[])
    (dl_dir / "sync.json").write_text(json.dumps(sync), encoding="utf-8")
    rows = _read_jsonl(dl_dir / "rows.jsonl")
    rows[0].update(synced=False, state="complete", missing=False, crc_ok=True, error_bits=0, tb_match=True, ok=True)
    for r in rows[1:]:
        r.update(synced=False, state="missing", missing=True, crc_ok=False, error_bits=None, tb_match=False, ok=False)
    _write_jsonl(dl_dir / "rows.jsonl", rows)
    with pytest.raises(ValueError, match="inconsistent unsynced/missing row fields"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # 1c: Additional contradiction checks (missing+ok, non-bool flags, bad ok/crc_ok/error_bits/state).
    dst, dl_dir = _clone("unsynced_missing_ok")
    sync = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
    sync.update(synced=False, gain_rf=None, slot_rf_ranges=[])
    (dl_dir / "sync.json").write_text(json.dumps(sync), encoding="utf-8")
    bad_rows = [dict(r, ok=(idx == 0)) for idx, r in enumerate(unsynced_rows)]
    _write_jsonl(dl_dir / "rows.jsonl", bad_rows)
    with pytest.raises(ValueError):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    for label, mutate in (
        ("nonbool_synced", lambda s, rs: (s.__setitem__("synced", 1), [r.__setitem__("synced", 1) for r in rs])),
        ("nonbool_ok", lambda _s, rs: rs[0].__setitem__("ok", 1)),
        ("ok_with_crc_false", lambda _s, rs: rs[0].__setitem__("crc_ok", False)),
        ("ok_with_err_bits", lambda _s, rs: rs[0].__setitem__("error_bits", 1)),
        ("err_bits_gt_tbs", lambda _s, rs: rs[0].update(error_bits=999_999, tb_match=False, ok=False)),
        ("nonpos_gain_rf", lambda s, _rs: s.__setitem__("gain_rf", 0.0)),
        ("bad_state", lambda _s, rs: rs[0].__setitem__("state", "partial")),
    ):
        dst, dl_dir = _clone(f"contra_{label}")
        s = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
        rs = _read_jsonl(dl_dir / "rows.jsonl")
        mutate(s, rs)
        (dl_dir / "sync.json").write_text(json.dumps(s), encoding="utf-8")
        _write_jsonl(dl_dir / "rows.jsonl", rs)
        with pytest.raises(ValueError):
            mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # 1d: Legitimate synced=True row marked missing (e.g., decoder returned None) stays valid.
    dst, dl_dir = _clone("synced_missing_row")
    rs = _read_jsonl(dl_dir / "rows.jsonl")
    rs[0].update(state="missing", missing=True, ok=False, crc_ok=False, tb_match=False, error_bits=None)
    _write_jsonl(dl_dir / "rows.jsonl", rs)
    eval_sm = mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)
    assert eval_sm["total_passed"] == 9
    assert {q["d"]: q for q in eval_sm["quality"]}["pdsch"]["missing"] == 1

    # 2a/2b: Lower-bound violations (slot_rf == -1, and slot_rf == 0 with guard_rf > 0).
    for label, target_slot0 in (("slot_rf_neg1", -1), ("guard_underflow", 0)):
        for update_ranges in (False, True):
            dst, dl_dir = _clone(f"{label}_rng{int(update_ranges)}")
            plan = json.loads((dl_dir / "plan.json").read_text(encoding="utf-8"))
            step = plan["step"]
            sync = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
            rs = _read_jsonl(dl_dir / "rows.jsonl")
            shift = target_slot0 - rs[0]["slot_rf"]
            sync["origin_rf"] += shift
            if update_ranges:
                sync["slot_rf_ranges"] = [[a + shift, b + shift] for a, b in sync["slot_rf_ranges"]]
            for r in rs:
                r["slot_rf"] += shift
                r["decimation_phase"] = r["slot_rf"] % step
            (dl_dir / "sync.json").write_text(json.dumps(sync), encoding="utf-8")
            _write_jsonl(dl_dir / "rows.jsonl", rs)
            with pytest.raises(ValueError):
                mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # 2c: Upper-bound violation against consistent aligned length, plus tampered dev["aligned"] without board verify.
    dst, dl_dir = _clone("upper_bound_meta")
    plan = json.loads((dl_dir / "plan.json").read_text(encoding="utf-8"))
    dev = json.loads((dl_dir / "device.json").read_text(encoding="utf-8"))
    sync = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
    rs = _read_jsonl(dl_dir / "rows.jsonl")
    shift = dev["aligned"] + 1 - sync["slot_rf_ranges"][-1][1]
    sync["origin_rf"] += shift
    sync["slot_rf_ranges"] = [[a + shift, b + shift] for a, b in sync["slot_rf_ranges"]]
    for r in rs:
        r["slot_rf"] += shift
        r["decimation_phase"] = r["slot_rf"] % plan["step"]
    (dl_dir / "sync.json").write_text(json.dumps(sync), encoding="utf-8")
    _write_jsonl(dl_dir / "rows.jsonl", rs)
    with pytest.raises(ValueError, match="out of bounds"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    dst, dl_dir = _clone("upper_bound_raw_mismatch")
    dev = json.loads((dl_dir / "device.json").read_text(encoding="utf-8"))
    dev["aligned"] += 1
    (dl_dir / "device.json").write_text(json.dumps(dev), encoding="utf-8")
    with pytest.raises(ValueError, match="aligned length mismatch"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=False, bootstrap_samples=100)
    with pytest.raises(ValueError, match="aligned length mismatch"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # 2d: Wrong decimation_phase must be rejected.
    dst, dl_dir = _clone("bad_decim_phase")
    plan = json.loads((dl_dir / "plan.json").read_text(encoding="utf-8"))
    rs = _read_jsonl(dl_dir / "rows.jsonl")
    rs[0]["decimation_phase"] = (rs[0]["decimation_phase"] + 1) % plan["step"]
    _write_jsonl(dl_dir / "rows.jsonl", rs)
    with pytest.raises(ValueError, match="decimation_phase"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # 2e: Tampered sync.json slot_rf_ranges must be rejected.
    dst, dl_dir = _clone("bad_slot_rf_ranges")
    sync = json.loads((dl_dir / "sync.json").read_text(encoding="utf-8"))
    sync["slot_rf_ranges"][0][0] += 1
    (dl_dir / "sync.json").write_text(json.dumps(sync), encoding="utf-8")
    with pytest.raises(ValueError, match="slot_rf_ranges"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # 3: Reshaping decoded.npy from (42,) to (1, 42) preserves bytes but must be rejected.
    dst, dl_dir = _clone("reshaped_decoded")
    dec_file = dl_dir / "0" / "decoded.npy"
    dec_arr = np.load(dec_file, allow_pickle=False)
    assert dec_arr.ndim == 1
    np.save(dec_file, dec_arr.reshape(1, -1), allow_pickle=False)
    with pytest.raises(ValueError, match="decoded.npy dtype/shape mismatch"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # Also verify reshaped rx.npy is rejected.
    dst, dl_dir = _clone("reshaped_rx")
    rx_file = dl_dir / "0" / "rx.npy"
    rx_arr = np.load(rx_file, allow_pickle=False)
    np.save(rx_file, rx_arr.reshape(1, rx_arr.shape[0], rx_arr.shape[1]), allow_pickle=False)
    with pytest.raises(ValueError, match="rx.npy verification failed"):
        mimo.evaluate_ota_matrix(dst, verify_board_files=True, bootstrap_samples=100)

    # Bonus: non-string config_name in validate_ota_matrix_plan raises ValueError cleanly.
    for bad_name in (123, None, ["pdsch"]):
        with pytest.raises(ValueError, match="config_name must be a string"):
            mimo.validate_ota_matrix_plan(
                [{"r": 0, "k": 0, "d": "pdsch", "config_name": bad_name, "seed": 9_000_000}],
                tmp_path / f"bad_cfg_{type(bad_name).__name__}",
            )


# ---------------------------------------------------------------------------
# Unified CLI parser & lazy-import --help
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["siso"],
        ["siso", "stub"],
        ["siso", "coax"],
        ["siso", "ota-ism"],
        ["siso", "replay"],
        ["siso-batch"],
        ["siso-batch", "run"],
        ["siso-batch", "summary"],
        ["siso-batch", "stream-sweep"],
        ["siso-summarize"],
        ["mimo-probe"],
        ["mimo-probe", "sim"],
        ["mimo-probe", "coax"],
        ["mimo-probe", "ota"],
        ["mimo-run"],
        ["mimo-run", "sim"],
        ["mimo-run", "coax"],
        ["mimo-run", "ota"],
        ["mimo-run", "replay"],
        ["mimo-run", "summarize"],
        ["mimo-ota-sweep"],
        ["mimo-ota-sweep", "formal"],
        ["mimo-ota-sweep", "evaluate"],
        ["passive-scan"],
        ["passive-scan", "coax"],
        ["passive-scan", "ota"],
    ],
)
def test_cli_help_all_subcommands(argv):
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args([*argv, "--help"])
    assert exc.value.code == 0


def test_cli_help_subprocess_lazy_imports():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tools.rf import cli\n"
        "try:\n"
        "    cli.main(['--help'])\n"
        "except SystemExit as e:\n"
        "    assert e.code == 0\n"
        "for mod in ('numpy', 'cupy', 'scipy', 'srsran_cupy'):\n"
        "    assert mod not in sys.modules, f'eager import of {mod}'\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_cli_main_type_hints():
    hints = typing.get_type_hints(cli.main)
    assert "argv" in hints and "return" in hints


def test_transient_capture_error_case_insensitive():
    assert mimo._is_transient_capture_error(ValueError("TX timeout changed: 0 -> 1")) is True
    assert mimo._is_transient_capture_error(ValueError("RX Discontinuity detected")) is True
    assert mimo._is_transient_capture_error(ValueError("invalid gain")) is False


def test_run_ota_matrix_rejects_confirm_in_sim_mode(tmp_path):
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(
        json.dumps(
            {
                "rounds": 1,
                "pdsch": {"config_name": "pdsch", "lo": 2_450_000_000, "back": [0.0]},
                "pusch": {"config_name": "pusch_tpmi0", "lo": 2_440_000_000, "back": [0.0]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="confirm_ota_mimo"):
        mimo.run_ota_matrix(matrix_path, tmp_path / "out", mode="sim", confirm_ota_mimo=True, min_free_gb=0.0)


def test_mimo_replay_cli_exit_code_checks(tmp_path, monkeypatch):
    base_summary = {
        "compared_tbs": 5,
        "all_rx_sha_match": True,
        "all_crc_match": True,
        "all_error_bits_match": True,
        "all_decoded_sha_match": True,
        "all_eq_var_masks_match": True,
    }
    args = argparse.Namespace(mimo_cmd="replay", run_dir=tmp_path, out_dir=tmp_path / "rep", expected_revision=None)

    monkeypatch.setattr(mimo, "replay_mimo_run", lambda *_a, **_kw: dict(base_summary))
    assert cli._handle_mimo_run(args) == 0

    for override in (
        {"compared_tbs": 0},
        {"all_decoded_sha_match": False},
        {"all_eq_var_masks_match": False},
    ):
        monkeypatch.setattr(mimo, "replay_mimo_run", lambda *_a, _ov=override, **_kw: {**base_summary, **_ov})
        assert cli._handle_mimo_run(args) == 1


def test_mimo_fail_fast_validation_no_partial_artifacts(tmp_path):
    out1 = tmp_path / "probe_ota"
    with pytest.raises(ValueError, match="confirm=True"):
        mimo.run_mimo_probe("ota", out1, confirm_ota_mimo=False)
    assert not out1.exists()

    out2 = tmp_path / "cfg_coax_att"
    with pytest.raises(ValueError, match="TX attenuation"):
        mimo.run_mimo_config("coax", "pdsch", out2, confirm_coax_mimo=True, att_db=10.0)
    assert not out2.exists()

    out3 = tmp_path / "cfg_ota_ism"
    with pytest.raises(ValueError, match="ISM band guard"):
        mimo.run_mimo_config(
            "ota", "pdsch", out3, confirm_ota_mimo=True, lo_hz=2_400_000_000, att_db=10.0, gain_db=20.0
        )
    assert not out3.exists()

    out4 = tmp_path / "cfg_missing_lib"
    with pytest.raises(ValueError, match="does not exist"):
        mimo.run_mimo_config("coax", "pdsch", out4, confirm_coax_mimo=True, lib_path=tmp_path / "missing.so")
    assert not out4.exists()


def test_ota_matrix_completeness_and_empty_plan_guards(tmp_path):
    # Empty rounds and empty backoff lists must fail before creating out_dir.
    for bad_name, bad_cfg in (
        (
            "zero_rounds",
            {
                "rounds": 0,
                "pdsch": {"config_name": "pdsch", "lo": 2_450_000_000, "back": [0.0]},
                "pusch": {"config_name": "pusch_tpmi0", "lo": 2_440_000_000, "back": []},
            },
        ),
        (
            "empty_backs",
            {
                "rounds": 1,
                "pdsch": {"config_name": "pdsch", "lo": 2_450_000_000, "back": []},
                "pusch": {"config_name": "pusch_tpmi0", "lo": 2_440_000_000, "back": []},
            },
        ),
    ):
        cfg_path = tmp_path / f"{bad_name}.json"
        cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
        bad_out = tmp_path / f"out_{bad_name}"
        with pytest.raises(ValueError):
            mimo.run_ota_matrix(cfg_path, bad_out, mode="sim", min_free_gb=0.0)
        assert not bad_out.exists()

    # Reproduce 1 round, pdsch.back=[0, 1, 2], pusch.back=[] (3 jobs, 15 TB).
    matrix_cfg = {
        "rounds": 1,
        "max_seconds": 300,
        "att_db": 10.0,
        "gain_db": 26.0,
        "peak": 3072,
        "warm": 2,
        "count": 42,
        "shuffle_seed": 760_000,
        "base_seed": 4_000_000,
        "pdsch": {"config_name": "pdsch", "lo": 2_450_000_000, "back": [0.0, 1.0, 2.0]},
        "pusch": {"config_name": "pusch_tpmi0", "lo": 2_440_000_000, "back": []},
    }
    matrix_path = tmp_path / "matrix_3.json"
    matrix_path.write_text(json.dumps(matrix_cfg), encoding="utf-8")

    # Disk-low abort records terminal execution summary before raising.
    disk_out = tmp_path / "sweep_disk_low"
    with pytest.raises(ValueError, match="insufficient disk space"):
        mimo.run_ota_matrix(matrix_path, disk_out, mode="sim", min_free_gb=1e9)
    disk_summary = json.loads((disk_out / "sweep_summary.json").read_text(encoding="utf-8"))
    assert disk_summary["planned_jobs"] == 3
    assert disk_summary["executed_jobs"] == 0
    assert disk_summary["completed_jobs"] == 0
    assert disk_summary["invalid_jobs"] == 0
    assert disk_summary["unexecuted_jobs"] == 3
    assert disk_summary["stopped_early"] is True
    assert disk_summary["stopped_reason"] == "disk_low"

    out_dir = tmp_path / "sweep_3"
    sweep = mimo.run_ota_matrix(matrix_path, out_dir, mode="sim", min_free_gb=0.0)
    assert sweep["planned_jobs"] == 3
    assert sweep["executed_jobs"] == 3
    assert sweep["completed_jobs"] == 3
    assert sweep["invalid_jobs"] == 0
    assert sweep["unexecuted_jobs"] == 0
    assert sweep["stopped_early"] is False
    assert sweep["stopped_reason"] is None

    jobs = json.loads((out_dir / "jobs.json").read_text(encoding="utf-8"))

    # Missing middle job #2 while job #3 still exists must be rejected.
    mid_gap = tmp_path / "sweep_mid_gap"
    shutil.copytree(out_dir, mid_gap)
    shutil.rmtree(mid_gap / "formal" / f"{jobs[1]['config_name']}-{jobs[1]['seed']}")
    with pytest.raises(ValueError, match="before later existing"):
        mimo.evaluate_ota_matrix(mid_gap, bootstrap_samples=100)

    # Missing trailing job #3 with stopped_reason=None must be rejected.
    trail_unstopped = tmp_path / "sweep_trail_unstopped"
    shutil.copytree(out_dir, trail_unstopped)
    shutil.rmtree(trail_unstopped / "formal" / f"{jobs[2]['config_name']}-{jobs[2]['seed']}")
    with pytest.raises(ValueError, match="no early stop"):
        mimo.evaluate_ota_matrix(trail_unstopped, bootstrap_samples=100)

    # Legitimate early stop with matching executed_jobs=2 must pass and expose counts.
    early_stop = tmp_path / "sweep_early_stop"
    shutil.copytree(out_dir, early_stop)
    shutil.rmtree(early_stop / "formal" / f"{jobs[2]['config_name']}-{jobs[2]['seed']}")
    summary_path = early_stop / "sweep_summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_data.update(
        completed=2,
        invalid=0,
        planned_jobs=3,
        executed_jobs=2,
        completed_jobs=2,
        invalid_jobs=0,
        unexecuted_jobs=1,
        stopped_early=True,
        stopped_reason="max_seconds",
    )
    summary_path.write_text(json.dumps(summary_data), encoding="utf-8")
    eval_partial = mimo.evaluate_ota_matrix(early_stop, bootstrap_samples=100)
    assert eval_partial["planned_jobs"] == 3
    assert eval_partial["executed_jobs"] == 2
    assert eval_partial["completed_jobs"] == 2
    assert eval_partial["invalid_jobs"] == 0
    assert eval_partial["unexecuted_jobs"] == 1
    assert eval_partial["stopped_early"] is True
    assert eval_partial["stopped_reason"] == "max_seconds"
    assert eval_partial["records_count"] == 10


def test_validate_ota_matrix_plan_rounds_401_and_conflicts(tmp_path):
    rounds = 401
    base_seed = 1_000_000
    seed_stride = max(2000, rounds * mimo.BURST_TBS)
    jobs_ok = []
    for r in range(rounds):
        for k in (0, 1):
            jobs_ok.append(
                {
                    "r": r,
                    "k": k,
                    "d": "pdsch",
                    "config_name": "pdsch",
                    "seed": base_seed + k * seed_stride + r * mimo.BURST_TBS,
                }
            )
    # (k=0, r=400) ends at base+2004; (k=1, r=0) starts at base+2005.
    assert base_seed + 400 * mimo.BURST_TBS < base_seed + seed_stride
    mimo.validate_ota_matrix_plan(jobs_ok, tmp_path / "fresh_out")

    # Old fixed stride=2000 collides (k=0, r=400) and (k=1, r=0) even across different configs.
    jobs_overlap = [
        {"r": 400, "k": 0, "d": "pdsch", "config_name": "pdsch", "seed": base_seed + 400 * mimo.BURST_TBS},
        {"r": 0, "k": 1, "d": "pusch", "config_name": "pusch_tpmi0", "seed": base_seed + 2000},
    ]
    with pytest.raises(ValueError, match="overlapping payload seed intervals"):
        mimo.validate_ota_matrix_plan(jobs_overlap, tmp_path / "fresh_overlap")

    # Partial payload seed interval overlap (distinct seeds/directories) must also be rejected.
    jobs_partial_overlap = [
        {"r": 0, "k": 0, "d": "pdsch", "config_name": "pdsch", "seed": 6000},
        {"r": 0, "k": 1, "d": "pdsch", "config_name": "pdsch", "seed": 6003},
    ]
    with pytest.raises(ValueError, match="overlapping payload seed intervals"):
        mimo.validate_ota_matrix_plan(jobs_partial_overlap, tmp_path / "fresh_partial_overlap")

    # Duplicate planned job directory must be rejected.
    jobs_dup = [
        {"r": 0, "k": 0, "d": "pdsch", "config_name": "pdsch", "seed": 5000},
        {"r": 1, "k": 0, "d": "pdsch", "config_name": "pdsch", "seed": 5000},
    ]
    with pytest.raises(ValueError, match="duplicate planned job directory"):
        mimo.validate_ota_matrix_plan(jobs_dup, tmp_path / "fresh_dup")

    # Pre-existing non-empty out_dir must be rejected without modifying contents.
    non_empty = tmp_path / "existing_non_empty"
    non_empty.mkdir()
    marker = non_empty / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty output directory"):
        mimo.validate_ota_matrix_plan(jobs_ok[:2], non_empty)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_evaluate_ota_matrix_uses_plan_tbs_bits(tmp_path):
    seed = 5000
    custom_tbs_bits = 400
    job_dir = tmp_path / "formal" / f"pdsch-{seed}"
    job_dir.mkdir(parents=True)
    payloads = []
    rows = []
    slot_len_rf = 7680 * 32
    guard_rf = mimo.GUARD_BB * 32
    origin_rf = 100
    for slot_i in range(mimo.BURST_TBS):
        tb = np.random.default_rng(seed + slot_i).integers(256, size=custom_tbs_bits // 8, dtype=np.uint8)
        key = mimo._sha256_bytes(tb)
        payloads.append(key)
        slot_rf = origin_rf + (2 * slot_i + 1) * slot_len_rf
        rows.append(
            {
                "id": slot_i,
                "seed": seed + slot_i,
                "payload_sha256": key,
                "synced": True,
                "state": "complete",
                "missing": False,
                "crc_ok": True,
                "error_bits": 0,
                "tb_match": True,
                "ok": True,
                "slot_rf": slot_rf,
                "decimation_phase": slot_rf % 32,
                "erased": 0,
                "sinr": 20.0,
                "kappa_p50_p95_max": [1.0, 1.0, 1.0],
                "evm_pct": [1.0, 1.0],
                "pre_errors": 0,
                "pre_bits": 100,
                "snr_est_db": 20.0,
                "eq_var_layer0_p50_min_max": [1.0, 1.0, 1.0],
                "eq_var_layer1_p50_min_max": [1.0, 1.0, 1.0],
            }
        )
    (tmp_path / "matrix.json").write_text(json.dumps({"base_seed": seed}), encoding="utf-8")
    (tmp_path / "jobs.json").write_text(
        json.dumps([{"k": 0, "d": "pdsch", "config_name": "pdsch", "seed": seed, "lo": 2_450_000_000, "back": 0.0}]),
        encoding="utf-8",
    )
    (job_dir / "plan.json").write_text(
        json.dumps(
            {
                "cfg": {"nof_layers": 2, "tbs_bits": custom_tbs_bits},
                "seed": seed,
                "count": mimo.BURST_TBS,
                "clean_pass": mimo.BURST_TBS,
                "direction": "pdsch",
                "lo_hz": 2_450_000_000,
                "backoff": 0.0,
                "mode": "sim",
                "step": 32,
                "fs": 7_680_000,
                "payloads": payloads,
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "capture.json").write_text("{}", encoding="utf-8")
    (job_dir / "device.json").write_text(
        json.dumps({"aligned_valid": True, "clips": [False, False], "delta": 0, "aligned": 10_000_000}),
        encoding="utf-8",
    )
    (job_dir / "sync.json").write_text(
        json.dumps(
            {
                "synced": True,
                "origin_rf": origin_rf,
                "step": 32,
                "slot_rf_ranges": [
                    [
                        origin_rf + (2 * idx + 1) * slot_len_rf - guard_rf,
                        origin_rf + (2 * idx + 2) * slot_len_rf + guard_rf,
                    ]
                    for idx in range(mimo.BURST_TBS)
                ],
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    mimo.evaluate_ota_matrix(tmp_path, bootstrap_samples=100)
    with (tmp_path / "quality.csv").open(encoding="utf-8") as stream:
        qrows = list(csv.DictReader(stream))
    assert len(qrows) == 1
    assert int(qrows[0]["bits"]) == mimo.BURST_TBS * custom_tbs_bits


# ---------------------------------------------------------------------------
# GPU -> CPU cross-backend parity replay
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_to_numpy_cross_backend_replay_parity(mimo_runs, tmp_path):
    _base, results = mimo_runs
    run_dir = Path(results["pdsch"]["run_dir"])
    assert results["pdsch"]["report"]["backend"] == "cupy"
    replay_dir = tmp_path / "replay_numpy"
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tools.rf import mimo\n"
        f"out = mimo.replay_mimo_run({str(run_dir)!r}, {str(replay_dir)!r})\n"
        "print(json.dumps(out))\n"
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
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["orig_backend"] == "cupy"
    assert summary["replay_backend"] == "numpy"
    assert summary["compared_tbs"] == 5
    assert summary["all_rx_sha_match"] is True
    assert summary["all_crc_match"] is True
    assert summary["all_error_bits_match"] is True
    assert summary["all_decoded_sha_match"] is True
    assert summary["all_eq_var_posinf_match"] is True
    assert summary["all_eq_var_finite_match"] is True
    assert summary["all_eq_var_nan_match"] is True
    assert summary["max_abs_diff_h_eff"] <= 2.0**-8
    assert summary["max_abs_diff_noise_variances"] < 1e-6
    assert summary["max_abs_diff_eq_var"] < 1e-6
    assert summary["max_abs_diff_data_llr"] <= 1.0
