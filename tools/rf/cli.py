"""Unified command-line interface for offline SISO and 2x2 MIMO RF tools.

All heavy submodules (``siso``, ``mimo``, ``bhsdr_ctypes``) are imported lazily
inside command handlers so ``--help`` never triggers NumPy, CuPy, SciPy, or
``srsran_cupy`` imports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence


def _add_siso_capture_args(parser: argparse.ArgumentParser, mode: str) -> None:
    parser.add_argument("--direction", choices=("pdsch", "pusch"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, help="default: <out-dir>/report")
    parser.add_argument("--rate", type=int, default=245_760_000)
    parser.add_argument("--peak", type=int, default=16_000)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--narrowband-training", action="store_true")
    parser.add_argument("--backoff-db", type=float, default=0.0)
    parser.add_argument("--pool-blocks", type=int)
    parser.add_argument("--prefill-blocks", type=int)
    parser.add_argument("--driver-path", type=Path)
    parser.add_argument("--stub-lib-path", type=Path)
    parser.add_argument("--dsp-backend", choices=("auto", "numpy", "cupy"), default="auto")
    parser.add_argument("--no-decode", action="store_true", help="skip replay/decode report step")
    if mode in ("coax", "ota-ism"):
        parser.add_argument("--library", type=Path, required=True)
        parser.add_argument("--rf-hz", type=int, required=True)
        parser.add_argument("--tx-channel", type=int, required=True)
        parser.add_argument("--rx-channel", type=int, required=True)
        parser.add_argument("--tx-atten-db", type=float, required=True)
        parser.add_argument("--rx-gain-db", type=float, required=True)
        if mode == "coax":
            parser.add_argument("--confirm-coax", action="store_true")
        else:
            parser.add_argument("--confirm-ota-ism", action="store_true")


def _add_mimo_common_capture_args(parser: argparse.ArgumentParser, mode: str) -> None:
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lo-hz", type=int, default=2_450_000_000)
    parser.add_argument("--att-db", type=float, default=25.0)
    parser.add_argument("--gain-db", type=float, default=26.0)
    parser.add_argument("--peak", type=int, default=3072)
    parser.add_argument("--warm", type=int, default=8)
    parser.add_argument("--count", type=int, default=44)
    parser.add_argument("--dsp-backend", choices=("auto", "numpy", "cupy"), default="auto")
    if mode in ("coax", "ota"):
        parser.add_argument("--lib-path", type=Path)
        if mode == "coax":
            parser.add_argument("--confirm-coax-mimo", action="store_true")
        else:
            parser.add_argument("--confirm-ota-mimo", action="store_true")


def _handle_siso(args: argparse.Namespace) -> int:
    from . import siso

    if args.siso_cmd == "replay":
        plan = json.loads((args.folder / "plan.json").read_text(encoding="utf-8"))
        link_mod = siso._load_link()
        link = link_mod.Link(plan["direction"], audit=True)
        report = siso.run_siso_report(
            args.folder,
            plan,
            link,
            args.out_dir,
            shared_coax=args.shared_coax,
            dsp_backend=args.dsp_backend,
            include_scalar_fit=args.include_scalar_fit,
            include_inband_audit=args.include_inband_audit,
        )
        print(json.dumps({"direction": report["direction"], "backend": report["backend"], "crc_pass": report["crc_pass"], "sent": report["sent"]}))
        return 0 if report["failed"] == 0 else 1

    mode = args.siso_cmd
    ns = argparse.Namespace(
        mode=mode,
        direction=args.direction,
        rate=args.rate,
        peak=args.peak,
        count=args.count,
        seed=args.seed,
        narrowband_training=bool(args.narrowband_training or mode in ("coax", "ota-ism")),
        confirm_coax=bool(getattr(args, "confirm_coax", False)),
        confirm_ota_ism=bool(getattr(args, "confirm_ota_ism", False)),
        library=getattr(args, "library", None),
        rf_hz=getattr(args, "rf_hz", None),
        tx_channel=getattr(args, "tx_channel", None),
        rx_channel=getattr(args, "rx_channel", None),
        tx_atten_db=getattr(args, "tx_atten_db", None),
        rx_gain_db=getattr(args, "rx_gain_db", None),
        backoff_db=args.backoff_db,
        pool_blocks=args.pool_blocks,
        prefill_blocks=args.prefill_blocks,
    )
    link_mod = siso._load_link()
    link = link_mod.Link(args.direction, audit=True)
    plan = siso.prepare_siso(args.out_dir, link, ns, dsp_backend=args.dsp_backend)
    siso.capture_siso(
        args.out_dir,
        plan,
        ns,
        driver_path=args.driver_path,
        stub_lib_path=args.stub_lib_path,
    )
    if args.no_decode:
        print(json.dumps({"mode": mode, "direction": args.direction, "out_dir": str(args.out_dir), "captured": True}))
        return 0
    report_dir = args.report_dir if args.report_dir is not None else args.out_dir / "report"
    report = siso.run_siso_report(
        args.out_dir,
        plan,
        link,
        report_dir,
        shared_coax=(mode in ("coax", "ota-ism")),
        dsp_backend=args.dsp_backend,
    )
    print(json.dumps({"mode": mode, "direction": args.direction, "crc_pass": report["crc_pass"], "sent": report["sent"], "failed": report["failed"]}))
    return 0 if report["failed"] == 0 else 1


def _handle_siso_batch(args: argparse.Namespace) -> int:
    from . import siso

    if args.batch_cmd == "run":
        report = siso.run_batch(
            args,
            driver_path=args.driver_path,
            stub_lib_path=args.stub_lib_path,
            require_gpu=(True if args.require_gpu else None),
            dsp_backend=args.dsp_backend,
        )
        print(json.dumps({"status": report["status"], "sent": report["sent"], "failed": report["failed"], "out_dir": str(args.out_dir)}))
        return 0 if report["status"] == "passed" else 1
    if args.batch_cmd == "summary":
        summary = siso.summarize_batch(
            args.batch_root,
            require_cupy_backend=(not args.allow_cpu),
        )
        print(json.dumps({"mode": summary["mode"], "backend": summary["backend"], "overall_sent": summary["overall"]["sent"], "overall_failed": summary["overall"]["failed"]}))
        return 0
    if args.batch_cmd == "stream-sweep":
        summary = siso.run_stream_sweep(
            args.out_dir,
            mode=args.mode,
            direction=args.direction,
            rate=args.rate,
            peak=args.peak,
            count=args.count,
            seed=args.seed,
            library=args.library,
            rf_hz=args.rf_hz,
            tx_channel=args.tx_channel,
            rx_channel=args.rx_channel,
            tx_atten_db=args.tx_atten_db,
            rx_gain_db=args.rx_gain_db,
            confirm_coax=args.confirm_coax,
            driver_path=args.driver_path,
            stub_lib_path=args.stub_lib_path,
            dsp_backend=args.dsp_backend,
        )
        print(json.dumps({"mode": summary["mode"], "points": len(summary["points"]), "out_dir": str(args.out_dir)}))
        return 0
    raise AssertionError(args.batch_cmd)


def _handle_siso_summarize(args: argparse.Namespace) -> int:
    from . import siso

    summary = siso.summarize_paired_backends(args.root)
    print(json.dumps({"mode": summary["mode"], "verified_identical_iq": summary["verified_identical_iq"], "readme_path": summary["readme_path"]}))
    return 0


def _handle_mimo_probe(args: argparse.Namespace) -> int:
    from . import mimo

    mode = args.probe_cmd
    kwargs: dict[str, Any] = {
        "direction": args.direction,
        "lo_hz": args.lo_hz,
        "att_db": args.att_db,
        "gain_db": args.gain_db,
        "peak": args.peak,
        "warm": args.warm,
        "count": args.count,
        "keep_raw": args.keep_raw,
        "backend": args.dsp_backend,
    }
    if mode == "sim":
        kwargs.update(
            {
                "sim_dt": args.sim_dt,
                "sim_startup_gap": args.sim_startup_gap,
                "sim_snr_db": args.sim_snr_db,
                "sim_phase_deg": args.sim_phase_deg,
                "sim_cfo_hz": args.sim_cfo_hz,
                "sim_crosstalk": args.sim_crosstalk,
                "sim_delay_ch1_rf": args.sim_delay_ch1_rf,
                "sim_seed": args.sim_seed,
            }
        )
    else:
        kwargs["lib_path"] = args.lib_path
        if mode == "coax":
            kwargs["confirm_coax_mimo"] = args.confirm_coax_mimo
        else:
            kwargs["confirm_ota_mimo"] = args.confirm_ota_mimo

    summary = mimo.run_mimo_probe(mode, args.out_dir, **kwargs)
    ok = bool(summary.get("synced") and summary.get("port_order_ok"))
    print(
        json.dumps(
            {
                "mode": mode,
                "direction": args.direction,
                "synced": summary.get("synced"),
                "port_order_ok": summary.get("port_order_ok"),
                "captured_subframes": summary.get("captured_subframes", 0),
                "tdm_delta_tau_ns_mean": summary.get("tdm_delta_tau_ns_mean"),
            }
        )
    )
    return 0 if ok else 1


def _handle_mimo_run(args: argparse.Namespace) -> int:
    from . import mimo

    cmd = args.mimo_cmd
    if cmd == "replay":
        out = mimo.replay_mimo_run(
            args.run_dir,
            args.out_dir,
            expected_revision=args.expected_revision,
        )
        print(json.dumps(out, indent=2, allow_nan=False))
        ok = bool(
            out["compared_tbs"] > 0
            and out["all_rx_sha_match"]
            and out["all_crc_match"]
            and out["all_error_bits_match"]
            and out["all_decoded_sha_match"]
            and out["all_eq_var_masks_match"]
        )
        return 0 if ok else 1

    if cmd == "summarize":
        out = mimo.summarize_mimo_batch(
            args.batch_root,
            probe_dir=args.probe_dir,
            replay_dir=args.replay_dir,
        )
        print(json.dumps({"revision": out["revision"], "mode": out["mode"], "backend": out["backend"], "configs": list(out["stage2_decoding"].keys())}))
        return 0

    names = list(mimo.MIMO_CONFIGS.keys()) if args.config == "all" else [args.config]
    all_ok = True
    results: list[dict[str, Any]] = []
    for name in names:
        eff_seed = mimo.MIMO_CONFIGS[name]["default_seed"] if args.seed is None else args.seed
        dest = (args.out_dir / f"{name}-{eff_seed}") if len(names) > 1 else args.out_dir
        kwargs: dict[str, Any] = {
            "seed": eff_seed,
            "lo_hz": args.lo_hz,
            "att_db": args.att_db,
            "gain_db": args.gain_db,
            "peak": args.peak,
            "backoff": args.backoff,
            "warm": args.warm,
            "count": args.count,
            "keep_raw": not args.no_keep_raw,
            "expected_revision": args.expected_revision,
            "backend": args.dsp_backend,
        }
        if cmd == "sim":
            kwargs.update(
                {
                    "sim_dt": args.sim_dt,
                    "sim_startup_gap": args.sim_startup_gap,
                    "sim_shift": args.sim_shift,
                    "sim_snr_db": args.sim_snr_db,
                }
            )
        else:
            kwargs["lib_path"] = args.lib_path
            if cmd == "coax":
                kwargs["confirm_coax_mimo"] = args.confirm_coax_mimo
            else:
                kwargs["confirm_ota_mimo"] = args.confirm_ota_mimo

        res = mimo.run_mimo_config(cmd, name, dest, **kwargs)
        rep = res["report"]
        all_ok = all_ok and (rep["status"] == "passed")
        results.append(
            {
                "config_name": name,
                "status": rep["status"],
                "passed": rep["passed"],
                "planned": rep["planned"],
                "run_dir": rep["run_dir"],
            }
        )
    print(json.dumps({"mode": cmd, "runs": results}))
    return 0 if all_ok else 1


def _handle_mimo_ota_sweep(args: argparse.Namespace) -> int:
    from . import mimo

    if args.sweep_cmd == "formal":
        out = mimo.run_ota_matrix(
            args.matrix,
            args.out_dir,
            lib_path=args.lib_path,
            confirm_ota_mimo=args.confirm_ota_mimo,
            mode=args.mode,
            min_free_gb=args.min_free_gb,
            max_invalid=args.max_invalid,
            expected_revision=args.expected_revision,
            backend=args.dsp_backend,
        )
        print(json.dumps(out, allow_nan=False))
        return 0 if out["stopped_reason"] is None else 3

    if args.sweep_cmd == "evaluate":
        out = mimo.evaluate_ota_matrix(
            args.root,
            verify_board_files=args.verify_board_files,
            bootstrap_samples=args.bootstrap_samples,
            expected_revision=args.expected_revision,
        )
        print(
            json.dumps(
                {
                    "records_count": out["records_count"],
                    "invalid_count": out["invalid_count"],
                    "unique_payloads": out["unique_payloads"],
                    "total_passed": out["total_passed"],
                }
            )
        )
        return 0
    raise AssertionError(args.sweep_cmd)


def _handle_passive_scan(args: argparse.Namespace) -> int:
    from . import bhsdr_ctypes

    mode = args.scan_cmd
    profile = bhsdr_ctypes.COAX_2X2_PROFILE if mode == "coax" else bhsdr_ctypes.OTA_2X2_PROFILE
    confirm = args.confirm_coax_mimo if mode == "coax" else args.confirm_ota_mimo
    clip_hz = (float(args.clip_hz[0]), float(args.clip_hz[1])) if args.clip_hz is not None else None
    _samples, report = bhsdr_ctypes.passive_scan_2x2(
        profile=profile,
        lib_path=args.lib_path,
        lo_hz=args.lo_hz,
        gain_db=args.gain_db,
        out_dir=args.out_dir,
        confirm=confirm,
        warm=args.warm,
        count=args.count,
        fft_size=args.fft_size,
        keep_raw=args.keep_raw,
        phase_sync=(not args.no_phase_sync),
        clip_hz=clip_hz,
    )
    print(json.dumps({"mode": mode, "aligned_valid": report["aligned_valid"], "psd": report["psd"]}))
    return 0 if report["aligned_valid"] else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the unified ``tools.rf`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.rf",
        description="Unified offline SISO and 2x2 MIMO RF capture, replay, and audit CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # siso
    p_siso = sub.add_parser("siso", help="Single-burst offline SISO capture or replay")
    s_siso = p_siso.add_subparsers(dest="siso_cmd", required=True)
    for mode in ("stub", "coax", "ota-ism"):
        pm = s_siso.add_parser(mode, help=f"Prepare, capture, and decode a SISO {mode} burst")
        _add_siso_capture_args(pm, mode)
    p_srep = s_siso.add_parser("replay", help="Replay a captured SISO folder")
    p_srep.add_argument("--folder", type=Path, required=True)
    p_srep.add_argument("--out-dir", type=Path, required=True)
    p_srep.add_argument("--shared-coax", action="store_true")
    p_srep.add_argument("--dsp-backend", choices=("auto", "numpy", "cupy"), default="auto")
    p_srep.add_argument("--include-scalar-fit", action="store_true")
    p_srep.add_argument("--include-inband-audit", action="store_true")
    p_siso.set_defaults(handler=_handle_siso)

    # siso-batch
    p_sb = sub.add_parser("siso-batch", help="Multi-burst SISO batches and stream sweeps")
    s_sb = p_sb.add_subparsers(dest="batch_cmd", required=True)
    p_sbr = s_sb.add_parser("run", help="Run a multi-burst SISO batch")
    p_sbr.add_argument("--mode", choices=("stub", "coax"), required=True)
    p_sbr.add_argument("--direction", choices=("pdsch", "pusch"), required=True)
    p_sbr.add_argument("--out-dir", type=Path, required=True)
    p_sbr.add_argument("--rate", type=int, default=245_760_000)
    p_sbr.add_argument("--peak", type=int, default=16_000)
    p_sbr.add_argument("--burst-size", type=int, default=8)
    p_sbr.add_argument("--bursts", type=int, default=4)
    p_sbr.add_argument("--seed", type=int, default=10_000)
    p_sbr.add_argument("--keep-raw", choices=("all", "edges_and_errors", "none"), default="edges_and_errors")
    p_sbr.add_argument("--narrowband-training", action="store_true")
    p_sbr.add_argument("--pool-blocks", type=int)
    p_sbr.add_argument("--prefill-blocks", type=int)
    p_sbr.add_argument("--library", type=Path)
    p_sbr.add_argument("--rf-hz", type=int)
    p_sbr.add_argument("--tx-channel", type=int)
    p_sbr.add_argument("--rx-channel", type=int)
    p_sbr.add_argument("--tx-atten-db", type=float)
    p_sbr.add_argument("--rx-gain-db", type=float)
    p_sbr.add_argument("--confirm-coax", action="store_true")
    p_sbr.add_argument("--driver-path", type=Path)
    p_sbr.add_argument("--stub-lib-path", type=Path)
    p_sbr.add_argument("--require-gpu", action="store_true")
    p_sbr.add_argument("--dsp-backend", choices=("auto", "numpy", "cupy"), default="auto")

    p_sbs = s_sb.add_parser("summary", help="Summarize 4-group SISO batch (ch0/ch1 x pdsch/pusch)")
    p_sbs.add_argument("--batch-root", type=Path, required=True)
    p_sbs.add_argument("--allow-cpu", action="store_true")

    p_swp = s_sb.add_parser("stream-sweep", help="Sweep pool/prefill stream settings")
    p_swp.add_argument("--out-dir", type=Path, required=True)
    p_swp.add_argument("--mode", choices=("stub", "coax"), default="coax")
    p_swp.add_argument("--direction", choices=("pdsch", "pusch"), default="pdsch")
    p_swp.add_argument("--rate", type=int, default=245_760_000)
    p_swp.add_argument("--peak", type=int, default=16_000)
    p_swp.add_argument("--count", type=int, default=4)
    p_swp.add_argument("--seed", type=int, default=9000)
    p_swp.add_argument("--library", type=Path)
    p_swp.add_argument("--rf-hz", type=int)
    p_swp.add_argument("--tx-channel", type=int)
    p_swp.add_argument("--rx-channel", type=int)
    p_swp.add_argument("--tx-atten-db", type=float)
    p_swp.add_argument("--rx-gain-db", type=float)
    p_swp.add_argument("--confirm-coax", action="store_true")
    p_swp.add_argument("--driver-path", type=Path)
    p_swp.add_argument("--stub-lib-path", type=Path)
    p_swp.add_argument("--dsp-backend", choices=("auto", "numpy", "cupy"), default="auto")
    p_sb.set_defaults(handler=_handle_siso_batch)

    # siso-summarize
    p_ss = sub.add_parser("siso-summarize", help="Cross-check paired NumPy/CuPy SISO replays")
    p_ss.add_argument("--root", type=Path, required=True)
    p_ss.set_defaults(handler=_handle_siso_summarize)

    # mimo-probe
    p_mp = sub.add_parser("mimo-probe", help="Stage 1 dual-channel 2x2 MIMO probe")
    s_mp = p_mp.add_subparsers(dest="probe_cmd", required=True)
    for mode in ("sim", "coax", "ota"):
        pm = s_mp.add_parser(mode, help=f"Run Stage 1 probe in {mode} mode")
        pm.add_argument("--direction", choices=("pdsch", "pusch"), default="pdsch")
        pm.add_argument("--keep-raw", action="store_true")
        _add_mimo_common_capture_args(pm, mode)
        if mode == "sim":
            pm.add_argument("--sim-dt", type=int, default=142)
            pm.add_argument("--sim-startup-gap", type=int, default=0)
            pm.add_argument("--sim-snr-db", type=float)
            pm.add_argument("--sim-phase-deg", type=float, default=25.0)
            pm.add_argument("--sim-cfo-hz", type=float, default=0.0)
            pm.add_argument("--sim-crosstalk", type=float, default=0.03)
            pm.add_argument("--sim-delay-ch1-rf", type=float, default=2.35)
            pm.add_argument("--sim-seed", type=int, default=9001)
    p_mp.set_defaults(handler=_handle_mimo_probe)

    # mimo-run
    p_mr = sub.add_parser("mimo-run", help="Stage 2 dual-layer 2x2 MIMO capture, replay, or summary")
    s_mr = p_mr.add_subparsers(dest="mimo_cmd", required=True)
    for mode in ("sim", "coax", "ota"):
        pm = s_mr.add_parser(mode, help=f"Run Stage 2 MIMO burst(s) in {mode} mode")
        pm.add_argument("--config", choices=("pdsch", "pusch_tpmi0", "pusch_tpmi1", "all"), default="all")
        pm.add_argument("--seed", type=int)
        pm.add_argument("--backoff", type=float, default=0.0)
        pm.add_argument("--no-keep-raw", action="store_true")
        pm.add_argument("--expected-revision", type=str)
        _add_mimo_common_capture_args(pm, mode)
        if mode == "sim":
            pm.add_argument("--sim-dt", type=int, default=142)
            pm.add_argument("--sim-startup-gap", type=int, default=0)
            pm.add_argument("--sim-shift", type=int, default=-1_562_730)
            pm.add_argument("--sim-snr-db", type=float)
    p_mrep = s_mr.add_parser("replay", help="Verify rx.npy SHA-256 and replay under active backend")
    p_mrep.add_argument("--run-dir", type=Path, required=True)
    p_mrep.add_argument("--out-dir", type=Path, required=True)
    p_mrep.add_argument("--expected-revision", type=str)
    p_msum = s_mr.add_parser("summarize", help="Generate summary.json and README.md for MIMO batch")
    p_msum.add_argument("--batch-root", type=Path, required=True)
    p_msum.add_argument("--probe-dir", type=Path)
    p_msum.add_argument("--replay-dir", type=Path)
    p_mr.set_defaults(handler=_handle_mimo_run)

    # mimo-ota-sweep
    p_os = sub.add_parser("mimo-ota-sweep", help="2x2 OTA matrix backoff sweep and evaluator")
    s_os = p_os.add_subparsers(dest="sweep_cmd", required=True)
    p_osf = s_os.add_parser("formal", help="Run randomized round-based matrix sweep")
    p_osf.add_argument("--matrix", type=Path, required=True)
    p_osf.add_argument("--out-dir", type=Path, required=True)
    p_osf.add_argument("--mode", choices=("ota", "sim"), default="ota")
    p_osf.add_argument("--lib-path", type=Path)
    p_osf.add_argument("--confirm-ota-mimo", action="store_true")
    p_osf.add_argument("--min-free-gb", type=float, default=12.0)
    p_osf.add_argument("--max-invalid", type=int, default=3)
    p_osf.add_argument("--expected-revision", type=str)
    p_osf.add_argument("--dsp-backend", choices=("auto", "numpy", "cupy"), default="auto")
    p_ose = s_os.add_parser("evaluate", help="Validate sweep artifacts and emit quality/invalid CSVs")
    p_ose.add_argument("--root", type=Path, required=True)
    p_ose.add_argument("--verify-board-files", action="store_true")
    p_ose.add_argument("--bootstrap-samples", type=int, default=10_000)
    p_ose.add_argument("--expected-revision", type=str)
    p_os.set_defaults(handler=_handle_mimo_ota_sweep)

    # passive-scan
    p_ps = sub.add_parser("passive-scan", help="RX-only quiet-TX dual-channel PSD scan")
    s_ps = p_ps.add_subparsers(dest="scan_cmd", required=True)
    for mode in ("coax", "ota"):
        pm = s_ps.add_parser(mode, help=f"Run passive PSD scan in {mode} mode")
        pm.add_argument("--out-dir", type=Path, required=True)
        pm.add_argument("--lo-hz", type=int, default=2_450_000_000)
        pm.add_argument("--gain-db", type=float, default=26.0)
        pm.add_argument("--warm", type=int, default=8)
        pm.add_argument("--count", type=int, default=44)
        pm.add_argument("--fft-size", type=int, default=4096)
        pm.add_argument("--keep-raw", action="store_true")
        pm.add_argument("--no-phase-sync", action="store_true")
        pm.add_argument("--clip-hz", type=float, nargs=2, metavar=("MIN_HZ", "MAX_HZ"))
        pm.add_argument("--lib-path", type=Path)
        if mode == "coax":
            pm.add_argument("--confirm-coax-mimo", action="store_true")
        else:
            pm.add_argument("--confirm-ota-mimo", action="store_true")
    p_ps.set_defaults(handler=_handle_passive_scan)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected subcommand handler."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))
