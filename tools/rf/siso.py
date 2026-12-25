"""Offline SISO capture, replay, batch audit, stream sweep, and backend summary.

Consolidates single-burst capture/replay, coax stream buffer sweeps (RFC-0008 §4.1),
OTA backoff / scalar-fit / in-band FFT audits, multi-burst GPU-only batch auditing
(RFC-0008 §2.4, §4.2, §4.3), and paired NumPy/CuPy verification.

Zero SciPy dependency and zero top-level CuPy / ``srsran_cupy.common.backend`` /
``bench/channel_processors/link.py`` imports so importing this module never eagerly
initializes a CUDA context.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Iterator, Sequence

import numpy as np

from . import continuity, dsp, framing

WILSON_Z = 1.959963984540054
GROUPS = (
    ("ch0", "pdsch"),
    ("ch0", "pusch"),
    ("ch1", "pdsch"),
    ("ch1", "pusch"),
)
STREAM_SWEEP_1 = [(16, p) for p in (16, 24, 32, 48, 64)]
STREAM_SWEEP_2 = [(pf, 64) for pf in (4, 8, 16, 32)]
DEFAULT_BLOCK_SIZE_BYTES = continuity.BLOCK_SIZE
DEFAULT_MAX_STREAM_BUFFER_BYTES = 64 * 1024 * 1024
ISM_LOW_HZ = 2_400_000_000
ISM_HIGH_HZ = 2_483_500_000
FS_BY_DIRECTION = {
    "pdsch": 7_680_000,
    "pusch": 61_440_000,
}

__all__ = [
    "DEFAULT_BLOCK_SIZE_BYTES",
    "DEFAULT_MAX_STREAM_BUFFER_BYTES",
    "FS_BY_DIRECTION",
    "GROUPS",
    "ISM_HIGH_HZ",
    "ISM_LOW_HZ",
    "STREAM_SWEEP_1",
    "STREAM_SWEEP_2",
    "WILSON_Z",
    "apply_raw_cleanup",
    "aggregate_rows",
    "capture_siso",
    "decode_burst",
    "decode_siso",
    "default_driver_paths",
    "file_sha256",
    "prepare_siso",
    "read_siso_iq",
    "repo_root",
    "require_cupy",
    "run_batch",
    "run_siso_report",
    "run_stream_sweep",
    "source_revision",
    "summarize_batch",
    "summarize_paired_backends",
    "validate_batch_args",
    "validate_driver_outputs",
    "validate_siso_capture_args",
    "validate_stream_config",
    "wilson_95_ci",
    "write_json",
]


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def repo_root() -> Path:
    """Return repository root, overridable via ``SRSRAN_SOURCE``."""
    override = os.environ.get("SRSRAN_SOURCE")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def source_revision(root: Path | None = None, *, strict: bool = False) -> str:
    """Return ``git rev-parse HEAD`` for ``root`` (or ``"unknown"`` when non-strict)."""
    target = repo_root() if root is None else Path(root).resolve()
    git_marker = target / ".git"
    if not git_marker.exists():
        if strict:
            raise FileNotFoundError(f"not a git checkout: {target}")
        return "unknown"
    try:
        return subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        if strict:
            raise
        return "unknown"


def default_driver_paths(root: Path | None = None) -> tuple[Path, Path]:
    """Return ``(rfai_loopback, libstub_bhsdr.so)`` paths relative to ``root``."""
    target = repo_root() if root is None else Path(root).resolve()
    base = target / "build" / "rf_c_loopback"
    return base / "rfai_loopback", base / "libstub_bhsdr.so"


def _load_link(root: Path | None = None) -> Any:
    """Lazily load ``bench/channel_processors/link.py`` without top-level GPU init."""
    target = repo_root() if root is None else Path(root).resolve()
    link_dir = target / "bench" / "channel_processors"
    link_dir_str = str(link_dir)
    if link_dir_str not in sys.path:
        sys.path.insert(0, link_dir_str)
    import link  # type: ignore[import-not-found]

    return link


def _backend_name(link_mod: Any) -> str:
    return "cupy" if bool(getattr(link_mod, "GPU", False)) else "numpy"


def write_json(path: Path | str, data: Any, *, overwrite: bool = False) -> None:
    """Write JSON with ``allow_nan=False`` (atomic replace when ``overwrite=True``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, target)
    else:
        with target.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")


def _read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson_95_ci(failures: int, total: int) -> list[float] | None:
    """Compute 95% Wilson score interval matching ``tools/link_metrics.py``."""
    if total < 0 or failures < 0 or failures > total:
        raise ValueError(f"invalid Wilson CI counts: failures={failures}, total={total}")
    if total == 0:
        return None
    z = WILSON_Z
    z2 = z * z
    p = failures / total
    center = failures + z2 / 2.0
    radius = z * math.sqrt(failures * (1.0 - p) + z2 / 4.0)
    denom = total + z2
    return [max(0.0, (center - radius) / denom), min(1.0, (center + radius) / denom)]


def validate_stream_config(
    pool_blocks: int,
    prefill_blocks: int,
    *,
    block_size_bytes: int = DEFAULT_BLOCK_SIZE_BYTES,
    max_buffer_bytes: int = DEFAULT_MAX_STREAM_BUFFER_BYTES,
) -> dict[str, int]:
    """Validate RFC-0008 §4.1 pool/prefill block counts and total buffer budget."""
    if not _is_strict_int(pool_blocks) or not (2 <= pool_blocks <= 64):
        raise ValueError(f"pool_blocks must be an int in [2, 64], got {pool_blocks!r}")
    if not _is_strict_int(prefill_blocks) or not (1 <= prefill_blocks <= pool_blocks):
        raise ValueError(
            f"prefill_blocks must be an int in [1, pool_blocks={pool_blocks}], got {prefill_blocks!r}"
        )
    if not _is_strict_int(block_size_bytes) or block_size_bytes <= 0:
        raise ValueError(f"block_size_bytes must be a positive int, got {block_size_bytes!r}")
    if not _is_strict_int(max_buffer_bytes) or max_buffer_bytes <= 0:
        raise ValueError(f"max_buffer_bytes must be a positive int, got {max_buffer_bytes!r}")
    total_buffer_bytes = pool_blocks * block_size_bytes
    if total_buffer_bytes > max_buffer_bytes:
        raise ValueError(
            f"stream buffer {total_buffer_bytes} bytes exceeds limit {max_buffer_bytes} bytes "
            f"(pool_blocks={pool_blocks}, block_size_bytes={block_size_bytes})"
        )
    return {
        "pool_blocks": pool_blocks,
        "prefill_blocks": prefill_blocks,
        "block_size_bytes": block_size_bytes,
        "total_buffer_bytes": total_buffer_bytes,
        "max_buffer_bytes": max_buffer_bytes,
    }


def validate_siso_capture_args(
    mode: str,
    *,
    direction: str,
    rate: int,
    count: int,
    peak: int,
    tx_channel: int | None = None,
    rx_channel: int | None = None,
    rf_hz: int | None = None,
    tx_atten_db: float | None = None,
    rx_gain_db: float | None = None,
    library: Path | str | None = None,
    confirm_coax: bool = False,
    confirm_ota_ism: bool = False,
    narrowband_training: bool = False,
    backoff_db: float = 0.0,
    pool_blocks: int | None = None,
    prefill_blocks: int | None = None,
) -> dict[str, Any]:
    """Validate all SISO capture guardrails before creating files or invoking driver."""
    if mode not in ("stub", "coax", "ota-ism"):
        raise ValueError(f"unsupported mode: {mode!r}")
    if direction not in FS_BY_DIRECTION:
        raise ValueError(f"unsupported direction: {direction!r}")
    if not _is_strict_int(rate) or rate <= 0:
        raise ValueError(f"rate must be a positive int, got {rate!r}")
    fs = FS_BY_DIRECTION[direction]
    if rate % fs != 0 or not (1 <= rate // fs <= 64) or rate % (2000 * 2048) != 0:
        raise ValueError(
            f"rate={rate} invalid for fs={fs}: require integer interpolation (1..64) "
            "and DMA-aligned half-ms blocks"
        )
    if not _is_strict_int(count) or not (1 <= count <= 32):
        raise ValueError(f"count must be an int in [1, 32], got {count!r}")
    if not _is_strict_int(peak) or not (1 <= peak <= 32767):
        raise ValueError(f"peak must be an int in [1, 32767], got {peak!r}")

    if isinstance(backoff_db, bool):
        raise ValueError(f"backoff_db must be numeric, got {backoff_db!r}")
    backoff_f = float(backoff_db)
    if not math.isfinite(backoff_f) or not (0.0 <= backoff_f <= 60.0):
        raise ValueError(f"backoff_db must be in [0, 60], got {backoff_db!r}")
    if backoff_f != 0.0 and mode != "ota-ism":
        raise ValueError(f"non-zero backoff_db is restricted to ota-ism mode, got mode={mode!r}")

    block_size_bytes = continuity.HEADER_BYTES + 4 * (rate // 2000)
    stream_cfg: dict[str, int] | None = None
    if pool_blocks is not None or prefill_blocks is not None:
        eff_pool = pool_blocks if pool_blocks is not None else (2 if mode == "stub" else 32)
        eff_prefill = prefill_blocks if prefill_blocks is not None else (2 if mode == "stub" else 16)
        stream_cfg = validate_stream_config(
            eff_pool,
            eff_prefill,
            block_size_bytes=block_size_bytes,
            max_buffer_bytes=DEFAULT_MAX_STREAM_BUFFER_BYTES,
        )

    tx_bandwidth_hz: int | None = None
    if mode == "stub":
        if confirm_coax or confirm_ota_ism:
            raise ValueError("confirm flags are invalid in stub mode")
        hw_vals = {
            "library": library,
            "rf_hz": rf_hz,
            "tx_channel": tx_channel,
            "rx_channel": rx_channel,
            "tx_atten_db": tx_atten_db,
            "rx_gain_db": rx_gain_db,
        }
        present = [k for k, v in hw_vals.items() if v is not None]
        if present:
            raise ValueError(f"hardware settings are invalid in stub mode: {present}")
    elif mode == "coax":
        if confirm_coax is not True or confirm_ota_ism:
            raise ValueError("coax mode requires exclusive confirm_coax=True")
        if any(
            v is None
            for v in (library, rf_hz, tx_channel, rx_channel, tx_atten_db, rx_gain_db)
        ):
            raise ValueError(
                "coax mode requires library, rf_hz, tx_channel, rx_channel, "
                "tx_atten_db, and rx_gain_db"
            )
        if not Path(library).is_file():
            raise ValueError(f"library does not exist: {library}")
        if not _is_strict_int(rf_hz) or rf_hz <= 0:
            raise ValueError(f"rf_hz must be a positive int, got {rf_hz!r}")
        if (
            not _is_strict_int(tx_channel)
            or not _is_strict_int(rx_channel)
            or tx_channel not in (0, 1)
            or rx_channel not in (0, 1)
        ):
            raise ValueError("coax requires tx_channel and rx_channel in {0, 1}")
        if isinstance(tx_atten_db, bool) or float(tx_atten_db) != 25.0:
            raise ValueError(f"coax requires tx_atten_db == 25.0, got {tx_atten_db!r}")
        if (
            isinstance(rx_gain_db, bool)
            or not math.isfinite(float(rx_gain_db))
            or not (0.0 <= float(rx_gain_db) <= 27.0)
        ):
            raise ValueError(f"coax requires rx_gain_db in [0, 27], got {rx_gain_db!r}")
    else:
        # ota-ism
        if confirm_ota_ism is not True or confirm_coax:
            raise ValueError("OTA requires exclusive confirm_ota_ism=True")
        if any(
            v is None
            for v in (library, rf_hz, tx_channel, rx_channel, tx_atten_db, rx_gain_db)
        ):
            raise ValueError(
                "ota-ism mode requires library, rf_hz, tx_channel, rx_channel, "
                "tx_atten_db, and rx_gain_db"
            )
        if not Path(library).is_file():
            raise ValueError(f"library does not exist: {library}")
        if not _is_strict_int(rf_hz) or rf_hz <= 0:
            raise ValueError(f"rf_hz must be a positive int, got {rf_hz!r}")
        if (
            not _is_strict_int(tx_channel)
            or not _is_strict_int(rx_channel)
            or (tx_channel, rx_channel) not in ((2, 3), (3, 2))
        ):
            raise ValueError("OTA requires opposite antenna ports (2, 3) or (3, 2)")
        if (
            isinstance(tx_atten_db, bool)
            or not math.isfinite(float(tx_atten_db))
            or not (10.0 <= float(tx_atten_db) <= 25.0)
        ):
            raise ValueError(f"OTA requires tx_atten_db in [10, 25], got {tx_atten_db!r}")
        if (
            isinstance(rx_gain_db, bool)
            or not math.isfinite(float(rx_gain_db))
            or not (0.0 <= float(rx_gain_db) <= 27.0)
        ):
            raise ValueError(f"OTA requires rx_gain_db in [0, 27], got {rx_gain_db!r}")
        if direction == "pdsch":
            tx_bandwidth_hz = 10_000_000
        elif narrowband_training:
            tx_bandwidth_hz = 61_440_000
        else:
            tx_bandwidth_hz = 76_000_000
        if not (ISM_LOW_HZ + tx_bandwidth_hz // 2 <= rf_hz <= ISM_HIGH_HZ - tx_bandwidth_hz // 2):
            raise ValueError(
                f"OTA waveform outside 2.4 GHz ISM band: rf_hz={rf_hz}, bw={tx_bandwidth_hz}"
            )

    return {
        "mode": mode,
        "direction": direction,
        "fs": fs,
        "rate": rate,
        "step": rate // fs,
        "count": count,
        "peak": peak,
        "narrowband_training": bool(narrowband_training),
        "backoff_db": backoff_f,
        "tx_bandwidth_hz": tx_bandwidth_hz,
        "block_size_bytes": block_size_bytes,
        "pool_blocks": stream_cfg["pool_blocks"] if stream_cfg else pool_blocks,
        "prefill_blocks": stream_cfg["prefill_blocks"] if stream_cfg else prefill_blocks,
    }


def _validate_from_namespace(args: Any, *, direction: str | None = None, narrowband_override: bool | None = None) -> dict[str, Any]:
    eff_direction = getattr(args, "direction") if direction is None else direction
    eff_nb = (
        bool(getattr(args, "narrowband_training", False))
        if narrowband_override is None
        else bool(narrowband_override)
    )
    return validate_siso_capture_args(
        getattr(args, "mode"),
        direction=eff_direction,
        rate=getattr(args, "rate"),
        count=getattr(args, "count"),
        peak=getattr(args, "peak"),
        tx_channel=getattr(args, "tx_channel", None),
        rx_channel=getattr(args, "rx_channel", None),
        rf_hz=getattr(args, "rf_hz", None),
        tx_atten_db=getattr(args, "tx_atten_db", None),
        rx_gain_db=getattr(args, "rx_gain_db", None),
        library=getattr(args, "library", None),
        confirm_coax=bool(getattr(args, "confirm_coax", False)),
        confirm_ota_ism=bool(getattr(args, "confirm_ota_ism", False)),
        narrowband_training=eff_nb,
        backoff_db=float(getattr(args, "backoff_db", 0.0)),
        pool_blocks=getattr(args, "pool_blocks", None),
        prefill_blocks=getattr(args, "prefill_blocks", None),
    )


def prepare_siso(
    folder: Path | str,
    link: Any,
    args: Any,
    *,
    dsp_backend: str = "auto",
) -> dict[str, Any]:
    """Generate CI16 TX waveform, per-TB reference archives, and ``plan.json``."""
    out_dir = Path(folder)
    ota = args.mode == "ota-ism"
    narrowband = ota or args.mode == "coax" or bool(getattr(args, "narrowband_training", False))
    _validate_from_namespace(args, narrowband_override=narrowband)

    fs = int(link.fs)
    rate = int(args.rate)
    if fs != FS_BY_DIRECTION[args.direction]:
        raise ValueError(f"link.fs={fs} mismatches direction {args.direction!r}")

    link_mod = _load_link()
    n = fs // 1000
    backoff_db = float(getattr(args, "backoff_db", 0.0))
    amplitude = float((10 if fs == 7_680_000 else 28) if narrowband else 4)
    if ota and backoff_db > 0.0:
        amplitude *= 10.0 ** (backoff_db / 20.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    refs: list[dict[str, Any]] = []
    with (out_dir / "tx.ci16").open("xb") as stream:
        for i in range(args.count):
            tb = np.random.default_rng(args.seed + i).integers(
                256,
                size=link.cfg["tbs_bits"] // 8,
                dtype=np.uint8,
            )
            tx, samples = link.transmit(link_mod.xp.asarray(tb))
            iq = link_mod.to_host(samples)[0]
            if iq.shape != (n,) or not np.isfinite(iq).all():
                raise ValueError(f"invalid TX slot {i}: shape={iq.shape}")
            frame = np.zeros(2 * n, np.complex64)
            pre = framing.marker(i, fs, narrowband)
            frame[n // 2 : n // 2 + len(pre)] = pre * amplitude
            frame[n:] = iq
            rf = dsp.resample_poly(frame, rate // fs, 1, backend=dsp_backend)
            components = np.column_stack((rf.real, rf.imag))
            max_abs = float(np.max(np.abs(components)))
            if not math.isfinite(max_abs) or max_abs <= 0.0:
                raise ValueError(f"invalid RF peak {max_abs} for slot {i}")
            scale = args.peak / max_abs
            np.rint(components * scale).astype("<i2").tofile(stream)
            ref_path = out_dir / f"ref-{i}.npz"
            np.savez(
                ref_path,
                tb=tb,
                iq=iq,
                **{k: link_mod.to_host(tx.stages[k]) for k in ("qam", "data_k", "rate_matched_bits")},
            )
            refs.append(
                {
                    "payload": link_mod.sha(tb),
                    "scale": scale,
                    "file": file_sha256(ref_path),
                }
            )

    plan: dict[str, Any] = {
        "ota_training": ota,
        "narrowband_training": narrowband,
        "training_amplitude": amplitude,
        "backoff_db": backoff_db,
        "direction": args.direction,
        "cfg": json.loads(json.dumps(link.cfg)),
        "seed": int(args.seed),
        "tb_bits": int(link.cfg["tbs_bits"]),
        "count": int(args.count),
        "tx_backend": _backend_name(link_mod),
        "fs": fs,
        "rate": rate,
        "peak": int(args.peak),
        "refs": refs,
        "tx": file_sha256(out_dir / "tx.ci16"),
        "revision": source_revision(),
        "adapter": file_sha256(Path(__file__).resolve()),
        "resample_metadata": dsp.resample_poly_metadata(rate // fs, backend=dsp_backend),
    }
    write_json(out_dir / "plan.json", plan)
    return plan


def capture_siso(
    folder: Path | str,
    plan: dict[str, Any],
    args: Any,
    *,
    driver_path: Path | str | None = None,
    stub_lib_path: Path | str | None = None,
    enable_block_log: bool = False,
) -> dict[str, Any]:
    """Invoke the C loopback collector for one SISO burst and record hashes."""
    out_dir = Path(folder)
    nb_plan = bool(plan.get("narrowband_training", plan.get("ota_training", False)))
    validated = _validate_from_namespace(
        args,
        direction=plan["direction"],
        narrowband_override=nb_plan,
    )

    stub = args.mode == "stub"
    ota = args.mode == "ota-ism"
    default_exe, default_stub = default_driver_paths()
    exe = default_exe if driver_path is None else Path(driver_path).resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"loopback driver not found: {exe}")

    if stub:
        lib = default_stub if stub_lib_path is None else Path(stub_lib_path).resolve()
        settings: dict[str, Any] = {
            "rf_hz": 1_000_000_000,
            "rx_gain_db": 0,
            "tx_atten_db": 50,
            "tx_channel": 0,
            "rx_channel": 0,
        }
    else:
        lib = Path(args.library).resolve()
        settings = {
            "rf_hz": int(args.rf_hz),
            "rx_gain_db": float(args.rx_gain_db),
            "tx_atten_db": float(args.tx_atten_db),
            "tx_channel": int(args.tx_channel),
            "rx_channel": int(args.rx_channel),
        }
        if ota:
            settings["tx_bandwidth_hz"] = int(validated["tx_bandwidth_hz"])
    if not lib.is_file():
        raise FileNotFoundError(f"driver library not found: {lib}")

    req_pool = getattr(args, "pool_blocks", None)
    req_prefill = getattr(args, "prefill_blocks", None)
    pool_used: int | None
    if stub:
        prefill_used = 2 if req_prefill is None else int(req_prefill)
        pool_used = int(req_pool) if req_pool is not None else None
    else:
        pool_used = 32 if req_pool is None else int(req_pool)
        prefill_used = 16 if req_prefill is None else int(req_prefill)

    cmd: list[str] = [
        str(exe),
        "--stub-mode" if stub else f"--confirm-{args.mode}",
        "--lib-path",
        str(lib),
        "--sample-rate-hz",
        str(plan["rate"]),
        "--samples-per-block",
        str(plan["rate"] // 2000),
        "--num-blocks",
        str(8 * plan["count"] + 8),
        "--warmup-blocks",
        "8",
        "--send-delay",
        "0",
        "--tx-prefill-blocks",
        str(prefill_used),
        "--tx-file",
        str(out_dir / "tx.ci16"),
        "--save-rx-bin",
        str(out_dir / "rx.bin"),
        "--out-json",
        str(out_dir / "device.json"),
    ]
    if pool_used is not None:
        cmd.extend(["--pool-blocks", str(pool_used)])
    if not stub:
        cmd.extend(["--rx-cpu", "0", "--save-cpu", "1", "--pretouch-rx"])
    for key, value in settings.items():
        cmd.extend([f"--{key.replace('_', '-')}", str(value)])

    use_block_log = bool(enable_block_log or req_pool is not None or req_prefill is not None)
    block_log_path = out_dir / "blocks.jsonl"
    env = dict(os.environ, BLOCK_LOG=str(block_log_path)) if use_block_log else None

    write_json(
        out_dir / "capture.json",
        {
            "mode": args.mode,
            "settings": settings,
            "command": cmd,
            "driver": file_sha256(exe),
            "library": file_sha256(lib),
            "plan": file_sha256(out_dir / "plan.json"),
            "pool_blocks": pool_used,
            "prefill_blocks": prefill_used,
            "block_log": block_log_path.name if use_block_log else None,
        },
    )
    with (out_dir / "driver.log").open("x", encoding="utf-8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    recorded = [
        p
        for p in (
            out_dir / "rx.bin",
            out_dir / "device.json",
            out_dir / "capture.json",
            block_log_path if use_block_log else None,
        )
        if p is not None and p.is_file()
    ]
    status_data = {
        "code": int(proc.returncode),
        "files": {p.name: file_sha256(p) for p in recorded},
    }
    write_json(out_dir / "status.json", status_data)
    proc.check_returncode()
    return status_data


def read_siso_iq(
    folder: Path | str,
    plan: dict[str, Any],
    *,
    dsp_backend: str = "auto",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify capture hashes/metadata/DMA continuity and decimate SISO RX IQ."""
    in_dir = Path(folder)
    status = _read_json(in_dir / "status.json")
    files = status.get("files") or {}
    for name in ("capture.json", "device.json", "rx.bin"):
        target = in_dir / name
        if name not in files or not target.is_file():
            raise ValueError(f"missing recorded capture output: {name}")
        if files[name] != file_sha256(target):
            raise ValueError(f"capture hash mismatch: {name}")
    if "blocks.jsonl" in files:
        bl = in_dir / "blocks.jsonl"
        if not bl.is_file() or files["blocks.jsonl"] != file_sha256(bl):
            raise ValueError("capture hash mismatch: blocks.jsonl")

    cap = _read_json(in_dir / "capture.json")
    dev = _read_json(in_dir / "device.json")
    m = int(plan["rate"]) // 2000
    if (
        status["code"] != 0
        or dev.get("passed") is not True
        or dev.get("tx_mode") != cap.get("mode")
        or dev.get("samples_per_block") != m
        or dev.get("rx_blocks") != dev.get("num_blocks")
        or dev.get("dropped_blocks") != 0
        or not _is_strict_int(dev.get("tx_timeout_count"))
        or dev.get("tx_timeout_count") != 0
        or cap.get("plan") != file_sha256(in_dir / "plan.json")
        or plan.get("tx") != file_sha256(in_dir / "tx.ci16")
    ):
        raise ValueError("invalid capture or plan")

    raw_bytes = (in_dir / "rx.bin").read_bytes()
    iq_rf, rx_audit = continuity.verify_siso_rx_blocks(
        raw_bytes,
        expected_blocks=int(dev["rx_blocks"]),
        expected_samples=m,
        expected_channel=int(cap["settings"]["rx_channel"]),
        sample_rate_hz=int(plan["rate"]),
    )
    if not rx_audit.get("passed", False) or not rx_audit["continuity"].get("passed", False):
        raise ValueError(
            f"SISO RX continuity failed: status={rx_audit['continuity'].get('status')} "
            f"timestamp_passed={rx_audit['timestamp_continuity']['passed']} "
            f"sequence_passed={rx_audit['sequence_continuity']['passed']}"
        )
    step = int(plan["rate"]) // int(plan["fs"])
    iq_bb = dsp.resample_poly(iq_rf, 1, step, backend=dsp_backend)
    audit: dict[str, Any] = {
        "device": dev,
        "rx_audit": rx_audit,
        "timestamps": rx_audit["continuity"]["unwrapped_starts"],
        "resample_metadata": dsp.resample_poly_metadata(step, backend=dsp_backend),
    }
    block_log_path = in_dir / "blocks.jsonl"
    if block_log_path.is_file():
        audit["block_log"] = continuity.parse_block_log(block_log_path, block_samples=m)
    return iq_bb, audit


def _compute_evm_and_pre_ber(link_mod: Any, link: Any, rx: Any, ref: Any) -> dict[str, Any]:
    stages = getattr(rx, "stages", {}) or {}
    k = ref["data_k"].ravel()
    valid = np.ones(len(k), bool) if link.down else (k != link.cfg["dc_position"])
    eq_key = "equalized_symbols" if link.down else "front_rx_equalized_symbols"
    metrics: dict[str, Any] = {
        "evm_error": None,
        "evm_ref": None,
        "evm_percent": None,
        "pre_errors": None,
        "pre_bits": None,
    }
    if eq_key in stages:
        y = link_mod.to_host(stages[eq_key]).ravel()[valid]
        q = ref["qam"].ravel()[valid]
        err = link_mod.energy(y - q)
        ref_pow = link_mod.energy(q)
        metrics["evm_error"] = err
        metrics["evm_ref"] = ref_pow
        metrics["evm_percent"] = 100.0 * math.sqrt(err / ref_pow) if ref_pow else None
    if "data_llr" in stages:
        llr = link_mod.to_host(stages["data_llr"]).reshape(-1, 2)
        bits = ref["rate_matched_bits"].reshape(-1, 2)
        metrics["pre_errors"] = int(np.count_nonzero(((llr <= 0) != bits)[valid]))
        metrics["pre_bits"] = int(2 * valid.sum())
    return metrics


def decode_siso(
    link: Any,
    x: np.ndarray,
    plan: dict[str, Any],
    folder: Path | str,
    out: Path | str,
    *,
    shared_coax: bool = False,
    dsp_backend: str = "auto",
    include_scalar_fit: bool = False,
    include_inband_audit: bool = False,
) -> Iterator[dict[str, Any]]:
    """Acquire and decode all TBs in one SISO capture, yielding per-trial rows."""
    in_dir = Path(folder)
    out_dir = Path(out)
    link_mod = _load_link()
    n = int(link.fs) // 1000
    acqs = framing.acquire_burst(x, plan, shared_coax=shared_coax, backend=dsp_backend)
    for i, acq in enumerate(acqs):
        ref_path = in_dir / f"ref-{i}.npz"
        if file_sha256(ref_path) != plan["refs"][i]["file"]:
            raise ValueError(f"reference mismatch for trial {i}")
        row: dict[str, Any] = {
            "id": i,
            "state": "missing",
            "synced": False,
            "payload": plan["refs"][i]["payload"],
            "reacquired": bool(acq["reacquired"]),
            "timing_slip_samples": acq["timing_slip_samples"],
            "cfo_fallback": bool(acq["cfo_fallback"]),
        }
        if shared_coax:
            row["raw_cycle_cfo_hz"] = acq["raw_cycle_cfo_hz"]
        if acq["synced"]:
            pos = int(acq["offset"])
            omega = float(acq["omega"])
            gain = acq["gain"]
            if shared_coax:
                row["short_cfo_hz"] = acq["short_cfo_hz"]
                row["cycle_correlation"] = acq["cycle_correlation"]
            row.update(
                synced=True,
                offset=pos,
                score=acq["score"],
                cfo_hz=acq["cfo_hz"],
                gain_abs=acq["gain_abs"],
            )
            slot = x[pos + n // 2 : pos + 3 * n // 2]
            if len(slot) == n:
                slot = (
                    slot * np.exp(-1j * omega * (np.arange(n) + n // 2)) / gain
                ).astype(np.complex64)
                np.save(out_dir / f"rx-{i}.npy", slot)
                with np.load(ref_path, allow_pickle=False) as ref:
                    iq = link_mod.xp.asarray(slot[None, :])
                    link_mod.sync()
                    begin = time.perf_counter_ns()
                    rx = link.receive(iq)
                    link_mod.sync()
                    row["rx_only_ms"] = (time.perf_counter_ns() - begin) / 1e6
                    row.update(link_mod.outcome(i, ref["tb"], rx), iq=link_mod.sha(slot))
                    if include_scalar_fit or include_inband_audit:
                        t_ref = ref["iq"].astype(np.complex128)
                        if include_scalar_fit:
                            fit = t_ref * (np.vdot(t_ref, slot) / link_mod.energy(t_ref))
                            row.update(
                                signal=link_mod.energy(fit),
                                residual=link_mod.energy(slot - fit),
                            )
                        if include_inband_audit:
                            band = slice(1973, 2333) if link.down else slice(19973, 22133)
                            spectra = link_mod.xp.fft.fft(
                                link_mod.xp.asarray(np.stack([t_ref, slot])), axis=-1
                            )
                            u, v = link_mod.to_host(spectra[:, band])
                            fit_band = u * (np.vdot(u, v) / link_mod.energy(u))
                            row.update(
                                band_signal=link_mod.energy(fit_band),
                                band_residual=link_mod.energy(v - fit_band),
                            )
                    metrics = _compute_evm_and_pre_ber(link_mod, link, rx, ref)
                    for key in ("evm_error", "evm_ref", "pre_errors", "pre_bits"):
                        if metrics[key] is not None:
                            row[key] = metrics[key]
        yield row


def run_siso_report(
    folder: Path | str,
    plan: dict[str, Any],
    link: Any,
    out: Path | str,
    *,
    shared_coax: bool = False,
    dsp_backend: str = "auto",
    include_scalar_fit: bool = False,
    include_inband_audit: bool = False,
) -> dict[str, Any]:
    """Replay one SISO capture, compare against software reference, and write report."""
    in_dir = Path(folder)
    out_dir = Path(out)
    out_dir.mkdir()
    revision = source_revision()
    if revision != plan["revision"]:
        raise ValueError("replay requires the recorded source revision")
    if int(link.fs) != int(plan["fs"]) or json.loads(json.dumps(link.cfg)) != plan["cfg"]:
        raise ValueError("changed link configuration")

    link_mod = _load_link()
    backend = _backend_name(link_mod)
    x, audit = read_siso_iq(in_dir, plan, dsp_backend=dsp_backend)
    dev = audit["device"]
    timestamps = audit["timestamps"]
    eff_shared_coax = bool(shared_coax or dev["tx_mode"] in ("coax", "ota-ism"))

    clean: list[dict[str, Any]] = []
    for i, expected in enumerate(plan["refs"]):
        ref_path = in_dir / f"ref-{i}.npz"
        if file_sha256(ref_path) != expected["file"]:
            raise ValueError(f"reference mismatch for trial {i}")
        with np.load(ref_path, allow_pickle=False) as ref:
            clean.append(
                link_mod.outcome(
                    i,
                    ref["tb"],
                    link.receive(link.channel(link_mod.xp.asarray(ref["iq"][None, :]))),
                )
            )
    write_json(out_dir / "software.json", clean)

    rows: list[dict[str, Any]] = []
    with (out_dir / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for row in decode_siso(
            link,
            x,
            plan,
            in_dir,
            out_dir,
            shared_coax=eff_shared_coax,
            dsp_backend=dsp_backend,
            include_scalar_fit=include_scalar_fit,
            include_inband_audit=include_inband_audit,
        ):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)

    def _total(key: str) -> Any:
        return sum(r.get(key, 0) for r in rows)

    times = [float(r["rx_only_ms"]) for r in rows if "rx_only_ms" in r]
    qual = link_mod.quality(plan, rows)
    result: dict[str, Any] = {
        "mode": dev["tx_mode"],
        "cfo_method": "common_clock_cycle" if eff_shared_coax else "short_preamble",
        "direction": plan["direction"],
        "backend": backend,
        "software": link_mod.quality(plan, clean),
        "numpy": np.__version__,
        "backend_version": str(link_mod.xp.__version__),
        "adapter": file_sha256(Path(__file__).resolve()),
        "rx_sha256": file_sha256(in_dir / "rx.bin"),
        "timestamps": timestamps,
        "device": dev,
        "rx_audit": audit["rx_audit"],
        "resample_metadata": audit["resample_metadata"],
        "synchronized": _total("synced"),
        "timing_slips": sum(bool(r.get("reacquired")) for r in rows),
        "cfo_fallbacks": sum(bool(r.get("cfo_fallback")) for r in rows),
        "crc_pass": sum(bool(r.get("crc_ok")) for r in rows),
        "tb_exact": sum(r.get("error_bits") == 0 for r in rows),
        "evm_percent": (
            100.0 * math.sqrt(_total("evm_error") / _total("evm_ref"))
            if _total("evm_ref")
            else None
        ),
        "evm_blocks": sum("evm_ref" in r for r in rows),
        "pre_ber": (_total("pre_errors") / _total("pre_bits")) if _total("pre_bits") else None,
        "pre_bits": _total("pre_bits"),
        "channel_nmse": None,
        "rx_only_ms_p50_p95": np.percentile(times, [50, 95]).tolist() if times else None,
        "wilson_95_ci": wilson_95_ci(qual["failed"], qual["sent"]),
        **qual,
    }
    if "block_log" in audit:
        result["block_log"] = audit["block_log"]
    write_json(out_dir / "report.json", result)

    mode_label = {
        "stub": "模拟设备",
        "coax": "同轴采集",
        "ota-ism": "跨天线空口采集",
    }[result["mode"]]
    text = f"""# {mode_label} · {plan['direction'].upper()} · {backend}

发送基线 `{plan['revision'][:8]}`，基带 {link.fs} S/s，设备请求 {plan['rate']} S/s。每个独立 TB 在选定周期内只计一次。

| 路径 | 计划 TB | 缺失 | CRC 失败 | 错误位 / 比较位 | BER | BLER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 软件单位信道 | {result['software']['sent']} | {result['software']['missing']} | {result['software']['crc_failed']} | {result['software']['error_bits']} / {result['software']['compared_bits']} | {_fmt(result['software']['ber'])} | {_fmt(result['software']['bler'])} |
| {mode_label} | {result['sent']} | {result['missing']} | {result['crc_failed']} | {result['error_bits']} / {result['compared_bits']} | {_fmt(result['ber'])} | {_fmt(result['bler'])} |

同步 {result['synchronized']}（重捕 {result['timing_slips']}，CFO 回退 {result['cfo_fallbacks']}），CRC 通过 {result['crc_pass']}，载荷一致 {result['tb_exact']}。均衡后 RMS EVM（%）为 {_fmt(result['evm_percent'])}，覆盖 {result['evm_blocks']} 块。译码前 BER 为 {_fmt(result['pre_ber'])}。BLER Wilson 95% CI 为 {_fmt_ci(result['wilson_95_ci'])}。未建立射频信道真值，NMSE 不适用。

采集 {dev['rx_blocks']} 块，丢块 {dev['dropped_blocks']}，TX 超时 {dev['tx_timeout_count']}，削波分量 {dev['clipped_components']}。耗时仅供诊断，不设实时期限。模拟设备数据不得作为实机结论。
"""
    with (out_dir / "README.md").open("x", encoding="utf-8") as stream:
        stream.write(text)
    return result


def require_cupy() -> str:
    """Strictly enforce ``SRSRAN_CUPY_BACKEND=cupy`` with an active CUDA GPU."""
    env_backend = os.environ.get("SRSRAN_CUPY_BACKEND")
    if env_backend != "cupy":
        raise RuntimeError(
            f"GPU-only test requires SRSRAN_CUPY_BACKEND=cupy, got {env_backend!r}"
        )
    dsp.resolve_dsp_backend("cupy")
    link_mod = _load_link()
    if not bool(getattr(link_mod, "GPU", False)) or getattr(link_mod.xp, "__name__", None) != "cupy":
        raise RuntimeError(
            f"CuPy backend is not active (GPU={getattr(link_mod, 'GPU', None)!r}, "
            f"xp={getattr(link_mod.xp, '__name__', None)!r}); refusing NumPy fallback"
        )
    try:
        count = int(link_mod.xp.cuda.runtime.getDeviceCount())
        if count < 1:
            raise RuntimeError(f"no CUDA GPU devices available (count={count})")
        raw_name = link_mod.xp.cuda.runtime.getDeviceProperties(0)["name"]
        return raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
    except Exception as exc:
        raise RuntimeError(f"CUDA GPU check failed under CuPy backend: {exc}") from exc


def validate_batch_args(args: Any) -> dict[str, Any]:
    """Validate multi-burst SISO batch arguments."""
    if args.mode not in ("stub", "coax"):
        raise ValueError(f"unsupported batch mode: {args.mode!r}")
    if not _is_strict_int(args.bursts) or args.bursts < 1:
        raise ValueError(f"--bursts must be an int >= 1, got {args.bursts!r}")
    if not _is_strict_int(args.seed) or args.seed < 0:
        raise ValueError(f"--seed must be an int >= 0, got {args.seed!r}")
    if args.keep_raw not in ("all", "edges_and_errors", "none"):
        raise ValueError(f"invalid --keep-raw: {args.keep_raw!r}")
    return validate_siso_capture_args(
        args.mode,
        direction=args.direction,
        rate=args.rate,
        count=args.burst_size,
        peak=args.peak,
        tx_channel=getattr(args, "tx_channel", None),
        rx_channel=getattr(args, "rx_channel", None),
        rf_hz=getattr(args, "rf_hz", None),
        tx_atten_db=getattr(args, "tx_atten_db", None),
        rx_gain_db=getattr(args, "rx_gain_db", None),
        library=getattr(args, "library", None),
        confirm_coax=bool(getattr(args, "confirm_coax", False)),
        confirm_ota_ism=False,
        narrowband_training=bool(getattr(args, "narrowband_training", False)),
        pool_blocks=getattr(args, "pool_blocks", None),
        prefill_blocks=getattr(args, "prefill_blocks", None),
    )


def _build_single_args(args: Any, burst_seed: int) -> argparse.Namespace:
    is_coax = args.mode == "coax"
    return argparse.Namespace(
        mode=args.mode,
        direction=args.direction,
        rate=args.rate,
        peak=args.peak,
        count=args.burst_size,
        seed=burst_seed,
        narrowband_training=bool(getattr(args, "narrowband_training", False)),
        confirm_ota_ism=False,
        confirm_coax=bool(getattr(args, "confirm_coax", False)) if is_coax else False,
        library=Path(args.library) if is_coax else None,
        rf_hz=args.rf_hz if is_coax else None,
        tx_channel=args.tx_channel if is_coax else None,
        rx_channel=args.rx_channel if is_coax else None,
        tx_atten_db=args.tx_atten_db if is_coax else None,
        rx_gain_db=args.rx_gain_db if is_coax else None,
        backoff_db=0.0,
        pool_blocks=getattr(args, "pool_blocks", None),
        prefill_blocks=getattr(args, "prefill_blocks", None),
    )


def validate_driver_outputs(
    burst_dir: Path | str,
    plan: dict[str, Any],
    args: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify recorded hashes, driver exit status, and strict RFC-0008 zero-anomaly checks."""
    bdir = Path(burst_dir)
    status_path = bdir / "status.json"
    device_path = bdir / "device.json"
    capture_path = bdir / "capture.json"
    if not status_path.is_file():
        raise RuntimeError(f"missing status.json in {bdir}")
    status = _read_json(status_path)
    if status.get("code") != 0:
        raise RuntimeError(f"driver exited with non-zero code: {status.get('code')}")
    files = status.get("files") or {}
    for name in ("capture.json", "device.json", "rx.bin"):
        target = bdir / name
        if name not in files or not target.is_file():
            raise RuntimeError(f"missing recorded capture output: {name}")
        if file_sha256(target) != files[name]:
            raise RuntimeError(f"SHA-256 mismatch for {name}")
    if not capture_path.is_file() or not device_path.is_file():
        raise RuntimeError(f"missing capture.json or device.json in {bdir}")

    cap = _read_json(capture_path)
    dev = _read_json(device_path)
    expected_blocks = 8 * int(plan["count"]) + 8
    expected_samples = int(plan["rate"]) // 2000
    failures: list[str] = []
    if cap.get("plan") != file_sha256(bdir / "plan.json"):
        failures.append("capture.json plan SHA-256 mismatch")
    if plan.get("tx") != file_sha256(bdir / "tx.ci16"):
        failures.append("tx.ci16 SHA-256 mismatch")
    if dev.get("passed") is not True:
        failures.append(f"passed={dev.get('passed')!r} (error={dev.get('error')!r})")
    if not _is_strict_int(dev.get("dropped_blocks")) or dev.get("dropped_blocks") != 0:
        failures.append(f"dropped_blocks={dev.get('dropped_blocks')!r}")
    if not _is_strict_int(dev.get("tx_timeout_count")) or dev.get("tx_timeout_count") != 0:
        failures.append(f"tx_timeout_count={dev.get('tx_timeout_count')!r}")
    if not _is_strict_int(dev.get("clipped_components")) or dev.get("clipped_components") != 0:
        failures.append(f"clipped_components={dev.get('clipped_components')!r}")
    if dev.get("rx_blocks") != expected_blocks or dev.get("num_blocks") != expected_blocks:
        failures.append(
            f"blocks mismatch rx_blocks={dev.get('rx_blocks')!r} "
            f"num_blocks={dev.get('num_blocks')!r} expected={expected_blocks}"
        )
    if dev.get("tx_mode") != args.mode:
        failures.append(f"tx_mode={dev.get('tx_mode')!r} expected={args.mode!r}")
    if dev.get("samples_per_block") != expected_samples:
        failures.append(
            f"samples_per_block={dev.get('samples_per_block')!r} expected={expected_samples}"
        )
    if args.mode == "coax":
        if dev.get("tx_channel") != args.tx_channel or dev.get("rx_channel") != args.rx_channel:
            failures.append(
                f"channel mismatch tx={dev.get('tx_channel')!r}/{args.tx_channel} "
                f"rx={dev.get('rx_channel')!r}/{args.rx_channel}"
            )
    if failures:
        raise RuntimeError("driver anomaly: " + "; ".join(failures))
    return status, dev


def _stats_percentiles(values: list[float], qs: tuple[int, ...] = (50, 95, 99)) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{q}": float(np.percentile(arr, q)) for q in qs}


def _timing_stats(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
    }


def _cfo_stats(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "abs_max": float(np.max(np.abs(arr))),
    }


def _minmax_stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {"min": float(np.min(arr)), "max": float(np.max(arr))}


def _min_p50_max_stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "max": float(np.max(arr)),
    }


def _min_p50_stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {"min": float(np.min(arr)), "p50": float(np.percentile(arr, 50))}


def decode_burst(
    link: Any,
    x: np.ndarray,
    plan: dict[str, Any],
    burst_dir: Path | str,
    *,
    burst_index: int,
    base_seed: int,
    raw_rx_sha256: str,
    shared_coax: bool,
    dsp_backend: str = "auto",
) -> list[dict[str, Any]]:
    """Decode one burst reusing ``framing.acquire_burst`` for tracking and guarded CFO."""
    bdir = Path(burst_dir)
    if plan.get("ota_training", False):
        raise ValueError("batch harness only supports ota_training=False waveforms")
    link_mod = _load_link()
    fs = int(link.fs)
    count = int(plan["count"])
    tb_bits = int(plan["tb_bits"])
    n = fs // 1000

    acqs = framing.acquire_burst(x, plan, shared_coax=shared_coax, backend=dsp_backend)
    rows: list[dict[str, Any]] = []
    for j, acq in enumerate(acqs):
        global_id = burst_index * count + j
        trial_seed = base_seed + global_id
        ref_path = bdir / f"ref-{j}.npz"
        if file_sha256(ref_path) != plan["refs"][j]["file"]:
            raise ValueError(f"reference mismatch for burst {burst_index} trial {j}")

        with np.load(ref_path, allow_pickle=False) as ref:
            tx_iq = ref["iq"]
            tb = ref["tb"]
            tx_iq_sha256 = link_mod.sha(tx_iq)

            sw_rx = link.receive(link.channel(link_mod.xp.asarray(tx_iq[None, :])))
            sw_out = link_mod.outcome(global_id, tb, sw_rx)
            sw_complete = sw_out["state"] == "complete"
            sw_crc_ok = bool(sw_out["crc_ok"]) if sw_complete else False
            sw_tb_exact = bool(
                sw_complete
                and sw_out["error_bits"] == 0
                and sw_out.get("output") == plan["refs"][j]["payload"]
            )
            sw_ok = bool(sw_complete and sw_crc_ok and sw_tb_exact)
            sw_metrics = _compute_evm_and_pre_ber(link_mod, link, sw_rx, ref)
            del sw_rx

            row: dict[str, Any] = {
                "id": global_id,
                "burst": burst_index,
                "trial_in_burst": j,
                "seed": trial_seed,
                "payload_sha256": plan["refs"][j]["payload"],
                "tx_iq_sha256": tx_iq_sha256,
                "rx_iq_sha256": None,
                "raw_rx_sha256": raw_rx_sha256,
                "sync": False,
                "corr": None,
                "offset": None,
                "cfo_hz": None,
                "short_cfo_hz": None,
                "cycle_correlation": None,
                "raw_cycle_cfo_hz": acq["raw_cycle_cfo_hz"],
                "cfo_fallback": bool(acq["cfo_fallback"]),
                "reacquired": bool(acq["reacquired"]),
                "timing_slip_samples": acq["timing_slip_samples"],
                "gain_mag": None,
                "state": "missing",
                "complete_output": False,
                "crc_ok": False,
                "tb_exact": False,
                "undetected_error": False,
                "ok": False,
                "output_sha256": None,
                "pre_errors": None,
                "pre_bits": None,
                "error_bits": None,
                "compared_bits": 0,
                "evm_error": None,
                "evm_ref": None,
                "evm_percent": None,
                "rx_only_ms": None,
                "iterations": None,
                "sw_ok": sw_ok,
                "sw_state": sw_out["state"],
                "sw_crc_ok": sw_crc_ok,
                "sw_tb_exact": sw_tb_exact,
                "sw_error_bits": sw_out["error_bits"] if sw_complete else None,
                "sw_compared_bits": tb_bits if sw_complete else 0,
                "sw_evm_error": sw_metrics["evm_error"],
                "sw_evm_ref": sw_metrics["evm_ref"],
                "sw_evm_percent": sw_metrics["evm_percent"],
            }

            if acq["synced"]:
                pos = int(acq["offset"])
                omega = float(acq["omega"])
                gain = acq["gain"]
                if shared_coax:
                    row["short_cfo_hz"] = acq["short_cfo_hz"]
                    row["cycle_correlation"] = acq["cycle_correlation"]
                row["sync"] = True
                row["corr"] = acq["score"]
                row["offset"] = pos
                row["cfo_hz"] = acq["cfo_hz"]
                row["gain_mag"] = acq["gain_abs"]

                slot = x[pos + n // 2 : pos + 3 * n // 2]
                if len(slot) == n:
                    slot = (
                        slot * np.exp(-1j * omega * (np.arange(n) + n // 2)) / gain
                    ).astype(np.complex64)
                    row["rx_iq_sha256"] = link_mod.sha(slot)
                    iq = link_mod.xp.asarray(slot[None, :])
                    link_mod.sync()
                    begin = time.perf_counter_ns()
                    rx = link.receive(iq)
                    link_mod.sync()
                    row["rx_only_ms"] = (time.perf_counter_ns() - begin) / 1e6

                    out = link_mod.outcome(global_id, tb, rx)
                    complete = out["state"] == "complete"
                    row["state"] = out["state"]
                    row["complete_output"] = complete
                    if complete:
                        crc_ok = bool(out["crc_ok"])
                        err_bits = int(out["error_bits"])
                        out_sha = out.get("output")
                        tb_exact = bool(err_bits == 0 and out_sha == row["payload_sha256"])
                        row["crc_ok"] = crc_ok
                        row["error_bits"] = err_bits
                        row["compared_bits"] = tb_bits
                        row["output_sha256"] = out_sha
                        row["tb_exact"] = tb_exact
                        row["undetected_error"] = bool(crc_ok and not tb_exact)
                        row["iterations"] = out.get("iterations")
                        row["ok"] = bool(row["sync"] and crc_ok and tb_exact)

                    rx_metrics = _compute_evm_and_pre_ber(link_mod, link, rx, ref)
                    row.update(rx_metrics)
                    del iq, rx, slot
        rows.append(row)
    return rows


def aggregate_rows(
    rows: Sequence[dict[str, Any]],
    bursts_meta: Sequence[dict[str, Any]] | None = None,
    *,
    planned_sent: int | None = None,
) -> dict[str, Any]:
    """Aggregate batch trial rows per RFC-0008 §2.4 and §4.2/§4.3.

    - BER denominator includes valid bits of complete outputs only.
    - ``cfo_hz`` statistics exclude ``cfo_fallback`` entries from the raw valid
      CFO distribution while still settling those TBs in all quality counters.
    - ``rx_only_ms.warm`` excludes cold trial ``id == 0``.
    """
    sent = len(rows)
    planned = sent if planned_sent is None else int(planned_sent)
    distinct_payloads = len({r["payload_sha256"] for r in rows})
    distinct_seeds = len({r["seed"] for r in rows})

    sw_passed = sum(1 for r in rows if r["sw_ok"])
    sw_failed = sent - sw_passed
    synchronized = sum(1 for r in rows if r["sync"])
    timing_slips = sum(1 for r in rows if r.get("reacquired"))
    cfo_fallbacks = sum(1 for r in rows if r.get("cfo_fallback"))
    complete_output = sum(1 for r in rows if r["complete_output"])
    crc_pass = sum(1 for r in rows if r["complete_output"] and r["crc_ok"])
    crc_failed = sum(1 for r in rows if r["complete_output"] and not r["crc_ok"])
    tb_exact = sum(1 for r in rows if r["complete_output"] and r["tb_exact"])
    undetected_errors = sum(1 for r in rows if r["undetected_error"])
    missing = sum(1 for r in rows if not r["complete_output"])
    ok_count = sum(1 for r in rows if r["ok"])
    both_pass = sum(1 for r in rows if r["ok"] and r["sw_ok"])
    failed = sent - ok_count

    pre_error_bits = sum(r["pre_errors"] for r in rows if r.get("pre_errors") is not None)
    pre_compared_bits = sum(r["pre_bits"] for r in rows if r.get("pre_bits") is not None)
    error_bits = sum(
        r["error_bits"]
        for r in rows
        if r["complete_output"] and r.get("error_bits") is not None
    )
    compared_bits = sum(r["compared_bits"] for r in rows if r["complete_output"])

    evm_err_sum = sum(r["evm_error"] for r in rows if r.get("evm_error") is not None)
    evm_ref_sum = sum(r["evm_ref"] for r in rows if r.get("evm_ref") is not None)
    evm_tb_vals = [float(r["evm_percent"]) for r in rows if r.get("evm_percent") is not None]
    # Exclude fallback CFO entries from valid raw CFO distribution.
    cfo_vals = [
        float(r["cfo_hz"])
        for r in rows
        if r.get("cfo_hz") is not None and not bool(r.get("cfo_fallback"))
    ]
    corr_vals = [float(r["corr"]) for r in rows if r.get("corr") is not None]
    cycle_corr_vals = [
        float(r["cycle_correlation"])
        for r in rows
        if r.get("cycle_correlation") is not None
    ]
    rx_ms_all = [float(r["rx_only_ms"]) for r in rows if r.get("rx_only_ms") is not None]
    rx_ms_warm = [
        float(r["rx_only_ms"])
        for r in rows
        if r.get("rx_only_ms") is not None and r["id"] >= 1
    ]

    dma_blocks = 0
    dropped_blocks = 0
    tx_timeouts = 0
    clipped_components = 0
    tx_atten_vals: list[float] = []
    rx_rate_vals: list[float] = []
    if bursts_meta is not None:
        for b in bursts_meta:
            dma_blocks += int(b.get("rx_blocks") or 0)
            dropped_blocks += int(b.get("dropped_blocks") or 0)
            tx_timeouts += int(b.get("tx_timeout_count") or 0)
            clipped_components += int(b.get("clipped_components") or 0)
            tx_atten = b.get("tx_atten_readback_db")
            if tx_atten is not None and math.isfinite(tx_atten):
                tx_atten_vals.append(float(tx_atten))
            rx_rate = b.get("rx_rate_readback_hz")
            if rx_rate is not None and math.isfinite(rx_rate):
                rx_rate_vals.append(float(rx_rate))

    evm_tb_pct = _stats_percentiles(evm_tb_vals, (50, 95, 99))
    if evm_tb_pct is not None:
        evm_tb_pct["max"] = float(max(evm_tb_vals))

    return {
        "sent": sent,
        "planned_sent": planned,
        "distinct_payloads": distinct_payloads,
        "distinct_seeds": distinct_seeds,
        "dma_blocks": dma_blocks,
        "dropped_blocks": dropped_blocks,
        "tx_timeouts": tx_timeouts,
        "clipped_components": clipped_components,
        "software_passed": sw_passed,
        "software_failed": sw_failed,
        "synchronized": synchronized,
        "timing_slips": timing_slips,
        "cfo_fallbacks": cfo_fallbacks,
        "complete_output": complete_output,
        "crc_pass": crc_pass,
        "crc_failed": crc_failed,
        "tb_exact": tb_exact,
        "undetected_errors": undetected_errors,
        "missing": missing,
        "both_pass": both_pass,
        "failed": failed,
        "pre_error_bits": pre_error_bits,
        "pre_compared_bits": pre_compared_bits,
        "pre_ber": (pre_error_bits / pre_compared_bits) if pre_compared_bits else None,
        "error_bits": error_bits,
        "compared_bits": compared_bits,
        "ber": (error_bits / compared_bits) if compared_bits else None,
        "bler": (failed / sent) if sent else None,
        "wilson_95_ci": wilson_95_ci(failed, sent),
        "evm_percent": (100.0 * math.sqrt(evm_err_sum / evm_ref_sum)) if evm_ref_sum else None,
        "evm_blocks": len(evm_tb_vals),
        "evm_tb_percent": evm_tb_pct,
        "cfo_hz": _cfo_stats(cfo_vals),
        "corr": _min_p50_max_stats(corr_vals),
        "cycle_correlation": _min_p50_stats(cycle_corr_vals),
        "tx_atten_readback_db": _minmax_stats(tx_atten_vals),
        "rx_rate_readback_hz": _minmax_stats(rx_rate_vals),
        "rx_only_ms": {
            "all": _timing_stats(rx_ms_all),
            "warm": _timing_stats(rx_ms_warm),
        },
    }


def apply_raw_cleanup(
    burst_dir: Path | str,
    *,
    keep_raw: str,
    burst_index: int,
    total_bursts: int,
    driver_ok: bool,
    all_trials_clean: bool,
    keep_for_audit: bool = False,
) -> tuple[bool, list[str]]:
    """Apply ``all`` / ``edges_and_errors`` / ``none`` raw IQ retention policy."""
    bdir = Path(burst_dir)
    if keep_raw not in ("all", "edges_and_errors", "none"):
        raise ValueError(f"invalid keep_raw: {keep_raw!r}")
    delete = False
    if keep_raw == "edges_and_errors":
        delete = (
            driver_ok
            and all_trials_clean
            and not keep_for_audit
            and (0 < burst_index < total_bursts - 1)
        )
    elif keep_raw == "none":
        delete = driver_ok
    deleted: list[str] = []
    if delete:
        for name in ("tx.ci16", "rx.bin"):
            p = bdir / name
            if p.is_file():
                p.unlink()
                deleted.append(name)
    return not delete, deleted


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _fmt_ci(ci: list[float] | None) -> str:
    if ci is None:
        return "N/A"
    return f"[{ci[0]:.6g}, {ci[1]:.6g}]"


def _write_group_readme(out_dir: Path, report: dict[str, Any]) -> None:
    mode_label = "同轴实采 (coax)" if report["mode"] == "coax" else "桌面模拟设备 (stub，非实机结论)"
    ch_info = (
        f"TX{report['coax_settings']['tx_channel']}->RX{report['coax_settings']['rx_channel']}"
        f" @ {report['coax_settings']['rf_hz']} Hz, atten {report['coax_settings']['tx_atten_db']} dB, "
        f"rx_gain {report['coax_settings']['rx_gain_db']} dB"
        if report["coax_settings"]
        else "stub loopback"
    )
    evm_tb = report["evm_tb_percent"] or {}
    cfo = report["cfo_hz"] or {}
    rx_all = (report["rx_only_ms"] or {}).get("all") or {}
    rx_warm = (report["rx_only_ms"] or {}).get("warm") or {}
    atten = report["tx_atten_readback_db"] or {}
    backend_ver = report["versions"].get("cupy") or report["versions"]["numpy"]
    text = f"""# 大样本 SISO · {mode_label} · {report['direction'].upper()} · {report['backend']}

- 状态: `{report['status']}` (`aborted={report['aborted']}`{', reason: ' + report['abort_reason'] if report['abort_reason'] else ''})
- 通道/配置: {ch_info}，基带 {report['fs_hz']} S/s，采样率 {report['rate_hz']} S/s，peak={report['peak']}，seed={report['base_seed']}，narrowband_training={report.get('narrowband_training', False)}
- 基线提交: `{report['source_commit'][:12]}`，设备: `{report['gpu_device']}`，后端版本: `{backend_ver}`
- 规划/完成: {report['bursts']} bursts × {report['burst_size']} TBs = {report['planned_sent']}，实测 {report['sent']}，独立载荷 {report['distinct_payloads']}，耗时 {_fmt(report['wall_seconds'])} s
- 原始数据保留策略: `--keep-raw {report['keep_raw']}`（`tx.ci16`/`rx.bin` 在哈希后按策略保留/清理）

| 指标 | 数值 |
| --- | ---: |
| DMA 块 / 丢块 / TX 超时 / 削波 | {report['dma_blocks']} / {report['dropped_blocks']} / {report['tx_timeouts']} / {report['clipped_components']} |
| 软件对照 通过 / 失败 | {report['software_passed']} / {report['software_failed']} |
| 同步 / 完整输出 / CRC 通过 / TB 一致 / 双通过 | {report['synchronized']} / {report['complete_output']} / {report['crc_pass']} / {report['tb_exact']} / {report['both_pass']} |
| 同步重捕 (slips) / CFO 回退 (cfo_fb) | {report.get('timing_slips', 0)} / {report.get('cfo_fallbacks', 0)} |
| 译码前错位 / 比较位 (BER) | {report['pre_error_bits']} / {report['pre_compared_bits']} ({_fmt(report['pre_ber'])}) |
| 译码后错位 / 比较位 (BER) | {report['error_bits']} / {report['compared_bits']} ({_fmt(report['ber'])}) |
| BLER (Wilson 95% CI) | {_fmt(report['bler'])} ({_fmt_ci(report['wilson_95_ci'])}) |
| 总体 RMS EVM (%) | {_fmt(report['evm_percent'])} ({report['evm_blocks']} 块) |
| 单 TB EVM % (p50/p95/p99/max) | {_fmt(evm_tb.get('p50'))} / {_fmt(evm_tb.get('p95'))} / {_fmt(evm_tb.get('p99'))} / {_fmt(evm_tb.get('max'))} |
| 有效原始 CFO Hz (n/mean/std/abs_max) | {_fmt(cfo.get('count'))} / {_fmt(cfo.get('mean'))} / {_fmt(cfo.get('std'))} / {_fmt(cfo.get('abs_max'))} |
| TX 衰减回读 dB (min/max) | {_fmt(atten.get('min'))} / {_fmt(atten.get('max'))} |
| rx_only_ms 全部 (p50/p95/p99/mean) | {_fmt(rx_all.get('p50'))} / {_fmt(rx_all.get('p95'))} / {_fmt(rx_all.get('p99'))} / {_fmt(rx_all.get('mean'))} |
| rx_only_ms 预热后 id≥1 (p50/p95/p99/mean) | {_fmt(rx_warm.get('p50'))} / {_fmt(rx_warm.get('p95'))} / {_fmt(rx_warm.get('p99'))} / {_fmt(rx_warm.get('mean'))} |
"""
    with (out_dir / "README.md").open("x", encoding="utf-8") as stream:
        stream.write(text)


def run_batch(
    args: Any,
    *,
    driver_path: Path | str | None = None,
    stub_lib_path: Path | str | None = None,
    require_gpu: bool | None = None,
    dsp_backend: str = "auto",
) -> dict[str, Any]:
    """Run a multi-burst SISO batch capture and audit."""
    validate_batch_args(args)
    need_gpu = (args.mode == "coax") if require_gpu is None else bool(require_gpu)
    if need_gpu:
        gpu_device = require_cupy()
        link_mod = _load_link()
        backend = "cupy"
        cupy_version: str | None = str(link_mod.xp.__version__)
    else:
        link_mod = _load_link()
        backend = _backend_name(link_mod)
        if backend == "cupy":
            gpu_device = require_cupy()
            cupy_version = str(link_mod.xp.__version__)
        else:
            gpu_device = "CPU"
            cupy_version = None

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    bursts_root = out_dir / "bursts"
    bursts_root.mkdir()

    t_start = time.monotonic()
    src_commit = source_revision()
    adapter_sha = file_sha256(Path(__file__).resolve())

    link = link_mod.Link(args.direction, audit=True)
    if int(link.fs) != FS_BY_DIRECTION[args.direction]:
        raise RuntimeError(f"unexpected baseband rate {link.fs} for {args.direction}")

    planned_sent = int(args.bursts) * int(args.burst_size)
    coax_settings = (
        {
            "library": str(Path(args.library).resolve()),
            "rf_hz": int(args.rf_hz),
            "tx_channel": int(args.tx_channel),
            "rx_channel": int(args.rx_channel),
            "tx_atten_db": float(args.tx_atten_db),
            "rx_gain_db": float(args.rx_gain_db),
        }
        if args.mode == "coax"
        else None
    )

    all_rows: list[dict[str, Any]] = []
    software_rows: list[dict[str, Any]] = []
    burst_records: list[dict[str, Any]] = []
    aborted = False
    abort_reason: str | None = None
    narrowband_training = args.mode == "coax" or bool(getattr(args, "narrowband_training", False))

    with (out_dir / "rows.jsonl").open("x", encoding="utf-8") as rows_fh:
        for b in range(args.bursts):
            burst_dir = bursts_root / f"b{b:03d}"
            burst_dir.mkdir()
            burst_seed = int(args.seed) + b * int(args.burst_size)
            single_args = _build_single_args(args, burst_seed)
            burst_t0 = time.monotonic()

            tx_sha256: str | None = None
            rx_sha256: str | None = None
            driver_ok = False
            decode_ok = False
            driver_error: str | None = None
            dev: dict[str, Any] = {}
            burst_rows: list[dict[str, Any]] = []
            plan: dict[str, Any] | None = None
            x: np.ndarray | None = None
            timestamps: list[int] | None = None

            try:
                plan = prepare_siso(burst_dir, link, single_args, dsp_backend=dsp_backend)
                narrowband_training = bool(plan.get("narrowband_training", narrowband_training))
                tx_sha256 = plan["tx"]
                capture_siso(
                    burst_dir,
                    plan,
                    single_args,
                    driver_path=driver_path,
                    stub_lib_path=stub_lib_path,
                )
                tx_path = burst_dir / "tx.ci16"
                rx_path = burst_dir / "rx.bin"
                if tx_path.is_file():
                    tx_sha256 = file_sha256(tx_path)
                if rx_path.is_file():
                    rx_sha256 = file_sha256(rx_path)

                _, dev = validate_driver_outputs(burst_dir, plan, single_args)
                x, audit = read_siso_iq(burst_dir, plan, dsp_backend=dsp_backend)
                dev = audit["device"]
                timestamps = audit["timestamps"]
                driver_ok = True

                burst_rows = decode_burst(
                    link,
                    x,
                    plan,
                    burst_dir,
                    burst_index=b,
                    base_seed=int(args.seed),
                    raw_rx_sha256=rx_sha256 or "",
                    shared_coax=(args.mode == "coax"),
                    dsp_backend=dsp_backend,
                )
                decode_ok = True
                for row in burst_rows:
                    rows_fh.write(json.dumps(row, allow_nan=False) + "\n")
                    rows_fh.flush()
                    all_rows.append(row)
                    software_rows.append(
                        {
                            "id": row["id"],
                            "burst": row["burst"],
                            "trial_in_burst": row["trial_in_burst"],
                            "seed": row["seed"],
                            "payload_sha256": row["payload_sha256"],
                            "tx_iq_sha256": row["tx_iq_sha256"],
                            "ok": row["sw_ok"],
                            "state": row["sw_state"],
                            "crc_ok": row["sw_crc_ok"],
                            "tb_exact": row["sw_tb_exact"],
                            "error_bits": row["sw_error_bits"],
                            "compared_bits": row["sw_compared_bits"],
                            "evm_error": row["sw_evm_error"],
                            "evm_ref": row["sw_evm_ref"],
                            "evm_percent": row["sw_evm_percent"],
                        }
                    )
            except Exception as exc:
                driver_error = f"{type(exc).__name__}: {exc}"
                aborted = True
                abort_reason = f"burst {b}: {driver_error}"
                tx_path = burst_dir / "tx.ci16"
                rx_path = burst_dir / "rx.bin"
                if tx_sha256 is None and tx_path.is_file():
                    tx_sha256 = file_sha256(tx_path)
                if rx_sha256 is None and rx_path.is_file():
                    rx_sha256 = file_sha256(rx_path)
                if not dev and (burst_dir / "device.json").is_file():
                    try:
                        dev = _read_json(burst_dir / "device.json")
                    except Exception:
                        dev = {}

            all_trials_clean = (
                len(burst_rows) == args.burst_size
                and all(r["ok"] and r["sw_ok"] for r in burst_rows)
            )
            keep_for_audit = any(
                bool(r.get("reacquired")) or bool(r.get("cfo_fallback")) for r in burst_rows
            )
            burst_ok = driver_ok and decode_ok and not aborted
            raw_kept, deleted_raw = apply_raw_cleanup(
                burst_dir,
                keep_raw=args.keep_raw,
                burst_index=b,
                total_bursts=args.bursts,
                driver_ok=burst_ok,
                all_trials_clean=all_trials_clean,
                keep_for_audit=keep_for_audit,
            )

            burst_evm_err = sum(r["evm_error"] for r in burst_rows if r["evm_error"] is not None)
            burst_evm_ref = sum(r["evm_ref"] for r in burst_rows if r["evm_ref"] is not None)
            burst_evm = (
                100.0 * math.sqrt(burst_evm_err / burst_evm_ref) if burst_evm_ref else None
            )
            burst_rx_ms = [r["rx_only_ms"] for r in burst_rows if r["rx_only_ms"] is not None]
            burst_cfo = [
                abs(r["cfo_hz"])
                for r in burst_rows
                if r["cfo_hz"] is not None and not bool(r.get("cfo_fallback"))
            ]
            burst_rec = {
                "burst": b,
                "seed_start": burst_seed,
                "burst_size": int(args.burst_size),
                "driver_ok": driver_ok,
                "decode_ok": decode_ok,
                "driver_error": driver_error,
                "tx_file": "tx.ci16",
                "rx_file": "rx.bin",
                "tx_sha256": tx_sha256,
                "rx_sha256": rx_sha256,
                "raw_kept": raw_kept,
                "deleted_raw_files": deleted_raw,
                "rx_blocks": dev.get("rx_blocks"),
                "tx_blocks": dev.get("tx_blocks"),
                "num_blocks": dev.get("num_blocks"),
                "dropped_blocks": dev.get("dropped_blocks"),
                "tx_timeout_count": dev.get("tx_timeout_count"),
                "clipped_components": dev.get("clipped_components"),
                "passed": dev.get("passed"),
                "tx_atten_readback_db": dev.get("tx_atten_readback_db"),
                "rx_rate_readback_hz": dev.get("rx_rate_readback_hz"),
                "ok_count": sum(1 for r in burst_rows if r["ok"]),
                "sw_ok_count": sum(1 for r in burst_rows if r["sw_ok"]),
                "timing_slips": sum(1 for r in burst_rows if r.get("reacquired")),
                "cfo_fallbacks": sum(1 for r in burst_rows if r.get("cfo_fallback")),
                "evm_percent": burst_evm,
                "cfo_abs_max_hz": max(burst_cfo) if burst_cfo else None,
                "rx_only_ms_p50": float(np.percentile(burst_rx_ms, 50)) if burst_rx_ms else None,
                "wall_seconds": time.monotonic() - burst_t0,
                "timestamp_first": timestamps[0] if timestamps else None,
                "timestamp_last": timestamps[-1] if timestamps else None,
            }
            write_json(burst_dir / "burst.json", burst_rec)
            burst_records.append(burst_rec)

            del x, timestamps, burst_rows, plan
            gc.collect()
            if aborted:
                break

    wall_seconds = time.monotonic() - t_start
    write_json(out_dir / "software.json", software_rows)

    stats = aggregate_rows(all_rows, burst_records, planned_sent=planned_sent)
    completed_ok = (
        not aborted
        and len(burst_records) == args.bursts
        and stats["sent"] == planned_sent
        and stats["dropped_blocks"] == 0
        and stats["tx_timeouts"] == 0
        and stats["clipped_components"] == 0
    )
    report_status = (
        "passed"
        if (completed_ok and stats["failed"] == 0 and stats["software_failed"] == 0)
        else "failed"
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": report_status,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "created_utc": _utc_now_iso(),
        "mode": args.mode,
        "narrowband_training": narrowband_training,
        "cfo_method": "common_clock_cycle" if args.mode == "coax" else "short_preamble",
        "direction": args.direction,
        "backend": backend,
        "gpu_device": gpu_device,
        "source_commit": src_commit,
        "adapter_sha256": adapter_sha,
        "fs_hz": int(link.fs),
        "rate_hz": int(args.rate),
        "peak": int(args.peak),
        "base_seed": int(args.seed),
        "burst_size": int(args.burst_size),
        "bursts": int(args.bursts),
        "completed_bursts": len(burst_records),
        "keep_raw": args.keep_raw,
        "coax_settings": coax_settings,
        "wall_seconds": wall_seconds,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cupy": cupy_version,
        },
        **stats,
    }
    write_json(out_dir / "report.json", report, overwrite=True)
    _write_group_readme(out_dir, report)
    return report


def _load_group_for_summary(
    batch_root: Path,
    ch: str,
    direction: str,
    *,
    require_cupy_backend: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    group_dir = batch_root / ch / direction
    report_path = group_dir / "report.json"
    rows_path = group_dir / "rows.jsonl"
    if not report_path.is_file() or not rows_path.is_file():
        raise ValueError(f"missing report.json or rows.jsonl in {group_dir}")
    report = _read_json(report_path)
    if require_cupy_backend and report.get("backend") != "cupy":
        raise ValueError(f"{group_dir}: backend must be 'cupy', got {report.get('backend')!r}")
    if report.get("direction") != direction:
        raise ValueError(f"{group_dir}: direction mismatch {report.get('direction')!r} != {direction!r}")
    if report.get("aborted"):
        raise ValueError(f"{group_dir}: run was aborted ({report.get('abort_reason')})")
    if (
        report.get("dropped_blocks") != 0
        or report.get("tx_timeouts") != 0
        or report.get("clipped_components") != 0
    ):
        raise ValueError(
            f"{group_dir}: non-zero driver anomaly "
            f"(dropped={report.get('dropped_blocks')}, timeouts={report.get('tx_timeouts')}, "
            f"clipped={report.get('clipped_components')})"
        )
    if report.get("completed_bursts") != report.get("bursts"):
        raise ValueError(
            f"{group_dir}: incomplete bursts {report.get('completed_bursts')} != {report.get('bursts')}"
        )

    rows = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != report.get("sent") or len(rows) != report.get("planned_sent"):
        raise ValueError(
            f"{group_dir}: row count {len(rows)} != sent={report.get('sent')} "
            f"planned={report.get('planned_sent')}"
        )
    if [r["id"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{group_dir}: trial IDs must be contiguous 0..{len(rows) - 1}")

    burst_records: list[dict[str, Any]] = []
    for b in range(report["bursts"]):
        b_path = group_dir / "bursts" / f"b{b:03d}" / "burst.json"
        if not b_path.is_file():
            raise ValueError(f"{group_dir}: missing burst metadata {b_path}")
        brec = _read_json(b_path)
        if not brec.get("driver_ok"):
            raise ValueError(f"{group_dir}: burst {b} driver_ok is False")
        if not brec.get("tx_sha256") or not brec.get("rx_sha256"):
            raise ValueError(f"{group_dir}: burst {b} missing tx/rx SHA-256")
        burst_records.append(brec)
    return report, rows, burst_records


def summarize_batch(
    batch_root: Path | str,
    *,
    require_cupy_backend: bool = True,
) -> dict[str, Any]:
    """Cross-check and pool the 4 ``GROUPS`` (``ch0/ch1`` x ``pdsch/pusch``)."""
    root = Path(batch_root).resolve()
    summary_json = root / "summary.json"
    summary_md = root / "README.md"
    if summary_json.exists() or summary_md.exists():
        raise FileExistsError(f"summary output already exists in {root}")

    group_reports: dict[str, dict[str, Any]] = {}
    group_rows: dict[str, list[dict[str, Any]]] = {}
    group_bursts: dict[str, list[dict[str, Any]]] = {}
    commits: set[str] = set()
    modes: set[str] = set()
    backends: set[str] = set()

    for ch, direction in GROUPS:
        key = f"{ch}/{direction}"
        rep, rows, brecs = _load_group_for_summary(
            root, ch, direction, require_cupy_backend=require_cupy_backend
        )
        group_reports[key] = rep
        group_rows[key] = rows
        group_bursts[key] = brecs
        commits.add(rep["source_commit"])
        modes.add(rep["mode"])
        backends.add(rep["backend"])

    if len(commits) != 1:
        raise ValueError(f"source_commit mismatch across groups: {sorted(commits)}")
    if len(modes) != 1:
        raise ValueError(f"capture mode mismatch across groups: {sorted(modes)}")
    if len(backends) != 1:
        raise ValueError(f"backend mismatch across groups: {sorted(backends)}")

    all_rows = [r for key in (f"{c}/{d}" for c, d in GROUPS) for r in group_rows[key]]
    all_bursts = [b for key in (f"{c}/{d}" for c, d in GROUPS) for b in group_bursts[key]]
    payload_counts = Counter(r["payload_sha256"] for r in all_rows)
    seed_counts = Counter(r["seed"] for r in all_rows)
    dup_payloads = sum(c - 1 for c in payload_counts.values() if c > 1)
    dup_seeds = sum(c - 1 for c in seed_counts.values() if c > 1)

    by_direction: dict[str, Any] = {}
    for direction in ("pdsch", "pusch"):
        d_rows = group_rows[f"ch0/{direction}"] + group_rows[f"ch1/{direction}"]
        d_bursts = group_bursts[f"ch0/{direction}"] + group_bursts[f"ch1/{direction}"]
        by_direction[direction] = aggregate_rows(d_rows, d_bursts)

    overall = aggregate_rows(all_rows, all_bursts)
    warnings: list[str] = []
    if dup_payloads:
        warnings.append(f"{dup_payloads} duplicate payload_sha256 across the 4 groups")
    if dup_seeds:
        warnings.append(f"{dup_seeds} duplicate seeds across the 4 groups")

    backend = next(iter(backends))
    summary: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": _utc_now_iso(),
        "mode": next(iter(modes)),
        "backend": backend,
        "source_commit": next(iter(commits)),
        "total_distinct_payloads": len(payload_counts),
        "total_distinct_seeds": len(seed_counts),
        "payloads_all_unique": dup_payloads == 0,
        "seeds_all_unique": dup_seeds == 0,
        "duplicate_payload_count": dup_payloads,
        "duplicate_seed_count": dup_seeds,
        "warnings": warnings,
        "groups": {
            key: {
                "status": rep["status"],
                "mode": rep["mode"],
                "direction": rep["direction"],
                "backend": rep["backend"],
                "source_commit": rep["source_commit"],
                "coax_settings": rep["coax_settings"],
                "narrowband_training": rep.get("narrowband_training", False),
                "timing_slips": rep.get("timing_slips", 0),
                "cfo_fallbacks": rep.get("cfo_fallbacks", 0),
                "wall_seconds": rep["wall_seconds"],
                **{
                    k: rep[k]
                    for k in (
                        "sent",
                        "planned_sent",
                        "distinct_payloads",
                        "distinct_seeds",
                        "bursts",
                        "completed_bursts",
                        "dma_blocks",
                        "dropped_blocks",
                        "tx_timeouts",
                        "clipped_components",
                        "software_passed",
                        "software_failed",
                        "synchronized",
                        "complete_output",
                        "crc_pass",
                        "crc_failed",
                        "tb_exact",
                        "undetected_errors",
                        "missing",
                        "both_pass",
                        "failed",
                        "pre_error_bits",
                        "pre_compared_bits",
                        "pre_ber",
                        "error_bits",
                        "compared_bits",
                        "ber",
                        "bler",
                        "wilson_95_ci",
                        "evm_percent",
                        "evm_blocks",
                        "evm_tb_percent",
                        "cfo_hz",
                        "corr",
                        "cycle_correlation",
                        "tx_atten_readback_db",
                        "rx_rate_readback_hz",
                        "rx_only_ms",
                    )
                },
            }
            for key, rep in group_reports.items()
        },
        "pooled_by_direction": by_direction,
        "overall": overall,
    }
    write_json(summary_json, summary)

    mode_label = "同轴实采 (coax)" if summary["mode"] == "coax" else "桌面模拟设备 (stub，非实机结论)"
    lines = [
        f"# 大样本 SISO 汇总 · {mode_label} · {backend}",
        "",
        f"- 基线提交: `{summary['source_commit'][:12]}`",
        f"- 总 TB: {overall['sent']}，独立载荷: {summary['total_distinct_payloads']} (`all_unique={summary['payloads_all_unique']}`)，独立 seed: {summary['total_distinct_seeds']} (`all_unique={summary['seeds_all_unique']}`)",
        f"- DMA 块: {overall['dma_blocks']}，丢块: {overall['dropped_blocks']}，TX 超时: {overall['tx_timeouts']}，削波: {overall['clipped_components']}，重捕: {overall['timing_slips']}，CFO 回退: {overall['cfo_fallbacks']}",
        "",
        "| 组 / 汇总 | 计划 | 同步 | 重捕 | CFO回退 | CRC 通过 | TB 一致 | 双通过 | 失败 | 译码前 BER | 译码后 BER | BLER | Wilson 95% CI | RMS EVM % | rx_p50 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]

    def _row_line(label: str, s: dict[str, Any]) -> str:
        rx_p50 = ((s.get("rx_only_ms") or {}).get("all") or {}).get("p50")
        return (
            f"| {label} | {s['sent']} | {s['synchronized']} | {s.get('timing_slips', 0)} | "
            f"{s.get('cfo_fallbacks', 0)} | {s['crc_pass']} | "
            f"{s['tb_exact']} | {s['both_pass']} | {s['failed']} | {_fmt(s['pre_ber'])} | "
            f"{_fmt(s['ber'])} | {_fmt(s['bler'])} | {_fmt_ci(s['wilson_95_ci'])} | "
            f"{_fmt(s['evm_percent'])} | {_fmt(rx_p50, 4)} |"
        )

    for key in (f"{c}/{d}" for c, d in GROUPS):
        lines.append(_row_line(f"[{key}](./{key}/README.md)", summary["groups"][key]))
    lines.append(_row_line("**PDSCH 合计**", by_direction["pdsch"]))
    lines.append(_row_line("**PUSCH 合计**", by_direction["pusch"]))
    lines.append(_row_line("**总计**", overall))
    if warnings:
        lines.extend(["", "## 提示", *[f"- {w}" for w in warnings]])
    if summary["mode"] == "stub":
        lines.extend(["", "> 桌面模拟设备回环数据仅供流程干跑，不得作为实机射频结论。"])
    lines.append("")
    with summary_md.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    return summary


def run_stream_sweep(
    out_root: Path | str,
    *,
    mode: str = "coax",
    direction: str = "pdsch",
    rate: int = 245_760_000,
    peak: int = 16000,
    count: int = 4,
    seed: int = 9000,
    library: Path | str | None = None,
    rf_hz: int | None = None,
    tx_channel: int | None = None,
    rx_channel: int | None = None,
    tx_atten_db: float | None = None,
    rx_gain_db: float | None = None,
    confirm_coax: bool = False,
    sweeps: Sequence[tuple[str, Sequence[tuple[int, int]]]] | None = None,
    driver_path: Path | str | None = None,
    stub_lib_path: Path | str | None = None,
    dsp_backend: str = "auto",
) -> dict[str, Any]:
    """Execute RFC-0008 §4.1 pool/prefill sweeps with ``BLOCK_LOG`` and continuity audits."""
    root = Path(out_root).resolve()
    eff_sweeps = (
        (("sweep_1", STREAM_SWEEP_1), ("sweep_2", STREAM_SWEEP_2))
        if sweeps is None
        else tuple((name, list(pts)) for name, pts in sweeps)
    )
    block_size_bytes = continuity.HEADER_BYTES + 4 * (rate // 2000)

    # Validate every sweep point upfront before creating files or invoking driver.
    for _, pts in eff_sweeps:
        for prefill_blocks, pool_blocks in pts:
            validate_stream_config(pool_blocks, prefill_blocks, block_size_bytes=block_size_bytes)
            validate_siso_capture_args(
                mode,
                direction=direction,
                rate=rate,
                count=count,
                peak=peak,
                tx_channel=tx_channel,
                rx_channel=rx_channel,
                rf_hz=rf_hz,
                tx_atten_db=tx_atten_db,
                rx_gain_db=rx_gain_db,
                library=library,
                confirm_coax=confirm_coax,
                narrowband_training=(mode == "coax"),
                pool_blocks=pool_blocks,
                prefill_blocks=prefill_blocks,
            )

    root.mkdir(parents=True, exist_ok=False)
    link_mod = _load_link()
    link = link_mod.Link(direction, audit=True)
    m = rate // 2000
    results: list[dict[str, Any]] = []
    pt_idx = 0
    for sweep_name, pts in eff_sweeps:
        for prefill_blocks, pool_blocks in pts:
            sub = root / f"{sweep_name}-pf{prefill_blocks}-p{pool_blocks}"
            sub.mkdir()
            ns = argparse.Namespace(
                mode=mode,
                direction=direction,
                rate=rate,
                peak=peak,
                count=count,
                seed=seed + pt_idx * count,
                narrowband_training=(mode == "coax"),
                confirm_ota_ism=False,
                confirm_coax=confirm_coax if mode == "coax" else False,
                library=Path(library) if library is not None else None,
                rf_hz=rf_hz,
                tx_channel=tx_channel,
                rx_channel=rx_channel,
                tx_atten_db=tx_atten_db,
                rx_gain_db=rx_gain_db,
                backoff_db=0.0,
                pool_blocks=pool_blocks,
                prefill_blocks=prefill_blocks,
            )
            plan = prepare_siso(sub, link, ns, dsp_backend=dsp_backend)
            capture_siso(
                sub,
                plan,
                ns,
                driver_path=driver_path,
                stub_lib_path=stub_lib_path,
                enable_block_log=True,
            )
            _, audit = read_siso_iq(sub, plan, dsp_backend=dsp_backend)
            block_log_path = sub / "blocks.jsonl"
            block_log_summary = (
                continuity.parse_block_log(block_log_path, block_samples=m)
                if block_log_path.is_file()
                else None
            )
            results.append(
                {
                    "sweep": sweep_name,
                    "prefill_blocks": prefill_blocks,
                    "pool_blocks": pool_blocks,
                    "buffer_bytes": pool_blocks * block_size_bytes,
                    "folder": str(sub.name),
                    "rx_continuity": audit["rx_audit"]["continuity"],
                    "block_log": block_log_summary,
                }
            )
            pt_idx += 1

    summary = {
        "schema_version": 1,
        "created_utc": _utc_now_iso(),
        "mode": mode,
        "direction": direction,
        "rate_hz": rate,
        "block_size_bytes": block_size_bytes,
        "points": results,
    }
    write_json(root / "sweep_summary.json", summary)
    return summary


def summarize_paired_backends(root: Path | str) -> dict[str, Any]:
    """Cross-check identical raw and synchronized IQ across NumPy and CuPy reports."""
    base = Path(root).resolve()
    lines: list[str] = []
    modes: set[str] = set()
    summary_dirs: dict[str, Any] = {}

    for direction in ("pdsch", "pusch"):
        folder = base / direction
        plan = _read_json(folder / "plan.json")
        signatures: list[tuple[str, list[str | None]]] = []
        dir_reports: dict[str, dict[str, Any]] = {}
        for backend in ("numpy", "cupy"):
            sub = folder / backend
            r = _read_json(sub / "report.json")
            rows = [
                json.loads(line)
                for line in (sub / "rows.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if (
                r["backend"] != backend
                or r["direction"] != direction
                or [row["id"] for row in rows] != list(range(plan["count"]))
                or [row["payload"] for row in rows] != [ref["payload"] for ref in plan["refs"]]
            ):
                raise ValueError(f"trial mismatch for {direction}/{backend}")
            modes.add(r["mode"])
            signatures.append((r["rx_sha256"], [row.get("iq") for row in rows]))
            dir_reports[backend] = {
                "sent": r["sent"],
                "failed": r["failed"],
                "synchronized": r["synchronized"],
                "crc_pass": r["crc_pass"],
                "tb_exact": r["tb_exact"],
                "error_bits": r["error_bits"],
                "compared_bits": r["compared_bits"],
                "pre_ber": r["pre_ber"],
                "ber": r["ber"],
                "bler": r["bler"],
                "evm_percent": r["evm_percent"],
                "rx_sha256": r["rx_sha256"],
            }
            lines.append(
                f"| [{direction.upper()}](./{direction}/{backend}/README.md) | {backend} | "
                f"{r['software']['failed']} | {r['sent']} | {r['synchronized']} | "
                f"{r['crc_pass']} | {r['tb_exact']} | {r['error_bits']}/{r['compared_bits']} | "
                f"{_fmt(r['pre_ber'])} | {_fmt(r['ber'])} | {_fmt(r['bler'])} | {_fmt(r['evm_percent'])} |"
            )
        if signatures[0] != signatures[1]:
            raise ValueError(
                f"{direction}: backends did not replay identical raw and synchronized IQ"
            )
        summary_dirs[direction] = dir_reports

    if len(modes) != 1:
        raise ValueError(f"mixed capture modes: {sorted(modes)}")
    mode = next(iter(modes))
    title = {
        "stub": "桌面模拟设备回环，未经真实射频",
        "coax": "同轴采集",
        "ota-ism": "跨天线空口采集",
    }[mode]
    readme_path = base / "README.md"
    with readme_path.open("x", encoding="utf-8") as stream:
        stream.write(
            f"""# srsran-cupy 离线 SISO · {title}

按方向逐项核对两端原始采集文件与同步后 IQ 的 SHA-256。每个方向只计一个周期的独立载荷，两端共享样本。软件对照采用单位信道。

| 方向 | 接收端 | 软件错块 | 计划 | 同步 | CRC 通过 | TB 一致 | 错位/比较位 | 译码前 BER | 译码后 BER | BLER | RMS EVM % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
        )
        stream.write("\n".join(lines) + "\n")
        stream.write(
            "\n每组配置见 plan.json，设备请求值见 capture.json，驱动计数见 device.json。逐块证据见各端 rows.jsonl。小样本只验证接口与恢复，不能推断射频可靠性。\n"
        )
    return {
        "mode": mode,
        "directions": summary_dirs,
        "verified_identical_iq": True,
        "readme_path": str(readme_path),
    }
