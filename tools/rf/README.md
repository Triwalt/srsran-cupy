# Offline RF Loopback & Audit Tools (`tools/rf/`)

Pure-NumPy (with optional CuPy acceleration) offline RF capture, synchronization, replay, and auditing toolkit for SISO and 2×2 MIMO coax / OTA validation under RFC-0008. No SciPy dependency and no top-level CuPy or `srsran_cupy` imports.

## Architecture

| Component | Role |
| --- | --- |
| `dsp.py` | Pure-NumPy / optional-CuPy replacements for `firwin`, `oaconvolve`, `correlate`, `resample_poly`, plus RFC-0008 filter/decimation audit metadata. |
| `continuity.py` | DMA block header parsing, wrap-aware sequence/timestamp continuity checks, startup vs. business-window separation, dual-port slab alignment, and `BLOCK_LOG` parser. |
| `bhsdr_ctypes.py` | `ctypes` wrapper for Chip-0 coax (`mask=0x3`) and Chip-1 OTA (`mask=0xC`) 2×2 capture, RX-only passive PSD scanning, SIGTERM-protected teardown, and desktop DMA slab simulation. |
| `framing.py` | Deterministic narrowband/wideband preamble markers, UL search bandpass filtering, parabolic peak interpolation, SISO burst acquisition, and shared-origin 2×2 MIMO burst acquisition. |
| `siso.py` | Single-burst SISO prepare/capture/replay, multi-burst batches, pool/prefill stream sweeps, and paired NumPy/CuPy IQ-identity summaries. |
| `mimo.py` | Stage 1 dual-channel probe, Stage 2 dual-layer PDSCH / PUSCH (TPMI 0/1) burst framing/decoding/replay/summarization, and randomized 2×2 OTA backoff matrix sweep + Wilson/bootstrap evaluation. |
| `cli.py` / `__main__.py` | Unified lazy-loading `python -m tools.rf` CLI exposing all subcommands without eager GPU initialization. |
| `c_loopback/` | C11 single-channel capture driver (`rfai_loopback.c`) and desktop stub shared library (`stub_bhsdr.c`). |

## Building & Testing `c_loopback`

Run from the repository root (build artifacts are written outside `tools/rf/c_loopback/` to `build/rf_c_loopback/` by default):

```bash
make -C tools/rf/c_loopback host test-stub test-asan
```

To build only the target collector without the stub library:

```bash
make -C tools/rf/c_loopback orin
```

## CLI Usage Examples

Inspect available commands (does not import CuPy, SciPy, or `srsran_cupy`):

```bash
python -m tools.rf --help
```

### SISO (`stub`, `coax`, `ota-ism`, batches, sweeps)

```bash
# Desktop stub loopback (no RF hardware required)
SRSRAN_CUPY_BACKEND=numpy python -m tools.rf siso stub \
  --direction pdsch --out-dir artifacts/rf-siso-stub --count 4 --seed 1000

# Replay an existing capture under another backend
SRSRAN_CUPY_BACKEND=cupy python -m tools.rf siso replay \
  --folder artifacts/rf-siso-stub --out-dir artifacts/rf-siso-replay-gpu

# Coax capture (requires explicit confirmation, vendor library, and 25 dB TX attenuation)
SRSRAN_CUPY_BACKEND=cupy python -m tools.rf siso coax \
  --direction pdsch --out-dir artifacts/rf-siso-coax \
  --library "$BHSDR_LIB" --rf-hz 2450000000 \
  --tx-channel 0 --rx-channel 0 --tx-atten-db 25.0 --rx-gain-db 26.0 \
  --confirm-coax

# OTA 2.4 GHz ISM capture (opposite ports 2/3, ISM band-edge guarded)
SRSRAN_CUPY_BACKEND=cupy python -m tools.rf siso ota-ism \
  --direction pdsch --out-dir artifacts/rf-siso-ota \
  --library "$BHSDR_LIB" --rf-hz 2450000000 \
  --tx-channel 2 --rx-channel 3 --tx-atten-db 10.0 --rx-gain-db 26.0 \
  --confirm-ota-ism

# Multi-burst batch & pool/prefill stream sweep
SRSRAN_CUPY_BACKEND=numpy python -m tools.rf siso-batch run \
  --mode stub --direction pdsch --out-dir artifacts/rf-siso-batch --bursts 2 --burst-size 4
SRSRAN_CUPY_BACKEND=numpy python -m tools.rf siso-batch stream-sweep \
  --mode stub --direction pdsch --out-dir artifacts/rf-stream-sweep
python -m tools.rf siso-summarize --root artifacts/rf-siso-paired
```

### 2×2 MIMO (`mimo-probe`, `mimo-run`, `replay`, `mimo-ota-sweep`)

```bash
# Stage 1 dual-channel probe (desktop simulation)
SRSRAN_CUPY_BACKEND=numpy python -m tools.rf mimo-probe sim \
  --direction pdsch --out-dir artifacts/rf-mimo-probe-pdsch

# Stage 2 dual-layer MIMO burst (sim mode: pdsch, pusch_tpmi0, pusch_tpmi1, or all)
SRSRAN_CUPY_BACKEND=numpy python -m tools.rf mimo-run sim \
  --config pdsch --out-dir artifacts/rf-mimo-pdsch

# Cross-backend exact-IQ replay and batch summary
SRSRAN_CUPY_BACKEND=cupy python -m tools.rf mimo-run replay \
  --run-dir artifacts/rf-mimo-pdsch --out-dir artifacts/rf-mimo-pdsch-replay
python -m tools.rf mimo-run summarize --batch-root artifacts/rf-mimo-batch

# Randomized 2x2 OTA backoff matrix sweep and evaluator (mode=sim supported for dry runs)
SRSRAN_CUPY_BACKEND=cupy python -m tools.rf mimo-ota-sweep formal \
  --matrix matrix.json --out-dir artifacts/rf-ota-matrix \
  --mode ota --lib-path "$BHSDR_LIB" --confirm-ota-mimo
python -m tools.rf mimo-ota-sweep evaluate \
  --root artifacts/rf-ota-matrix --verify-board-files
```

### Passive RX-Only Spectrum Scan

```bash
python -m tools.rf passive-scan coax \
  --out-dir artifacts/rf-scan-coax --lo-hz 2450000000 --gain-db 26.0 \
  --lib-path "$BHSDR_LIB" --confirm-coax-mimo
python -m tools.rf passive-scan ota \
  --out-dir artifacts/rf-scan-ota --lo-hz 2450000000 --gain-db 26.0 \
  --lib-path "$BHSDR_LIB" --confirm-ota-mimo
```

## Safety Guardrails

- **Explicit confirmation flags**: Live RF operations refuse to start unless the matching flag is set (`--confirm-coax`, `--confirm-ota-ism`, `--confirm-coax-mimo`, or `--confirm-ota-mimo`). Hardware confirmation flags are rejected in `stub`/`sim` modes.
- **Profile limits**: Coax modes lock TX attenuation to `25.0 dB`. OTA modes enforce `10.0–25.0 dB` TX attenuation, `0.0–27.0 dB` RX gain, CI16 peak caps (`<= 20000` for 2×2 profiles), and 2.4 GHz ISM band edges (`2400–2483.5 MHz` accounting for occupied waveform bandwidth).
- **Exclusive device access**: Dual-channel capture and passive scan check that `/dev/xdma*` nodes are free before opening hardware and restore safe TX attenuation + close handles on teardown (including `SIGTERM`).
- **No baked-in library path**: Vendor RF libraries must be supplied explicitly via `--library` / `--lib-path` (or `BHSDR_LIB` / `LIB`).
- **No silent GPU fallback**: Explicit `SRSRAN_CUPY_BACKEND=cupy` fails immediately if CUDA/CuPy is unavailable.
- **Dynamic revision tracking**: Runs read `git rev-parse HEAD` dynamically from the active checkout (optionally pinned via `--expected-revision`) without hardcoded commit SHAs.
