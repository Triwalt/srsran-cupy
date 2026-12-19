"""Offline registration, acceptance and projection contracts."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from adapters import channel_estimation, channel_processors, modulation, precoding
from ci_summary import publish
from comparison import compare
from module_manifest import BACKENDS, coverage, parse
import orin_ci
import preflight
from records import provenance, summary, write_csv
from pytest_gate import Audit
from registry import MODULES, PYTEST_ONLY, folder_ids, required_ids

SHA = "a" * 40


def manifest():
    return json.loads((ROOT / "tools/modules.json").read_bytes())


@pytest.mark.parametrize("problem", ["empty", "duplicate", "unknown", "overlap", "alias", "path",
                                     "shared_vectors", "ops", "no_workload", "version", "cycle",
                                     "extra", "dependency", "package", "oversized", "duplicate_key"])
def test_invalid_registry(problem):
    data = manifest()
    table = data["registered"]
    first = table["group3"]
    if problem == "empty":
        table.clear()
    elif problem == "duplicate":
        table["group2"] = first
    elif problem == "unknown":
        table["group10"] = table.pop("group3")
    elif problem == "overlap":
        data["pytest_only"]["group3"] = dict(folder="other", package="other")
    elif problem == "alias":
        first["folder"] = "sequences"
    elif problem == "path":
        first["folder"] = "../common"
    elif problem == "shared_vectors":
        first["vectors"] = table["group4"]["vectors"]
    elif problem == "ops":
        first["operations"] = True
    elif problem == "no_workload":
        first.update(operations=0, cpp=True)
    elif problem == "version":
        data["version"] = True
    elif problem == "cycle":
        first["dependencies"] = ["group3"]
    elif problem == "extra":
        first["command"] = "do not run"
    elif problem == "dependency":
        first["dependencies"] = ["group0"]
    elif problem == "package":
        first["package"] = "../lower_phy"
    raw = json.dumps(data).encode()
    if problem == "oversized":
        raw += b" " * 32768
    if problem == "duplicate_key":
        raw = b'{"version":1,' + raw[1:]
    with pytest.raises(ValueError):
        parse(raw)


@pytest.mark.parametrize("ids", [[], ["a"], ["tests/a/test_a.py::b"] * 2,
                                 ["tests/a/test_a.py::b", "tests/a/test_a.py::a"]])
def test_invalid_coverage(ids):
    with pytest.raises(ValueError):
        coverage(json.dumps(ids).encode(), "a")


@pytest.mark.parametrize("backend", BACKENDS)
def test_pending_and_registered_gate(backend, monkeypatch):
    data = manifest()
    # Model a future transition without depending on the live list of groups.
    data["registered"] = {"group3": data["registered"]["group3"]}
    data["pytest_only"] = {"group2": dict(folder="modulation", package="modulation")}
    specs, pending = parse(json.dumps(data).encode())
    monkeypatch.setattr(preflight, "MODULES", specs)
    monkeypatch.setattr(preflight, "PYTEST_ONLY", pending)
    ids = [i for spec in specs.values() for i in required_ids(ROOT, spec, backend)]
    ids.extend(folder_ids(ROOT, "integration", backend))
    ids.extend(folder_ids(ROOT, "common", backend))
    with pytest.raises(ValueError, match="pytest-only"):
        preflight.check_selection(ROOT, ids, backend)
    ids.append("tests/modulation/test_public.py::test_public")
    preflight.check_selection(ROOT, ids, backend)
    with pytest.raises(ValueError, match="Undeclared"):
        preflight.check_selection(ROOT, [*ids, "tests/unregistered/extra_test.py::test_new"], backend)
    ids.append("tests/lower_phy/test_new.py::test_addition")
    preflight.check_selection(ROOT, ids, backend)
    with pytest.raises(ValueError, match="coverage"):
        preflight.check_selection(ROOT, ids[1:], backend)


@pytest.mark.parametrize("groups", ["347", "3467", "346789", "3456789", "23456789"])
def test_summary_matrix(tmp_path, groups):
    names = ["group" + g for g in groups]
    rows = [dict(suite=n, backend=b, total=1, passed=1, ok=True)
            for n in ["pytest", *names] for b in BACKENDS]
    data = dict(sha=SHA, rows=rows, ok=True, modules=["group2"])
    pending = [] if "2" in groups else ["group2"]
    assert publish(data, SHA, names, tmp_path, pending=pending)
    cleaned = json.loads((tmp_path / "summary.json").read_bytes())
    assert len(cleaned["rows"]) == 2 * (len(names) + 1)
    assert cleaned.get("pytest_only", []) == pending
    assert "modules" not in cleaned
    if "9" in groups:
        assert cleaned["stage_replay"] == "not_run"
    counts = {name: dict(numpy=1, cupy=1) for name in names}
    counts[names[0]]["cupy"] += 1
    with pytest.raises(ValueError):
        publish(data, SHA, names, tmp_path, counts=counts)
    for field in ("failed", "errors", "skipped", "xfailed", "xpassed", "ok"):
        with pytest.raises(ValueError):
            publish(dict(data, rows=[dict(rows[0], **{field: 1}), *rows[1:]]), SHA, names, tmp_path)


def test_failed_preflight_stops_before_heavy_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(orin_ci, "ROOT", tmp_path)
    monkeypatch.setattr(orin_ci, "OUTPUT", tmp_path / "out")
    monkeypatch.setattr(orin_ci.subprocess, "check_output", lambda *a, **kw: SHA)
    calls = []
    monkeypatch.setattr(orin_ci, "run", lambda log, *a, **kw: calls.append(log))
    assert not orin_ci.verify(SHA)
    assert calls == ["preflight.log"]
    assert (orin_ci.OUTPUT / "preflight-failed.json").is_file()
    assert not (orin_ci.OUTPUT / "public").exists()


def test_inner_coverage_required():
    for adapter in (precoding, channel_processors):
        with pytest.raises(ValueError):
            adapter.check(SimpleNamespace(stdout=[], selected=[]), {})


def test_correctness_only_dual():
    info = dict(status="PASS", module="group8", run="id", framework_sha256="x",
                tests=dict(unit="pytest", total=53), source={"sha256": "s"}, vectors={"sha256": "v"},
                options=dict(no_bench=False, repeats=1, warmup=1), benchmark="unavailable")
    cpu, gpu = [dict(info, backend=b) for b in BACKENDS]
    assert compare(cpu, gpu) == []
    with pytest.raises(ValueError):
        compare(cpu, dict(gpu, benchmark="PASS"))


def test_mixed_native_and_correctness_reports(tmp_path):
    info = dict(status="PASS", requested="numpy", backend="numpy",
                options=dict(no_bench=False, repeats=1, warmup=1))
    pair = dict(module="group3", files={"numpy": "numpy.json"}, status="PASS", timings=[])
    summary(tmp_path, [dict(info, module="group3"), dict(info, module="group8", benchmark="unavailable")], [pair])
    report = (tmp_path / "report.md").read_text()
    assert "group8/results.json" in report and "group3/numpy.json" in report
    assert "unavailable" in report
    path = tmp_path / "mixed.csv"
    write_csv(path, [{"cpu_ms": 2}, {"cpu_ms": 1, "cpp_ms": 4}])
    with path.open(encoding="utf-8-sig") as stream:
        assert list(csv.DictReader(stream))[1]["cpp_ms"] == "4"


def test_runtime_table_scope():
    ldpc = provenance(ROOT, MODULES["group6"])["source"]["files"]
    coding = provenance(ROOT, MODULES["group7"])["source"]["files"]
    processors = provenance(ROOT, MODULES["group9"])["source"]["files"]
    assert "src/srsran_cupy/channel_coding/ldpc/_tables.json" in ldpc
    assert all("/ldpc/" not in f for f in coding)
    assert "src/srsran_cupy/channel_coding/crc.py" in ldpc.keys() & processors.keys()
    assert "src/srsran_cupy/channel_processors/_coding/_coding_tables.json" in processors
    assert "src/srsran_cupy/channel_processors/_ul_low_papr.json" in processors


def test_declared_integration_sources(tmp_path, monkeypatch):
    # Only change synthetic files. A shared link must affect all its owners.
    monkeypatch.setattr("registry.inventory", lambda root, spec: {})
    (tmp_path / "pyproject.toml").write_text("")
    folder = tmp_path / "tests/integration"
    folder.mkdir(parents=True)
    for spec in MODULES.values():
        for link in spec.integration:
            (folder / f"{link}.py").write_text("original")

    def sources():
        return {name: provenance(tmp_path, spec)["source"] for name, spec in MODULES.items()}

    before = sources()
    for name, spec in MODULES.items():
        assert set(before[name]["files"]) == {f"tests/integration/{link}.py" for link in spec.integration}
    shared = folder / "test_modulation_link.py"
    shared.write_text("changed")
    changed = sources()
    affected = {k for k in MODULES if before[k]["sha256"] != changed[k]["sha256"]}
    assert affected == {"group2", "group4", "group5", "group8"}
    shared.unlink()
    with pytest.raises(ValueError, match="integration file"):
        sources()


def test_missing_adapter_preflight(tmp_path):
    (tmp_path / "tools/adapters").mkdir(parents=True)
    with pytest.raises(ValueError, match="adapters"):
        preflight.check_files(tmp_path)


def test_full_evidence_is_not_a_registration(tmp_path):
    data = dict(sha=SHA, ok=True, rows=[
        dict(suite="pytest", backend=b, total=20, passed=20, ok=True) for b in BACKENDS
    ])
    with pytest.raises(ValueError, match="Missing"):
        publish(data, SHA, ["group3"], tmp_path)
    with pytest.raises(ValueError, match="Malformed"):
        publish(dict(data, skipped=1), SHA, ["group3"], tmp_path)


def test_equalizer_cases_are_bound_to_parameters():
    node = "tests/channel_estimation/test_equalization_vectors.py::test_official_equalizer_vectors[case_def0]"
    case = (12, 1, 1, 1.2094, 1.0, "MMSE", 0)
    item = SimpleNamespace(nodeid=node, callspec=SimpleNamespace(params={"case_def": case}))
    audit = Audit(channel_estimation.PARAMETER)
    audit.pytest_collection_finish(SimpleNamespace(items=[item]))
    assert audit.parameters == {node: case}
    with pytest.raises(ValueError, match="Equalizer parameters"):
        channel_estimation.check(audit, {})


def test_mapper_parameters_and_archives():
    expected = modulation.expected_parameters()
    assert len(expected) == 80
    audit = Audit(modulation.PARAMETER)
    items = []
    for node, (index, size, name, qm) in expected.items():
        scheme = SimpleNamespace(name=name, bits_per_symbol=qm)
        case = SimpleNamespace(index=index, nsymbols=size, scheme=scheme)
        items.append(SimpleNamespace(nodeid=node, callspec=SimpleNamespace(params={"case": case})))
    audit.pytest_collection_finish(SimpleNamespace(items=items))
    result = {"tests": {}}
    modulation.check(audit, result)
    assert result["tests"]["coverage"]["members"] == 68
    # Preserve all node IDs and the count, but substitute a different official input.
    nodes = list(expected)
    audit.parameters[nodes[0]] = audit.parameters[nodes[-1]]
    with pytest.raises(ValueError, match="Mapper parameters"):
        modulation.check(audit, result)


def test_lower_phy_core():
    cpu, gpu = (set(required_ids(ROOT, MODULES["group3"], b)) for b in BACKENDS)
    channel = {node for node in cpu if node.startswith("tests/lower_phy/test_channel.py::")}
    assert len(cpu) == 53 and len(channel) == 39
    assert "tests/lower_phy/test_channel.py::test_no_cublas_path" in channel
    assert cpu < gpu
    assert gpu - cpu == {
        "tests/lower_phy/test_ofdm.py::TestOFDM::test_no_host_table_upload_on_warm_path",
        "tests/lower_phy/test_ofdm.py::TestOFDM::test_stream_workspace_isolation",
    }


def test_modulation_registration():
    spec = MODULES["group2"]
    assert not spec.operations and not spec.cpp
    assert "group2" not in PYTEST_ONLY and spec.dependencies == ("group4",)
    for group in ("group2", "group4", "group5", "group8"):
        assert "test_modulation_link" in MODULES[group].integration
    cpu, gpu = (set(required_ids(ROOT, spec, b)) for b in BACKENDS)
    assert len(cpu) == 1682
    assert len(gpu) == 1691
    prefix = "tests/modulation/test_public.py::test_"
    schemes = ("PI_2_BPSK", "BPSK", "QPSK", "QAM16", "QAM64", "QAM256")
    lengths = (8192, 8193, 10003)
    invalid = ("bits_per_thread-16", "bits_per_thread-64", "max_jump_pow2-0", "register_bits-32")
    shared = {f"{prefix}gold_generator_rejects_specs_the_kernels_cannot_honour[{case}]" for case in invalid}
    shared.update(f"{prefix}scrambler_paths_cover_full_length[{n}]" for n in lengths)
    shared.add(f"{prefix}llr_quantization_rounds_half_to_even_pending_issue1_q3")
    gpu_only = {f"{prefix}gpu_kernels_match_host_reference[ModulationScheme.{name}]" for name in schemes}
    gpu_only.update(f"{prefix}gpu_scrambler_paths_overwrite_reused_buffers[{n}]" for n in lengths)
    assert shared <= cpu < gpu
    assert gpu - cpu == gpu_only
    assert modulation.expected_parameters().keys() <= cpu


def test_group5_registration(tmp_path):
    spec = MODULES["group5"]
    assert not spec.operations and not spec.cpp
    assert "group5" not in PYTEST_ONLY
    assert "test_precoding_equalization" in spec.integration
    assert "test_precoding_equalization" in MODULES["group8"].integration
    counts = {name: {b: len(required_ids(ROOT, module, b)) for b in BACKENDS}
              for name, module in MODULES.items()}
    assert counts["group5"] == {"numpy": 137, "cupy": 137}
    rows = [dict(suite=name, backend=b, passed=n, total=n, ok=True)
            for name, pair in counts.items() for b, n in pair.items()]
    for b in BACKENDS:
        total = sum(pair[b] for pair in counts.values())
        rows.append(dict(suite="pytest", backend=b, passed=total, total=total, ok=True))
    data = dict(sha=SHA, rows=rows, ok=True)
    assert publish(data, SHA, MODULES, tmp_path, counts=counts)
    summary = (tmp_path / "summary.md").read_text()
    for b in BACKENDS:
        count = counts["group2"][b]
        assert f"| group2 | {b} | PASS | {count}/{count} |" in summary
        assert f"| group5 | {b} | PASS | 137/137 |" in summary
    for group in ("group2", "group5"):
        with pytest.raises(ValueError, match="Missing"):
            publish(dict(data, rows=[r for r in rows if r["suite"] != group]), SHA, MODULES, tmp_path)


def test_group5_attribution_is_pinned(tmp_path):
    from registry import inventory

    module = MODULES["group5"]
    info = inventory(ROOT, module)
    notice = "tests/vectors/channel_estimation/NOTICE.md"
    assert notice in info["files"]
    # A synthetic data inventory must still account for the separately pinned notice.
    folder = tmp_path / "tests/vectors/channel_estimation"
    folder.mkdir(parents=True)
    (folder / "test.dat").write_bytes(b"")
    row = dict(path="tests/vectors/channel_estimation/test.dat", bytes=0,
               sha256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    folder.with_suffix(".json").write_text(json.dumps({"files": [row]}))
    with pytest.raises(ValueError, match="Vector inventory mismatch"):
        inventory(tmp_path, module)
