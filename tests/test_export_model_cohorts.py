import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch

import scripts.export_model_cohorts_hf as exporter
from scripts.export_model_cohorts_hf import (
    _load_validation_reference,
    _load_state_dict_strictly,
    _recover_torchscript_state_attributes,
    _run_for_specs,
    _validate_exported_module,
)


class _Identity(torch.nn.Module):
    def forward(self, x):
        return x


class _Offset(torch.nn.Module):
    def forward(self, x):
        return x + 1e-2


class _NonFinite(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x, self.value)


class _NestedNonFinite(torch.nn.Module):
    def forward(self, x):
        return {"head": [x, torch.full_like(x, float("nan"))]}


class _BatchCoupled(torch.nn.Module):
    def forward(self, x):
        return x - x.mean(dim=0, keepdim=True)


def _reference(x):
    return x


def _unexpected_reference(_x):
    raise AssertionError(
        "reused golden references must not execute the runtime reference"
    )


def _spec():
    return {
        "id": "test-model",
        "input_shape": [1, 3, 8, 8],
        "max_abs_tolerance": 1e-4,
        "mean_abs_tolerance": 1e-5,
    }


def test_verified_source_copy_is_readable_by_non_owner_runtime(tmp_path):
    source = tmp_path / "source.pt2"
    target = tmp_path / "cohort" / "model.pt2"
    source.write_bytes(b"verified-export")
    source.chmod(0o600)

    exporter._copy_verified_source(
        source,
        target,
        expected_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        expected_size=source.stat().st_size,
    )

    assert target.read_bytes() == source.read_bytes()
    assert target.stat().st_mode & 0o777 == 0o644


@pytest.mark.release_blocker
def test_pinned_artifact_staging_binds_exact_hub_revision_bytes_and_metadata(
    tmp_path,
):
    repo_root = tmp_path / "repo"
    model_root = repo_root / "facetorch" / "models"
    model_root.mkdir(parents=True)
    artifact_bytes = b"immutable pt2 bytes"
    artifact_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    metadata = {
        "schema_version": 2,
        "model_id": "test-model",
        "repo_id": "owner/test-model",
        "artifact": "model-torch2.6.pt2",
        "artifact_sha256": artifact_sha256,
        "artifact_size_bytes": len(artifact_bytes),
    }
    metadata_bytes = json.dumps(metadata, sort_keys=True).encode()
    metadata_sha256 = hashlib.sha256(metadata_bytes).hexdigest()
    revision = "a" * 40
    (model_root / "manifest.json").write_text(
        json.dumps(
            {
                "models": {
                    "test-model": {
                        "repo_id": "owner/test-model",
                        "revision": revision,
                        "artifacts": [
                            {
                                "format": "pt2",
                                "artifact_cohort": "2.6",
                                "filename": "model-torch2.6.pt2",
                                "sha256": artifact_sha256,
                                "size_bytes": len(artifact_bytes),
                                "validation_metadata": "model-torch2.6.pt2.meta.json",
                                "metadata_sha256": metadata_sha256,
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    artifact_download = downloads / "model-torch2.6.pt2"
    artifact_download.write_bytes(artifact_bytes)
    metadata_download = downloads / "model-torch2.6.pt2.meta.json"
    metadata_download.write_bytes(metadata_bytes)
    calls = []

    def download_fn(**kwargs):
        calls.append(kwargs)
        return downloads / kwargs["filename"]

    out_root = tmp_path / "staging" / "torch-2.6"
    previous_umask = os.umask(0o077)
    try:
        inventory = exporter._stage_pinned_artifacts(
            [{"id": "test-model", "repo_id": "owner/test-model"}],
            repo_root=repo_root,
            cohort="2.6",
            out_root=out_root,
            download_fn=download_fn,
        )
    finally:
        os.umask(previous_umask)

    staged_artifact = out_root / "test-model" / "model-torch2.6.pt2"
    staged_metadata = out_root / "test-model" / "model-torch2.6.pt2.meta.json"
    assert staged_artifact.read_bytes() == artifact_bytes
    assert staged_metadata.read_bytes() == metadata_bytes
    assert staged_artifact.stat().st_mode & 0o777 == 0o644
    assert staged_metadata.stat().st_mode & 0o777 == 0o644
    assert staged_artifact.parent.stat().st_mode & 0o777 == 0o755
    assert inventory["status"] == "ok"
    assert inventory["source"] == "huggingface"
    assert inventory["cohort"] == "2.6"
    assert inventory["models"] == [
        {
            "model_id": "test-model",
            "repo_id": "owner/test-model",
            "revision": revision,
            "artifact": "test-model/model-torch2.6.pt2",
            "artifact_sha256": artifact_sha256,
            "artifact_size_bytes": len(artifact_bytes),
            "metadata": "test-model/model-torch2.6.pt2.meta.json",
            "metadata_sha256": metadata_sha256,
            "metadata_size_bytes": len(metadata_bytes),
        }
    ]
    assert calls == [
        {
            "repo_id": "owner/test-model",
            "filename": "model-torch2.6.pt2",
            "revision": revision,
            "local_files_only": False,
            "force_download": False,
        },
        {
            "repo_id": "owner/test-model",
            "filename": "model-torch2.6.pt2.meta.json",
            "revision": revision,
            "local_files_only": False,
            "force_download": False,
        },
    ]

    artifact_download.write_bytes(b"substituted")
    with pytest.raises(RuntimeError, match="Downloaded source integrity mismatch"):
        exporter._stage_pinned_artifacts(
            [{"id": "test-model", "repo_id": "owner/test-model"}],
            repo_root=repo_root,
            cohort="2.6",
            out_root=tmp_path / "rejected",
            download_fn=download_fn,
        )


def test_export_validation_passes_within_tolerance():
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
    )

    assert validation["status"] == "ok"
    assert validation["failures"] == []
    assert validation["numeric_policy"] == {
        "dtype": "float32",
        "cudnn_allow_tf32": False,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
        "cuda_matmul_allow_tf32": False,
        "float32_matmul_precision": "highest",
        "restores_caller_settings": True,
    }


def test_validation_numeric_policy_restores_caller_settings():
    original = {
        "allow_tf32": torch.backends.cudnn.allow_tf32,
        "benchmark": torch.backends.cudnn.benchmark,
        "deterministic": torch.backends.cudnn.deterministic,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "precision": torch.get_float32_matmul_precision(),
    }
    try:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        _validate_exported_module(
            _spec(),
            ref_fn=_reference,
            exported_module=_Identity(),
            batch_sizes=[1],
            seeds=[0],
            scales=[1.0],
            devices=["cpu"],
        )

        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.backends.cudnn.benchmark is True
        assert torch.backends.cudnn.deterministic is False
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.backends.cudnn.allow_tf32 = original["allow_tf32"]
        torch.backends.cudnn.benchmark = original["benchmark"]
        torch.backends.cudnn.deterministic = original["deterministic"]
        torch.backends.cuda.matmul.allow_tf32 = original["matmul_tf32"]
        torch.set_float32_matmul_precision(original["precision"])


@pytest.mark.release_blocker
def test_persistent_golden_reference_is_shared_across_runtime_cohorts(tmp_path):
    spec = {
        **_spec(),
        "validation_reference": {
            "kind": "fixture",
            "source": "immutable-reference.pt",
            "sha256": "a" * 64,
            "device": "cpu",
            "batch_mode": "native",
        },
    }
    golden = tmp_path / "golden-reference.pt"
    recorded = _validate_exported_module(
        spec,
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        golden_reference_path=golden,
        golden_reference_mode="record",
        cohort="2.6",
        golden_reference_cohort="2.6",
    )
    recorded_bytes = golden.read_bytes()

    # Recording is deterministic and retry-safe when the bytes are unchanged.
    repeated = _validate_exported_module(
        spec,
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        golden_reference_path=golden,
        golden_reference_mode="record",
        cohort="2.6",
        golden_reference_cohort="2.6",
    )
    reused = _validate_exported_module(
        spec,
        ref_fn=_unexpected_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        golden_reference_path=golden,
        golden_reference_mode="reuse",
        cohort="2.11",
        golden_reference_cohort="2.6",
    )

    assert golden.read_bytes() == recorded_bytes
    assert recorded["status"] == repeated["status"] == reused["status"] == "ok"
    assert recorded["golden_reference"]["status"] == "recorded"
    assert reused["golden_reference"]["status"] == "reused"
    assert (
        recorded["golden_reference"]["sha256"] == reused["golden_reference"]["sha256"]
    )
    assert (
        recorded["devices"][0]["cases"][0]["reference_output_sha256"]
        == reused["devices"][0]["cases"][0]["reference_output_sha256"]
    )


@pytest.mark.release_blocker
def test_reused_golden_reference_rejects_changed_matrix(tmp_path):
    spec = {
        **_spec(),
        "validation_reference": {
            "kind": "fixture",
            "source": "immutable-reference.pt",
            "sha256": "a" * 64,
            "device": "cpu",
            "batch_mode": "native",
        },
    }
    golden = tmp_path / "golden-reference.pt"
    _validate_exported_module(
        spec,
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        golden_reference_path=golden,
        golden_reference_mode="record",
        cohort="2.6",
        golden_reference_cohort="2.6",
    )

    with pytest.raises(RuntimeError, match="mismatched matrix"):
        _validate_exported_module(
            spec,
            ref_fn=_unexpected_reference,
            exported_module=_Identity(),
            batch_sizes=[1],
            seeds=[0],
            scales=[0.25],
            devices=["cpu"],
            golden_reference_path=golden,
            golden_reference_mode="reuse",
            cohort="2.11",
            golden_reference_cohort="2.6",
        )


@pytest.mark.release_blocker
def test_reused_golden_reference_rejects_corrupt_bundle(tmp_path):
    spec = {
        **_spec(),
        "validation_reference": {
            "kind": "fixture",
            "source": "immutable-reference.pt",
            "sha256": "a" * 64,
            "device": "cpu",
            "batch_mode": "native",
        },
    }
    golden = tmp_path / "golden-reference.pt"
    _validate_exported_module(
        spec,
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        golden_reference_path=golden,
        golden_reference_mode="record",
        cohort="2.6",
        golden_reference_cohort="2.6",
    )
    golden.write_bytes(b"not-a-safe-tensor-bundle")

    with pytest.raises(RuntimeError, match="Cannot load golden reference bundle"):
        _validate_exported_module(
            spec,
            ref_fn=_unexpected_reference,
            exported_module=_Identity(),
            batch_sizes=[1],
            seeds=[0],
            scales=[1.0],
            devices=["cpu"],
            golden_reference_path=golden,
            golden_reference_mode="reuse",
            cohort="2.11",
            golden_reference_cohort="2.6",
        )


def test_per_sample_reference_mode_defines_batch_as_independent_faces(tmp_path):
    path = tmp_path / "reference.pt"
    traced = torch.jit.trace(_BatchCoupled().eval(), torch.ones(1, 2))
    torch.jit.save(traced, str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ref_fn, metadata = _load_validation_reference(
        {
            "id": "batch-reference",
            "validation_reference": {
                "kind": "torchscript",
                "source": str(path),
                "sha256": digest,
                "batch_mode": "per_sample",
            },
        }
    )

    output = ref_fn(torch.tensor([[1.0, 2.0], [4.0, 8.0]]))

    assert torch.equal(output, torch.zeros_like(output))
    assert metadata["batch_mode"] == "per_sample"


def test_export_validation_fails_outside_tolerance():
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=_Offset(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
    )

    assert validation["status"] == "failed"
    assert validation["failures"]
    assert validation["worst_max_abs_diff_vs_reference"] > 1e-4


@pytest.mark.release_blocker
def test_intermittent_failure_retains_original_call_without_reexecution(tmp_path):
    class FailsOnce(torch.nn.Module):
        calls = 0

        def forward(self, x):
            self.calls += 1
            if self.calls == 1:
                return x.add_(42.0)
            return x

    model = FailsOnce()
    evidence = tmp_path / "failure-evidence" / "case.pt"
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=model,
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        failure_evidence_path=evidence,
    )

    assert validation["status"] == "failed"
    assert model.calls == 2  # The declared randn/randu cases, with no retry.
    retained = torch.load(evidence, weights_only=True)
    assert retained["case_id"].endswith("randn")
    assert torch.equal(retained["input"], retained["reference_output"])
    assert torch.equal(retained["actual_output"], retained["input"] + 42.0)
    assert (
        validation["failure_evidence"]["sha256"]
        == hashlib.sha256(evidence.read_bytes()).hexdigest()
    )
    assert list(evidence.parent.iterdir()) == [evidence]


@pytest.mark.release_blocker
def test_failure_capture_keeps_nonfinite_values_and_original_gate_result(tmp_path):
    evidence = tmp_path / "case.pt"
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=_NestedNonFinite(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        failure_evidence_path=evidence,
    )
    assert validation["status"] == "failed"
    retained = torch.load(evidence, weights_only=True)
    assert retained["failure"]["kind"] == "case_validation_error"
    assert torch.isnan(retained["actual_output"]["head"][1]).all()


def test_successful_validation_does_not_create_failure_evidence(tmp_path):
    evidence = tmp_path / "failures" / "case.pt"
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        failure_evidence_path=evidence,
    )
    assert validation["status"] == "ok"
    assert "failure_evidence" not in validation
    assert not evidence.parent.exists()


def test_cross_device_failure_retains_the_compared_baseline(tmp_path):
    class DeviceOffset(torch.nn.Module):
        def to(self, device):
            self.offset = 0.0015 if device.index is None else -0.0015
            return self

        def forward(self, x):
            return x + self.offset

    evidence = tmp_path / "case.pt"
    spec = {**_spec(), "max_abs_tolerance": 0.002, "mean_abs_tolerance": 0.002}
    validation = _validate_exported_module(
        spec,
        ref_fn=_reference,
        exported_module=DeviceOffset(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu", "cpu:0"],
        failure_evidence_path=evidence,
    )
    assert validation["status"] == "failed"
    assert all(f["kind"] == "cross_device_drift" for f in validation["failures"])
    retained = torch.load(evidence, weights_only=True)
    assert retained["failure"]["baseline_device"] == "cpu"
    assert torch.equal(retained["reference_output"], retained["input"] + 0.0015)
    assert torch.equal(retained["actual_output"], retained["input"] - 0.0015)


def test_evidence_write_failure_does_not_hide_numerical_failure(tmp_path, monkeypatch):
    def cannot_write(*args, **kwargs):
        raise OSError("storage unavailable")

    monkeypatch.setattr(exporter, "_write_torch_atomic", cannot_write)
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=_Offset(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
        failure_evidence_path=tmp_path / "case.pt",
    )
    assert validation["status"] == "failed"
    assert validation["failures"][0]["kind"] == "reference_drift"
    assert validation["failure_evidence"]["status"] == "error"
    assert validation["failure_evidence"]["error"] == "storage unavailable"


@pytest.mark.release_blocker
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_export_validation_rejects_nonfinite_outputs_even_when_both_match(value):
    nonfinite = _NonFinite(value)
    validation = _validate_exported_module(
        _spec(),
        ref_fn=nonfinite,
        exported_module=nonfinite,
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
    )

    assert validation["status"] == "failed"
    assert validation["failures"]


@pytest.mark.release_blocker
def test_export_validation_rejects_recursively_nested_nonfinite_outputs():
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_NestedNonFinite(),
        exported_module=_NestedNonFinite(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
    )

    assert validation["status"] == "failed"
    assert "NaN or Inf" in validation["failures"][0]["error"]


@pytest.mark.release_blocker
def test_requested_cuda_cannot_be_hidden_by_cpu_success(monkeypatch):
    monkeypatch.setattr(exporter.torch.cuda, "is_available", lambda: False)
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        devices=["cpu", "cuda"],
    )

    assert validation["status"] != "ok"
    assert {item["device"]: item["status"] for item in validation["devices"]} == {
        "cpu": "ok",
        "cuda": "skipped",
    }


@pytest.mark.release_blocker
def test_zero_validation_cases_is_a_failure():
    validation = _validate_exported_module(
        _spec(),
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
    )

    assert validation["status"] == "failed"


@pytest.mark.release_blocker
def test_missing_required_dynamic_batch_is_an_incomplete_matrix():
    spec = {**_spec(), "required_batch_sizes": [1, 2, 4, 8]}
    validation = _validate_exported_module(
        spec,
        ref_fn=_reference,
        exported_module=_Identity(),
        batch_sizes=[1, 2, 4],
        seeds=[0],
        scales=[1.0],
        devices=["cpu"],
    )

    assert validation["status"] == "failed"
    assert validation["failures"][0]["missing_batch_sizes"] == [8]


@pytest.mark.release_blocker
def test_state_reconstruction_rejects_missing_and_unexpected_keys():
    model = torch.nn.Linear(2, 2)
    spec = {"id": "linear", "strict": True}

    with pytest.raises(RuntimeError, match="missing"):
        _load_state_dict_strictly(model, {"weight": model.weight.detach()}, spec)

    state = dict(model.state_dict())
    state["unreviewed.buffer"] = torch.ones(1)
    with pytest.raises(RuntimeError, match="unexpected"):
        _load_state_dict_strictly(model, state, spec)


@pytest.mark.release_blocker
def test_state_reconstruction_allows_only_declared_generated_buffers():
    model = torch.nn.Linear(2, 2)
    state = dict(model.state_dict())
    state["generated.buffer"] = torch.ones(1)
    result = _load_state_dict_strictly(
        model,
        state,
        {
            "id": "linear",
            "strict": True,
            "state_key_allowlist": {
                "missing": [],
                "unexpected": [r"generated\.buffer"],
            },
        },
    )

    assert result["allowlisted_unexpected_keys"] == ["generated.buffer"]


def test_old_torchscript_tensor_attributes_complete_strict_state():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
    expected = dict(model.state_dict())
    scripted_state = {
        key: value.clone()
        for key, value in expected.items()
        if key not in {"0.running_mean", "0.running_var"}
    }
    scripted = SimpleNamespace(
        state_dict=lambda: scripted_state,
        named_modules=lambda: [
            (
                "0",
                SimpleNamespace(
                    running_mean=expected["0.running_mean"].clone(),
                    running_var=expected["0.running_var"].clone(),
                ),
            )
        ],
    )

    recovered_state, recovered_keys = _recover_torchscript_state_attributes(
        model, scripted
    )

    assert recovered_keys == ["0.running_mean", "0.running_var"]
    model.load_state_dict(recovered_state, strict=True)


def _validation_result(status):
    return {
        "status": status,
        "num_cases": 1 if status == "ok" else 0,
        "max_abs_tolerance": 1e-4,
        "mean_abs_tolerance": 1e-5,
        "worst_case_id": "case" if status == "ok" else None,
        "worst_device": "cpu" if status == "ok" else None,
        "worst_max_abs_diff_vs_reference": 0.0,
        "worst_mean_abs_diff_vs_reference": 0.0,
        "failures": [],
        "devices": [],
    }


class _LoadedProgram:
    def module(self):
        return _Identity()


def _patch_export_pipeline(monkeypatch, validation_status="ok"):
    monkeypatch.setattr(
        exporter,
        "_build_reference_and_exported_program",
        lambda _spec, _cohort: (_reference, object(), {"source": "test"}),
    )
    monkeypatch.setattr(
        exporter.torch.export,
        "save",
        lambda _program, path: Path(path).write_bytes(b"export"),
    )
    monkeypatch.setattr(
        exporter.torch.export,
        "load",
        lambda _path: _LoadedProgram(),
    )
    monkeypatch.setattr(
        exporter,
        "_validate_exported_module",
        lambda *_args, **_kwargs: _validation_result(validation_status),
    )


@pytest.mark.release_blocker
@pytest.mark.parametrize("failure", [None, "reference_digest", "numerical_drift"])
def test_existing_program_validation_works_without_exporter_apis(
    tmp_path, monkeypatch, failure
):
    reference_path = tmp_path / "reference.pt"
    torch.jit.script(_Identity()).save(str(reference_path))
    spec = {
        **_spec(),
        "repo_id": "owner/test-model",
        "validation_reference": {
            "kind": "torchscript",
            "source": str(reference_path),
            "sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            "device": "cpu",
        },
    }
    artifact_root = tmp_path / "artifacts"
    artifact = artifact_root / spec["id"] / "model-torch2.11.pt2"
    artifact.parent.mkdir(parents=True)
    model = _Offset() if failure == "numerical_drift" else _Identity()
    program = torch.export.export(model, (torch.ones(1, 3, 8, 8),))
    torch.export.save(program, str(artifact))
    original_bytes = artifact.read_bytes()
    if failure == "reference_digest":
        reference_path.write_bytes(b"untrusted replacement")

    def unavailable(*_args, **_kwargs):
        raise AssertionError("Runtime validation must not re-export a model")

    monkeypatch.setattr(exporter, "_build_reference_and_exported_program", unavailable)
    monkeypatch.setattr(torch.export, "export", unavailable)
    monkeypatch.setattr(torch.export, "save", unavailable)
    summary, failures = _run_for_specs(
        specs=[spec],
        mode="validate",
        repo_root=Path.cwd(),
        cohort="2.11",
        out_root=tmp_path / "reports",
        artifacts_root=artifact_root,
        upload=False,
        hf_token_env="UNUSED_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu"],
    )

    assert artifact.read_bytes() == original_bytes
    result = summary["results"][0]
    if failure is None:
        assert failures == []
        assert summary["status"] == "ok"
        metadata = json.loads(Path(result["meta"]).read_text())
        assert metadata["source"]["validation_reference"]["sha256"] == (
            spec["validation_reference"]["sha256"]
        )
        assert result["num_cases"] > 0
    else:
        assert summary["status"] == "failed"
        assert len(failures) == 1
        expected = (
            "Validation reference digest mismatch"
            if failure == "reference_digest"
            else "Validation did not satisfy the complete release gate"
        )
        assert expected in result["error"]
        if failure == "numerical_drift":
            retained = tmp_path / "reports" / "failure-evidence" / spec["id"]
            artifact.unlink()  # Simulate cleanup of the original staging location.
            assert (retained / artifact.name).read_bytes() == original_bytes
            case = torch.load(retained / "case.pt", weights_only=True)
            restored = torch.export.load(retained / artifact.name).module()
            assert torch.equal(restored(case["input"]), case["actual_output"])
            metadata_files = list(retained.glob("*.meta.json"))
            assert len(metadata_files) == 1
            assert (
                json.loads(metadata_files[0].read_text())["validation"]["status"]
                == "failed"
            )


@pytest.mark.release_blocker
def test_rerun_into_same_output_directory_replaces_failure_bundle_consistently(
    tmp_path, monkeypatch
):
    class _LargeOffset(torch.nn.Module):
        def forward(self, x):
            return x + 5.0

    reference_path = tmp_path / "reference.pt"
    torch.jit.script(_Identity()).save(str(reference_path))
    spec = {
        **_spec(),
        "repo_id": "owner/test-model",
        "validation_reference": {
            "kind": "torchscript",
            "source": str(reference_path),
            "sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            "device": "cpu",
        },
    }
    artifact_root = tmp_path / "artifacts"
    artifact = artifact_root / spec["id"] / "model-torch2.11.pt2"
    artifact.parent.mkdir(parents=True)
    reports_root = tmp_path / "reports"

    # First failing run writes bundle for _Offset (+1.0).
    torch.export.save(
        torch.export.export(_Offset(), (torch.ones(1, 3, 8, 8),)),
        str(artifact),
    )
    summary1, failures1 = _run_for_specs(
        specs=[spec],
        mode="validate",
        repo_root=Path.cwd(),
        cohort="2.11",
        out_root=reports_root,
        artifacts_root=artifact_root,
        upload=False,
        hf_token_env="UNUSED_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu"],
    )
    assert summary1["status"] == "failed" and len(failures1) == 1
    retained = reports_root / "failure-evidence" / spec["id"]
    first_case = torch.load(retained / "case.pt", weights_only=True)
    first_meta_path = next(retained.glob("*.meta.json"))
    first_meta = json.loads(first_meta_path.read_text())
    assert first_meta["validation"]["failure_evidence"]["status"] == "retained"

    # Second failing run into the SAME out_root with a different model (_LargeOffset)
    # must replace case.pt, model bytes, and metadata together so they stay replayable.
    torch.export.save(
        torch.export.export(_LargeOffset(), (torch.ones(1, 3, 8, 8),)),
        str(artifact),
    )
    second_bytes = artifact.read_bytes()
    summary2, failures2 = _run_for_specs(
        specs=[spec],
        mode="validate",
        repo_root=Path.cwd(),
        cohort="2.11",
        out_root=reports_root,
        artifacts_root=artifact_root,
        upload=False,
        hf_token_env="UNUSED_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu"],
    )
    assert summary2["status"] == "failed" and len(failures2) == 1
    assert (retained / artifact.name).read_bytes() == second_bytes
    second_case = torch.load(retained / "case.pt", weights_only=True)
    assert not torch.equal(second_case["actual_output"], first_case["actual_output"])
    restored = torch.export.load(retained / artifact.name).module()
    assert torch.equal(restored(second_case["input"]), second_case["actual_output"])
    second_meta = json.loads(first_meta_path.read_text())
    assert second_meta["validation"]["failure_evidence"]["status"] == "retained"
    assert second_meta["validation"]["failure_evidence"]["sha256"] == (
        hashlib.sha256((retained / "case.pt").read_bytes()).hexdigest()
    )

    # If a later failing run cannot write case.pt, it must not keep the prior run's
    # stale case.pt paired with the new model bytes.
    def cannot_write(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(exporter, "_write_torch_atomic", cannot_write)
    summary3, failures3 = _run_for_specs(
        specs=[spec],
        mode="validate",
        repo_root=Path.cwd(),
        cohort="2.11",
        out_root=reports_root,
        artifacts_root=artifact_root,
        upload=False,
        hf_token_env="UNUSED_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu"],
    )
    assert summary3["status"] == "failed" and len(failures3) == 1
    assert not (retained / "case.pt").exists()
    assert (retained / artifact.name).read_bytes() == second_bytes
    third_meta = json.loads(first_meta_path.read_text())
    assert third_meta["validation"]["failure_evidence"]["status"] == "error"

    # A subsequent passing run into the same out_root clears stale failure evidence.
    torch.export.save(
        torch.export.export(_Identity(), (torch.ones(1, 3, 8, 8),)),
        str(artifact),
    )
    summary4, failures4 = _run_for_specs(
        specs=[spec],
        mode="validate",
        repo_root=Path.cwd(),
        cohort="2.11",
        out_root=reports_root,
        artifacts_root=artifact_root,
        upload=False,
        hf_token_env="UNUSED_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu"],
    )
    assert summary4["status"] == "ok" and failures4 == []
    assert not retained.exists()


@pytest.mark.release_blocker
def test_new_export_directories_are_traversable_with_restrictive_umask(
    tmp_path, monkeypatch
):
    _patch_export_pipeline(monkeypatch, validation_status="ok")
    intermediate = tmp_path / "nested"
    out_root = intermediate / "out"
    previous_umask = os.umask(0o077)
    try:
        exporter._ensure_runtime_directory(out_root)
        _summary, failures = _run_for_specs(
            specs=[{"id": "model-a", "repo_id": "owner/model-a"}],
            mode="export",
            repo_root=Path.cwd(),
            cohort="2.6",
            out_root=out_root,
            artifacts_root=tmp_path / "artifacts",
            upload=False,
            hf_token_env="B01_UNUSED_TOKEN",
            batch_sizes=[1],
            seeds=[0],
            scales=[1.0],
            validate_devices=["cpu", "cuda"],
        )
    finally:
        os.umask(previous_umask)

    assert failures == []
    assert intermediate.stat().st_mode & 0o777 == 0o755
    assert out_root.stat().st_mode & 0o777 == 0o755
    assert (out_root / "model-a").stat().st_mode & 0o777 == 0o755


@pytest.mark.release_blocker
def test_existing_export_directory_permissions_are_preserved(tmp_path):
    out_root = tmp_path / "operator-managed"
    out_root.mkdir()
    out_root.chmod(0o700)

    exporter._ensure_runtime_directory(out_root)

    assert out_root.stat().st_mode & 0o777 == 0o700


@pytest.mark.release_blocker
def test_non_ok_validation_status_blocks_the_export_gate(tmp_path, monkeypatch):
    _patch_export_pipeline(monkeypatch, validation_status="skipped")
    summary, failures = _run_for_specs(
        specs=[{"id": "model-a", "repo_id": "owner/model-a"}],
        mode="export",
        repo_root=Path.cwd(),
        cohort="2.3",
        out_root=tmp_path / "out",
        artifacts_root=tmp_path / "artifacts",
        upload=False,
        hf_token_env="B01_UNUSED_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu", "cuda"],
    )

    assert failures
    assert summary["results"][0]["status"] == "error"


@pytest.mark.release_blocker
def test_late_model_failure_prevents_all_model_uploads(tmp_path, monkeypatch):
    upload_calls = []

    class FakeApi:
        def __init__(self, token):
            assert token == "test-token"

        def upload_file(self, **kwargs):
            upload_calls.append(kwargs)

    _patch_export_pipeline(monkeypatch, validation_status="ok")
    original_builder = exporter._build_reference_and_exported_program

    def fail_second_model(spec, cohort):
        if spec["id"] == "model-b":
            raise RuntimeError("deliberate late validation failure")
        return original_builder(spec, cohort)

    monkeypatch.setattr(
        exporter, "_build_reference_and_exported_program", fail_second_model
    )
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setenv("B01_HF_TOKEN", "test-token")

    _summary, failures = _run_for_specs(
        specs=[
            {"id": "model-a", "repo_id": "owner/model-a"},
            {"id": "model-b", "repo_id": "owner/model-b"},
        ],
        mode="export",
        repo_root=Path.cwd(),
        cohort="2.3",
        out_root=tmp_path / "out",
        artifacts_root=tmp_path / "artifacts",
        upload=True,
        hf_token_env="B01_HF_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu"],
    )

    assert failures and failures[0][0] == "model-b"
    assert upload_calls == []


@pytest.mark.release_blocker
def test_direct_upload_is_disabled_even_after_green_staging(tmp_path, monkeypatch):
    _patch_export_pipeline(monkeypatch, validation_status="ok")
    summary, failures = _run_for_specs(
        specs=[{"id": "model-a", "repo_id": "owner/model-a"}],
        mode="export",
        repo_root=Path.cwd(),
        cohort="2.3",
        out_root=tmp_path / "out",
        artifacts_root=tmp_path / "artifacts",
        upload=True,
        hf_token_env="UNUSED_TOKEN",
        batch_sizes=[1],
        seeds=[0],
        scales=[1.0],
        validate_devices=["cpu"],
    )

    assert failures == [
        (
            "publication",
            "RuntimeError",
            "Direct upload is disabled. Review the complete staging report, create "
            "a digest-bound approval, and use model_cohort_publication.py publish.",
        )
    ]
    assert summary["publication_status"] == "approval_required"
