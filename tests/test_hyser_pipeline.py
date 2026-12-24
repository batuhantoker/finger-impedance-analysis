"""Tests for processing paired Hyser WFDB records."""

from pathlib import Path

import numpy as np
import pytest

from finger_impedance.classification.emg_classifier import load_feature_files
from scripts import hyser


def _session(tmp_path: Path, name: str = "subject01_session1") -> Path:
    session = tmp_path / "1dof_dataset" / name
    session.mkdir(parents=True)
    for kind in ("preprocess", "force"):
        (session / f"1dof_{kind}_finger1_sample1.hea").touch()
    return session


@pytest.mark.parametrize("reader", ["stub", "wfdb"])
@pytest.mark.parametrize("unit", ["V", "mV", "uV"])
def test_process_session_aligns_windows_and_writes_safe_schema(
    tmp_path: Path, monkeypatch, reader, unit
):
    session = _session(tmp_path)
    output = tmp_path / "output"
    amplitudes = np.array([[1, 2, 3, 5], [4, 6, 2, 9]], dtype=float)
    waveform = np.array([0, 1, 0, -1])
    emg = (amplitudes[:, None, :] * waveform[None, :, None]).reshape(8, 4)
    force = np.array([[0, 10], [2, 14], [6, 20], [10, 28]], dtype=float)
    names = ("FD-1", "ED-1", "FP-1", "EP-1")

    def fake_read(path: Path, *, require_signal_names: bool):
        second = path.name.endswith("sample2")
        if "preprocess" in path.name:
            return emg * (2 if second else 1), 8.0, names, (unit,) * 4
        return force + (3 if second else 0), 4.0, ("force_a", "force_b"), ("N", "N")

    for sample in (1, 2):
        for kind in ("preprocess", "force"):
            record = session / f"1dof_{kind}_finger1_sample{sample}"
            if reader == "stub":
                record.with_suffix(".hea").touch()
            else:
                wfdb = pytest.importorskip("wfdb")
                signal, fs, signal_names, units = fake_read(record, require_signal_names=True)
                wfdb.wrsamp(
                    record.name,
                    fs=fs,
                    units=list(units),
                    sig_name=list(signal_names),
                    p_signal=signal,
                    fmt=["16"] * signal.shape[1],
                    adc_gain=[100] * signal.shape[1],
                    baseline=[0] * signal.shape[1],
                    write_dir=str(session),
                )
    if reader == "stub":
        monkeypatch.setattr(hyser, "_read_record", fake_read)

    path = hyser.process_session(session, output, window_duration=0.5)

    amplitudes = np.concatenate((amplitudes, 2 * amplitudes))
    expected_features = np.concatenate(
        [
            amplitudes / np.sqrt(2),
            amplitudes / 2,
            2 * amplitudes,
            amplitudes**2 / 2,
            3 * amplitudes,
            np.full_like(amplitudes, 2),
            np.full_like(amplitudes, 2),
            amplitudes**2 / 12,
            amplitudes**2 / 2,
            amplitudes**2,
        ],
        axis=1,
    )
    extensor = amplitudes[:, [1, 3]].mean(axis=1) / np.sqrt(2)
    flexor = amplitudes[:, [0, 2]].mean(axis=1) / np.sqrt(2)
    extensor_reference = np.percentile(extensor, 95)
    flexor_reference = np.percentile(flexor, 95)
    extensor /= extensor_reference
    flexor /= flexor_reference
    with np.load(path, allow_pickle=False) as data:
        assert data["schema_version"].item() == 2
        np.testing.assert_allclose(data["features"], expected_features)
        np.testing.assert_array_equal(
            data["feature_names"],
            [
                f"{feature}:{channel}"
                for feature in ("rms", "mav", "iav", "var", "wl", "mf", "pf", "mp", "tp", "sm")
                for channel in names
            ],
        )
        np.testing.assert_array_equal(data["force"], [[1, 12], [8, 24], [4, 15], [11, 27]])
        np.testing.assert_array_equal(data["labels"], [1, 1, 1, 1])
        np.testing.assert_array_equal(data["force_units"], ["N", "N"])
        np.testing.assert_array_equal(data["emg_units"], [unit] * 4)
        np.testing.assert_array_equal(data["epoch_start_sample"], [0, 4, 0, 4])
        np.testing.assert_array_equal(data["group_ids"], [0, 0, 1, 1])
        np.testing.assert_array_equal(
            data["source_record"],
            [f"1dof_preprocess_finger1_sample{sample}" for sample in (1, 1, 2, 2)],
        )
        np.testing.assert_allclose(data["extensor_activation_reference"], extensor_reference)
        np.testing.assert_allclose(data["flexor_activation_reference"], flexor_reference)
        np.testing.assert_allclose(data["extensor_activation"], extensor)
        np.testing.assert_allclose(data["flexor_activation"], flexor)
        np.testing.assert_allclose(data["stiffness_proxy"], extensor + flexor)
        np.testing.assert_allclose(
            data["co_contraction_index"], 2 * np.minimum(extensor, flexor) / (extensor + flexor)
        )

    features, labels, groups = load_feature_files([path], group_by="record")
    np.testing.assert_allclose(features, expected_features)
    np.testing.assert_array_equal(labels, [1, 1, 1, 1])
    np.testing.assert_array_equal(groups, [0, 0, 1, 1])


def test_process_session_rejects_mismatched_record_durations(tmp_path: Path, monkeypatch):
    session = _session(tmp_path)
    output = tmp_path / "output"
    output.mkdir()

    def fake_read(path: Path, *, require_signal_names: bool):
        if "preprocess" in path.name:
            return np.ones((8, 2)), 8.0, ("ED-1", "FD-1"), ("V", "V")
        return np.ones((8, 1)), 4.0, ("force",), ("N",)

    monkeypatch.setattr(hyser, "_read_record", fake_read)

    with pytest.raises(ValueError, match="mismatched EMG and force durations"):
        hyser.process_session(session, output, window_duration=0.5)


def test_process_session_rejects_non_commensurate_windows(tmp_path: Path, monkeypatch):
    session = _session(tmp_path)

    def fake_read(path: Path, *, require_signal_names: bool):
        if "preprocess" in path.name:
            return np.ones((8, 2)), 8.0, ("ED-1", "FD-1"), ("V", "V")
        return np.ones((5, 1)), 5.0, ("force",), ("N",)

    monkeypatch.setattr(hyser, "_read_record", fake_read)

    with pytest.raises(ValueError, match="cannot be represented equally"):
        hyser.process_session(session, tmp_path / "output", window_duration=0.3)


def test_discovery_rejects_unpaired_records(tmp_path: Path):
    session = tmp_path / "subject01_session1"
    session.mkdir()
    (session / "1dof_preprocess_finger1_sample1.hea").touch()

    with pytest.raises(FileNotFoundError, match="missing force"):
        hyser._discover_record_pairs(session)


@pytest.mark.parametrize(
    "units, message",
    [
        ((), "missing"),
        (("V", ""), "missing"),
        (("V",), "missing"),
        (("V", "mV"), "differ across channels"),
        (("unknown", "unknown"), "unsupported"),
        (("N", "N"), "unsupported"),
        (("V", "None"), "unsupported"),
    ],
)
def test_emg_units_rejected_before_feature_extraction(tmp_path, monkeypatch, units, message):
    session = _session(tmp_path)
    monkeypatch.setattr(
        hyser, "_read_record", lambda *args, **kwargs: (np.ones((8, 2)), 8, ("E1", "F1"), units)
    )

    def unexpected_extraction(*args):
        pytest.fail("invalid EMG units reached feature extraction")

    monkeypatch.setattr(hyser, "feature_extraction", unexpected_extraction)
    with pytest.raises(ValueError, match=message):
        hyser.process_session(session, tmp_path / "output", 0.5)
    assert not list((tmp_path / "output").iterdir())


@pytest.mark.parametrize("kind", ["preprocess", "force"])
def test_units_must_match_across_records(tmp_path, monkeypatch, kind):
    session = _session(tmp_path)
    for record_kind in ("preprocess", "force"):
        (session / f"1dof_{record_kind}_finger1_sample2.hea").touch()

    def fake_read(path, **kwargs):
        changed = kind in path.name and path.name.endswith("sample2")
        if "preprocess" in path.name:
            return np.ones((8, 2)), 8, ("E1", "F1"), (("mV",) if changed else ("V",)) * 2
        return np.ones((4, 1)), 4, ("force",), ("kg" if changed else "N",)

    monkeypatch.setattr(hyser, "_read_record", fake_read)
    with pytest.raises(ValueError, match="units differ"):
        hyser.process_session(session, tmp_path / "output", 0.5)
    assert not list((tmp_path / "output").iterdir())


@pytest.mark.parametrize("existing", [False, True])
def test_failed_npz_write_is_atomic(tmp_path, monkeypatch, existing):
    session = _session(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    destination = output / f"{session.name}.npz"
    if existing:
        np.savez_compressed(destination, valid=np.array([1, 2, 3]))
        original = destination.read_bytes()

    def fake_read(path, **kwargs):
        if "preprocess" in path.name:
            return np.ones((8, 2)), 8, ("E1", "F1"), ("V", "V")
        return np.ones((4, 1)), 4, ("force",), ("N",)

    monkeypatch.setattr(hyser, "_read_record", fake_read)
    write_array = np.lib.format.write_array
    writes = 0

    def failing_write(*args, **kwargs):
        nonlocal writes
        writes += 1
        write_array(*args, **kwargs)
        if writes == 2:
            raise OSError("injected mid-archive failure")

    monkeypatch.setattr(np.lib.format, "write_array", failing_write)
    with pytest.raises(OSError, match="injected"):
        hyser.process_session(session, output, 0.5, overwrite=existing)
    assert writes == 2
    if existing:
        assert destination.read_bytes() == original
        with np.load(destination, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["valid"], [1, 2, 3])
    else:
        assert not destination.exists()
    assert list(output.iterdir()) == ([destination] if existing else [])


def test_partial_batch_can_retry_only_failed_session(tmp_path, monkeypatch):
    first = _session(tmp_path)
    failed = _session(tmp_path, "subject01_session2")
    unrelated = _session(tmp_path, "subject02_session2")
    output = tmp_path / "output"
    output.mkdir()
    unrelated_output = output / f"{unrelated.name}.npz"
    np.savez_compressed(unrelated_output, valid=[42])
    unrelated_original = unrelated_output.read_bytes()
    fail = True

    def fake_read(path, **kwargs):
        if fail and path.parent == failed:
            raise OSError("session unavailable")
        if "preprocess" in path.name:
            return np.ones((8, 2)), 8, ("E1", "F1"), ("V", "V")
        return np.ones((4, 1)), 4, ("force",), ("N",)

    monkeypatch.setattr(hyser, "_read_record", fake_read)
    with pytest.raises(OSError, match="session unavailable"):
        hyser.process_dataset(tmp_path, output, 0.5, subjects=[1])
    first_output = output / f"{first.name}.npz"
    original = first_output.read_bytes()
    assert not (output / f"{failed.name}.npz").exists()
    fail = False
    assert (
        hyser.main(
            [
                str(tmp_path),
                "--output-dir",
                str(output),
                "--window-duration",
                "0.5",
                "--subject",
                "1",
                "--session",
                "2",
            ]
        )
        == 0
    )
    assert first_output.read_bytes() == original
    assert unrelated_output.read_bytes() == unrelated_original
    assert (output / f"{failed.name}.npz").is_file()

    def unexpected_read(*args, **kwargs):
        pytest.fail("preflight must reject existing outputs before reading records")

    monkeypatch.setattr(hyser, "_read_record", unexpected_read)
    with pytest.raises(FileExistsError):
        hyser.process_dataset(tmp_path, output, subjects=[1], sessions=[2])
    with pytest.raises(FileNotFoundError, match="match the requested selection"):
        hyser.process_dataset(tmp_path, output, subjects=[20])


def test_cli_selectors_are_repeatable_and_bounded():
    args = hyser.build_parser().parse_args(
        ["data", "--subject", "1", "--subject", "20", "--session", "1", "--session", "2"]
    )
    assert args.subject == [1, 20]
    assert args.session == [1, 2]
    for flag, value in (
        ("--subject", "0"),
        ("--subject", "21"),
        ("--session", "0"),
        ("--session", "3"),
    ):
        with pytest.raises(SystemExit):
            hyser.build_parser().parse_args(["data", flag, value])
