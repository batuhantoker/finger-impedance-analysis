"""Tests for the Malesevic schema-v2 converter."""

from pathlib import Path

import numpy as np
import pytest

from finger_impedance.classification.emg_classifier import load_feature_files
from scripts import main as malesevic


@pytest.fixture
def subject_source():
    sample_count = 133
    time = np.arange(sample_count) / 128
    extensor = (1 + time) * np.sin(2 * np.pi * 16 * time)
    flexor = (2 - time) * np.cos(2 * np.pi * 24 * time)
    extensor[32:64] *= 100
    flexor[32:64] *= 100
    return {
        "class": np.repeat([0, 1, 2, 3, 4, 5], [32, 16, 16, 32, 32, 5]),
        "emg_extensors": extensor[:, None, None] * np.arange(1, 9).reshape(2, 4),
        "emg_flexors": flexor[:, None, None] * np.arange(2, 8).reshape(3, 2),
        "force": np.column_stack((np.arange(sample_count), 3 * np.arange(sample_count) + 7)),
    }


@pytest.mark.parametrize("reader", ["stub", "mat73"])
def test_process_subject_preserves_timeline_and_writes_activation_metrics(
    tmp_path: Path, monkeypatch, subject_source, reader
):
    mat73 = pytest.importorskip("mat73")
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    input_path = input_dir / "s1.mat"
    if reader == "stub":
        input_path.touch()
        monkeypatch.setattr(mat73, "loadmat", lambda _: subject_source)
    else:
        h5py = pytest.importorskip("h5py")
        with h5py.File(input_path, "w", userblock_size=512) as archive:
            for name, values in subject_source.items():
                if values.ndim == 1:
                    values = values[:, None]
                # MATLAB v7.3 stores dimensions in reverse order in HDF5.
                dataset = archive.create_dataset(name, data=values.astype(float).T)
                dataset.attrs["MATLAB_class"] = np.bytes_("double")

    path = malesevic.process_subject(
        input_dir,
        output_dir,
        1,
        fs=128,
        epoch=32,
        lowcut=5,
        highcut=50,
        force_scale=2.5,
        force_offset=-4,
        force_unit="N",
    )

    expected_rms = {}
    for muscle in ("extensors", "flexors"):
        grid = subject_source[f"emg_{muscle}"]
        filtered = malesevic.data_preprocess(grid.reshape(133, -1), 128, 5, 50)
        epochs = filtered[:128].reshape(4, 32, -1)
        expected_rms[muscle] = np.sqrt(np.mean(epochs**2, axis=1))[[0, 2, 3]]
    extensor = expected_rms["extensors"].mean(axis=1)
    flexor = expected_rms["flexors"].mean(axis=1)
    extensor_reference = np.percentile(extensor, 95)
    flexor_reference = np.percentile(flexor, 95)
    extensor /= extensor_reference
    flexor /= flexor_reference
    with np.load(path, allow_pickle=False) as data:
        assert data["schema_version"].item() == 2
        np.testing.assert_array_equal(data["movement_id"], [0, 3, 4])
        np.testing.assert_array_equal(data["epoch_start_sample"], [0, 64, 96])
        assert data["source_sample_count"].item() == 133
        np.testing.assert_array_equal(data["extensor_grid_shape"], [2, 4])
        np.testing.assert_array_equal(data["flexor_grid_shape"], [3, 2])
        np.testing.assert_allclose(data["rms_ext"], expected_rms["extensors"])
        np.testing.assert_allclose(data["rms_flex"], expected_rms["flexors"])
        mean_sample = np.array([15.5, 79.5, 111.5])
        np.testing.assert_array_equal(
            data["force"], np.column_stack((mean_sample, 3 * mean_sample + 7)) * 2.5 - 4
        )
        np.testing.assert_array_equal(data["force_units"], ["N", "N"])
        assert data["force_scale"].item() == 2.5
        assert data["force_offset"].item() == -4
        assert "stiffness" not in data
        np.testing.assert_allclose(data["extensor_activation_reference"], extensor_reference)
        np.testing.assert_allclose(data["flexor_activation_reference"], flexor_reference)
        np.testing.assert_allclose(data["stiffness_proxy"], extensor + flexor)
        np.testing.assert_allclose(
            data["co_contraction_index"], 2 * np.minimum(extensor, flexor) / (extensor + flexor)
        )
        expected_features = np.concatenate(
            [
                data[key]
                for key in (
                    "tp_flex",
                    "tp_ext",
                    "sm_flex",
                    "sm_ext",
                    "rms_flex",
                    "rms_ext",
                    "wl_flex",
                    "wl_ext",
                )
            ],
            axis=1,
        )

    features, labels, groups = load_feature_files([path])
    np.testing.assert_allclose(features, expected_features)
    assert features.shape == (3, 56)
    np.testing.assert_array_equal(labels, [0, 3, 4])
    np.testing.assert_array_equal(groups, [1, 1, 1])


def test_discover_subjects_uses_available_files(tmp_path: Path):
    for name in ("s12.mat", "s2.mat", "subject3.mat"):
        (tmp_path / name).touch()

    assert malesevic.discover_subjects(tmp_path) == [2, 12]


def test_process_subject_rejects_wrong_emg_sample_axis(tmp_path: Path, monkeypatch):
    mat73 = pytest.importorskip("mat73")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "s1.mat").touch()
    source = {
        "class": np.arange(4),
        "emg_extensors": np.ones((2, 2, 2)),
        "emg_flexors": np.ones((4, 2, 2)),
        "force": np.ones((4, 1)),
    }
    monkeypatch.setattr(mat73, "loadmat", lambda _: source)

    with np.testing.assert_raises_regex(ValueError, "share a sample axis"):
        malesevic.process_subject(
            input_dir,
            tmp_path / "output",
            1,
            fs=100,
            epoch=2,
            lowcut=5,
            highcut=40,
        )


@pytest.mark.parametrize("existing", [False, True])
def test_failed_npz_write_is_atomic(tmp_path, monkeypatch, subject_source, existing):
    mat73 = pytest.importorskip("mat73")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "s1.mat").touch()
    output = tmp_path / "output"
    output.mkdir()
    destination = output / "data_s1.npz"
    if existing:
        np.savez_compressed(destination, valid=np.array([1, 2, 3]))
        original = destination.read_bytes()
    monkeypatch.setattr(mat73, "loadmat", lambda _: subject_source)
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
        malesevic.process_subject(
            input_dir, output, 1, fs=128, epoch=32, lowcut=5, highcut=50, overwrite=existing
        )
    assert writes == 2
    if existing:
        assert destination.read_bytes() == original
        with np.load(destination, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["valid"], [1, 2, 3])
    else:
        assert not destination.exists()
    assert list(output.iterdir()) == ([destination] if existing else [])


def test_existing_output_preflight_avoids_reading_input(tmp_path, monkeypatch):
    mat73 = pytest.importorskip("mat73")
    (tmp_path / "s1.mat").touch()
    destination = tmp_path / "data_s1.npz"
    np.savez_compressed(destination, valid=[1])
    original = destination.read_bytes()

    def unexpected_read(*args, **kwargs):
        pytest.fail("preflight must reject existing outputs before reading input")

    monkeypatch.setattr(mat73, "loadmat", unexpected_read)
    with pytest.raises(FileExistsError):
        malesevic.process_subject(tmp_path, tmp_path, 1)
    assert destination.read_bytes() == original
