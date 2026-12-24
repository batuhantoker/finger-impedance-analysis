"""Offline WFDB-to-analysis workflow using small, independently checkable signals."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.image import imread

from finger_impedance.analysis.stiffness import main as summary_main
from finger_impedance.classification.emg_classifier import evaluate_models, load_feature_files
from scripts.hyser import main as process_main


def test_offline_hyser_workflow(tmp_path: Path):
    wfdb = pytest.importorskip("wfdb")
    channels = ("FD-1", "ED-1", "FP-1", "EP-1")
    force_samples = np.column_stack((2 * np.arange(8), 10 + 4 * np.arange(8)))
    expected_force = np.array([[1, 12], [5, 20], [9, 28], [13, 36]])
    expected_features = []
    for subject in (2, 1):
        session = tmp_path / "1dof_dataset" / f"subject{subject:02d}_session1"
        session.mkdir(parents=True)
        for finger in (2, 1):
            amplitudes = (
                np.array([1, 2, 3, 5]) + 8 * (finger - 1) + np.arange(4)[:, None] + subject - 1
            )
            emg = (amplitudes[:, None, :] * np.tile([0, 1, 0, -1], 2)[None, :, None]).reshape(32, 4)
            offset = 100 * (subject - 1) + 20 * (finger - 1)
            for kind, signal, fs, names, units in (
                ("preprocess", emg, 16, channels, ["mV"] * 4),
                ("force", force_samples + offset, 4, ["index", "middle"], ["N"] * 2),
            ):
                wfdb.wrsamp(
                    f"1dof_{kind}_finger{finger}_sample1",
                    fs=fs,
                    units=units,
                    sig_name=list(names),
                    p_signal=signal.astype(float),
                    fmt=["16"] * signal.shape[1],
                    adc_gain=[100] * signal.shape[1],
                    baseline=[0] * signal.shape[1],
                    write_dir=str(session),
                )

    output = tmp_path / "processed"
    assert (
        process_main([str(tmp_path), "--output-dir", str(output), "--window-duration", "0.5"]) == 0
    )
    paths = sorted(output.glob("*.npz"))
    assert [path.name for path in paths] == ["subject01_session1.npz", "subject02_session1.npz"]
    for subject, path in enumerate(paths, start=1):
        with np.load(path, allow_pickle=False) as data:
            assert all(data[key].dtype.kind != "O" for key in data.files)
            for key, value in {
                "schema_version": 2,
                "label_space": "hyser_1dof_finger_v1",
                "subject_id": subject,
                "session_id": 1,
                "window_duration_seconds": 0.5,
                "emg_sampling_frequency": 16,
                "force_sampling_frequency": 4,
                "emg_epoch_samples": 8,
                "force_epoch_samples": 2,
            }.items():
                assert data[key].item() == value
            np.testing.assert_array_equal(data["emg_units"], ["mV"] * 4)
            np.testing.assert_array_equal(data["force_names"], ["index", "middle"])
            np.testing.assert_array_equal(data["force_units"], ["N", "N"])
            np.testing.assert_array_equal(data["labels"], [1] * 4 + [2] * 4)
            np.testing.assert_array_equal(data["group_ids"], [0] * 4 + [1] * 4)
            np.testing.assert_array_equal(data["epoch_start_sample"], [0, 8, 16, 24] * 2)
            np.testing.assert_array_equal(
                data["source_record"],
                [f"1dof_preprocess_finger{finger}_sample1" for finger in (1, 2) for _ in range(4)],
            )
            np.testing.assert_array_equal(
                data["feature_names"],
                [
                    f"{feature}:{channel}"
                    for feature in ("rms", "mav", "iav", "var", "wl", "mf", "pf", "mp", "tp", "sm")
                    for channel in channels
                ],
            )
            assert data["features"].shape == (8, 40)
            assert np.isfinite(data["features"]).all()
            for finger in (1, 2):
                rows = slice(4 * (finger - 1), 4 * finger)
                amplitudes = (
                    np.array([1, 2, 3, 5]) + 8 * (finger - 1) + np.arange(4)[:, None] + subject - 1
                )
                np.testing.assert_allclose(
                    data["features"][rows, :20],
                    np.concatenate(
                        [
                            amplitudes / np.sqrt(2),
                            amplitudes / 2,
                            4 * amplitudes,
                            amplitudes**2 / 2,
                            7 * amplitudes,
                        ],
                        axis=1,
                    ),
                )
                np.testing.assert_array_equal(
                    data["force"][rows], expected_force + 100 * (subject - 1) + 20 * (finger - 1)
                )
            expected_features.append(data["features"])

    summary = tmp_path / "summary.csv"
    assert summary_main([*map(str, paths), "--output", str(summary)]) == 0
    with summary.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == [
            "file",
            "label_space",
            "movement_label",
            "sample_count",
            "co_contraction_index_mean",
            "co_contraction_index_std",
            "stiffness_proxy_mean",
            "stiffness_proxy_std",
            *[
                f"force_channel_{channel}_{field}"
                for channel in (0, 1)
                for field in ("name", "unit", "mean", "std")
            ],
        ]
        rows = list(reader)
    assert len(rows) == 4
    for row, (subject, finger) in zip(rows, [(1, 1), (1, 2), (2, 1), (2, 2)], strict=True):
        assert row["file"] == str(paths[subject - 1])
        assert row["label_space"] == "hyser_1dof_finger_v1"
        assert int(row["movement_label"]) == finger
        assert int(row["sample_count"]) == 4
        for channel, name, mean, std in (
            (0, "index", 7, np.sqrt(20)),
            (1, "middle", 24, np.sqrt(80)),
        ):
            assert row[f"force_channel_{channel}_name"] == name
            assert row[f"force_channel_{channel}_unit"] == "N"
            assert float(row[f"force_channel_{channel}_mean"]) == mean + 100 * (
                subject - 1
            ) + 20 * (finger - 1)
            assert float(row[f"force_channel_{channel}_std"]) == pytest.approx(std)

    image_path = tmp_path / "overview.png"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "finger_impedance.visualization.figure_plots",
            str(paths[0]),
            "--output",
            str(image_path),
        ],
        cwd=tmp_path,
        env={**os.environ, "MPLBACKEND": "Agg"},
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    image = imread(image_path)
    assert image.ndim == 3 and image.shape[2] in (3, 4)
    assert min(image.shape[:2]) > 100
    assert np.isfinite(image).all() and np.ptp(image[:, :, :3]) > 0

    features, labels, groups = load_feature_files(paths, group_by="subject")
    np.testing.assert_array_equal(features, np.concatenate(expected_features))
    np.testing.assert_array_equal(labels, ([1] * 4 + [2] * 4) * 2)
    np.testing.assert_array_equal(groups, [1] * 8 + [2] * 8)
    scores = evaluate_models(features, labels, groups=groups, n_splits=2)
    assert set(scores) == {"LogReg", "SVM"}
    for values in scores.values():
        assert values.shape == (2,)
        assert np.isfinite(values).all()
        assert np.all((values >= 0) & (values <= 1))
