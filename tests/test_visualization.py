"""Tests for schema-v2 plotting utilities."""

import runpy
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from finger_impedance.visualization.figure_plots import (
    load_plot_data,
    plot_activation_metrics,
    save_figure,
)
from finger_impedance.visualization.figure_plots import (
    main as plot_main,
)


def test_plot_data_load_and_save(tmp_path: Path):
    input_path = tmp_path / "data.npz"
    output_path = tmp_path / "plots" / "overview.png"
    np.savez_compressed(
        input_path,
        schema_version=2,
        label_space="test_movements",
        labels=np.array([1, 1, 2]),
        co_contraction_index=np.array([0.1, 0.2, 0.4]),
        stiffness_proxy=np.array([0.4, 0.5, 1.9]),
        force=np.array([[1, 4], [2, 5], [3, 6]]),
        force_names=np.array(["index", "middle"]),
        force_units=np.array(["N", "N"]),
    )

    data = load_plot_data(input_path)
    assert data.label_space == "test_movements"
    before = plt.get_fignums()
    figure, axes = plot_activation_metrics(data)
    try:
        for axis, expected in zip(
            axes[:3], [[1, 1, 2], [0.1, 0.2, 0.4], [0.4, 0.5, 1.9]], strict=True
        ):
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), [0, 1, 2])
            np.testing.assert_allclose(axis.lines[0].get_ydata(), expected)
        for line, expected in zip(axes[3].lines, [[1, 2, 3], [4, 5, 6]], strict=True):
            np.testing.assert_array_equal(line.get_ydata(), expected)
        assert [line.get_label() for line in axes[3].lines] == ["index [N]", "middle [N]"]
        assert "test_movements" in axes[0].get_ylabel()
        save_figure(figure, output_path)
        assert plt.imread(output_path).shape[2] == 4
        assert plt.get_fignums() == before
        original = output_path.read_bytes()
        with pytest.raises(FileExistsError):
            save_figure(figure, output_path)
        assert output_path.read_bytes() == original
    finally:
        plt.close(figure)

    assert len(axes) == 4


def test_figure_output_requires_explicit_extension(tmp_path: Path):
    data_path = tmp_path / "data.npz"
    np.savez_compressed(
        data_path,
        schema_version=2,
        label_space="test_movements",
        labels=np.array([1]),
        co_contraction_index=np.array([0.5]),
        stiffness_proxy=np.array([1.0]),
    )
    figure, _ = plot_activation_metrics(load_plot_data(data_path))
    try:
        with pytest.raises(ValueError, match="file extension"):
            save_figure(figure, tmp_path / "plot")
    finally:
        plt.close(figure)


def test_constant_activation_image_has_stable_features():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")
    from finger_impedance.visualization.interactive_plot import image_features

    _, _, _, resized, clusters, center, _ = image_features(np.ones((8, 8)))

    np.testing.assert_array_equal(resized, 0)
    np.testing.assert_array_equal(clusters, 0)
    np.testing.assert_allclose(center, [15.5, 15.5])


def _plot_arrays():
    return {
        "schema_version": 2,
        "label_space": "test_movements",
        "movement_id": np.array([1, 1, 2]),
        "co_contraction_index": np.array([0.0, 0.5, 1.0]),
        "stiffness_proxy": np.array([0.0, 1.0, 100.0]),
    }


@pytest.mark.parametrize("version", [2, 2.0, "2", "v2", "V2.0"])
def test_plot_reader_accepts_supported_versions_and_domains(tmp_path, version):
    path = tmp_path / "data.npz"
    data = _plot_arrays()
    data["schema_version"] = version
    np.savez_compressed(path, **data)
    loaded = load_plot_data(path)
    assert loaded.label_key == "movement_id"
    assert loaded.label_space == "test_movements"
    np.testing.assert_array_equal(loaded.co_contraction_index, [0, 0.5, 1])
    np.testing.assert_array_equal(loaded.stiffness_proxy, [0, 1, 100])


@pytest.mark.parametrize("version", [None, 1, 2.1, 3, True, np.nan, np.inf, "2.5", [2, 2], []])
def test_plot_reader_rejects_bad_versions(tmp_path, version):
    data = _plot_arrays()
    if version is None:
        del data["schema_version"]
    else:
        data["schema_version"] = version
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="schema_version"):
        load_plot_data(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("label_space", None),
        ("label_space", ""),
        ("label_space", "  "),
        ("label_space", 42),
        ("label_space", ["a", "b"]),
        ("co_contraction_index", [-0.01, 0.5, 1.0]),
        ("co_contraction_index", [0.0, 0.5, 1.01]),
        ("stiffness_proxy", [0.0, -0.01, 2.0]),
        ("co_contraction_index", [0.0, np.nan, 1.0]),
        ("stiffness_proxy", [0.0, np.inf, 2.0]),
        ("stiffness_proxy", [[0.0], [1.0], [2.0]]),
        ("co_contraction_index", [0.0, 1.0]),
    ],
)
def test_plot_reader_rejects_invalid_metrics_and_namespace(tmp_path, key, value):
    data = _plot_arrays()
    if value is None:
        del data[key]
    else:
        data[key] = value
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match=key):
        load_plot_data(path)


def test_plot_string_categories_and_single_force_channel(tmp_path):
    arrays = _plot_arrays()
    arrays["labels"] = np.array(["rest", "pinch", "rest"])
    del arrays["movement_id"]
    arrays.update(force=[2, 3, 5], force_names=["index"], force_units=["N"])
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **arrays)
    figure, axes = plot_activation_metrics(load_plot_data(path))
    try:
        np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), [1, 0, 1])
        assert [tick.get_text() for tick in axes[0].get_yticklabels()] == ["pinch", "rest"]
        np.testing.assert_array_equal(axes[3].lines[0].get_ydata(), [2, 3, 5])
        assert axes[3].get_ylabel() == "index [N]"
    finally:
        plt.close(figure)


@pytest.mark.parametrize("failure", ["metadata", "render"])
def test_plot_creation_failure_closes_its_figure(tmp_path, monkeypatch, failure):
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **_plot_arrays())
    data = load_plot_data(path)
    if failure == "metadata":
        data = replace(data, force=np.ones(3))
        error = ValueError
    else:

        def fail_plot(*args, **kwargs):
            raise RuntimeError("render failure")

        monkeypatch.setattr(Axes, "plot", fail_plot)
        error = RuntimeError
    sentinel = plt.figure()
    try:
        before = plt.get_fignums()
        with pytest.raises(error):
            plot_activation_metrics(data)
        assert plt.get_fignums() == before
    finally:
        plt.close(sentinel)


@pytest.mark.parametrize("existing", [False, True])
def test_figure_save_failure_is_atomic_and_closes_figure(tmp_path, monkeypatch, existing):
    output = tmp_path / "plot.png"
    if existing:
        output.write_bytes(b"original")
    before_files = set(tmp_path.iterdir())
    sentinel = plt.figure()
    try:
        before = plt.get_fignums()
        figure, _ = plt.subplots()

        def fail_save(self, path, **kwargs):
            Path(path).write_bytes(b"partial")
            raise OSError("injected write failure")

        monkeypatch.setattr(Figure, "savefig", fail_save)
        with pytest.raises(OSError, match="injected write failure"):
            save_figure(figure, output, overwrite=existing)
        assert plt.get_fignums() == before
        assert set(tmp_path.iterdir()) == before_files
        if existing:
            assert output.read_bytes() == b"original"
        else:
            assert not output.exists()
    finally:
        plt.close(sentinel)


@pytest.mark.parametrize("failure", ["extension", "existing"])
def test_save_preflight_closes_figure_without_writing(tmp_path, monkeypatch, failure):
    output = tmp_path / ("plot" if failure == "extension" else "plot.png")
    if failure == "existing":
        output.write_bytes(b"keep")

    def unexpected_save(*args, **kwargs):
        pytest.fail("savefig must not run when output preflight fails")

    monkeypatch.setattr(Figure, "savefig", unexpected_save)
    before = plt.get_fignums()
    figure = plt.figure()
    with pytest.raises(ValueError if failure == "extension" else FileExistsError):
        save_figure(figure, output)
    assert plt.get_fignums() == before
    if failure == "existing":
        assert output.read_bytes() == b"keep"
    else:
        assert not output.exists()


def test_plot_cli_preflights_before_loading_or_creating_figures(tmp_path):
    output = tmp_path / "plot.png"
    output.write_bytes(b"keep")
    before = plt.get_fignums()
    with pytest.raises(FileExistsError):
        plot_main([str(tmp_path / "missing.npz"), "--output", str(output)])
    assert output.read_bytes() == b"keep"
    assert plt.get_fignums() == before


def test_figure_save_does_not_clobber_output_created_during_render(tmp_path, monkeypatch):
    output = tmp_path / "plot.png"
    savefig = Figure.savefig

    def concurrent_save(figure, path, **kwargs):
        savefig(figure, path, **kwargs)
        output.write_bytes(b"concurrent output")

    monkeypatch.setattr(Figure, "savefig", concurrent_save)
    before = plt.get_fignums()
    figure = plt.figure()
    with pytest.raises(FileExistsError):
        save_figure(figure, output)
    assert output.read_bytes() == b"concurrent output"
    assert set(tmp_path.iterdir()) == {output}
    assert plt.get_fignums() == before


def test_plot_cli_overwrites_with_valid_figure(tmp_path):
    input_path = tmp_path / "data.npz"
    output = tmp_path / "plot.png"
    np.savez_compressed(input_path, **_plot_arrays())
    output.write_bytes(b"old")
    before = plt.get_fignums()
    assert plot_main([str(input_path), "--output", str(output), "--overwrite"]) == 0
    assert plt.imread(output).shape[2] == 4
    assert plt.get_fignums() == before
    assert set(tmp_path.iterdir()) == {input_path, output}


def test_interactive_lowpass_filters_time_not_channels():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")
    from finger_impedance.core.functions import butter_lowpass_filter as core_filter
    from finger_impedance.visualization.interactive_plot import butter_lowpass_filter

    data = np.zeros((30, 2, 3))
    data[0, 0, 0] = 1.0
    actual = butter_lowpass_filter(data, cutoff=5, fs=100, order=2)
    np.testing.assert_allclose(actual, core_filter(data, 5, 100, order=2, axis=0))
    assert np.any(actual[1:, 0, 0] != 0)
    np.testing.assert_array_equal(actual[:, 1, :], 0)
    np.testing.assert_array_equal(actual[:, 0, 1:], 0)


@pytest.mark.parametrize("failure", [None, "features", "show"])
def test_interactive_figures_closed_on_success_and_failure(monkeypatch, failure):
    pytest.importorskip("cv2")
    features = pytest.importorskip("skimage.feature")
    from finger_impedance.visualization import interactive_plot

    monkeypatch.setattr(sys, "argv", ["interactive", "ext", "flex", "labels", "--epoch-size", "2"])
    monkeypatch.setattr(
        np, "loadtxt", lambda path: np.ones(4) if str(path) == "labels" else np.ones((4, 64))
    )
    shown = []

    def fail_features(*args, **kwargs):
        raise RuntimeError("features failure")

    def show(**kwargs):
        shown.extend(plt.get_fignums())
        assert kwargs == {"block": True}
        if failure == "show":
            raise RuntimeError("show failure")

    if failure == "features":
        monkeypatch.setattr(features, "hog", fail_features)
    monkeypatch.setattr(plt, "show", show)
    sentinel = plt.figure()
    try:
        before = plt.get_fignums()
        if failure:
            with pytest.raises(RuntimeError, match=f"{failure} failure"):
                runpy.run_path(interactive_plot.__file__, run_name="__main__")
        else:
            runpy.run_path(interactive_plot.__file__, run_name="__main__")
        if failure != "features":
            assert len(shown) == len(before) + 3
        assert plt.get_fignums() == before
    finally:
        plt.close(sentinel)
