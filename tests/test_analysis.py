"""Tests for safe proxy summaries and measured-stiffness files."""

import csv
from functools import partial
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from finger_impedance.analysis import force as force_analysis
from finger_impedance.analysis.force import (
    estimate_stiffness_from_npz,
    load_force_displacement_file,
)
from finger_impedance.analysis.stiffness import (
    load_proxy_file,
    save_proxy_summary_plot,
    summarize_proxy_data,
    summarize_proxy_files,
    write_proxy_summary_csv,
)
from finger_impedance.analysis.stiffness import (
    main as summary_main,
)


def _proxy_data() -> dict[str, np.ndarray]:
    return {
        "label_space": np.asarray("test_movements"),
        "labels": np.array([1, 1, 2]),
        "co_contraction_index": np.array([0.2, 0.4, 0.8]),
        "stiffness_proxy": np.array([0.5, 0.7, 1.2]),
        "force": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "force_names": np.array(["index", "middle"]),
        "force_units": np.array(["N", "N"]),
    }


def test_proxy_summary_groups_by_movement():
    rows = summarize_proxy_data(_proxy_data(), source="subject01.npz")

    assert len(rows) == 2
    assert rows[0]["movement_label"] == 1
    assert rows[0]["label_space"] == "test_movements"
    assert rows[0]["sample_count"] == 2
    assert rows[0]["stiffness_proxy_mean"] == pytest.approx(0.6)
    assert rows[0]["force_channel_1_name"] == "middle"
    assert rows[0]["force_channel_1_unit"] == "N"
    assert rows[1]["force_channel_1_mean"] == pytest.approx(6.0)


def test_proxy_file_uses_safe_schema(tmp_path: Path):
    path = tmp_path / "proxy.npz"
    np.savez_compressed(path, schema_version=2, **_proxy_data())

    loaded = load_proxy_file(path)

    np.testing.assert_array_equal(loaded["labels"], [1, 1, 2])
    assert loaded["label_space"].item() == "test_movements"


def test_summary_csv_refuses_overwrite(tmp_path: Path):
    rows = summarize_proxy_data(_proxy_data())
    output = tmp_path / "summary.csv"
    write_proxy_summary_csv(rows, output)
    original = output.read_bytes()

    with pytest.raises(FileExistsError):
        write_proxy_summary_csv(rows, output)
    assert output.read_bytes() == original


def test_summary_csv_requires_explicit_extension(tmp_path: Path):
    with pytest.raises(ValueError, match="end in .csv"):
        write_proxy_summary_csv(summarize_proxy_data(_proxy_data()), tmp_path / "summary")


@pytest.mark.parametrize(
    "text", ["=1+1", "+1", "-1", "@SUM(A1)", " \t=1", "\ttext", "\rtext", "\ntext"]
)
def test_csv_neutralizes_formula_text_without_changing_numbers(tmp_path, text):
    rows = summarize_proxy_data(_proxy_data())
    rows[0].update(
        file=text,
        label_space=text,
        movement_label=text,
        force_channel_0_name=text,
        force_channel_0_unit=text,
        force_channel_0_mean=-2.5,
    )
    output = write_proxy_summary_csv(rows, tmp_path / "safe.csv")
    with output.open(newline="") as stream:
        row = next(csv.DictReader(stream))
    for key in (
        "file",
        "label_space",
        "movement_label",
        "force_channel_0_name",
        "force_channel_0_unit",
    ):
        assert row[key] == "'" + text
    assert float(row["force_channel_0_mean"]) == -2.5


def test_csv_preserves_literal_delimiters_and_newlines(tmp_path):
    rows = summarize_proxy_data(_proxy_data(), source='subject,"one"\nrecord.npz')
    output = write_proxy_summary_csv(rows, tmp_path / "literal.csv")
    with output.open(newline="") as stream:
        assert next(csv.DictReader(stream))["file"] == 'subject,"one"\nrecord.npz'


def test_summary_cli_validates_all_outputs_before_writing(tmp_path: Path):
    input_path = tmp_path / "proxy.npz"
    csv_path = tmp_path / "summary.csv"
    plot_path = tmp_path / "summary.png"
    np.savez_compressed(input_path, schema_version=2, **_proxy_data())
    plot_path.write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        summary_main([str(input_path), "--output", str(csv_path), "--plot", str(plot_path)])

    assert not csv_path.exists()
    assert plot_path.read_bytes() == b"keep"


def test_stiffness_npz_requires_displacement_and_preserves_units(tmp_path: Path):
    displacement = np.linspace(-0.01, 0.01, 100)
    input_path = tmp_path / "measurement.npz"
    output_path = tmp_path / "stiffness.npz"
    np.savez_compressed(
        input_path,
        displacement=displacement,
        force=300 * displacement + 2,
        epoch=50,
        force_unit="N",
        displacement_unit="m",
    )

    result = estimate_stiffness_from_npz(input_path, output_path)

    np.testing.assert_allclose(result, [[300.0], [300.0]])
    with np.load(output_path, allow_pickle=False) as output:
        np.testing.assert_allclose(output["stiffness"], [[300.0], [300.0]])
        assert output["schema_version"].item() == 2
        assert output["epoch"].item() == 50
        assert output["force_unit"].item() == "N"
        assert output["displacement_unit"].item() == "m"
        assert output["stiffness_unit"].item() == "N/m"
        assert output["min_displacement_range"].item() == 0.0


def test_stiffness_output_refuses_overwrite(tmp_path: Path):
    displacement = np.linspace(0, 1, 10)
    input_path = tmp_path / "measurement.npz"
    output_path = tmp_path / "existing.npz"
    np.savez_compressed(
        input_path,
        displacement=displacement,
        force=2 * displacement,
        epoch=5,
        force_unit="N",
        displacement_unit="m",
    )
    output_path.write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        estimate_stiffness_from_npz(input_path, output_path)

    assert output_path.read_bytes() == b"keep"


def test_stiffness_output_requires_npz_extension(tmp_path: Path):
    displacement = np.linspace(0, 1, 10)
    input_path = tmp_path / "measurement.npz"
    np.savez_compressed(
        input_path,
        displacement=displacement,
        force=2 * displacement,
        epoch=5,
        force_unit="N",
        displacement_unit="m",
    )

    with pytest.raises(ValueError, match="end in .npz"):
        estimate_stiffness_from_npz(input_path, tmp_path / "result")
    with pytest.raises(ValueError, match="end in .npz"):
        estimate_stiffness_from_npz(input_path, tmp_path / "result.NPZ")


@pytest.mark.parametrize("version", [2, 2.0, "2", "v2", "V2.0"])
def test_proxy_supported_schema_versions(tmp_path, version):
    path = tmp_path / "proxy.npz"
    np.savez_compressed(path, schema_version=version, **_proxy_data())
    assert load_proxy_file(path)["label_space"].item() == "test_movements"


@pytest.mark.parametrize("version", [1, 2.1, 3, True, np.nan, np.inf, "2.5", [2, 2], []])
def test_analysis_readers_reject_bad_schema_versions(tmp_path, version):
    path = tmp_path / "input.npz"
    np.savez_compressed(path, schema_version=version, **_proxy_data())
    with pytest.raises(ValueError, match="schema_version"):
        load_proxy_file(path)
    np.savez_compressed(path, schema_version=version, **_measurement_data())
    with pytest.raises(ValueError, match="schema_version"):
        load_force_displacement_file(path)


def test_proxy_reader_requires_version(tmp_path):
    path = tmp_path / "proxy.npz"
    np.savez_compressed(path, **_proxy_data())
    with pytest.raises(ValueError, match="schema_version"):
        load_proxy_file(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("co_contraction_index", [-0.01, 0.5, 1.0]),
        ("co_contraction_index", [0.0, 0.5, 1.01]),
        ("stiffness_proxy", [0.0, -0.01, 2.0]),
        ("co_contraction_index", [0.0, np.nan, 1.0]),
        ("stiffness_proxy", [0.0, np.inf, 2.0]),
        ("stiffness_proxy", [[0.0], [1.0], [2.0]]),
        ("co_contraction_index", [0.0, 1.0]),
    ],
)
def test_proxy_validation_for_files_and_memory(tmp_path, key, value):
    data = _proxy_data()
    data[key] = np.asarray(value)
    path = tmp_path / "proxy.npz"
    np.savez_compressed(path, schema_version=2, **data)
    with pytest.raises(ValueError, match=key):
        load_proxy_file(path)
    with pytest.raises(ValueError, match=key):
        summarize_proxy_data(data)


@pytest.mark.parametrize("namespace", [None, "", "  ", 12, ["a", "b"]])
def test_proxy_requires_scientific_namespace(tmp_path, namespace):
    data = _proxy_data()
    if namespace is None:
        del data["label_space"]
    else:
        data["label_space"] = np.asarray(namespace)
    path = tmp_path / "proxy.npz"
    np.savez_compressed(path, schema_version=2, **data)
    with pytest.raises(ValueError, match="label_space"):
        load_proxy_file(path)
    with pytest.raises(ValueError, match="label_space"):
        summarize_proxy_data(data)


def test_proxy_domains_include_boundaries_and_unbounded_proxy(tmp_path):
    data = _proxy_data()
    data["co_contraction_index"] = np.array([0.0, 1.0, 0.5])
    data["stiffness_proxy"] = np.array([0.0, 2.0, 100.0])
    data["movement_id"] = data.pop("labels")
    path = tmp_path / "proxy.npz"
    np.savez_compressed(path, schema_version=2, **data)
    rows = summarize_proxy_files([path])
    assert rows[0]["co_contraction_index_mean"] == 0.5
    assert rows[1]["stiffness_proxy_mean"] == 100.0


def test_summary_csv_roundtrip_preserves_namespaces_and_values(tmp_path):
    paths = [tmp_path / "first.npz", tmp_path / "second.npz"]
    for path, namespace in zip(paths, ["gestures", "finger_ids"]):
        data = _proxy_data()
        data["label_space"] = np.asarray(namespace)
        np.savez_compressed(path, schema_version=2, **data)
    rows = summarize_proxy_files(paths)
    output = write_proxy_summary_csv(rows, tmp_path / "summary.csv")
    with output.open(newline="", encoding="utf-8") as stream:
        loaded = list(csv.DictReader(stream))
    assert [row["label_space"] for row in loaded] == [
        "gestures",
        "gestures",
        "finger_ids",
        "finger_ids",
    ]
    for actual, expected in zip(loaded, rows, strict=True):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, (float, int)):
                assert float(actual[key]) == pytest.approx(value)
            else:
                assert actual[key] == value
    assert float(loaded[0]["co_contraction_index_mean"]) == pytest.approx(0.3)
    assert float(loaded[0]["co_contraction_index_std"]) == pytest.approx(0.1)
    assert float(loaded[0]["stiffness_proxy_std"]) == pytest.approx(0.1)
    assert float(loaded[0]["force_channel_0_mean"]) == 2.0
    assert float(loaded[0]["force_channel_0_std"]) == 1.0
    assert float(loaded[1]["stiffness_proxy_std"]) == 0.0
    with pytest.raises(ValueError, match="incompatible label_space"):
        save_proxy_summary_plot(rows, tmp_path / "mixed.png")
    assert not (tmp_path / "mixed.png").exists()


def test_summary_plot_contains_known_means_and_spreads(tmp_path, monkeypatch):
    rows = summarize_proxy_data(_proxy_data(), source="first.npz")
    rows += summarize_proxy_data(_proxy_data(), source="second.npz")
    savefig = Figure.savefig
    captured = []

    def inspect_plot(figure, *args, **kwargs):
        captured.append(figure)
        axis = figure.axes[0]
        for container, offset in zip(axis.containers, [-0.2, 0.2], strict=True):
            line, _, bars = container.lines
            np.testing.assert_allclose(line.get_xdata(orig=False), np.array([0, 1]) + offset)
            np.testing.assert_allclose(line.get_ydata(orig=False), [0.6, 1.2])
            np.testing.assert_allclose(
                bars[0].get_segments(),
                [[[offset, 0.5], [offset, 0.7]], [[1 + offset, 1.2], [1 + offset, 1.2]]],
            )
        assert "test_movements" in axis.get_xlabel()
        assert [tick.get_text() for tick in axis.get_xticklabels()] == ["1", "2"]
        savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect_plot)
    sentinel = plt.figure()
    try:
        before = plt.get_fignums()
        backend = matplotlib.get_backend()
        output = save_proxy_summary_plot(rows, tmp_path / "summary.png")
        assert len(captured) == 1
        assert plt.imread(output).shape[2] == 4
        assert plt.get_fignums() == before
        assert matplotlib.get_backend() == backend
    finally:
        plt.close(sentinel)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("kind", ["csv", "plot", "npz"])
def test_analysis_output_failure_is_atomic(tmp_path, monkeypatch, existing, kind):
    suffix = {"csv": ".csv", "plot": ".png", "npz": ".npz"}[kind]
    output = tmp_path / f"output{suffix}"
    if existing:
        output.write_bytes(b"original")
    before_files = set(tmp_path.iterdir())
    before_figures = plt.get_fignums()

    original_writerow = csv.DictWriter.writerow

    def fail_csv(writer, row):
        original_writerow(writer, row)
        if row["sample_count"] != "sample_count":
            raise OSError("injected write failure")

    def fail_save(path, *args, **kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("injected write failure")

    rows = summarize_proxy_data(_proxy_data())
    if kind == "csv":
        monkeypatch.setattr(csv.DictWriter, "writerow", fail_csv)
        write = partial(write_proxy_summary_csv, rows, output, overwrite=existing)
    elif kind == "plot":
        monkeypatch.setattr(Figure, "savefig", lambda self, path, **kw: fail_save(path))
        write = partial(save_proxy_summary_plot, rows, output, overwrite=existing)
    else:
        input_path = tmp_path / "input.npz"
        np.savez_compressed(input_path, **_measurement_data())
        before_files.add(input_path)
        monkeypatch.setattr(np, "savez_compressed", fail_save)
        write = partial(estimate_stiffness_from_npz, input_path, output, overwrite=existing)
    with pytest.raises(OSError, match="injected write failure"):
        write()
    if existing:
        assert output.read_bytes() == b"original"
    else:
        assert not output.exists()
    assert set(tmp_path.iterdir()) == before_files
    assert plt.get_fignums() == before_figures


@pytest.mark.parametrize("failure", ["existing", "extension", "data", "namespace"])
def test_summary_plot_failure_does_not_leak_figures(tmp_path, failure):
    rows = summarize_proxy_data(_proxy_data())
    output = tmp_path / "summary.png"
    error = ValueError
    if failure == "existing":
        output.write_bytes(b"keep")
        error = FileExistsError
    elif failure == "extension":
        output = tmp_path / "summary"
    elif failure == "data":
        rows[0]["stiffness_proxy_std"] = -1.0
    else:
        del rows[0]["label_space"]
    before = plt.get_fignums()
    with pytest.raises(error):
        save_proxy_summary_plot(rows, output)
    assert plt.get_fignums() == before
    if failure == "existing":
        assert output.read_bytes() == b"keep"
    else:
        assert not output.exists()


def _measurement_data():
    displacement = np.linspace(0, 1, 10)
    return {
        "displacement": displacement,
        "force": 2 * displacement + 3,
        "epoch": 5,
        "force_unit": "N",
        "displacement_unit": "m",
    }


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("displacement", None, "missing required keys: displacement"),
        ("displacement", np.zeros(9), "identical synchronized shapes"),
        ("displacement", np.zeros((10, 1)), "identical synchronized shapes"),
        ("force", np.zeros((10, 1, 1)), "shape"),
        ("force", np.zeros((10, 0)), "at least one channel"),
        ("displacement", np.array([]), "shape"),
        ("displacement", np.full(10, np.nan), "finite numeric"),
        ("force", np.full(10, np.inf), "finite numeric"),
        ("force_unit", "", "must not be empty"),
        ("displacement_unit", 1, "scalar string"),
        ("epoch", 1.5, "positive integer"),
    ],
)
def test_measured_stiffness_rejects_invalid_inputs(tmp_path, key, value, message):
    data = _measurement_data()
    if value is None:
        del data[key]
    else:
        data[key] = value
    input_path = tmp_path / "measurement.npz"
    output_path = tmp_path / "result.npz"
    np.savez_compressed(input_path, **data)
    with pytest.raises(ValueError, match=message):
        estimate_stiffness_from_npz(input_path, output_path)
    assert not output_path.exists()


def test_measured_stiffness_multichannel_atomic_replacement(tmp_path):
    data = _measurement_data()
    displacement = np.column_stack([data["displacement"], data["displacement"]])
    data.update(displacement=displacement, force=displacement * [2, 7] + [3, -5])
    input_path = tmp_path / "measurement.npz"
    output_path = tmp_path / "result.npz"
    np.savez_compressed(input_path, schema_version="v2", **data)
    output_path.write_bytes(b"old")
    estimate_stiffness_from_npz(input_path, output_path, overwrite=True, min_displacement_range=0.1)
    with np.load(output_path, allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["stiffness"], [[2, 7], [2, 7]])
        assert archive["schema_version"].item() == 2
        assert archive["min_displacement_range"].item() == 0.1
        assert archive["stiffness_unit"].item() == "N/m"
    assert set(tmp_path.iterdir()) == {input_path, output_path}


def test_measured_stiffness_rejects_nonfinite_result_without_replacing_output(
    tmp_path, monkeypatch
):
    input_path = tmp_path / "measurement.npz"
    output_path = tmp_path / "result.npz"
    np.savez_compressed(input_path, **_measurement_data())
    output_path.write_bytes(b"keep")
    monkeypatch.setattr(force_analysis, "estimate_stiffness", lambda *a, **kw: np.array([[np.inf]]))
    with pytest.raises(ValueError, match="produced non-finite"):
        estimate_stiffness_from_npz(input_path, output_path, overwrite=True)
    assert output_path.read_bytes() == b"keep"
    assert set(tmp_path.iterdir()) == {input_path, output_path}


def test_measured_stiffness_preflights_before_loading_input(tmp_path):
    output_path = tmp_path / "result.npz"
    output_path.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="output already exists"):
        estimate_stiffness_from_npz(tmp_path / "missing.npz", output_path)
    assert output_path.read_bytes() == b"keep"


def test_summary_cli_replaces_outputs_with_complete_artifacts(tmp_path):
    input_path = tmp_path / "proxy.npz"
    csv_path = tmp_path / "summary.csv"
    plot_path = tmp_path / "summary.png"
    np.savez_compressed(input_path, schema_version=2, **_proxy_data())
    csv_path.write_bytes(b"old csv")
    plot_path.write_bytes(b"old plot")
    before = plt.get_fignums()
    assert (
        summary_main(
            [str(input_path), "--output", str(csv_path), "--plot", str(plot_path), "--overwrite"]
        )
        == 0
    )
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["label_space"] == "test_movements"
    assert float(rows[0]["stiffness_proxy_mean"]) == pytest.approx(0.6)
    assert plt.imread(plot_path).shape[2] == 4
    assert plt.get_fignums() == before
    assert set(tmp_path.iterdir()) == {input_path, csv_path, plot_path}
