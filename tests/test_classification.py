"""Tests for safe feature loading and grouped model evaluation."""

import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from finger_impedance.classification import emg_classifier, image_classifier


def _archive_payload(classifier):
    labels = np.tile([0, 1], 4)
    payload = {"schema_version": 2, "label_space": "test_movements_v1"}
    if classifier is emg_classifier:
        payload.update(
            window_duration_seconds=0.25,
            emg_sampling_frequency=2048.0,
            emg_epoch_samples=512,
            subject_id=1,
            labels=labels,
            features=np.column_stack((np.arange(8), labels)).astype(float),
            feature_names=np.array(["rms:ED-1", "rms:FD-1"]),
        )
    else:
        payload.update(
            image_feature_signature="canny-harris-v1",
            movement_id=labels,
            **{key: np.column_stack((np.arange(8), labels)) for key in classifier.FEATURE_KEYS},
        )
    return payload


def _muscle_payload():
    payload = _archive_payload(emg_classifier)
    del payload["features"], payload["feature_names"]
    payload.update(
        emg_layout="separate_flexor_extensor_grids",
        extensor_grid_shape=[1, 2],
        flexor_grid_shape=[1, 3],
        filter_lowcut_hz=20.0,
        filter_highcut_hz=450.0,
        **{
            key: np.ones((8, 3 if key.endswith("_flex") else 2))
            for key in emg_classifier.MUSCLE_FEATURE_KEYS
        },
    )
    return payload


def test_emg_loader_supports_hyser_schema_and_record_groups(tmp_path: Path):
    path = tmp_path / "hyser.npz"
    labels = np.tile([1, 2], 12)
    groups = np.repeat(np.arange(6), 4)
    features = np.column_stack((labels, labels**2)).astype(float)
    np.savez_compressed(
        path,
        schema_version=2,
        label_space="hyser_1dof_finger_v1",
        window_duration_seconds=0.25,
        emg_sampling_frequency=2048.0,
        emg_epoch_samples=512,
        subject_id=1,
        labels=labels,
        features=features,
        feature_names=np.array(["rms:ED-1", "rms:FD-1"]),
        group_ids=groups,
    )

    loaded_features, loaded_labels, loaded_groups = emg_classifier.load_feature_files(
        [path], group_by="record"
    )

    np.testing.assert_array_equal(loaded_features, features)
    np.testing.assert_array_equal(loaded_labels, labels)
    assert np.unique(loaded_groups).size == 6

    _, _, subject_groups = emg_classifier.load_feature_files([path])
    assert np.all(subject_groups == 1)


@pytest.mark.parametrize("classifier", [emg_classifier, image_classifier])
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_evaluation_keeps_sources_disjoint_and_fits_scalers_on_training_only(
    tmp_path, monkeypatch, classifier
):
    paths = []
    subjects = [10, 20, 10, 20, 30, 30]
    rng = np.random.default_rng(10)
    for index, subject in enumerate(subjects):
        payload = _archive_payload(classifier)
        payload["subject_id"] = subject
        payload["group_ids"] = np.zeros(8, dtype=int)
        key = "features" if classifier is emg_classifier else "canny_ext"
        payload[key] = np.column_stack((np.arange(index * 8, (index + 1) * 8), rng.normal(size=8)))
        path = tmp_path / f"source-{index}.npz"
        np.savez(path, **payload)
        paths.append(path)
    features, labels, groups = classifier.load_feature_files(paths)
    if classifier is emg_classifier:
        np.testing.assert_array_equal(groups, np.repeat(subjects, 8))
    sources = np.repeat(np.arange(len(paths)), 8)
    expected_training = []
    scaler_training = []
    original_score = classifier.cross_val_score
    original_fit = StandardScaler.fit

    def score_spy(estimator, X, y, **kwargs):
        cv = kwargs["cv"]
        splits = list(cv.split(X, y, kwargs.get("groups"))) if hasattr(cv, "split") else cv
        for train, test in splits:
            assert set(sources[train]).isdisjoint(sources[test])
            assert set(groups[train]).isdisjoint(groups[test])
            assert set(train).isdisjoint(test)
            assert len(train) + len(test) == len(y)
            expected_training.append(tuple(X[train, 0]))
        kwargs["cv"] = splits
        return original_score(estimator, X, y, **kwargs)

    def fit_spy(self, X, y=None, **kwargs):
        scaler_training.append(tuple(X[:, 0]))
        fitted = original_fit(self, X, y, **kwargs)
        np.testing.assert_allclose(self.mean_, X.mean(axis=0))
        return fitted

    monkeypatch.setattr(classifier, "cross_val_score", score_spy)
    monkeypatch.setattr(StandardScaler, "fit", fit_spy)
    scores = classifier.evaluate_models(features, labels, groups, n_splits=3)

    assert {"LogReg", "SVM" if classifier is emg_classifier else "LinDisc"} <= scores.keys()
    assert all(values.shape == (3,) for values in scores.values())
    assert len(expected_training) == 3 * len(scores)
    assert Counter(scaler_training) == Counter(expected_training)


def test_grouped_evaluation_rejects_a_single_recording():
    labels = np.tile([0, 1], 4)
    features = labels[:, None].astype(float)

    with pytest.raises(ValueError, match="at least two independent groups"):
        emg_classifier.evaluate_models(features, labels, np.zeros(labels.size))


@pytest.mark.parametrize("classifier", [emg_classifier, image_classifier])
def test_loader_blocks_pickle_deserialization_in_otherwise_valid_archive(
    tmp_path, monkeypatch, classifier
):
    path = tmp_path / "unsafe.npz"
    payload = _archive_payload(classifier)
    np.savez(path, **payload)
    classifier.load_feature_files([path])
    key = "features" if classifier is emg_classifier else "canny_ext"
    payload[key] = payload[key].astype(object)
    np.savez(path, **payload)
    original_load = np.load
    pickle_settings = []

    def load_spy(*args, **kwargs):
        pickle_settings.append(kwargs.get("allow_pickle"))
        return original_load(*args, **kwargs)

    def forbidden_deserialization(*args, **kwargs):
        pytest.fail("object archive reached pickle deserialization")

    monkeypatch.setattr(np, "load", load_spy)
    monkeypatch.setattr(pickle, "load", forbidden_deserialization)
    with pytest.raises(ValueError, match="Object arrays cannot be loaded when allow_pickle=False"):
        classifier.load_feature_files([path])
    assert pickle_settings == [False]


@pytest.mark.parametrize("classifier", [emg_classifier, image_classifier])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_loaders_reject_duplicate_input_identities_before_loading(
    tmp_path, monkeypatch, classifier, alias
):
    path = tmp_path / "source.npz"
    np.savez(path, **_archive_payload(classifier))
    other = tmp_path / "alias.npz"
    if alias == "symlink":
        other.symlink_to(path)
    elif alias == "hardlink":
        other.hardlink_to(path)
    else:
        other = path

    def forbidden_load(*args, **kwargs):
        pytest.fail("duplicate inputs must be rejected before loading")

    monkeypatch.setattr(np, "load", forbidden_load)
    with pytest.raises(ValueError, match="duplicate input file"):
        classifier.load_feature_files([path, other])


@pytest.mark.parametrize("classifier", [emg_classifier, image_classifier])
@pytest.mark.parametrize("version", [2.9, 2.1, np.nan, np.inf, True, 1, "v3", "2.9", [2, 2]])
def test_loaders_reject_invalid_versions(tmp_path, classifier, version):
    payload = _archive_payload(classifier)
    payload["schema_version"] = version
    path = tmp_path / "invalid-version.npz"
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="schema_version.*must be 2"):
        classifier.load_feature_files([path])


@pytest.mark.parametrize("classifier", [emg_classifier, image_classifier])
@pytest.mark.parametrize("version", [2, 2.0, "2", "2.0", "v2", "v2.0", b"2"])
def test_loaders_accept_recognized_versions(tmp_path, classifier, version):
    payload = _archive_payload(classifier)
    payload["schema_version"] = version
    path = tmp_path / "valid-version.npz"
    np.savez(path, **payload)
    features, _, _ = classifier.load_feature_files([path])
    assert features.shape[0] == 8


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_constant_features_still_allow_adaboost_majority_baseline():
    labels = np.repeat([0, 1], [16, 8])
    with pytest.warns(UserWarning) as warnings:
        scores = image_classifier.evaluate_models(np.ones((24, 2)), labels, n_splits=2)
    assert {
        str(warning.message).split(":")[0]
        for warning in warnings
        if issubclass(warning.category, UserWarning)
    } == {
        "Skipping LinDisc",
        "Skipping GaussianNB",
    }
    np.testing.assert_allclose(scores["ABC"], [2 / 3, 2 / 3])


@pytest.mark.parametrize(
    "key,value",
    [
        ("label_space", 123),
        ("label_space", ""),
        ("label_space", "  "),
        ("label_space", ["a", "b"]),
        ("emg_sampling_frequency", "2048"),
        ("emg_sampling_frequency", 0),
        ("emg_sampling_frequency", -2048),
        ("emg_sampling_frequency", np.inf),
        ("emg_sampling_frequency", True),
        ("window_duration_seconds", "0.25"),
        ("window_duration_seconds", 0),
        ("window_duration_seconds", -0.25),
        ("window_duration_seconds", np.nan),
        ("emg_epoch_samples", "512"),
        ("emg_epoch_samples", 0),
        ("emg_epoch_samples", -512),
        ("emg_epoch_samples", 512.9),
        ("emg_epoch_samples", np.inf),
        ("emg_epoch_samples", True),
    ],
)
def test_emg_loader_rejects_semantically_invalid_metadata(tmp_path, key, value):
    payload = _archive_payload(emg_classifier)
    payload[key] = value
    path = tmp_path / "invalid-metadata.npz"
    np.savez(path, **payload)
    with pytest.raises(ValueError, match=key):
        emg_classifier.load_feature_files([path])


def test_emg_loader_rejects_inconsistent_epoch_duration(tmp_path):
    payload = _archive_payload(emg_classifier)
    payload["window_duration_seconds"] = 0.5
    path = tmp_path / "inconsistent-duration.npz"
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="window duration must match"):
        emg_classifier.load_feature_files([path])


@pytest.mark.parametrize("key", ["extensor_grid_shape", "flexor_grid_shape"])
@pytest.mark.parametrize(
    "shape", [[1, 2.9], [0, 2], [-1, 2], [1, np.nan], [1, np.inf], ["1", "2"], [True, True], [2]]
)
def test_emg_loader_rejects_invalid_grid_dimensions(tmp_path, key, shape):
    payload = _muscle_payload()
    payload[key] = shape
    path = tmp_path / "invalid-grid.npz"
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="positive integer dimensions"):
        emg_classifier.load_feature_files([path])


@pytest.mark.parametrize("key", emg_classifier.MUSCLE_FEATURE_KEYS)
def test_emg_loader_matches_each_feature_width_to_its_muscle_grid(tmp_path, key):
    payload = _muscle_payload()
    path = tmp_path / "muscles.npz"
    np.savez(path, **payload)
    features, _, _ = emg_classifier.load_feature_files([path])
    assert features.shape == (8, 20)
    payload[key] = np.ones((8, 2 if key.endswith("_flex") else 3))
    np.savez(path, **payload)
    with pytest.raises(ValueError, match=f"{key!r}.*muscle grid width"):
        emg_classifier.load_feature_files([path])


@pytest.mark.parametrize(
    "first,second,compatible",
    [
        (None, None, True),
        (["mV", "mV"], ["mV", "mV"], True),
        (["mV", "mV"], ["mV", "V"], False),
        (None, ["mV", "mV"], False),
        (["mV", "mV"], None, False),
    ],
)
def test_emg_units_participate_in_dense_compatibility(tmp_path, first, second, compatible):
    paths = []
    for index, units in enumerate((first, second)):
        payload = _archive_payload(emg_classifier)
        if units is not None:
            payload["emg_units"] = units
        path = tmp_path / f"units-{index}.npz"
        np.savez(path, **payload)
        paths.append(path)
    if compatible:
        features, _, _ = emg_classifier.load_feature_files(paths)
        assert features.shape == (16, 2)
    else:
        with pytest.raises(ValueError, match="feature metadata signature"):
            emg_classifier.load_feature_files(paths)


@pytest.mark.parametrize("units", [[], "mV", [1, 2], ["mV", ""], [["mV"]]])
def test_emg_loader_rejects_invalid_unit_metadata(tmp_path, units):
    payload = _archive_payload(emg_classifier)
    payload["emg_units"] = units
    path = tmp_path / "units.npz"
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="emg_units"):
        emg_classifier.load_feature_files([path])


def test_emg_loader_rejects_incompatible_window_metadata(tmp_path: Path):
    paths = []
    for index, duration in enumerate((0.25, 0.5)):
        path = tmp_path / f"hyser-{index}.npz"
        np.savez_compressed(
            path,
            schema_version=2,
            label_space="hyser_1dof_finger_v1",
            window_duration_seconds=duration,
            emg_sampling_frequency=2048.0,
            emg_epoch_samples=round(duration * 2048),
            subject_id=index + 1,
            labels=np.array([1, 2]),
            features=np.ones((2, 2)),
            feature_names=np.array(["rms:ED-1", "rms:FD-1"]),
        )
        paths.append(path)

    with pytest.raises(ValueError, match="feature metadata signature"):
        emg_classifier.load_feature_files(paths)


def test_image_loader_requires_fixed_shape_schema(tmp_path: Path):
    path = tmp_path / "images.npz"
    arrays = {key: np.ones((8, 4, 4), dtype=float) for key in image_classifier.FEATURE_KEYS}
    np.savez_compressed(
        path,
        schema_version=2,
        label_space="test_movements_v1",
        image_feature_signature="canny-harris-v1",
        movement_id=np.tile([0, 1], 4),
        group_ids=np.repeat([0, 1], 4),
        **arrays,
    )

    features, labels, groups = image_classifier.load_feature_files([path])

    assert features.shape == (8, 64)
    assert labels.shape == groups.shape == (8,)


def test_image_loader_rejects_missing_schema_version(tmp_path: Path):
    path = tmp_path / "images.npz"
    arrays = {key: np.ones((4, 2, 2), dtype=float) for key in image_classifier.FEATURE_KEYS}
    np.savez_compressed(path, movement_id=np.arange(4), **arrays)

    with pytest.raises(ValueError, match="schema_version"):
        image_classifier.load_feature_files([path])


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_image_evaluation_uses_valid_knn_size_for_small_folds():
    rng = np.random.default_rng(7)
    labels = np.tile([0, 1], 8)
    groups = np.repeat(np.arange(4), 4)
    features = rng.normal(size=(labels.size, 3)) + labels[:, None]

    scores = image_classifier.evaluate_models(features, labels, groups, n_splits=2)

    assert all(np.all(np.isfinite(values)) for values in scores.values())


@pytest.mark.parametrize("case", ["tiny", "constant", "constant_within_class", "constant_fold"])
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_image_evaluation_warns_and_skips_inapplicable_models(case):
    labels = np.tile([0, 1], 2 if case == "tiny" else 4)
    groups = np.repeat([0, 1], labels.size // 2)
    if case == "tiny":
        features = np.arange(labels.size, dtype=float)[:, None]
    elif case == "constant":
        features = np.ones((labels.size, 2))
    elif case == "constant_fold":
        features = np.array([0, 0, 0, 0, 0, 1, 2, 3], dtype=float)[:, None]
    else:
        features = labels.astype(float)[:, None]

    with pytest.warns(UserWarning) as caught:
        scores = image_classifier.evaluate_models(features, labels, groups, n_splits=2)

    assert any("Skipping LinDisc: fold" in str(warning.message) for warning in caught)
    assert "LinDisc" not in scores
    assert {"LogReg", "DecTree", "KNN", "MLPC", "RFC"} <= scores.keys()
    if case in {"constant", "constant_fold"}:
        assert "GaussianNB" not in scores
        assert "ABC" not in scores
    assert all(values.shape == (2,) and np.all(np.isfinite(values)) for values in scores.values())


def test_image_evaluation_checks_realized_training_class_counts(monkeypatch):
    labels = np.tile([0, 1], 4)
    features = np.arange(labels.size, dtype=float)[:, None]

    def single_class_split(self, X, y, groups=None):
        yield np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        yield np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    monkeypatch.setattr(image_classifier.StratifiedGroupKFold, "split", single_class_split)
    with pytest.raises(ValueError, match="fold 1 requires at least two training classes"):
        image_classifier.evaluate_models(features, labels, np.repeat([0, 1], 4), n_splits=2)


def test_image_evaluation_does_not_swallow_unexpected_model_errors(monkeypatch):
    def broken_fit(*args, **kwargs):
        raise RuntimeError("unexpected estimator failure")

    monkeypatch.setattr(image_classifier.LinearDiscriminantAnalysis, "fit", broken_fit)
    rng = np.random.default_rng(3)
    with pytest.raises(RuntimeError, match="unexpected estimator failure"):
        image_classifier.evaluate_models(rng.normal(size=(16, 3)), np.tile([0, 1], 8), n_splits=2)


@pytest.mark.parametrize("classifier", [emg_classifier, image_classifier])
@pytest.mark.parametrize("existing", [False, True])
def test_plot_failure_is_atomic_and_closes_figure(tmp_path, monkeypatch, classifier, existing):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    path = tmp_path / "scores.png"
    if existing:
        path.write_bytes(b"previous plot")
    initial_figures = plt.get_fignums()

    def failed_save(self, temporary, **kwargs):
        assert temporary != path
        Path(temporary).write_bytes(b"partial output")
        raise OSError("plot write failed")

    monkeypatch.setattr(Figure, "savefig", failed_save)
    with pytest.raises(OSError, match="plot write failed"):
        classifier._save_score_plot({"LogReg": np.array([0.5, 1.0])}, path, overwrite=existing)
    assert plt.get_fignums() == initial_figures
    assert set(tmp_path.iterdir()) == ({path} if existing else set())
    if existing:
        assert path.read_bytes() == b"previous plot"


@pytest.mark.parametrize("classifier", [emg_classifier, image_classifier])
def test_plot_publishes_and_requires_explicit_overwrite(tmp_path, classifier):
    import matplotlib.pyplot as plt

    path = tmp_path / "plots" / "scores.png"
    initial_figures = plt.get_fignums()
    classifier._save_score_plot({"LogReg": np.array([0.5, 1.0])}, path)
    original = path.read_bytes()
    assert original.startswith(b"\x89PNG")
    with pytest.raises(FileExistsError):
        classifier._save_score_plot({"LogReg": np.array([0.1, 0.2])}, path)
    assert path.read_bytes() == original
    classifier._save_score_plot({"LogReg": np.array([0.1, 0.2])}, path, overwrite=True)
    assert path.read_bytes() != original
    assert list(path.parent.iterdir()) == [path]
    assert plt.get_fignums() == initial_figures
