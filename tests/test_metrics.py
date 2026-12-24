"""Tests for regression and smoothing metrics."""

import numpy as np
import pandas as pd
import pytest

from finger_impedance.core.functions import (
    evaluate_regression_metrics,
    mape,
    moving_average,
    nrmse1,
    nrmse2,
    pct_change,
    r_square,
    rmse,
    rmspe,
    vaf,
)


@pytest.mark.parametrize("metric", [mape, rmse, nrmse1, nrmse2, rmspe, vaf, r_square])
@pytest.mark.parametrize("real_shape, estimate_shape", [((3,), (3, 1)), ((1, 3), (3,))])
def test_metrics_normalize_equivalent_singleton_shapes(metric, real_shape, estimate_shape):
    real = np.array([1.0, 2.0, 4.0])
    estimate = np.array([2.0, 2.0, 3.0])

    assert metric(real.reshape(real_shape), estimate.reshape(estimate_shape)) == pytest.approx(
        metric(real, estimate)
    )


@pytest.mark.parametrize("metric", [mape, rmse, nrmse1, nrmse2, rmspe, vaf, r_square])
@pytest.mark.parametrize("shape", [(3, 2), (2,), (3, 1, 1)])
def test_metrics_reject_incompatible_shapes(metric, shape):
    with pytest.raises(ValueError):
        metric(np.array([1.0, 2.0, 4.0]), np.ones(shape))


def test_integer_metrics_and_evaluator_use_float_arithmetic():
    real = np.array([-32768, 0, 32767], dtype=np.int16)
    estimate = np.array([32767, 0, -32768], dtype=np.int16)
    expected_rmse = np.sqrt(2 * 65535.0**2 / 3)
    expected_vaf = 100 * (1 - (2 * 65535.0**2 / 3) / (2147418113 / 3 - 1 / 9))

    assert rmse(real, estimate) == pytest.approx(expected_rmse)
    assert rmspe(real, estimate[:, None]) == pytest.approx(expected_rmse)
    assert nrmse1(real, estimate) == pytest.approx(expected_rmse / 65535)
    assert nrmse2(real, estimate) == pytest.approx(expected_rmse / 32768)
    assert vaf(real, estimate[:, None]) == pytest.approx(expected_vaf)

    result = evaluate_regression_metrics(y_true=real, y_pred=estimate[:, None], index="force")
    row = result.loc["force"]
    assert row["MAE"] == pytest.approx(2 * 65535 / 3)
    assert row["MSE"] == pytest.approx(expected_rmse**2)
    assert row["RMSE"] == pytest.approx(expected_rmse)
    assert row["RMSEP"] == pytest.approx(expected_rmse)
    assert row["nRMSE1"] == pytest.approx(100 * expected_rmse / 65535)
    assert row["nRMSE2"] == pytest.approx(100 * expected_rmse / 32768)
    assert row["vaf"] == pytest.approx(expected_vaf)
    assert row["R2"] == pytest.approx(expected_vaf)


def test_rmspe_preserves_vector_error_convention_for_multiple_outputs():
    real = np.array([[1, 4], [2, 5], [3, 6]])
    estimate = real + np.array([1, 3])
    result = evaluate_regression_metrics(y_true=real, y_pred=estimate, index="force")

    assert rmspe(real, estimate) == pytest.approx(np.sqrt(10))
    assert result.loc["force", "RMSEP"] == pytest.approx(np.sqrt(5))


def test_rmse_supports_current_scikit_learn():
    assert rmse(np.array([0.0, 1.0]), np.array([0.0, 2.0])) == np.sqrt(0.5)


def test_vaf_uses_reference_variance():
    real = np.array([1.0, 2.0, 3.0])
    estimate = np.array([2.0, 4.0, 6.0])

    assert vaf(real, estimate) == 0.0


def test_pct_change_uses_initial_value_as_denominator():
    values = pd.DataFrame({"force": [10.0, 20.0]})

    np.testing.assert_allclose(pct_change(values)["force"], [0.0, 1.0])


def test_moving_average_preserves_a_constant_tail():
    np.testing.assert_allclose(moving_average(np.full(5, 7.0), 3), 7.0)


def test_normalized_errors_reject_undefined_reference_scales():
    constant = np.ones(3)

    with np.testing.assert_raises(ValueError):
        nrmse1(constant, constant)
    with np.testing.assert_raises(ValueError):
        nrmse2(np.zeros(3), np.zeros(3))
    with np.testing.assert_raises(ValueError):
        vaf(constant, constant)


def test_regression_metrics_are_exact_for_a_perfect_prediction():
    values = np.array([1.0, 2.0, 3.0])

    metrics = evaluate_regression_metrics(y_true=values, y_pred=values, index="force")

    assert metrics.loc["force", "R2"] == 100.0
    assert metrics.loc["force", "RMSE"] == 0.0
    assert metrics.loc["force", "vaf"] == 100.0
    assert r_square(values, values) == 1.0


def test_regression_metrics_use_y_true_as_the_reference():
    y_true = np.array([1.0, 2.0, 4.0])
    y_pred = np.array([2.0, 2.0, 2.0])

    metrics = evaluate_regression_metrics(y_true=y_true, y_pred=y_pred, index="force")

    assert metrics.loc["force", "R2"] < 0
    assert metrics.loc["force", "vaf"] < 100
