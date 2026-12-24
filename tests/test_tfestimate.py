"""Tests for the tfest transfer function estimator."""

import numpy as np
import pytest
from scipy import signal

from finger_impedance.core.tfestimate import tfest

FS = 512
N = 512


def _signals():
    """Return a pair (u, y) of synthetic signals."""
    rng = np.random.default_rng(7)
    t = np.arange(N) / FS
    u = np.sin(2 * np.pi * 10 * t) + 0.1 * rng.standard_normal(N)
    y = np.sin(2 * np.pi * 10 * t + np.pi / 4) + 0.1 * rng.standard_normal(N)
    return u, y


class TestTfestInstantiation:
    def test_can_create(self):
        u, y = _signals()
        tf = tfest(u, y)
        assert tf is not None

    def test_attributes_initialised(self):
        u, y = _signals()
        tf = tfest(u, y)
        assert tf.res is None
        assert tf.H is None
        assert tf.frequency is None

    def test_rejects_multichannel_arrays(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            tfest(np.ones((10, 2)), np.ones((10, 2)))


class TestTransferFunctionH:
    @pytest.mark.parametrize("method", ["h1", "h2", "fft"])
    @pytest.mark.parametrize("phase", [-np.pi / 3, np.pi / 4])
    def test_recovers_nonzero_phase_and_gain(self, method, phase):
        t = np.arange(N) / FS
        u = np.sin(2 * np.pi * 10 * t)
        y = 2.5 * np.sin(2 * np.pi * 10 * t + phase)

        response, frequency = tfest(u, y).transfer_function_H(FS, method=method)
        index = np.flatnonzero(np.isclose(frequency, 10))

        assert len(index) == 1
        np.testing.assert_allclose(response[index[0]], 2.5 * np.exp(1j * phase), atol=1e-12)

    @pytest.mark.parametrize("fs", [0, -1, np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("method", ["h1", "h2", "fft"])
    def test_rejects_invalid_sampling_frequency(self, fs, method):
        u, y = _signals()

        with pytest.raises(ValueError, match="fs must be"):
            tfest(u, y).transfer_function_H(fs, method=method)

    def test_fft_method_returns_arrays(self):
        u, y = _signals()
        tf = tfest(u, y)
        H, freq = tf.transfer_function_H(FS, method="fft")
        assert H is not None
        assert freq is not None
        assert len(H) == len(freq)

    def test_h1_method_returns_arrays(self):
        u, y = _signals()
        tf = tfest(u, y)
        H, freq = tf.transfer_function_H(FS, method="h1")
        assert len(H) == len(freq)

    def test_h2_method_returns_arrays(self):
        u, y = _signals()
        tf = tfest(u, y)
        H, freq = tf.transfer_function_H(FS, method="h2")
        assert len(H) == len(freq)

    def test_unknown_method_raises(self):
        u, y = _signals()
        tf = tfest(u, y)
        with pytest.raises(ValueError, match="unknown transfer-function method"):
            tf.transfer_function_H(FS, method="bogus")

    def test_zero_input_has_no_transfer_function(self):
        tf = tfest(np.zeros(N), np.ones(N))

        with pytest.raises(ValueError, match="no measurable frequency content"):
            tf.transfer_function_H(FS, method="fft")

    def test_fft_frequency_and_gain_are_correct(self):
        t = np.arange(N) / FS
        u = np.sin(2 * np.pi * 10 * t)
        H, freq = tfest(u, 2 * u).transfer_function_H(FS, method="fft")
        ten_hz = np.flatnonzero(np.isclose(freq, 10.0))

        assert len(ten_hz) == 1
        np.testing.assert_allclose(H[ten_hz[0]], 2.0)

    @pytest.mark.parametrize("method", ["h1", "h2"])
    def test_spectral_estimators_recover_known_gain(self, method):
        t = np.arange(N) / FS
        u = np.sin(2 * np.pi * 10 * t)
        H, freq = tfest(u, 2 * u).transfer_function_H(FS, method=method)
        index = np.argmin(np.abs(freq - 10.0))

        assert freq[index] == pytest.approx(10.0)
        assert H[index] == pytest.approx(2.0)

    def test_h1_and_h2_are_distinct_with_output_noise(self):
        local_rng = np.random.default_rng(11)
        u = local_rng.standard_normal(2048)
        y = 2 * u + local_rng.standard_normal(2048)

        h1, _ = tfest(u, y).transfer_function_H(FS, method="h1", nperseg=256)
        h2, _ = tfest(u, y).transfer_function_H(FS, method="h2", nperseg=256)

        assert not np.allclose(h1, h2)


class TestEstimate:
    @pytest.mark.parametrize("already_fitted", [False, True])
    def test_recovers_first_order_coefficients_and_complex_response(self, already_fitted):
        fs = 128
        t = np.arange(1024) / fs
        frequencies = np.array([0.5, 1, 2, 4, 8, 16])
        phases = np.arange(len(frequencies)) * 0.3
        response = 6 / (2j * np.pi * frequencies + 3)
        angles = 2 * np.pi * frequencies[:, None] * t + phases[:, None]
        u = np.cos(angles).sum(axis=0)
        y = (np.abs(response)[:, None] * np.cos(angles + np.angle(response)[:, None])).sum(axis=0)
        tf = tfest(u, y)
        if already_fitted:
            assert tf.estimate(0, 0, fs, method="h1").success

        result = tf.estimate(
            0, 1, fs, method="fft", options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 2000}
        )

        assert result.success
        assert tf.res is result
        assert (tf.nzeros, tf.npoles, tf.numerator_count) == (0, 1, 1)
        np.testing.assert_allclose(tf.frequency, frequencies)
        np.testing.assert_allclose(tf.H, response, rtol=1e-12)
        fitted = tf.get_transfer_function()
        np.testing.assert_allclose(fitted.num, [6], rtol=1e-7)
        np.testing.assert_allclose(fitted.den, [1, 3], rtol=1e-7)
        probe_frequencies = np.array([0.1, 0.75, 3, 10, 25])
        _, fitted_response = signal.freqresp(fitted, w=2 * np.pi * probe_frequencies)
        np.testing.assert_allclose(
            fitted_response, 6 / (2j * np.pi * probe_frequencies + 3), rtol=1e-7
        )

    @pytest.mark.parametrize(
        "overrides",
        [
            {"fs": 0},
            {"fs": np.nan},
            {"fs": np.inf},
            {"method": "bogus"},
            {"nperseg": N},
            {"options": {"initial_simplex": np.ones((1, 1))}},
        ],
    )
    def test_failed_refit_preserves_complete_fitted_state(self, overrides):
        u = np.random.default_rng(8).standard_normal(N)
        tf = tfest(u, 2 * u)
        assert tf.estimate(0, 0, FS, method="fft").success
        previous = (tf.res, tf.frequency, tf.H, tf.nzeros, tf.npoles, tf.numerator_count)
        fitted = tf.get_transfer_function()
        kwargs = {"fs": FS / 2, "method": "h1", **overrides}

        with pytest.raises(ValueError):
            tf.estimate(1, 2, **kwargs)

        assert tf.res is previous[0]
        assert tf.frequency is previous[1]
        assert tf.H is previous[2]
        assert (tf.nzeros, tf.npoles, tf.numerator_count) == previous[3:]
        np.testing.assert_array_equal(tf.get_transfer_function().num, fitted.num)
        np.testing.assert_array_equal(tf.get_transfer_function().den, fitted.den)

    @pytest.mark.parametrize("already_fitted", [False, True])
    def test_nonconvergent_fit_does_not_publish_partial_state(self, already_fitted):
        u = np.random.default_rng(8).standard_normal(N)
        tf = tfest(u, 2 * u)
        if already_fitted:
            assert tf.estimate(0, 0, FS, method="fft").success
        previous = (tf.res, tf.frequency, tf.H, tf.nzeros, tf.npoles, tf.numerator_count)

        result = tf.estimate(1, 2, FS / 2, method="h1", options={"maxiter": 1})

        assert not result.success
        assert tf.res is previous[0]
        assert tf.frequency is previous[1]
        assert tf.H is previous[2]
        assert (tf.nzeros, tf.npoles, tf.numerator_count) == previous[3:]

    def test_estimate_fft_returns_result(self):
        u = np.random.default_rng(9).standard_normal(N)
        y = 2 * u
        tf = tfest(u, y)
        result = tf.estimate(
            0,
            0,
            FS,
            method="fft",
            options={"xatol": 1e-2, "disp": False},
        )
        assert result.success
        np.testing.assert_allclose(result.x, [2.0], atol=1e-2)

    def test_bode_estimate_after_fit(self):
        u = np.random.default_rng(10).standard_normal(N)
        y = 2 * u
        tf = tfest(u, y)
        tf.estimate(
            0,
            0,
            FS,
            method="fft",
            options={"xatol": 1e-2, "disp": False},
        )
        w, mag = tf.bode_estimate()
        assert len(w) > 0
        np.testing.assert_allclose(mag, 20 * np.log10(2), atol=0.1)

    def test_bode_estimate_before_fit_raises(self):
        u, y = _signals()
        tf = tfest(u, y)
        with pytest.raises(RuntimeError):
            tf.bode_estimate()

    def test_negative_regularization_is_rejected(self):
        u, y = _signals()

        with pytest.raises(ValueError, match="non-negative"):
            tfest(u, y).estimate(0, 0, FS, regularization=-1)
