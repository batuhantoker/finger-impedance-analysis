"""Tests for Butterworth filter design and application."""

import numpy as np
import pytest

from finger_impedance.core.functions import (
    butter_bandpass,
    butter_lowpass,
    butter_lowpass_filter,
    data_preprocess,
    zero_lag_filter,
)

FS = 2048
N = 4096


def _sine(freq: float, n: int = N, fs: float = FS) -> np.ndarray:
    t = np.arange(n) / fs
    return np.sin(2 * np.pi * freq * t)


class TestButterLowpass:
    def test_returns_ba_tuple(self):
        b, a = butter_lowpass(100.0, FS)
        assert len(b) > 0
        assert len(a) > 0

    def test_coefficients_are_finite(self):
        b, a = butter_lowpass(100.0, FS, order=4)
        assert np.all(np.isfinite(b))
        assert np.all(np.isfinite(a))

    def test_output_length_matches_input(self):
        x = _sine(10.0)
        y = butter_lowpass_filter(x, 100.0, FS, order=4)
        assert y.shape == x.shape

    def test_attenuates_high_frequencies(self):
        # A 500 Hz component should be strongly attenuated by a 100 Hz lowpass
        x_low = _sine(10.0)
        x_high = _sine(500.0)
        y_low = butter_lowpass_filter(x_low, 100.0, FS, order=4)
        y_high = butter_lowpass_filter(x_high, 100.0, FS, order=4)
        assert np.std(y_low) > np.std(y_high) * 10

    def test_multichannel_filter_uses_sample_axis(self):
        x = np.repeat(_sine(10.0)[:, np.newaxis], 4, axis=1)
        y = butter_lowpass_filter(x, 100.0, FS, order=4)

        np.testing.assert_allclose(y[:, 0], y[:, -1])


class TestButterBandpass:
    def test_returns_ba_tuple(self):
        b, a = butter_bandpass(15.0, 350.0, FS)
        assert len(b) > 0
        assert len(a) > 0

    def test_coefficients_are_finite(self):
        b, a = butter_bandpass(15.0, 350.0, FS)
        assert np.all(np.isfinite(b))
        assert np.all(np.isfinite(a))


class TestZeroLagFilter:
    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_narrow_band_is_stable_and_zero_phase(self, axis):
        fs = 1000
        t = np.arange(20_000) / fs
        carrier = np.sin(2 * np.pi * 10 * t)
        data = np.column_stack((carrier, 2 * carrier + np.sin(2 * np.pi * 100 * t)))
        if axis != 0:
            data = data.T

        result = zero_lag_filter(data, 9, 11, fs, order=5, axis=axis)

        assert result.shape == data.shape
        assert np.all(np.isfinite(result))
        if axis != 0:
            result = result.T
        interior = slice(5000, -5000)
        np.testing.assert_allclose(result[interior, 0], carrier[interior], atol=0.002)
        np.testing.assert_allclose(result[interior, 1], 2 * carrier[interior], atol=0.004)

    def test_output_length_matches_input(self):
        x = _sine(100.0)
        y = zero_lag_filter(x, 15.0, 350.0, FS, order=4)
        assert y.shape == x.shape

    def test_passband_signal_preserved(self):
        # A 100 Hz component is in the 15–350 Hz passband; energy should be retained
        x = _sine(100.0)
        y = zero_lag_filter(x, 15.0, 350.0, FS, order=4)
        assert np.std(y) > 0.1

    def test_stopband_signal_attenuated(self):
        # A 1 Hz component is below the 15 Hz lowcut and should be suppressed
        x = _sine(1.0)
        y = zero_lag_filter(x, 15.0, 350.0, FS, order=4)
        assert np.std(y) < 0.1

    def test_multichannel_data_is_filtered_over_time(self):
        x = np.repeat(_sine(100.0)[:, np.newaxis], 64, axis=1)
        y = zero_lag_filter(x, 15.0, 350.0, FS, order=4)

        assert y.shape == x.shape
        assert np.std(y[:, 0]) > 0.5
        np.testing.assert_allclose(y[:, 0], y[:, -1])


def test_preprocessing_preserves_signed_signal_for_spectral_features():
    processed = data_preprocess(_sine(100.0), FS, 15.0, 350.0)

    assert np.min(processed) < -0.5
    assert np.max(processed) > 0.5
