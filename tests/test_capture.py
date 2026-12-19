import pytest

from pyperfanalytics.returns import (
    down_capture,
    gain_deviation,
    loss_deviation,
    up_capture,
    up_down_ratios,
)


def test_capture_ratios(managers_data):
    # Benchmarks from R PerformanceAnalytics 2.1.0:
    # geometric=TRUE (default):  Up 0.3215403, Down 0.3770993
    # geometric=FALSE:           Up 0.6346612, Down 0.2076304
    ra = managers_data["HAM1"]
    rb = managers_data["SP500 TR"]

    assert up_capture(ra, rb) == pytest.approx(0.3215403, abs=1e-6)
    assert down_capture(ra, rb) == pytest.approx(0.3770993, abs=1e-6)
    assert up_capture(ra, rb, geometric=False) == pytest.approx(0.6346612, abs=1e-6)
    assert down_capture(ra, rb, geometric=False) == pytest.approx(0.2076304, abs=1e-6)


def test_up_down_ratios_methods(managers_data):
    ra = managers_data["HAM1"]
    rb = managers_data["SP500 TR"]

    assert up_down_ratios(ra, rb, method="Capture", side="Up") == pytest.approx(0.3215403, abs=1e-6)
    assert up_down_ratios(ra, rb, method="Capture", side="Up", geometric=False) == pytest.approx(0.6346612, abs=1e-6)


def test_deviation_metrics(managers_data):
    # Benchmark from R:
    # Gain Deviation: 0.01693097
    # Loss Deviation: 0.02113806
    ra = managers_data["HAM1"]

    gd = gain_deviation(ra)
    ld = loss_deviation(ra)

    assert gd == pytest.approx(0.01693097, abs=1e-7)
    assert ld == pytest.approx(0.02113806, abs=1e-7)
