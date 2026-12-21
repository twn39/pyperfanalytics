import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from pyperfanalytics import charts as pa_charts


@pytest.fixture
def sample_data():
    """Create sample returns data for testing charts."""
    dates = pd.date_range(start="2020-01-01", periods=100, freq="B")
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "Asset_A": np.random.normal(0.001, 0.02, 100),
            "Asset_B": np.random.normal(0.0005, 0.015, 100),
            "Benchmark": np.random.normal(0.0008, 0.018, 100),
        },
        index=dates,
    )
    return df


@pytest.mark.parametrize("geometric, wealth_index", [(True, False), (False, True), (False, False)])
def test_chart_cum_returns(sample_data, geometric, wealth_index):
    fig = pa_charts.chart_cum_returns(
        sample_data[["Asset_A", "Asset_B"]], geometric=geometric, wealth_index=wealth_index
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    assert len(fig.data[0].x) == 100
    if wealth_index:
        assert fig.layout.yaxis.title.text == "Value of $1"
    else:
        assert fig.layout.yaxis.title.text == "Cumulative Return"


def test_chart_bar_returns(sample_data):
    fig = pa_charts.chart_bar_returns(sample_data[["Asset_A"]], colorset=["blue"])
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert fig.data[0].type == "bar"


@pytest.mark.parametrize("geometric", [True, False])
def test_chart_drawdown(sample_data, geometric):
    fig = pa_charts.chart_drawdown(sample_data[["Asset_A", "Asset_B"]], geometric=geometric)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    assert all(val <= 0 for val in fig.data[0].y if pd.notna(val))


def test_charts_performance_summary(sample_data):
    fig = pa_charts.charts_performance_summary(sample_data[["Asset_A", "Asset_B"]], wealth_index=True, height=900)
    assert isinstance(fig, go.Figure)
    # 3 subplots * 2 assets
    assert len(fig.data) == 6
    assert fig.layout.height == 900
    assert fig.layout.barmode == "overlay"
    assert fig.layout.yaxis.title.text == "Value of $1"
    # Consistent per-asset colors across all 3 subplots
    assert fig.data[0].line.color == fig.data[2].marker.color == fig.data[4].line.color
    assert fig.data[1].line.color == fig.data[3].marker.color == fig.data[5].line.color


@pytest.mark.parametrize("methods", [
    "HistoricalVaR",
    ["ModifiedVaR", "GaussianES"]
])
def test_chart_bar_var(sample_data, methods):
    fig = pa_charts.chart_bar_var(
        sample_data["Asset_A"], methods=methods, width=20, show_horizontal=True, height=520
    )
    assert isinstance(fig, go.Figure)
    # Data traces: 1 bar + N line traces for VaR/ES
    assert len(fig.data) > 1
    assert fig.layout.height == 520
    assert fig.layout.yaxis.tickformat == ".1%"


def test_chart_var_sensitivity(sample_data):
    fig = pa_charts.chart_var_sensitivity(sample_data["Asset_A"], height=540)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 6  # 6 default methods
    assert fig.layout.height == 540
    assert fig.layout.xaxis.tickformat == ".0%"
    assert fig.layout.yaxis.tickformat == ".1%"
    # VaR solid, ES dashed, paired by estimator family
    assert fig.data[0].line.dash == "solid"
    assert fig.data[3].line.dash == "dash"
    assert fig.data[0].line.color == fig.data[3].line.color


def test_chart_rolling_performance(sample_data):
    fig = pa_charts.chart_rolling_performance(
        sample_data[["Asset_A"]], width=20, FUN="sharpe_ratio", annualize=True, height=520
    )
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 520
    # Leading warm-up NaNs trimmed from plotted x-axis
    assert len(fig.data[0].x) == len(sample_data) - 19

    fig_pct = pa_charts.chart_rolling_performance(sample_data[["Asset_A"]], width=20, FUN="return_annualized")
    assert fig_pct.layout.yaxis.tickformat == ".1%"


def test_charts_rolling_performance_and_rolling_mean(sample_data):
    fig_rp = pa_charts.charts_rolling_performance(sample_data[["Asset_A", "Asset_B"]], width=20, height=820)
    assert isinstance(fig_rp, go.Figure)
    assert fig_rp.layout.height == 820
    assert fig_rp.data[0].legendgroup == fig_rp.data[1].legendgroup == fig_rp.data[2].legendgroup
    assert fig_rp.data[0].line.color == fig_rp.data[1].line.color == fig_rp.data[2].line.color

    fig_rm = pa_charts.chart_rolling_mean(sample_data["Asset_A"], width=20, height=500)
    assert isinstance(fig_rm, go.Figure)
    assert fig_rm.layout.height == 500
    assert len(fig_rm.data) == 3
    assert fig_rm.data[0].legendgroup == fig_rm.data[1].legendgroup
    assert fig_rm.data[0].showlegend is False


@pytest.mark.parametrize("methods", [
    ["add.normal"],
    ["add.density", "add.risk"]
])
def test_chart_histogram(sample_data, methods):
    fig = pa_charts.chart_histogram(sample_data["Asset_A"], methods=methods, height=520)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 520
    assert fig.data[0].name == "Density"
    assert fig.layout.xaxis.tickformat == ".1%"


def test_chart_boxplot(sample_data):
    fig = pa_charts.chart_boxplot(sample_data[["Asset_A", "Asset_B"]], colorset=["#1f77b4", "#ff7f0e"], width=900)
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "box"
    assert fig.data[0].line.color == "#1f77b4"
    assert fig.data[1].line.color == "#ff7f0e"
    assert fig.data[0].boxmean is True
    assert fig.layout.width == 900


def test_chart_qqplot(sample_data):
    fig = pa_charts.chart_qqplot(sample_data[["Asset_A"]], height=600)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 600
    assert fig.layout.yaxis.tickformat == ".1%"
    assert "R²=" in fig.data[1].name


def test_chart_correlation(sample_data):
    fig_p = pa_charts.chart_correlation(sample_data, method="pearson", height=640)
    fig_s = pa_charts.chart_correlation(sample_data, method="spearman")
    assert isinstance(fig_p, go.Figure)
    assert fig_p.layout.height == 640
    # Diagonal now includes Histogram + KDE line
    assert fig_p.data[0].type == "histogram"
    assert fig_p.data[1].type == "scatter"
    # Spearman produces different correlation text than Pearson
    p_texts = [t.text[0] for t in fig_p.data if getattr(t, "mode", None) == "text"]
    s_texts = [t.text[0] for t in fig_s.data if getattr(t, "mode", None) == "text"]
    assert p_texts != s_texts


def test_chart_rolling_correlation(sample_data):
    fig = pa_charts.chart_rolling_correlation(
        sample_data[["Asset_A", "Asset_B"]], sample_data[["Benchmark"]], width=20, height=520
    )
    assert isinstance(fig, go.Figure)
    assert isinstance(fig.data, tuple)
    assert len(fig.data) == 2
    assert fig.layout.height == 520
    assert fig.data[0].line.color != fig.data[1].line.color


def test_chart_risk_return_scatter(sample_data):
    fig = pa_charts.chart_risk_return_scatter(sample_data, height=580)
    assert isinstance(fig, go.Figure)
    assert isinstance(fig.data, tuple)
    assert fig.data[0].type == "scatter"
    assert fig.layout.height == 580
    assert fig.layout.showlegend is False
    assert fig.layout.xaxis.tickformat == ".1%"
    assert fig.layout.yaxis.tickformat == ".1%"


def test_chart_relative_performance(sample_data):
    fig = pa_charts.chart_relative_performance(sample_data["Asset_A"], sample_data["Benchmark"], height=510)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 510


def test_chart_capture_ratios(sample_data):
    fig = pa_charts.chart_capture_ratios(sample_data[["Asset_A", "Asset_B"]], sample_data[["Benchmark"]], height=580)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 580
    assert fig.layout.showlegend is False
    assert fig.layout.xaxis.tickformat == ".0%"
    assert fig.layout.yaxis.tickformat == ".0%"


def test_chart_rolling_regression(sample_data):
    fig = pa_charts.chart_rolling_regression(sample_data["Asset_A"], sample_data["Benchmark"], width=20, height=530)
    assert isinstance(fig, go.Figure)
    assert isinstance(fig.data, tuple)
    # Default is Beta. One asset, one benchmark -> 1 trace
    assert len(fig.data) == 1
    assert fig.layout.height == 530


def test_charts_rolling_regression(sample_data):
    fig = pa_charts.charts_rolling_regression(
        sample_data[["Asset_A", "Asset_B"]], sample_data[["Benchmark"]], width=20, height=920
    )
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 920
    # Consistent per-asset colors and legendgroups across all 3 subplots
    assert fig.data[0].line.color == fig.data[2].line.color == fig.data[4].line.color
    assert fig.data[1].line.color == fig.data[3].line.color == fig.data[5].line.color
    assert fig.data[0].legendgroup == fig.data[2].legendgroup == fig.data[4].legendgroup


def test_chart_acf(sample_data):
    unnamed = sample_data["Asset_A"].rename(None)
    fig = pa_charts.chart_acf(unnamed, height=480)
    assert isinstance(fig, go.Figure)
    assert isinstance(fig.data, tuple)
    assert fig.data[0].type == "bar"  # ACF bars
    assert fig.layout.height == 480
    assert "None" not in fig.layout.title.text


def test_chart_acf_plus(sample_data):
    # Short series (n=24) must not crash statsmodels pacf nlags < n // 2 constraint
    fig = pa_charts.chart_acf_plus(sample_data["Asset_A"].iloc[:24].rename(None), height=680)
    assert isinstance(fig, go.Figure)
    assert isinstance(fig.data, tuple)
    assert len(fig.data) >= 2
    assert fig.layout.height == 680
    assert "None" not in fig.layout.title.text


def test_chart_events(sample_data):
    # Create pseudo event dates
    events = [sample_data.index[20], sample_data.index[50]]
    fig = pa_charts.chart_events(sample_data["Asset_A"], dates=events, pre=10, post=10, width=820)
    assert isinstance(fig, go.Figure)
    assert fig.layout.width == 820
    assert len(fig.data[0].x) == 21
    assert "00:00:00" not in fig.data[0].name


def test_chart_snail_trail(sample_data):
    fig = pa_charts.chart_snail_trail(sample_data["Asset_A"], sample_data["Benchmark"], width=20, height=580)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 580
    assert fig.layout.xaxis.tickformat == ".1%"
    assert fig.layout.yaxis.tickformat == ".1%"


def test_chart_stacked_bar(sample_data):
    fig = pa_charts.chart_stacked_bar(sample_data, height=510)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 510


def test_chart_component_returns(sample_data):
    weights = [0.4, 0.4, 0.2]
    fig = pa_charts.chart_component_returns(sample_data, weights=weights, height=520)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 520
    assert fig.layout.yaxis.title.text == "Contribution"
    assert fig.layout.yaxis.tickformat == ".1%"


def test_chart_ecdf(sample_data):
    fig = pa_charts.chart_ecdf(sample_data[["Asset_A", "Asset_B"]], colorset=["#2ca02c", "#d62728"], height=510)
    assert isinstance(fig, go.Figure)
    assert isinstance(fig.data, tuple)
    assert len(fig.data) == 2
    assert fig.layout.height == 510
    assert fig.layout.xaxis.tickformat == ".1%"
    assert fig.data[1].fillcolor == "rgba(44, 160, 44, 0.12)"


def test_chart_scatter(sample_data):
    fig = pa_charts.chart_scatter(sample_data["Asset_A"], sample_data["Benchmark"], height=540)
    assert isinstance(fig, go.Figure)
    assert fig.layout.height == 540
    assert fig.layout.xaxis.tickformat == ".1%"
    assert fig.layout.yaxis.tickformat == ".1%"
