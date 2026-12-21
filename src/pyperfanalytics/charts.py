import inspect
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pyperfanalytics.drawdowns import drawdowns


def _to_rgba(color: str, alpha: float) -> str:
    c = color.strip()
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) == 6:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return f"rgba({r}, {g}, {b}, {alpha})"
    if c.startswith("rgb(") and c.endswith(")"):
        return f"rgba({c[4:-1]}, {alpha})"
    return color


def chart_cum_returns(
    R: pd.Series | pd.DataFrame,
    wealth_index: bool = False,
    geometric: bool = True,
    begin: str = "axis",
    title: str = "Cumulative Returns",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a cumulative returns chart using Plotly.

    Matches R's `chart.CumReturns` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    wealth_index : bool, default False
        If True, the series starts at $1. If False, starts at $0.
    geometric : bool, default True
        If True, uses geometric compounding (1+R). If False, uses arithmetic (sum).
    begin : str, default "axis"
        Not fully implemented. In R, determines if the chart starts at the first value or axis.
    title : str, default "Cumulative Returns"
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object.
    r"""
    if isinstance(R, pd.Series):
        R = R.to_frame()

    fig = go.Figure()
    colors = _get_colors(colorset)

    one = 0 if wealth_index else 1
    y_fmt = ".2f" if wealth_index else ".1%"

    for i, col in enumerate(R.columns):
        series = R[col].dropna()
        if series.empty:
            continue

        if geometric:
            cum_ret = (1 + series).cumprod() - one
        else:
            cum_ret = (1 - one) + series.cumsum()

        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=cum_ret.index,
                y=cum_ret.values,
                mode="lines",
                name=str(col),
                line=dict(color=color, width=2),
                hovertemplate=f"<b>{col}</b>: %{{y:{y_fmt}}}<extra></extra>",
            )
        )

    yaxis_cfg: dict = dict(
        gridcolor="#ECEBEA",
        showgrid=True,
        zeroline=not wealth_index,
        zerolinecolor="#9E9D9B",
        zerolinewidth=1,
    )
    if not wealth_index:
        yaxis_cfg["tickformat"] = ".0%"

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Date",
        yaxis_title="Cumulative Return" if not wealth_index else "Value of $1",
        yaxis=yaxis_cfg,
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=80, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_bar_returns(
    R: pd.Series | pd.DataFrame, title: str = "Returns", colorset: list[str] | None = None, **kwargs
) -> go.Figure:
    r"""
    Create a bar chart of period returns.

    Matches R's `chart.Bar` logic. Uses 'overlay' mode to maintain bar thickness.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    title : str, default "Returns"
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object.
    r"""
    if isinstance(R, pd.Series):
        R = R.to_frame()

    fig = go.Figure()
    colors = _get_colors(colorset)
    bar_opacity = 0.85 if len(R.columns) == 1 else 0.65

    for i, col in enumerate(R.columns):
        series = R[col].dropna()
        color = colors[i % len(colors)]

        fig.add_trace(
            go.Bar(
                x=series.index,
                y=series.values,
                name=str(col),
                marker_color=color,
                marker_line_width=0,
                opacity=bar_opacity,
                hovertemplate=f"<b>{col}</b>: %{{y:.2%}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Date",
        yaxis_title="Return",
        yaxis=dict(
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#2C2B2A",
            zerolinewidth=1.2,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        barmode="overlay",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=80, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_drawdown(
    R: pd.Series | pd.DataFrame,
    geometric: bool = True,
    title: str = "Drawdown (Underwater)",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a professional drawdown (underwater) chart showing losses from peak.

    Matches R's `chart.Drawdown` logic with enhanced interactive styling.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    geometric : bool, default True
        If True, uses geometric compounding for drawdown calculation.
    title : str, default "Drawdown (Underwater)"
        Chart title.
    colorset : list[str], optional
        List of colors for the traces. If None, uses a professional semantic palette.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with semi-transparent area fill.
    r"""
    dd = drawdowns(R, geometric=geometric)
    if isinstance(dd, pd.Series):
        dd = dd.to_frame()

    fig = go.Figure()
    colors = _get_colors(colorset)
    fill_alpha = 0.28 if len(dd.columns) == 1 else 0.18

    for i, col in enumerate(dd.columns):
        series = dd[col].dropna()
        line_color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=str(col),
                fill="tozeroy",
                line=dict(color=line_color, width=1.8),
                fillcolor=_to_rgba(line_color, fill_alpha),
                hovertemplate=f"<b>{col}</b>: %{{y:.2%}}<extra></extra>",
            )
        )

    dd_min = float(dd.min().min()) if not dd.empty else -0.05
    if np.isnan(dd_min):
        dd_min = -0.05

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Date",
        yaxis_title="Drawdown",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=65, r=35, t=80, b=55),
        yaxis=dict(
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#2C2B2A",
            zerolinewidth=1.8,
            gridcolor="#ECEBEA",
            showgrid=True,
            ticksuffix=" ",
            range=[min(dd_min * 1.1, -0.05), 0.015],
        ),
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True, linecolor="#2C2B2A"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(255, 255, 255, 0)"),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def charts_performance_summary(
    R: pd.Series | pd.DataFrame,
    geometric: bool = True,
    wealth_index: bool = False,
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a combined dashboard containing Cumulative Returns, Period Returns, and Drawdown.

    Matches R's `charts.PerformanceSummary` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    geometric : bool, default True
        If True, uses geometric compounding.
    wealth_index : bool, default False
        If True, cumulative returns start at $1. If False, start at $0.
    main : str, optional
        Title for the dashboard.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with 3 subplots.
    r"""
    if isinstance(R, pd.Series):
        R = R.to_frame()

    if main is None:
        main = f"{R.columns[0]} Performance"

    colors = _get_colors(colorset)
    n_cols = len(R.columns)
    bar_opacity = 0.85 if n_cols == 1 else 0.65
    fill_alpha = 0.28 if n_cols == 1 else 0.18
    top_title = "Wealth Index ($1)" if wealth_index else "Cumulative Return"
    top_y_label = "Value of $1" if wealth_index else "Cum. Return"
    top_y_fmt = ".2f" if wealth_index else ".1%"

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(top_title, "Period Returns", "Drawdown"),
        row_heights=[0.48, 0.26, 0.26],
    )

    one = 0 if wealth_index else 1
    for i, col in enumerate(R.columns):
        series = R[col].dropna()
        if series.empty:
            continue

        if geometric:
            cum_ret = (1 + series).cumprod() - one
        else:
            cum_ret = (1 - one) + series.cumsum()

        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=cum_ret.index,
                y=cum_ret.values,
                name=str(col),
                legendgroup=str(col),
                line=dict(color=color, width=2),
                hovertemplate=f"<b>{col}</b>: %{{y:{top_y_fmt}}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    for i, col in enumerate(R.columns):
        series = R[col].dropna()
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Bar(
                x=series.index,
                y=series.values,
                name=str(col),
                legendgroup=str(col),
                showlegend=False,
                marker_color=color,
                marker_line_width=0,
                opacity=bar_opacity,
                hovertemplate=f"<b>{col}</b>: %{{y:.2%}}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    dd = drawdowns(R, geometric=geometric)
    if isinstance(dd, pd.Series):
        dd = dd.to_frame()
    for i, col in enumerate(dd.columns):
        series = dd[col].dropna()
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                name=str(col),
                legendgroup=str(col),
                showlegend=False,
                fill="tozeroy",
                line=dict(color=color, width=1.6),
                fillcolor=_to_rgba(color, fill_alpha),
                hovertemplate=f"<b>{col}</b>: %{{y:.2%}}<extra></extra>",
            ),
            row=3,
            col=1,
        )

    dd_min = float(dd.min().min()) if not dd.empty else -0.05
    if np.isnan(dd_min):
        dd_min = -0.05

    fig.update_layout(
        height=850,
        title=dict(text=main, x=0.5, xanchor="center", y=0.98, font=dict(size=18, color="#2C2B2A")),
        barmode="overlay",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=70, r=35, t=105, b=50),
    )

    fig.update_yaxes(
        title_text=top_y_label,
        tickformat=None if wealth_index else ".0%",
        gridcolor="#ECEBEA",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Return",
        tickformat=".1%",
        zeroline=True,
        zerolinecolor="#2C2B2A",
        zerolinewidth=1,
        gridcolor="#ECEBEA",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="Drawdown",
        tickformat=".1%",
        zeroline=True,
        zerolinecolor="#2C2B2A",
        zerolinewidth=1.5,
        gridcolor="#ECEBEA",
        range=[min(dd_min * 1.12, -0.05), 0.025],
        row=3,
        col=1,
    )
    fig.update_xaxes(gridcolor="#ECEBEA")

    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_bar_var(
    R: pd.Series | pd.DataFrame,
    width: int = 0,
    gap: int = 12,
    methods: str | list[str] | None = None,
    p: float = 0.95,
    main: str | None = None,
    colorset: list[str] | None = None,
    show_symmetric: bool = False,
    show_horizontal: bool = False,
    **kwargs,
) -> go.Figure:
    r"""
    Plot periodic returns as a bar chart with interactive risk metric overlays.

    Matches R's `chart.BarVaR` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    width : int, default 0
        Window width for rolling calculation. If 0, an expanding window is used.
    gap : int, default 12
        Minimum number of periods before the first risk value is calculated.
    methods : str or list[str], optional
        List of risk metrics (e.g., ["ModifiedVaR", "GaussianVaR"]).
    p : float, default 0.95
        Confidence level for risk calculation.
    main : str, optional
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    show_symmetric : bool, default False
        If True, plots the upper-tail threshold (symmetric around zero).
    show_horizontal : bool, default False
        If True, adds a horizontal line at the latest risk value.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with bar returns and risk metric line overlays.
    r"""
    if methods is None:
        methods = ["ModifiedVaR", "GaussianVaR"]

    from pyperfanalytics.risk import es_gaussian, es_historical, es_modified, var_gaussian, var_historical, var_modified
    from pyperfanalytics.utils import _extract_scalar

    if isinstance(R, pd.Series):
        R = R.to_frame()

    if isinstance(methods, str):
        methods = [methods]

    fig = go.Figure()
    colors = _get_colors(colorset)

    col = R.columns[0]
    series = R[col].dropna()

    fig.add_trace(
        go.Bar(
            x=series.index,
            y=series.values,
            name="Return",
            marker_color="#D3D3D3",
            marker_line_width=0,
            opacity=0.75,
            hovertemplate="<b>Return</b>: %{y:.2%}<extra></extra>",
        )
    )

    risk_mapping = {
        "ModifiedVaR": var_modified,
        "GaussianVaR": var_gaussian,
        "HistoricalVaR": var_historical,
        "ModifiedES": es_modified,
        "GaussianES": es_gaussian,
        "HistoricalES": es_historical,
        "StdDev": lambda x, **kw: x.std(ddof=1),
    }

    hlines: list[tuple[float, str, str]] = []

    for i, method in enumerate(methods):
        if method == "none":
            continue

        func = risk_mapping.get(method)
        if not func:
            continue

        risk_vals = []
        for t in range(1, len(series) + 1):
            if width == 0:
                if t < gap:
                    risk_vals.append(np.nan)
                else:
                    window = series.iloc[:t]
                    risk_vals.append(-_extract_scalar(func(window, p=p)))
            else:
                if t < width:
                    risk_vals.append(np.nan)
                else:
                    window = series.iloc[t - width : t]
                    risk_vals.append(-_extract_scalar(func(window, p=p)))

        risk_series = pd.Series(risk_vals, index=series.index)
        color = colors[i % len(colors)]

        valid_risk = risk_series.dropna()
        latest_val = float(valid_risk.iloc[-1]) if not valid_risk.empty else None

        fig.add_trace(
            go.Scatter(
                x=risk_series.index,
                y=risk_series.values,
                mode="lines",
                name=method,
                line=dict(color=color, width=2.2),
                hovertemplate=f"<b>{method}</b>: %{{y:.2%}}<extra></extra>",
            )
        )

        if show_horizontal and latest_val is not None:
            fig.add_hline(y=latest_val, line_dash="dot", line_color=color, line_width=1.2)
            hlines.append((latest_val, method, color))

        if show_symmetric:
            fig.add_trace(
                go.Scatter(
                    x=risk_series.index,
                    y=-np.asarray(risk_series.values, dtype=float),
                    mode="lines",
                    name=f"{method} (Upper)",
                    line=dict(color=color, dash="dash", width=1.1),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    if hlines:
        # Sort ascending and enforce vertical separation so close labels never overlap
        hlines.sort(key=lambda item: item[0])
        y_span = float(series.max() - series.min()) if len(series) > 0 else 0.1
        min_gap = max(y_span * 0.065, 1e-4)
        placed_y: list[float] = []
        for y_val, method, color in hlines:
            label_y = y_val
            if placed_y and label_y - placed_y[-1] < min_gap:
                label_y = placed_y[-1] + min_gap
            placed_y.append(label_y)
            fig.add_annotation(
                x=0.005,
                xref="paper",
                y=label_y,
                yref="y",
                text=f"Latest {method}: {y_val:.2%}",
                showarrow=False,
                xanchor="left",
                yanchor="middle",
                font=dict(size=11, color=color),
                bgcolor="rgba(255, 255, 255, 0.88)",
                borderpad=2,
            )

    fig.update_layout(
        title=dict(
            text=main or f"{col} Returns with Risk Thresholds",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title="Date",
        yaxis_title="Return / Risk",
        yaxis=dict(
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#2C2B2A",
            zerolinewidth=1.2,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=80, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_rolling_performance(
    R: pd.Series | pd.DataFrame,
    width: int = 12,
    FUN: str | Callable = "return_annualized",
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Wrapper to chart any performance metric over a rolling window.

    Matches R's `chart.RollingPerformance` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    width : int, default 12
        Rolling window size.
    FUN : str, default "return_annualized"
        Name of the function to apply over the rolling window.
    main : str, optional
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to the `FUN` function or Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with time-series line chart.
    r"""
    if isinstance(R, pd.Series):
        R = R.to_frame()

    if callable(FUN):
        func = FUN
        fun_label = getattr(FUN, "__name__", str(FUN))
    else:
        import pyperfanalytics.capm as capm_mod
        import pyperfanalytics.core as core_mod
        import pyperfanalytics.drawdowns as dd_mod
        import pyperfanalytics.returns as returns_mod
        import pyperfanalytics.risk as risk_mod
        import pyperfanalytics.utils as utils_mod

        func = None
        for mod in (core_mod, capm_mod, returns_mod, risk_mod, dd_mod, utils_mod):
            candidate = getattr(mod, FUN, None)
            if callable(candidate):
                func = candidate
                break
        if func is None:
            raise ValueError(f"Function {FUN} not found in pyperfanalytics.")
        fun_label = FUN

    fun_kwargs: dict[str, Any] = {}
    layout_kwargs: dict[str, Any] = {}
    try:
        sig_params = inspect.signature(func).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    except (TypeError, ValueError):
        sig_params = {}
        has_var_kw = True

    valid_layout_props = getattr(go.Layout, "_valid_props", frozenset())
    for k, v in kwargs.items():
        if k in sig_params:
            fun_kwargs[k] = v
        elif has_var_kw and k not in valid_layout_props and k.split("_", 1)[0] not in valid_layout_props:
            fun_kwargs[k] = v
        else:
            layout_kwargs[k] = v

    # Pre-resolve scale once outside the rolling loop when func accepts it
    if "scale" not in fun_kwargs and "scale" in sig_params and isinstance(R.index, pd.DatetimeIndex):
        from pyperfanalytics.utils import _get_scale

        fun_kwargs["scale"] = _get_scale(R)

    from pyperfanalytics.utils import apply_rolling

    results = apply_rolling(R, width=width, func=func, **fun_kwargs)
    plot_df = results.dropna(how="all")
    if plot_df.empty:
        plot_df = results

    pct_metrics = {
        "return_annualized",
        "return_cumulative",
        "std_dev",
        "std_dev_annualized",
        "downside_deviation",
        "semi_deviation",
        "max_drawdown",
        "average_drawdown",
        "var",
        "es",
        "tracking_error",
        "active_premium",
        "capm_alpha",
        "mean",
    }
    display_label = fun_label.replace("_", " ").title()
    for abbr in ("Var", "Es", "Cdar", "Capm"):
        if display_label == abbr or f" {abbr}" in display_label or f"{abbr} " in display_label:
            display_label = display_label.replace(abbr, abbr.upper() if abbr != "Var" else "VaR")

    colors = _get_colors(colorset)
    fig = go.Figure()
    for i, col in enumerate(plot_df.columns):
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df[col],
                mode="lines",
                name=str(col),
                line=dict(color=color, width=1.8),
            )
        )

    vals = plot_df.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    if finite.size > 0 and finite.min() < 0 < finite.max():
        fig.add_hline(y=0, line_dash="dot", line_color="#8A8885", line_width=1, opacity=0.8)

    yaxis_cfg: dict[str, Any] = dict(title=display_label, gridcolor="#ECEBEA", zeroline=False)
    if fun_label.lower() in pct_metrics:
        yaxis_cfg["tickformat"] = ".1%"

    fig.update_layout(
        title=dict(
            text=main or f"Rolling {width}-Period {display_label}",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis=dict(title="Date", gridcolor="#ECEBEA", showline=True, linecolor="#D3D2D0"),
        yaxis=yaxis_cfg,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=30, t=80, b=55),
    )
    if layout_kwargs:
        fig.update_layout(**layout_kwargs)

    return fig


def chart_var_sensitivity(
    R: pd.Series | pd.DataFrame,
    methods: list[str] | None = None,
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a chart of VaR and ES estimates across a range of confidence levels.

    Matches R's `chart.VaRSensitivity` logic. Shows how risk estimates change
    between 89% and 99% confidence levels.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets. Only the first column is used if a DataFrame is passed.
    methods : list[str], optional
        List of risk metrics to plot (e.g., ["GaussianVaR", "ModifiedVaR"]).
    main : str, optional
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object showing risk metrics vs. confidence level.
    r"""
    if methods is None:
        methods = ["GaussianVaR", "ModifiedVaR", "HistoricalVaR", "GaussianES", "ModifiedES", "HistoricalES"]

    from pyperfanalytics.risk import es_gaussian, es_historical, es_modified, var_gaussian, var_historical, var_modified
    from pyperfanalytics.utils import _extract_scalar

    if isinstance(R, pd.DataFrame):
        series = R.iloc[:, 0].dropna()
    else:
        series = R.dropna()

    p_seq = np.linspace(0.89, 0.99, 21)

    risk_mapping = {
        "GaussianVaR": var_gaussian,
        "ModifiedVaR": var_modified,
        "HistoricalVaR": var_historical,
        "GaussianES": es_gaussian,
        "ModifiedES": es_modified,
        "HistoricalES": es_historical,
    }

    fig = go.Figure()
    base_colors = _get_colors(colorset)
    # Pair VaR/ES by estimator family when no custom colorset is provided
    family_colors = {
        "Gaussian": base_colors[0],
        "Modified": base_colors[1],
        "Historical": base_colors[2],
    }

    for i, method in enumerate(methods):
        func = risk_mapping.get(method)
        if not func:
            continue

        vals = [-_extract_scalar(func(series, p=p)) for p in p_seq]
        is_es = method.endswith("ES")
        family = method[:-2] if is_es else (method[:-3] if method.endswith("VaR") else "")
        if colorset:
            color = colorset[i % len(colorset)]
        else:
            color = family_colors.get(family, base_colors[i % len(base_colors)])

        fig.add_trace(
            go.Scatter(
                x=p_seq,
                y=vals,
                mode="lines+markers",
                name=method,
                line=dict(color=color, width=2.2, dash="dash" if is_es else "solid"),
                marker=dict(size=5, symbol="diamond" if is_es else "circle"),
                opacity=0.92,
                hovertemplate=f"<b>{method}</b>: %{{y:.2%}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=main or "Risk Confidence Sensitivity",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title="Confidence Level",
        yaxis_title="VaR / Expected Shortfall",
        xaxis=dict(
            tickformat=".0%",
            range=[0.888, 0.992],
            dtick=0.02,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        yaxis=dict(
            tickformat=".1%",
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=85, b=55),
        template="plotly_white",
        hovermode="x unified",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_histogram(
    R: pd.Series | pd.DataFrame,
    breaks: int = 30,
    methods: list[str] | None = None,
    p: float = 0.95,
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a histogram of returns with optional curve fits and risk markers.

    Matches R's `chart.Histogram` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets. Only the first column is used if a DataFrame is passed.
    breaks : int, default 30
        Number of bins for the histogram.
    methods : list[str], optional
        Overlay types to add: "add.density", "add.normal", "add.risk".
    p : float, default 0.95
        Confidence level for risk markers.
    main : str, optional
        Chart title.
    colorset : list[str], optional
        List of colors for the histogram and overlays.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with histogram and optional line/marker overlays.
    r"""
    if methods is None:
        methods = ["add.density", "add.normal", "add.risk"]

    from scipy.stats import gaussian_kde, norm

    from pyperfanalytics.risk import var_historical, var_modified
    from pyperfanalytics.utils import _extract_scalar

    if isinstance(R, pd.DataFrame):
        series = R.iloc[:, 0].dropna()
    else:
        series = R.dropna()

    fig = go.Figure()
    colors = _get_colors(colorset)
    is_density = any(m in methods for m in ["add.density", "add.normal"])

    bar_color = colorset[0] if colorset else "#D3D3D3"
    normal_color = colorset[1] if colorset and len(colorset) > 1 else colors[0]
    kde_color = colorset[2] if colorset and len(colorset) > 2 else colors[2]

    fig.add_trace(
        go.Histogram(
            x=series,
            nbinsx=breaks,
            name="Density" if is_density else "Frequency",
            histnorm="probability density" if is_density else "",
            marker_color=bar_color,
            marker_line_color="white",
            marker_line_width=0.6,
            opacity=0.75,
        )
    )

    x_range = np.linspace(series.min(), series.max(), 200)

    if "add.normal" in methods:
        mu, std = series.mean(), series.std(ddof=1)
        p_normal = norm.pdf(x_range, mu, std)
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=p_normal,
                mode="lines",
                name="Normal Dist",
                line=dict(color=normal_color, width=2.2),
            )
        )

    if "add.density" in methods:
        kde = gaussian_kde(series)
        p_kde = kde(x_range)
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=p_kde,
                mode="lines",
                name="KDE",
                line=dict(color=kde_color, width=2.2),
            )
        )

    if "add.risk" in methods:
        mvar = -_extract_scalar(var_modified(series, p=p))
        hvar = -_extract_scalar(var_historical(series, p=p))
        risk_lines = sorted(
            [
                (mvar, f"{p:.0%} ModVaR ({mvar:.2%})", "#d62728"),
                (hvar, f"{p:.0%} HistVaR ({hvar:.2%})", "#ff7f0e"),
            ],
            key=lambda item: item[0],
        )
        # Fan labels outward (left / right) so closely spaced VaR lines never overlap
        positions = [("top left", -4), ("top right", 4)]
        for (val, label, color), (pos, xshift) in zip(risk_lines, positions, strict=True):
            fig.add_vline(
                x=val,
                line_dash="dash",
                line_color=color,
                line_width=1.8,
                annotation_text=label,
                annotation_position=pos,
                annotation_textangle=-90,
                annotation_xshift=xshift,
                annotation_font=dict(size=11, color=color),
                annotation_bgcolor="rgba(255, 255, 255, 0.85)",
            )

    fig.update_layout(
        title=dict(
            text=main or f"Histogram of {series.name if hasattr(series, 'name') else 'Returns'}",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title="Returns",
        yaxis_title="Density" if is_density else "Frequency",
        xaxis=dict(tickformat=".1%", gridcolor="#ECEBEA", showgrid=True),
        yaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=85, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_boxplot(
    R: pd.Series | pd.DataFrame,
    sort_by: str | None = None,
    sort_ascending: bool = True,
    main: str = "Return Distribution Comparison",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a horizontal box and whiskers plot to compare return distributions.

    Matches R's `chart.Boxplot` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    sort_by : str, optional
        Sort assets by "mean", "median", or "variance".
    sort_ascending : bool, default True
        If True, sorts in ascending order.
    main : str, default "Return Distribution Comparison"
        Chart title.
    colorset : list[str], optional
        List of colors for the boxes.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with horizontal box plots and outlier markers.
    r"""
    if isinstance(R, pd.Series):
        R = R.to_frame()

    if sort_by == "mean":
        cols = R.mean().sort_values(ascending=sort_ascending).index
    elif sort_by == "median":
        cols = R.median().sort_values(ascending=sort_ascending).index
    elif sort_by == "variance":
        cols = R.var().sort_values(ascending=sort_ascending).index
    else:
        cols = R.columns[::-1]

    fig = go.Figure()
    base_colors = _get_colors(colorset)

    for i, col in enumerate(cols):
        line_color = colorset[i % len(colorset)] if colorset else base_colors[0]
        fill_color = _to_rgba(line_color, 0.32)
        fig.add_trace(
            go.Box(
                x=R[col],
                name=str(col),
                marker=dict(
                    color=line_color,
                    size=5,
                    outliercolor="#d62728",
                    line=dict(width=1, color="#d62728"),
                ),
                fillcolor=fill_color,
                line=dict(color=line_color, width=1.6),
                boxmean=True,
                boxpoints="outliers",
                orientation="h",
            )
        )

    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Returns",
        yaxis_title="Assets",
        template="plotly_white",
        showlegend=False,
        height=max(420, 55 * len(cols) + 120),
        margin=dict(l=80, r=35, t=75, b=55),
        xaxis=dict(
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#2C2B2A",
            zerolinewidth=1.3,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        yaxis=dict(automargin=True),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_qqplot(R: pd.Series | pd.DataFrame, main: str | None = None, **kwargs) -> go.Figure:
    r"""
    Create a Quantile-Quantile plot with a normal reference and confidence bands.

    Matches R's `chart.QQPlot` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets. Only the first column is used if a DataFrame is passed.
    main : str, optional
        Chart title.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with scatter plot, reference line, and shaded confidence area.
    r"""
    from scipy import stats

    if isinstance(R, pd.DataFrame):
        series = R.iloc[:, 0].dropna()
    else:
        series = R.dropna()

    # 1. Calculate theoretical quantiles
    (osm, osr), (slope, intercept, r) = stats.probplot(series, dist="norm")

    fig = go.Figure()

    # 2. Add Confidence Bands (approximate 95%)
    # Standard error of quantiles
    n = len(series)
    x_range = np.linspace(osm.min(), osm.max(), 100)
    y_line = slope * x_range + intercept

    # Simple approximation for confidence bands
    # Based on the formula: SE(q) = (1/f(q)) * sqrt(p(1-p)/n)
    # For a normal distribution, f(q) is the PDF.
    p = stats.norm.cdf(x_range)
    se = (1.0 / stats.norm.pdf(x_range)) * np.sqrt(p * (1 - p) / n) * float(slope)

    colors = _get_colors(None)
    point_color = colors[0]
    ref_color = colors[3]

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_range, x_range[::-1]]),
            y=np.concatenate([y_line + 1.96 * se, (y_line - 1.96 * se)[::-1]]),
            fill="toself",
            fillcolor=_to_rgba(ref_color, 0.12),
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% CI",
            showlegend=True,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_range,
            y=y_line,
            mode="lines",
            name=f"Normal Reference (R²={r**2:.3f})",
            line=dict(color=ref_color, width=2, dash="dash"),
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=osm,
            y=osr,
            mode="markers",
            name="Sample Quantiles",
            marker=dict(size=7, color=point_color, opacity=0.7, line=dict(width=0.6, color="white")),
            hovertemplate="Theoretical: %{x:.2f}<br>Sample: %{y:.2%}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=main or f"Normal Q-Q Plot: {series.name if hasattr(series, 'name') else 'Returns'}",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title="Theoretical Quantiles",
        yaxis_title="Sample Quantiles",
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True, zeroline=True, zerolinecolor="#D3D3D3"),
        yaxis=dict(tickformat=".1%", gridcolor="#ECEBEA", showgrid=True, zeroline=True, zerolinecolor="#D3D3D3"),
        template="plotly_white",
        margin=dict(l=65, r=35, t=85, b=55),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_correlation(
    R: pd.Series | pd.DataFrame, main: str = "Correlation Matrix", method: str = "pearson", **kwargs
) -> go.Figure:
    r"""
    Visualization of a Correlation Matrix with distributions and scatter plots.

    Matches R's `chart.Correlation` logic.
    - Diagonal: Histogram + Density.
    - Lower Triangle: Scatter plots with linear regression lines.
    - Upper Triangle: Correlation coefficients with significance stars.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    main : str, default "Correlation Matrix"
        Chart title.
    method : str, default "pearson"
        Correlation method (passed to `pearsonr` or similar).
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with N x N subplots.
    r"""
    from scipy.stats import gaussian_kde, kendalltau, pearsonr, spearmanr

    corr_funcs = {
        "pearson": pearsonr,
        "spearman": spearmanr,
        "kendall": kendalltau,
    }
    corr_func = corr_funcs.get(method.lower())
    if corr_func is None:
        raise ValueError(f"Unknown correlation method: {method!r}. Expected 'pearson', 'spearman', or 'kendall'.")

    if isinstance(R, pd.Series):
        R = R.to_frame()

    R = R.dropna()
    cols = R.columns
    n = len(cols)
    colors = _get_colors(None)
    scatter_color = colors[0]
    line_color = colors[3]

    fig = make_subplots(
        rows=n,
        cols=n,
        shared_xaxes=False,
        shared_yaxes=False,
        vertical_spacing=0.05,
        horizontal_spacing=0.05,
        column_titles=[str(c) for c in cols] if n < 10 else None,
        row_titles=[str(c) for c in cols] if n < 10 else None,
    )

    for i in range(n):
        for j in range(n):
            row_idx = i + 1
            col_idx = j + 1

            x_data = R.iloc[:, j]
            y_data = R.iloc[:, i]

            if i == j:
                fig.add_trace(
                    go.Histogram(
                        x=x_data,
                        name=str(cols[j]),
                        histnorm="probability density",
                        showlegend=False,
                        marker_color="#D3D3D3",
                        marker_line_color="white",
                        marker_line_width=0.5,
                        nbinsx=20,
                    ),
                    row=row_idx,
                    col=col_idx,
                )
                if len(x_data) > 2 and float(np.ptp(x_data.to_numpy(dtype=float))) > 0:
                    kde = gaussian_kde(x_data)
                    x_grid = np.linspace(float(x_data.min()), float(x_data.max()), 100)
                    fig.add_trace(
                        go.Scatter(
                            x=x_grid,
                            y=kde(x_grid),
                            mode="lines",
                            line=dict(color=scatter_color, width=1.6),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=row_idx,
                        col=col_idx,
                    )
                fig.update_yaxes(showticklabels=False, gridcolor="#ECEBEA", row=row_idx, col=col_idx)
                fig.update_xaxes(
                    showticklabels=(i == n - 1),
                    tickformat=".0%",
                    nticks=4,
                    gridcolor="#ECEBEA",
                    row=row_idx,
                    col=col_idx,
                )

            elif i > j:
                fig.add_trace(
                    go.Scatter(
                        x=x_data,
                        y=y_data,
                        mode="markers",
                        marker=dict(size=4.5, color=scatter_color, opacity=0.55),
                        showlegend=False,
                    ),
                    row=row_idx,
                    col=col_idx,
                )
                if len(x_data) >= 2 and float(np.ptp(x_data.to_numpy(dtype=float))) > 0:
                    m, b = np.polyfit(x_data, y_data, 1)
                    x_ends = np.array([float(x_data.min()), float(x_data.max())])
                    fig.add_trace(
                        go.Scatter(
                            x=x_ends,
                            y=m * x_ends + b,
                            mode="lines",
                            line=dict(color=line_color, width=1.5),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=row_idx,
                        col=col_idx,
                    )
                fig.update_xaxes(
                    showticklabels=(i == n - 1),
                    tickformat=".0%",
                    nticks=4,
                    gridcolor="#ECEBEA",
                    row=row_idx,
                    col=col_idx,
                )
                fig.update_yaxes(
                    showticklabels=(j == 0),
                    tickformat=".0%",
                    nticks=4,
                    gridcolor="#ECEBEA",
                    row=row_idx,
                    col=col_idx,
                )

            else:
                res = corr_func(x_data, y_data)
                r, p = float(res[0]), float(res[1])

                stars = ""
                if p < 0.001:
                    stars = "***"
                elif p < 0.01:
                    stars = "**"
                elif p < 0.05:
                    stars = "*"
                elif p < 0.1:
                    stars = "."

                font_size = 12 + abs(r) * 16
                txt_color = "#1f77b4" if r >= 0 else "#d62728"

                fig.add_trace(
                    go.Scatter(
                        x=[0.5],
                        y=[0.5],
                        mode="text",
                        text=[f"{r:.3f}{stars}"],
                        textfont=dict(size=font_size, color=txt_color),
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row_idx,
                    col=col_idx,
                )
                fig.update_xaxes(
                    range=[0, 1], showgrid=False, zeroline=False, showticklabels=False, row=row_idx, col=col_idx
                )
                fig.update_yaxes(
                    range=[0, 1], showgrid=False, zeroline=False, showticklabels=False, row=row_idx, col=col_idx
                )

    fig.update_layout(
        height=max(500, 210 * n),
        width=max(500, 210 * n),
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        template="plotly_white",
        margin=dict(l=60, r=55, t=85, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_rolling_correlation(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    width: int = 12,
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Chart of rolling correlation between two sets of assets.

    Matches R's `chart.RollingCorrelation` logic.

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Returns of first set of assets.
    Rb : pd.Series or pd.DataFrame
        Returns of second set of assets (often a benchmark).
    width : int, default 12
        Rolling window size.
    main : str, optional
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object showing multi-line chart of pairwise correlations.
    r"""
    if isinstance(Ra, pd.Series):
        Ra = Ra.to_frame()
    if isinstance(Rb, pd.Series):
        Rb = Rb.to_frame()

    fig = go.Figure()
    colors = _get_colors(colorset)

    color_idx = 0
    for col_a in Ra.columns:
        for col_b in Rb.columns:
            merged = pd.concat([Ra[col_a], Rb[col_b]], axis=1).dropna()
            if len(merged) < width:
                continue

            roll_corr = merged.iloc[:, 0].rolling(window=width).corr(merged.iloc[:, 1])

            name = f"{col_a} vs {col_b}"
            color = colors[color_idx % len(colors)]
            color_idx += 1

            fig.add_trace(
                go.Scatter(
                    x=roll_corr.index,
                    y=roll_corr.values,
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=2),
                    hovertemplate=f"<b>{name}</b>: %{{y:.3f}}<extra></extra>",
                )
            )

    fig.update_layout(
        title=dict(
            text=main or f"Rolling {width}-period Correlation",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title="Date",
        yaxis_title="Correlation",
        yaxis=dict(
            range=[-1.05, 1.05],
            zeroline=True,
            zerolinecolor="#9E9D9B",
            zerolinewidth=1.2,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=85, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_risk_return_scatter(
    R: pd.Series | pd.DataFrame,
    Rf: float = 0.0,
    scale: int | None = None,
    geometric: bool = True,
    add_sharpe: list[float] | None = None,
    main: str = "Annualized Return and Risk",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a risk-return scatter plot with Sharpe ratio indifference lines.

    Matches R's `chart.RiskReturnScatter` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    Rf : float, default 0.0
        Risk-free rate for the Sharpe ratio lines intercept.
    scale : int, optional
        Annualization scale. If None, it is inferred from the data.
    geometric : bool, default True
        If True, uses geometric compounding for annualization.
    add_sharpe : list[float], optional
        List of Sharpe ratio values to draw as reference lines. Defaults to [1, 2, 3].
    main : str, default "Annualized Return and Risk"
        Chart title.
    colorset : list[str], optional
        List of colors for the assets.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with labeled scatter plot and reference lines.
    r"""
    if add_sharpe is None:
        add_sharpe = [1, 2, 3]

    from pyperfanalytics.core import return_annualized, std_dev_annualized
    from pyperfanalytics.utils import _get_scale

    if isinstance(R, pd.Series):
        R = R.to_frame()

    if scale is None:
        scale = _get_scale(R)

    ann_ret = return_annualized(R, scale=scale, geometric=geometric)
    ann_std = std_dev_annualized(R, scale=scale)

    # Ensure ann_ret and ann_std are Series for consistent property access in type checking
    if not isinstance(ann_ret, (pd.Series, pd.DataFrame)):
        ann_ret = pd.Series([ann_ret], index=R.columns)
    if not isinstance(ann_std, (pd.Series, pd.DataFrame)):
        ann_std = pd.Series([ann_std], index=R.columns)

    fig = go.Figure()

    rf_scalar = float(np.nanmean(Rf.to_numpy(dtype=float))) if isinstance(Rf, (pd.Series, pd.DataFrame)) else float(Rf)
    if geometric:
        rf_ann = (1 + rf_scalar) ** scale - 1
    else:
        rf_ann = rf_scalar * scale

    max_risk = float(np.nanmax(ann_std.to_numpy(dtype=float))) * 1.15 + 0.015
    min_ret = min(0.0, float(np.nanmin(ann_ret.to_numpy(dtype=float))) - 0.02)
    max_ret = max(float(np.nanmax(ann_ret.to_numpy(dtype=float))) * 1.15 + 0.015, rf_ann + 0.05)

    x_range = np.linspace(0, max_risk, 100)
    for sr in add_sharpe:
        y_range = rf_ann + sr * x_range
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=y_range,
                mode="lines",
                name=f"SR={sr}",
                line=dict(color="#C8C7C5", width=1.1, dash="dash"),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        if sr > 0:
            x_lbl = min(max_risk * 0.94, (max_ret - rf_ann) / sr * 0.92)
            y_lbl = rf_ann + sr * x_lbl
            if 0 < x_lbl <= max_risk and min_ret <= y_lbl <= max_ret:
                fig.add_annotation(
                    x=x_lbl,
                    y=y_lbl,
                    text=f"SR={sr:g}",
                    showarrow=False,
                    font=dict(size=10, color="#7A7977"),
                    bgcolor="rgba(255, 255, 255, 0.8)",
                    yshift=6,
                )

    asset_colors = _get_colors(colorset)

    fig.add_trace(
        go.Scatter(
            x=ann_std.values,
            y=ann_ret.values,
            mode="markers+text",
            text=[str(n) for n in ann_ret.index],
            textposition="top right",
            marker=dict(
                size=11,
                color=[asset_colors[i % len(asset_colors)] for i in range(len(ann_ret))],
                line=dict(width=1.2, color="white"),
                opacity=0.9,
            ),
            name="Assets",
            showlegend=False,
            hovertext=[
                f"<b>{name}</b><br>Ann. Return: {r:.2%}<br>Ann. Risk: {s:.2%}"
                for name, r, s in zip(ann_ret.index, ann_ret.values, ann_std.values, strict=True)
            ],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Annualized Risk (StdDev)",
        yaxis_title="Annualized Return",
        xaxis=dict(
            range=[0, max_risk],
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#9E9D9B",
            zerolinewidth=1,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        yaxis=dict(
            range=[min_ret, max_ret],
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#9E9D9B",
            zerolinewidth=1,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        showlegend=False,
        margin=dict(l=65, r=35, t=75, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_relative_performance(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    main: str = "Relative Performance",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Plot the ratio of cumulative performance between two assets over time.

    Matches R's `chart.RelativePerformance` logic. Values > 1 indicate outperformance
    of the first asset (Ra) relative to the second (Rb).

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Returns of first asset(s).
    Rb : pd.Series or pd.DataFrame
        Returns of second asset(s) (benchmark).
    main : str, default "Relative Performance"
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with the relative performance ratio chart.
    r"""
    if isinstance(Ra, pd.Series):
        Ra = Ra.to_frame()
    if isinstance(Rb, pd.Series):
        Rb = Rb.to_frame()

    fig = go.Figure()
    colors = _get_colors(colorset)

    color_idx = 0
    for col_a in Ra.columns:
        for col_b in Rb.columns:
            merged = pd.concat([Ra[col_a], Rb[col_b]], axis=1).dropna()
            if merged.empty:
                continue

            cum_a = (1 + merged.iloc[:, 0]).cumprod()
            cum_b = (1 + merged.iloc[:, 1]).cumprod()
            ratio = cum_a / cum_b

            name = f"{col_a} / {col_b}"
            color = colors[color_idx % len(colors)]
            color_idx += 1

            fig.add_trace(
                go.Scatter(
                    x=ratio.index,
                    y=ratio.values,
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=2),
                    hovertemplate=f"<b>{name}</b>: %{{y:.3f}}<extra></extra>",
                )
            )

    fig.add_hline(y=1.0, line_dash="dash", line_color="#9E9D9B", line_width=1.2)

    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Date",
        yaxis_title="Relative Performance (Ratio)",
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        yaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=85, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_capture_ratios(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    main: str = "Capture Ratio",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Scatter plot of Upside Capture versus Downside Capture against a benchmark.

    Matches R's `chart.CaptureRatios` logic.

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Returns of asset(s).
    Rb : pd.Series or pd.DataFrame
        Returns of a benchmark asset (only the first column is used).
    main : str, default "Capture Ratio"
        Chart title.
    colorset : list[str], optional
        List of colors for the assets.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with (1,1) benchmark crosshairs.
    r"""
    from pyperfanalytics.returns import down_capture, up_capture

    if isinstance(Ra, pd.Series):
        Ra = Ra.to_frame()
    if isinstance(Rb, pd.Series):
        Rb = Rb.to_frame()

    # We only support one benchmark for this chart generally
    benchmark_name = Rb.columns[0]
    rb_series = Rb.iloc[:, 0]

    up_caps = []
    down_caps = []
    names = []

    for col in Ra.columns:
        up_caps.append(up_capture(Ra[col], rb_series))
        down_caps.append(down_capture(Ra[col], rb_series))
        names.append(col)

    # Set the charts to show the origin and the benchmark point (1,1)
    # PerformanceAnalytics logic:
    # xlim = c(min(0.75, downside - 0.2), max(1.25, downside + 0.2))
    # ylim = c(min(0.75, upside - 0.2), max(1.25, upside + 0.2))
    xmin = min(0.75, min(down_caps) - 0.2)
    xmax = max(1.25, max(down_caps) + 0.2)
    ymin = min(0.75, min(up_caps) - 0.2)
    ymax = max(1.25, max(up_caps) + 0.2)

    fig = go.Figure()

    diag_min = min(0.0, xmin, ymin)
    diag_max = max(xmax, ymax)
    fig.add_trace(
        go.Scatter(
            x=[diag_min, diag_max],
            y=[diag_min, diag_max],
            mode="lines",
            line=dict(color="#B5B4B2", dash="dash", width=1.1),
            name="y=x",
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.add_hline(y=1.0, line_color="#9E9D9B", line_width=1.1)
    fig.add_vline(x=1.0, line_color="#9E9D9B", line_width=1.1)

    fig.add_trace(
        go.Scatter(
            x=[1.0],
            y=[1.0],
            mode="markers+text",
            text=[str(benchmark_name)],
            textposition="bottom right",
            marker=dict(size=11, color="#2C2B2A", symbol="diamond", line=dict(width=1, color="white")),
            name=str(benchmark_name),
            showlegend=False,
            hovertext=[f"<b>{benchmark_name}</b><br>Up Capture: 100.00%<br>Down Capture: 100.00%"],
            hoverinfo="text",
        )
    )

    asset_colors = _get_colors(colorset)

    fig.add_trace(
        go.Scatter(
            x=down_caps,
            y=up_caps,
            mode="markers+text",
            text=[str(n) for n in names],
            textposition="top right",
            marker=dict(
                size=10,
                color=[asset_colors[i % len(asset_colors)] for i in range(len(names))],
                line=dict(width=1.2, color="white"),
                opacity=0.92,
            ),
            name="Assets",
            showlegend=False,
            hovertext=[
                f"<b>{n}</b><br>Up Capture: {u:.2%}<br>Down Capture: {d:.2%}"
                for n, u, d in zip(names, up_caps, down_caps, strict=True)
            ],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Downside Capture",
        yaxis_title="Upside Capture",
        xaxis=dict(
            range=[xmin, xmax],
            tickformat=".0%",
            zeroline=True,
            zerolinecolor="#9E9D9B",
            zerolinewidth=1,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        yaxis=dict(
            range=[ymin, ymax],
            tickformat=".0%",
            zeroline=True,
            zerolinecolor="#9E9D9B",
            zerolinewidth=1,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        showlegend=False,
        margin=dict(l=65, r=35, t=75, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_rolling_regression(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    width: int = 12,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    attribute: str = "Beta",
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Chart of rolling regression performance metrics (Alpha, Beta, or R-Squared).

    Matches R's `chart.RollingRegression` logic.

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Returns of asset(s).
    Rb : pd.Series or pd.DataFrame
        Returns of benchmark(s).
    width : int, default 12
        Rolling window size.
    Rf : float or pd.Series or pd.DataFrame, default 0.0
        Risk-free rate.
    attribute : str, default "Beta"
        Regression metric to plot: "Alpha", "Beta", or "R-Squared".
    main : str, optional
        Chart title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with rolling regression metric.
    r"""
    from scipy import stats

    from pyperfanalytics.core import return_excess

    if isinstance(Ra, pd.Series):
        Ra = Ra.to_frame()
    if isinstance(Rb, pd.Series):
        Rb = Rb.to_frame()

    # Calculate excess returns
    xRa = return_excess(Ra, Rf)
    xRb = return_excess(Rb, Rf)

    fig = go.Figure()
    colors = _get_colors(colorset)
    val_fmt = ".2%" if attribute == "Alpha" else ".3f"

    color_idx = 0
    for col_a in xRa.columns:
        for col_b in xRb.columns:
            merged = pd.concat([xRa[col_a].to_frame(), xRb[col_b].to_frame()], axis=1).dropna()
            if len(merged) < width:
                continue

            vals = []
            for i in range(len(merged)):
                if i < width - 1:
                    vals.append(np.nan)
                else:
                    window = merged.iloc[i - width + 1 : i + 1]
                    slope, intercept, r_value, _p_value, _std_err = stats.linregress(
                        window.iloc[:, 1], window.iloc[:, 0]
                    )

                    if attribute == "Alpha":
                        vals.append(intercept)
                    elif attribute == "Beta":
                        vals.append(slope)
                    elif attribute == "R-Squared":
                        vals.append(float(r_value) ** 2)
                    else:
                        raise ValueError(f"Unknown attribute: {attribute}")

            res_series = pd.Series(vals, index=merged.index)
            name = f"{col_a} to {col_b}"
            color = colors[color_idx % len(colors)]
            color_idx += 1

            fig.add_trace(
                go.Scatter(
                    x=res_series.index,
                    y=res_series.values,
                    mode="lines",
                    name=name,
                    legendgroup=name,
                    line=dict(color=color, width=2),
                    hovertemplate=f"<b>{name}</b>: %{{y:{val_fmt}}}<extra></extra>",
                )
            )

    yaxis_cfg: dict = dict(gridcolor="#ECEBEA", showgrid=True)
    if attribute == "Alpha":
        yaxis_cfg.update(tickformat=".2%", zeroline=True, zerolinecolor="#9E9D9B", zerolinewidth=1.2)
    elif attribute == "Beta":
        yaxis_cfg.update(zeroline=True, zerolinecolor="#9E9D9B", zerolinewidth=1.2)
    elif attribute == "R-Squared":
        yaxis_cfg.update(range=[0, 1.05])

    fig.update_layout(
        title=dict(
            text=main or f"Rolling {width}-period {attribute}",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title="Date",
        yaxis_title=attribute,
        xaxis=dict(gridcolor="#ECEBEA", showgrid=True),
        yaxis=yaxis_cfg,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=85, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def charts_rolling_regression(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    width: int = 12,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    main: str = "Rolling Regression Summary",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Dashboard with Rolling Alpha, Rolling Beta, and Rolling R-Squared charts.

    Matches R's `charts.RollingRegression` logic.

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Returns of asset(s).
    Rb : pd.Series or pd.DataFrame
        Returns of benchmark(s).
    width : int, default 12
        Rolling window size.
    Rf : float or pd.Series or pd.DataFrame, default 0.0
        Risk-free rate.
    main : str, default "Rolling Regression Summary"
        Dashboard title.
    colorset : list[str], optional
        List of colors for the traces.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with 3 subplots (Alpha, Beta, R-Squared).
    r"""
    colors = _get_colors(colorset)
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Rolling Alpha", "Rolling Beta", "Rolling R-Squared"),
    )

    f_alpha = chart_rolling_regression(Ra, Rb, width=width, Rf=Rf, attribute="Alpha", colorset=colors)
    for trace in f_alpha.data:
        fig.add_trace(trace, row=1, col=1)

    f_beta = chart_rolling_regression(Ra, Rb, width=width, Rf=Rf, attribute="Beta", colorset=colors)
    for trace in f_beta.data:
        if hasattr(trace, "showlegend"):
            trace.showlegend = False
        fig.add_trace(trace, row=2, col=1)

    f_r2 = chart_rolling_regression(Ra, Rb, width=width, Rf=Rf, attribute="R-Squared", colorset=colors)
    for trace in f_r2.data:
        if hasattr(trace, "showlegend"):
            trace.showlegend = False
        fig.add_trace(trace, row=3, col=1)

    fig.update_layout(
        height=880,
        title=dict(text=main, x=0.5, xanchor="center", y=0.98, font=dict(size=18, color="#2C2B2A")),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=70, r=35, t=105, b=50),
    )

    fig.update_yaxes(
        title_text="Alpha",
        tickformat=".2%",
        zeroline=True,
        zerolinecolor="#9E9D9B",
        zerolinewidth=1.2,
        gridcolor="#ECEBEA",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Beta",
        zeroline=True,
        zerolinecolor="#9E9D9B",
        zerolinewidth=1.2,
        gridcolor="#ECEBEA",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="R-Squared",
        range=[0, 1.05],
        gridcolor="#ECEBEA",
        row=3,
        col=1,
    )
    fig.update_xaxes(gridcolor="#ECEBEA")

    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_acf(R: pd.Series | pd.DataFrame, maxlag: int | None = None, main: str | None = None, **kwargs) -> go.Figure:
    r"""
    Create an Autocorrelation Function (ACF) chart.

    Matches R's `chart.ACF` logic (often called via `chart.ACFplus`).

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets. Only the first column is used if a DataFrame is passed.
    maxlag : int, optional
        Maximum number of lags to display. If None, it is calculated based on sample size.
    main : str, optional
        Chart title.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with ACF bars and confidence interval lines.
    r"""
    from statsmodels.tsa.stattools import acf

    if isinstance(R, pd.DataFrame):
        series = R.iloc[:, 0].dropna()
    else:
        series = R.dropna()

    num = len(series)
    if num < 2:
        raise ValueError("At least 2 non-NaN observations are required to compute ACF.")
    if maxlag is None:
        maxlag = int(np.ceil(10 + np.sqrt(num)))
    maxlag = min(maxlag, num - 1)

    # Calculate ACF, excluding lag 0 as in R's chart.ACFplus
    acf_vals = np.asarray(acf(series, nlags=maxlag, fft=True), dtype=float)[1:]
    lags = np.arange(1, len(acf_vals) + 1)

    # Confidence intervals +/- 2/sqrt(n)
    ci = 2.0 / np.sqrt(num)
    sig_color = _DEFAULT_COLORS[0]
    bar_colors = [sig_color if abs(v) > ci else "#C8C6C4" for v in acf_vals]
    y_lim = max(ci * 1.25, float(np.max(np.abs(acf_vals))) * 1.15, 0.1)

    series_label = str(series.name) if series.name is not None else "Returns"
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=lags,
            y=acf_vals,
            name="ACF",
            width=0.55,
            marker_color=bar_colors,
            hovertemplate="Lag %{x}<br>ACF: %{y:.3f}<extra></extra>",
        )
    )

    # Add CI lines
    fig.add_hline(
        y=ci,
        line_dash="dash",
        line_color=sig_color,
        line_width=1.4,
        opacity=0.65,
        annotation_text=f"±2/√n ({ci:.2f})",
        annotation_position="top right",
        annotation_font=dict(size=10, color="#4A4947"),
    )
    fig.add_hline(y=-ci, line_dash="dash", line_color=sig_color, line_width=1.4, opacity=0.65)
    fig.add_hline(y=0, line_color="#2C2B2A", line_width=1.2)

    xaxis_cfg: dict[str, Any] = dict(
        title="Lag",
        range=[0.4, len(lags) + 0.6],
        gridcolor="#ECEBEA",
        showline=True,
        linecolor="#D3D2D0",
    )
    if len(lags) <= 25:
        xaxis_cfg["dtick"] = 1

    fig.update_layout(
        title=dict(
            text=main or f"Autocorrelation of {series_label}",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis=xaxis_cfg,
        yaxis=dict(title="ACF", range=[-y_lim, y_lim], gridcolor="#ECEBEA", zeroline=False),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=65, r=30, t=75, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_acf_plus(
    R: pd.Series | pd.DataFrame, maxlag: int | None = None, main: str | None = None, **kwargs
) -> go.Figure:
    r"""
    Create a chart with both ACF and PACF subplots.

    Matches R's `chart.ACFplus` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets. Only the first column is used if a DataFrame is passed.
    maxlag : int, optional
        Maximum number of lags to display. If None, it is calculated based on sample size.
    main : str, optional
        Chart title.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with 2 subplots (ACF and PACF).
    r"""
    from statsmodels.tsa.stattools import acf, pacf

    if isinstance(R, pd.DataFrame):
        series = R.iloc[:, 0].dropna()
    else:
        series = R.dropna()

    num = len(series)
    if num < 4:
        raise ValueError("At least 4 non-NaN observations are required to compute PACF.")
    if maxlag is None:
        maxlag = int(np.ceil(10 + np.sqrt(num)))
    # statsmodels pacf requires nlags < num // 2
    maxlag = min(maxlag, max(1, num // 2 - 1))

    acf_vals = np.asarray(acf(series, nlags=maxlag, fft=True), dtype=float)[1:]
    pacf_vals = np.asarray(pacf(series, nlags=maxlag), dtype=float)[1:]
    lags = np.arange(1, len(acf_vals) + 1)

    ci = 2.0 / np.sqrt(num)
    sig_color = _DEFAULT_COLORS[0]
    acf_colors = [sig_color if abs(v) > ci else "#C8C6C4" for v in acf_vals]
    pacf_colors = [sig_color if abs(v) > ci else "#C8C6C4" for v in pacf_vals]
    acf_lim = max(ci * 1.25, float(np.max(np.abs(acf_vals))) * 1.15, 0.1)
    pacf_lim = max(ci * 1.25, float(np.max(np.abs(pacf_vals))) * 1.15, 0.1)

    series_label = str(series.name) if series.name is not None else "Returns"
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        subplot_titles=("Autocorrelation (ACF)", "Partial Autocorrelation (PACF)"),
    )

    fig.add_trace(
        go.Bar(
            x=lags,
            y=acf_vals,
            name="ACF",
            width=0.55,
            marker_color=acf_colors,
            showlegend=False,
            hovertemplate="Lag %{x}<br>ACF: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=lags,
            y=pacf_vals,
            name="PACF",
            width=0.55,
            marker_color=pacf_colors,
            showlegend=False,
            hovertemplate="Lag %{x}<br>PACF: %{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    for r in (1, 2):
        upper_kw: dict[str, Any] = {}
        if r == 1:
            upper_kw = dict(
                annotation_text=f"±2/√n ({ci:.2f})",
                annotation_position="top right",
                annotation_font=dict(size=10, color="#4A4947"),
            )
        fig.add_hline(
            y=ci,
            line_dash="dash",
            line_color=sig_color,
            line_width=1.4,
            opacity=0.65,
            row=r,
            col=1,
            **upper_kw,
        )
        fig.add_hline(y=-ci, line_dash="dash", line_color=sig_color, line_width=1.4, opacity=0.65, row=r, col=1)
        fig.add_hline(y=0, line_color="#2C2B2A", line_width=1.2, row=r, col=1)

    fig.update_yaxes(title_text="ACF", range=[-acf_lim, acf_lim], gridcolor="#ECEBEA", zeroline=False, row=1, col=1)
    fig.update_yaxes(title_text="PACF", range=[-pacf_lim, pacf_lim], gridcolor="#ECEBEA", zeroline=False, row=2, col=1)

    xaxis_update: dict[str, Any] = dict(range=[0.4, len(lags) + 0.6], gridcolor="#ECEBEA")
    if len(lags) <= 25:
        xaxis_update["dtick"] = 1
    fig.update_xaxes(**xaxis_update)
    fig.update_xaxes(title_text="Lag", showline=True, linecolor="#D3D2D0", row=2, col=1)

    fig.update_layout(
        height=700,
        title=dict(
            text=main or f"Time Series Diagnostics: {series_label}",
            x=0.5,
            xanchor="center",
            y=0.97,
            font=dict(size=18, color="#2C2B2A"),
        ),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=65, r=30, t=85, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_events(
    R: pd.Series | pd.DataFrame,
    dates: Sequence[str | pd.Timestamp],
    prior: int = 12,
    post: int = 12,
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Plots a time series with event dates aligned.

    Relative X-axis shows periods before and after the event.
    Matches R's `chart.Events` logic.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns or price series. Only the first column is used.
    dates : list of str or pd.Timestamp
        List of event dates to align.
    prior : int, default 12
        Number of periods to show before each event.
    post : int, default 12
        Number of periods to show after each event.
    main : str, optional
        Chart title.
    colorset : list[str], optional
        List of colors for the event lines.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object with aligned event traces.
    r"""
    if "pre" in kwargs:
        prior = int(kwargs.pop("pre"))

    if isinstance(R, pd.Series):
        R = R.to_frame()

    series = R.iloc[:, 0]

    fig = go.Figure()
    colors = _get_colors(colorset)

    rel_index = np.arange(-prior, post + 1)

    for i, date in enumerate(dates):
        try:
            dt = pd.to_datetime(date)
            origin_idx = series.index.get_indexer([dt], method="nearest")[0]
        except Exception:
            warnings.warn(f"Could not find date {date} in index.", UserWarning, stacklevel=2)
            continue

        start = origin_idx - prior
        end = origin_idx + post + 1

        window_data = []
        for j in range(start, end):
            if j < 0 or j >= len(series):
                window_data.append(np.nan)
            else:
                window_data.append(series.iloc[j])

        color = colors[i % len(colors)]
        if isinstance(date, pd.Timestamp) or hasattr(date, "strftime"):
            label = dt.strftime("%Y-%m-%d") if (dt.hour == 0 and dt.minute == 0 and dt.second == 0) else str(dt)
        else:
            label = str(date)

        fig.add_trace(
            go.Scatter(
                x=rel_index,
                y=window_data,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=5),
                hovertemplate=f"<b>{label}</b>: %{{y:.4g}}<extra></extra>",
            )
        )

    fig.add_vline(x=0, line_dash="dash", line_color="#2C2B2A", line_width=1.5)

    dtick = max(1, (prior + post) // 10)
    fig.update_layout(
        title=dict(
            text=main or f"Event Study: {series.name}",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title="Periods to Event",
        yaxis_title="Value",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=80, b=55),
        xaxis=dict(
            tickmode="linear",
            tick0=-prior,
            dtick=dtick,
            range=[-prior - 0.35, post + 0.35],
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        yaxis=dict(gridcolor="#ECEBEA", showgrid=True, zeroline=True, zerolinecolor="#9E9D9B"),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_snail_trail(
    R: pd.Series | pd.DataFrame,
    Rf: float = 0.0,
    width: int = 12,
    stepsize: int = 12,
    scale: int | None = None,
    geometric: bool = True,
    main: str = "Annualized Return and Risk Trail",
    add_sharpe: list[float] | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create a snail trail chart showing rolling risk-return evolution.

    Matches R's `chart.SnailTrail`.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of assets.
    Rf : float, default 0.0
        Risk-free rate for Sharpe ratio line calculation.
    width : int, default 12
        Rolling window width for annualized return and risk.
    stepsize : int, default 12
        Periods between trail markers.
    scale : int, optional
        Periods per year (e.g., 252 for daily).
    geometric : bool, default True
        If True, use geometric compounding.
    main : str, default "Annualized Return and Risk Trail"
        Chart title.
    add_sharpe : list[float], optional
        Sharpe ratio reference lines to add (default [1, 2, 3]).
    colorset : list[str], optional
        List of colors for asset trails.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object showing risk-return trails.
    r"""
    if add_sharpe is None:
        add_sharpe = [1, 2, 3]

    from pyperfanalytics.core import return_annualized, std_dev_annualized
    from pyperfanalytics.utils import _get_scale

    if isinstance(R, pd.Series):
        R = R.to_frame()

    if scale is None:
        scale = _get_scale(R)

    fig = go.Figure()

    # Standard colors for Sharpe lines
    rf_scalar = float(np.nanmean(Rf.to_numpy(dtype=float))) if isinstance(Rf, (pd.Series, pd.DataFrame)) else float(Rf)
    if geometric:
        rf_ann = (1 + rf_scalar) ** scale - 1
    else:
        rf_ann = rf_scalar * scale

    # Calculate rolling metrics
    all_trace_data = []
    for col in R.columns:
        series = R[col].dropna()
        dates = []
        rets = []
        stds = []

        # PerformanceAnalytics logic: (nrow(y)%%stepsize+1):nrow(y)
        start_idx = len(series) % stepsize
        for i in range(start_idx + width, len(series) + 1, stepsize):
            window = series.iloc[i - width : i]

            # Extract scalar values safely
            ret_val = return_annualized(window, scale=scale, geometric=geometric)
            if isinstance(ret_val, (pd.Series, pd.DataFrame)):
                ret_val = ret_val.iloc[0]

            std_val = std_dev_annualized(window, scale=scale)
            if isinstance(std_val, (pd.Series, pd.DataFrame)):
                std_val = std_val.iloc[0]

            rets.append(ret_val)
            stds.append(std_val)
            dates.append(series.index[i - 1])

        all_trace_data.append({"name": col, "rets": rets, "stds": stds, "dates": [d.strftime("%Y-%m") for d in dates]})

    # Global limits from actual trail data so high SR lines do not squash the trail
    all_stds = [s for d in all_trace_data for s in d["stds"] if pd.notna(s)]
    all_rets = [r for d in all_trace_data for r in d["rets"] if pd.notna(r)]
    max_std = (max(all_stds) * 1.18 + 0.01) if all_stds else 0.15
    min_ret = min(0.0, (min(all_rets) - 0.02) if all_rets else 0.0)
    max_ret = max((max(all_rets) * 1.2 + 0.02) if all_rets else 0.2, rf_ann + 0.05)

    x_range = np.linspace(0, max_std, 100)
    for sr in add_sharpe:
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=rf_ann + sr * x_range,
                mode="lines",
                line=dict(color="#C8C7C5", width=1.1, dash="dash"),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        if sr > 0:
            x_lbl = min(max_std * 0.94, (max_ret - rf_ann) / sr * 0.92)
            y_lbl = rf_ann + sr * x_lbl
            if 0 < x_lbl <= max_std and min_ret <= y_lbl <= max_ret:
                fig.add_annotation(
                    x=x_lbl,
                    y=y_lbl,
                    text=f"SR={sr:g}",
                    showarrow=False,
                    font=dict(size=10, color="#7A7977"),
                    bgcolor="rgba(255, 255, 255, 0.8)",
                    yshift=6,
                )

    asset_colors = _get_colors(colorset)

    for i, data_dict in enumerate(all_trace_data):
        n_pts = len(data_dict["rets"])
        if n_pts == 0:
            continue
        color = asset_colors[i % len(asset_colors)]
        alphas = np.linspace(0.28, 1.0, n_pts) if n_pts > 1 else [1.0]
        pt_colors = [_to_rgba(color, float(a)) for a in alphas]
        pt_sizes = [7] * (n_pts - 1) + [10]
        point_labels = [""] * n_pts
        point_labels[0] = str(data_dict["dates"][0])
        if n_pts > 1:
            point_labels[-1] = str(data_dict["dates"][-1])

        fig.add_trace(
            go.Scatter(
                x=data_dict["stds"],
                y=data_dict["rets"],
                mode="lines+markers+text",
                name=str(data_dict["name"]),
                text=point_labels,
                textposition="top center",
                textfont=dict(size=10, color="#4A4947"),
                customdata=data_dict["dates"],
                line=dict(color=color, width=2),
                marker=dict(
                    size=pt_sizes,
                    color=pt_colors,
                    line=dict(width=1.4, color=color),
                ),
                hovertemplate=(
                    f"<b>{data_dict['name']}</b><br>"
                    "Date: %{customdata}<br>"
                    "Ann. Return: %{y:.2%}<br>"
                    "Ann. StdDev: %{x:.2%}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title="Annualized Standard Deviation",
        yaxis_title="Annualized Return",
        xaxis=dict(
            range=[0, max_std],
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#9E9D9B",
            zerolinewidth=1,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        yaxis=dict(
            range=[min_ret, max_ret],
            tickformat=".1%",
            zeroline=True,
            zerolinecolor="#9E9D9B",
            zerolinewidth=1,
            gridcolor="#ECEBEA",
            showgrid=True,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=85, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_stacked_bar(
    w: pd.Series | pd.DataFrame, main: str = "Stacked Bar Chart", colorset: list[str] | None = None, **kwargs
) -> go.Figure:
    r"""
    Create a stacked bar plot.

    Commonly used for weights or contributions. Matches R's `chart.StackedBar`.

    Parameters
    ----------
    w : pd.Series or pd.DataFrame
        Values to stack (e.g., weights or return contributions).
    main : str, default "Stacked Bar Chart"
        Chart title.
    colorset : list[str], optional
        List of colors for the stacks.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object.
    r"""
    if isinstance(w, pd.Series):
        w = w.to_frame()

    colors = _get_colors(colorset)
    fig = go.Figure()

    for i, col in enumerate(w.columns):
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Bar(
                x=w.index,
                y=w[col],
                name=str(col),
                marker=dict(color=color, line=dict(width=0.5, color="white")),
            )
        )

    vals = w.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    if finite.size > 0 and finite.min() < 0:
        fig.add_hline(y=0, line_color="#2C2B2A", line_width=1.1)

    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis=dict(title="Date", gridcolor="#ECEBEA", showline=True, linecolor="#D3D2D0"),
        yaxis=dict(title="Value", gridcolor="#ECEBEA", zeroline=False),
        barmode="relative",  # Essential for positive/negative stacking
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=30, t=80, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_component_returns(
    R: pd.Series | pd.DataFrame,
    weights: list[float] | np.ndarray | pd.Series | None = None,
    main: str = "Component Returns Contribution",
    **kwargs,
) -> go.Figure:
    r"""
    Plots the contribution of each asset to the portfolio return.

    Contribution is calculated as :math:`R_i \times W_i`. Matches R's `chart.ComponentReturns`.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of component assets.
    weights : array-like, optional
        Weights of each asset. Defaults to equal weights.
    main : str, default "Component Returns Contribution"
        Chart title.
    **kwargs
        Additional arguments passed to `chart_stacked_bar`.

    Returns
    -------
    go.Figure
        Plotly figure object.
    r"""
    if isinstance(R, pd.Series):
        R = R.to_frame()

    if weights is None:
        weights = np.ones(R.shape[1]) / R.shape[1]

    # Contribution = Return * Weight
    contrib = R.multiply(weights, axis=1)

    layout_kw = dict(kwargs)
    if "yaxis" not in layout_kw:
        layout_kw.setdefault("yaxis_title", "Contribution")
        layout_kw.setdefault("yaxis_tickformat", ".1%")

    return chart_stacked_bar(contrib, main=main, **layout_kw)


def chart_ecdf(
    R: pd.Series | pd.DataFrame,
    main: str = "Empirical Cumulative Distribution Function",
    xlab: str = "Returns",
    ylab: str = "Cumulative Probability",
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Create an aesthetically enhanced ECDF chart overlaid with a normal CDF.

    Matches R's `chart.ECDF`.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Returns of an asset. Only the first column is used.
    main : str, default "Empirical Cumulative Distribution Function"
        Chart title.
    xlab : str, default "Returns"
        X-axis label.
    ylab : str, default "Cumulative Probability"
        Y-axis label.
    colorset : list[str], optional
        List of colors for ECDF and Normal lines.
    **kwargs
        Additional arguments passed to Plotly layout.

    Returns
    -------
    go.Figure
        Plotly figure object.
    r"""
    from scipy.stats import norm

    if isinstance(R, pd.DataFrame):
        series = R.iloc[:, 0].dropna()
    else:
        series = R.dropna()

    sorted_data = np.sort(series)
    y_ecdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

    fig = go.Figure()
    colors = _get_colors(colorset)
    c_ecdf = colors[0]
    c_norm = colors[1] if len(colors) > 1 else _DEFAULT_COLORS[3]

    mu, std = series.mean(), series.std(ddof=1)
    x_range = np.linspace(sorted_data[0] - abs(sorted_data[0]) * 0.1, sorted_data[-1] + abs(sorted_data[-1]) * 0.1, 300)
    y_normal = norm.cdf(x_range, mu, std)

    fig.add_trace(
        go.Scatter(
            x=x_range,
            y=y_normal,
            mode="lines",
            name="Normal Distribution",
            line=dict(color=c_norm, width=2, dash="dash"),
            opacity=0.85,
            hovertemplate="<b>Normal CDF</b>: %{y:.1%}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sorted_data,
            y=y_ecdf,
            mode="lines",
            name="Empirical CDF",
            line=dict(color=c_ecdf, shape="hv", width=2.5),
            fill="tozeroy",
            fillcolor=_to_rgba(c_ecdf, 0.12),
            hovertemplate="<b>Empirical CDF</b>: %{y:.1%}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        xaxis_title=xlab,
        yaxis_title=ylab,
        template="plotly_white",
        yaxis=dict(range=[0, 1.05], tickformat=".0%", gridcolor="#ECEBEA", showgrid=True),
        xaxis=dict(
            tickformat=".1%",
            gridcolor="#ECEBEA",
            showgrid=True,
            zeroline=True,
            zerolinecolor="#2C2B2A",
            zerolinewidth=1.2,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=35, t=85, b=55),
        hovermode="x unified",
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


def chart_scatter(
    x: pd.Series | pd.DataFrame,
    y: pd.Series | pd.DataFrame,
    main: str = "Scatter Plot",
    xlab: str | None = None,
    ylab: str | None = None,
    marginal: str = "rug",  # 'histogram', 'rug', 'box', 'violin'
    add_regression: bool = True,
    **kwargs,
) -> go.Figure:
    r"""
    Create a scatter plot with optional marginal distributions and regression line.

    Matches R's `chart.Scatter`.

    Parameters
    ----------
    x : pd.Series or pd.DataFrame
        Independent variable.
    y : pd.Series or pd.DataFrame
        Dependent variable.
    main : str, default "Scatter Plot"
        Chart title.
    xlab : str, optional
        X-axis label.
    ylab : str, optional
        Y-axis label.
    marginal : str, default "rug"
        Type of marginal plot (e.g., 'histogram', 'rug', 'box', 'violin').
    add_regression : bool, default True
        If True, adds an OLS regression line.
    **kwargs
        Additional arguments passed to plotly.express scatter.

    Returns
    -------
    go.Figure
        Plotly figure object.
    r"""
    import plotly.express as px

    if isinstance(x, pd.DataFrame):
        x_name = x.columns[0]
        x_series = x.iloc[:, 0]
    else:
        x_name = x.name if hasattr(x, "name") else "x"
        x_series = x

    if isinstance(y, pd.DataFrame):
        y_name = y.columns[0]
        y_series = y.iloc[:, 0]
    else:
        y_name = y.name if hasattr(y, "name") else "y"
        y_series = y

    # Align data
    df_plot = pd.concat([x_series, y_series], axis=1).dropna()
    x_name_str = str(x_name)
    y_name_str = str(y_name)
    df_plot.columns = [x_name_str, y_name_str]

    colors = _get_colors(None)
    fig = px.scatter(
        df_plot,
        x=x_name_str,
        y=y_name_str,
        marginal_x=marginal,
        marginal_y=marginal,
        trendline="ols" if add_regression else None,
        color_discrete_sequence=[colors[0]],
        template="plotly_white",
        title=main,
        labels={x_name_str: xlab or x_name_str, y_name_str: ylab or y_name_str},
    )

    fig.update_traces(marker=dict(size=7, opacity=0.72), selector=dict(mode="markers"))
    if add_regression:
        fig.update_traces(line=dict(color=colors[3], width=2), selector=dict(mode="lines"))

    fig.update_xaxes(tickformat=".1%", gridcolor="#ECEBEA", zerolinecolor="#D3D3D3", row=1, col=1)
    fig.update_yaxes(tickformat=".1%", gridcolor="#ECEBEA", zerolinecolor="#D3D3D3", row=1, col=1)
    fig.update_layout(
        title=dict(text=main, x=0.5, xanchor="center", font=dict(size=18, color="#2C2B2A")),
        margin=dict(l=65, r=35, t=80, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)

    return fig


_DEFAULT_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _get_colors(colorset: list[str] | None) -> list[str]:
    return colorset if colorset else _DEFAULT_COLORS


def chart_rolling_mean(
    R: pd.Series | pd.DataFrame,
    width: int = 12,
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Chart rolling mean return with +/- 2 rolling standard deviation confidence bands
    (aligned with R's ``chart.RollingMean``).
    """
    s = R.iloc[:, 0] if isinstance(R, pd.DataFrame) else R
    col_name = str(s.name) if s.name is not None else "Asset"

    roll_mean = s.rolling(window=width).mean()
    roll_sd = s.rolling(window=width).std()
    upper = roll_mean + 2.0 * roll_sd
    lower = roll_mean - 2.0 * roll_sd

    valid_idx = roll_mean.dropna().index
    if len(valid_idx) > 0:
        roll_mean = roll_mean.loc[valid_idx]
        upper = upper.loc[valid_idx]
        lower = lower.loc[valid_idx]

    colors = _get_colors(colorset)
    line_color = colors[0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=upper.index,
            y=upper.values,
            mode="lines",
            line=dict(color="rgba(128,128,128,0.45)", dash="dash", width=1),
            name="Upper (+2 SD)",
            legendgroup="sd_band",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=lower.index,
            y=lower.values,
            mode="lines",
            line=dict(color="rgba(128,128,128,0.45)", dash="dash", width=1),
            fill="tonexty",
            fillcolor="rgba(128,128,128,0.12)",
            name="±2 SD Band",
            legendgroup="sd_band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=roll_mean.index,
            y=roll_mean.values,
            mode="lines",
            line=dict(color=line_color, width=2),
            name=f"{col_name} ({width}-period Mean)",
        )
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#8A8885", line_width=1, opacity=0.8)
    fig.update_layout(
        title=dict(
            text=main or f"Rolling {width}-Period Mean Return ({col_name})",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis=dict(title="Date", gridcolor="#ECEBEA", showline=True, linecolor="#D3D2D0"),
        yaxis=dict(title="Return", tickformat=".2%", gridcolor="#ECEBEA", zeroline=False),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=65, r=30, t=80, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)
    return fig


def chart_regression(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series = 0.0,
    fit: str = "linear",
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Chart excess return scatter of asset(s) ``Ra`` against benchmark ``Rb`` with
    regression fit line(s) (``fit="linear"`` or ``"loess"``; aligned with R's ``chart.Regression``).
    """
    from pyperfanalytics.core import return_excess

    ra_df = Ra.to_frame() if isinstance(Ra, pd.Series) else Ra
    rb_s = Rb.iloc[:, 0] if isinstance(Rb, pd.DataFrame) else Rb
    rb_name = str(rb_s.name) if rb_s.name is not None else "Benchmark"

    x_ra = return_excess(ra_df, Rf)
    x_rb = return_excess(rb_s, Rf)
    colors = _get_colors(colorset)

    fig = go.Figure()
    for idx, col in enumerate(x_ra.columns):
        merged = pd.concat([x_rb, x_ra[col]], axis=1).dropna()
        if merged.empty:
            continue
        xv = merged.iloc[:, 0].to_numpy(dtype=float)
        yv = merged.iloc[:, 1].to_numpy(dtype=float)
        color = colors[idx % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=xv,
                y=yv,
                mode="markers",
                marker=dict(color=color, opacity=0.65, size=6),
                name=str(col),
                legendgroup=str(col),
                hovertemplate=f"<b>{col}</b><br>{rb_name}: %{{x:.2%}}<br>Asset: %{{y:.2%}}<extra></extra>",
            )
        )

        if len(xv) >= 2:
            order = np.argsort(xv)
            x_sorted = xv[order]
            if fit == "linear":
                slope, intercept = np.polyfit(xv, yv, 1)
                y_fit = slope * x_sorted + intercept
                fit_label = f"{col} OLS (β={slope:.2f})"
            elif fit == "loess":
                from statsmodels.nonparametric.smoothers_lowess import lowess

                smoothed = lowess(yv, xv, return_sorted=True)
                x_sorted = smoothed[:, 0]
                y_fit = smoothed[:, 1]
                fit_label = f"{col} LOESS"
            else:
                raise ValueError(f"Unknown fit method: {fit!r}. Expected 'linear' or 'loess'.")

            fig.add_trace(
                go.Scatter(
                    x=x_sorted,
                    y=y_fit,
                    mode="lines",
                    line=dict(color=color, width=2.2),
                    name=fit_label,
                    legendgroup=str(col),
                    hoverinfo="skip",
                )
            )

    fig.add_hline(y=0, line_dash="dot", line_color="#9E9D9B", opacity=0.7)
    fig.add_vline(x=0, line_dash="dot", line_color="#9E9D9B", opacity=0.7)
    fig.update_layout(
        title=dict(
            text=main or f"Excess Return Regression vs {rb_name}",
            x=0.5,
            xanchor="center",
            y=0.97,
            font=dict(size=18, color="#2C2B2A"),
        ),
        xaxis_title=f"{rb_name} Excess Return",
        yaxis_title="Asset Excess Return",
        xaxis=dict(tickformat=".1%", gridcolor="#ECEBEA", showgrid=True),
        yaxis=dict(tickformat=".1%", gridcolor="#ECEBEA", showgrid=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=65, r=35, t=115, b=55),
        template="plotly_white",
    )
    if kwargs:
        fig.update_layout(**kwargs)
    return fig


def charts_rolling_performance(
    R: pd.Series | pd.DataFrame,
    width: int = 12,
    Rf: float | pd.Series = 0.0,
    main: str | None = None,
    colorset: list[str] | None = None,
    **kwargs,
) -> go.Figure:
    r"""
    Three-panel rolling performance summary: Rolling Annualized Return,
    Rolling Annualized Standard Deviation, and Rolling Annualized Sharpe Ratio
    (aligned with R's ``charts.RollingPerformance``).
    """
    from pyperfanalytics.core import return_annualized, std_dev_annualized
    from pyperfanalytics.returns import sharpe_ratio
    from pyperfanalytics.utils import _get_scale, apply_rolling

    r_df = R.to_frame() if isinstance(R, pd.Series) else R
    scale = _get_scale(r_df) if isinstance(r_df.index, pd.DatetimeIndex) else 12
    colors = _get_colors(colorset)

    roll_ret = apply_rolling(r_df, width=width, func=return_annualized, scale=scale)
    roll_sd = apply_rolling(r_df, width=width, func=std_dev_annualized, scale=scale)
    roll_sr = apply_rolling(r_df, width=width, func=sharpe_ratio, Rf=Rf, annualize=True, scale=scale)

    valid_mask = roll_ret.notna().any(axis=1) | roll_sd.notna().any(axis=1) | roll_sr.notna().any(axis=1)
    if valid_mask.any():
        roll_ret = roll_ret.loc[valid_mask]
        roll_sd = roll_sd.loc[valid_mask]
        roll_sr = roll_sr.loc[valid_mask]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(
            f"Rolling {width}-Period Annualized Return",
            f"Rolling {width}-Period Annualized Std Dev",
            f"Rolling {width}-Period Annualized Sharpe Ratio",
        ),
    )

    for idx, col in enumerate(r_df.columns):
        color = colors[idx % len(colors)]
        name = str(col)
        fig.add_trace(
            go.Scatter(
                x=roll_ret.index,
                y=roll_ret[col],
                mode="lines",
                name=name,
                legendgroup=name,
                line=dict(color=color, width=1.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=roll_sd.index,
                y=roll_sd[col],
                mode="lines",
                name=name,
                legendgroup=name,
                line=dict(color=color, width=1.8),
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=roll_sr.index,
                y=roll_sr[col],
                mode="lines",
                name=name,
                legendgroup=name,
                line=dict(color=color, width=1.8),
                showlegend=False,
            ),
            row=3,
            col=1,
        )

    fig.add_hline(y=0, line_dash="dot", line_color="#8A8885", line_width=1, opacity=0.8, row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#8A8885", line_width=1, opacity=0.8, row=3, col=1)

    fig.update_yaxes(title_text="Return", tickformat=".1%", gridcolor="#ECEBEA", zeroline=False, row=1, col=1)
    fig.update_yaxes(title_text="Std Dev", tickformat=".1%", gridcolor="#ECEBEA", zeroline=False, row=2, col=1)
    fig.update_yaxes(title_text="Sharpe Ratio", gridcolor="#ECEBEA", zeroline=False, row=3, col=1)
    fig.update_xaxes(gridcolor="#ECEBEA")
    fig.update_xaxes(title_text="Date", showline=True, linecolor="#D3D2D0", row=3, col=1)

    fig.update_layout(
        title=dict(
            text=main or f"Rolling {width}-Period Performance",
            x=0.5,
            xanchor="center",
            y=0.98,
            font=dict(size=18, color="#2C2B2A"),
        ),
        height=780,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=65, r=30, t=95, b=55),
    )
    if kwargs:
        fig.update_layout(**kwargs)
    return fig

