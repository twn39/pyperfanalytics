import warnings
from typing import Literal, overload

import numpy as np
import pandas as pd

from pyperfanalytics.capm import (  # noqa: F401
    appraisal_ratio,
    capm_alpha,
    capm_beta,
    capm_beta_bear,
    capm_beta_bull,
    capm_cml,
    capm_cml_slope,
    capm_dynamic,
    capm_epsilon,
    capm_risk_premium,
    capm_sml_slope,
    fama_beta,
    jensen_alpha,
    market_timing,
    selectivity,
    sfm_alpha,
    sfm_beta,
    sfm_beta_bear,
    sfm_beta_bull,
    sfm_cml,
    sfm_cml_slope,
    sfm_dynamic,
    sfm_epsilon,
    sfm_jensen_alpha,
    sfm_risk_premium,
    sfm_sml_slope,
    timing_ratio,
)

# ---------------------------------------------------------------------------
# Backward-compatibility re-exports from pyperfanalytics.core
# ---------------------------------------------------------------------------
from pyperfanalytics.core import (  # noqa: E402 F401
    _as_rf_series,
    downside_deviation,
    downside_frequency,
    downside_potential,
    gain_deviation,
    level_calculate,
    loss_deviation,
    mean_absolute_deviation,
    return_annualized,
    return_calculate,
    return_clean,
    return_cumulative,
    return_excess,
    return_geltner,
    sd_annualized,
    sd_multiperiod,
    semi_deviation,
    semi_variance,
    std_dev_annualized,
    upside_frequency,
    upside_potential,
    upside_risk,
    volatility_skewness,
)
from pyperfanalytics.drawdowns import max_drawdown
from pyperfanalytics.risk import (
    es_modified,
    pain_index,
    tracking_error,
    ulcer_index,
    var_modified,
)
from pyperfanalytics.utils import _get_scale, kurtosis, skewness


def _safe_ratio(
    num: float | pd.Series | pd.DataFrame,
    den: float | pd.Series | pd.DataFrame,
) -> float | pd.Series | pd.DataFrame:
    if isinstance(num, (pd.Series, pd.DataFrame)) or isinstance(den, (pd.Series, pd.DataFrame)):
        return num / den
    if den == 0:
        if num > 0:
            return float("inf")
        if num < 0:
            return float("-inf")
        return float("nan")
    return float(num / den)


def sortino_ratio(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""
    Calculate the Sortino Ratio.
    r"""
    # R code: mean(Return.excess(R, MAR), na.rm=TRUE)/DownsideDeviation(R, MAR)
    excess_return = (R - MAR).mean()
    downside_risk = downside_deviation(R, MAR=MAR, method="full")
    res = _safe_ratio(excess_return, downside_risk)
    assert not isinstance(res, pd.DataFrame)
    return res


def sharpe_ratio(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    p: float = 0.95,
    FUN: str = "StdDev",
    annualize: bool = False,
    scale: int | None = None,
    geometric: bool = False,
    weights: np.ndarray | list[float] | pd.Series | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate the Sharpe Ratio.

    Measures excess return per unit of risk. The risk metric can be defined as
    Standard Deviation, Value at Risk (VaR), Expected Shortfall (ES), or SemiSD.

    Formula:

    .. math::

        SR = \frac{\\overline{R_a - R_f}}{Risk}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate. Default is 0.0.
    p : float, optional
        Confidence level for VaR/ES. Default is 0.95.
    FUN : str, optional
        Risk measure to use: "StdDev", "VaR", "ES", "SemiSD".
    annualize : bool, optional
        If True, annualizes the return and risk inputs. Default is False.
    scale : int, optional
        Number of periods in a year.
    geometric : bool, optional
        Use geometric compounding if True. Default is False.
    weights : array-like, optional
        Portfolio weights for combining columns of ``R`` before computing the ratio.

    Returns
    -------
    float or pd.Series
        The Sharpe Ratio.
    r"""
    if weights is not None:
        if not isinstance(R, pd.DataFrame):
            raise ValueError("R must be a DataFrame when weights are provided.")
        w_arr = np.asarray(weights, dtype=float).ravel()
        if len(w_arr) != R.shape[1]:
            raise ValueError(f"weights must have {R.shape[1]} elements.")
        R = pd.Series(R.to_numpy(dtype=float) @ w_arr, index=R.index, name="portfolio")

    if scale is None and annualize:
        scale = _get_scale(R)

    # Calculate excess returns
    xR = return_excess(R, Rf)

    def _get_return(s: pd.Series | pd.DataFrame) -> float | pd.Series | pd.DataFrame:
        if annualize:
            return return_annualized(s, scale=scale, geometric=geometric)
        else:
            if geometric:
                # Geometric mean: prod(1+xR)^(1/n) - 1
                if isinstance(s, pd.DataFrame):
                    return s.apply(lambda col: np.expm1(np.log1p(col.dropna()).mean()))
                else:
                    return np.expm1(np.log1p(s.dropna()).mean())
            else:
                return s.mean()

    ret = _get_return(xR)

    if FUN == "StdDev":
        if annualize:
            # Both return and risk are computed on xR (excess returns)
            ann_risk = std_dev_annualized(xR, scale=scale)
            return _safe_ratio(ret, ann_risk)
        else:
            return _safe_ratio(ret, xR.std())
    elif FUN == "VaR":
        if annualize:
            raise ValueError(
                "Annualized Sharpe ratio is not supported for FUN='VaR' because "
                "Cornish-Fisher VaR does not scale with sqrt(scale)."
            )
        # Default VaR in PA's SharpeRatio is 'modified'
        risk = var_modified(xR, p=p)
        return _safe_ratio(ret, risk)
    elif FUN == "ES":
        if annualize:
            raise ValueError(
                "Annualized Sharpe ratio is not supported for FUN='ES' because "
                "Cornish-Fisher ES does not scale with sqrt(scale)."
            )
        risk = es_modified(xR, p=p)
        return _safe_ratio(ret, risk)
    elif FUN == "SemiSD":
        # R's SharpeRatio(FUN="SemiSD") calls DownsideSharpeRatio on excess returns.
        if isinstance(xR, pd.DataFrame):
            risk = xR.apply(lambda s: downside_deviation(s, MAR=float(s.dropna().mean()), method="full"))
        else:
            risk = downside_deviation(xR, MAR=float(xR.dropna().mean()), method="full")

        denom = risk * np.sqrt(2)
        if annualize:
            assert scale is not None
            denom = denom * np.sqrt(scale)
        return _safe_ratio(ret, denom)
    else:
        raise NotImplementedError(f"Function {FUN} not yet implemented.")


def sharpe_ratio_annualized(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    scale: int | None = None,
    geometric: bool = True,
    weights: np.ndarray | list[float] | pd.Series | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate the Annualized Sharpe Ratio (aligned with R's ``SharpeRatio.annualized``).
    """
    return sharpe_ratio(R, Rf=Rf, FUN="StdDev", annualize=True, scale=scale, geometric=geometric, weights=weights)


def skewness_kurtosis_ratio(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate the Skewness-Kurtosis Ratio: ``skewness(R, method="moment") / kurtosis(R, method="moment")``.
    """

    def _calc(s: pd.Series) -> float:
        s_clean = s.dropna()
        if s_clean.empty:
            return np.nan
        sk = skewness(s_clean, method="moment")
        kr = kurtosis(s_clean, method="moment")
        res = _safe_ratio(sk, kr)
        assert isinstance(res, float)
        return res

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc)
    return _calc(R)


def active_premium(
    R: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, scale: int | None = None, geometric: bool = True
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Active Premium or Active Return.

    Active Premium = Investment's annualized return - Benchmark's annualized return
    r"""
    if scale is None:
        scale = _get_scale(R)

    # Standardize inputs to DataFrame
    if isinstance(R, pd.Series):
        r_df = R.to_frame()
    else:
        r_df = R

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    ra_cols = r_df.columns
    rb_cols = rb_df.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            # Align Ra and Rb
            merged = pd.concat([r_df[ra_col], rb_df[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            ap = return_annualized(merged.iloc[:, 0], scale=scale, geometric=geometric) - return_annualized(
                merged.iloc[:, 1], scale=scale, geometric=geometric
            )
            col_results.append(ap)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


def information_ratio(
    R: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, scale: int | None = None, geometric: bool = True
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate the Information Ratio.

    The Information Ratio measures the active return of an investment divided
    by its tracking error (active risk).

    Formula:

    .. math::

        IR = \frac{ActivePremium}{TrackingError}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    scale : int, optional
        Number of periods in a year.
    geometric : bool, optional
        Use geometric compounding for active premium. Default is True.

    Returns
    -------
    float, pd.Series, or pd.DataFrame
        Information Ratio.
    r"""
    ap = active_premium(R, Rb, scale=scale, geometric=geometric)
    te = tracking_error(R, Rb, scale=scale)

    # Handle the case where tracking_error might return a scalar, Series, or DataFrame
    if isinstance(te, (pd.Series, pd.DataFrame)):
        if isinstance(ap, (pd.Series, pd.DataFrame)):
            return ap.divide(te.replace(0, np.nan))
        else:
            return ap / te.replace(0, np.nan)
    else:
        return ap / te if te != 0 else np.nan




def treynor_ratio(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Treynor Ratio.

    The Treynor ratio measures returns earned in excess of that which could have
    been earned on a riskless investment per each unit of market risk (beta).

    Formula:

    .. math::

        TR = \frac{R_{a, ann} - R_{f, ann}}{\beta}

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate. Default is 0.
    scale : int, optional
        Number of periods in a year.

    Returns
    -------
    float, pd.Series, or pd.DataFrame
        Treynor Ratio.
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    ra_df = Ra.to_frame() if isinstance(Ra, pd.Series) else Ra
    rb_df = Rb.to_frame() if isinstance(Rb, pd.Series) else Rb
    xRa_df = return_excess(ra_df, Rf)
    xRb_df = return_excess(rb_df, Rf)

    results = []
    for rb_col in xRb_df.columns:
        col_results = []
        for ra_col in xRa_df.columns:
            merged = pd.concat([xRa_df[ra_col], xRb_df[rb_col]], axis=1, sort=True).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue
            xa_s = merged.iloc[:, 0]
            xb_s = merged.iloc[:, 1]
            ann_ret = return_annualized(xa_s, scale=scale, geometric=True)
            beta_val = capm_beta(xa_s, xb_s)
            assert isinstance(beta_val, (int, float, np.floating))
            b_float = float(beta_val)
            ratio = _safe_ratio(ann_ret, b_float)
            assert isinstance(ratio, (int, float, np.floating))
            col_results.append(float(ratio))
        results.append(col_results)

    res_df = pd.DataFrame(results, index=xRb_df.columns, columns=xRa_df.columns)
    if len(xRa_df.columns) == 1 and len(xRb_df.columns) == 1:
        return float(res_df.iloc[0, 0])
    if len(xRb_df.columns) == 1:
        return res_df.iloc[0]
    return res_df


def calmar_ratio(R: pd.Series | pd.DataFrame, scale: int | None = None, geometric: bool = True) -> float | pd.Series:
    r"""
    Calculate Calmar Ratio.

    Calculate the ratio of annualized return over the absolute value of the
    maximum drawdown. It is a risk-adjusted measure that balances performance
    with tail risk.

    Formula:

    .. math::

        Calmar = \frac{R_{ann}}{\\max(|D_t|)}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    scale : int, optional
        Number of periods in a year.
    geometric : bool, optional
        Use geometric compounding. Default is True.

    Returns
    -------
    float or pd.Series
        Calmar Ratio.
    r"""
    if scale is None:
        scale = _get_scale(R)

    ann_return = return_annualized(R, scale=scale, geometric=geometric)
    mdd = np.abs(max_drawdown(R, geometric=geometric))

    return ann_return / mdd


def up_down_ratios(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    method: str = "Capture",
    side: str = "Up",
    geometric: bool = True,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate metrics on up and down markets for the benchmark asset.
    r"""
    # Standardize inputs
    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    ra_cols = ra_df.columns
    rb_cols = rb_df.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            merged = pd.concat([ra_df[ra_col], rb_df[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            s_ra = merged.iloc[:, 0]
            s_rb = merged.iloc[:, 1]

            if method == "Capture":
                if side == "Up":
                    mask = s_rb > 0
                else:
                    mask = s_rb <= 0

                if not mask.any():
                    col_results.append(np.nan)
                elif geometric:
                    num = float((1 + s_ra[mask]).prod() - 1)
                    den = float((1 + s_rb[mask]).prod() - 1)
                    col_results.append(num / den if den != 0 else np.nan)
                else:
                    den = float(s_rb[mask].sum())
                    col_results.append(float(s_ra[mask].sum()) / den if den != 0 else np.nan)

            elif method == "Number":
                if side == "Up":
                    num = ((s_ra > 0) & (s_rb > 0)).sum()
                    den = (s_rb > 0).sum()
                else:
                    num = ((s_ra < 0) & (s_rb < 0)).sum()
                    den = (s_rb < 0).sum()

                col_results.append(num / den if den != 0 else np.nan)

            elif method == "Percent":
                if side == "Up":
                    num = ((s_ra > s_rb) & (s_rb > 0)).sum()
                    den = (s_rb > 0).sum()
                else:
                    num = ((s_ra > s_rb) & (s_rb < 0)).sum()
                    den = (s_rb < 0).sum()

                col_results.append(num / den if den != 0 else np.nan)
            else:
                raise ValueError(f"Unknown method: {method}")

        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


def up_capture(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, geometric: bool = True
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Up Capture Ratio.
    r"""
    return up_down_ratios(Ra, Rb, method="Capture", side="Up", geometric=geometric)


def down_capture(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, geometric: bool = True
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Down Capture Ratio.
    r"""
    return up_down_ratios(Ra, Rb, method="Capture", side="Down", geometric=geometric)


def kelly_ratio(
    R: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0, method: str = "half"
) -> float | pd.Series:
    r"""
    Calculate Kelly criterion ratio (leverage or bet size) for a strategy.

    The Kelly criterion is a formula used to determine the optimal size of a series of bets.

    Formula:

    .. math::

        KellyRatio = \frac{\\overline{R - R_f}}{\\sigma^2_R}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate. Default is 0.
    method : str, optional
        "half" to return half-Kelly, "full" for full Kelly. Default is "half".

    Returns
    -------
    float or pd.Series
        Kelly Ratio.
    r"""
    xR = return_excess(R, Rf)

    def _calc(s: pd.Series, sr: pd.Series, meth: str) -> float:
        merged = pd.concat([s, sr], axis=1, sort=True).dropna()
        if merged.empty:
            return np.nan

        s_aligned = merged.iloc[:, 0]
        sr_aligned = merged.iloc[:, 1]
        var_r = float(sr_aligned.std(ddof=1) ** 2)
        if var_r == 0.0 or np.isnan(var_r):
            return np.nan

        kr = float(s_aligned.mean()) / var_r
        if meth == "half":
            kr = kr / 2
        return kr

    if isinstance(R, pd.DataFrame):
        assert isinstance(xR, pd.DataFrame)
        results = []
        for col in R.columns:
            results.append(_calc(xR[col], R[col], method))
        return pd.Series(results, index=R.columns)
    else:
        assert isinstance(xR, pd.Series)
        return _calc(xR, R, method)


def upside_potential_ratio(R: pd.Series | pd.DataFrame, MAR: float = 0, method: str = "subset") -> float | pd.Series:
    r"""
    Calculate Upside Potential Ratio of upside performance over downside risk.

    A performance measure dividing upside potential by downside deviation, similar
    to the Sortino ratio.

    Formula:

    .. math::

        UPR = \frac{\frac{1}{n} \\sum_{R>MAR} (R - MAR)}{DownsideDeviation(MAR)}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    MAR : float, optional
        Minimum Acceptable Return. Default is 0.
    method : str, optional
        "subset" or "full". Default is "subset".

    Returns
    -------
    float or pd.Series
        Upside Potential Ratio.
    r"""

    def _calc(s: pd.Series, mar: float, meth: str) -> float:
        s = s.dropna()
        upside = s[s > mar]

        if meth == "full":
            n = len(s)
        else:
            n = len(upside)

        if n == 0:
            return np.nan

        # Numerator: sum(R - MAR) / n
        numerator = (upside - mar).sum() / n
        # Denominator: DownsideDeviation(R, MAR, method=meth)
        denominator = downside_deviation(s, MAR=mar, method=meth)

        if denominator == 0:
            return np.nan
        return numerator / denominator

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR, meth=method)
    else:
        return _calc(R, MAR, method)


def martin_ratio(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
    geometric: bool = True,
) -> float | pd.Series:
    r"""
    Calculate Martin ratio of the return distribution.

    The Martin ratio is the annualized return minus the annualized risk-free rate,
    divided by the Ulcer Index. It evaluates performance similar to the Sharpe ratio
    but penalizes drawdowns rather than volatility.

    Formula:

    .. math::

        MartinRatio = \frac{R_{ann} - R_{f,ann}}{UlcerIndex}

    where :math:`R_{f,ann} = (1 + R_f)^{scale} - 1` is the annualized risk-free rate.

    Notes
    -----
    **Deviation from R:** R's ``PerformanceAnalytics::MartinRatio`` subtracts the
    periodic (per-period) ``Rf`` directly from the annualized portfolio return,
    mixing units.  This implementation follows the original Peter Martin / Zephyr
    Associates definition and annualizes ``Rf`` before subtraction, ensuring both
    numerator terms share the same time unit (annualized return).

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns (periodic, e.g. monthly).
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate **per period** (same periodicity as ``R``). Default is 0.
        The function annualizes it internally via ``(1 + Rf)^scale - 1``.
    scale : int, optional
        Number of periods in a year (e.g. 12 for monthly data).
        Auto-detected from the index frequency when not supplied.
    geometric : bool, optional
        Use geometric compounding for the annualized return. Default is True.

    Returns
    -------
    float or pd.Series
        Martin ratio.
    r"""
    if scale is None:
        scale = _get_scale(R)

    ann_ret = return_annualized(R, scale=scale, geometric=geometric)
    ui = ulcer_index(R)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_val = float(_as_rf_series(Rf).mean())
    else:
        rf_val = float(Rf)

    # Annualize the periodic Rf so both terms in the numerator share the same
    # time unit.  (1 + rf_periodic)^scale - 1 gives the equivalent annual rate.
    rf_ann = (1 + rf_val) ** scale - 1

    return (ann_ret - rf_ann) / ui


def pain_ratio(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
    geometric: bool = True,
) -> float | pd.Series:
    r"""
    Calculate Pain ratio of the return distribution.

    The Pain ratio is the annualized return minus the annualized risk-free rate,
    divided by the Pain Index.

    Formula:

    .. math::

        PainRatio = \frac{R_{ann} - R_{f,ann}}{PainIndex}

    where :math:`R_{f,ann} = (1 + R_f)^{scale} - 1` is the annualized risk-free rate.

    Notes
    -----
    **Deviation from R:** R's ``PerformanceAnalytics::PainRatio`` subtracts the
    periodic (per-period) ``Rf`` directly from the annualized portfolio return,
    mixing units.  This implementation follows the original Zephyr Associates
    definition and annualizes ``Rf`` before subtraction.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns (periodic, e.g. monthly).
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate **per period** (same periodicity as ``R``). Default is 0.
        The function annualizes it internally via ``(1 + Rf)^scale - 1``.
    scale : int, optional
        Number of periods in a year (e.g. 12 for monthly data).
        Auto-detected from the index frequency when not supplied.
    geometric : bool, optional
        Use geometric compounding for the annualized return. Default is True.

    Returns
    -------
    float or pd.Series
        Pain ratio.
    r"""
    if scale is None:
        scale = _get_scale(R)

    ann_ret = return_annualized(R, scale=scale, geometric=geometric)
    pi = pain_index(R)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_val = float(_as_rf_series(Rf).mean())
    else:
        rf_val = float(Rf)

    # Annualize the periodic Rf so both terms in the numerator share the same
    # time unit.  (1 + rf_periodic)^scale - 1 gives the equivalent annual rate.
    rf_ann = (1 + rf_val) ** scale - 1

    return (ann_ret - rf_ann) / pi





def omega_ratio(
    R: pd.Series | pd.DataFrame, L: float = 0.0, Rf: float = 0.0, method: str = "simple"
) -> float | pd.Series:
    r"""
    Calculate Omega Ratio.

    The Omega Ratio divides the average return above a threshold by the average
    return below that threshold. Values above 1 signify desirable upside relative to downside risk.

    Formula:

    .. math::

        \\Omega = \frac{\\int_L^\\infty (1 - F(r)) dr}{\\int_{-\\infty}^L F(r) dr}

    .. math::

        \\Omega = \frac{\frac{1}{n} \\sum \\max(R-L, 0)}{\frac{1}{n} \\sum \\max(L-R, 0)}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    L : float, optional
        Return threshold (L). Default is 0.0.
    Rf : float, optional
        Risk-free rate. Default is 0.0.
    method : str, optional
        Calculation method. Only "simple" is supported currently.

    Returns
    -------
    float or pd.Series
        Omega Ratio.
    r"""
    if method != "simple":
        raise NotImplementedError("Only 'simple' method is implemented.")

    def _calc(s: pd.Series, l: float, rf: float) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        # R code: numerator = exp(-Rf) * mean(pmax(x - L, 0))
        # R code: denominator = exp(-Rf) * mean(pmax(L - x, 0))
        # exp(-rf) cancels out
        num = np.maximum(s - l, 0).mean()
        den = np.maximum(l - s, 0).mean()
        if den == 0:
            return np.inf
        return num / den

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, l=L, rf=Rf)
    else:
        return _calc(R, L, Rf)


def burke_ratio(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    modified: bool = False,
    scale: int | None = None,
) -> float | pd.Series:
    r"""
    Calculate Burke Ratio or Modified Burke Ratio.

    The Burke Ratio evaluates a portfolio's return against its drawdown risk,
    squaring drawdowns to penalize larger single losses over multiple smaller ones.

    Formula (original Burke 1994 definition):

    .. math::

        BurkeRatio = \\frac{R_{ann} - R_f}{\\sqrt{\\frac{\\sum_{t=1}^d D_t^2}{d}}}

    where :math:`d` is the number of distinct drawdown events. This form uses the
    **root-mean-square (RMS)** of drawdowns, so the denominator does not
    grow merely because there are many small drawdowns.

    **Notes on deviations from other implementations:**

    1. **Fixed vs paper**: The original Burke (1994) denominator is
       :math:`\\sqrt{\\Sigma D^2 / d}` (mean of squared drawdowns). Some implementations
       (including R's `PerformanceAnalytics::BurkeRatio`) use :math:`\\sqrt{\\Sigma D^2}`
       (sum, not mean), which differs by a factor of :math:`\\sqrt{d}`.
       This implementation uses the mathematically correct paper definition.
    2. **Fixed vs R**: R's `BurkeRatio` multiplies each drawdown segment by `0.01`
       (expecting percentage-scale inputs, e.g. 5.0 for 5%). This implementation
       works correctly with standard decimal returns (e.g. 0.05 for 5%).

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns (decimal format, e.g. 0.05 for 5%).
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate (same periodicity as R). Default is 0.0.
    modified : bool, optional
        If True, multiplies the ratio by :math:`\\sqrt{n}` where :math:`n` is the number of periods.
    scale : int, optional
        Number of periods in a year.

    Returns
    -------
    float or pd.Series
        Burke Ratio.
    r"""
    if scale is None:
        scale = _get_scale(R)

    def _get_burke_drawdowns(s: pd.Series) -> np.ndarray:
        s_vals = s.values
        drawdowns = []
        in_drawdown = False
        start_idx = 0

        for i in range(len(s_vals)):
            if s_vals[i] < 0:
                if not in_drawdown:
                    start_idx = i
                    in_drawdown = True
            else:
                if in_drawdown:
                    segment = s_vals[start_idx:i]
                    dd = np.prod(1 + segment) - 1
                    drawdowns.append(dd)
                    in_drawdown = False

        if in_drawdown:
            segment = s_vals[start_idx:]
            dd = np.prod(1 + segment) - 1
            drawdowns.append(dd)

        return np.array(drawdowns)

    def _calc(s: pd.Series, rf_ann: float) -> float:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return np.nan

        rp = return_annualized(s, scale=scale, geometric=True)

        drawdowns = _get_burke_drawdowns(s)
        d = len(drawdowns)

        if d == 0:
            return np.nan

        # Paper-correct denominator (Burke 1994): RMS of drawdowns sqrt(sum(D²)/d)
        denom = np.sqrt(np.sum(drawdowns**2) / d)
        if denom == 0:
            return np.nan

        ratio = (rp - rf_ann) / denom
        if modified:
            ratio *= np.sqrt(n)
        return float(ratio)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_periodic = float(_as_rf_series(Rf).mean())
    else:
        rf_periodic = float(Rf)
    rf_ann_val = (1 + rf_periodic) ** scale - 1

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, rf_ann=rf_ann_val)
    else:
        return _calc(R, rf_ann_val)


def modigliani(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Modigliani-Modigliani (M-squared) measure.

    M-Squared (M2) adjusts the portfolio's return to match the benchmark's risk
    level, expressing the Sharpe ratio in percentage terms.

    Formula:

    .. math::

        M^2 = SR_a \cdot \sigma_b + \overline{R_f}

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate. Default is 0.

    Returns
    -------
    float, pd.Series, or pd.DataFrame
        M-Squared measure.
    r"""
    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    rf_series = Rf.iloc[:, 0] if isinstance(Rf, pd.DataFrame) else Rf

    ra_cols = ra_df.columns
    rb_cols = rb_df.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            if isinstance(rf_series, pd.Series):
                merged = pd.concat([ra_df[ra_col], rb_df[rb_col], rf_series], axis=1).dropna()
                if merged.empty:
                    col_results.append(np.nan)
                    continue
                a, b, rf_aligned = merged.iloc[:, 0], merged.iloc[:, 1], merged.iloc[:, 2]
                sr_a = sharpe_ratio(a, Rf=rf_aligned, annualize=False, geometric=False)
                rf_mean = float(rf_aligned.mean())
            else:
                merged = pd.concat([ra_df[ra_col], rb_df[rb_col]], axis=1).dropna()
                if merged.empty:
                    col_results.append(np.nan)
                    continue
                a, b = merged.iloc[:, 0], merged.iloc[:, 1]
                rf_mean = float(rf_series)
                sr_a = sharpe_ratio(a, Rf=rf_mean, annualize=False, geometric=False)

            std_b = b.std(ddof=1)
            m2 = sr_a * std_b + rf_mean
            col_results.append(float(m2))
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(rb_cols) == 1 and len(ra_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0, :]
    elif len(ra_cols) == 1:
        return res_df.iloc[:, 0]
    else:
        return res_df





def m2_sortino(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, MAR: float = 0.0, scale: int | None = None
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate M squared for Sortino.
    M2S = Rp + SortinoRatio * (DownsideRiskBenchmark - DownsideRiskPortfolio)
    All components are annualized.
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    ra_cols = ra_df.columns
    rb_cols = rb_df.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            merged = pd.concat([ra_df[ra_col], rb_df[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            rp = return_annualized(a, scale=scale)
            mar_ann = (1.0 + MAR) ** scale - 1.0
            sigma_d = downside_deviation(a, MAR=MAR) * np.sqrt(scale)
            sigma_dm = downside_deviation(b, MAR=MAR) * np.sqrt(scale)
            if sigma_d == 0.0 or np.isnan(sigma_d):
                col_results.append(np.nan)
                continue
            sr_ann = (rp - mar_ann) / sigma_d

            m2s = rp + sr_ann * (sigma_dm - sigma_d)
            col_results.append(float(m2s))
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(rb_cols) == 1 and len(ra_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0, :]
    elif len(ra_cols) == 1:
        return res_df.iloc[:, 0]
    else:
        return res_df


def m_squared(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate M squared.
    M2 = (Rp - Rf) * (MarketRisk / PortfolioRisk) + Rf
    Uses population standard deviation for risk (matches PerformanceAnalytics).
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        # R's MSquared uses Rf directly (not annualized) which is mathematically incorrect when Rp is annualized.
        # We enforce mathematical correctness by annualizing Rf.
        rf_ann = return_annualized(Rf, scale=scale, geometric=True)
        # Ensure rf_ann is a float if it was a single series
        if isinstance(rf_ann, pd.Series):
            rf_ann = rf_ann.iloc[0]
    else:
        rf_ann = (1 + float(Rf)) ** scale - 1

    rf_val = float(rf_ann)

    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    ra_cols = ra_df.columns
    rb_cols = rb_df.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            a = ra_df[ra_col]
            b = rb_df[rb_col]

            # Match R's strict NA handling: if any NA, return NA
            if a.isna().any() or b.isna().any():
                col_results.append(np.nan)
                continue

            merged = pd.concat([a, b], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a_clean = merged.iloc[:, 0]
            b_clean = merged.iloc[:, 1]

            rp = return_annualized(a_clean, scale=scale)

            # Population standard deviation
            sigp = a_clean.std(ddof=0) * np.sqrt(scale)
            sigm = b_clean.std(ddof=0) * np.sqrt(scale)

            if sigp == 0:
                m2 = np.nan
            else:
                m2 = (rp - rf_val) * sigm / sigp + rf_val
            col_results.append(float(m2))
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(rb_cols) == 1 and len(ra_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0, :]
    elif len(ra_cols) == 1:
        return res_df.iloc[:, 0]
    else:
        return res_df


def m_squared_excess(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    method: str = "geometric",
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate M squared excess.
    Geometric: (1 + M2) / (1 + Rbp) - 1
    Arithmetic: M2 - Rbp
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    ra_df = Ra.to_frame() if isinstance(Ra, pd.Series) else Ra
    rb_df = Rb.to_frame() if isinstance(Rb, pd.Series) else Rb

    results = []
    for rb_col in rb_df.columns:
        col_results = []
        for ra_col in ra_df.columns:
            ra_s = ra_df[ra_col]
            rb_s = rb_df[rb_col]
            if ra_s.isna().any() or rb_s.isna().any():
                col_results.append(np.nan)
                continue
            merged = pd.concat([ra_s, rb_s], axis=1, sort=True).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue
            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]
            m2_raw = m_squared(a, b, Rf=Rf, scale=scale)
            assert isinstance(m2_raw, (int, float, np.floating))
            m2_val = float(m2_raw)
            rbp_val = float(return_annualized(b, scale=scale))
            if method == "geometric":
                col_results.append((1 + m2_val) / (1 + rbp_val) - 1)
            else:
                col_results.append(m2_val - rbp_val)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_df.columns, columns=ra_df.columns)
    if len(ra_df.columns) == 1 and len(rb_df.columns) == 1:
        return float(res_df.iloc[0, 0])
    if len(rb_df.columns) == 1:
        return res_df.iloc[0]
    if len(ra_df.columns) == 1:
        return res_df.iloc[:, 0]
    return res_df


def net_selectivity(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Net selectivity = Selectivity - diversification
    Selectivity is Jensen's alpha.
    diversification = (FamaBeta(Ra,Rb) - CAPM.beta(Ra,Rb)) * (Annualized_Rb - Rf)
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_ann = return_annualized(Rf, scale=scale, geometric=True)
        if isinstance(rf_ann, pd.Series):
            rf_ann = rf_ann.iloc[0]
        rf_val = float(rf_ann)
    else:
        rf_val = (1 + float(Rf)) ** scale - 1

    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    ra_cols = ra_df.columns
    rb_cols = rb_df.columns

    results = []

    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            a = ra_df[ra_col]
            b = rb_df[rb_col]

            # Match R's strict NA handling
            if a.isna().any() or b.isna().any():
                col_results.append(np.nan)
                continue

            merged = pd.concat([a, b], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            sel = jensen_alpha(a, b, Rf=Rf, scale=scale)
            f_beta = fama_beta(a, b, scale=scale)
            c_beta = capm_beta(a, b, Rf=Rf)
            rb_ann = return_annualized(b, scale=scale)

            assert isinstance(sel, (int, float, np.floating))
            assert isinstance(f_beta, (int, float, np.floating))
            assert isinstance(c_beta, (int, float, np.floating))
            d = (float(f_beta) - float(c_beta)) * (rb_ann - rf_val)
            col_results.append(float(sel) - float(d))

        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(rb_cols) == 1 and len(ra_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0, :]
    elif len(ra_cols) == 1:
        return res_df.iloc[:, 0]
    else:
        return res_df


def omega_excess_return(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, MAR: float = 0.0, scale: int | None = None
) -> float | pd.Series | pd.DataFrame:
    r"""
    Omega excess return = Rp - 3 * SigmaD * SigmaDM
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    ra_cols = ra_df.columns
    rb_cols = rb_df.columns

    results = []

    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            merged = pd.concat([ra_df[ra_col], rb_df[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            rp = return_annualized(a, scale=scale)
            sigma_d = downside_deviation(a, MAR=MAR) * np.sqrt(scale)
            sigma_dm = downside_deviation(b, MAR=MAR) * np.sqrt(scale)

            val = rp - 3 * sigma_d * sigma_dm
            col_results.append(float(val))

        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(rb_cols) == 1 and len(ra_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0, :]
    elif len(ra_cols) == 1:
        return res_df.iloc[:, 0]
    else:
        return res_df


def omega_sharpe_ratio(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""
    Omega-Sharpe Ratio = (UpsidePotential - DownsidePotential) / DownsidePotential
    r"""

    def _calc(s: pd.Series, mar: float) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        up_pot = upside_potential(s, MAR=mar)
        down_pot = downside_potential(s, MAR=mar)
        if down_pot == 0:
            return np.nan
        return float((up_pot - down_pot) / down_pot)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR)
    else:
        return _calc(R, MAR)


def downside_sharpe_ratio(R: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0.0) -> float | pd.Series:
    r"""
    Downside Sharpe Ratio = mean(R - Rf) / (sqrt(2) * SemiSD(R - Rf)).
    r"""
    xR = return_excess(R, Rf)

    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        mu_hat = s.mean()
        semisd = np.sqrt(np.mean(((s - mu_hat) ** 2) * (s <= mu_hat)))
        if semisd == 0:
            return np.nan
        return float(mu_hat / (semisd * np.sqrt(2)))

    if isinstance(xR, pd.DataFrame):
        return xR.apply(_calc)
    return _calc(xR)





def kappa(R: pd.Series | pd.DataFrame, MAR: float = 0.0, l: int = 2) -> float | pd.Series:
    r"""
    Calculate Kappa.
    Kappa = (mean(R) - MAR) / (mean(max(MAR - R, 0)^l))^(1/l)
    r"""

    def _calc(s: pd.Series, mar: float, L: int) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan

        m = s.mean()
        r_down = s[s < mar]
        denom = ((1 / len(s)) * np.sum((mar - r_down) ** L)) ** (1 / L)
        if denom == 0:
            return np.nan
        return float((m - mar) / denom)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR, L=l)
    else:
        return _calc(R, MAR, l)


def annualized_excess_return(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, scale: int | None = None, geometric: bool = True
) -> float | pd.Series | pd.DataFrame:
    r"""
    Annualized excess return.
    Geometric: (1 + Rpa) / (1 + Rba) - 1
    Arithmetic: Rpa - Rba
    where Rpa and Rba are annualized returns.
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    ra_cols = ra_df.columns
    rb_cols = rb_df.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            merged = pd.concat([ra_df[ra_col], rb_df[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            rpa = return_annualized(a, scale=scale, geometric=True)
            rba = return_annualized(b, scale=scale, geometric=True)

            if geometric:
                val = (1 + rpa) / (1 + rba) - 1
            else:
                val = rpa - rba

            col_results.append(float(val))
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(rb_cols) == 1 and len(ra_cols) == 1:
        return float(res_df.iloc[0, 0])
    elif len(rb_cols) == 1:
        return res_df.iloc[0, :]
    elif len(ra_cols) == 1:
        return res_df.iloc[:, 0]
    else:
        return res_df


def bernardo_ledoit_ratio(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate Bernardo and Ledoit Ratio.
    Sum of positive returns / Absolute sum of negative returns.
    r"""

    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        pos = s[s > 0].sum()
        neg = s[s < 0].sum()
        if neg == 0:
            return np.inf
        return pos / abs(neg)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc)
    else:
        return _calc(R)


def d_ratio(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate D Ratio (Carl Bacon, 2008).

    ``(n_d * sum(max(-R, 0))) / (n_u * sum(max(R, 0)))``.
    r"""

    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        pos = s[s > 0]
        neg = s[s < 0]
        if len(pos) == 0 or pos.sum() == 0:
            return np.inf
        return float((len(neg) * abs(neg.sum())) / (len(pos) * pos.sum()))

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc)
    return _calc(R)


def rachev_ratio(
    R: pd.Series | pd.DataFrame, alpha: float = 0.1, beta: float = 0.1, rf: float | pd.Series | pd.DataFrame = 0.0
) -> float | pd.Series:
    r"""
    Calculate Rachev Ratio.
    ETL(upper, beta) / ETL(lower, alpha) on excess returns R - rf.
    r"""
    xR = return_excess(R, rf)

    def _calc(s: pd.Series, a: float, b: float) -> float:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return np.nan

        q_lower = float(np.percentile(s, a * 100))
        es_lower = float(-s[s <= q_lower].mean())
        if es_lower == 0.0 or np.isnan(es_lower):
            return np.nan

        # Symmetric ETL_beta(-X) operator (Biglova et al. 2004), ensuring RR(-X, a, b) == 1 / RR(X, b, a)
        neg_s = -s
        q_upper = float(np.percentile(neg_s, b * 100))
        es_upper = float(-neg_s[neg_s <= q_upper].mean())

        return es_upper / es_lower

    if isinstance(xR, pd.DataFrame):
        return xR.apply(_calc, a=alpha, b=beta)
    else:
        return _calc(xR, alpha, beta)


def prospect_ratio(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""
    Calculate Prospect Ratio.
    (Sum(pos) + 2.25 * Sum(neg) - MAR) / (DownsideDeviation * n).
    r"""

    def _calc(s: pd.Series, mar: float) -> float:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return np.nan

        pos = s[s > 0].sum()
        neg = s[s < 0].sum()

        dd = downside_deviation(s, MAR=mar, method="full")
        if dd == 0:
            return np.nan

        return float((pos + 2.25 * neg - mar) / (dd * n))

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR)
    else:
        return _calc(R, MAR)


def adjusted_sharpe_ratio(R: pd.Series | pd.DataFrame, Rf: float = 0.0, scale: int | None = None) -> float | pd.Series:
    r"""
    Calculate Adjusted Sharpe Ratio.
    Incorporates skewness and kurtosis penalty.
    r"""
    if scale is None:
        scale = _get_scale(R)

    def _calc(s: pd.Series, rf: float, sc: int) -> float:
        s = s.dropna()
        if len(s) < 2:
            return np.nan

        sr = sharpe_ratio(s, Rf=rf, annualize=True, scale=sc)
        assert isinstance(sr, (int, float, np.floating))
        sr_f = float(sr)
        s_val = skewness(s, method="moment")
        k_val = kurtosis(s, method="moment")  # Absolute kurtosis

        return sr_f * (1 + (s_val / 6.0) * sr_f - ((k_val - 3.0) / 24.0) * sr_f**2)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, rf=Rf, sc=scale)
    else:
        return _calc(R, Rf, scale)








def prob_sharpe_ratio(
    R: pd.Series | pd.DataFrame | None = None,
    refSR: float | pd.Series | pd.DataFrame = 0.0,
    Rf: float | pd.Series = 0.0,
    ignore_skewness: bool = False,
    ignore_kurtosis: bool = True,
    weights: np.ndarray | list[float] | pd.Series | None = None,
    n: int | None = None,
    sr: float | None = None,
    sk: float | None = None,
    kr: float | None = None,
) -> float | pd.Series:
    r"""
    Calculate Probabilistic Sharpe Ratio (PSR).

    Supports either a return series/DataFrame ``R`` (optionally combined via
    ``weights``) or direct summary statistics ``(n, sr, sk, kr)`` when ``R is None``.

    Formula:

    .. math::

        PSR(\widehat{SR}^*) = \Phi\left(
            \frac{(\widehat{SR} - SR^*)\sqrt{T-1}}
                 {\sqrt{1 - \widehat{SR}\,\hat\gamma_3 + \frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}
        \right)
    """
    from scipy.stats import norm

    def _psr_from_stats(n_obs: int, sr_val: float, rsr: float, sk_val: float, kr_val: float) -> float:
        if n_obs <= 2:
            return np.nan
        numerator = (sr_val - rsr) * np.sqrt(n_obs - 1)
        denom_sq = max(1e-10, 1.0 - sr_val * sk_val + (sr_val**2) * (kr_val - 1.0) / 4.0)
        return float(norm.cdf(numerator / np.sqrt(denom_sq)))

    if R is None:
        if n is None or sr is None:
            raise ValueError("When R is None, both 'n' and 'sr' must be provided.")
        if not isinstance(refSR, (int, float, np.floating)):
            raise ValueError("refSR must be a scalar float when computing PSR from summary statistics.")
        sk_val = 0.0 if ignore_skewness else (0.0 if sk is None else float(sk))
        kr_val = 3.0 if ignore_kurtosis else (3.0 if kr is None else float(kr))
        return _psr_from_stats(int(n), float(sr), float(refSR), sk_val, kr_val)

    if weights is not None:
        if not isinstance(R, pd.DataFrame):
            raise ValueError("R must be a DataFrame when weights are provided.")
        w_arr = np.asarray(weights, dtype=float).ravel()
        if len(w_arr) != R.shape[1]:
            raise ValueError(f"weights must have {R.shape[1]} elements.")
        R = pd.Series(R.to_numpy(dtype=float) @ w_arr, index=R.index, name="portfolio")

    def _psr_single(s: pd.Series, rsr: float, rf: float | pd.Series) -> float:
        s = s.dropna()
        n_obs = len(s)
        if n_obs <= 2:
            return np.nan
        rf_aligned: float | pd.Series = rf.loc[s.index] if isinstance(rf, pd.Series) else rf
        from typing import cast

        sr_val = cast(float, sharpe_ratio(s, Rf=rf_aligned, annualize=False, geometric=False))
        sk_val = skewness(s) if not ignore_skewness else 0.0
        kr_val = kurtosis(s, method="moment") if not ignore_kurtosis else 3.0
        return _psr_from_stats(n_obs, sr_val, rsr, sk_val, kr_val)

    if isinstance(R, pd.DataFrame):
        # Resolve refSR to a per-column mapping
        if isinstance(refSR, (list, np.ndarray)):
            ref_map = pd.Series(refSR, index=R.columns)
        elif isinstance(refSR, pd.DataFrame):
            ref_map = refSR.iloc[0]
        elif isinstance(refSR, pd.Series):
            ref_map = refSR
        else:
            # Scalar: broadcast to all columns
            ref_map = pd.Series(float(refSR), index=R.columns)
        return pd.Series(
            {col: _psr_single(R[col], float(ref_map[col]), Rf) for col in R.columns}
        )
    else:
        rsr_scalar = float(refSR.iloc[0]) if isinstance(refSR, (pd.Series, pd.DataFrame)) else float(refSR)
        return _psr_single(R, rsr_scalar, Rf)

def sterling_ratio(R: pd.Series | pd.DataFrame, scale: int | None = None, excess: float = 0.1) -> float | pd.Series:
    r"""
    Calculate Sterling Ratio.

    Sterling Ratio = Annualized Return / (Absolute Maximum Drawdown + Excess)
    r"""
    if scale is None:
        scale = _get_scale(R)

    def _calc(s: pd.Series, sc: int, ex: float) -> float:
        s_clean = s.dropna()
        if s_clean.empty:
            return np.nan
        ann_ret = return_annualized(s_clean, scale=sc, geometric=True)
        mdd = abs(max_drawdown(s_clean))
        return ann_ret / (mdd + ex)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, sc=scale, ex=excess)
    else:
        return _calc(R, scale, excess)


def hurst_index(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate the Hurst Index (Simplified Rescaled Range analysis).
    H = log(m)/log(n)
    where m = [max(z_i) - min(z_i)]/sigma_p,
    z_i = sum(r_j - mean(r)) for j=1 to i,
    and n = number of observations.
    r"""

    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        n = len(s)
        if n < 2:
            return np.nan

        vals = s.to_numpy(dtype=float)
        if np.ptp(vals) == 0.0:
            return np.nan
        mean = float(np.mean(vals))
        std = float(s.std(ddof=1))
        if std <= np.finfo(np.float64).eps * abs(mean):
            return np.nan

        z = np.cumsum(vals - mean)
        m = (float(np.max(z)) - float(np.min(z))) / std
        if m <= 0:
            return np.nan
        return float(np.log(m) / np.log(n))

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc)
    else:
        return _calc(R)


def to_period_contributions(Contributions: pd.Series | pd.DataFrame, period: str = "years") -> pd.DataFrame:
    r"""
    Aggregate high-frequency contributions to lower frequency.
    Valid periods: 'weeks', 'months', 'quarters', 'years', 'all'.
    r"""
    if isinstance(Contributions, pd.Series):
        C = Contributions.to_frame()
    else:
        C = Contributions.copy()

    if not isinstance(C.index, pd.DatetimeIndex):
        raise ValueError("Contributions index must be a DatetimeIndex.")

    # Calculate portfolio return from contributions
    pret = C.sum(axis=1)

    # Lagged cumulative wealth index
    # R code: lag.cum.ret = na.fill(xts::lag.xts(cumprod(1+pret),1),1)
    cum_ret = (1 + pret).cumprod()
    lag_cum_ret = cum_ret.shift(1).fillna(1.0)

    # Weighted contributions
    # R code: wgt.contrib = C * rep(lag.cum.ret, NCOL(C))
    wgt_contrib = C.multiply(lag_cum_ret, axis=0)

    if period == "all":
        # Sum everything
        res = wgt_contrib.sum().to_frame().T
        res.index = [C.index[-1]]
    else:
        # Aggregate by period
        freq_map = {"weeks": "W", "months": "ME", "quarters": "QE", "years": "YE"}
        freq = freq_map.get(period)
        if freq is None:
            raise ValueError(f"Invalid period: {period}")

        # R code: sum(wgt.contrib[span] / rep(head(lag.cum.ret[span],1), NCOL(wgt.contrib)))
        # For each period, we divide by the wealth index at the start of that period.

        rows = {}
        for dt, group in wgt_contrib.groupby(pd.Grouper(freq=freq)):
            if group.empty:
                continue
            first_lag = lag_cum_ret.loc[group.index[0]]
            rows[dt] = group.sum() / first_lag
        res = pd.DataFrame.from_dict(rows, orient="index") if rows else pd.DataFrame(columns=wgt_contrib.columns)

    # Add Portfolio Return column
    res["Portfolio Return"] = res.sum(axis=1)
    return res


def _portfolio_geometric_kernel(
    ret_arr: np.ndarray,
    segments: list[tuple[int, int, np.ndarray]],
    value: float,
    cost_arr: np.ndarray,
    need_contrib: bool,
    need_verbose: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    n_obs, n_cols = ret_arr.shape
    out_ret = np.zeros(n_obs, dtype=float)
    bop_val = np.zeros((n_obs, n_cols), dtype=float)
    eop_val = np.zeros((n_obs, n_cols), dtype=float)
    contrib = np.zeros((n_obs, n_cols), dtype=float) if (need_contrib or need_verbose) else None
    bop_w = np.zeros((n_obs, n_cols), dtype=float) if need_verbose else None
    eop_w = np.zeros((n_obs, n_cols), dtype=float) if need_verbose else None

    has_cost = bool(np.any(cost_arr != 0.0))
    end_value = float(value)
    k = 0

    for start, end, w_vec in segments:
        if start >= end:
            continue
        for j in range(start, end):
            prior_end_value = end_value
            cost_alloc = np.zeros(n_cols, dtype=float)

            if j == start:
                if has_cost and k > 0 and end_value != 0.0:
                    drifted_w = eop_val[k - 1] / end_value
                    turnover = np.abs(w_vec - drifted_w)
                    drag = float(np.sum(turnover * cost_arr))
                    if drag > 0.0:
                        cost_alloc = end_value * (turnover * cost_arr)
                    end_value = end_value * (1.0 - drag)
                bop_val[k] = end_value * w_vec
            else:
                bop_val[k] = eop_val[k - 1]

            bop_total = float(np.sum(bop_val[k]))
            eop_val[k] = (1.0 + ret_arr[j]) * bop_val[k]
            eop_total = float(np.sum(eop_val[k]))

            if contrib is not None:
                if prior_end_value != 0.0:
                    contrib[k] = (ret_arr[j] * bop_val[k] - cost_alloc) / prior_end_value
                if bop_w is not None and eop_w is not None:
                    bop_w[k] = bop_val[k] / bop_total if bop_total != 0.0 else 0.0
                    eop_w[k] = eop_val[k] / eop_total if eop_total != 0.0 else 0.0

            out_ret[k] = (eop_total / prior_end_value - 1.0) if prior_end_value != 0.0 else 0.0
            end_value = eop_total
            k += 1

    return (
        out_ret,
        contrib,
        bop_w,
        eop_w,
        bop_val if need_verbose else None,
        eop_val if need_verbose else None,
    )


def _portfolio_arithmetic_kernel(
    ret_arr: np.ndarray,
    segments: list[tuple[int, int, np.ndarray]],
    cost_arr: np.ndarray,
    need_contrib: bool,
    need_verbose: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    n_obs, n_cols = ret_arr.shape
    out_ret = np.zeros(n_obs, dtype=float)
    bop_w = np.zeros((n_obs, n_cols), dtype=float)
    eop_w = np.zeros((n_obs, n_cols), dtype=float)
    contrib = np.zeros((n_obs, n_cols), dtype=float)
    has_cost = bool(np.any(cost_arr != 0.0))
    k = 0

    for start, end, w_vec in segments:
        if start >= end:
            continue
        for j in range(start, end):
            cost_drag = np.zeros(n_cols, dtype=float)
            if j == start:
                if has_cost and k > 0:
                    cost_drag = np.abs(w_vec - eop_w[k - 1]) * cost_arr
                bop_w[k] = w_vec
            else:
                bop_w[k] = eop_w[k - 1]
            contrib[k] = ret_arr[j] * bop_w[k] - cost_drag
            gross_eop = bop_w[k] * (1.0 + ret_arr[j])
            denom = float(np.sum(gross_eop))
            eop_w[k] = gross_eop / denom if denom != 0.0 else 0.0
            out_ret[k] = float(np.sum(contrib[k]))
            k += 1

    return (
        out_ret,
        contrib if (need_contrib or need_verbose) else None,
        bop_w if need_verbose else None,
        eop_w if need_verbose else None,
    )


@overload
def return_portfolio(
    R: pd.Series | pd.DataFrame,
    weights: pd.Series | pd.DataFrame | list | np.ndarray | None = None,
    wealth_index: bool = False,
    contribution: bool = False,
    geometric: bool = True,
    rebalance_on: str | None = "none",
    value: float = 1.0,
    *,
    verbose: Literal[True],
    rebal_cost: float | list[float] | np.ndarray | pd.Series = 0.0,
    full_investment: bool = False,
) -> dict[str, pd.Series | pd.DataFrame]: ...


@overload
def return_portfolio(
    R: pd.Series | pd.DataFrame,
    weights: pd.Series | pd.DataFrame | list | np.ndarray | None = None,
    wealth_index: bool = False,
    *,
    contribution: Literal[True],
    geometric: bool = True,
    rebalance_on: str | None = "none",
    value: float = 1.0,
    verbose: Literal[False] = False,
    rebal_cost: float | list[float] | np.ndarray | pd.Series = 0.0,
    full_investment: bool = False,
) -> pd.DataFrame: ...


@overload
def return_portfolio(
    R: pd.Series | pd.DataFrame,
    weights: pd.Series | pd.DataFrame | list | np.ndarray | None = None,
    wealth_index: bool = False,
    contribution: Literal[False] = False,
    geometric: bool = True,
    rebalance_on: str | None = "none",
    value: float = 1.0,
    verbose: Literal[False] = False,
    rebal_cost: float | list[float] | np.ndarray | pd.Series = 0.0,
    full_investment: bool = False,
) -> pd.Series: ...


@overload
def return_portfolio(
    R: pd.Series | pd.DataFrame,
    weights: pd.Series | pd.DataFrame | list | np.ndarray | None = None,
    wealth_index: bool = False,
    contribution: bool = False,
    geometric: bool = True,
    rebalance_on: str | None = "none",
    value: float = 1.0,
    verbose: bool = False,
    rebal_cost: float | list[float] | np.ndarray | pd.Series = 0.0,
    full_investment: bool = False,
) -> pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame]: ...


def return_portfolio(
    R: pd.Series | pd.DataFrame,
    weights: pd.Series | pd.DataFrame | list | np.ndarray | None = None,
    wealth_index: bool = False,
    contribution: bool = False,
    geometric: bool = True,
    rebalance_on: str | None = "none",
    value: float = 1.0,
    verbose: bool = False,
    rebal_cost: float | list[float] | np.ndarray | pd.Series = 0.0,
    full_investment: bool = False,
) -> pd.Series | pd.DataFrame | dict[str, pd.Series | pd.DataFrame]:
    r"""
    Calculate weighted returns for a portfolio of assets.

    Supports static weights with periodic calendar rebalancing (``rebalance_on``)
    or time-indexed dynamic ``weights`` DataFrames (end-of-period convention: a weight
    stamped on date ``t`` takes effect for returns strictly after ``t``), optional
    proportional rebalancing transaction costs (``rebal_cost``), ``full_investment``
    NA weight renormalization, wealth index, per-asset contributions, and full
    ``verbose`` attribution outputs.
    """
    r_df = R.to_frame() if isinstance(R, pd.Series) else R.copy()
    is_time_weights = (
        isinstance(weights, pd.DataFrame)
        and isinstance(weights.index, pd.DatetimeIndex)
        and isinstance(r_df.index, pd.DatetimeIndex)
    )

    if is_time_weights:
        assert isinstance(weights, pd.DataFrame)
        if rebalance_on not in (None, "none"):
            warnings.warn(
                "rebalance_on is ignored when weights is a time-indexed DataFrame.",
                UserWarning,
                stacklevel=2,
            )
        if weights.shape[1] > r_df.shape[1]:
            raise ValueError("number of assets in weights is greater than number of columns in R")
        common_cols = [c for c in weights.columns if c in r_df.columns]
        if len(common_cols) == weights.shape[1]:
            if len(common_cols) < r_df.shape[1]:
                warnings.warn(
                    "number of assets in weights is less than columns in R; subsetting R to matching columns.",
                    UserWarning,
                    stacklevel=2,
                )
            r_df = r_df[common_cols]
            w_df = weights[common_cols].sort_index().astype(float)
        elif weights.shape[1] == r_df.shape[1]:
            w_df = weights.sort_index().astype(float)
            w_df.columns = r_df.columns
        else:
            raise ValueError(f"weights must have {r_df.shape[1]} columns matching R")
    else:
        w_df = None

    r_isna = r_df.isna().to_numpy()
    if r_isna.any():
        if not full_investment:
            warnings.warn("NAs detected: filling NAs with zeros", stacklevel=2)
        r_df = r_df.fillna(0.0)

    n_obs, n_cols = r_df.shape
    r_idx = r_df.index

    # Validate rebal_cost
    cost_in = np.asarray(rebal_cost, dtype=float)
    if cost_in.ndim == 0:
        cost_arr = np.full(n_cols, float(cost_in), dtype=float)
    else:
        cost_arr = cost_in.flatten()
        if len(cost_arr) != n_cols:
            raise ValueError("rebal_cost must be a scalar or have length equal to number of assets in R")

    # Build (start_idx, end_idx, weight_vector) segments
    segments: list[tuple[int, int, np.ndarray]] = []
    if is_time_weights:
        assert w_df is not None
        assert isinstance(r_idx, pd.DatetimeIndex)
        if r_idx[-1] <= w_df.index[0]:
            raise ValueError(
                f"last date in R ({r_idx[-1]}) occurs on or before first weight date ({w_df.index[0]})"
            )
        if w_df.index[0] >= r_idx[0]:
            warnings.warn(
                "First weights period is on or after the start of R. Setting preceding periods to equal weight.",
                UserWarning,
                stacklevel=2,
            )
            eq_row = pd.DataFrame(
                [np.full(n_cols, 1.0 / n_cols)],
                index=pd.DatetimeIndex([r_idx[0] - pd.Timedelta(days=1)]),
                columns=w_df.columns,
            )
            w_df = pd.concat([eq_row, w_df])

        w_dates = w_df.index
        assert isinstance(w_dates, pd.DatetimeIndex)
        w_vals = w_df.to_numpy(dtype=float)
        r_ns = r_idx.asi8
        w_ns = w_dates.asi8
        for i in range(len(w_dates)):
            start = int(np.searchsorted(r_ns, w_ns[i], side="right"))
            end = n_obs if i == len(w_dates) - 1 else int(np.searchsorted(r_ns, w_ns[i + 1], side="right"))
            if start < end:
                segments.append((start, end, w_vals[i].copy()))
    else:
        if weights is None:
            w_arr = np.full(n_cols, 1.0 / n_cols, dtype=float)
        else:
            if isinstance(weights, pd.Series) and all(c in weights.index for c in r_df.columns):
                w_arr = weights.loc[r_df.columns].to_numpy(dtype=float)
            else:
                w_arr = np.asarray(weights, dtype=float).flatten()
            if len(w_arr) != n_cols:
                raise ValueError(f"weights must have {n_cols} elements")

        if rebalance_on is None or rebalance_on == "none":
            endpoints = [0, n_obs]
        else:
            freq_map = {"years": "YE", "quarters": "QE", "months": "ME", "weeks": "W", "days": "D"}
            resamp_rule = freq_map.get(rebalance_on)
            if resamp_rule is None:
                raise ValueError(f"unsupported rebalance_on: {rebalance_on}")

            grp = r_df.groupby(pd.Grouper(freq=resamp_rule))
            endpoints = []
            for _name, g in grp:
                if not g.empty:
                    start_loc = r_df.index.get_loc(g.index[0])
                    if isinstance(start_loc, slice):
                        start_idx = start_loc.start or 0
                    elif isinstance(start_loc, np.ndarray):
                        start_idx = int(np.flatnonzero(start_loc)[0])
                    else:
                        start_idx = int(start_loc)
                    endpoints.append(start_idx)
            endpoints.append(n_obs)
            if endpoints[0] != 0:
                endpoints.insert(0, 0)
            endpoints = sorted(set(endpoints))

        for i in range(len(endpoints) - 1):
            if endpoints[i] < endpoints[i + 1]:
                segments.append((endpoints[i], endpoints[i + 1], w_arr.copy()))

    # Handle full_investment NA renormalization across availability state changes
    if full_investment and r_isna.any():
        diff_rows = np.any(np.diff(r_isna.astype(int), axis=0) != 0, axis=1)
        change_points = {int(idx) for idx in np.flatnonzero(diff_rows) + 1}
        refined: list[tuple[int, int, np.ndarray]] = []
        for start, end, w_vec in segments:
            cuts = sorted(p for p in change_points if start < p < end)
            pts = [start, *cuts, end]
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                avail = ~r_isna[a]
                w_adj = np.where(avail, w_vec, 0.0)
                s_w = float(np.sum(w_adj))
                if s_w > 0.0:
                    w_adj = w_adj / s_w
                refined.append((a, b, w_adj))
        segments = refined

    cols = list(r_df.columns)
    ret_arr = r_df.to_numpy(dtype=float)

    # Add Residual cash column if weights don't sum to 1 (both geometric and arithmetic)
    if segments:
        w_sums = np.array([float(np.sum(w)) for _, _, w in segments])
        if not np.allclose(w_sums, 1.0, atol=1e-8):
            warnings.warn(
                "The weights for one or more periods do not sum up to 1: "
                "assuming a return of 0 for the residual weights",
                UserWarning,
                stacklevel=2,
            )
            res_col = "Residual" if "Residual" not in cols else "Residual_1"
            cols.append(res_col)
            ret_arr = np.column_stack([ret_arr, np.zeros(n_obs, dtype=float)])
            cost_arr = np.append(cost_arr, 0.0)
            segments = [(s, e, np.append(w, 1.0 - float(np.sum(w)))) for s, e, w in segments]

    active_start = segments[0][0] if segments else 0
    active_len = sum(e - s for s, e, _ in segments)
    out_idx = r_idx[active_start : active_start + active_len]

    if geometric:
        out_ret_full, contrib_full, bop_w_full, eop_w_full, bop_v_full, eop_v_full = _portfolio_geometric_kernel(
            ret_arr, segments, value, cost_arr, contribution, verbose
        )
        ret_s = pd.Series(out_ret_full[:active_len], index=out_idx, name="portfolio.returns")
        result_s = (1.0 + ret_s).cumprod().rename("portfolio.wealthindex") if wealth_index else ret_s
        if verbose:
            assert contrib_full is not None and bop_w_full is not None and eop_w_full is not None
            assert bop_v_full is not None and eop_v_full is not None
            out: dict[str, pd.Series | pd.DataFrame] = {
                "returns": ret_s,
                "contribution": pd.DataFrame(contrib_full[:active_len], index=out_idx, columns=cols),
                "BOP.Weight": pd.DataFrame(bop_w_full[:active_len], index=out_idx, columns=cols),
                "EOP.Weight": pd.DataFrame(eop_w_full[:active_len], index=out_idx, columns=cols),
                "BOP.Value": pd.DataFrame(bop_v_full[:active_len], index=out_idx, columns=cols),
                "EOP.Value": pd.DataFrame(eop_v_full[:active_len], index=out_idx, columns=cols),
            }
            if wealth_index:
                out["wealthindex"] = result_s
            return out
        if contribution:
            assert contrib_full is not None
            contrib_df = pd.DataFrame(contrib_full[:active_len], index=out_idx, columns=cols)
            return pd.concat([result_s.to_frame(), contrib_df], axis=1)
        return result_s

    out_ret_full, contrib_full, bop_w_full, eop_w_full = _portfolio_arithmetic_kernel(
        ret_arr, segments, cost_arr, contribution, verbose
    )
    ret_s = pd.Series(out_ret_full[:active_len], index=out_idx, name="portfolio.returns")
    result_s = (ret_s.cumsum() + 1.0).rename("portfolio.wealthindex") if wealth_index else ret_s
    if verbose:
        assert contrib_full is not None and bop_w_full is not None and eop_w_full is not None
        out = {
            "returns": ret_s,
            "contribution": pd.DataFrame(contrib_full[:active_len], index=out_idx, columns=cols),
            "BOP.Weight": pd.DataFrame(bop_w_full[:active_len], index=out_idx, columns=cols),
            "EOP.Weight": pd.DataFrame(eop_w_full[:active_len], index=out_idx, columns=cols),
        }
        if wealth_index:
            out["wealthindex"] = result_s
        return out
    if contribution:
        assert contrib_full is not None
        contrib_df = pd.DataFrame(contrib_full[:active_len], index=out_idx, columns=cols)
        return pd.concat([result_s.to_frame(), contrib_df], axis=1)
    return result_s


return_rebalancing = return_portfolio


def return_relative(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    r"""
    Calculate the relative return ratio of one asset to another over time.
    """
    is_both_series = isinstance(Ra, pd.Series) and isinstance(Rb, pd.Series)
    has_names = False
    if is_both_series:
        has_names = (Ra.name is not None) and (Rb.name is not None)

    Ra_df = Ra.to_frame(name=Ra.name if Ra.name is not None else "Ra") if isinstance(Ra, pd.Series) else Ra
    Rb_df = Rb.to_frame(name=Rb.name if Rb.name is not None else "Rb") if isinstance(Rb, pd.Series) else Rb

    if not Ra_df.isna().any().any() and not Rb_df.isna().any().any():
        common_idx = Ra_df.index.intersection(Rb_df.index)
        cum_a = (1.0 + Ra_df.loc[common_idx]).cumprod()
        cum_b = (1.0 + Rb_df.loc[common_idx]).cumprod()
        results = {}
        for col_a in cum_a.columns:
            for col_b in cum_b.columns:
                results[f"{col_a}/{col_b}"] = cum_a[col_a] / cum_b[col_b]
        res_df = pd.DataFrame(results)
        if is_both_series:
            out_s = res_df.iloc[:, 0]
            out_s.name = f"{Ra.name}/{Rb.name}" if has_names else None
            return out_s
        return res_df

    # Slow Path: 存在 NaN 时，严格按每对列局部对齐 dropna
    results = {}
    for col_a in Ra_df.columns:
        for col_b in Rb_df.columns:
            merged = pd.concat([Ra_df[col_a], Rb_df[col_b]], axis=1).dropna()
            if merged.empty:
                results[f"{col_a}/{col_b}"] = pd.Series(dtype=float)
                continue
            cum_a = (1.0 + merged.iloc[:, 0]).cumprod()
            cum_b = (1.0 + merged.iloc[:, 1]).cumprod()
            results[f"{col_a}/{col_b}"] = cum_a / cum_b

    res_df = pd.DataFrame(results)
    if is_both_series:
        out_s = res_df.iloc[:, 0]
        out_s.name = f"{Ra.name}/{Rb.name}" if has_names else None
        return out_s
    return res_df












# ---------------------------------------------------------------------------
# CAPM and SFM Auxiliary Metrics
# ---------------------------------------------------------------------------






















# ---------------------------------------------------------------------------
# Period Contribution Wrappers
# ---------------------------------------------------------------------------


def to_weekly_contributions(Contributions: pd.Series | pd.DataFrame) -> pd.DataFrame:
    r"""Aggregate contributions to weekly frequency."""
    return to_period_contributions(Contributions, period="weeks")


def to_monthly_contributions(Contributions: pd.Series | pd.DataFrame) -> pd.DataFrame:
    r"""Aggregate contributions to monthly frequency."""
    return to_period_contributions(Contributions, period="months")


def to_quarterly_contributions(Contributions: pd.Series | pd.DataFrame) -> pd.DataFrame:
    r"""Aggregate contributions to quarterly frequency."""
    return to_period_contributions(Contributions, period="quarters")


def to_yearly_contributions(Contributions: pd.Series | pd.DataFrame) -> pd.DataFrame:
    r"""Aggregate contributions to yearly frequency."""
    return to_period_contributions(Contributions, period="years")

