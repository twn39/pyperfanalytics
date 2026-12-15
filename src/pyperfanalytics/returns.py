import numpy as np
import pandas as pd
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# Backward-compatibility re-exports from pyperfanalytics.core
# ---------------------------------------------------------------------------
# The 16 foundational functions below were extracted to core.py (M4 Phase 1).
# They are re-imported here so that any existing code using
#   ``from pyperfanalytics.returns import return_annualized``
# continues to work without modification.
from pyperfanalytics.core import (  # noqa: E402 F401
    downside_deviation,
    downside_frequency,
    downside_potential,
    gain_deviation,
    level_calculate,
    loss_deviation,
    mean_absolute_deviation,
    return_annualized,
    return_calculate,
    return_cumulative,
    return_excess,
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
from pyperfanalytics.utils import _get_scale


def sortino_ratio(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""
    Calculate the Sortino Ratio.
    r"""
    # R code: mean(Return.excess(R, MAR), na.rm=TRUE)/DownsideDeviation(R, MAR)
    excess_return = (R - MAR).mean()
    downside_risk = downside_deviation(R, MAR=MAR, method="full")
    if isinstance(excess_return, pd.Series) or isinstance(downside_risk, pd.Series):
        return excess_return / downside_risk
    if downside_risk == 0:
        if excess_return > 0:
            return float("inf")
        if excess_return < 0:
            return float("-inf")
        return float("nan")
    return float(excess_return / downside_risk)


def sharpe_ratio(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    p: float = 0.95,
    FUN: str = "StdDev",
    annualize: bool = False,
    scale: int | None = None,
    geometric: bool = False,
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

    Returns
    -------
    float or pd.Series
        The Sharpe Ratio.
    r"""
    from pyperfanalytics.risk import es_modified, var_modified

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
            return ret / ann_risk
        else:
            return ret / xR.std()
    elif FUN == "VaR":
        # Default VaR in PA's SharpeRatio is 'modified'
        risk = var_modified(xR, p=p)
        return ret / risk
    elif FUN == "ES":
        risk = es_modified(xR, p=p)
        return ret / risk
    elif FUN == "SemiSD":
        # R's SharpeRatio(FUN="SemiSD") calls DownsideSharpeRatio.
        # DSR uses SemiDeviation (MAR=mean(R), method="full") as the risk measure.
        # Note: SharpeRatio does NOT annualize when FUN="SemiSD" in R.
        # Reference: PerformanceAnalytics/R/SharpeRatio.R line 219
        if isinstance(R, pd.DataFrame):
            risk = R.apply(lambda s: downside_deviation(s, MAR=s.mean(), method="full"))
        else:
            risk = downside_deviation(R, MAR=R.mean(), method="full")

        return ret / (risk * np.sqrt(2))
    else:
        raise NotImplementedError(f"Function {FUN} not yet implemented.")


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
        return res_df.iloc[0, 0]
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
    from pyperfanalytics.risk import tracking_error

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


def capm_alpha(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate CAPM alpha of returns against a benchmark.

    Alpha represents the excess return of an investment relative to the return of
    a benchmark index, adjusted for the systemic risk (beta) of the investment.

    Formula:

    .. math::

        \alpha = \\overline{R_a - R_f} - \beta \\cdot \\overline{R_b - R_f}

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
        CAPM Alpha value(s).
    r"""
    from pyperfanalytics.risk import capm_beta

    # Standardize inputs
    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    xRa = return_excess(ra_df, Rf)
    # capm_beta expects Ra, Rb, Rf
    beta = capm_beta(Ra, Rb, Rf)

    # xRa is a DataFrame. xRb handled by capm_beta grid-style
    # R's CAPM.alpha: xRa = Return.excess(Ra, Rf) and then alpha = mean(xRa) - beta * mean(xRb)
    # Our capm_beta returns a float, Series, or DataFrame

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    xRb = return_excess(rb_df, Rf)

    # Alignment and calculation (matching capm_beta logic for pairs)
    ra_cols = xRa.columns
    rb_cols = xRb.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            merged = pd.concat([xRa[ra_col], xRb[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            # alpha = mean(xRa) - beta * mean(xRb)
            # Fetch beta for this specific pair
            if isinstance(beta, pd.DataFrame):
                b = beta.loc[rb_col, ra_col]
            elif isinstance(beta, pd.Series):
                b = beta[ra_col]
            else:
                b = beta

            alpha = merged.iloc[:, 0].mean() - b * merged.iloc[:, 1].mean()
            col_results.append(alpha)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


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
    from pyperfanalytics.risk import capm_beta

    if scale is None:
        scale = _get_scale(Ra)

    xRa = return_excess(Ra, Rf)
    ann_return = return_annualized(xRa, scale=scale, geometric=True)
    beta = capm_beta(Ra, Rb, Rf)

    # Division will handle Series/DataFrame alignment
    return ann_return / beta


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
    from pyperfanalytics.drawdowns import max_drawdown

    if scale is None:
        scale = _get_scale(R)

    ann_return = return_annualized(R, scale=scale, geometric=geometric)
    mdd = np.abs(max_drawdown(R, geometric=geometric))

    return ann_return / mdd


def up_down_ratios(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, method: str = "Capture", side: str = "Up"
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
                else:
                    # R code: sum(UpRa)/sum(UpRb)
                    col_results.append(s_ra[mask].sum() / s_rb[mask].sum())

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
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


def up_capture(Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Up Capture Ratio.
    r"""
    return up_down_ratios(Ra, Rb, method="Capture", side="Up")


def down_capture(Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Down Capture Ratio.
    r"""
    return up_down_ratios(Ra, Rb, method="Capture", side="Down")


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
        s = s.dropna()
        sr = sr.dropna()
        if len(s) == 0 or len(sr) == 0:
            return np.nan

        # R code: mean(xR) / StdDev(R)^2
        # StdDev(R) in PA is sample SD (ddof=1)
        kr = s.mean() / (sr.std(ddof=1) ** 2)
        if meth == "half":
            kr = kr / 2
        return kr

    if isinstance(R, pd.DataFrame):
        # We need to apply per column
        results = []
        for col in R.columns:
            results.append(_calc(xR[col], R[col], method))
        return pd.Series(results, index=R.columns)
    else:
        return _calc(xR, R, method) # type: ignore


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
    from pyperfanalytics.risk import ulcer_index

    if scale is None:
        scale = _get_scale(R)

    ann_ret = return_annualized(R, scale=scale, geometric=geometric)
    ui = ulcer_index(R)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_val = Rf.mean()
    else:
        rf_val = Rf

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
    from pyperfanalytics.risk import pain_index

    if scale is None:
        scale = _get_scale(R)

    ann_ret = return_annualized(R, scale=scale, geometric=geometric)
    pi = pain_index(R)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_val = Rf.mean()
    else:
        rf_val = Rf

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

        # R's implementation starts from index 2 (1-based), which is index 1 (0-based)
        for i in range(1, len(s_vals)):
            if s_vals[i] < 0:
                if not in_drawdown:
                    start_idx = i
                    in_drawdown = True
            else:
                if in_drawdown:
                    # Corrected: no *0.01 scaling bug for decimal returns
                    segment = s_vals[start_idx:i]
                    dd = np.prod(1 + segment) - 1
                    drawdowns.append(dd)
                    in_drawdown = False

        if in_drawdown:
            segment = s_vals[start_idx:]
            dd = np.prod(1 + segment) - 1
            drawdowns.append(dd)

        return np.array(drawdowns)

    def _calc(s: pd.Series, rf_val: float) -> float:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return np.nan

        # Annualized return
        rp = return_annualized(s, scale=scale, geometric=True)

        # Burke drawdown events
        drawdowns = _get_burke_drawdowns(s)
        d = len(drawdowns)

        if d == 0:
            return np.nan

        # Paper-correct denominator: sqrt(sum(D²) / d) = sqrt(mean(D²)) = RMS of drawdowns
        # This matches Burke (1994) original definition.
        # Note: R uses sqrt(sum(D²)) without dividing by d, which deviates from the paper.
        denom = np.sqrt(np.sum(drawdowns**2) / d)
        if denom == 0:
            return np.nan

        ratio = (rp - rf_val) / denom
        if modified:
            ratio *= np.sqrt(n)
        return float(ratio)

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_mean = Rf.mean()
    else:
        rf_mean = Rf

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, rf_val=rf_mean)
    else:
        return _calc(R, rf_mean) # type: ignore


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

    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_mean = Rf.mean()
    else:
        rf_mean = Rf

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

            sr_a = sharpe_ratio(a, Rf=rf_mean, annualize=False, geometric=False)
            std_b = b.std(ddof=1)

            m2 = sr_a * std_b + rf_mean
            col_results.append(float(m2))
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(rb_cols) == 1 and len(ra_cols) == 1:
        return res_df.iloc[0, 0]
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
            sigma_d = downside_deviation(a, MAR=MAR) * np.sqrt(scale)
            sigma_dm = downside_deviation(b, MAR=MAR) * np.sqrt(scale)
            sr = sortino_ratio(a, MAR=MAR)

            m2s = rp + sr * (sigma_dm - sigma_d)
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

    m2 = m_squared(Ra, Rb, Rf=Rf, scale=scale)

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    # Calculate Rbp for each benchmark
    rbp = rb_df.apply(lambda x: return_annualized(x.dropna(), scale=scale))

    if isinstance(m2, float):
        m2_val = m2
        rbp_val = float(rbp.iloc[0])
        if method == "geometric":
            return (1 + m2_val) / (1 + rbp_val) - 1
        else:
            return m2_val - rbp_val

    # Complex case: align M2 (which is DataFrame or Series) with Rbp
    if isinstance(m2, pd.Series):
        if len(rb_df.columns) == 1:
            rbp_val = float(rbp.iloc[0])
            if method == "geometric":
                return (1 + m2) / (1 + rbp_val) - 1
            else:
                return m2 - rbp_val
        else:
            # m2 is series where index is assets, but rb had multiple? Wait, if len(ra)=1, index is rb.
            raise NotImplementedError("Complex alignments for M2 Excess not fully supported yet.")
        return float(np.nan) # Added to fix type checking return

    if isinstance(m2, pd.DataFrame):
        res = m2.copy()
        for rb_col in res.index:
            rbp_val = float(rbp[rb_col])
            if method == "geometric":
                res.loc[rb_col] = (1 + res.loc[rb_col]) / (1 + rbp_val) - 1
            else:
                res.loc[rb_col] = res.loc[rb_col] - rbp_val
        return res

    return float(np.nan)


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

    from pyperfanalytics.risk import capm_beta, fama_beta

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
    Downside Sharpe Ratio = mean(R - Rf) / (sqrt(2) * SemiSD(R))
    SemiSD is calculated wrt mean of returns (not Rf or MAR).
    r"""
    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_val = float(Rf.mean()) # type: ignore
    else:
        rf_val = float(Rf)

    def _calc(s: pd.Series, rf: float) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        mu_hat = s.mean()
        # semisd = sqrt(mean((returns - mu_hat)^2 * (returns <= mu_hat)))
        semisd = np.sqrt(np.mean(((s - mu_hat) ** 2) * (s <= mu_hat)))
        if semisd == 0:
            return np.nan
        return float((mu_hat - rf) / (semisd * np.sqrt(2)))

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, rf=rf_val)
    else:
        return _calc(R, rf_val)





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

            rpa = return_annualized(a, scale=scale, geometric=geometric)
            rba = return_annualized(b, scale=scale, geometric=geometric)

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
    Calculate D Ratio.
    Absolute sum of negative returns / Sum of positive returns (Inverse of Bernardo-Ledoit).
    r"""
    return 1.0 / bernardo_ledoit_ratio(R)


def rachev_ratio(
    R: pd.Series | pd.DataFrame, alpha: float = 0.1, beta: float = 0.1, rf: float = 0.0
) -> float | pd.Series:
    r"""
    Calculate Rachev Ratio.
    ETL(upper, beta) / ETL(lower, alpha).
    r"""

    def _calc(s: pd.Series, a: float, b: float) -> float:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return np.nan

        # Lower ETL (ES)
        # R code: quantile.lower <- quantile(data, alpha)
        # ES.lower <- -mean(data[data <= quantile.lower])
        q_lower = np.percentile(s, a * 100)
        es_lower = -s[s <= q_lower].mean()

        # Upper ETL
        # R code: n.upper <- floor((1-beta)*length(data))
        # quantile.upper <- sorted.returns[n.upper]
        # ES.upper <- mean(data[data >= quantile.upper])
        n_upper = int(np.floor((1 - b) * n))
        sorted_s = np.sort(s.values)
        q_upper = sorted_s[n_upper - 1]
        es_upper = s[s >= q_upper].mean()

        return es_upper / es_lower

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, a=alpha, b=beta)
    else:
        return _calc(R, alpha, beta)


def prospect_ratio(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""
    Calculate Prospect Ratio.
    (Sum(pos) + 2.25 * Sum(neg) - MAR) / (DownsideDeviation * n).
    r"""

    def _calc(s: pd.Series, mar: float) -> float:
        n_total = len(s)
        s = s.dropna()
        if len(s) == 0:
            return np.nan

        pos = s[s > 0].sum()
        neg = s[s < 0].sum()

        dd = downside_deviation(s, MAR=mar, method="full")
        if dd == 0:
            return np.nan

        # R code: (sum(r1)+2.25*sum(r2)-MAR)/(SigD*n)
        # where n is length(R) including NAs
        return (pos + 2.25 * neg - mar) / (dd * n_total)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR)
    else:
        return _calc(R, MAR)


def adjusted_sharpe_ratio(R: pd.Series | pd.DataFrame, Rf: float = 0.0, scale: int | None = None) -> float | pd.Series:
    r"""
    Calculate Adjusted Sharpe Ratio.
    Incorporates skewness and kurtosis penalty.
    r"""
    from pyperfanalytics.utils import kurtosis, skewness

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


def jensen_alpha(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Jensen's Alpha.

    Alpha = Rp - Rf - Beta * (Rpb - Rf)
    where Rp and Rpb are annualized returns.
    r"""
    from pyperfanalytics.risk import capm_beta

    if scale is None:
        scale = _get_scale(Ra)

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
            a = ra_df[ra_col]
            b = rb_df[rb_col]

            # Match R's strict NA handling
            if a.isna().any() or b.isna().any():
                col_results.append(np.nan)
                continue

            # Align
            merged = pd.concat([a, b], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            # Annualized geometric returns
            rp = (1 + a).prod() ** (scale / len(a)) - 1
            rpb = (1 + b).prod() ** (scale / len(b)) - 1

            beta = capm_beta(a, b, Rf=Rf)

            # R's CAPM.jensenAlpha formula (since v2.1.0): result = Rp - Rf - beta * (Rpb - Rf)
            # where Rp, Rpb, and Rf are ALL correctly annualized.
            if isinstance(Rf, (pd.Series, pd.DataFrame)):
                rf_s = Rf.loc[a.index].dropna()
                if len(rf_s) > 0:
                    rf_val = float((1 + rf_s).prod() ** (scale / len(rf_s)) - 1)
                else:
                    rf_val = 0.0
            else:
                rf_val = (1 + float(Rf)) ** scale - 1

            j_alpha = rp - rf_val - beta * (rpb - rf_val)
            col_results.append(j_alpha)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


def appraisal_ratio(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Appraisal Ratio.

    Appraisal ratio = Jensen's Alpha / Specific Risk
    r"""
    from pyperfanalytics.risk import specific_risk

    j_alpha = jensen_alpha(Ra, Rb, Rf=Rf, scale=scale)
    spec_risk = specific_risk(Ra, Rb, Rf=Rf, scale=scale)

    return j_alpha / spec_risk


def market_timing(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    method: str = "TM",
) -> pd.DataFrame:
    r"""
    Estimate Market Timing models (Treynor-Mazuy or Henriksson-Merton).

    Method:
        "TM" - Treynor-Mazuy model
        "HM" - Henriksson-Merton model
    r"""
    import statsmodels.api as sm

    # Standardize inputs
    if isinstance(Ra, pd.Series):
        ra_df = Ra.to_frame()
    else:
        ra_df = Ra

    if isinstance(Rb, pd.Series):
        rb_df = Rb.to_frame()
    else:
        rb_df = Rb

    xRa = return_excess(ra_df, Rf)
    xRb = return_excess(rb_df, Rf)

    ra_cols = xRa.columns
    rb_cols = xRb.columns

    results = []
    index_names = []

    for rb_col in rb_cols:
        for ra_col in ra_cols:
            # Align
            merged = pd.concat([xRa[ra_col], xRb[rb_col]], axis=1).dropna()
            if merged.empty:
                results.append([np.nan, np.nan, np.nan])
            else:
                y = merged.iloc[:, 0]
                x1 = merged.iloc[:, 1]

                if method == "TM":
                    # TM: Rp-Rf = alpha + beta(Rb-Rf) + gamma(Rb-Rf)^2
                    x2 = x1**2
                elif method == "HM":
                    # HM: Rp-Rf = alpha + beta(Rb-Rf) + gamma * max(0, Rf-Rb)
                    # R implementation uses xRb * (-xRb > 0), i.e., min(0, xRb)
                    x2 = x1.clip(upper=0)
                else:
                    raise ValueError("Method must be 'TM' or 'HM'")

                X = sm.add_constant(np.column_stack([x1, x2]))
                model = sm.OLS(y, X).fit()
                results.append(model.params.values)

            index_names.append(f"{ra_col} to {rb_col}")

    res_df = pd.DataFrame(results, index=index_names, columns=["Alpha", "Beta", "Gamma"])
    return res_df


def prob_sharpe_ratio(
    R: pd.Series | pd.DataFrame,
    refSR: float | pd.Series | pd.DataFrame,
    Rf: float | pd.Series = 0.0,
    ignore_skewness: bool = False,
    ignore_kurtosis: bool = True,
) -> float | pd.Series:
    r"""
    Calculate Probabilistic Sharpe Ratio (PSR).

    Probability that the observed Sharpe Ratio is higher than a reference SR,
    adjusting for the inflation effect of short return histories with non-normal
    skewness and kurtosis.

    Formula:

    .. math::

        PSR(\widehat{SR}^*) = \Phi\left(
            \frac{(\widehat{SR} - SR^*)\sqrt{T-1}}
                 {\sqrt{1 - \widehat{SR}\,\hat\gamma_3 + \frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}
        \right)

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    refSR : float, pd.Series, or pd.DataFrame
        Reference Sharpe Ratio to test against. When ``R`` is a DataFrame and
        ``refSR`` is a sequence, each column is tested against its own reference.
    Rf : float or pd.Series, optional
        Risk-free rate (periodic, non-annualized). Default 0.0.
    ignore_skewness : bool, optional
        If True, assumes zero skewness. Default False.
    ignore_kurtosis : bool, optional
        If True, assumes normal kurtosis (3). Default True.

    Returns
    -------
    float or pd.Series
        PSR value(s) in [0, 1].

    References
    ----------
    Marcos Lopez de Prado. *Advances in Financial Machine Learning*, 2018.
    r"""
    from scipy.stats import norm

    from pyperfanalytics.utils import kurtosis, skewness

    def _psr_single(s: pd.Series, rsr: float, rf: float | pd.Series) -> float:
        """Core PSR computation for a single return series."""
        s = s.dropna()
        n = len(s)
        if n <= 2:
            return np.nan
        # Align a Series Rf to the (already-clean) index of s
        rf_aligned: float | pd.Series = rf.loc[s.index] if isinstance(rf, pd.Series) else rf
        from typing import cast
        sr = cast(float, sharpe_ratio(s, Rf=rf_aligned, annualize=False, geometric=False))
        sk = skewness(s) if not ignore_skewness else 0.0
        kr = kurtosis(s, method="moment") if not ignore_kurtosis else 3.0
        numerator = (sr - rsr) * np.sqrt(n - 1)
        # Guard against negative radicand (pathological data)
        denom_sq = max(1e-10, 1.0 - sr * sk + (sr**2) * (kr - 1.0) / 4.0)
        return float(norm.cdf(numerator / np.sqrt(denom_sq)))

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
        from pyperfanalytics.drawdowns import max_drawdown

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

        # Demean the returns
        s_demean = s - s.mean()
        # Compute cumulative sum of demeaned returns
        z = s_demean.cumsum()

        # Rescaled Range
        m = (z.max() - z.min()) / s.std(ddof=1)
        if m <= 0:
            return np.nan
        return np.log(m) / np.log(n)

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

        def _aggregate(group):
            first_lag = lag_cum_ret.loc[group.index[0]]
            return group.sum() / first_lag

        res = wgt_contrib.groupby(pd.Grouper(freq=freq)).apply(_aggregate)

    # Add Portfolio Return column
    res["Portfolio Return"] = res.sum(axis=1)
    return res


def return_geltner(R: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    r"""
    Calculate Geltner liquidity-adjusted return series.
    Geltner.returns = (R(t) - R(t-1) * rho) / (1 - rho)
    where rho is the first-order autocorrelation of the returns.
    r"""

    def _calc(s: pd.Series) -> pd.Series:
        s_clean = s.dropna()
        if len(s_clean) < 2:
            return s

        # compute first order autocorrelation
        from statsmodels.tsa.stattools import acf

        rho = acf(s_clean, nlags=1, fft=False)[1]

        # calculate geltner series
        lag_s = s.shift(1)
        res = (s - lag_s * rho) / (1 - rho)

        # Keep original indices/NAs for unshiftable portions
        return res

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc)
    else:
        return _calc(R)


def return_clean(
    R: pd.Series | pd.DataFrame, method: str = "boudt", alpha: float = 0.01, trim: float = 0.001
) -> pd.Series | pd.DataFrame:
    r"""
    Clean extreme observations in a time series to provide robust risk estimates.
    Robustly clean a time series to reduce the magnitude of observations that exceed
    the 1-alpha risk threshold using Minimum Covariance Determinant (MCD).

    method: "none", "boudt", or "geltner".
    r"""
    if method == "none":
        return R.copy()
    elif method == "geltner":
        return return_geltner(R)
    elif method == "boudt":
        from scipy.stats import chi2

        try:
            from sklearn.covariance import MinCovDet
        except ImportError as e:
            raise ImportError(
                "return_clean(method='boudt') requires scikit-learn. "
                "Install it with: pip install 'pyperfanalytics[boudt]' or pip install scikit-learn"
            ) from e

        if isinstance(R, pd.Series):
            df = R.to_frame()
            is_series = True
        else:
            df = R
            is_series = False

        df_clean = df.dropna()
        n_obs, n_vars = df_clean.shape

        if n_obs < 2:
            return R.copy()

        try:
            mcd = MinCovDet(support_fraction=1 - alpha).fit(df_clean.values)
            mu = mcd.raw_location_
            sigma = mcd.raw_covariance_
            invSigma = np.linalg.inv(sigma)
        except Exception:
            import warnings

            warnings.warn("Covariance matrix is singular, returning original data.", stacklevel=2)
            return R.copy()

        # 1. Sort the data in function of their extremeness (Mahalanobis distance)
        diff = df_clean.values - mu
        d2 = np.sum((diff.dot(invSigma)) * diff, axis=1)

        # 2. Outlier detection
        # empirical 1-alpha quantile
        sorted_d2 = np.sort(d2)
        idx = int(np.floor((1 - alpha) * n_obs)) - 1  # 0-based index correction
        if idx < 0:
            idx = 0

        empirical_threshold = sorted_d2[idx]
        chi2_thresh = chi2.ppf(1 - trim, n_vars)

        # 2.2 Multivariate winsorization
        res = df.copy()
        threshold = max(empirical_threshold, chi2_thresh)
        needs_cleaning = (d2 > empirical_threshold) & (d2 > chi2_thresh)

        scale_factors = np.sqrt(threshold / d2[needs_cleaning])

        clean_values = df_clean.values.copy()
        clean_values[needs_cleaning, :] = clean_values[needs_cleaning, :] * scale_factors[:, None]

        res.update(pd.DataFrame(clean_values, index=df_clean.index, columns=df_clean.columns))

        if is_series:
            return res.iloc[:, 0]
        else:
            return res
    else:
        raise ValueError(f"Unknown method {method}")


def return_portfolio(
    R: pd.Series | pd.DataFrame,
    weights: pd.Series | pd.DataFrame | list | np.ndarray | None = None,
    geometric: bool = True,
    rebalance_on: str = "none",
) -> pd.Series:
    r"""
    Calculate weighted returns for a portfolio of assets.
    Supports geometric or arithmetic compounding with optional periodic rebalancing.
    r"""
    if isinstance(R, pd.Series):
        r_df = R.to_frame()
    else:
        r_df = R.copy()

    if r_df.isna().any().any():
        import warnings

        warnings.warn("NAs detected: filling NAs with zeros", stacklevel=2)
        r_df = r_df.fillna(0)

    n_obs, n_cols = r_df.shape
    r_idx = r_df.index

    if weights is None:
        w_arr = np.ones(n_cols) / n_cols
    else:
        w_arr = np.array(weights).flatten()
        if len(w_arr) != n_cols:
            raise ValueError(f"weights must have {n_cols} elements")

    ret_arr = r_df.values
    out_ret = np.zeros(n_obs)

    # Identify rebalance endpoints
    if rebalance_on == "none":
        endpoints = [0, n_obs]
    else:
        freq_map = {"years": "YE", "quarters": "QE", "months": "ME", "weeks": "W", "days": "D"}
        resamp_rule = freq_map.get(rebalance_on)
        if resamp_rule is None:
            raise ValueError(f"unsupported rebalance_on: {rebalance_on}")

        grp = r_df.groupby(pd.Grouper(freq=resamp_rule))

        endpoints: list[int] = []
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

    if geometric:
        end_value = 1.0
        bop_value = np.zeros(n_cols)
        eop_value = np.zeros(n_cols)

        for i in range(len(endpoints) - 1):
            start = endpoints[i]
            end = endpoints[i + 1]
            if start == end:
                continue

            for j in range(start, end):
                if j == start:
                    bop_value = end_value * w_arr
                else:
                    bop_value = eop_value.copy()

                eop_value = bop_value * (1 + ret_arr[j, :])
                eop_value_total = np.sum(eop_value)

                out_ret[j] = eop_value_total / end_value - 1
                end_value = eop_value_total

    else:
        bop_weights = np.zeros(n_cols)
        eop_weights = np.zeros(n_cols)

        for i in range(len(endpoints) - 1):
            start = endpoints[i]
            end = endpoints[i + 1]
            if start == end:
                continue

            for j in range(start, end):
                if j == start:
                    bop_weights = w_arr.copy()
                else:
                    bop_weights = eop_weights.copy()

                period_contrib = ret_arr[j, :] * bop_weights

                eop_weights = (period_contrib + bop_weights) / np.sum(period_contrib + bop_weights)
                out_ret[j] = np.sum(period_contrib)

    res = pd.Series(out_ret, index=r_idx, name="portfolio.returns")
    return res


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

    # Fast Path: 无缺失值时采用矩阵乘法广播 (速度提升数十倍)
    if not Ra_df.isna().any().any() and not Rb_df.isna().any().any():
        cum_a = (1.0 + Ra_df).cumprod()
        cum_b = (1.0 + Rb_df).cumprod()
        results = {}
        for col_b in cum_b.columns:
            temp = cum_a.div(cum_b[col_b], axis=0)
            for col_a in cum_a.columns:
                results[f"{col_a}/{col_b}"] = temp[col_a]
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
# Dynamic CAPM and State Space Kalman Filter Models
# ---------------------------------------------------------------------------


class TVPCAPM(sm.tsa.statespace.MLEModel):
    r"""
    Time-Varying Parameter CAPM State-Space Model.

    Observation Equation:
        y_t = alpha_t + beta_t * x_t + e_t,  e_t ~ N(0, sigma_obs^2)

    State Equations:
        alpha_t = alpha_{t-1} + n_{alpha, t},  n_t ~ N(0, sigma_alpha^2)
        beta_t = beta_{t-1} + n_{beta, t},      n_t ~ N(0, sigma_beta^2)
    """
    def __init__(self, endog, exog):
        # exog column 0 is constant 1.0 (for alpha), column 1 is market excess return (for beta)
        super().__init__(endog, k_states=2, initialization='diffuse')
        self.exog = exog
        self.ssm['design'] = exog.values.T[np.newaxis, :, :]
        self.ssm['transition'] = np.eye(2)
        self.ssm['selection'] = np.eye(2)

    @property
    def param_names(self):
        return ['var.obs', 'var.alpha', 'var.beta']

    @property
    def start_params(self):
        var_y = np.nanvar(self.endog)
        var_y = max(var_y, 1e-6)
        return np.array([var_y * 0.5, var_y * 0.01, var_y * 0.01])

    def transform_params(self, unconstrained):
        return np.exp(unconstrained) + 1e-10

    def untransform_params(self, constrained):
        return np.log(constrained - 1e-10)

    def update(self, params, transformed=True, includes_fixed=False, complex_step=False):
        params = super().update(
            params, transformed=transformed, includes_fixed=includes_fixed, complex_step=complex_step
        )
        self.ssm['obs_cov', 0, 0] = params[0]
        self.ssm['state_cov', 0, 0] = params[1]
        self.ssm['state_cov', 1, 1] = params[2]


def _fit_single_asset_kalman(col_a, col_b, y, x, kalman_method, **kwargs):
    """Worker function to fit a single asset-benchmark pair via Kalman Filter."""
    import statsmodels.api as sm
    aligned = pd.concat([y, x], axis=1).dropna()
    if len(aligned) < 3:
        idx = aligned.index
        return col_a, col_b, pd.DataFrame(
            {"alpha": np.nan, "beta": np.nan, "alpha_se": np.nan, "beta_se": np.nan},
            index=idx
        )

    exog = pd.DataFrame({"const": 1.0, "market": aligned.iloc[:, 1]})
    model = TVPCAPM(aligned.iloc[:, 0].values, exog)
    try:
        results = model.fit(disp=False, method='lbfgs', maxiter=200)
        if kalman_method == "smooth":
            states = results.smoothed_state
            states_cov = results.smoothed_state_cov
        else:
            states = results.filtered_state
            states_cov = results.filtered_state_cov

        alpha = states[0, :]
        beta = states[1, :]
        alpha_se = np.sqrt(states_cov[0, 0, :])
        beta_se = np.sqrt(states_cov[1, 1, :])
    except Exception:
        x_ols = sm.add_constant(aligned.iloc[:, 1])
        ols_res = sm.OLS(aligned.iloc[:, 0], x_ols).fit()
        alpha = np.full(len(aligned), ols_res.params.iloc[0])
        beta = np.full(len(aligned), ols_res.params.iloc[1])
        alpha_se = np.full(len(aligned), ols_res.bse.iloc[0])
        beta_se = np.full(len(aligned), ols_res.bse.iloc[1])

    df_res = pd.DataFrame(
        {"alpha": alpha, "beta": beta, "alpha_se": alpha_se, "beta_se": beta_se},
        index=aligned.index
    )
    return col_a, col_b, df_res


def capm_dynamic(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    Z: pd.Series | pd.DataFrame | None = None,
    lags: int = 1,
    method: str = "kalman",
    kalman_method: str = "smooth",
    demean: str = "column",
    align: str = "strict",
    n_jobs: int = -1,
    **kwargs
) -> pd.DataFrame | dict:
    r"""
    Calculate time-varying dynamic CAPM alpha and beta coefficients.

    Supports state-space Kalman Filter model (TVP-CAPM) and OLS conditional Ferson-Schadt CAPM.

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    Rf : float, pd.Series or pd.DataFrame, optional
        Risk-free rate. Default is 0.0.
    Z : pd.Series or pd.DataFrame, optional
        Macro/information variables for OLS conditioning. Required when method="ols".
    lags : int, optional
        Number of lags for Z. Default is 1.
    method : str, optional
        Estimation method: 'kalman' (State space TVP model) or 'ols' (Ferson-Schadt conditional CAPM).
    kalman_method : str, optional
        Kalman extraction method: 'smooth' (Smoothed states) or 'filter' (Filtered states).
    demean : str, optional
        De-meaning method for Z: 'column' (correct column-wise) or 'global' (R-aligned).
    align : str, optional
        Alignment method for OLS: 'strict' (correct lag timestamps) or 'position' (R-aligned).
    n_jobs : int, optional
        Number of parallel CPU processes for multi-asset Kalman fitting. Default is -1.
    """
    import statsmodels.api as sm

    if method not in ["kalman", "ols"]:
        raise ValueError("method must be 'kalman' or 'ols'")

    is_ra_series = isinstance(Ra, pd.Series)
    is_rb_series = isinstance(Rb, pd.Series)

    Ra_df = Ra.to_frame() if is_ra_series else Ra
    Rb_df = Rb.to_frame() if is_rb_series else Rb

    # Calculate excess returns
    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        xRa_raw = Ra_df.sub(Rf, axis=0)
        xRb_raw = Rb_df.sub(Rf, axis=0)
    else:
        xRa_raw = Ra_df - Rf
        xRb_raw = Rb_df - Rf

    if method == "ols":
        if Z is None:
            raise ValueError("Z must be provided when method='ols'")

        Z_df = Z.to_frame() if isinstance(Z, pd.Series) else Z
        Z_clean = Z_df.dropna()

        if demean == "global":
            global_mean = Z_clean.values.mean()
            z_demean = Z_clean - global_mean
        else:
            z_demean = Z_clean - Z_clean.mean(axis=0)

        # Create shifted (lagged) inform matrix
        lagged_cols = []
        col_names = []
        for lag in range(1, lags + 1):
            for col in z_demean.columns:
                lagged_cols.append(z_demean[col].shift(lag))
                col_names.append(f"{col} alpha at t - {lag}")

        inform = pd.concat(lagged_cols, axis=1)
        inform.columns = col_names

        results = []
        row_names = []

        alpha_names = col_names
        beta_names = [name.replace("alpha", "beta") for name in alpha_names]
        header = ["Average alpha"] + alpha_names + ["Average beta"] + beta_names

        for col_b in Rb_df.columns:
            for col_a in Ra_df.columns:
                row_names.append(f"{col_a} to {col_b}")

                # Slicing & Aligning
                if align == "position":
                    z_matrix = inform.iloc[lags:]
                    n_rows = len(z_matrix)

                    xRa_cut = xRa_raw[col_a].iloc[:-1]
                    xRb_cut = xRb_raw[col_b].iloc[:-1]

                    y_vec = xRa_cut.iloc[:n_rows].values.ravel()
                    xRb_vec = xRb_cut.iloc[:n_rows].values

                    part1 = z_matrix.values
                    part2 = xRb_vec.reshape(-1, 1)
                    part3 = part1 * part2

                    X = np.hstack([part1, part2, part3])
                    X_reg = sm.add_constant(X)
                else:
                    aligned_data = pd.concat([xRa_raw[col_a], xRb_raw[col_b], inform], axis=1).dropna()
                    if aligned_data.empty:
                        results.append(np.full(len(header), np.nan))
                        continue

                    y_vec = aligned_data.iloc[:, 0].values
                    xRb_vec = aligned_data.iloc[:, 1].values.reshape(-1, 1)
                    part1 = aligned_data.iloc[:, 2:].values
                    part3 = part1 * xRb_vec

                    X = np.hstack([part1, xRb_vec, part3])
                    X_reg = sm.add_constant(X)

                model = sm.OLS(y_vec, X_reg, missing='drop')
                res = model.fit()
                results.append(res.params)

        res_df = pd.DataFrame(results, index=row_names, columns=header)
        return res_df

    else:  # method == "kalman"
        import concurrent.futures

        tasks = []
        for col_b in Rb_df.columns:
            for col_a in Ra_df.columns:
                tasks.append((col_a, col_b, xRa_raw[col_a], xRb_raw[col_b]))

        results_map = {}

        if len(tasks) > 1 and n_jobs != 1:
            workers = None if n_jobs == -1 else n_jobs
            import os
            orig_omp = os.environ.get("OMP_NUM_THREADS")
            orig_mkl = os.environ.get("MKL_NUM_THREADS")
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            try:
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            _fit_single_asset_kalman,
                            col_a, col_b, y, x, kalman_method, **kwargs
                        )
                        for col_a, col_b, y, x in tasks
                    ]
                    for fut in concurrent.futures.as_completed(futures):
                        col_a, col_b, df_res = fut.result()
                        if col_b not in results_map:
                            results_map[col_b] = {}
                        results_map[col_b][col_a] = df_res
            finally:
                if orig_omp is not None:
                    os.environ["OMP_NUM_THREADS"] = orig_omp
                else:
                    os.environ.pop("OMP_NUM_THREADS", None)
                if orig_mkl is not None:
                    os.environ["MKL_NUM_THREADS"] = orig_mkl
                else:
                    os.environ.pop("MKL_NUM_THREADS", None)
        else:
            for col_a, col_b, y, x in tasks:
                _, _, df_res = _fit_single_asset_kalman(col_a, col_b, y, x, kalman_method, **kwargs)
                if col_b not in results_map:
                    results_map[col_b] = {}
                results_map[col_b][col_a] = df_res

        if is_ra_series and is_rb_series:
            return results_map[Rb_df.columns[0]][Ra_df.columns[0]]

        if is_rb_series:
            return results_map[Rb_df.columns[0]]

        return results_map


# ---------------------------------------------------------------------------
# CAPM and SFM Auxiliary Metrics
# ---------------------------------------------------------------------------


def capm_cml_slope(
    Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0.0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate the slope of the Capital Market Line (CML).
    The slope of the CML is the Sharpe Ratio of the benchmark portfolio.
    """
    return sharpe_ratio(Rb, Rf=Rf, FUN="StdDev")


sfm_cml_slope = capm_cml_slope


def capm_cml(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Capital Market Line (CML) expected return.

    Formula:
    CML_a = Rf + CML_Slope * std_dev(Ra)
    """
    # Fetch periodic Sharpe Ratio slope of Rb
    slope = capm_cml_slope(Rb, Rf=Rf)

    # Standardize Rf to its periodic mean
    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        rf_mean = Rf.mean()
    else:
        rf_mean = Rf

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
            # Align Ra and Rb
            merged = pd.concat([ra_df[ra_col], rb_df[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a_std = merged.iloc[:, 0].std(ddof=1)

            # Retrieve slope for this specific Rb column
            if isinstance(slope, pd.DataFrame):
                sl = slope.loc[rb_col, ra_col] if ra_col in slope.columns else slope.iloc[0, 0]
            elif isinstance(slope, pd.Series):
                sl = slope[rb_col] if rb_col in slope.index else slope.iloc[0]
            else:
                sl = slope

            # Retain periodic terms consistently
            # CML = mean(Rf) + CML_Slope * std_dev(Ra)
            cml_val = rf_mean + sl * a_std
            col_results.append(cml_val)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


sfm_cml = capm_cml


def capm_risk_premium(
    Ra: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0.0
) -> float | pd.Series:
    r"""
    Calculate the Risk Premium of an asset (mean excess return).
    """
    xRa = return_excess(Ra, Rf)
    if isinstance(xRa, pd.DataFrame):
        return xRa.mean()
    else:
        return xRa.mean()


sfm_risk_premium = capm_risk_premium


def capm_sml_slope(
    Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0.0
) -> float | pd.Series:
    r"""
    Calculate the slope of the Security Market Line (SML).
    """
    rp = capm_risk_premium(Rb, Rf)
    return 1.0 / rp


sfm_sml_slope = capm_sml_slope


def capm_epsilon(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate consistent annualized Regression Epsilon.

    Formula:
    epsilon = Rp_ann - ( Rf_ann + alpha_ann + beta * (Rpb_ann - Rf_ann) )
    """
    from pyperfanalytics.risk import capm_beta

    if scale is None:
        scale = _get_scale(Ra)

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
            a = ra_df[ra_col]
            b = rb_df[rb_col]

            # Match R's strict NA handling
            if a.isna().any() or b.isna().any():
                col_results.append(np.nan)
                continue

            # Align
            merged = pd.concat([a, b], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            # Annualized returns
            rp = (1 + a).prod() ** (scale / len(a)) - 1
            rpb = (1 + b).prod() ** (scale / len(b)) - 1

            # Alpha and Beta (periodic)
            beta = capm_beta(a, b, Rf=Rf)
            alpha_periodic = capm_alpha(a, b, Rf=Rf)

            # Annualize Rf and alpha
            if isinstance(Rf, (pd.Series, pd.DataFrame)):
                rf_s = Rf.loc[a.index].dropna()
                if len(rf_s) > 0:
                    rf_val_periodic = rf_s.mean()
                else:
                    rf_val_periodic = 0.0
            else:
                rf_val_periodic = float(Rf)

            rf_ann = (1 + rf_val_periodic) ** scale - 1
            alpha_ann = (1 + alpha_periodic) ** scale - 1

            epsilon = rp - (rf_ann + alpha_ann + beta * (rpb - rf_ann))
            col_results.append(epsilon)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


sfm_epsilon = capm_epsilon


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

