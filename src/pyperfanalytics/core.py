"""
pyperfanalytics.core
====================

Foundational return and risk statistics with zero intra-package dependencies
(beyond :mod:`pyperfanalytics.utils`).

All symbols are re-exported from :mod:`pyperfanalytics.returns` for backward
compatibility, so existing code using::

    from pyperfanalytics.returns import return_annualized

continues to work without any changes.

Functions
---------
return_calculate, return_excess, return_annualized, return_cumulative,
std_dev_annualized, downside_deviation, downside_potential, semi_deviation,
semi_variance, gain_deviation, loss_deviation, mean_absolute_deviation,
upside_potential, upside_risk, downside_frequency, volatility_skewness
"""

import warnings
from typing import overload

import numpy as np
import pandas as pd

from pyperfanalytics.utils import _get_scale

# ---------------------------------------------------------------------------
# Price → Returns
# ---------------------------------------------------------------------------


@overload
def return_calculate(prices: pd.Series, method: str = "discrete") -> pd.Series: ...


@overload
def return_calculate(prices: pd.DataFrame, method: str = "discrete") -> pd.DataFrame: ...


@overload
def return_calculate(prices: pd.Series | pd.DataFrame, method: str = "discrete") -> pd.Series | pd.DataFrame: ...


def return_calculate(prices: pd.Series | pd.DataFrame, method: str = "discrete") -> pd.Series | pd.DataFrame:
    r"""
    Calculate returns from a price stream.

    Determines the period-over-period returns based on a pricing series, supporting
    both discrete (simple) and continuous (log) methods.

    Formula:

    - discrete: :math:`R_t = \frac{P_t}{P_{t-1}} - 1`
    - continuous: :math:`r_t = \ln(P_t) - \ln(P_{t-1})`
    - difference: :math:`D_t = P_t - P_{t-1}`

    Parameters
    ----------
    prices : pd.Series or pd.DataFrame
        Price levels of assets.
    method : str, optional
        Type of return calculation: ``"discrete"`` (default), ``"log"``, or
        ``"diff"``.

    Returns
    -------
    pd.Series or pd.DataFrame
        Returns series.
    r"""
    if method in ["discrete", "simple", "arithmetic"]:
        return prices.pct_change(fill_method=None)
    elif method in ["log", "compound", "continuous"]:
        return np.log(prices.astype(float)).diff()  # type: ignore
    elif method in ["diff", "difference"]:
        return prices.diff()
    else:
        raise ValueError(f"Unknown method: {method!r}")


# ---------------------------------------------------------------------------
# Excess returns (Rf subtraction)
# ---------------------------------------------------------------------------


@overload
def return_excess(
    R: pd.Series,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
) -> pd.Series: ...


@overload
def return_excess(
    R: pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
) -> pd.DataFrame: ...


@overload
def return_excess(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
) -> pd.Series | pd.DataFrame: ...


def return_excess(
    R: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
) -> pd.Series | pd.DataFrame:
    r"""
    Calculate excess returns by subtracting the risk-free rate.

    When *Rf* is a :class:`~pandas.Series` or :class:`~pandas.DataFrame` it is
    forward-filled and aligned to *R*'s index before subtraction.  Both
    single- and multi-column *Rf* inputs are handled safely even when *Rf*
    spans a wider date range than *R*.
    r"""
    if isinstance(Rf, (pd.Series, pd.DataFrame)):
        # Merge to get a common index; Rf dates outside R are ignored after alignment.
        combined = pd.concat([R, Rf], axis=1, sort=False)
        rf_cols = Rf.columns if isinstance(Rf, pd.DataFrame) else [Rf.name]
        # Forward-fill Rf gaps (matches R's na.locf behaviour)
        combined[rf_cols] = combined[rf_cols].ffill()

        if len(rf_cols) == 1:
            # Single Rf column: pandas aligns by index automatically
            res = R.sub(combined[rf_cols[0]], axis=0)
        else:
            # Multiple Rf columns: align to R's index BEFORE converting to
            # a plain NumPy array so row counts always match, even when Rf
            # extends beyond R's date range.
            rf_aligned = combined.loc[R.index, rf_cols]
            if isinstance(R, pd.DataFrame):
                res = R.sub(rf_aligned.values, axis=0)
            else:
                res = R - rf_aligned.iloc[:, 0]

        # Return only rows present in the original R
        return res.loc[R.index] if isinstance(R, pd.DataFrame) else res[R.index]

    return R - Rf


# ---------------------------------------------------------------------------
# Annualisation
# ---------------------------------------------------------------------------


@overload
def return_annualized(R: pd.Series, scale: int | None = None, geometric: bool = True) -> float: ...


@overload
def return_annualized(R: pd.DataFrame, scale: int | None = None, geometric: bool = True) -> pd.Series: ...


def return_annualized(
    R: pd.Series | pd.DataFrame,
    scale: int | None = None,
    geometric: bool = True,
) -> float | pd.Series:
    r"""
    Calculate annualized return.

    Aggregates period returns into an annualized equivalent, assuming continuous
    compounding (geometric) or simple arithmetic averaging.

    Formula (Geometric):

    .. math::

        R_{ann} = \left[ \prod_{i=1}^n (1+R_i) \right]^{\frac{scale}{n}} - 1

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    scale : int, optional
        Number of periods in a year.  Inferred from the index frequency when
        not supplied.
    geometric : bool, optional
        Whether to compound returns geometrically.  Default is ``True``.

    Returns
    -------
    float or pd.Series
        Annualized return.
    r"""
    if scale is None:
        scale = _get_scale(R)

    def _calc(s: pd.Series, sc: int, geom: bool) -> float:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return np.nan
        if geom:
            return (1 + s).prod() ** (float(sc) / n) - 1
        else:
            return s.mean() * sc

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, sc=scale, geom=geometric)
    else:
        return _calc(R, scale, geometric)


def return_cumulative(R: pd.Series | pd.DataFrame, geometric: bool = True) -> float | pd.Series:
    r"""
    Calculate the total cumulative return.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    geometric : bool, optional
        Use geometric compounding.  Default is ``True``.

    Returns
    -------
    float or pd.Series
        Cumulative return.
    r"""
    def _calc(s: pd.Series, geom: bool) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        if geom:
            return (1 + s).prod() - 1
        else:
            return s.sum()

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, geom=geometric)
    else:
        return _calc(R, geometric)


# ---------------------------------------------------------------------------
# Standard deviation
# ---------------------------------------------------------------------------


def std_dev_annualized(
    R: pd.Series | pd.DataFrame,
    scale: int | None = None,
    sample_method: str = "unbiased",
) -> float | pd.Series:
    r"""
    Calculate annualized standard deviation.

    Uses a sample standard deviation (``ddof=1``) to match R's ``sd()``
    default (with ``sample_method="unbiased"``), then multiplies by :math:`\sqrt{scale}`.
    If ``sample_method="ML"``, maximum likelihood standard deviation (``ddof=0``) is used.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    scale : int, optional
        Periods per year.
    sample_method : str, optional
        Standard deviation estimation method: ``"unbiased"`` (default, ddof=1) or ``"ML"`` (ddof=0).

    Returns
    -------
    float or pd.Series
        Annualized standard deviation.
    """
    if scale is None:
        scale = _get_scale(R)
    ddof = 0 if sample_method == "ML" else 1
    if isinstance(R, pd.DataFrame):
        return R.std(ddof=ddof) * np.sqrt(scale)
    else:
        return R.dropna().std(ddof=ddof) * np.sqrt(scale)


# Aliases
sd_multiperiod = std_dev_annualized
sd_annualized = std_dev_annualized



# ---------------------------------------------------------------------------
# Downside / Upside statistics
# ---------------------------------------------------------------------------


@overload
def downside_deviation(
    R: pd.Series, MAR: float | pd.Series = 0.0, method: str = "full", potential: bool = False
) -> float: ...


@overload
def downside_deviation(
    R: pd.DataFrame, MAR: float | pd.Series = 0.0, method: str = "full", potential: bool = False
) -> pd.Series: ...


def downside_deviation(
    R: pd.Series | pd.DataFrame,
    MAR: float | pd.Series = 0.0,
    method: str = "full",
    potential: bool = False,
) -> float | pd.Series:
    r"""
    Calculate downside deviation (or downside potential).

    Downside deviation measures the volatility of returns below a minimum
    acceptable return (*MAR*).  Unlike standard deviation, it only penalises
    losses.

    Formula:

    .. math::

        \delta_{MAR} = \sqrt{\frac{1}{n} \sum_{t=1}^n \min(R_t - MAR,\, 0)^2}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    MAR : float, optional
        Minimum acceptable return.  Default is 0.0.
    method : str, optional
        ``"full"`` divides by total *n*; ``"subset"`` divides only by the
        number of downside periods.
    potential : bool, optional
        If ``True``, returns the first lower partial moment (downside
        potential) instead of the square-root.

    Returns
    -------
    float or pd.Series
        Downside deviation (or potential).
    r"""
    def _calc(s: pd.Series, mar: float | pd.Series, meth: str, pot: bool) -> float:
        if isinstance(mar, pd.Series):
            aligned = pd.concat([s, mar], axis=1).dropna()
            if aligned.empty:
                return 0.0
            s_a, m_a = aligned.iloc[:, 0], aligned.iloc[:, 1]
            mask = s_a < m_a
            n = len(s_a) if meth == "full" else int(mask.sum())
            if n == 0:
                return 0.0
            diff = m_a[mask] - s_a[mask]
            return float(diff.sum() / n) if pot else float(np.sqrt((diff**2).sum() / n))
        s = s.dropna()
        under = s[s < mar]
        n = len(s) if meth == "full" else len(under)
        if n == 0:
            return 0.0
        diff = mar - under
        return diff.sum() / n if pot else np.sqrt((diff**2).sum() / n)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR, meth=method, pot=potential)
    else:
        return _calc(R, MAR, method, potential)


@overload
def downside_potential(R: pd.Series, MAR: float = 0.0) -> float: ...


@overload
def downside_potential(R: pd.DataFrame, MAR: float = 0.0) -> pd.Series: ...


def downside_potential(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""
    Calculate downside potential (first lower partial moment).

    Equivalent to calling :func:`downside_deviation` with ``potential=True``.
    r"""
    return downside_deviation(R, MAR=MAR, method="full", potential=True)


@overload
def upside_risk(R: pd.Series, MAR: float = 0.0, method: str = "full", stat: str = "risk") -> float: ...


@overload
def upside_risk(R: pd.DataFrame, MAR: float = 0.0, method: str = "full", stat: str = "risk") -> pd.Series: ...


def upside_risk(
    R: pd.Series | pd.DataFrame,
    MAR: float = 0.0,
    method: str = "full",
    stat: str = "risk",
) -> float | pd.Series:
    r"""
    Calculate upside risk, variance, or potential.

    Depending on *stat*, measures the variability or sum of returns above a
    specified Minimum Acceptable Return (*MAR*).

    Formula (Variance):

    .. math::

        UV = \frac{1}{n} \sum_{R > MAR} (R - MAR)^2

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    MAR : float, optional
        Minimum Acceptable Return.  Default is 0.0.
    method : str, optional
        ``"full"`` or ``"subset"``.  Default is ``"full"``.
    stat : str, optional
        ``"risk"`` (square-root), ``"variance"``, or ``"potential"`` (sum).
        Default is ``"risk"``.

    Returns
    -------
    float or pd.Series
        Upside risk, variance, or potential.
    r"""
    def _calc(s: pd.Series, mar: float, meth: str, st: str) -> float:
        s = s.dropna()
        above = s[s > mar]
        n = len(s) if meth == "full" else len(above)
        if n == 0:
            return 0.0
        diff = above - mar
        if st == "risk":
            return np.sqrt((diff**2).sum() / n)
        elif st == "variance":
            return (diff**2).sum() / n
        elif st == "potential":
            return diff.sum() / n
        else:
            raise ValueError(f"Unknown stat: {st!r}")

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR, meth=method, st=stat)
    else:
        return _calc(R, MAR, method, stat)


@overload
def upside_potential(R: pd.Series, MAR: float = 0.0) -> float: ...


@overload
def upside_potential(R: pd.DataFrame, MAR: float = 0.0) -> pd.Series: ...


def upside_potential(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""Return the upside potential (first upper partial moment above *MAR*)."""
    return upside_risk(R, MAR=MAR, method="full", stat="potential")


# ---------------------------------------------------------------------------
# Semi-deviation family
# ---------------------------------------------------------------------------


def semi_deviation(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate semi-deviation.

    Semi-deviation is the downside deviation where *MAR* equals the mean
    return.  It corresponds to the square root of the second lower partial
    moment evaluated at the mean.
    r"""
    if isinstance(R, pd.DataFrame):
        return R.apply(lambda x: downside_deviation(x, MAR=x.mean(), method="full"))
    else:
        return downside_deviation(R, MAR=R.mean(), method="full")


def semi_variance(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate semi-variance (MAR = mean, method = subset).
    r"""
    if isinstance(R, pd.DataFrame):
        return R.apply(lambda x: downside_deviation(x, MAR=x.mean(), method="subset") ** 2)
    else:
        return downside_deviation(R, MAR=R.mean(), method="subset") ** 2


# ---------------------------------------------------------------------------
# Gain / loss deviation, MAD, frequency
# ---------------------------------------------------------------------------


def gain_deviation(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""Standard deviation of positive-return periods (sample, ``ddof=1``)."""

    def _calc(s: pd.Series) -> float:
        subset = s.dropna()
        subset = subset[subset > 0]
        if len(subset) < 2:
            return np.nan
        return subset.std(ddof=1)

    return R.apply(_calc) if isinstance(R, pd.DataFrame) else _calc(R)


def loss_deviation(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""Standard deviation of negative-return periods (sample, ``ddof=1``)."""

    def _calc(s: pd.Series) -> float:
        subset = s.dropna()
        subset = subset[subset < 0]
        if len(subset) < 2:
            return np.nan
        return subset.std(ddof=1)

    return R.apply(_calc) if isinstance(R, pd.DataFrame) else _calc(R)


def mean_absolute_deviation(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate Mean Absolute Deviation (MAD).

    .. math::

        MAD = \frac{1}{n} \sum_{t=1}^n |R_t - \bar{R}|

    Matches R's ``MeanAbsoluteDeviation``.
    r"""
    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        return (s - s.mean()).abs().mean()

    return R.apply(_calc) if isinstance(R, pd.DataFrame) else _calc(R)


def downside_frequency(R: pd.Series | pd.DataFrame, MAR: float = 0.0) -> float | pd.Series:
    r"""
    Calculate the frequency of returns falling below *MAR*.

    .. math::

        f_{down} = \frac{\#\{R_t < MAR\}}{n}
    r"""
    def _calc(s: pd.Series, mar: float) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        return (s < mar).sum() / len(s)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR)
    else:
        return _calc(R, MAR)


# ---------------------------------------------------------------------------
# Volatility skewness
# ---------------------------------------------------------------------------


def volatility_skewness(
    R: pd.Series | pd.DataFrame,
    MAR: float = 0.0,
    stat: str = "volatility",
) -> float | pd.Series:
    r"""
    Calculate Volatility Skewness.

    The ratio of upside risk to downside deviation, optionally using variance
    or potential variants.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    MAR : float, optional
        Minimum Acceptable Return.  Default is 0.0.
    stat : str, optional
        ``"volatility"`` (risk/risk), ``"variance"`` (var/var), or
        ``"potential"`` (potential/potential).  Default is ``"volatility"``.

    Returns
    -------
    float or pd.Series
        Volatility skewness ratio.
    r"""
    def _calc(s: pd.Series, mar: float, st: str) -> float:
        s = s.dropna()
        if st == "volatility":
            up = upside_risk(s, MAR=mar, method="full", stat="variance")
            dn = downside_deviation(s, MAR=mar, method="full") ** 2
        elif st == "variability":
            up = upside_risk(s, MAR=mar, method="full", stat="risk")
            dn = downside_deviation(s, MAR=mar, method="full")
        elif st == "potential":
            up = upside_risk(s, MAR=mar, method="full", stat="potential")
            dn = downside_deviation(s, MAR=mar, method="full", potential=True)
        else:
            raise ValueError(f"Unknown stat: {st!r}")
        return float(up / dn) if dn != 0 else np.nan

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR, st=stat)
    else:
        return _calc(R, MAR, stat)


def upside_frequency(
    R: pd.Series | pd.DataFrame,
    MAR: float | pd.Series | np.ndarray = 0.0,
) -> float | pd.Series:
    r"""
    Calculate the frequency of returns falling above *MAR*.

    .. math::

        f_{up} = \frac{\#\{R_t > MAR\}}{n}
    """
    def _calc(s: pd.Series, mar: float | pd.Series | np.ndarray) -> float:
        if isinstance(mar, pd.Series):
            aligned = pd.concat([s, mar], axis=1).dropna()
            if len(aligned) == 0:
                return np.nan
            return (aligned.iloc[:, 0] > aligned.iloc[:, 1]).sum() / len(aligned)
        elif isinstance(mar, (np.ndarray, list)):
            s_clean = s.dropna()
            if len(s_clean) == 0:
                return np.nan
            if len(mar) == len(s):
                mar_s = pd.Series(mar, index=s.index)
                return _calc(s_clean, mar_s)
            else:
                mar_mean = float(np.mean(mar))
                return (s_clean > mar_mean).sum() / len(s_clean)
        else:
            s_clean = s.dropna()
            if len(s_clean) == 0:
                return np.nan
            return (s_clean > mar).sum() / len(s_clean)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, mar=MAR)
    else:
        return _calc(R, MAR)


@overload
def level_calculate(
    R: pd.Series,
    seed_value: float | None = None,
    initial: bool = True,
    method: str = "discrete",
) -> pd.Series: ...


@overload
def level_calculate(
    R: pd.DataFrame,
    seed_value: float | None = None,
    initial: bool = True,
    method: str = "discrete",
) -> pd.DataFrame: ...


@overload
def level_calculate(
    R: pd.Series | pd.DataFrame,
    seed_value: float | None = None,
    initial: bool = True,
    method: str = "discrete",
) -> pd.Series | pd.DataFrame: ...


def level_calculate(
    R: pd.Series | pd.DataFrame,
    seed_value: float | None = None,
    initial: bool = True,
    method: str = "discrete",
) -> pd.Series | pd.DataFrame:
    r"""
    Calculate asset level or cumulative wealth index from return series.
    """
    if method not in ["discrete", "log", "difference"]:
        raise ValueError("method must be one of 'discrete', 'log', 'difference'")

    if seed_value is None:
        seed_value = 0.0 if method == "difference" else 1.0

    def _preprocess(df_or_series):
        data = df_or_series.copy()
        has_nan_first_row = data.iloc[0].isna().any() if isinstance(data, pd.DataFrame) else pd.isna(data.iloc[0])

        if not has_nan_first_row:
            idx = data.index
            offset = idx.freq if isinstance(idx, pd.DatetimeIndex) else None

            if offset is not None:
                prev_date = idx[0] - offset
            elif (
                isinstance(idx, pd.DatetimeIndex)
                and len(idx) >= 2
                and 28 <= (idx[1] - idx[0]).days <= 31
                and idx.is_month_end.all()
            ):
                prev_date = idx[0] - pd.offsets.MonthEnd(1)
            elif len(idx) >= 2:
                prev_date = idx[0] - (idx[1] - idx[0])
            else:
                prev_date = idx[0] - pd.Timedelta(days=1)

            if isinstance(data, pd.DataFrame):
                new_row = pd.DataFrame(0.0, index=[prev_date], columns=data.columns)
                data = pd.concat([new_row, data])
            else:
                new_row = pd.Series(0.0, index=[prev_date])
                data = pd.concat([new_row, data])

        return data.fillna(0.0)

    clean_R = _preprocess(R)

    if initial:
        if method == "discrete":
            accum = (1.0 + clean_R).cumprod()
            return accum * seed_value
        elif method == "log":
            accum = np.exp(clean_R.cumsum())
            return accum * seed_value
        else:  # difference
            accum = clean_R.cumsum()
            return accum + seed_value
    else:
        if method == "discrete":
            accum = (1.0 + clean_R).cumprod()
            return seed_value * accum.div(accum.iloc[-1], axis=1 if isinstance(accum, pd.DataFrame) else None)
        elif method == "log":
            accum = clean_R.cumsum()
            diff = accum.sub(accum.iloc[-1], axis=1 if isinstance(accum, pd.DataFrame) else None)
            return seed_value * np.exp(diff)
        else:  # difference
            accum = clean_R.cumsum()
            diff = accum.sub(accum.iloc[-1], axis=1 if isinstance(accum, pd.DataFrame) else None)
            return seed_value + diff


# ---------------------------------------------------------------------------
# Return cleaning primitives (Geltner unsmoothing & Boudt MCD winsorization)
# ---------------------------------------------------------------------------


@overload
def return_geltner(R: pd.Series) -> pd.Series: ...


@overload
def return_geltner(R: pd.DataFrame) -> pd.DataFrame: ...


@overload
def return_geltner(R: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame: ...


def return_geltner(R: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    r"""
    Calculate Geltner liquidity-adjusted return series.

    Formula: ``Geltner.returns = (R(t) - R(t-1) * rho) / (1 - rho)``,
    where ``rho`` is the first-order autocorrelation of the returns.
    """

    def _calc(s: pd.Series) -> pd.Series:
        s_clean = s.dropna()
        if len(s_clean) < 2:
            return s

        from statsmodels.tsa.stattools import acf

        rho = acf(s_clean, nlags=1, fft=False)[1]
        cleaned = (s_clean - s_clean.shift(1) * rho) / (1 - rho)
        return cleaned.reindex(s.index)

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc)
    return _calc(R)


@overload
def return_clean(R: pd.Series, method: str = "boudt", alpha: float = 0.01, trim: float = 0.001) -> pd.Series: ...


@overload
def return_clean(
    R: pd.DataFrame, method: str = "boudt", alpha: float = 0.01, trim: float = 0.001
) -> pd.DataFrame: ...


@overload
def return_clean(
    R: pd.Series | pd.DataFrame, method: str = "boudt", alpha: float = 0.01, trim: float = 0.001
) -> pd.Series | pd.DataFrame: ...


def return_clean(
    R: pd.Series | pd.DataFrame, method: str = "boudt", alpha: float = 0.01, trim: float = 0.001
) -> pd.Series | pd.DataFrame:
    r"""
    Clean extreme observations in a time series to provide robust risk estimates.

    Supports ``"none"``, ``"boudt"`` (Minimum Covariance Determinant winsorization),
    and ``"geltner"`` (first-order autocorrelation unsmoothing).
    """
    if method == "none":
        return R.copy()
    if method == "geltner":
        return return_geltner(R)
    if method == "boudt":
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
            warnings.warn("Covariance matrix is singular, returning original data.", stacklevel=2)
            return R.copy()

        diff = df_clean.values - mu
        d2 = np.sum((diff.dot(invSigma)) * diff, axis=1)

        sorted_d2 = np.sort(d2)
        idx = max(0, int(np.floor((1 - alpha) * n_obs)) - 1)
        empirical_threshold = sorted_d2[idx]
        chi2_thresh = chi2.ppf(1 - trim, n_vars)

        res = df.copy()
        threshold = max(empirical_threshold, chi2_thresh)
        needs_cleaning = (d2 > empirical_threshold) & (d2 > chi2_thresh)

        scale_factors = np.sqrt(threshold / d2[needs_cleaning])
        clean_values = df_clean.values.copy()
        clean_values[needs_cleaning, :] = clean_values[needs_cleaning, :] * scale_factors[:, None]

        res.update(pd.DataFrame(clean_values, index=df_clean.index, columns=df_clean.columns))
        return res.iloc[:, 0] if is_series else res

    raise ValueError(f"Unknown method {method}")

