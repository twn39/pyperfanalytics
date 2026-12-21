import warnings
from typing import Any

import numpy as np
import pandas as pd

# Backward-compatibility re-exports from capm and comoments
from pyperfanalytics.capm import (  # noqa: F401
    capm_beta,
    capm_beta_bear,
    capm_beta_bull,
    fama_beta,
    specific_risk,
    systematic_risk,
    timing_ratio,
    total_risk,
)
from pyperfanalytics.comoments import (  # noqa: F401
    _calc_M3_CC,
    _calc_M3_CCoefficients,
    _calc_M4_1f,
    _calc_M4_CC,
    _calc_M4_CCoefficients,
    _calc_M4_T12,
    _m3_mat_to_vec,
    _m3_struct_1f,
    _m3_struct_Indep,
    _m3_struct_Simaan,
    _m3_vec_to_mat,
    _m4_mat_to_vec,
    _m4_vec_to_mat,
    m2_shrink,
    m2_struct,
    m3_shrink,
    m3_struct,
    m4_shrink,
    m4_struct,
    solve_qp,
)
from pyperfanalytics.core import return_annualized, return_clean, return_excess
from pyperfanalytics.utils import (
    _get_scale,
    centered_moment,
    co_kurtosis_matrix,
    co_skewness_matrix,
    kurtosis,
    skewness,
)


def _verify_portfolio_args(R, weights, portfolio_method):
    if portfolio_method not in ["single", "component", "marginal"]:
        raise ValueError("portfolio_method must be one of 'single', 'component', 'marginal'")
    if weights is not None:
        w = np.array(weights, dtype=float)
        if isinstance(R, pd.DataFrame):
            if len(w) != R.shape[1]:
                raise ValueError("Length of weights must match the number of columns in R.")
        return w
    if portfolio_method != "single" and isinstance(R, pd.DataFrame):
        return np.ones(R.shape[1], dtype=float) / R.shape[1]
    return None


def var_historical(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    weights: np.ndarray | list | pd.Series | None = None,
    portfolio_method: str = "single",
) -> Any:
    r"""
    Calculate Historical Value at Risk (VaR), with optional portfolio decomposition.
    """
    w = _verify_portfolio_args(R, weights, portfolio_method)
    alpha = 1 - p if p >= 0.5 else p

    if portfolio_method == "single":
        if w is not None and isinstance(R, pd.DataFrame):
            Rp = R @ w
            return -np.percentile(Rp.dropna(), alpha * 100)
        else:

            def _calc(s: pd.Series) -> float:
                s = s.dropna()
                return -np.percentile(s, alpha * 100) if len(s) > 0 else np.nan

            return R.apply(_calc) if isinstance(R, pd.DataFrame) else _calc(R)

    if not isinstance(R, pd.DataFrame):
        raise ValueError("R must be a DataFrame for portfolio risk decomposition.")
    assert w is not None

    Rp = R @ w
    hvar = -np.percentile(Rp.dropna(), alpha * 100)

    neg_mask = Rp < 0
    if not neg_mask.any():
        neg_mask = pd.Series(True, index=Rp.index)

    zl_contrib = (R[neg_mask] * w).mean().values
    total_neg_mean = Rp[neg_mask].mean()
    ratio = hvar / total_neg_mean if total_neg_mean != 0 else 0.0
    contrib = zl_contrib * ratio
    pct_contrib = contrib / contrib.sum() if contrib.sum() != 0 else np.zeros_like(contrib)

    if portfolio_method == "marginal":
        marginal = np.divide(contrib, w, out=np.zeros_like(contrib, dtype=float), where=w != 0)
        return pd.Series(marginal, index=R.columns, name="marginal_hVaR")
    else:
        return {
            "hVaR": hvar,
            "contribution": pd.Series(contrib, index=R.columns),
            "pct_contrib": pd.Series(pct_contrib, index=R.columns),
        }


def var_gaussian(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    weights: np.ndarray | list | pd.Series | None = None,
    portfolio_method: str = "single",
) -> Any:
    r"""
    Calculate Gaussian (Parametric) Value at Risk (VaR), with optional portfolio decomposition.

    Notes
    -----
    Unweighted single-series estimates use population variance (``ddof=0``),
    whereas weighted portfolio paths use sample covariance (``ddof=1``),
    matching R ``PerformanceAnalytics``.
    """
    w = _verify_portfolio_args(R, weights, portfolio_method)
    alpha = 1 - p if p >= 0.5 else p
    from scipy.stats import norm

    z = norm.ppf(alpha)

    if portfolio_method == "single":
        if w is not None and isinstance(R, pd.DataFrame):
            Rp = R @ w
            return -Rp.mean() - z * Rp.std(ddof=1)
        else:
            mu = R.mean()
            m2 = centered_moment(R, 2)
            return -mu - z * np.sqrt(m2)

    if not isinstance(R, pd.DataFrame):
        raise ValueError("R must be a DataFrame for portfolio risk decomposition.")
    assert w is not None

    mu = R.mean().values
    location = float(w.T @ mu)
    sigma = R.cov(ddof=1).values
    pm2 = float(w.T @ sigma @ w)
    VaR = -location - z * np.sqrt(pm2)

    dpm2 = 2.0 * sigma @ w
    derVaR = -mu - z * (0.5 * dpm2) / np.sqrt(pm2)
    contrib = w * derVaR
    pct_contrib = contrib / VaR

    if portfolio_method == "marginal":
        return pd.Series(derVaR, index=R.columns, name="marginal_gVaR")
    else:
        return {
            "gVaR": VaR,
            "contribution": pd.Series(contrib, index=R.columns),
            "pct_contrib": pd.Series(pct_contrib, index=R.columns),
        }


def var_modified(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    weights: np.ndarray | list | pd.Series | None = None,
    portfolio_method: str = "single",
    M3: np.ndarray | None = None,
    M4: np.ndarray | None = None,
) -> Any:
    r"""
    Calculate Modified (Cornish-Fisher) Value at Risk (VaR), with optional portfolio decomposition.
    """
    from scipy.stats import norm

    w = _verify_portfolio_args(R, weights, portfolio_method)
    alpha = 1 - p if p >= 0.5 else p
    z = norm.ppf(alpha)

    if portfolio_method == "single":
        if w is not None and isinstance(R, pd.DataFrame):
            Rp = R @ w
            return _var_modified_single_series(Rp, p)
        else:

            def _calc(s: pd.Series) -> float:
                s = s.dropna()
                if len(s) == 0:
                    return np.nan
                mu = s.mean()
                m2 = centered_moment(s, 2)
                skew = skewness(s, method="moment")
                exkurt = kurtosis(s, method="excess")
                h = (
                    z
                    + (z**2 - 1.0) * skew / 6.0
                    + (z**3 - 3.0 * z) * exkurt / 24.0
                    - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
                )
                return -mu - h * np.sqrt(m2)

            return R.apply(_calc) if isinstance(R, pd.DataFrame) else _calc(R)

    if not isinstance(R, pd.DataFrame):
        raise ValueError("R must be a DataFrame for portfolio risk decomposition.")
    assert w is not None

    mu = R.mean().values
    location = float(w.T @ mu)
    T = len(R)

    if M3 is None and M4 is None:
        Xc = (R - R.mean()).values
        y = Xc @ w
        pm2 = float(np.mean(y**2))
        pm3 = float(np.mean(y**3))
        pm4 = float(np.mean(y**4))

        dpm2 = 2.0 * (Xc.T @ y) / T
        dpm3 = 3.0 * (Xc.T @ (y**2)) / T
        dpm4 = 4.0 * (Xc.T @ (y**3)) / T
    else:
        sigma = R.cov(ddof=1).values * (T - 1) / T
        pm2 = float(w.T @ sigma @ w)
        _M3 = M3 if M3 is not None else co_skewness_matrix(R, unbiased=False)
        _M4 = M4 if M4 is not None else co_kurtosis_matrix(R)

        pm3 = float(w.T @ _M3 @ np.kron(w, w))
        pm4 = float(w.T @ _M4 @ np.kron(w, np.kron(w, w)))
        dpm2 = 2.0 * sigma @ w
        dpm3 = 3.0 * _M3 @ np.kron(w, w)
        dpm4 = 4.0 * _M4 @ np.kron(w, np.kron(w, w))

    skew = pm3 / (pm2**1.5) if pm2 > 0 else 0.0
    exkurt = pm4 / (pm2**2) - 3.0 if pm2 > 0 else 0.0

    derskew = (2.0 * (pm2**1.5) * dpm3 - 3.0 * pm3 * np.sqrt(pm2) * dpm2) / (2.0 * pm2**3)
    derexkurt = (pm2 * dpm4 - 2.0 * pm4 * dpm2) / pm2**3

    h = z + (z**2 - 1.0) * skew / 6.0 + (z**3 - 3.0 * z) * exkurt / 24.0 - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
    MVaR = -location - h * np.sqrt(pm2)

    derh = (
        (z**2 - 1.0) * derskew / 6.0
        + (z**3 - 3.0 * z) * derexkurt / 24.0
        - (2.0 * z**3 - 5.0 * z) * skew * derskew / 18.0
    )
    derMVaR = -mu - h * dpm2 / (2.0 * np.sqrt(pm2)) - np.sqrt(pm2) * derh

    contrib = w * derMVaR
    pct_contrib = contrib / MVaR

    if portfolio_method == "marginal":
        return pd.Series(derMVaR, index=R.columns, name="marginal_MVaR")
    else:
        return {
            "MVaR": MVaR,
            "contribution": pd.Series(contrib, index=R.columns),
            "pct_contrib": pd.Series(pct_contrib, index=R.columns),
        }


def _var_modified_single_series(s: pd.Series, p: float) -> float:
    from scipy.stats import norm

    s = s.dropna()
    if len(s) == 0:
        return np.nan
    alpha = 1 - p if p >= 0.5 else p
    z = norm.ppf(alpha)
    mu = s.mean()
    m2 = centered_moment(s, 2)
    skew = skewness(s, method="moment")
    exkurt = kurtosis(s, method="excess")
    h = z + (z**2 - 1.0) * skew / 6.0 + (z**3 - 3.0 * z) * exkurt / 24.0 - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
    return -mu - h * np.sqrt(m2)


def es_historical(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    weights: np.ndarray | list | pd.Series | None = None,
    portfolio_method: str = "single",
) -> Any:
    r"""
    Calculate Historical Expected Shortfall (Conditional VaR), with optional portfolio decomposition.
    """
    w = _verify_portfolio_args(R, weights, portfolio_method)
    alpha = 1 - p if p >= 0.5 else p

    if portfolio_method == "single":
        if w is not None and isinstance(R, pd.DataFrame):
            Rp = R @ w
            return _es_historical_single_series(Rp, p)
        else:

            def _calc(s: pd.Series) -> float:
                s = s.dropna()
                if len(s) == 0:
                    return np.nan
                q = np.percentile(s, alpha * 100)
                subset = s[s < q]
                return -subset.mean() if len(subset) > 0 else -q

            return R.apply(_calc) if isinstance(R, pd.DataFrame) else _calc(R)

    if not isinstance(R, pd.DataFrame):
        raise ValueError("R must be a DataFrame for portfolio risk decomposition.")
    assert w is not None

    Rp = R @ w
    hvar = -np.percentile(Rp.dropna(), alpha * 100)
    exceed_mask = Rp < -hvar
    if not exceed_mask.any():
        exceed_mask = Rp <= -hvar
    if not exceed_mask.any():
        exceed_mask = pd.Series(True, index=Rp.index)

    c_exceed = exceed_mask.sum()
    r_exceed = Rp[exceed_mask].sum()
    realized_contrib = (R[exceed_mask] * w).sum().values

    contrib = -realized_contrib / c_exceed
    total_ES = -r_exceed / c_exceed
    pct_contrib = contrib / total_ES if total_ES != 0 else np.zeros_like(contrib)

    if portfolio_method == "marginal":
        marginal = np.divide(contrib, w, out=np.zeros_like(contrib, dtype=float), where=w != 0)
        return pd.Series(marginal, index=R.columns, name="marginal_hES")
    else:
        return {
            "hES": total_ES,
            "contribution": pd.Series(contrib, index=R.columns),
            "pct_contrib": pd.Series(pct_contrib, index=R.columns),
        }


def _es_historical_single_series(s: pd.Series, p: float) -> float:
    s = s.dropna()
    if len(s) == 0:
        return np.nan
    alpha = 1 - p if p >= 0.5 else p
    q = np.percentile(s, alpha * 100)
    subset = s[s < q]
    return -subset.mean() if len(subset) > 0 else -q


def es_gaussian(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    weights: np.ndarray | list | pd.Series | None = None,
    portfolio_method: str = "single",
) -> Any:
    r"""
    Calculate Gaussian Expected Shortfall (Conditional VaR), with optional portfolio decomposition.

    Notes
    -----
    Unweighted single-series estimates use population variance (``ddof=0``),
    whereas weighted portfolio paths use sample covariance (``ddof=1``),
    matching R ``PerformanceAnalytics``.
    """
    from scipy.stats import norm

    w = _verify_portfolio_args(R, weights, portfolio_method)
    alpha = 1 - p if p >= 0.5 else p
    z = norm.ppf(alpha)

    if portfolio_method == "single":
        if w is not None and isinstance(R, pd.DataFrame):
            Rp = R @ w
            return -Rp.mean() + norm.pdf(z) * Rp.std(ddof=1) / alpha
        else:
            mu = R.mean()
            m2 = centered_moment(R, 2)
            return -mu + norm.pdf(z) * np.sqrt(m2) / alpha

    if not isinstance(R, pd.DataFrame):
        raise ValueError("R must be a DataFrame for portfolio risk decomposition.")
    assert w is not None

    mu = R.mean().values
    location = float(w.T @ mu)
    sigma = R.cov(ddof=1).values
    pm2 = float(w.T @ sigma @ w)
    ES = -location + norm.pdf(z) * np.sqrt(pm2) / alpha

    dpm2 = 2.0 * sigma @ w
    derES = -mu + (1.0 / alpha) * norm.pdf(z) * (0.5 * dpm2) / np.sqrt(pm2)
    contrib = w * derES
    pct_contrib = contrib / ES

    if portfolio_method == "marginal":
        return pd.Series(derES, index=R.columns, name="marginal_gES")
    else:
        return {
            "gES": ES,
            "contribution": pd.Series(contrib, index=R.columns),
            "pct_contrib": pd.Series(pct_contrib, index=R.columns),
        }


def es_modified(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    weights: np.ndarray | list | pd.Series | None = None,
    portfolio_method: str = "single",
    M3: np.ndarray | None = None,
    M4: np.ndarray | None = None,
    operational: bool = True,
) -> Any:
    r"""
    Calculate Modified (Cornish-Fisher) Expected Shortfall, with optional portfolio decomposition.
    """
    from scipy.stats import norm

    w = _verify_portfolio_args(R, weights, portfolio_method)
    alpha = 1 - p if p >= 0.5 else p
    z = norm.ppf(alpha)

    if portfolio_method == "single":
        if w is not None and isinstance(R, pd.DataFrame):
            Rp = R @ w
            return _es_modified_single_series(Rp, p, operational=operational)
        else:

            def _calc(s: pd.Series) -> float:
                s = s.dropna()
                if len(s) == 0:
                    return np.nan
                mu = s.mean()
                m2 = centered_moment(s, 2)
                skew = skewness(s, method="moment")
                exkurt = kurtosis(s, method="excess")
                h = (
                    z
                    + (z**2 - 1.0) * skew / 6.0
                    + (z**3 - 3.0 * z) * exkurt / 24.0
                    - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
                )
                E = (
                    norm.pdf(h)
                    * (
                        1.0
                        + (h**3) * skew / 6.0
                        + (h**6 - 9.0 * h**4 + 9.0 * h**2 + 3.0) * skew**2 / 72.0
                        + (h**4 - 2.0 * h**2 - 1.0) * exkurt / 24.0
                    )
                    / alpha
                )
                es_val = -mu + np.sqrt(m2) * E
                if operational:
                    mvar = -mu - h * np.sqrt(m2)
                    if es_val < mvar:
                        return float(mvar)
                return float(es_val)

            return R.apply(_calc) if isinstance(R, pd.DataFrame) else _calc(R)

    if not isinstance(R, pd.DataFrame):
        raise ValueError("R must be a DataFrame for portfolio risk decomposition.")
    assert w is not None

    mu = R.mean().values
    location = float(w.T @ mu)
    T = len(R)

    if M3 is None and M4 is None:
        Xc = (R - R.mean()).values
        y = Xc @ w
        pm2 = float(np.mean(y**2))
        pm3 = float(np.mean(y**3))
        pm4 = float(np.mean(y**4))

        dpm2 = 2.0 * (Xc.T @ y) / T
        dpm3 = 3.0 * (Xc.T @ (y**2)) / T
        dpm4 = 4.0 * (Xc.T @ (y**3)) / T
    else:
        sigma = R.cov(ddof=1).values * (T - 1) / T
        pm2 = float(w.T @ sigma @ w)
        _M3 = M3 if M3 is not None else co_skewness_matrix(R, unbiased=False)
        _M4 = M4 if M4 is not None else co_kurtosis_matrix(R)

        pm3 = float(w.T @ _M3 @ np.kron(w, w))
        pm4 = float(w.T @ _M4 @ np.kron(w, np.kron(w, w)))
        dpm2 = 2.0 * sigma @ w
        dpm3 = 3.0 * _M3 @ np.kron(w, w)
        dpm4 = 4.0 * _M4 @ np.kron(w, np.kron(w, w))

    skew = pm3 / (pm2**1.5) if pm2 > 0 else 0.0
    exkurt = pm4 / (pm2**2) - 3.0 if pm2 > 0 else 0.0

    derskew = (2.0 * (pm2**1.5) * dpm3 - 3.0 * pm3 * np.sqrt(pm2) * dpm2) / (2.0 * pm2**3)
    derexkurt = (pm2 * dpm4 - 2.0 * pm4 * dpm2) / pm2**3

    h = z + (z**2 - 1.0) * skew / 6.0 + (z**3 - 3.0 * z) * exkurt / 24.0 - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
    derh = (
        (z**2 - 1.0) * derskew / 6.0
        + (z**3 - 3.0 * z) * derexkurt / 24.0
        - (2.0 * z**3 - 5.0 * z) * skew * derskew / 18.0
    )

    E = (
        norm.pdf(h)
        * (
            1.0
            + (h**3) * skew / 6.0
            + (h**6 - 9.0 * h**4 + 9.0 * h**2 + 3.0) * (skew**2) / 72.0
            + (h**4 - 2.0 * h**2 - 1.0) * exkurt / 24.0
        )
        / alpha
    )
    MES = -location + np.sqrt(pm2) * E
    MVaR = -location - h * np.sqrt(pm2)

    if operational and MES < MVaR:
        MES = MVaR
        derMES = -mu - h * dpm2 / (2.0 * np.sqrt(pm2)) - np.sqrt(pm2) * derh
    else:
        derMES = (
            -mu
            + E * dpm2 / (2.0 * np.sqrt(pm2))
            - np.sqrt(pm2) * E * h * derh
            + norm.pdf(h)
            * np.sqrt(pm2)
            / alpha
            * (
                derh
                * (
                    h**2 * skew / 2.0
                    + (6.0 * h**5 - 36.0 * h**3 + 18.0 * h) * (skew**2) / 72.0
                    + (4.0 * h**3 - 4.0 * h) * exkurt / 24.0
                )
                + h**3 * derskew / 6.0
                + (h**6 - 9.0 * h**4 + 9.0 * h**2 + 3.0) * skew * derskew / 36.0
                + (h**4 - 2.0 * h**2 - 1.0) * derexkurt / 24.0
            )
        )

    contrib = w * derMES
    pct_contrib = contrib / MES

    if portfolio_method == "marginal":
        return pd.Series(derMES, index=R.columns, name="marginal_MES")
    else:
        return {
            "MES": MES,
            "contribution": pd.Series(contrib, index=R.columns),
            "pct_contrib": pd.Series(pct_contrib, index=R.columns),
        }


def _es_modified_single_series(s: pd.Series, p: float, operational: bool = True) -> float:
    from scipy.stats import norm

    s = s.dropna()
    if len(s) == 0:
        return np.nan
    alpha = 1 - p if p >= 0.5 else p
    z = norm.ppf(alpha)
    mu = s.mean()
    m2 = centered_moment(s, 2)
    skew = skewness(s, method="moment")
    exkurt = kurtosis(s, method="excess")
    h = z + (z**2 - 1.0) * skew / 6.0 + (z**3 - 3.0 * z) * exkurt / 24.0 - (2.0 * z**3 - 5.0 * z) * skew**2 / 36.0
    E = (
        norm.pdf(h)
        * (
            1.0
            + (h**3) * skew / 6.0
            + (h**6 - 9.0 * h**4 + 9.0 * h**2 + 3.0) * skew**2 / 72.0
            + (h**4 - 2.0 * h**2 - 1.0) * exkurt / 24.0
        )
        / alpha
    )
    es_val = -mu + np.sqrt(m2) * E
    if operational:
        mvar = -mu - h * np.sqrt(m2)
        if es_val < mvar:
            return float(mvar)
    return float(es_val)


def tracking_error(
    R: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, scale: int | None = None
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Tracking Error of returns against a benchmark.

    Tracking error is a measure of how closely a portfolio follows an index.
    It is calculated as the annualized standard deviation of the difference
    between the portfolio's and benchmark's returns.

    Formula:

    .. math::

        TE = \sigma(R_a - R_b) \cdot \sqrt{scale}

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    scale : int, optional
        Number of periods in a year (e.g., 252 for daily, 12 for monthly).
        If None, it is inferred from the index.

    Returns
    -------
    float, pd.Series, or pd.DataFrame
        Annualized Tracking Error.
    r"""
    if scale is None:
        scale = _get_scale(R)

    # Standardize inputs to DataFrame for easier handling of multiple columns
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

            # Difference
            diff = merged.iloc[:, 0] - merged.iloc[:, 1]
            # Annualized SD: sd(diff) * sqrt(scale)
            # R's TrackingError uses sd(diff, na.rm=TRUE) which is N-1 ddof
            te = diff.std() * np.sqrt(scale)
            col_results.append(te)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    # Matching R's output format style
    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df




def ulcer_index(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate the Ulcer Index.

    The Ulcer Index is a measure of downside risk, calculating the quadratic
    mean of the drawdown magnitudes over a period.

    Formula:

    .. math::

        UI = \\sqrt{\frac{1}{n} \\sum_{i=1}^n D_i^2}
    where :math:`D_i` is the drawdown percentage at time :math:`i`.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.

    Returns
    -------
    float or pd.Series
        The Ulcer Index.
    r"""
    from pyperfanalytics.drawdowns import drawdown_peak

    dp = drawdown_peak(R)

    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        return np.sqrt((s**2).mean())

    if isinstance(dp, pd.DataFrame):
        return dp.apply(_calc)
    else:
        return _calc(dp)


def pain_index(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate the Pain Index.

    The Pain Index is the mean value of the drawdowns over the entire analysis period.
    It measures both the depth and duration of losses.

    Formula:

    .. math::

        PI = \frac{1}{n} \\sum_{i=1}^n |D_i|

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.

    Returns
    -------
    float or pd.Series
        The Pain Index.
    r"""
    from pyperfanalytics.drawdowns import drawdown_peak

    dp = drawdown_peak(R)

    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        return np.abs(s).mean()

    if isinstance(dp, pd.DataFrame):
        return dp.apply(_calc)
    else:
        return _calc(dp)






def herfindahl_index(R: pd.Series | pd.DataFrame) -> float | pd.Series:
    r"""
    Calculate Herfindahl Index based on autocorrelation.

    The Herfindahl Index (or Herfindahl-Hirschman Index) is used here to measure
    the concentration of autocorrelation across different lags.

    Formula:

    .. math::

        HI = \\sum_{i=1}^k \\left( \frac{\\max(0, \rho_i)}{\\sum_{j=1}^k \\max(0, \rho_j)} \right)^2
    where :math:`\rho_i` is the autocorrelation at lag :math:`i`.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.

    Returns
    -------
    float or pd.Series
        The Herfindahl Index.
    r"""
    from statsmodels.tsa.stattools import acf

    def _calc(s: pd.Series) -> float:
        s = s.dropna()
        if len(s) < 2:
            return np.nan

        # Calculate ACF
        # PerformanceAnalytics uses R's acf default lag.max = 10 * log10(N/m)
        import math

        nlags = int(10 * math.log10(len(s)))
        nlags = min(len(s) - 1, max(1, nlags))

        r_acf = acf(s, nlags=nlags, fft=True)

        # Get positive ACF values, excluding lag 0
        pos_acf = r_acf[1:][r_acf[1:] >= 0]

        if len(pos_acf) == 0:
            return 0.0

        scaled_acf = pos_acf / pos_acf.sum()
        return float(np.sum(scaled_acf**2))

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc)
    else:
        return _calc(R)


def smoothing_index(R: pd.Series | pd.DataFrame, neg_thetas: bool = False, MAorder: int = 2) -> float | pd.Series:
    r"""
    Calculate Normalized Getmansky Smoothing Index.

    A lower value implies more smoothing (less liquid returns).
    A value of 1 implies no smoothing (highly liquid).

    Formula:

    .. math::

        \xi = \sum_{j=0}^{k} \theta_j^2
    where :math:`\theta_j` are the normalized coefficients of an MA(k) process fitted to the returns.

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    neg_thetas : bool, optional
        If False, constraints the MA coefficients to be non-negative.
    MAorder : int, optional
        The degree of the moving average model. Default is 2.

    Returns
    -------
    float or pd.Series
        Smoothing index value.
    r"""
    from statsmodels.tsa.arima.model import ARIMA

    def _calc(s: pd.Series, neg: bool, order: int) -> float:
        s = s.dropna()
        if len(s) < order + 5:  # Need enough data for ARIMA
            return np.nan

        try:
            import warnings

            from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ValueWarning)
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                # R arima(..., include.mean=FALSE) applied to demeaned returns
                s_demeaned = s - s.mean()
                model = ARIMA(s_demeaned, order=(0, 0, order), enforce_invertibility=True, trend="n")
                res = model.fit()

            # statsmodels params for MA components are 'ma.L1', 'ma.L2'...
            ma_params = []
            for i in range(1, order + 1):
                name = f"ma.L{i}"
                if name in res.params:
                    ma_params.append(res.params[name])
                else:
                    ma_params.append(0.0)

            if not neg:
                ma_params = [max(0.0, c) for c in ma_params]

            thetas = np.array([1.0] + ma_params)
            thetas /= thetas.sum()

            return float(np.sum(thetas**2))
        except Exception:
            return np.nan

    if isinstance(R, pd.DataFrame):
        return R.apply(_calc, neg=neg_thetas, order=MAorder)
    else:
        return _calc(R, neg_thetas, MAorder)




def cdar_beta(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    p: float = 0.95,
    geometric: bool = True,
    type: str | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Conditional Drawdown Beta (CDaR Beta).

    Sensitivity of the portfolio to extreme drawdowns in the benchmark.

    Formula:

    .. math::

        CDaR \beta = \frac{\\sum_{i=1}^k D_{a,i}}{k \\cdot CDaR_b}
    where :math:`D_{a,i}` is the portfolio cumulative return over the benchmark's :math:`k` worst drawdown periods.

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    p : float, optional
        Confidence level for calculation, default is 0.95.
    geometric : bool, optional
        Use geometric compounding. Default is True.
    type : str, optional
        Either "average", "max", or None (for standard CDaR).

    Returns
    -------
    float, pd.Series, or pd.DataFrame
        CDaR Beta.
    r"""
    from pyperfanalytics.drawdowns import cdd, find_drawdowns

    if type == "average":
        p = 0.0
    elif type == "max":
        p = 1.0

    p_use = 1.0 - p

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
        b_full = rb_df[rb_col].dropna()

        for ra_col in ra_cols:
            a_full = ra_df[ra_col].dropna()
            merged = pd.concat([a_full, b_full], axis=1, sort=True).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            dd_rm_aligned = find_drawdowns(b, geometric=geometric)
            ret_rm_a = dd_rm_aligned["return"]

            if len(ret_rm_a) == 0:
                col_results.append(np.nan)
                continue

            q_quantile_a = np.quantile(ret_rm_a, p_use)
            indices_a = np.where(ret_rm_a <= q_quantile_a)[0]

            if type == "average":
                cdd_val = float(np.mean(ret_rm_a))
            elif type == "max":
                cdd_val = float(np.min(ret_rm_a))
            else:
                cdd_val = float(cdd(b, p=p, geometric=geometric, invert=False))

            if cdd_val == 0 or len(indices_a) == 0:
                col_results.append(np.nan)
                continue

            sum_dd_R = 0.0
            from_a = dd_rm_aligned["from"] - 1
            trough_a = dd_rm_aligned["trough"] - 1
            arith_wealth = None if geometric else (1.0 + a.cumsum())

            for idx in indices_a:
                start = from_a[idx]
                end = trough_a[idx]
                temp_r = a.iloc[start : end + 1]
                if geometric:
                    cumul_r = (1 + temp_r).prod() - 1
                else:
                    assert arith_wealth is not None
                    w_prev = float(arith_wealth.iloc[start - 1]) if start > 0 else 1.0
                    cumul_r = float(temp_r.sum()) / w_prev if w_prev != 0.0 else float(temp_r.sum())
                sum_dd_R += cumul_r

            beta_dd = sum_dd_R / (len(indices_a) * cdd_val)
            col_results.append(float(beta_dd))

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


def cdar_alpha(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    p: float = 0.95,
    geometric: bool = True,
    type: str | None = None,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Conditional Drawdown Alpha (CDaR Alpha).

    Excess return over the CDaR Beta-adjusted benchmark return.

    Formula:

    .. math::

        CDaR \alpha = R_{a, annualized} - \beta_{CDaR} \cdot R_{b, annualized}

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    p : float, optional
        Confidence level. Default is 0.95.
    geometric : bool, optional
        Use geometric compounding. Default is True.
    type : str, optional
        Either "average", "max", or None.
    scale : int, optional
        Number of periods in a year.

    Returns
    -------
    float, pd.Series, or pd.DataFrame
        CDaR Alpha.

    Notes
    -----
    R's ``CDaR.alpha`` hard-codes ``(1 + mean(R))^12 - 1`` for annualisation,
    which (a) assumes monthly data and (b) uses an arithmetic-mean approximation
    rather than the correct geometric compounding formula.  This implementation
    corrects both issues by using :func:`return_annualized` with the inferred or
    supplied ``scale``.
    r"""
    if scale is None:
        scale = _get_scale(Ra)

    beta = cdar_beta(Ra, Rb, p=p, geometric=geometric, type=type)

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

            # Use geometric annualized return (CAGR) — the mathematically correct
            # measure of compound growth over the sample period.
            # R uses (1+mean(R))^12-1 which hard-codes monthly frequency AND applies
            # an arithmetic-mean approximation; we correct both issues here.
            rm_exp = return_annualized(b, scale=scale, geometric=geometric)
            ra_exp = return_annualized(a, scale=scale, geometric=geometric)

            if isinstance(beta, pd.DataFrame):
                b_val = float(beta.loc[rb_col, ra_col])  # type: ignore[arg-type]
            elif isinstance(beta, pd.Series):
                b_val = float(beta[ra_col])
            else:
                b_val = float(beta)
            alpha = ra_exp - b_val * rm_exp
            col_results.append(float(alpha))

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


def min_track_record(
    R: pd.Series | pd.DataFrame,
    refSR: float,
    Rf: float | pd.Series | pd.DataFrame = 0.0,
    p: float = 0.95,
    ignore_skewness: bool = False,
    ignore_kurtosis: bool = True,
) -> dict | pd.DataFrame:
    r"""
    Calculate the Minimum Track Record Length.

    Computes the minimum number of observations required to establish that
    the estimated Sharpe Ratio is statistically significantly greater than a reference level.

    Formula:

    .. math::

        T_{min} = 1 + \\left[1 - \\gamma_3 \\widehat{SR} + \frac{\\gamma_4 - 1}{4} \\widehat{SR}^2 \right] \\dots

    .. math::

        \\dots \times \\left(\frac{Z_{\alpha}}{\\widehat{SR} - SR^*}\right)^2

    Parameters
    ----------
    R : pd.Series or pd.DataFrame
        Asset returns.
    refSR : float
        The reference Sharpe Ratio to test against.
    Rf : float, pd.Series, or pd.DataFrame, optional
        Risk-free rate. Default is 0.0.
    p : float, optional
        Confidence level. Default is 0.95.
    ignore_skewness : bool, optional
        If True, assumes zero skewness.
    ignore_kurtosis : bool, optional
        If True, assumes normal kurtosis (3).

    Returns
    -------
    dict or pd.DataFrame
        Minimum track record length, significance boolean, and extra observations needed.
    r"""
    if isinstance(R, pd.Series):
        r_df = R.to_frame()
    else:
        r_df = R

    cols = r_df.columns
    min_trl = []
    is_sig = []
    extra_obs = []

    for col in cols:
        s = r_df[col].dropna()
        n = len(s)

        x_s = return_excess(s, Rf)
        x_s_series = x_s.iloc[:, 0] if isinstance(x_s, pd.DataFrame) else x_s
        sr = float(x_s_series.mean() / x_s_series.std())  # R's MinTrackRecord expects periodic sr
        sk = 0.0 if ignore_skewness else skewness(s)
        kr = 3.0 if ignore_kurtosis else kurtosis(s, method="moment")

        # 1 + (1 - sk*sr + ((kr-1)/4)*sr^2)*(qnorm(p)/(sr-refSR))^2
        if sr <= refSR:
            mtr = np.nan
        else:
            from scipy.stats import norm

            q = norm.ppf(p)
            mtr = 1 + (1 - sk * sr + ((kr - 1) / 4) * sr**2) * (q / (sr - refSR)) ** 2

        min_trl.append(mtr)
        if np.isnan(mtr):
            is_sig.append(False)
            extra_obs.append(np.nan)
        else:
            is_sig.append(n > mtr)
            extra = max(0, np.ceil(mtr - n))
            extra_obs.append(extra)

    res = pd.DataFrame(
        {"min_TRL": min_trl, "IS_SR_SIGNIFICANT": is_sig, "num_of_extra_obs_needed": extra_obs}, index=cols
    ).T

    if len(cols) == 1:
        return res.iloc[:, 0].to_dict()
    return res


def _apply_risk_invert(res: Any, invert: bool) -> Any:
    if not invert:
        return res
    if isinstance(res, dict):
        return {k: (-v if k != "pct_contrib" else v) for k, v in res.items()}
    return -res


def var(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    method: str = "modified",
    clean: str = "none",
    portfolio_method: str = "single",
    weights: np.ndarray | list | pd.Series | None = None,
    M3: np.ndarray | None = None,
    M4: np.ndarray | None = None,
    invert: bool = False,
) -> Any:
    r"""
    Unified Value at Risk (VaR) entrypoint supporting ``"modified"``, ``"gaussian"``,
    and ``"historical"`` methods, optional ``clean`` preprocessing (``"none"``,
    ``"boudt"``, ``"geltner"``), portfolio decomposition, and sign convention control.

    Defaults to ``invert=False`` (positive loss, consistent with ``var_historical``,
    ``var_gaussian``, and ``var_modified``). Pass ``invert=True`` for R-style negative
    return-quantile convention.
    """
    R_in = return_clean(R, method=clean) if clean != "none" else R
    if method == "modified":
        res = var_modified(R_in, p=p, weights=weights, portfolio_method=portfolio_method, M3=M3, M4=M4)
    elif method == "gaussian":
        res = var_gaussian(R_in, p=p, weights=weights, portfolio_method=portfolio_method)
    elif method == "historical":
        res = var_historical(R_in, p=p, weights=weights, portfolio_method=portfolio_method)
    else:
        raise ValueError(f"Unknown VaR method: {method!r}. Expected 'modified', 'gaussian', or 'historical'.")
    return _apply_risk_invert(res, invert)


def es(
    R: pd.Series | pd.DataFrame,
    p: float = 0.95,
    method: str = "modified",
    clean: str = "none",
    portfolio_method: str = "single",
    weights: np.ndarray | list | pd.Series | None = None,
    M3: np.ndarray | None = None,
    M4: np.ndarray | None = None,
    invert: bool = False,
    operational: bool = True,
) -> Any:
    r"""
    Unified Expected Shortfall (CVaR / ETL) entrypoint supporting ``"modified"``,
    ``"gaussian"``, and ``"historical"`` methods, optional ``clean`` preprocessing,
    portfolio decomposition, and sign convention control.

    Defaults to ``invert=False`` (positive loss). Pass ``invert=True`` for R-style
    negative return-quantile convention.
    """
    R_in = return_clean(R, method=clean) if clean != "none" else R
    if method == "modified":
        res = es_modified(
            R_in, p=p, weights=weights, portfolio_method=portfolio_method, M3=M3, M4=M4, operational=operational
        )
    elif method == "gaussian":
        res = es_gaussian(R_in, p=p, weights=weights, portfolio_method=portfolio_method)
    elif method == "historical":
        res = es_historical(R_in, p=p, weights=weights, portfolio_method=portfolio_method)
    else:
        raise ValueError(f"Unknown ES method: {method!r}. Expected 'modified', 'gaussian', or 'historical'.")
    return _apply_risk_invert(res, invert)


cvar = es
etl = es


def var_backtest(
    R: pd.Series | pd.DataFrame,
    VaR: float | pd.Series | np.ndarray,
    p: float = 0.95,
    method: str = "kupiec",
    invert: bool = False,
) -> dict[str, float | int]:
    r"""
    Backtest a Value at Risk (VaR) model for unconditional coverage.

    Parameters
    ----------
    R : pd.Series or single-column pd.DataFrame
        Realized asset returns.
    VaR : float, pd.Series, or np.ndarray
        Estimated VaR threshold (scalar or per-period series).
    p : float, optional
        Confidence level (e.g. ``0.95`` or ``0.05``). Default is ``0.95``.
    method : str, optional
        ``"kupiec"`` (default): exact Kupiec (1995) Proportion of Failures likelihood-ratio
        test :math:`LR_{\mathrm{POF}} \sim \chi^2_1`.
        ``"prop_test"``: Yates continuity-corrected proportion chi-square test matching R's
        ``PerformanceAnalytics::VaR.backtest``.
    invert : bool, optional
        If ``False`` (default, matching ``pyperfanalytics`` positive-loss VaR), an
        exceedance occurs when ``-R > VaR``. If ``True`` (R negative-quantile VaR),
        an exceedance occurs when ``R < VaR``.

    Returns
    -------
    dict
        Dictionary with ``expected_exceedances``, ``actual_exceedances``,
        ``statistic``, ``p_value``, and ``n_obs``.
    """
    s = R.iloc[:, 0] if isinstance(R, pd.DataFrame) else R
    alpha = 1.0 - p if p >= 0.5 else p

    if isinstance(VaR, pd.Series):
        aligned = pd.concat([s, VaR], axis=1).dropna()
        r_vals = aligned.iloc[:, 0].to_numpy(dtype=float)
        v_vals = aligned.iloc[:, 1].to_numpy(dtype=float)
    elif isinstance(VaR, np.ndarray):
        s_clean = s.dropna()
        r_vals = s_clean.to_numpy(dtype=float)
        v_vals = np.asarray(VaR, dtype=float).flatten()
        if len(v_vals) == 1:
            v_vals = np.full_like(r_vals, v_vals[0])
        elif len(v_vals) != len(r_vals):
            raise ValueError("VaR array length must match R length.")
    else:
        r_vals = s.dropna().to_numpy(dtype=float)
        v_vals = np.full_like(r_vals, float(VaR))

    n = len(r_vals)
    if n == 0:
        raise ValueError("No valid observations for VaR backtest.")

    if not invert and np.all(v_vals < 0):
        warnings.warn(
            "All VaR values are negative while invert=False (positive-loss mode). "
            "Pass invert=True if VaR uses negative return-quantile convention.",
            UserWarning,
            stacklevel=2,
        )
    elif invert and np.all(v_vals > 0):
        warnings.warn(
            "All VaR values are positive while invert=True (negative-quantile mode). "
            "Pass invert=False if VaR uses positive-loss convention.",
            UserWarning,
            stacklevel=2,
        )

    exceedances = int(np.sum(r_vals < v_vals)) if invert else int(np.sum(-r_vals > v_vals))
    expected = float(n * alpha)

    from scipy.stats import chi2

    if method == "kupiec":
        if exceedances == 0:
            stat = float(-2.0 * n * np.log(1.0 - alpha))
        elif exceedances == n:
            stat = float(-2.0 * n * np.log(alpha))
        else:
            phat = exceedances / n
            stat = float(
                -2.0
                * (
                    (n - exceedances) * np.log((1.0 - alpha) / (1.0 - phat))
                    + exceedances * np.log(alpha / phat)
                )
            )
        stat = max(0.0, stat)
        p_val = float(chi2.sf(stat, df=1))
    elif method == "prop_test":
        delta = max(0.0, abs(exceedances - expected) - 0.5)
        stat = float((delta**2) / (n * alpha * (1.0 - alpha)))
        p_val = float(chi2.sf(stat, df=1))
    else:
        raise ValueError(f"Unknown backtest method: {method!r}. Expected 'kupiec' or 'prop_test'.")

    return {
        "expected_exceedances": expected,
        "actual_exceedances": exceedances,
        "n_obs": n,
        "statistic": stat,
        "p_value": p_val,
    }


def std_dev(
    R: pd.Series | pd.DataFrame,
    weights: np.ndarray | list | pd.Series | None = None,
    portfolio_method: str = "single",
    clean: str = "none",
    sample_method: str = "unbiased",
) -> Any:
    r"""
    Calculate periodic Standard Deviation, with optional portfolio component
    risk decomposition (aligned with R's ``StdDev``).
    """
    if sample_method not in ("unbiased", "ML"):
        raise ValueError(f"Invalid sample_method '{sample_method}'. Must be 'unbiased' or 'ML'.")
    ddof = 1 if sample_method == "unbiased" else 0
    w = _verify_portfolio_args(R, weights, portfolio_method)
    R_in = return_clean(R, method=clean) if clean != "none" else R

    if portfolio_method == "single":
        if w is not None and isinstance(R_in, pd.DataFrame):
            Rp = R_in @ w
            return float(Rp.dropna().std(ddof=ddof))
        if isinstance(R_in, pd.DataFrame):
            return R_in.std(ddof=ddof)
        return float(R_in.dropna().std(ddof=ddof))

    if not isinstance(R_in, pd.DataFrame):
        raise ValueError("R must be a DataFrame for portfolio risk decomposition.")
    assert w is not None

    df_clean = R_in.dropna()
    sigma = np.cov(df_clean.to_numpy(dtype=float), rowvar=False, ddof=ddof)
    port_var = float(w.T @ sigma @ w)
    port_sd = float(np.sqrt(max(0.0, port_var)))
    if port_sd == 0.0:
        zeros = pd.Series(np.zeros(len(w)), index=R_in.columns)
        if portfolio_method == "marginal":
            return zeros.rename("marginal_StdDev")
        return {"StdDev": 0.0, "contribution": zeros, "pct_contrib": zeros.copy()}

    marginal = (sigma @ w) / port_sd
    contrib = w * marginal
    pct_contrib = contrib / port_sd

    if portfolio_method == "marginal":
        return pd.Series(marginal, index=R_in.columns, name="marginal_StdDev")
    return {
        "StdDev": port_sd,
        "contribution": pd.Series(contrib, index=R_in.columns),
        "pct_contrib": pd.Series(pct_contrib, index=R_in.columns),
    }





