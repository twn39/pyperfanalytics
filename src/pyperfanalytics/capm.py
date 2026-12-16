"""Single-factor CAPM, market timing, risk decomposition, and dynamic TVP-CAPM."""

import warnings

import numpy as np
import pandas as pd

from pyperfanalytics.core import return_excess
from pyperfanalytics.utils import _get_scale


def _capm_beta_core(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    subset: str | None = None,
) -> float | pd.Series | pd.DataFrame:
    ra_df = Ra.to_frame() if isinstance(Ra, pd.Series) else Ra
    rb_df = Rb.to_frame() if isinstance(Rb, pd.Series) else Rb

    xRa = return_excess(ra_df, Rf)
    xRb = return_excess(rb_df, Rf)

    ra_cols = xRa.columns
    rb_cols = xRb.columns

    results = []
    for rb_col in rb_cols:
        col_results = []
        for ra_col in ra_cols:
            merged = pd.concat([xRa[ra_col], xRb[rb_col]], axis=1).dropna()
            if subset == "bull":
                merged = merged[merged.iloc[:, 1] > 0]
            elif subset == "bear":
                merged = merged[merged.iloc[:, 1] < 0]

            if len(merged) < 2:
                col_results.append(np.nan)
                continue

            cov_mat = np.cov(merged.iloc[:, 0], merged.iloc[:, 1])
            var_b = cov_mat[1, 1]
            col_results.append(float(cov_mat[0, 1] / var_b) if var_b != 0 else np.nan)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return float(res_df.iloc[0, 0])
    if len(rb_cols) == 1:
        return res_df.iloc[0]
    return res_df


def capm_beta(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate CAPM Beta of returns against a benchmark.

    Beta is the ratio of the covariance of the asset's excess returns
    with the benchmark's excess returns to the variance of the
    benchmark's excess returns. It measures the systematic risk of the portfolio.

    Formula:

    .. math::

        \beta = \frac{Cov(R_a - R_f, R_b - R_f)}{Var(R_b - R_f)}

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
        CAPM Beta value(s).
    r"""
    return _capm_beta_core(Ra, Rb, Rf=Rf, subset=None)


sfm_beta = capm_beta


def capm_beta_bull(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate conditional CAPM Beta for up (bull) markets where benchmark excess return > 0.
    """
    return _capm_beta_core(Ra, Rb, Rf=Rf, subset="bull")


sfm_beta_bull = capm_beta_bull


def capm_beta_bear(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate conditional CAPM Beta for down (bear) markets where benchmark excess return < 0.
    """
    return _capm_beta_core(Ra, Rb, Rf=Rf, subset="bear")


sfm_beta_bear = capm_beta_bear


def timing_ratio(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate the Timing Ratio: ``capm_beta_bull / capm_beta_bear``.

    Note: Interpret with caution when ``beta_bear <= 0`` (e.g. negatively correlated
    hedging assets), as the sign of the ratio flips.
    """
    b_bull = capm_beta_bull(Ra, Rb, Rf=Rf)
    b_bear = capm_beta_bear(Ra, Rb, Rf=Rf)
    if isinstance(b_bull, (pd.Series, pd.DataFrame)) or isinstance(b_bear, (pd.Series, pd.DataFrame)):
        with np.errstate(divide="ignore", invalid="ignore"):
            return b_bull / b_bear
    if b_bear == 0 or np.isnan(b_bear) or np.isnan(b_bull):
        return float("nan")
    return float(b_bull / b_bear)


def specific_risk(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Specific Risk.

    Specific risk (or idiosyncratic risk) is the annualized standard deviation
    of the error term (alpha) in the CAPM regression. It represents the portion
    of risk that is not explained by the benchmark.

    Formula:

    .. math::

        SpecificRisk = \\sigma(\\epsilon) \\cdot \\sqrt{scale}
    where :math:`\\epsilon_t = R_{a,t} - R_{f,t} - \beta(R_{b,t} - R_{f,t}) - \alpha`.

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
        Annualized Specific Risk.
    r"""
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

            beta = capm_beta(a, b, Rf=Rf)
            x_a = return_excess(a, Rf)
            x_b = return_excess(b, Rf)
            x_merged = pd.concat([x_a, x_b], axis=1).dropna()
            alpha = x_merged.iloc[:, 0].mean() - beta * x_merged.iloc[:, 1].mean()

            # epsilon = Ra - Rb * beta - alpha
            # Note: R's SpecificRisk uses raw returns for epsilon calculation?
            # Let's check R's SpecificRisk.R: epsilon = Ra - Rb * CAPM.beta(Ra,Rb,Rf) - CAPM.alpha(Ra,Rb,Rf)
            # This matches.
            epsilon = a - b * beta - alpha

            # R's SpecificRisk.R (Lestel, Carl Bacon 2008 p.75) formula:
            #   sqrt(sum((epsilon - mean(epsilon))^2) / length(epsilon)) * sqrt(Period)
            # This divides by N (not N-1), i.e. it is the POPULATION standard deviation.
            # NOTE: systematic_risk uses sample SD (ddof=1) via StdDev.annualized in R.
            # This asymmetry exists in the original R package by design (different authors,
            # different conventions).  Both Python functions faithfully replicate their
            # respective R counterparts.
            spec_risk = np.sqrt((epsilon**2).mean() - (epsilon.mean()) ** 2) * np.sqrt(scale)
            col_results.append(spec_risk)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


def total_risk(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Total Risk (Systematic + Specific).

    The total risk of an asset can be decomposed into systematic risk (market-related)
    and specific risk (idiosyncratic).

    Formula:

    .. math::

        TotalRisk = \sqrt{SystematicRisk^2 + SpecificRisk^2}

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
        Total Risk.
    r"""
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
            merged = pd.concat([ra_df[ra_col], rb_df[rb_col]], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            sys_risk = systematic_risk(a, b, Rf=Rf, scale=scale)
            spec_risk = specific_risk(a, b, Rf=Rf)

            # TotalRisk = sqrt(SystematicRisk^2 + SpecificRisk^2)
            # Both sys_risk and spec_risk are already annualized and use sample SD (ddof=1)
            # R's TotalRisk function has inconsistencies when Rf is a vector,
            # but this implementation is logically consistent with SystematicRisk and SpecificRisk.
            tot_risk = np.sqrt(sys_risk**2 + spec_risk**2)
            col_results.append(tot_risk)
        results.append(col_results)

    res_df = pd.DataFrame(results, index=rb_cols, columns=ra_cols)

    if len(ra_cols) == 1 and len(rb_cols) == 1:
        return res_df.iloc[0, 0]
    elif len(rb_cols) == 1:
        return res_df.iloc[0]
    else:
        return res_df


def fama_beta(
    Ra: pd.Series | pd.DataFrame, Rb: pd.Series | pd.DataFrame, scale: int | None = None
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Fama Beta.

    Fama beta is a measure of systemic risk based on the total risk of the
    portfolio divided by the total risk of the benchmark.

    Formula:

    .. math::

        \beta_F = \frac{\\sigma_a}{\\sigma_b}

    Parameters
    ----------
    Ra : pd.Series or pd.DataFrame
        Asset returns.
    Rb : pd.Series or pd.DataFrame
        Benchmark returns.
    scale : int, optional
        Number of periods in a year.

    Returns
    -------
    float, pd.Series, or pd.DataFrame
        The Fama Beta.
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

            # Use population SD (ddof=0)
            std_a = a.std(ddof=0) * np.sqrt(scale)
            std_b = b.std(ddof=0) * np.sqrt(scale)

            if std_b == 0:
                col_results.append(np.nan)
            else:
                col_results.append(std_a / std_b)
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


def systematic_risk(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Systematic Risk.

    The portion of total risk (standard deviation) explained by the benchmark.

    Formula:

    .. math::

        SystematicRisk = \beta \\cdot \\sigma_{b}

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
        Annualized Systematic Risk.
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
            xRa = return_excess(ra_df[ra_col], Rf)
            xRb = return_excess(rb_df[rb_col], Rf)

            merged = pd.concat([xRa, xRb], axis=1).dropna()
            if merged.empty:
                col_results.append(np.nan)
                continue

            a = merged.iloc[:, 0]
            b = merged.iloc[:, 1]

            bta = capm_beta(a, b)
            # R uses sample SD (ddof=1) for SystematicRisk
            sigm = b.std(ddof=1) * np.sqrt(scale)
            col_results.append(float(bta * sigm))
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


_TVPCAPM_CLS = None


def _get_tvpcapm_cls():
    global _TVPCAPM_CLS
    if _TVPCAPM_CLS is not None:
        return _TVPCAPM_CLS

    from statsmodels.tsa.statespace.mlemodel import MLEModel

    class TVPCAPM(MLEModel):
        r"""
        Time-Varying Parameter CAPM State-Space Model.

        Observation Equation:
            y_t = alpha_t + beta_t * x_t + e_t,  e_t ~ N(0, sigma_obs^2)

        State Equations:
            alpha_t = alpha_{t-1} + n_{alpha, t},  n_t ~ N(0, sigma_alpha^2)
            beta_t = beta_{t-1} + n_{beta, t},      n_t ~ N(0, sigma_beta^2)
        """

        def __init__(self, endog, exog):
            super().__init__(endog, k_states=2, initialization="diffuse")
            self.exog = exog
            self.ssm["design"] = exog.values.T[np.newaxis, :, :]
            self.ssm["transition"] = np.eye(2)
            self.ssm["selection"] = np.eye(2)

        @property
        def param_names(self):
            return ["var.obs", "var.alpha", "var.beta"]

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
            self.ssm["obs_cov", 0, 0] = params[0]
            self.ssm["state_cov", 0, 0] = params[1]
            self.ssm["state_cov", 1, 1] = params[2]

    _TVPCAPM_CLS = TVPCAPM
    return _TVPCAPM_CLS


def _fit_single_asset_kalman(col_a, col_b, y, x, kalman_method, limit_blas_threads=False, **kwargs):
    """Worker function to fit a single asset-benchmark pair via Kalman Filter."""
    from contextlib import nullcontext

    aligned = pd.concat([y, x], axis=1).dropna()
    if len(aligned) < 3:
        idx = aligned.index
        return col_a, col_b, pd.DataFrame(
            {"alpha": np.nan, "beta": np.nan, "alpha_se": np.nan, "beta_se": np.nan},
            index=idx,
        )

    thread_ctx = nullcontext()
    if limit_blas_threads:
        try:
            from threadpoolctl import threadpool_limits

            thread_ctx = threadpool_limits(limits=1)
        except ImportError:
            pass

    tvp_cls = _get_tvpcapm_cls()
    exog = pd.DataFrame({"const": 1.0, "market": aligned.iloc[:, 1]})
    with thread_ctx:
        model = tvp_cls(aligned.iloc[:, 0].values, exog)
        try:
            results = model.fit(disp=False, method="lbfgs", maxiter=200)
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
        except Exception as exc:
            import statsmodels.api as sm

            warnings.warn(
                f"Kalman filter failed for ({col_a}, {col_b}): {exc}. Falling back to static OLS.",
                RuntimeWarning,
                stacklevel=2,
            )
            x_ols = sm.add_constant(aligned.iloc[:, 1])
            ols_res = sm.OLS(aligned.iloc[:, 0], x_ols).fit()
            alpha = np.full(len(aligned), ols_res.params.iloc[0])
            beta = np.full(len(aligned), ols_res.params.iloc[1])
            alpha_se = np.full(len(aligned), ols_res.bse.iloc[0])
            beta_se = np.full(len(aligned), ols_res.bse.iloc[1])

    df_res = pd.DataFrame(
        {"alpha": alpha, "beta": beta, "alpha_se": alpha_se, "beta_se": beta_se},
        index=aligned.index,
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
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        _fit_single_asset_kalman,
                        col_a, col_b, y, x, kalman_method, True, **kwargs
                    )
                    for col_a, col_b, y, x in tasks
                ]
                for fut in concurrent.futures.as_completed(futures):
                    col_a, col_b, df_res = fut.result()
                    if col_b not in results_map:
                        results_map[col_b] = {}
                    results_map[col_b][col_a] = df_res
        else:
            for col_a, col_b, y, x in tasks:
                _, _, df_res = _fit_single_asset_kalman(col_a, col_b, y, x, kalman_method, False, **kwargs)
                if col_b not in results_map:
                    results_map[col_b] = {}
                results_map[col_b][col_a] = df_res

        if is_ra_series and is_rb_series:
            return results_map[Rb_df.columns[0]][Ra_df.columns[0]]

        if is_rb_series:
            return results_map[Rb_df.columns[0]]

        return results_map


def capm_cml_slope(
    Rb: pd.Series | pd.DataFrame, Rf: float | pd.Series | pd.DataFrame = 0.0
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate the slope of the Capital Market Line (CML).
    The slope of the CML is the Sharpe Ratio of the benchmark portfolio.
    """
    xR = return_excess(Rb, Rf)
    num = xR.mean()
    den = xR.std()
    if isinstance(num, (pd.Series, pd.DataFrame)) or isinstance(den, (pd.Series, pd.DataFrame)):
        return num / den
    if den == 0:
        if num > 0:
            return float("inf")
        if num < 0:
            return float("-inf")
        return float("nan")
    return float(num / den)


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
sfm_alpha = capm_alpha
sfm_jensen_alpha = jensen_alpha
sfm_dynamic = capm_dynamic


def selectivity(
    Ra: pd.Series | pd.DataFrame,
    Rb: pd.Series | pd.DataFrame,
    Rf: float | pd.Series | pd.DataFrame = 0,
    scale: int | None = None,
) -> float | pd.Series | pd.DataFrame:
    r"""
    Calculate Selectivity of the return distribution (equivalent to Jensen's Alpha).
    """
    return jensen_alpha(Ra, Rb, Rf=Rf, scale=scale)


