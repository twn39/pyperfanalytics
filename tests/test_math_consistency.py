"""Mathematical consistency tests across core pyperfanalytics algorithms.

Organized around five axiom groups:
1. Homogeneity, translation equivariance, and scale-invariant degenerate guards
2. Euler decomposition and finite-difference gradients
3. Self-benchmark, duality, and cross-function algebraic identities
4. Alignment, conservation laws, and input container contracts
5. Higher-order tensor symmetry and roundtrip invariants
"""

import numpy as np
import pandas as pd
import pytest

import pyperfanalytics as pa


@pytest.fixture(scope="module")
def managers():
    return pa.load_managers()


# ---------------------------------------------------------------------------
# 1. Homogeneity, translation equivariance, and scale-invariant guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn",
    [
        pa.var_historical,
        pa.var_gaussian,
        pa.var_modified,
        pa.es_historical,
        pa.es_gaussian,
        pa.es_modified,
    ],
)
def test_risk_homogeneity_and_translation(managers, fn):
    s = managers["HAM1"].dropna()
    lam = 2.75
    shift = 0.015
    base = fn(s, p=0.95)
    assert fn(s * lam, p=0.95) == pytest.approx(lam * base, rel=1e-12, abs=1e-14)
    assert fn(s + shift, p=0.95) == pytest.approx(base - shift, rel=1e-12, abs=1e-14)


def test_downside_upside_decomposition_and_put_call_parity(managers):
    s = managers["HAM1"].dropna()
    mar = 0.005
    dd = pa.downside_deviation(s, MAR=mar, method="full")
    ur = pa.upside_risk(s, MAR=mar, method="full", stat="risk")
    assert dd**2 + ur**2 == pytest.approx(float(np.mean((s - mar) ** 2)), abs=1e-14)

    up = pa.upside_potential(s, MAR=mar)
    dp = pa.downside_potential(s, MAR=mar)
    assert up - dp == pytest.approx(float(s.mean()) - mar, abs=1e-14)


@pytest.mark.parametrize("val", [0.0, 0.01, -0.003, 1e-12, 1e6])
def test_constant_series_degenerate_guards(val):
    s = pd.Series([val] * 25)
    for meth in ("moment", "fisher", "sample"):
        assert np.isnan(pa.skewness(s, method=meth))
    for meth in ("excess", "moment", "fisher", "sample", "sample_excess"):
        assert np.isnan(pa.kurtosis(s, method=meth))
    assert np.isnan(pa.hurst_index(s))


def test_small_scale_non_constant_moments_preserved():
    base = pd.Series([1.0, 2.0, 3.0, 5.0, 8.0, 13.0])
    tiny = base * 1e-16
    assert pa.skewness(tiny, method="moment") == pytest.approx(pa.skewness(base, method="moment"), rel=1e-10)
    assert pa.kurtosis(tiny, method="excess") == pytest.approx(pa.kurtosis(base, method="excess"), rel=1e-10)


# ---------------------------------------------------------------------------
# 2. Euler decomposition and finite-difference gradients
# ---------------------------------------------------------------------------


def test_portfolio_moments_euler_and_finite_diff(managers):
    df = managers[["HAM1", "HAM2", "HAM3", "HAM4"]].dropna()
    w = np.array([0.4, 0.3, 0.2, 0.1])
    rp = df @ w

    m2 = pa.m2_mm(df) if hasattr(pa, "m2_mm") else df.cov(ddof=0).to_numpy()
    m3 = pa.m3_mm(df)
    m4 = pa.m4_mm(df)

    for order, pm_fn, dpm_fn, mat in [
        (2, pa.portm2, pa.derportm2, m2),
        (3, pa.portm3, pa.derportm3, m3),
        (4, pa.portm4, pa.derportm4, m4),
    ]:
        val = pm_fn(w, mat)
        grad = dpm_fn(w, mat)
        assert val == pytest.approx(pa.centered_moment(rp, order), abs=1e-14)
        assert float(w @ grad) == pytest.approx(order * val, abs=1e-14)

        eps = 1e-6
        fd = np.zeros_like(w)
        for i in range(len(w)):
            e = np.zeros_like(w)
            e[i] = eps
            fd[i] = (pm_fn(w + e, mat) - pm_fn(w - e, mat)) / (2 * eps)
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-10)


def test_es_historical_single_component_parity_and_zero_weight_marginal():
    rng = np.random.default_rng(42)
    idx = pd.date_range("2020-01-31", periods=21, freq="ME")
    df = pd.DataFrame(rng.normal(0.005, 0.04, size=(21, 3)), index=idx, columns=["A", "B", "C"])
    w = np.array([0.5, 0.5, 0.0])

    single = pa.es_historical(df, p=0.95, weights=w, portfolio_method="single")
    comp = pa.es_historical(df, p=0.95, weights=w, portfolio_method="component")
    assert comp["hES"] == pytest.approx(single, abs=1e-14)
    assert comp["contribution"].sum() == pytest.approx(comp["hES"], abs=1e-14)

    marg_es = pa.es_historical(df, p=0.95, weights=w, portfolio_method="marginal")
    marg_var = pa.var_historical(df, p=0.95, weights=w, portfolio_method="marginal")
    assert np.isfinite(marg_es).all() and marg_es["C"] == 0.0
    assert np.isfinite(marg_var).all() and marg_var["C"] == 0.0


# ---------------------------------------------------------------------------
# 3. Self-benchmark, duality, and algebraic identities
# ---------------------------------------------------------------------------


def test_specific_risk_noiseless_capm_zero(managers):
    rb = managers["SP500 TR"].dropna()
    rf = managers["US 3m TR"].reindex(rb.index)
    ra = rf + 0.005 + 1.35 * (rb - rf)
    spec = pa.specific_risk(ra, rb, Rf=rf)
    assert np.isfinite(spec)
    assert spec == pytest.approx(0.0, abs=1e-12)

    ham1 = managers["HAM1"].reindex(rb.index)
    assert pa.total_risk(ham1, rb, Rf=rf) == pytest.approx(
        pa.sd_annualized(pa.return_excess(ham1, rf), scale=12), abs=1e-12
    )


def test_capm_epsilon_jensen_alpha_and_cml_identities(managers):
    ra = managers["HAM1"].dropna()
    rb = managers["SP500 TR"].dropna()
    rf = managers["US 3m TR"].dropna()

    alpha_ann = (1.0 + pa.capm_alpha(ra, rb, Rf=rf)) ** 12 - 1.0
    j_alpha = pa.jensen_alpha(ra, rb, Rf=rf, scale=12)
    eps = pa.capm_epsilon(ra, rb, Rf=rf, scale=12)
    assert eps == pytest.approx(j_alpha - alpha_ann, abs=1e-13)

    assert pa.capm_cml(rb, rb, Rf=rf) == pytest.approx(float(rb.mean()), abs=1e-14)
    rb_slice = rb.iloc[24:]
    assert pa.capm_cml(rb_slice, rb, Rf=rf) == pytest.approx(float(rb_slice.mean()), abs=1e-14)


def test_cdar_self_benchmark_all_modes(managers):
    s = managers["HAM1"].dropna()
    for t in (None, "average", "max"):
        for geom in (True, False):
            assert pa.cdar_beta(s, s, p=0.95, type=t, geometric=geom) == pytest.approx(1.0, abs=1e-12)
            assert pa.cdar_alpha(s, s, p=0.95, type=t, geometric=geom) == pytest.approx(0.0, abs=1e-12)


def test_ratio_duality_and_ordering(managers):
    s = managers["HAM1"].dropna()
    rb = managers["SP500 TR"].reindex(s.index)
    mar = 0.002

    assert pa.semi_deviation(s) ** 2 == pytest.approx(pa.semi_variance(s), abs=1e-14)
    assert pa.omega_sharpe_ratio(s, MAR=mar) == pytest.approx(pa.omega_ratio(s, L=mar) - 1.0, abs=1e-12)
    assert pa.kappa(s, MAR=mar, l=1) == pytest.approx(pa.omega_ratio(s, L=mar) - 1.0, abs=1e-12)
    assert pa.kappa(s, MAR=mar, l=2) == pytest.approx(pa.sortino_ratio(s, MAR=mar), abs=1e-12)
    assert pa.bernardo_ledoit_ratio(s) == pytest.approx(pa.omega_ratio(s, L=0.0), abs=1e-12)
    assert pa.pain_index(s) <= pa.ulcer_index(s) <= pa.max_drawdown(s)
    assert pa.m2_sortino(rb, rb, MAR=mar) == pytest.approx(pa.return_annualized(rb, scale=12), abs=1e-12)

    # Prospect ratio must be invariant to leading NaNs (Watanabe 2006)
    s_with_nan = pd.concat([pd.Series([np.nan, np.nan]), s.reset_index(drop=True)])
    assert pa.prospect_ratio(s_with_nan, MAR=mar) == pytest.approx(pa.prospect_ratio(s, MAR=mar), abs=1e-13)

    # Gaussian VaR/ES single-series vs weighted portfolio consistency (unified ddof=1)
    df4 = managers[["HAM1", "HAM2", "HAM3", "HAM4"]].dropna()
    w = np.array([0.4, 0.3, 0.2, 0.1])
    assert pa.var_gaussian(df4 @ w, p=0.95) == pytest.approx(
        pa.var_gaussian(df4, p=0.95, weights=w, portfolio_method="component")["gVaR"], abs=1e-14
    )
    assert pa.es_gaussian(df4 @ w, p=0.95) == pytest.approx(
        pa.es_gaussian(df4, p=0.95, weights=w, portfolio_method="component")["gES"], abs=1e-14
    )

    psr = pa.prob_sharpe_ratio(s, refSR=0.05)
    min_trl = pa.min_track_record(s, refSR=0.05, p=psr)
    assert min_trl["min_TRL"] == pytest.approx(len(s), abs=1e-10)


def test_sharpe_ratio_annualize_contract(managers):
    s = managers["HAM1"].dropna()
    sr_per = pa.sharpe_ratio(s, FUN="SemiSD", annualize=False, geometric=False)
    sr_ann = pa.sharpe_ratio(s, FUN="SemiSD", annualize=True, scale=12, geometric=False)
    assert sr_ann == pytest.approx(sr_per * np.sqrt(12), rel=1e-12)

    with pytest.raises(ValueError, match="VaR"):
        pa.sharpe_ratio(s, FUN="VaR", annualize=True)
    with pytest.raises(ValueError, match="ES"):
        pa.sharpe_ratio(s, FUN="ES", annualize=True)


def test_rachev_and_burke_contracts(managers):
    s = managers["HAM1"].dropna()
    assert pa.rachev_ratio(s, rf=0.005) == pytest.approx(pa.rachev_ratio(s - 0.005, rf=0.0), abs=1e-13)
    assert pa.rachev_ratio(-s, alpha=0.1, beta=0.15) == pytest.approx(
        1.0 / pa.rachev_ratio(s, alpha=0.15, beta=0.1), abs=1e-13
    )

    idx = pd.date_range("2020-01-31", periods=6, freq="ME")
    start_down = pd.Series([-0.10, 0.05, 0.05, 0.05, 0.05, 0.05], index=idx)
    assert np.isfinite(pa.burke_ratio(start_down, scale=12))

    rf_per = 0.002
    rf_ann = (1 + rf_per) ** 12 - 1
    b0 = pa.burke_ratio(s, Rf=0.0, scale=12)
    brf = pa.burke_ratio(s, Rf=rf_per, scale=12)
    rp = pa.return_annualized(s, scale=12, geometric=True)
    assert brf / b0 == pytest.approx((rp - rf_ann) / rp, rel=1e-12)


# ---------------------------------------------------------------------------
# 4. Alignment, conservation laws, and container contracts
# ---------------------------------------------------------------------------


def test_return_excess_and_dataframe_rf_contracts(managers):
    idx = pd.date_range("2020-01-31", periods=12, freq="ME")
    r_unnamed = pd.Series(np.linspace(0.01, 0.02, 12), index=idx)
    rf_unnamed = pd.Series([0.001] * 12, index=idx)
    np.testing.assert_allclose(pa.return_excess(r_unnamed, rf_unnamed).to_numpy(), (r_unnamed - rf_unnamed).to_numpy())

    r_same = r_unnamed.rename("X")
    rf_same = rf_unnamed.rename("X")
    np.testing.assert_allclose(pa.return_excess(r_same, rf_same).to_numpy(), (r_same - rf_same).to_numpy())

    df_same = pd.DataFrame({"X": r_unnamed, "Y": r_unnamed * 2}, index=idx)
    res_df = pa.return_excess(df_same, rf_same)
    assert res_df.shape == df_same.shape

    ham = managers[["HAM1", "HAM3", "HAM4"]].dropna()
    sp = managers["SP500 TR"].reindex(ham.index)
    rf_s = managers["US 3m TR"].reindex(ham.index)
    rf_df = rf_s.to_frame()

    for fn in (pa.jensen_alpha, pa.appraisal_ratio, pa.selectivity, pa.capm_epsilon):
        pd.testing.assert_series_equal(fn(ham, sp, Rf=rf_s), fn(ham, sp, Rf=rf_df))

    for fn in (pa.martin_ratio, pa.pain_ratio, pa.burke_ratio):
        pd.testing.assert_series_equal(fn(ham, Rf=rf_s), fn(ham, Rf=rf_df))

    pd.testing.assert_frame_equal(
        pa.table_annualized_returns(ham, Rf=rf_s),
        pa.table_annualized_returns(ham, Rf=rf_df),
    )

    # Shorter Rf index must not raise KeyError
    rf_short = rf_s.iloc[10:]
    assert np.isfinite(pa.jensen_alpha(ham["HAM1"], sp, Rf=rf_short))
    assert np.isfinite(pa.capm_epsilon(ham["HAM1"], sp, Rf=rf_short))


def test_date_alignment_and_return_relative_consistency(managers):
    ham1 = managers["HAM1"].dropna()
    sp = managers["SP500 TR"].dropna()
    sp_short = sp.iloc[24:]

    assert pa.treynor_ratio(ham1, sp_short) == pytest.approx(pa.treynor_ratio(ham1.iloc[24:], sp_short), abs=1e-13)
    assert pa.m_squared_excess(sp_short, sp) == pytest.approx(0.0, abs=1e-13)

    rf_short = managers["US 3m TR"].dropna().iloc[24:]
    assert pa.kelly_ratio(ham1, Rf=rf_short) == pytest.approx(pa.kelly_ratio(ham1.iloc[24:], Rf=rf_short), abs=1e-13)

    ra_df = managers[["HAM1", "HAM3"]].iloc[10:40]
    rb_df = managers[["SP500 TR", "US 10Y TR"]].iloc[20:50]
    fast = pa.return_relative(ra_df, rb_df)
    ra_with_nan = ra_df.copy()
    ra_with_nan.iloc[0, 0] = np.nan  # outside intersection (index 10 < 20), triggers slow path
    slow = pa.return_relative(ra_with_nan, rb_df)
    assert list(fast.columns) == list(slow.columns)
    pd.testing.assert_frame_equal(fast, slow, check_freq=False)


def test_arithmetic_portfolio_costs_residual_and_period_gaps(managers):
    sub = managers[["HAM1", "HAM3", "HAM4"]].dropna().iloc[:36]
    w = [0.4, 0.4, 0.2]

    res0 = pa.return_portfolio(sub, weights=w, geometric=False, rebalance_on="quarters", verbose=True, rebal_cost=0.0)
    res_c = pa.return_portfolio(sub, weights=w, geometric=False, rebalance_on="quarters", verbose=True, rebal_cost=0.01)
    assert (res_c["returns"] <= res0["returns"] + 1e-15).all()
    assert res_c["returns"].sum() < res0["returns"].sum()
    np.testing.assert_allclose(res_c["contribution"].sum(axis=1).to_numpy(), res_c["returns"].to_numpy(), atol=1e-14)

    with pytest.warns(UserWarning, match="do not sum up to 1"):
        res_half = pa.return_portfolio(sub, weights=[0.2, 0.2, 0.1], geometric=False, verbose=True)
    assert "Residual" in res_half["BOP.Weight"].columns
    np.testing.assert_allclose(res_half["BOP.Weight"].sum(axis=1).to_numpy(), 1.0, atol=1e-14)

    # Period contributions with an empty missing year must not raise IndexError
    gapped = pd.concat([sub.iloc[:12], sub.iloc[24:]])
    contrib = pa.return_portfolio(gapped, weights=w, rebalance_on="months", verbose=True)["contribution"]
    yearly = pa.to_period_contributions(contrib, period="years")
    assert len(yearly) == 2


def test_level_calculate_partial_nan_and_tables_contracts(managers):
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    df = pd.DataFrame({"A": [np.nan, 0.1, 0.2], "B": [0.05, 0.1, 0.2]}, index=idx)
    lvl = pa.level_calculate(df, seed_value=1.0, initial=True, method="discrete")
    assert lvl.iloc[0]["A"] == pytest.approx(1.0)
    assert lvl.iloc[0]["B"] == pytest.approx(1.0)
    assert lvl.iloc[1]["B"] == pytest.approx(1.05)

    lvl_diff = pa.level_calculate(df.fillna(0.0), seed_value=10.0, initial=True, method="diff")
    lvl_difference = pa.level_calculate(df.fillna(0.0), seed_value=10.0, initial=True, method="difference")
    pd.testing.assert_frame_equal(lvl_diff, lvl_difference)

    # table_capm Beta- matches capm_beta_bear even with exact 0.0 benchmark return
    ra = managers["HAM1"].dropna().copy()
    rb = managers["SP500 TR"].reindex(ra.index).copy()
    rb.iloc[0] = 0.0
    tab = pa.table_capm(ra, rb, scale=12)
    assert tab.loc["Beta-"].iloc[0] == pytest.approx(round(pa.capm_beta_bear(ra, rb), 4), abs=1e-4)

    # table_rolling_periods custom funcs default labels
    roll = pa.table_rolling_periods(managers[["HAM1"]], periods=[12], funcs=["return_annualized", "sharpe_ratio"])
    assert any("return_annualized" in lbl for lbl in roll.index)
    assert any("sharpe_ratio" in lbl for lbl in roll.index)

    # Container shape parity for (Series, multi-column DataFrame)
    rb_multi = managers[["SP500 TR", "US 10Y TR"]].dropna()
    assert isinstance(pa.fama_beta(ra, rb_multi), pd.DataFrame)
    assert isinstance(pa.systematic_risk(ra, rb_multi), pd.DataFrame)


# ---------------------------------------------------------------------------
# 5. Higher-order tensor roundtrip and symmetry
# ---------------------------------------------------------------------------


def test_comoment_tensor_roundtrip_and_symmetry(managers):
    df = managers[["HAM1", "HAM2", "HAM3", "HAM4"]].dropna()
    n = df.shape[1]

    m3 = pa.m3_mm(df, as_mat=True)
    np.testing.assert_allclose(pa.m3_vec2mat(pa.m3_mat2vec(m3, n), n), m3, atol=1e-18)
    t3 = m3.reshape(n, n, n)
    for perm in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):
        np.testing.assert_allclose(t3, np.transpose(t3, perm), atol=1e-18)

    m4 = pa.m4_mm(df, as_mat=True)
    np.testing.assert_allclose(pa.m4_vec2mat(pa.m4_mat2vec(m4, n), n), m4, atol=1e-18)
    t4 = m4.reshape(n, n, n, n)
    for perm in ((0, 1, 3, 2), (1, 0, 2, 3), (3, 2, 1, 0)):
        np.testing.assert_allclose(t4, np.transpose(t4, perm), atol=1e-18)

    # CC structured & 1F/CC shrinkage scale homogeneity and column-permutation invariance
    f = managers["SP500 TR"].reindex(df.index)
    lam = 3.5
    col_perm = [2, 0, 3, 1]
    np.testing.assert_allclose(pa.m4_struct(df * lam, "CC"), (lam**4) * pa.m4_struct(df, "CC"), rtol=1e-12)
    for fn, kw in [
        (pa.m3_shrink, {"targets": 4, "as_mat": False}),
        (pa.m4_shrink, {"targets": 3, "f": f, "as_mat": False}),
        (pa.m4_shrink, {"targets": 4, "as_mat": False}),
    ]:
        r_base = fn(df, **kw)
        kw_scaled = {**kw, "f": f * lam} if "f" in kw else kw
        r_scaled = fn(df * lam, **kw_scaled)
        r_perm = fn(df.iloc[:, col_perm], **kw)
        assert r_base["lambda"][0] == pytest.approx(r_scaled["lambda"][0], abs=1e-12)
        assert r_base["lambda"][0] == pytest.approx(r_perm["lambda"][0], abs=1e-12)


def test_public_alias_contracts_and_scalar_return_types(managers):
    assert pa.sfm_cml is pa.capm_cml
    assert pa.sfm_cml_slope is pa.capm_cml_slope
    assert pa.sfm_epsilon is pa.capm_epsilon
    assert pa.sfm_risk_premium is pa.capm_risk_premium
    assert pa.sfm_sml_slope is pa.capm_sml_slope
    assert pa.table_monthly_returns is pa.table_stats

    ra = managers["HAM1"].dropna()
    rb = managers["SP500 TR"].reindex(ra.index)
    for val in (
        pa.specific_risk(ra, rb),
        pa.total_risk(ra, rb),
        pa.capm_alpha(ra, rb),
        pa.jensen_alpha(ra, rb),
        pa.capm_cml(ra, rb),
        pa.capm_epsilon(ra, rb),
        pa.active_premium(ra, rb),
        pa.up_down_ratios(ra, rb),
        pa.modigliani(ra, rb),
        pa.tracking_error(ra, rb),
    ):
        assert type(val) is float


def test_weekly_and_monthly_contributions_conservation():
    # Daily asset contributions with an intentional multi-week gap
    idx = pd.bdate_range("2024-01-02", "2024-01-19").append(pd.bdate_range("2024-03-04", "2024-03-29"))
    rng = np.random.default_rng(7)
    contrib = pd.DataFrame(rng.normal(0.0005, 0.004, size=(len(idx), 2)), index=idx, columns=["A", "B"])

    weekly = pa.to_weekly_contributions(contrib)
    monthly = pa.to_monthly_contributions(contrib)

    assert not weekly.empty
    assert not monthly.empty
    total_daily_wealth = float((1.0 + contrib.sum(axis=1)).prod())
    assert float((1.0 + weekly["Portfolio Return"]).prod()) == pytest.approx(total_daily_wealth, rel=1e-12)
    assert float((1.0 + monthly["Portfolio Return"]).prod()) == pytest.approx(total_daily_wealth, rel=1e-12)
    np.testing.assert_allclose(weekly[["A", "B"]].sum(axis=1), weekly["Portfolio Return"], rtol=1e-12)
    np.testing.assert_allclose(monthly[["A", "B"]].sum(axis=1), monthly["Portfolio Return"], rtol=1e-12)

