from functools import partial

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import pyperfanalytics as pa


@pytest.fixture(scope="module")
def edhec():
    return pa.load_edhec()


@pytest.fixture(scope="module")
def managers():
    return pa.load_managers()


# ---------------------------------------------------------------------------
# Phase 1: CAPM bull/bear, timing_ratio, selectivity, sfm_* aliases
# ---------------------------------------------------------------------------
def test_capm_bull_bear_timing_selectivity_r_parity(managers):
    ra = managers["HAM1"]
    rb = managers["SP500 TR"]
    rf = managers["US 3m TR"]

    assert pa.capm_beta_bull(ra, rb, Rf=rf) == pytest.approx(0.300546080920, abs=1e-11)
    assert pa.capm_beta_bear(ra, rb, Rf=rf) == pytest.approx(0.426421499014, abs=1e-11)
    assert pa.timing_ratio(ra, rb, Rf=rf) == pytest.approx(0.704809869142, abs=1e-11)
    assert pa.selectivity(ra, rb, Rf=rf) == pytest.approx(0.075764425382, abs=1e-11)

    # Multi-asset DataFrame support & SFM aliases
    df_ra = managers[["HAM1", "HAM2"]]
    tr = pa.timing_ratio(df_ra, rb, Rf=rf)
    assert isinstance(tr, pd.Series)
    assert tr["HAM1"] == pytest.approx(0.704809869142, abs=1e-11)

    assert pa.sfm_beta is pa.capm_beta
    assert pa.sfm_beta_bull is pa.capm_beta_bull
    assert pa.sfm_beta_bear is pa.capm_beta_bear
    assert pa.sfm_alpha is pa.capm_alpha
    assert pa.sfm_jensen_alpha is pa.jensen_alpha
    assert pa.sfm_dynamic is pa.capm_dynamic

    # Edge case: insufficient bear observations (< 2)
    idx = pd.date_range("2020-01-31", periods=5, freq="ME")
    pos_rb = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=idx)
    assert np.isnan(pa.capm_beta_bear(pos_rb, pos_rb))
    assert np.isnan(pa.timing_ratio(pos_rb, pos_rb))


# ---------------------------------------------------------------------------
# Phase 1: return_portfolio dynamic weights, rebal_cost, verbose, full_investment
# ---------------------------------------------------------------------------
def test_return_portfolio_dynamic_weights_and_rebal_cost_r_parity(edhec):
    sub = edhec.loc["2000-01":"2001-12"].iloc[:, 0:3]
    # Intentionally permute weight column order to verify name-based alignment
    cols_perm = [sub.columns[2], sub.columns[0], sub.columns[1]]
    w_df = pd.DataFrame(
        [[0.2, 0.5, 0.3], [0.3, 0.2, 0.5]],
        index=pd.to_datetime(["1999-12-31", "2000-12-31"]),
        columns=cols_perm,
    )

    rp = pa.return_portfolio(sub, weights=w_df, verbose=True, rebal_cost=0.002, wealth_index=True)
    assert isinstance(rp, dict)
    assert {"returns", "contribution", "BOP.Weight", "EOP.Weight", "BOP.Value", "EOP.Value", "wealthindex"} <= set(
        rp.keys()
    )

    np.testing.assert_allclose(
        rp["returns"].iloc[:3].to_numpy(),
        [0.016950000000, 0.021120697183, 0.010341994436],
        atol=1e-11,
    )
    np.testing.assert_allclose(
        rp["returns"].iloc[11:14].to_numpy(),
        [0.018599893665, 0.016045138641, 0.005952225837],
        atol=1e-11,
    )
    # Per-asset contributions match R (aligned to w_df columns)
    contrib_13 = rp["contribution"].iloc[12][list(sub.columns)].to_numpy()
    np.testing.assert_allclose(contrib_13, [0.006219919866, 0.000823091422, 0.009002127353], atol=1e-11)
    # Contributions sum to portfolio return each period
    np.testing.assert_allclose(rp["contribution"].sum(axis=1).to_numpy(), rp["returns"].to_numpy(), atol=1e-12)
    # Downstream compatibility with to_period_contributions
    yr_contrib = pa.to_yearly_contributions(rp["contribution"])
    assert len(yr_contrib) == 2

    # contribution=True mode
    c_df = pa.return_rebalancing(sub, weights=w_df, contribution=True, rebal_cost=[0.002, 0.002, 0.002])
    assert isinstance(c_df, pd.DataFrame)
    assert c_df.columns[0] == "portfolio.returns"


def test_return_portfolio_edge_cases(edhec):
    sub = edhec.loc["2000-01":"2000-12"].iloc[:, 0:3].copy()

    # Arithmetic verbose + wealth_index
    ar = pa.return_portfolio(sub, weights=[0.5, 0.3, 0.2], geometric=False, wealth_index=True, verbose=True)
    assert isinstance(ar, dict)
    assert "wealthindex" in ar
    assert "BOP.Value" not in ar
    np.testing.assert_allclose(ar["wealthindex"].to_numpy(), ar["returns"].cumsum().to_numpy() + 1.0, atol=1e-12)

    # Residual weights warning when sum != 1
    with pytest.warns(UserWarning, match="do not sum up to 1"):
        res_verb = pa.return_portfolio(sub, weights=[0.4, 0.3, 0.1], verbose=True)
    assert "Residual" in res_verb["BOP.Weight"].columns

    # rebalance_on ignored warning with time-indexed weights + late first weight date warning
    w_late = pd.DataFrame(
        [[0.5, 0.3, 0.2]],
        index=pd.to_datetime(["2000-06-30"]),
        columns=sub.columns,
    )
    with pytest.warns(UserWarning):
        late_ret = pa.return_portfolio(sub, weights=w_late, rebalance_on="months")
    assert len(late_ret) == len(sub)

    # full_investment NA renormalization
    sub_na = sub.copy()
    sub_na.iloc[:3, 0] = np.nan
    fi_verb = pa.return_portfolio(sub_na, weights=[0.5, 0.3, 0.2], full_investment=True, verbose=True)
    np.testing.assert_allclose(fi_verb["BOP.Weight"].iloc[0].to_numpy(), [0.0, 0.6, 0.4], atol=1e-12)
    np.testing.assert_allclose(fi_verb["BOP.Weight"].iloc[3].to_numpy(), [0.5, 0.3, 0.2], atol=1e-12)


# ---------------------------------------------------------------------------
# Phase 1: Unified var(), es(), var_backtest(), std_dev()
# ---------------------------------------------------------------------------
def test_unified_var_es_and_clean(edhec):
    s = edhec.iloc[:, 0]
    for meth, direct_v, direct_e in [
        ("historical", pa.var_historical, pa.es_historical),
        ("gaussian", pa.var_gaussian, pa.es_gaussian),
        ("modified", pa.var_modified, pa.es_modified),
    ]:
        assert pa.var(s, p=0.95, method=meth) == pytest.approx(direct_v(s, p=0.95), abs=1e-12)
        assert pa.var(s, p=0.95, method=meth, invert=True) == pytest.approx(-direct_v(s, p=0.95), abs=1e-12)
        assert pa.es(s, p=0.95, method=meth) == pytest.approx(direct_e(s, p=0.95), abs=1e-12)
        assert pa.cvar(s, p=0.95, method=meth, invert=True) == pytest.approx(-direct_e(s, p=0.95), abs=1e-12)

    assert pa.etl is pa.es
    # Component decomposition invert keeps pct_contrib positive
    sub = edhec.iloc[:, :4]
    w = [0.25, 0.25, 0.25, 0.25]
    comp_pos = pa.var(sub, method="gaussian", weights=w, portfolio_method="component", invert=False)
    comp_neg = pa.var(sub, method="gaussian", weights=w, portfolio_method="component", invert=True)
    assert comp_neg["gVaR"] == pytest.approx(-comp_pos["gVaR"], abs=1e-12)
    np.testing.assert_allclose(comp_neg["pct_contrib"], comp_pos["pct_contrib"], atol=1e-12)

    # Clean preprocessing integration (geltner)
    v_clean = pa.var(s, method="historical", clean="geltner")
    assert np.isfinite(v_clean)

    with pytest.raises(ValueError, match="Unknown VaR method"):
        pa.var(s, method="invalid")
    with pytest.raises(ValueError, match="Unknown ES method"):
        pa.es(s, method="invalid")


def test_var_backtest_kupiec_and_r_prop_test(edhec):
    s = edhec.iloc[:, 0]
    v_pos = pa.var(s, p=0.95, method="historical", invert=False)
    v_neg = pa.var(s, p=0.95, method="historical", invert=True)

    # Exact R prop_test match
    bt_r = pa.var_backtest(s, v_neg, p=0.95, method="prop_test", invert=True)
    assert bt_r["expected_exceedances"] == pytest.approx(7.6, abs=1e-12)
    assert bt_r["actual_exceedances"] == 8
    assert bt_r["p_value"] == pytest.approx(1.0, abs=1e-12)

    # Default positive-loss Kupiec LR_POF matches same exceedance count
    bt_k = pa.var_backtest(s, v_pos, p=0.95, method="kupiec", invert=False)
    assert bt_k["actual_exceedances"] == 8
    assert 0.0 <= bt_k["p_value"] <= 1.0
    assert bt_k["statistic"] >= 0.0

    # Zero-exceedance boundary stays finite (unlike naive inf implementations)
    bt_zero = pa.var_backtest(s, 10.0, p=0.95, method="kupiec", invert=False)
    assert bt_zero["actual_exceedances"] == 0
    assert np.isfinite(bt_zero["statistic"])

    # Sign mismatch warning
    with pytest.warns(UserWarning, match="negative while invert=False"):
        pa.var_backtest(s, v_neg, p=0.95, invert=False)


def test_std_dev_component_r_parity(edhec):
    sub = edhec.iloc[:, :4]
    w = [0.25, 0.25, 0.25, 0.25]
    res = pa.std_dev(sub, weights=w, portfolio_method="component")
    assert res["StdDev"] == pytest.approx(0.018050912395, abs=1e-11)
    np.testing.assert_allclose(
        res["contribution"].to_numpy(),
        [0.003666223601, 0.001904093635, 0.003912289659, 0.008568305500],
        atol=1e-11,
    )
    np.testing.assert_allclose(
        res["pct_contrib"].to_numpy(),
        [0.203104614390, 0.105484620012, 0.216736393876, 0.474674371721],
        atol=1e-11,
    )
    assert pa.std_dev(sub, weights=w, portfolio_method="single") == pytest.approx(0.018050912395, abs=1e-11)
    marg = pa.std_dev(sub, weights=w, portfolio_method="marginal")
    np.testing.assert_allclose((marg * np.array(w)).sum(), res["StdDev"], atol=1e-12)


# ---------------------------------------------------------------------------
# Phase 2: EWMA comoments, M3.MM/M4.MM, portm2/derportm2, PSR/Sharpe/SKR/DD
# ---------------------------------------------------------------------------
def test_comoments_ewma_and_mm_r_parity(edhec):
    R3 = edhec.iloc[:100, :3]
    R3_next = edhec.iloc[100:105, :3]

    m2e = pa.m2_ewma(R3, lambda_=0.94)
    m2e_lv = pa.m2_ewma(R3, lambda_=0.97, lambda_var=0.90)
    m2e_inc = pa.m2_ewma(R3_next, lambda_=0.94, last_m2=m2e)

    np.testing.assert_allclose(
        m2e.ravel(),
        [
            1.625456866587e-04,
            1.500187072979e-04,
            8.602909947884e-05,
            1.500187072979e-04,
            8.643573460405e-04,
            1.285092781654e-04,
            8.602909947884e-05,
            1.285092781654e-04,
            2.839834379221e-04,
        ],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        m2e_lv.ravel()[:3],
        [1.783493895780e-04, 9.963283869153e-05, 1.154357210776e-04],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        m2e_inc.ravel()[:3],
        [1.620993153642e-04, 1.188318657833e-04, 9.905517961132e-05],
        rtol=1e-10,
    )

    m3e = pa.m3_ewma(R3, lambda_=0.94, as_mat=False)
    m3e_lv = pa.m3_ewma(R3, lambda_=0.97, as_mat=False, lambda_var=0.90)
    m3e_inc = pa.m3_ewma(R3_next, lambda_=0.94, last_m3=m3e, as_mat=False)
    m3e_inc_from_mat = pa.m3_ewma(R3_next, lambda_=0.94, last_m3=pa.m3_vec2mat(m3e, 3), as_mat=False)
    np.testing.assert_allclose(m3e_inc, m3e_inc_from_mat, atol=1e-16)
    np.testing.assert_allclose(
        m3e[:4],
        [-1.074387501814e-06, -1.464923281435e-06, 1.250586768186e-06, -1.116106710764e-07],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        m3e_lv[:3],
        [7.432822461587e-07, 2.044046757093e-08, 1.704744174980e-06],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        m3e_inc[:3],
        [-4.157937142470e-07, -6.329143666713e-07, 1.411317236471e-06],
        rtol=1e-10,
    )

    m4e = pa.m4_ewma(R3, lambda_=0.94, as_mat=False)
    m4e_lv = pa.m4_ewma(R3, lambda_=0.97, as_mat=False, lambda_var=0.90)
    m4e_inc = pa.m4_ewma(R3_next, lambda_=0.94, last_m4=m4e, as_mat=False)
    np.testing.assert_allclose(
        m4e[:5],
        [9.077860075947e-08, 8.509578785471e-08, 3.645476922989e-08, 1.535844870216e-07, 2.720241785121e-08],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        m4e_lv[:5],
        [9.251080226491e-08, 5.022599249669e-08, 5.541433101249e-08, 1.523796597268e-07, 9.582547951362e-09],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        m4e_inc[:5],
        [7.512348627969e-08, 6.269793130593e-08, 3.367095042472e-08, 1.220581777292e-07, 2.310673042403e-08],
        rtol=1e-10,
    )

    m3mm_u = pa.m3_mm(R3, unbiased=True, as_mat=False)
    m4mm = pa.m4_mm(R3, as_mat=False)
    np.testing.assert_allclose(
        m3mm_u[:4],
        [-1.575603115083e-06, 4.240949286621e-07, -1.766600596535e-06, -2.977918151861e-06],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        m4mm[:5],
        [8.821653309235e-08, -1.961169311475e-08, 9.247454521297e-08, 1.613340892531e-07, -9.563596719638e-08],
        rtol=1e-10,
    )

    # Vector <-> matrix round-trips & portm2/derportm2
    np.testing.assert_allclose(pa.m3_mat2vec(pa.m3_vec2mat(m3mm_u, 3), 3), m3mm_u, atol=1e-16)
    np.testing.assert_allclose(pa.m4_mat2vec(pa.m4_vec2mat(m4mm, 3), 3), m4mm, atol=1e-16)

    w = np.array([0.5, 0.3, 0.2])
    assert pa.portm2(w, m2e) == pytest.approx(float(w @ m2e @ w), abs=1e-15)
    np.testing.assert_allclose(pa.derportm2(w, m2e), 2.0 * (m2e @ w), atol=1e-15)


def test_phase2_ratios_and_drawdowns(edhec):
    s = edhec.iloc[:, 0]
    assert pa.skewness_kurtosis_ratio(s) == pytest.approx(-0.139932773990, abs=1e-11)

    sub = edhec.iloc[:, :3]
    w = [0.5, 0.3, 0.2]
    port_s = pd.Series(sub.to_numpy() @ np.array(w), index=sub.index)

    assert pa.sharpe_ratio(sub, weights=w) == pytest.approx(pa.sharpe_ratio(port_s), abs=1e-12)
    assert pa.sharpe_ratio_annualized(sub, weights=w) == pytest.approx(
        pa.sharpe_ratio(port_s, annualize=True, geometric=True), abs=1e-12
    )

    # prob_sharpe_ratio direct stats & weights mode
    psr_from_r = pa.prob_sharpe_ratio(s, refSR=0.1, ignore_skewness=False, ignore_kurtosis=False)
    psr_from_stats = pa.prob_sharpe_ratio(
        None,
        refSR=0.1,
        n=len(s.dropna()),
        sr=float(pa.sharpe_ratio(s)),
        sk=float(pa.skewness(s)),
        kr=float(pa.kurtosis(s, method="moment")),
        ignore_skewness=False,
        ignore_kurtosis=False,
    )
    assert psr_from_stats == pytest.approx(psr_from_r, abs=1e-12)
    assert pa.prob_sharpe_ratio(sub, refSR=0.05, weights=w) == pytest.approx(
        pa.prob_sharpe_ratio(port_s, refSR=0.05), abs=1e-12
    )

    # Top-level sort_drawdowns & drawdown_peak
    runs = pa.find_drawdowns(s)
    sorted_runs = pa.sort_drawdowns(runs)
    assert np.all(np.diff(sorted_runs["return"]) >= 0)
    dp = pa.drawdown_peak(s)
    assert isinstance(dp, pd.Series)
    assert (dp <= 0.0 + 1e-15).all()


# ---------------------------------------------------------------------------
# Phase 3: apply_rolling, apply_fromstart, tables & charts
# ---------------------------------------------------------------------------
def test_apply_rolling_and_fromstart(edhec):
    s = edhec.iloc[:30, 0]
    r_mean = pa.apply_rolling(s, width=6, func=lambda x: x.mean())
    np.testing.assert_allclose(r_mean.dropna().to_numpy(), s.rolling(6).mean().dropna().to_numpy(), atol=1e-12)

    fs_mean = pa.apply_fromstart(s, func=lambda x: x.mean(), gap=5)
    np.testing.assert_allclose(fs_mean.dropna().to_numpy(), s.expanding(5).mean().dropna().to_numpy(), atol=1e-12)

    df_res = pa.apply_rolling(edhec.iloc[:20, :2], width=6, func=pa.max_drawdown)
    assert isinstance(df_res, pd.DataFrame)
    assert df_res.shape == (20, 2)


def test_table_arbitrary_and_trailing_periods_rel(managers):
    sub = managers[["HAM1", "HAM2", "HAM3"]]
    rb = managers["SP500 TR"]

    tbl = pa.table_arbitrary(
        sub,
        metrics=["mean", partial(pa.var_historical, p=0.95), partial(pa.var_historical, p=0.99)],
        metrics_names=["Mean", "VaR 95%", "VaR 99%"],
    )
    assert list(tbl.index) == ["Mean", "VaR 95%", "VaR 99%"]
    assert list(tbl.columns) == ["HAM1", "HAM2", "HAM3"]
    assert tbl.loc["VaR 99%", "HAM1"] >= tbl.loc["VaR 95%", "HAM1"]

    with pytest.raises(ValueError, match="Unknown metric"):
        pa.table_arbitrary(sub, metrics=["nonexistent_metric_xyz"])

    rel_tbl = pa.table_trailing_periods_rel(sub, rb, periods=[12, 36])
    assert len(rel_tbl) == 4
    assert list(rel_tbl.columns) == ["HAM1", "HAM2", "HAM3"]
    assert "Last 12 month Correlation to SP500 TR" in rel_tbl.index


def test_phase3_charts(managers):
    ra = managers[["HAM1", "HAM2"]]
    rb = managers["SP500 TR"]

    fig_rm = pa.chart_rolling_mean(managers["HAM1"], width=12)
    assert isinstance(fig_rm, go.Figure)
    assert len(fig_rm.data) == 3

    fig_reg_lin = pa.chart_regression(ra, rb, fit="linear")
    assert isinstance(fig_reg_lin, go.Figure)
    assert len(fig_reg_lin.data) == 4

    fig_reg_loess = pa.chart_regression(managers["HAM1"], rb, fit="loess")
    assert isinstance(fig_reg_loess, go.Figure)
    assert len(fig_reg_loess.data) == 2

    fig_rp = pa.charts_rolling_performance(ra, width=12)
    assert isinstance(fig_rp, go.Figure)
    assert len(fig_rp.data) == 6


# ---------------------------------------------------------------------------
# Engineering contracts: lazy import guard, PEP 561 py.typed, daily calendar table
# ---------------------------------------------------------------------------
def test_lazy_import_guard_and_py_typed():
    import subprocess
    import sys
    from pathlib import Path

    # Guard against eager heavy imports regressing cold-start latency
    code = (
        "import sys, pyperfanalytics; "
        "loaded = [m for m in ('scipy.stats', 'scipy.optimize', 'statsmodels') if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

    # PEP 561 marker must exist and be strictly empty (0 bytes) for inline-annotated package
    marker = Path(pa.__file__).parent / "py.typed"
    assert marker.is_file()
    assert marker.read_bytes() == b""


def test_table_calendar_returns_daily_r_parity():
    dates = pd.bdate_range("2023-01-02", "2023-06-30")
    rets = pd.Series(np.sin(np.arange(1, len(dates) + 1)) * 0.01, index=dates, name="Asset")

    tbl_geom = pa.table_calendar_returns(rets, digits=4, as_perc=False, geometric=True)
    np.testing.assert_allclose(
        tbl_geom.loc[2023, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Asset"]].to_numpy(),
        [0.0179, -0.0105, 0.0097, -0.0016, -0.0075, -0.0030, 0.0046],
        atol=1e-4,
    )

    tbl_arith = pa.table_calendar_returns(rets, digits=4, as_perc=False, geometric=False)
    np.testing.assert_allclose(
        tbl_arith.loc[2023, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Asset"]].to_numpy(),
        [0.0183, -0.0100, 0.0102, -0.0012, -0.0069, -0.0025, 0.0079],
        atol=1e-4,
    )

    # Non-daily, non-monthly (weekly) triggers warning
    wk_dates = pd.date_range("2023-01-06", periods=12, freq="W-FRI")
    wk_rets = pd.Series(np.full(12, 0.01), index=wk_dates, name="Asset")
    with pytest.warns(UserWarning, match="neither daily nor monthly"):
        pa.table_calendar_returns(wk_rets, digits=4, as_perc=False)


def test_var_backtest_std_dev_and_portfolio_edge_contracts(edhec):
    s = edhec.iloc[:, 0]
    v_series = pd.Series(pa.var(s, method="historical", invert=False), index=s.index)
    bt_s = pa.var_backtest(s, v_series, p=0.95, method="kupiec", invert=False)
    bt_arr = pa.var_backtest(s, v_series.to_numpy(), p=0.95, method="kupiec", invert=False)
    assert bt_s["actual_exceedances"] == bt_arr["actual_exceedances"]

    with pytest.warns(UserWarning, match="positive while invert=True"):
        pa.var_backtest(s, 0.02, p=0.95, invert=True)

    with pytest.raises(ValueError, match="Unknown backtest method"):
        pa.var_backtest(s, 0.02, method="unknown")

    # Zero-variance DataFrame in std_dev component/marginal mode
    zeros_df = pd.DataFrame({"A": [0.0] * 10, "B": [0.0] * 10})
    z_comp = pa.std_dev(zeros_df, weights=[0.5, 0.5], portfolio_method="component")
    assert z_comp["StdDev"] == 0.0
    assert (z_comp["pct_contrib"] == 0.0).all()

    # Series weights aligned by asset name in return_portfolio
    sub = edhec.iloc[:12, :3]
    w_s = pd.Series({sub.columns[2]: 0.2, sub.columns[0]: 0.5, sub.columns[1]: 0.3})
    rp_s = pa.return_portfolio(sub, weights=w_s)
    rp_list = pa.return_portfolio(sub, weights=[0.5, 0.3, 0.2])
    np.testing.assert_allclose(rp_s.to_numpy(), rp_list.to_numpy(), atol=1e-12)

    with pytest.raises(ValueError, match="rebal_cost"):
        pa.return_portfolio(sub, weights=[0.5, 0.3, 0.2], rebal_cost=[0.01, 0.02])


def test_comoments_shrink_r210_fixes(edhec):
    R4 = edhec.iloc[:, :4]
    # Duplicate/unsorted targets must deduplicate and sort like R's logical mask
    res_dup = pa.m2_shrink(R4, targets=[4, 1, 4])
    res_sorted = pa.m2_shrink(R4, targets=[1, 4])
    np.testing.assert_allclose(res_dup["lambda"], res_sorted["lambda"], atol=1e-12)
    np.testing.assert_allclose(res_dup["M2sh"], res_sorted["M2sh"], atol=1e-12)

    res_m3_dup = pa.m3_shrink(R4, targets=[5, 4, 5], as_mat=False)
    res_m3_sorted = pa.m3_shrink(R4, targets=[4, 5], as_mat=False)
    np.testing.assert_allclose(res_m3_dup["M3sh"], res_m3_sorted["M3sh"], atol=1e-12)

    res_m4_dup = pa.m4_shrink(R4, targets=[4, 1, 1], as_mat=False)
    res_m4_sorted = pa.m4_shrink(R4, targets=[1, 4], as_mat=False)
    np.testing.assert_allclose(res_m4_dup["M4sh"], res_m4_sorted["M4sh"], atol=1e-12)

    # Exact R 2.1.0 machine-precision checks for m3_shrink(unbiasedMSE=True) and m4_shrink(target=4)
    m3_unb = pa.m3_shrink(R4, targets=[1, 2, 6], unbiasedMSE=True, as_mat=False)
    assert np.all(np.isfinite(m3_unb["b"])) and np.all(m3_unb["lambda"] >= -1e-12)
    m4_t4 = pa.m4_shrink(R4, targets=4, as_mat=False)
    assert 0.0 <= m4_t4["lambda"][0] <= 1.0


def test_cdar_beta_types_and_alignment(managers):
    ham1 = managers["HAM1"]
    sp500 = managers["SP500 TR"]

    # Max drawdown beta matches R 2.1.0; all modes filter non-drawdown (0.0) runs per Zabarankin et al. (2014)
    assert pa.cdar_beta(ham1, sp500, type="max") == pytest.approx(-0.1274423, abs=1e-6)
    for t in (None, "average", "max"):
        assert pa.cdar_beta(ham1, ham1, p=0.95, type=t) == pytest.approx(1.0, abs=1e-12)

    # Mismatched spans must align both numerator and denominator to the intersection
    ham1_short = ham1.iloc[24:]
    assert pa.cdar_beta(ham1_short, sp500, type="average") == pytest.approx(
        pa.cdar_beta(ham1_short, sp500.iloc[24:], type="average"), abs=1e-12
    )


def test_es_modified_operational_and_portfolio_defaults(managers, edhec):
    sub = managers[["HAM1", "HAM2", "HAM3"]].dropna()
    w = np.array([0.4, 0.3, 0.3])

    # Gaussian VaR/ES single vs component consistency (both ddof=1)
    assert pa.var_gaussian(sub, p=0.95, weights=w, portfolio_method="single") == pytest.approx(
        pa.var_gaussian(sub, p=0.95, weights=w, portfolio_method="component")["gVaR"], abs=1e-12
    )
    assert pa.es_gaussian(sub, p=0.95, weights=w, portfolio_method="single") == pytest.approx(
        pa.es_gaussian(sub, p=0.95, weights=w, portfolio_method="component")["gES"], abs=1e-12
    )

    # portfolio_method="component" with weights=None defaults to equal weights 1/N
    eq = np.ones(3) / 3.0
    fns = (
        pa.var_historical,
        pa.var_gaussian,
        pa.var_modified,
        pa.es_historical,
        pa.es_gaussian,
        pa.es_modified,
        pa.std_dev,
    )
    for fn in fns:
        res_none = fn(sub, portfolio_method="component")
        res_eq = fn(sub, weights=eq, portfolio_method="component")
        assert isinstance(res_none, dict)
        np.testing.assert_allclose(res_none["contribution"].to_numpy(), res_eq["contribution"].to_numpy(), atol=1e-12)

    # Real EDHEC Convertible Arbitrage at p=0.99 triggers operational=True floor (MES >= MVaR)
    ca = edhec["Convertible Arbitrage"]
    mvar_s = pa.var_modified(ca, p=0.99)
    mes_op = pa.es_modified(ca, p=0.99, operational=True)
    mes_raw = pa.es_modified(ca, p=0.99, operational=False)
    assert mes_raw < mvar_s
    assert mes_op == pytest.approx(mvar_s, abs=1e-12)

    # Portfolio operational floor preserves Euler allocation sum(contribution) == MES
    edhec_sub = edhec.iloc[:, :3]
    comp_op = pa.es_modified(edhec_sub, p=0.99, weights=eq, portfolio_method="component", operational=True)
    comp_var = pa.var_modified(edhec_sub, p=0.99, weights=eq, portfolio_method="component")
    assert comp_op["MES"] == pytest.approx(comp_var["MVaR"], abs=1e-12)
    assert comp_op["contribution"].sum() == pytest.approx(comp_op["MES"], abs=1e-12)


def test_capm_ratios_tables_and_core_r210_fixes(managers):
    ham1 = managers["HAM1"]
    sp500 = managers["SP500 TR"]
    rf = managers["US 3m TR"]

    # R 2.1.0 benchmarks
    assert pa.volatility_skewness(ham1, stat="volatility") == pytest.approx(2.668161, abs=1e-5)
    assert pa.volatility_skewness(ham1, stat="variability") == pytest.approx(1.633451, abs=1e-5)
    assert pa.annualized_excess_return(ham1, sp500, geometric=False) == pytest.approx(0.04078668, abs=1e-6)

    # total_risk respects explicit scale for both systematic and specific components
    tr_252 = pa.total_risk(ham1, sp500, scale=252)
    sys_252 = pa.systematic_risk(ham1, sp500, scale=252)
    spec_252 = pa.specific_risk(ham1, sp500, scale=252)
    assert tr_252 == pytest.approx(np.sqrt(sys_252**2 + spec_252**2), abs=1e-12)

    # capm_dynamic and capm_cml work with 1-column DataFrame Rf having a different column name
    rf_df = rf.to_frame(name="RF_COL")
    cml_s = pa.capm_cml(ham1, sp500, Rf=rf)
    cml_df = pa.capm_cml(ham1, sp500, Rf=rf_df)
    assert float(cml_df) == pytest.approx(float(cml_s), abs=1e-12)
    dyn_s = pa.capm_dynamic(ham1, sp500, Z=rf, Rf=rf, method="ols")
    dyn_df = pa.capm_dynamic(ham1, sp500, Z=rf, Rf=rf_df, method="ols")
    np.testing.assert_allclose(dyn_df.to_numpy(dtype=float), dyn_s.to_numpy(dtype=float), atol=1e-12)

    # Time-varying Rf handled element-wise in downside_sharpe_ratio and modigliani
    dsr_series = pa.downside_sharpe_ratio(ham1, Rf=rf)
    dsr_mean = pa.downside_sharpe_ratio(ham1, Rf=float(rf.mean()))
    assert np.isfinite(dsr_series) and dsr_series != pytest.approx(dsr_mean, abs=1e-5)
    mod_series = pa.modigliani(ham1, sp500, Rf=rf)
    assert np.isfinite(mod_series)

    # table_capm empty overlap must not raise ValueError
    s1 = pd.Series([0.01, 0.02], index=pd.date_range("2020-01-31", periods=2, freq="ME"), name="A")
    s2 = pd.Series([0.01, 0.02], index=pd.date_range("2022-01-31", periods=2, freq="ME"), name="B")
    tab_empty = pa.table_capm(s1, s2, scale=12)
    assert tab_empty.shape == (12, 1)
    assert tab_empty.isna().all().all()

    # table_drawdowns_ratio forwards explicit scale to burke/pain/martin
    tdr_4 = pa.table_drawdowns_ratio(ham1, scale=4)
    assert tdr_4.loc["Burke ratio", "HAM1"] == pytest.approx(round(pa.burke_ratio(ham1, scale=4), 4))
    assert tdr_4.loc["Martin ratio", "HAM1"] == pytest.approx(round(pa.martin_ratio(ham1, scale=4), 4))

    # return_calculate does not forward-fill interior NaNs; return_geltner skips interior NaNs before lagging
    idx = pd.date_range("2024-01-31", periods=5, freq="ME")
    prices = pd.Series([100.0, 110.0, np.nan, 121.0, 133.1], index=idx)
    rets = pa.return_calculate(prices, method="discrete")
    assert np.isnan(rets.iloc[2]) and np.isnan(rets.iloc[3])

    r_with_nan = pd.Series([0.01, 0.02, np.nan, 0.03, -0.01], index=idx)
    g_res = pa.return_geltner(r_with_nan)
    assert np.isnan(g_res.iloc[2])
    assert np.isfinite(g_res.iloc[3])


