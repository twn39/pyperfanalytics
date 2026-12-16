# PyPerfAnalytics API 文档

本项目按金融子域组织模块结构。完整的实时自动生成 API 文档（包含最新函数签名、类型重载与参数说明）请优先参阅 Sphinx **API Reference**（由源码 docstring 自动生成）。

## 模块总览

- **核心与数据层**（见 API Reference）：
  - `pyperfanalytics.core`：基础收益、年化波动、上下行偏差及 `return_clean` / `return_geltner` 清洗原语
  - `pyperfanalytics.data`：内置数据集加载器（`load_managers`、`load_edhec`、`load_portfolio_bacon`）
  - [Utils 模块](utils.md)：频率推断、高阶矩组合工具（`portm2/3/4`、`derportm2/3/4`）与 `apply_rolling` / `apply_fromstart`
- **因子与协矩层**（见 API Reference）：
  - `pyperfanalytics.capm`：单因子 CAPM、牛熊条件 Beta、`timing_ratio`、`selectivity`、CML/SML 与 `capm_dynamic` 动态 CAPM
  - `pyperfanalytics.comoments`：样本矩（`m3_mm`、`m4_mm`）、结构化/收缩估计（`m2/m3/m4_struct`、`m2/m3/m4_shrink`）与 EWMA 动态协矩（`m2/m3/m4_ewma`）
- **风险、收益与回撤层**：
  - [Returns 模块](returns.md)：风险调整比率、动态权重 `return_portfolio` 与组合归因
  - [Risk 模块](risk.md)：统一 `var` / `es` 门面、`var_backtest`、`std_dev` 成分分解与 CDaR
  - [Drawdowns 模块](drawdowns.md)：回撤序列、排序与条件回撤风险（CDD）
- **表格与可视化层**：
  - [Tables 模块](tables.md)：统计汇总表、日频/月频 `table_calendar_returns`、`table_arbitrary` 与相对滚动表
  - [Charts 模块](charts.md)：基于 Plotly 的交互式绩效、风险、分布、回归与滚动图表

```{toctree}
:maxdepth: 1
:hidden:

returns.md
risk.md
drawdowns.md
tables.md
charts.md
utils.md
```
