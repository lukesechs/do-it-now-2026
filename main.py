import os
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

DESIRED_END = "2026-04-16"
STOCK_CSV = "stock_data_2026.csv"
FX_CSV = "fx_data_ecb.csv"
INITIAL_CAPITAL = 1_000_000
ROLL_WIN = 120
TAIL_SIM_N = 5000
TAIL_HORIZONS = [20, 60, 120]
TAIL_CONF = 0.95
TAIL_BLOCK_LEN = 10
PLOT_DPI = 300
PLOT_FILL_LIMIT = 20


@dataclass
class StrategyConfig:
    rebal_freq: str = "W"
    gross_exposure: float = 1.0
    weight_catl: float = 0.5
    weight_longi: float = -0.5
    use_hs300_hedge: bool = True
    ewma_lambda: float = 0.94
    ewma_init_window: int = 120
    fee_bps: float = 2.0
    slippage_bps: float = 3.0
    hedge_fee_bps: float = 1.0
    borrow_fee_annual: float = 0.06
    max_leverage: float = 1.15
    stock_drift_th: float = 0.06
    hedge_drift_th: float = 0.06
    stop_loss: float = -0.06
    take_profit: float = 0.18
    cooldown_days: int = 3
    allow_reentry: bool = True
    min_holding_days: int = 8
    reentry_confirm_days: int = 3
    reentry_cum_spread_threshold: float = -0.008
    max_abs_hedge_weight: float = 0.35
    target_beta_band: float = 0.10
    hedge_shrink: float = 0.70
    beta_gate_threshold: float = 0.24
    beta_gate_lookback: int = 60
    max_reentry_rolling_beta: float = 0.30
    reentry_relax_if_idle_days: int = 12
    relaxed_beta_gate_threshold: float = 0.34
    relaxed_reentry_cum_spread_threshold: float = -0.015
    relaxed_reentry_confirm_days: int = 2


def setup_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "AR PL UMing CN",
        "AR PL UMing TW",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def clamp(x: float, low: float, high: float) -> float:
    return max(low, min(high, x))


def calc_cost(turnover_abs: float, fee_bps: float, slip_bps: float) -> float:
    return turnover_abs * (fee_bps + slip_bps) / 10000.0


def apply_leverage_cap(wc: float, wl: float, wh: float, max_lev: float) -> Tuple[float, float, float, float]:
    lev = abs(wc) + abs(wl) + abs(wh)
    if lev <= max_lev or lev == 0:
        return wc, wl, wh, 1.0
    scale = max_lev / lev
    return wc * scale, wl * scale, wh * scale, scale


def linreg(y: pd.Series, x: pd.Series) -> Tuple[float, float, float, float, float, float]:
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    t_value = slope / std_err if std_err else np.nan
    return slope, intercept, r_value ** 2, p_value, t_value, std_err


def ols_with_controls(y: pd.Series, x_df: pd.DataFrame) -> Dict[str, object]:
    aligned = pd.concat([y.rename("y"), x_df], axis=1).dropna()
    Y = aligned["y"].values
    names = list(x_df.columns)
    X = np.column_stack([np.ones(len(aligned)), aligned[names].values])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ Y)
    resid = Y - X @ beta
    n, k = X.shape
    sigma2 = (resid @ resid) / (n - k)
    cov = sigma2 * xtx_inv
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2 * (1 - stats.t.cdf(np.abs(tvals), df=n - k))
    ss_tot = np.sum((Y - Y.mean()) ** 2)
    ss_res = np.sum(resid ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    coef = {"const": beta[0]}
    tmap = {"const": tvals[0]}
    pmap = {"const": pvals[0]}
    for i, name in enumerate(names, start=1):
        coef[name] = beta[i]
        tmap[name] = tvals[i]
        pmap[name] = pvals[i]
    return {"data": aligned, "coef": coef, "t": tmap, "p": pmap, "r2": r2}


def max_drawdown_from_returns(ret: np.ndarray) -> float:
    equity = np.cumprod(1 + ret)
    drawdown = equity / np.maximum.accumulate(equity) - 1
    return -drawdown.min()


def simulate_iid_bootstrap(ret_hist: np.ndarray, horizon: int, n_paths: int) -> np.ndarray:
    idx = np.random.randint(0, len(ret_hist), size=(n_paths, horizon))
    return ret_hist[idx]


def simulate_block_bootstrap(ret_hist: np.ndarray, horizon: int, n_paths: int, block_len: int) -> np.ndarray:
    n = len(ret_hist)
    block_len = min(max(2, block_len), n)
    n_blocks = int(np.ceil(horizon / block_len))
    paths = np.zeros((n_paths, horizon))
    for i in range(n_paths):
        chunks = []
        for _ in range(n_blocks):
            start = np.random.randint(0, n - block_len + 1)
            chunks.append(ret_hist[start:start + block_len])
        paths[i] = np.concatenate(chunks)[:horizon]
    return paths


def compute_recent_beta(series_y: pd.Series, series_x: pd.Series, date: pd.Timestamp, lookback: int) -> float:
    sub = pd.concat([series_y.rename("y"), series_x.rename("x")], axis=1).loc[:date].dropna().tail(lookback)
    if len(sub) < max(20, lookback // 2):
        return np.nan
    b, _, _, _, _, _ = linreg(sub["y"], sub["x"])
    return b


def make_rebal_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    s = pd.Series(1, index=index)
    if freq == "D":
        return index
    if freq == "W":
        return s.resample("W-FRI").last().dropna().index.intersection(index)
    if freq == "M":
        return s.resample("M").last().dropna().index.intersection(index)
    raise ValueError("rebal_freq 必须是 D / W / M")


def compute_ewma_inputs(index: pd.DatetimeIndex, stock_leg_ret: pd.Series, hs300_ret: pd.Series,
                        init_window: int, ewma_lambda: float) -> Tuple[pd.Series, pd.Series]:
    var_mkt = pd.Series(np.nan, index=index)
    cov_pm = pd.Series(np.nan, index=index)
    if len(index) <= init_window:
        return var_mkt, cov_pm
    init_idx = index[:init_window]
    var_mkt.iloc[init_window - 1] = np.var(hs300_ret.loc[init_idx], ddof=1)
    cov_pm.iloc[init_window - 1] = np.cov(stock_leg_ret.loc[init_idx], hs300_ret.loc[init_idx], ddof=1)[0, 1]
    for t in range(init_window, len(index)):
        d = index[t]
        prev = index[t - 1]
        var_mkt.loc[d] = ewma_lambda * var_mkt.loc[prev] + (1 - ewma_lambda) * (hs300_ret.loc[prev] ** 2)
        cov_pm.loc[d] = ewma_lambda * cov_pm.loc[prev] + (1 - ewma_lambda) * (stock_leg_ret.loc[prev] * hs300_ret.loc[prev])
    return var_mkt, cov_pm


class DataLayer:
    def __init__(self, stock_csv: str = STOCK_CSV, fx_csv: str = FX_CSV):
        self.stock_csv = stock_csv
        self.fx_csv = fx_csv

    def load_stock_data(self) -> pd.DataFrame:
        if not os.path.exists(self.stock_csv):
            raise FileNotFoundError(f"未找到股票数据文件：{self.stock_csv}")
        data = pd.read_csv(self.stock_csv, index_col="date", parse_dates=True).sort_index()
        required = ["300750.SZ", "601012.SS", "000300.SS"]
        missing = [c for c in required if c not in data.columns]
        if missing:
            raise ValueError(f"股票数据缺少必要列：{missing}")
        data = data[required].dropna().copy()
        latest = data.index.max().strftime("%Y-%m-%d")
        print(f"股票数据已读取：{self.stock_csv} | 区间 {data.index.min().date()} ~ {data.index.max().date()}")
        if latest < DESIRED_END:
            print(f"提示：当前数据最新日期为 {latest}，略早于目标 {DESIRED_END}。")
        return data

    def load_ecb_fx_xml(self, xml_text: str) -> pd.DataFrame:
        root = ET.fromstring(xml_text)
        ns = {"e": "http://www.ecb.int/vocabulary/2002-08-01/eurofxref"}
        rows = []
        for cube_time in root.findall(".//e:Cube/e:Cube", ns):
            date_str = cube_time.attrib.get("time")
            if not date_str:
                continue
            rates = {}
            for cube_rate in cube_time.findall("e:Cube", ns):
                ccy = cube_rate.attrib.get("currency")
                rate = cube_rate.attrib.get("rate")
                if ccy and rate:
                    rates[ccy] = float(rate)
            rows.append({
                "date": pd.to_datetime(date_str),
                "USD_per_EUR": rates.get("USD", np.nan),
                "CNY_per_EUR": rates.get("CNY", np.nan),
            })
        return pd.DataFrame(rows).set_index("date").sort_index()

    def get_fx_data(self, start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
        fx_df = None
        if os.path.exists(self.fx_csv):
            cached = pd.read_csv(self.fx_csv, index_col=0, parse_dates=True).sort_index()
            if cached.index.min() <= start_date and cached.index.max() >= end_date:
                fx_df = cached
                print(f"FX 缓存已读取：{self.fx_csv}")
        if fx_df is None:
            print("开始下载 ECB 汇率数据...")
            r = requests.get("https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml", timeout=20)
            r.raise_for_status()
            fx_df = self.load_ecb_fx_xml(r.text)
            fx_df["USDCNY"] = fx_df["CNY_per_EUR"] / fx_df["USD_per_EUR"]
            fx_df.to_csv(self.fx_csv, encoding="utf-8-sig")
            print(f"FX 数据已保存：{self.fx_csv}")
        subset = fx_df.loc[(fx_df.index >= start_date) & (fx_df.index <= end_date)].copy()
        if "USDCNY" not in subset.columns:
            subset["USDCNY"] = subset["CNY_per_EUR"] / subset["USD_per_EUR"]
        return subset


class ResearchLayer:
    def __init__(self, config: StrategyConfig):
        self.cfg = config

    def run_hedge_effectiveness(self, returns: pd.DataFrame) -> Dict[str, object]:
        catl_ret = returns["300750.SZ"]
        longi_ret = returns["601012.SS"]
        hs300_ret = returns["000300.SS"]
        catl_beta, catl_alpha, catl_r2, catl_p, _, _ = linreg(catl_ret, hs300_ret)
        longi_beta, longi_alpha, longi_r2, longi_p, _, _ = linreg(longi_ret, hs300_ret)
        theoretical_pair_ret = self.cfg.weight_catl * catl_ret + self.cfg.weight_longi * longi_ret
        p_beta, p_alpha, p_r2, p_pval, p_t, p_se = linreg(theoretical_pair_ret, hs300_ret)
        rolling_beta = pd.Series(np.nan, index=theoretical_pair_ret.index)
        rolling_r2 = pd.Series(np.nan, index=theoretical_pair_ret.index)
        for i in range(ROLL_WIN, len(theoretical_pair_ret) + 1):
            sub_y = theoretical_pair_ret.iloc[i - ROLL_WIN:i]
            sub_x = hs300_ret.iloc[i - ROLL_WIN:i]
            b, _, r2, _, _, _ = linreg(sub_y, sub_x)
            rolling_beta.iloc[i - 1] = b
            rolling_r2.iloc[i - 1] = r2
        return {
            "catl_ret": catl_ret,
            "longi_ret": longi_ret,
            "hs300_ret": hs300_ret,
            "theoretical_pair_ret": theoretical_pair_ret,
            "research_beta_raw": rolling_beta,
            "research_r2_raw": rolling_r2,
            "single_name": {
                "catl_beta": catl_beta,
                "catl_alpha": catl_alpha,
                "catl_r2": catl_r2,
                "catl_p": catl_p,
                "longi_beta": longi_beta,
                "longi_alpha": longi_alpha,
                "longi_r2": longi_r2,
                "longi_p": longi_p,
                "net_beta_5050": self.cfg.weight_catl * catl_beta + self.cfg.weight_longi * longi_beta,
            },
            "pair_reg": {"beta": p_beta, "alpha": p_alpha, "r2": p_r2, "p": p_pval, "t": p_t, "se": p_se},
        }

    def run_fx_sensitivity(self, catl_ret: pd.Series, hs300_ret: pd.Series, fx_df: pd.DataFrame) -> Optional[Dict[str, object]]:
        fx_price = fx_df["USDCNY"].rename("fx_price")
        df_reg = pd.concat([catl_ret.rename("catl"), hs300_ret.rename("hs300"), fx_price], axis=1).dropna()
        df_reg["fx_ret"] = df_reg["fx_price"].pct_change()
        df_reg = df_reg.dropna()
        if len(df_reg) < 100:
            return None
        fx_beta, fx_alpha, fx_r2, fx_p, fx_t, _ = linreg(df_reg["catl"], df_reg["fx_ret"])
        multi = ols_with_controls(df_reg["catl"], df_reg[["hs300", "fx_ret"]])
        return {
            "fx_label": "USDCNY",
            "fx_beta": fx_beta,
            "fx_alpha": fx_alpha,
            "fx_r2": fx_r2,
            "fx_p": fx_p,
            "fx_t": fx_t,
            "multi": multi,
        }

    def run_tail_risk(self, theoretical_pair_ret: pd.Series) -> pd.DataFrame:
        np.random.seed(42)
        ret_hist = theoretical_pair_ret.dropna().values
        rows = []
        if len(ret_hist) == 0 or np.std(ret_hist) == 0:
            raise ValueError("组合收益为空或无波动，无法进行尾部风险模拟。")
        for horizon in TAIL_HORIZONS:
            iid_paths = simulate_iid_bootstrap(ret_hist, horizon, TAIL_SIM_N)
            iid_mdd = np.array([max_drawdown_from_returns(path) for path in iid_paths])
            iid_var = np.quantile(iid_mdd, TAIL_CONF)
            iid_es = iid_mdd[iid_mdd >= iid_var].mean()
            blk_paths = simulate_block_bootstrap(ret_hist, horizon, TAIL_SIM_N, TAIL_BLOCK_LEN)
            blk_mdd = np.array([max_drawdown_from_returns(path) for path in blk_paths])
            blk_var = np.quantile(blk_mdd, TAIL_CONF)
            blk_es = blk_mdd[blk_mdd >= blk_var].mean()
            rows.extend([
                {"horizon_days": horizon, "method": "iid_bootstrap", "VaR_95_max_drawdown": iid_var, "ES_95_max_drawdown": iid_es, "block_len": np.nan},
                {"horizon_days": horizon, "method": "block_bootstrap", "VaR_95_max_drawdown": blk_var, "ES_95_max_drawdown": blk_es, "block_len": TAIL_BLOCK_LEN},
            ])
        return pd.DataFrame(rows)


class TargetPortfolioLayer:
    def __init__(self, config: StrategyConfig):
        self.cfg = config

    def build_targets(self, catl_ret: pd.Series, longi_ret: pd.Series, hs300_ret: pd.Series) -> pd.DataFrame:
        idx = catl_ret.index
        stock_leg_ret = self.cfg.weight_catl * catl_ret + self.cfg.weight_longi * longi_ret
        var_mkt, cov_pm = compute_ewma_inputs(idx, stock_leg_ret, hs300_ret, self.cfg.ewma_init_window, self.cfg.ewma_lambda)
        target = pd.DataFrame(index=idx)
        target["signal_ready"] = 0
        target["target_generated"] = 0
        target["w_catl_target_raw"] = np.nan
        target["w_longi_target_raw"] = np.nan
        target["w_hs300_target_raw"] = np.nan
        target["w_catl_target_capped"] = np.nan
        target["w_longi_target_capped"] = np.nan
        target["w_hs300_target_capped"] = np.nan
        target["scale_to_cap"] = np.nan
        target["raw_beta_signal"] = np.nan
        target["var_mkt_ewma"] = var_mkt
        target["cov_pm_ewma"] = cov_pm
        rebal_dates = set(make_rebal_dates(idx, self.cfg.rebal_freq))
        stock_leg_hist = self.cfg.weight_catl * catl_ret + self.cfg.weight_longi * longi_ret
        for date in idx:
            raw_beta = compute_recent_beta(stock_leg_hist, hs300_ret, date, self.cfg.beta_gate_lookback)
            target.loc[date, "raw_beta_signal"] = raw_beta
            wc_raw = self.cfg.gross_exposure * self.cfg.weight_catl
            wl_raw = self.cfg.gross_exposure * self.cfg.weight_longi
            wh_raw = 0.0
            signal_ready = pd.notna(var_mkt.loc[date]) and pd.notna(cov_pm.loc[date]) and var_mkt.loc[date] > 1e-12
            target.loc[date, "signal_ready"] = int(signal_ready)
            if signal_ready and self.cfg.use_hs300_hedge:
                wh_raw = -cov_pm.loc[date] / var_mkt.loc[date]
                wh_raw *= self.cfg.hedge_shrink
                wh_raw = clamp(wh_raw, -self.cfg.max_abs_hedge_weight, self.cfg.max_abs_hedge_weight)
                if pd.notna(raw_beta):
                    if raw_beta > self.cfg.target_beta_band:
                        wh_raw -= min(raw_beta - self.cfg.target_beta_band, self.cfg.max_abs_hedge_weight)
                    elif raw_beta < -self.cfg.target_beta_band:
                        wh_raw += min(abs(raw_beta) - self.cfg.target_beta_band, self.cfg.max_abs_hedge_weight)
                    wh_raw = clamp(wh_raw, -self.cfg.max_abs_hedge_weight, self.cfg.max_abs_hedge_weight)
            wc_cap, wl_cap, wh_cap, scale = apply_leverage_cap(wc_raw, wl_raw, wh_raw, self.cfg.max_leverage)
            target.loc[date, "w_catl_target_raw"] = wc_raw
            target.loc[date, "w_longi_target_raw"] = wl_raw
            target.loc[date, "w_hs300_target_raw"] = wh_raw
            target.loc[date, "w_catl_target_capped"] = wc_cap
            target.loc[date, "w_longi_target_capped"] = wl_cap
            target.loc[date, "w_hs300_target_capped"] = wh_cap
            target.loc[date, "scale_to_cap"] = scale
            target.loc[date, "target_generated"] = int(date in rebal_dates and signal_ready)
        return target


class ExecutionLayer:
    def __init__(self, config: StrategyConfig):
        self.cfg = config

    def reentry_signal_ok(self, date: pd.Timestamp, catl_ret: pd.Series, longi_ret: pd.Series,
                          hs300_ret: pd.Series, target_df: pd.DataFrame, idle_days: int) -> Tuple[bool, float, float, int, float, bool]:
        use_relaxed = idle_days >= self.cfg.reentry_relax_if_idle_days
        confirm_days = self.cfg.relaxed_reentry_confirm_days if use_relaxed else self.cfg.reentry_confirm_days
        cum_threshold = self.cfg.relaxed_reentry_cum_spread_threshold if use_relaxed else self.cfg.reentry_cum_spread_threshold
        pair_spread = (catl_ret - longi_ret).loc[:date].dropna().tail(confirm_days)
        if len(pair_spread) < confirm_days:
            return False, np.nan, np.nan, confirm_days, cum_threshold, use_relaxed
        spread_mean = pair_spread.mean()
        spread_cum = pair_spread.sum()
        recent_beta = compute_recent_beta(
            self.cfg.weight_catl * catl_ret + self.cfg.weight_longi * longi_ret,
            hs300_ret,
            date,
            self.cfg.beta_gate_lookback,
        )
        signal_ok = (
            (spread_mean > -0.0025)
            and (spread_cum > cum_threshold)
            and int(target_df.loc[date, "signal_ready"]) == 1
            and (pd.isna(recent_beta) or abs(recent_beta) <= (self.cfg.relaxed_beta_gate_threshold if use_relaxed else self.cfg.max_reentry_rolling_beta))
        )
        return signal_ok, spread_mean, recent_beta, confirm_days, cum_threshold, use_relaxed

    def execute(self, catl_ret: pd.Series, longi_ret: pd.Series, hs300_ret: pd.Series,
                target_df: pd.DataFrame) -> Dict[str, object]:
        idx = catl_ret.index
        rebal_dates = set(make_rebal_dates(idx, self.cfg.rebal_freq))
        detail = pd.DataFrame(index=idx)
        detail["nav"] = np.nan
        detail.iloc[0, detail.columns.get_loc("nav")] = 1.0
        detail["equity"] = np.nan
        detail["strategy_ret"] = np.nan
        detail["drawdown"] = np.nan
        for col in [
            "w_catl_actual", "w_longi_actual", "w_hs300_actual",
            "turnover_stock", "turnover_hedge", "cost_stock", "cost_hedge", "borrow_cost_daily",
            "rebalance_executed", "is_active", "holding_days",
            "entry_allowed", "blocked_by_cooldown", "blocked_by_beta_gate",
            "blocked_by_reentry_confirm", "blocked_by_signal_not_ready", "blocked_by_non_rebal_day",
            "signal_ready", "target_generated", "executed_today", "cost_applied_today",
            "idle_days"
        ]:
            detail[col] = 0.0
        detail["state"] = "flat_wait_signal"
        detail["reentry_spread_mean"] = np.nan
        detail["reentry_beta_check"] = np.nan
        detail["reentry_confirm_days_used"] = np.nan
        detail["reentry_cum_spread_threshold_used"] = np.nan
        detail["reentry_mode_relaxed"] = 0
        detail["target_w_catl"] = target_df["w_catl_target_capped"]
        detail["target_w_longi"] = target_df["w_longi_target_capped"]
        detail["target_w_hs300"] = target_df["w_hs300_target_capped"]
        detail["raw_beta_signal"] = target_df["raw_beta_signal"]
        detail["signal_ready"] = target_df["signal_ready"]
        detail["target_generated"] = target_df["target_generated"]
        detail["var_mkt_ewma"] = target_df["var_mkt_ewma"]
        detail["cov_pm_ewma"] = target_df["cov_pm_ewma"]
        in_position = False
        force_flat_next_day = False
        cooldown_left = 0
        holding_days = 0
        idle_days = 0
        peak = 1.0
        last_exit_reason = ""
        trigger_date = None
        trigger_reason = None
        entry_dates, exit_dates = [], []
        for t, date in enumerate(idx):
            if t > 0:
                prev = idx[t - 1]
                detail.loc[date, "nav"] = detail.loc[prev, "nav"]
                for c in ["w_catl_actual", "w_longi_actual", "w_hs300_actual"]:
                    detail.loc[date, c] = detail.loc[prev, c]
            if force_flat_next_day:
                prev_wc = detail.loc[date, "w_catl_actual"]
                prev_wl = detail.loc[date, "w_longi_actual"]
                prev_wh = detail.loc[date, "w_hs300_actual"]
                ts = abs(prev_wc) + abs(prev_wl)
                th = abs(prev_wh)
                cs = calc_cost(ts, self.cfg.fee_bps, self.cfg.slippage_bps)
                ch = calc_cost(th, self.cfg.hedge_fee_bps, self.cfg.slippage_bps)
                detail.loc[date, "turnover_stock"] += ts
                detail.loc[date, "turnover_hedge"] += th
                detail.loc[date, "cost_stock"] += cs
                detail.loc[date, "cost_hedge"] += ch
                detail.loc[date, "cost_applied_today"] = cs + ch
                detail.loc[date, "rebalance_executed"] = 1
                detail.loc[date, "executed_today"] = 1
                detail.loc[date, "nav"] *= 1 - (cs + ch)
                detail.loc[date, ["w_catl_actual", "w_longi_actual", "w_hs300_actual"]] = 0.0
                in_position = False
                force_flat_next_day = False
                cooldown_left = self.cfg.cooldown_days if self.cfg.allow_reentry else 10 ** 9
                holding_days = 0
                idle_days = 0
                detail.loc[date, "state"] = f"flat_after_{last_exit_reason or 'exit'}"
                exit_dates.append(date)
            elif in_position:
                detail.loc[date, "state"] = "in_position"
            elif cooldown_left > 0:
                detail.loc[date, "state"] = "cooldown"
            else:
                detail.loc[date, "state"] = "flat_wait_reentry_confirm"

            signal_ok, spread_mean, beta_check, confirm_days_used, cum_threshold_used, relaxed_mode = self.reentry_signal_ok(
                date, catl_ret, longi_ret, hs300_ret, target_df, idle_days
            )
            detail.loc[date, "reentry_spread_mean"] = spread_mean
            detail.loc[date, "reentry_beta_check"] = beta_check
            detail.loc[date, "reentry_confirm_days_used"] = confirm_days_used
            detail.loc[date, "reentry_cum_spread_threshold_used"] = cum_threshold_used
            detail.loc[date, "reentry_mode_relaxed"] = int(relaxed_mode)

            can_enter = True
            if in_position or force_flat_next_day:
                can_enter = False
            if cooldown_left > 0:
                detail.loc[date, "blocked_by_cooldown"] = 1
                can_enter = False
            if int(detail.loc[date, "signal_ready"]) == 0:
                detail.loc[date, "blocked_by_signal_not_ready"] = 1
                can_enter = False
            if date not in rebal_dates:
                detail.loc[date, "blocked_by_non_rebal_day"] = 1
                can_enter = False
            if not signal_ok:
                detail.loc[date, "blocked_by_reentry_confirm"] = 1
                can_enter = False
            raw_beta = detail.loc[date, "raw_beta_signal"]
            beta_gate_now = self.cfg.relaxed_beta_gate_threshold if relaxed_mode else self.cfg.beta_gate_threshold
            if pd.notna(raw_beta) and abs(raw_beta) > beta_gate_now:
                detail.loc[date, "blocked_by_beta_gate"] = 1
                can_enter = False

            if can_enter:
                wc_tgt = detail.loc[date, "target_w_catl"]
                wl_tgt = detail.loc[date, "target_w_longi"]
                wh_tgt = detail.loc[date, "target_w_hs300"]
                ts = abs(wc_tgt - detail.loc[date, "w_catl_actual"]) + abs(wl_tgt - detail.loc[date, "w_longi_actual"])
                th = abs(wh_tgt - detail.loc[date, "w_hs300_actual"])
                cs = calc_cost(ts, self.cfg.fee_bps, self.cfg.slippage_bps)
                ch = calc_cost(th, self.cfg.hedge_fee_bps, self.cfg.slippage_bps)
                detail.loc[date, "turnover_stock"] += ts
                detail.loc[date, "turnover_hedge"] += th
                detail.loc[date, "cost_stock"] += cs
                detail.loc[date, "cost_hedge"] += ch
                detail.loc[date, "cost_applied_today"] += cs + ch
                detail.loc[date, "rebalance_executed"] = 1
                detail.loc[date, "executed_today"] = 1
                detail.loc[date, "entry_allowed"] = 1
                detail.loc[date, "nav"] *= 1 - (cs + ch)
                detail.loc[date, "w_catl_actual"] = wc_tgt
                detail.loc[date, "w_longi_actual"] = wl_tgt
                detail.loc[date, "w_hs300_actual"] = wh_tgt
                in_position = True
                holding_days = 0
                idle_days = 0
                detail.loc[date, "state"] = "reentered_relaxed" if relaxed_mode and entry_dates else ("reentered" if entry_dates else "initial_entry")
                entry_dates.append(date)

            if in_position and t > 0:
                wc = detail.loc[date, "w_catl_actual"]
                wl = detail.loc[date, "w_longi_actual"]
                wh = detail.loc[date, "w_hs300_actual"]
                short_notional = max(0.0, -wl)
                borrow_cost = short_notional * (self.cfg.borrow_fee_annual / 252.0)
                detail.loc[date, "borrow_cost_daily"] = borrow_cost
                r = wc * catl_ret.loc[date] + wl * longi_ret.loc[date] + wh * hs300_ret.loc[date] - borrow_cost
                detail.loc[date, "strategy_ret"] = r
                detail.loc[date, "nav"] *= 1 + r
                holding_days += 1
                idle_days = 0
            elif t > 0:
                detail.loc[date, "strategy_ret"] = 0.0
                holding_days = 0
                if not in_position:
                    idle_days += 1

            detail.loc[date, "holding_days"] = holding_days
            detail.loc[date, "idle_days"] = idle_days
            lev = abs(detail.loc[date, "w_catl_actual"]) + abs(detail.loc[date, "w_longi_actual"]) + abs(detail.loc[date, "w_hs300_actual"])
            detail.loc[date, "is_active"] = int(lev > 1e-10)
            peak = max(peak, detail.loc[date, "nav"])
            drawdown = detail.loc[date, "nav"] / peak - 1
            detail.loc[date, "drawdown"] = drawdown
            cumret = detail.loc[date, "nav"] - 1
            if in_position and holding_days >= self.cfg.min_holding_days:
                if drawdown <= self.cfg.stop_loss:
                    trigger_date = date
                    trigger_reason = "stop_loss"
                    last_exit_reason = "stop_loss"
                    force_flat_next_day = True
                    detail.loc[date, "state"] = "trigger_stop_loss"
                elif cumret >= self.cfg.take_profit:
                    trigger_date = date
                    trigger_reason = "take_profit"
                    last_exit_reason = "take_profit"
                    force_flat_next_day = True
                    detail.loc[date, "state"] = "trigger_take_profit"
            if (not in_position) and cooldown_left > 0:
                cooldown_left -= 1
        detail["equity"] = detail["nav"] * INITIAL_CAPITAL
        detail["leverage_abs"] = detail[["w_catl_actual", "w_longi_actual", "w_hs300_actual"]].abs().sum(axis=1)
        return {
            "detail": detail,
            "entry_dates": entry_dates,
            "exit_dates": exit_dates,
            "last_trigger_date": trigger_date,
            "last_trigger_reason": trigger_reason,
        }


class AlignmentLayer:
    def __init__(self, config: StrategyConfig):
        self.cfg = config

    def build_target_portfolio_returns(self, target_df: pd.DataFrame, catl_ret: pd.Series,
                                       longi_ret: pd.Series, hs300_ret: pd.Series) -> pd.DataFrame:
        out = pd.DataFrame(index=target_df.index)
        w = target_df[["w_catl_target_capped", "w_longi_target_capped", "w_hs300_target_capped"]].shift(1).fillna(0.0)
        out["target_portfolio_ret"] = (
            w["w_catl_target_capped"] * catl_ret
            + w["w_longi_target_capped"] * longi_ret
            + w["w_hs300_target_capped"] * hs300_ret
        )
        out["target_portfolio_equity"] = (1 + out["target_portfolio_ret"].fillna(0.0)).cumprod() * INITIAL_CAPITAL
        return out

    def build_alignment_report(self, research: Dict[str, object], target_df: pd.DataFrame,
                               target_perf: pd.DataFrame, exec_detail: pd.DataFrame,
                               entry_dates: list, exit_dates: list,
                               last_trigger_date: Optional[pd.Timestamp], last_trigger_reason: Optional[str]) -> pd.DataFrame:
        theoretical_pair_ret = research["theoretical_pair_ret"]
        theoretical_equity = (1 + theoretical_pair_ret).cumprod() * INITIAL_CAPITAL
        actual_ret = exec_detail["strategy_ret"].fillna(0.0)
        actual_equity = exec_detail["equity"]
        target_ret = target_perf["target_portfolio_ret"].fillna(0.0)
        target_equity = target_perf["target_portfolio_equity"]
        theoretical_beta, _, theoretical_r2, theoretical_p, _, _ = linreg(
            theoretical_pair_ret.align(research["hs300_ret"], join="inner")[0],
            research["hs300_ret"].align(theoretical_pair_ret, join="inner")[0],
        )
        target_common = pd.concat([target_ret.rename("t"), research["hs300_ret"].rename("m")], axis=1).dropna()
        target_beta, _, target_r2, target_p, _, _ = linreg(target_common["t"], target_common["m"]) if len(target_common) >= 20 else (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        actual_common = pd.concat([actual_ret.rename("a"), research["hs300_ret"].rename("m")], axis=1).dropna()
        actual_beta, _, actual_r2, actual_p, _, _ = linreg(actual_common["a"], actual_common["m"]) if len(actual_common) >= 20 else (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        theoretical_dd = theoretical_equity / theoretical_equity.cummax() - 1
        target_dd = target_equity / target_equity.cummax() - 1
        actual_dd = actual_equity / actual_equity.cummax() - 1
        total_cost = float(exec_detail["cost_stock"].sum() + exec_detail["cost_hedge"].sum() + exec_detail["borrow_cost_daily"].sum())
        active_ratio = float(exec_detail["is_active"].mean())
        rows = [{
            "theoretical_cum_return": float(theoretical_equity.iloc[-1] / theoretical_equity.iloc[0] - 1),
            "target_cum_return": float(target_equity.iloc[-1] / target_equity.iloc[0] - 1),
            "actual_cum_return": float(actual_equity.iloc[-1] / actual_equity.iloc[0] - 1),
            "theoretical_beta": float(theoretical_beta),
            "target_beta": float(target_beta) if pd.notna(target_beta) else np.nan,
            "actual_beta": float(actual_beta) if pd.notna(actual_beta) else np.nan,
            "theoretical_r2": float(theoretical_r2),
            "target_r2": float(target_r2) if pd.notna(target_r2) else np.nan,
            "actual_r2": float(actual_r2) if pd.notna(actual_r2) else np.nan,
            "theoretical_beta_p": float(theoretical_p),
            "target_beta_p": float(target_p) if pd.notna(target_p) else np.nan,
            "actual_beta_p": float(actual_p) if pd.notna(actual_p) else np.nan,
            "theoretical_max_drawdown": float(theoretical_dd.min()),
            "target_max_drawdown": float(target_dd.min()),
            "actual_max_drawdown": float(actual_dd.min()),
            "total_execution_cost": total_cost,
            "active_ratio": active_ratio,
            "entry_count": len(entry_dates),
            "exit_count": len(exit_dates),
            "blocked_by_cooldown_days": int(exec_detail["blocked_by_cooldown"].sum()),
            "blocked_by_beta_gate_days": int(exec_detail["blocked_by_beta_gate"].sum()),
            "blocked_by_reentry_confirm_days": int(exec_detail["blocked_by_reentry_confirm"].sum()),
            "blocked_by_signal_not_ready_days": int(exec_detail["blocked_by_signal_not_ready"].sum()),
            "blocked_by_non_rebal_day_days": int(exec_detail["blocked_by_non_rebal_day"].sum()),
            "relaxed_mode_days": int(exec_detail["reentry_mode_relaxed"].sum()),
            "last_trigger_date": "" if last_trigger_date is None else last_trigger_date.strftime("%Y-%m-%d"),
            "last_trigger_reason": "" if last_trigger_reason is None else last_trigger_reason,
            "gap_target_minus_theoretical": float(target_equity.iloc[-1] / target_equity.iloc[0] - theoretical_equity.iloc[-1] / theoretical_equity.iloc[0]),
            "gap_actual_minus_target": float(actual_equity.iloc[-1] / actual_equity.iloc[0] - target_equity.iloc[-1] / target_equity.iloc[0]),
            "gap_actual_minus_theoretical": float(actual_equity.iloc[-1] / actual_equity.iloc[0] - theoretical_equity.iloc[-1] / theoretical_equity.iloc[0]),
        }]
        return pd.DataFrame(rows)


class PlotLayer:
    @staticmethod
    def save_line_plot(series: pd.Series, title: str, ylabel: str, filename: str, hline_zero: bool = False) -> None:
        plt.figure(figsize=(10, 6))
        plt.plot(series, linewidth=2)
        if hline_zero:
            plt.axhline(0, linestyle="--", linewidth=1)
        plt.title(title)
        plt.xlabel("日期")
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.savefig(filename, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close()
        print(f"已保存：{filename}")

    @staticmethod
    def save_line_plot_with_limited_ffill(raw_series: pd.Series, title: str, ylabel: str, filename: str,
                                          hline_zero: bool = False, fill_limit: int = PLOT_FILL_LIMIT) -> None:
        plot_series = raw_series.ffill(limit=fill_limit)
        plt.figure(figsize=(10, 6))
        plt.plot(plot_series, linewidth=2, label=f"展示口径（前向填充≤{fill_limit}日）")
        mask_raw = raw_series.notna()
        if mask_raw.any():
            plt.plot(raw_series[mask_raw], linewidth=1.2, alpha=0.9, label="研究/计算口径（原始有效点）")
        if hline_zero:
            plt.axhline(0, linestyle="--", linewidth=1)
        plt.title(title)
        plt.xlabel("日期")
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.legend()
        plt.savefig(filename, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close()
        print(f"已保存：{filename}")

    @staticmethod
    def save_scatter_with_fit(x: pd.Series, y: pd.Series, slope: float, intercept: float,
                              title: str, xlabel: str, ylabel: str, filename: str) -> None:
        plt.figure(figsize=(9, 6))
        plt.scatter(x, y, alpha=0.35)
        x_line = np.linspace(x.min(), x.max(), 100)
        plt.plot(x_line, intercept + slope * x_line, linewidth=2)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.savefig(filename, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close()
        print(f"已保存：{filename}")

    def export_all(self, research: Dict[str, object], fx_result: Optional[Dict[str, object]],
                   target_df: pd.DataFrame, target_perf: pd.DataFrame,
                   exec_detail: pd.DataFrame, tail_df: pd.DataFrame) -> None:
        self.save_scatter_with_fit(
            research["hs300_ret"],
            research["theoretical_pair_ret"],
            research["pair_reg"]["beta"],
            research["pair_reg"]["alpha"],
            "研究口径：理论组合收益 vs 沪深300收益（回归散点）",
            "沪深300 日收益",
            "理论组合日收益",
            "对冲有效性_回归散点.png",
        )
        self.save_line_plot(research["research_beta_raw"], f"研究口径：理论组合对沪深300滚动Beta（窗口={ROLL_WIN}日）", "滚动Beta", "对冲有效性_滚动Beta.png", True)
        self.save_line_plot(research["research_r2_raw"], f"研究口径：理论组合对沪深300滚动R²（窗口={ROLL_WIN}日）", "滚动R²", "对冲有效性_滚动R2.png")
        if fx_result is not None:
            df_reg = fx_result["multi"]["data"]
            self.save_scatter_with_fit(
                df_reg["fx_ret"],
                df_reg["y"],
                fx_result["fx_beta"],
                fx_result["fx_alpha"],
                "汇率敏感性：CATL日收益 vs USDCNY日收益（回归散点）",
                "USDCNY 日收益",
                "CATL 日收益",
                "汇率敏感性_回归散点.png",
            )
        common = pd.concat([
            exec_detail["strategy_ret"].rename("strategy"),
            research["hs300_ret"].rename("mkt"),
            exec_detail["is_active"].rename("active"),
        ], axis=1).dropna()
        roll_beta = pd.Series(np.nan, index=common.index)
        roll_r2 = pd.Series(np.nan, index=common.index)
        for i in range(ROLL_WIN, len(common) + 1):
            sub = common.iloc[i - ROLL_WIN:i]
            sub_active = sub[sub["active"] > 0]
            if len(sub_active) >= max(30, ROLL_WIN // 3):
                b, _, r2, _, _, _ = linreg(sub_active["strategy"], sub_active["mkt"])
                roll_beta.iloc[i - 1] = b
                roll_r2.iloc[i - 1] = r2
        self.save_line_plot_with_limited_ffill(roll_beta, f"交易口径：策略对HS300滚动Beta（窗口={ROLL_WIN}日）", "滚动Beta", "交易评估_滚动Beta.png", True)
        self.save_line_plot_with_limited_ffill(roll_r2, f"交易口径：策略对HS300滚动R²（窗口={ROLL_WIN}日）", "滚动R²", "交易评估_滚动R2.png")
        cost_cum = pd.DataFrame({
            "stock_cost": exec_detail["cost_stock"],
            "hedge_cost": exec_detail["cost_hedge"],
            "borrow_cost": exec_detail["borrow_cost_daily"],
        }, index=exec_detail.index).fillna(0.0).cumsum()
        plt.figure(figsize=(10, 6))
        plt.plot(cost_cum["stock_cost"], linewidth=2, label="股票腿成本累计")
        plt.plot(cost_cum["hedge_cost"], linewidth=2, label="对冲腿成本累计")
        plt.plot(cost_cum["borrow_cost"], linewidth=2, label="借券费累计")
        plt.title("成本分解累计")
        plt.xlabel("日期")
        plt.ylabel("累计成本（净值口径）")
        plt.grid(True)
        plt.legend()
        plt.savefig("交易评估_成本分解累计.png", dpi=PLOT_DPI, bbox_inches="tight")
        plt.close()
        print("已保存：交易评估_成本分解累计.png")
        theoretical_equity = (1 + research["theoretical_pair_ret"]).cumprod() * INITIAL_CAPITAL
        target_equity = target_perf["target_portfolio_equity"]
        actual_equity = exec_detail["equity"]
        plt.figure(figsize=(10, 6))
        plt.plot(theoretical_equity, linewidth=2, label="研究口径（理论组合）")
        plt.plot(target_equity, linewidth=2, label="目标仓位口径（无成本）")
        plt.plot(actual_equity, linewidth=2, label="交易口径（真实执行）")
        plt.title("净值对比")
        plt.xlabel("日期")
        plt.ylabel("净值（元）")
        plt.grid(True)
        plt.legend()
        plt.savefig("净值对比.png", dpi=PLOT_DPI, bbox_inches="tight")
        plt.close()
        print("已保存：净值对比.png")
        drawdown_trade = actual_equity / actual_equity.cummax() - 1
        plt.figure(figsize=(10, 6))
        plt.plot(drawdown_trade, color="red", linewidth=2)
        plt.title("交易口径回撤曲线")
        plt.xlabel("日期")
        plt.ylabel("回撤")
        plt.grid(True)
        plt.savefig("对冲回撤曲线.png", dpi=PLOT_DPI, bbox_inches="tight")
        plt.close()
        print("已保存：对冲回撤曲线.png")
        tail_df.to_csv("monte_carlo_tail_risk.csv", index=False, encoding="utf-8-sig")
        print("已保存：monte_carlo_tail_risk.csv")


class ReportLayer:
    def export_tables(self, research: Dict[str, object], target_df: pd.DataFrame, target_perf: pd.DataFrame,
                      exec_detail: pd.DataFrame, alignment_report: pd.DataFrame) -> None:
        target_df.to_csv("target_portfolio_daily_V15.csv", encoding="utf-8-sig")
        print("已保存：target_portfolio_daily_V15.csv")
        target_perf.to_csv("target_portfolio_performance_V15.csv", encoding="utf-8-sig")
        print("已保存：target_portfolio_performance_V15.csv")
        research_detail = pd.DataFrame({
            "catl_ret": research["catl_ret"],
            "longi_ret": research["longi_ret"],
            "hs300_ret": research["hs300_ret"],
            "theoretical_pair_ret": research["theoretical_pair_ret"],
            "research_beta_raw": research["research_beta_raw"],
            "research_r2_raw": research["research_r2_raw"],
        })
        research_detail.to_csv("research_layer_daily_V15.csv", encoding="utf-8-sig")
        print("已保存：research_layer_daily_V15.csv")
        exec_detail.to_csv("backtest_trade_level_V15.csv", encoding="utf-8-sig")
        print("已保存：backtest_trade_level_V15.csv")
        alignment_report.to_csv("alignment_report_V15.csv", index=False, encoding="utf-8-sig")
        print("已保存：alignment_report_V15.csv")


def main() -> None:
    setup_matplotlib()
    cfg = StrategyConfig()
    data_layer = DataLayer()
    research_layer = ResearchLayer(cfg)
    target_layer = TargetPortfolioLayer(cfg)
    execution_layer = ExecutionLayer(cfg)
    alignment_layer = AlignmentLayer(cfg)
    plot_layer = PlotLayer()
    report_layer = ReportLayer()

    price_data = data_layer.load_stock_data()
    returns = price_data.pct_change().dropna()

    research = research_layer.run_hedge_effectiveness(returns)
    fx_df = data_layer.get_fx_data(returns.index.min(), returns.index.max())
    fx_result = research_layer.run_fx_sensitivity(research["catl_ret"], research["hs300_ret"], fx_df)
    tail_df = research_layer.run_tail_risk(research["theoretical_pair_ret"])

    target_df = target_layer.build_targets(research["catl_ret"], research["longi_ret"], research["hs300_ret"])
    target_perf = alignment_layer.build_target_portfolio_returns(
        target_df, research["catl_ret"], research["longi_ret"], research["hs300_ret"]
    )

    exec_result = execution_layer.execute(
        research["catl_ret"], research["longi_ret"], research["hs300_ret"], target_df
    )
    exec_detail = exec_result["detail"]

    alignment_report = alignment_layer.build_alignment_report(
        research,
        target_df,
        target_perf,
        exec_detail,
        exec_result["entry_dates"],
        exec_result["exit_dates"],
        exec_result["last_trigger_date"],
        exec_result["last_trigger_reason"],
    )

    plot_layer.export_all(research, fx_result, target_df, target_perf, exec_detail, tail_df)
    report_layer.export_tables(research, target_df, target_perf, exec_detail, alignment_report)

    pair_reg = research["pair_reg"]
    print("\n" + "=" * 88)
    print("【V15 三层对账结果摘要】")
    print("=" * 88)
    print(f"研究层：理论组合 Beta={pair_reg['beta']:.4f} | R²={pair_reg['r2']:.4f} | p={pair_reg['p']:.4g}")
    if fx_result is not None:
        print(
            f"研究层汇率：{fx_result['fx_label']} | b(FX)={fx_result['multi']['coef']['fx_ret']:.4f} | "
            f"R²={fx_result['multi']['r2']:.4f} | p={fx_result['multi']['p']['fx_ret']:.4g}"
        )
    print(f"尾部风险：VaR(95%) 最大回撤最差情形 = {tail_df['VaR_95_max_drawdown'].max():.2%}")

    ar = alignment_report.iloc[0]
    print(f"对账：理论收益={ar['theoretical_cum_return']:.2%} | 目标收益={ar['target_cum_return']:.2%} | 实际收益={ar['actual_cum_return']:.2%}")
    print(f"对账：理论Beta={ar['theoretical_beta']:.4f} | 目标Beta={ar['target_beta']:.4f} | 实际Beta={ar['actual_beta']:.4f}")
    print(
        f"执行约束：总成本={ar['total_execution_cost']:.4f} | 活跃比例={ar['active_ratio']:.2%} | "
        f"进场={int(ar['entry_count'])} | 出场={int(ar['exit_count'])} | relaxed_mode_days={int(ar['relaxed_mode_days'])}"
    )
    print(
        f"阻塞统计：cooldown={int(ar['blocked_by_cooldown_days'])}天 | beta_gate={int(ar['blocked_by_beta_gate_days'])}天 | "
        f"reentry_confirm={int(ar['blocked_by_reentry_confirm_days'])}天"
    )
    print("主要输出：research_layer_daily_V15.csv / target_portfolio_daily_V15.csv / target_portfolio_performance_V15.csv")
    print("          backtest_trade_level_V15.csv / alignment_report_V15.csv / monte_carlo_tail_risk.csv / 图表 PNG")
    print(f"注：交易滚动Beta/R² 在原始计算上保留NaN，图中仅做有限前向填充（limit={PLOT_FILL_LIMIT}）以改善展示。")
    print("V15 重点：保留 V14 的 beta/cooldown 放松，但回收过猛的 reentry；重点观察 actual_cum_return 是否回升、gap_actual_minus_target 是否收窄。")


if __name__ == "__main__":
    main()