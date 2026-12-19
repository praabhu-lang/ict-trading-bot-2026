"""Runtime settings.

Precedence: code defaults -> dashboard overrides (control.json in the state store).
Secrets never live here; they come from environment variables only (see `env`).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields

from dotenv import load_dotenv

load_dotenv()

INDEX_0DTE = ("SPY", "QQQ", "XSP")   # daily expiries, $1 strikes
# Cash-settled index options (Mini-SPX = SPX / 10): there are no shares, so no stock fallback.
OPTIONS_ONLY = ("XSP",)
DATA_SYMBOL = {"XSP": "$XSP", "SPX": "$SPX"}   # Schwab market-data symbols for the indexes
GEX_PROXY = {"XSP": ("SPX", 0.1)}       # gexbot covers SPX, not XSP: same levels / 10
VOLUME_PROXY = {"XSP": "SPY"}            # index bars have no volume: SPY trades the same market

# Index ETFs + Mini-SPX plus 18 liquid, high-quality S&P 500 / Nasdaq-100 leaders.
DEFAULT_UNIVERSE = [
    "SPY", "QQQ", "XSP",
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA",
    "JPM", "LLY", "V", "MA", "COST", "NFLX", "AMD", "ORCL", "WMT", "XOM",
]

# Trading platforms selectable in the dashboard (Schwab is market data only).
BROKERS = {
    "alpaca_paper": "Alpaca (paper)",
    "alpaca_live": "Alpaca (live)",
    "ibkr": "Interactive Brokers (experimental)",
}
LIVE_BROKERS = {"alpaca_live", "ibkr"}

STRATEGIES = {"vrz": "VRZ sweep-and-reject (universe)", "first_candle": "First 5-min candle breakout (SPY/QQQ options)"}
FC_MODES = {"smart": "Smart rule (gap-graded 0DTE/1DTE, phases, monitor)", "classic": "Classic (one size, fixed delta)"}
FC_EXIT_MODES = {"target": "3x target + break-even", "trail": "No target, trail 1x range off the best (variant G)"}
NEWS_LLM_MODES = {"off": "Off (keywords only)", "shadow": "Shadow (log the LLM verdict, never block)",
                  "veto": "Veto (LLM can block an entry)"}
GEX_GATE_MODES = {"off": "Off (trade every ACTIVE idea)", "shadow": "Shadow (record what the gate would skip)",
                  "enforce": "Enforce (losing setups get 0 contracts, still tracked)"}
GEX_FLIP_RULES = {"classic": "Classic (flip + 15 min drift)", "shadow": "Shadow (classic trades, strict tracked aside)",
                  "strict": "Strict (test, rejection / reclaim close, confirmation bar, 5m momentum)"}
GEX_CONFIRM_RULES = {"off": "Off", "shadow": "Shadow (classic trades, confirmed tracked aside)",
                     "enforce": "Enforce (flip / momentum setups trade only once confirmed)"}
VOL_DEBATE_MODES = {"off": "Off", "broker": "On: bracket orders on the bot's paper account (paper broker only)"}
DEBATE_MODES = {"off": "Off", "paper": "Paper (scan -> bull / bear -> judge, simulated fills, never orders)",
                "broker": "Broker: the judge's TRADE calls buy the option on the bot's paper account (paper book kept too)"}


def env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def live_trading_allowed() -> bool:
    """Second key for live money: must be set on the Cloud Run job, not just in the dashboard."""
    return (env("ALLOW_LIVE_TRADING", "false") or "").lower() == "true"


@dataclass
class Settings:
    # --- platform / control ---
    broker: str = "alpaca_paper"
    auto_trade: bool = True          # False = alerts only, no orders
    paused: bool = False             # blocks new entries; exits are always managed
    universe: list[str] = field(default_factory=lambda: list(DEFAULT_UNIVERSE))

    # --- session rules (minutes) ---
    no_trade_open_minutes: int = 15
    last_entry_minutes_before_close: int = 60
    flatten_minutes_before_close: int = 15
    event_buffer_minutes: int = 30

    # --- capital & risk ---
    # Sizing equity = starting_capital + bot's cumulative realized P&L (profits reinvested),
    # capped at the broker account's equity. 0 = use the full account equity.
    starting_capital: float = 10_000.0   # options pool (first-candle sizes on this + realized option P&L)
    stock_capital: float = 10_000.0      # stock pool (VRZ paper stock trades: this + their realized P&L)
    account_start: float = 100_000.0     # Alpaca paper deposit (2026-09-22): the first page's "since start"
    reserve_capital: float = 0.0         # never deployed (live: 40k since Dec 2026): pools and real orders stay within account - reserve
    # --- strategy sleeves (src/strategy/sleeves.py; Dec 19 2026, user's request) ---
    # Every strategy on the Alpaca paper account trades its own sleeve: sleeve_capital + its own realized P&L since
    # sleeve_start. First-candle, GEX SPY/QQQ, GEX single stocks, SPY call credit spread, VP sweep, Top-20.
    sleeve_capital: float = 10_000.0
    sleeve_start: str = "2026-12-21"
    options_allocation_pct: float = 0.20
    risk_per_trade_pct: float = 0.02
    stock_allocation_pct: float = 0.50
    max_trades_per_day: int = 3
    max_open_positions: int = 2
    daily_loss_limit_pct: float = 0.10
    max_total_risk_pct: float = 0.05     # all open positions together lose <= 5% of equity if every stop hits

    # --- signal quality ---
    # Validated on 2025 (picked) and 2026 (unseen) data, 20 tickers - see docs/strategy_research.md.
    min_convergence: int = 80            # 80 = all core confluences (VRZ + volume spike + SPY + daily trend)
    # Options only at this score; below it the stock is traded with the VRZ stop. 101 = stocks only (default):
    # in the 2025/2026 backtests 0DTE options lost money even on A+ setups, while stocks were profitable in both.
    option_min_score: int = 101
    min_volume_spike: float = 1.5        # rejection candle volume vs the average of the previous 20 bars
    max_volume_spike: float = 2.5        # above this (news-driven bars) the edge disappeared
    require_spy_align: bool = True       # SPY on the trade side of its VWAP
    require_trend_align: bool = True     # prior close vs 20-day average agrees with the trade
    target_r: float = 2.0                # underlying target = 2x the risk to the VRZ stop (1:2)
    momentum_setup: bool = False         # zone-break continuation; only at a GEX key level (wall or flip)
    min_rvol: float = 1.2
    min_reward_risk: float = 1.5

    # --- option selection & exits ---
    # ~2-week expiry: intraday holds lose little to theta (0DTE decay ate the edge in the backtests).
    option_min_dte: int = 14            # earliest expiry at least this many calendar days out is used
    option_max_dte: int = 21
    option_min_price: float = 0.50
    option_max_spread_pct: float = 0.10
    option_delta_min: float = 0.35
    option_delta_max: float = 0.60
    option_stop_pct: float = 0.50
    option_target_pct: float = 1.00  # 1:2 risk:reward against the 50% premium stop
    trailing_stop: bool = False          # backtests: the trail cut winners before the 1:2 target
    option_exit_on_underlying_target: bool = True  # take option profit when the stock reaches its 2R target
    trail_activate_pct: float = 0.30
    trail_giveback_pct: float = 0.15
    momentum_exit: bool = True

    # --- LLM news judge (NVIDIA_API_KEY, src/agents/llm.py) ---
    # shadow: verdicts logged next to each signal (kv news_llm_log) for review; veto: a "block" verdict, or
    # sentiment >= 0.5 against the trade, blocks the entry. Not backtestable (no historical news), so shadow first.
    news_llm_mode: str = "shadow"

    # --- stock fallback ---
    allow_short_stock: bool = True

    # --- strategy ---
    # vrz: VRZ sweep-and-reject on the universe (above). first_candle: SPY/QQQ first 5-minute candle breakout
    # with one short-dated option (src/strategy/first_candle.py; backtest src/backtest_orb5.py).
    strategy: str = "vrz"
    fc_tickers: list[str] = field(default_factory=lambda: ["SPY", "QQQ"])
    fc_premium_pct: float = 0.10         # premium per trade, share of trading equity (profits compound)
    fc_delta: float = 0.30
    fc_friday_dte: int = 1               # Friday: next trading day's expiry (Mon-Thu: 0DTE)
    fc_target_mult: float = 3.0          # target = 3x the first candle's range on the underlying
    fc_breakeven_after: float = 1.0      # after 1x range our way, exit if it comes back to the entry
    fc_no_progress_frac: float = 0.5     # at 11:00 ET, exit if it has not moved 0.5x range our way
    fc_last_break_bar: int = 3           # breakout must close on the 09:35-09:45 bars
    fc_skip_fomc_cpi: bool = True        # no trades at all on FOMC decision / CPI days
    fc_kill_lookback: int = 20
    fc_kill_min_winrate: float = 0.25
    fc_kill_drawdown: float = 0.15
    # "smart": the gap-graded rule from src/backtest_selector.py (spy_gap + gap0dte + grade). "classic": the
    # original one-size first-candle rule above (fc_premium_pct, fc_delta, fc_friday_dte, kill switch).
    fc_mode: str = "smart"
    fc_gap_delta: float = 0.30           # gap agrees with the break: 0DTE at this delta
    fc_nogap_delta: float = 0.40         # gap against (QQQ only): next-day expiry at this delta
    fc_prem_qqq_gap: float = 0.07        # base premium % of trading equity per grade (x fc_size_scale)
    fc_prem_spy_gap: float = 0.05
    fc_prem_nogap: float = 0.05
    fc_defensive_pct: float = 0.02       # defensive profile: fixed premium %, not scaled
    # Phase 1 ($10k -> $50k). Was 2.0 (10-14% premium per trade); cut 2026-12-14 after live 1/8, -$1,092 and
    # -$1,422 single losses: 0.4x the grades = 2-2.8% premium per trade.
    fc_size_scale: float = 0.4
    fc_max_trade_pct: float = 0.03       # hard cap on one trade's premium (its max loss), share of trading equity;
                                         # a trade where even 1 contract costs more is skipped
    fc_phase2_equity: float = 50_000.0   # once trading equity first reaches this ...
    fc_phase2_scale: float = 0.5         # ... size is cut to this x the phase-1 size (5-7%)
    fc_floor_equity: float = 5_000.0     # phase 1 hard floor: no new trades below it
    fc_phase2_floor: float = 35_000.0    # floor once phase 2 has been reached
    fc_halfsize_lookback: int = 10       # half size while the last N trades average a loss (option return)
    fc_monitor: bool = True              # monitor C: profile from the last fc_monitor_lookback smart-rule signals
    fc_monitor_lookback: int = 50
    fc_skip_fomc_adjacent: bool = True   # also skip the session before and after an FOMC decision
    fc_exit_mode: str = "target"         # target: 3x target + break-even | trail: no target, exit fc_trail_x x range
    fc_trail_after: float = 1.0          # off the best move once it reaches fc_trail_after x range (variant G,
    fc_trail_x: float = 1.0              # results/fc_exit_variants.csv); the 11:00 no-progress exit applies to both
    fc_entry_chase_pct: float = 0.10    # entry ladder unfilled: chase the live ask up to +10% over the quoted ask
    fc_entry_chase_rounds: int = 3       # re-quotes while chasing (one order wait each); 0 = never above the ask

    # --- Biotech pre-market gap-up: PAPER ONLY, simulated on Schwab quotes (src/strategy/biotech_gap.py) ---
    bio_paper: bool = False             # off 2026-12-14: 0/3, -$1,057 since Jun 4 (paper review)
    bio_min_gap: float = 0.30            # pre-market last >= prev close x 1.30
    bio_min_price: float = 1.0
    bio_min_dollar_vol: float = 5e6      # avg daily $ volume (10-day avg volume x prev close)
    bio_risk_pct: float = 0.05           # loss at the stop, share of the stock pool (stock_capital + P&L)
    bio_max_pos_pct: float = 0.25        # position value cap, share of the stock pool
    bio_stop_pct: float = 0.15
    bio_rr: float = 2.0                  # target = 2 x the stop distance (+30%)
    bio_max_hold: int = 20               # sessions
    bio_max_open: int = 2
    bio_slip: float = 0.01               # paid over the pre-market ask
    # LLM catalyst check (src/agents/llm.py judge_catalyst): are results / an FDA decision actually out, or only a
    # webcast or PDUFA date ahead? shadow: verdict stored on the decision and the paper trade; veto: skip unless
    # it confirms positive released news. Shadow first, to compare its calls with the paper trades' outcomes.
    bio_llm_mode: str = "shadow"

    # --- FOMC reaction trade: PAPER ONLY, simulated on live Schwab quotes (src/strategy/fomc_react.py) ---
    fomc_paper: bool = True
    fomc_symbol: str = "SPX"             # 0DTE SPXW options
    fomc_qty: int = 1
    fomc_delta: float = 0.50
    fomc_stop_pct: float = 0.75          # stop on SPY, % from the entry price
    fomc_rr: float = 1.5                 # target = fomc_rr x the stop
    fomc_exit: str = "15:45"             # time exit, ET
    fomc_fee: float = 1.50               # $ per contract per side

    # --- Last-45-minute fade: PAPER ONLY, XSP 0DTE debit spread held to cash settlement (src/strategy/last45.py) ---
    l45_paper: bool = False              # off 2026-12-14: -$949 over 13 since Jun 4 (paper review)
    l45_symbol: str = "XSP"              # cash-settled Mini-SPX, daily expiries, $1 strikes
    l45_budget: float = 300.0            # $ per day: debit x 100 x spreads + fees (one spread is ~$160)
    l45_min_votes: int = 2               # net fade votes (of 5) needed to trade
    l45_fee: float = 0.65                # $ per contract per leg, entry only (cash settled)

    # --- QQQ +2 sigma VWAP fade: PAPER ONLY, four books of 1DTE puts 1 strike ITM (src/strategy/qqq_fade.py) ---
    qf_paper: bool = True
    qf_flat_qty: int = 6                 # puts in the two flat books (the scale-in books build up to 1+2+3)
    qf_require_pos_gamma: bool = True    # only above the 0DTE zero-gamma level (gexbot, else Schwab); skip when unknown
    qf_fee: float = 0.65                 # $ per contract per side
    qf_books_off: list[str] = field(default_factory=lambda: ["flat_confirm"])  # 2026-12-18: -$329 over 6, -$1,132 since Dec 15
    qf_now_books: bool = False           # flat_now / scale_now: off 2026-12-14, negative since Jun 4; the confirm
                                         # books (flat +$803, scale +$515) keep running

    # --- Top-20 confluence options book, PAPER ONLY (src/strategy/top20.py; Dec 18 2026, user's request) ---
    top20_paper: bool = True             # the engine step; with top20_broker the chosen book trades on Alpaca
    top20_broker: bool = True            # Dec 19 2026, user: real orders on the PAPER account, no simulation
    top20_book: str = "base"             # base (the five backtested votes) | news (+ the LLM news vote)
    top20_risk_pct: float = 0.02         # max loss of one trade (debit, or width - credit), share of the sleeve
    top20_max_open: int = 5

    # --- OPRA multi-leg package flow (src/data/opra_flow.py -> src/strategy/flow_filter.py; Dec 19 2026) ---
    # Read-only: classifies SPY/QQQ complex prints (verticals, condors, straddles...) into ledger table
    # flow_packages for the dashboard. No orders, no strategy decisions use it yet.
    flow_watch: bool = True
    flow_tickers: list[str] = field(default_factory=lambda: ["SPY", "QQQ"])
    flow_codes: str = "fghijlmtknopqrs"  # OPRA conditions kept (all multi-leg + stock-tied; spec scope = "mptgh")
    flow_strikes: int = 20               # +- $1 strikes around spot, next 2 expiries
    flow_min_notional: float = 25_000.0  # multi-leg packages at least this premium (Dec 18: ~420 of ~29k kept)
    flow_every_minutes: int = 5          # fetch window size; trades are 16 min delayed on the free data plan
    flow_keep_days: int = 10             # ledger retention (the dashboard downloads the ledger)

    # --- SPY/QQQ volume-profile sweep + VWAP + absorption: PAPER ONLY, 0DTE ATM call/put (src/strategy/vp_sweep.py) ---
    vps_paper: bool = True               # on 2026-12-18 at the user's request (backtest: +5.8% / -1.6% per trade)
    vps_qty: int = 1                     # contracts per signal (simulated book only)
    vps_broker: bool = True              # Dec 19 2026, user: real orders on the PAPER account, no simulation
    vps_risk_pct: float = 0.03           # premium of one trade, share of the sleeve (the option stop is -50%)
    vps_fee: float = 0.65                # $ per contract per side

    # --- VRZ universe scan as PAPER trades while first_candle is the strategy (simulated stock trades) ---
    vrz_paper: bool = False              # off 2026-12-14: -$353 over 20 since Jun 4 (paper review)

    # --- GEX ideas (dashboard tab): PAPER tracking of every ACTIVE call/put idea (src/strategy/gex_plan.py) ---
    gex_ideas: bool = True
    gex_risk_per_idea: float = 100.0     # $ each idea risks (stop on the underlying x delta + spread), not 1 contract
    gex_gate_mode: str = "shadow"        # off | shadow | enforce - learned per-setup on/off (src/strategy/gex_learn.py)
    gex_flip_rules: str = "shadow"       # classic | shadow | strict - confirmed flip rejection / reclaim (gex_plan)
    gex_confirm_rules: str = "shadow"    # off | shadow | enforce - 2 closes past the flip + SPY/QQQ/SPX agree (gex_plan)
    gex_broker: bool = False             # send gex_plan.broker_filter ideas to the (paper) broker, booked in the ledger
    gex_broker_qty: int = 1              # unused since the sleeves: contracts = gex_broker_risk_pct of the sleeve
    gex_broker_risk_pct: float = 0.03    # premium (= max loss) of one GEX broker trade, share of its sleeve
    gex_broker_chase_pct: float = 0.10   # entry ladder unfilled: chase the live ask up to +10% over the quoted ask
    gex_broker_chase_rounds: int = 3     # (never past the premium cap / reserve room); 0 rounds = never above the ask
    # Single-stock "Rejected at gamma flip" puts to the (paper) broker (gex_plan.stock_broker_filter), 1 contract.
    gex_broker_stocks: bool = True       # on 2026-12-14 at the user's request (+12.2R / 43 paper ideas)
    gex_broker_stock_max_premium: float = 300.0   # 1 contract costing more is skipped (premium = the max loss)
    gex_broker_stock_max_open: int = 3
    gex_broker_stock_max_per_day: int = 4   # own limits: not counted in max_open_positions / max_trades_per_day
    # SPY 0DTE call credit spread at the call wall on negative-gamma down days (src/strategy/credit_spread.py).
    cs_broker: bool = True               # orders on the bot's PAPER account only (Dec 16 2026, user's request)
    cs_capital: float = 10_000.0         # sleeve (+ its realized P&L) the size is taken from
    cs_risk_pct: float = 0.08            # full loss of all spreads <= this share of the sleeve
    cs_width: float = 2.0
    cs_max_qty: int = 10
    cs_min_credit: float = 0.05
    cs_close_buffer: float = 1.0         # at the flatten time buy it back if SPY >= short strike - this; else expire
    # Late rule (Dec 18 2026, user's request): 15:15 ATM / +$3 0DTE call spread, 1 a day, PAPER account only.
    cs_late: bool = True
    cs_late_width: float = 3.0
    cs_late_qty: int = 1
    cs_late_close_buffer: float = 0.0    # from the flatten time on: buy back if SPY >= short strike - this
    cs_cover_assigned: bool = True       # buy back SPY shares assigned from a spread's short call at the next open
    gex_stocks_live: bool = False        # the single-stock slice orders go to the LIVE account (alpaca_live keys +
    gex_live_reserve: float = 0.0        # ALLOW_LIVE_TRADING=true on the job); cash the slice never touches there
    # Setups no longer paper-tracked (2026-12-14 review, Jun 4-Dec 11): put-wall bounce -13.7R over 95, flip reclaim
    # -10.1R, momentum below flip negative. Paper books only: the gex_broker slice is unchanged.
    gex_paper_off: list[str] = field(default_factory=lambda: [
        "Put-wall bounce (positive gamma)", "Gamma-flip reclaim", "Momentum below flip (negative gamma)"])
    # Single stocks paper-track only setups starting with one of these (2026-12-18 review, Oct 19-Dec 16: stocks
    # -19.5R over 234 ideas, but "Rejected at gamma flip" +13.2R over 43). SPY/QQQ/SPX/XSP/IWM/DIA keep every setup.
    gex_stock_setups: list[str] = field(default_factory=lambda: ["Rejected at gamma flip"])
    # --- Trade debate (src/agents/debate.py): scanner -> bull agent / bear agent -> judge, PAPER book only ---
    debate_mode: str = "off"             # off | paper | broker. Off 2026-12-14: judge TRADE calls 0/3, debate_log -$236
    debate_capital: float = 5_000.0      # broker sleeve; notional per trade <= (this + its realized P&L) / debate_max_open
    debate_risk_per_trade: float = 100.0  # $ lost if the underlying hits the judge's stop (sets the contracts)
    debate_max_open: int = 2
    debate_max_per_day: int = 4
    debate_max_contracts: int = 5
    tm_mode: str = "shadow"              # off | shadow - time-machine odds logged on each GEX idea (src/strategy/timemachine.py)
    debate_max_per_scan: int = 3         # ideas debated per 5-min scan, in parallel (3+ LLM calls each, <= 240 s)
    # --- Stock debate slice (src/agents/vol_debate.py): volume scan -> bull / bear -> judge -> bracket order ---
    vol_debate_mode: str = "off"         # off | broker (paper broker only; booked in the ledger, notes vol_debate|).
                                         # Off since 2026-11-19: -$26 on 2 broker trades; only proven books trade
    vol_capital: float = 10_000.0        # the slice's own sleeve; sizing uses this + its realized P&L
    vol_risk_pct: float = 0.01           # loss at the stop, share of the sleeve
    vol_max_open: int = 3                # open positions at once; each capped at sleeve / vol_max_open notional
    vol_max_per_day: int = 6
    vol_min_rvol: float = 1.5            # today's volume vs the 5-session average up to the same time
    vol_per_scan: int = 2                # candidates debated per 15-min scan
    vol_universe: int = 20               # most traded names scanned
    vol_allow_short: bool = True         # the judge may SELL short

    # --- extra blackout events added from the dashboard ---
    # [{"date": "2026-10-15", "time": "14:00", "duration_min": 30, "name": "Fed Chair speech"}]
    custom_events: list[dict] = field(default_factory=list)

    # Bounds applied to dashboard overrides so a typo cannot create a dangerous config.
    _BOUNDS = {
        "starting_capital": (0.0, 10_000_000.0),
        "stock_capital": (0.0, 10_000_000.0),
        "reserve_capital": (0.0, 100_000_000.0),
        "options_allocation_pct": (0.0, 0.50),
        "risk_per_trade_pct": (0.0, 0.10),
        "stock_allocation_pct": (0.0, 1.0),
        "max_trades_per_day": (0, 10),
        "max_open_positions": (0, 5),
        "daily_loss_limit_pct": (0.0, 0.25),
        "min_convergence": (50, 100),
        "option_min_score": (50, 101),
        "min_volume_spike": (0.0, 10.0),
        "max_volume_spike": (1.0, 100.0),
        "target_r": (1.0, 5.0),
        "max_total_risk_pct": (0.005, 0.10),
        "min_rvol": (0.0, 5.0),
        "min_reward_risk": (0.5, 5.0),
        "no_trade_open_minutes": (15, 120),
        "last_entry_minutes_before_close": (15, 240),
        "flatten_minutes_before_close": (5, 60),
        "event_buffer_minutes": (30, 120),
        "option_min_dte": (0, 45),
        "option_max_dte": (0, 60),
        "option_min_price": (0.05, 20.0),
        "option_max_spread_pct": (0.01, 0.50),
        "option_delta_min": (0.05, 0.95),
        "option_delta_max": (0.05, 0.95),
        "option_stop_pct": (0.10, 0.90),
        "option_target_pct": (0.10, 5.0),
        "trail_activate_pct": (0.05, 5.0),
        "trail_giveback_pct": (0.02, 1.0),
        "fc_premium_pct": (0.005, 0.20),
        "fc_max_trade_pct": (0.005, 0.20),
        "gex_risk_per_idea": (10.0, 5_000.0),
        "gex_broker_stock_max_premium": (50.0, 2_000.0),
        "gex_broker_stock_max_open": (0, 10),
        "gex_broker_chase_pct": (0.0, 0.25),
        "gex_broker_chase_rounds": (0, 10),
        "gex_broker_stock_max_per_day": (0, 20),
        "gex_live_reserve": (0.0, 100_000_000.0),
        "cs_capital": (0.0, 10_000_000.0),
        "cs_risk_pct": (0.005, 0.5),
        "cs_width": (1.0, 10.0),
        "cs_max_qty": (1, 100),
        "cs_min_credit": (0.01, 2.0),
        "cs_close_buffer": (0.0, 10.0),
        "cs_late_width": (1.0, 10.0),
        "cs_late_qty": (1, 10),
        "cs_late_close_buffer": (0.0, 5.0),
        "debate_max_per_scan": (0, 10),
        "debate_capital": (0.0, 1_000_000.0),
        "debate_risk_per_trade": (10.0, 5_000.0),
        "debate_max_open": (1, 10),
        "debate_max_per_day": (0, 30),
        "debate_max_contracts": (1, 50),
        "vol_capital": (0.0, 1_000_000.0),
        "vol_risk_pct": (0.001, 0.05),
        "vol_max_open": (1, 10),
        "vol_max_per_day": (0, 30),
        "vol_min_rvol": (1.0, 10.0),
        "vol_per_scan": (0, 5),
        "vol_universe": (5, 50),
        "fc_delta": (0.10, 0.80),
        "fc_friday_dte": (0, 3),
        "fc_target_mult": (0.5, 10.0),
        "fc_breakeven_after": (0.0, 5.0),
        "fc_no_progress_frac": (0.0, 3.0),
        "fc_last_break_bar": (1, 12),
        "fc_kill_lookback": (5, 100),
        "fc_kill_min_winrate": (0.0, 0.9),
        "fc_kill_drawdown": (0.05, 0.50),
        "fc_gap_delta": (0.10, 0.80),
        "fc_nogap_delta": (0.10, 0.80),
        "fc_prem_qqq_gap": (0.005, 0.15),
        "fc_prem_spy_gap": (0.005, 0.15),
        "fc_prem_nogap": (0.005, 0.15),
        "fc_defensive_pct": (0.0, 0.10),
        "fc_size_scale": (0.25, 3.0),
        "fc_phase2_equity": (1_000.0, 10_000_000.0),
        "fc_phase2_scale": (0.1, 1.0),
        "fc_floor_equity": (0.0, 10_000_000.0),
        "fc_phase2_floor": (0.0, 10_000_000.0),
        "fc_halfsize_lookback": (3, 50),
        "fc_trail_after": (0.25, 5.0),
        "fc_trail_x": (0.25, 5.0),
        "fc_entry_chase_pct": (0.0, 0.25),
        "bio_min_gap": (0.10, 2.0),
        "bio_min_price": (0.5, 100.0),
        "bio_min_dollar_vol": (1e5, 1e10),
        "bio_risk_pct": (0.001, 0.10),
        "bio_max_pos_pct": (0.01, 0.50),
        "bio_stop_pct": (0.03, 0.50),
        "bio_rr": (0.5, 10.0),
        "bio_max_hold": (1, 60),
        "bio_max_open": (1, 10),
        "bio_slip": (0.0, 0.05),
        "fc_entry_chase_rounds": (0, 10),
        "fc_monitor_lookback": (10, 200),
        "fomc_qty": (1, 10),
        "fomc_delta": (0.10, 0.80),
        "fomc_stop_pct": (0.10, 3.0),
        "fomc_rr": (0.5, 5.0),
        "fomc_fee": (0.0, 10.0),
        "l45_budget": (50.0, 5000.0),
        "l45_min_votes": (1, 5),
        "l45_fee": (0.0, 5.0),
        "qf_flat_qty": (1, 20),
        "qf_fee": (0.0, 5.0),
        "vps_qty": (1, 20),
        "vps_risk_pct": (0.005, 0.20),
        "top20_risk_pct": (0.005, 0.20),
        "top20_max_open": (1, 20),
        "gex_broker_risk_pct": (0.005, 0.20),
        "sleeve_capital": (1_000.0, 1_000_000.0),
        "vps_fee": (0.0, 5.0),
    }

    @classmethod
    def from_overrides(cls, overrides: dict | None) -> "Settings":
        s = cls()
        if not overrides:
            return s
        known = {f.name: f for f in fields(cls)}
        for key, raw in overrides.items():
            if key not in known or key.startswith("_"):
                continue
            current = getattr(s, key)
            try:
                if isinstance(current, bool):
                    value = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "yes", "on")
                elif isinstance(current, int):
                    value = int(raw)
                elif isinstance(current, float):
                    value = float(raw)
                elif isinstance(current, list):
                    value = list(raw)
                else:
                    value = raw
            except (TypeError, ValueError):
                continue
            if key in cls._BOUNDS:
                lo, hi = cls._BOUNDS[key]
                value = type(current)(min(max(value, lo), hi))
            setattr(s, key, value)
        if s.strategy not in STRATEGIES:
            s.strategy = "vrz"
        if s.fc_mode not in FC_MODES:
            s.fc_mode = "smart"
        if s.fc_exit_mode not in FC_EXIT_MODES:
            s.fc_exit_mode = "target"
        if s.news_llm_mode not in NEWS_LLM_MODES:
            s.news_llm_mode = "shadow"
        if s.bio_llm_mode not in NEWS_LLM_MODES:
            s.bio_llm_mode = "shadow"
        if s.gex_gate_mode not in GEX_GATE_MODES:
            s.gex_gate_mode = "shadow"
        if s.gex_flip_rules not in GEX_FLIP_RULES:
            s.gex_flip_rules = "shadow"
        if s.gex_confirm_rules not in GEX_CONFIRM_RULES:
            s.gex_confirm_rules = "shadow"
        if s.debate_mode not in DEBATE_MODES:
            s.debate_mode = "paper"
        if s.tm_mode not in ("off", "shadow"):
            s.tm_mode = "shadow"
        if s.vol_debate_mode not in VOL_DEBATE_MODES:
            s.vol_debate_mode = "off"
        if s.broker not in BROKERS:
            s.broker = "alpaca_paper"
        s.universe = [t.strip().upper() for t in s.universe if str(t).strip()] or list(DEFAULT_UNIVERSE)
        if s.option_delta_min > s.option_delta_max:
            s.option_delta_min, s.option_delta_max = s.option_delta_max, s.option_delta_min
        return s

    def trading_equity(self, account_equity: float, realized_pnl: float) -> float:
        room = max(0.0, account_equity - self.reserve_capital)
        if self.starting_capital <= 0:
            return room
        return max(0.0, min(room, self.starting_capital + realized_pnl))

    def stock_equity(self, account_equity: float, realized_pnl: float) -> float:
        """Stock pool: stock_capital + its realized P&L, capped at account - reserve (0 = all of that)."""
        room = max(0.0, account_equity - self.reserve_capital)
        if self.stock_capital <= 0:
            return room
        return max(0.0, min(room, self.stock_capital + realized_pnl))

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_live(self) -> bool:
        return self.broker in LIVE_BROKERS
