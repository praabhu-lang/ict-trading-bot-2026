"""Classify grouped multi-leg OPRA packages into option structures and infer the likely aggressor side.

A *package* is one multi-leg print reported with an OPRA complex/floor/auction condition: several legs sharing
a timestamp (src/data/opra_flow.py groups Alpaca option trades into packages).  OPRA trade conditions:

  f MLET multi-leg auto-electronic       g MLAT multi-leg auction          h MLCT multi-leg cross
  i MLFT multi-leg floor                 j MESL multi-leg electronic vs single legs
  l MASL multi-leg auction vs single legs                                   m MFSL multi-leg floor vs single legs
  t CBMO multi-leg floor, proprietary products
  k TLAT stock-options auction           n TLET stock-options electronic   o TLCT stock-options cross
  p TLFT stock-options floor             q TESL / r TASL / s TFSL stock-options vs single legs

``PACKAGE_CODES`` (m, p, t, g, h) is the original floor/auction scope; ``MULTI_LEG_CODES`` is every multi-leg and
stock-tied condition (on SPY 0DTE the electronic ``f`` / ``j`` packages are as common as auctions).  Stock-options
codes (k, n, o, p, q, r, s) are classified ``STOCK_TIED_COMBO``.  For each package this module

1. aligns every leg's execution price with the prevailing NBBO **at or before** the trade timestamp (never a quote
   from after the print):  ``AT_ASK`` -> the aggressor likely bought, ``AT_BID`` -> likely sold, ``MID`` strictly
   between, ``UNKNOWN`` when the quote is missing or crossed.  When a market is so narrow that a price is within
   tolerance of both sides, the nearer side wins and an exact tie is ``MID``;
2. classifies the strike/expiry/ratio geometry (verticals, straddles, strangles, risk reversals, calendars /
   diagonals, iron condors / flies, butterflies, ratio spreads, stock-tied combos, anything else as
   ``COMPLEX_CUSTOM``).  Geometry never depends on the side, so ``MID`` / ``UNKNOWN`` packages are still
   classified, with ``side_confidence`` ``LOW`` or ``NONE``;
3. derives the package economics (net price per package unit, notional) and a directional bias;
4. stores packages in SQLite (``flow_packages``) and aggregates them for dashboards
   (:func:`summarize_institutional_flow`).

Two structures beyond the original list are reported because they are common and would otherwise be mislabelled:
``SYNTHETIC`` (call and put at the same strike traded on opposite sides) and ``SINGLE_LEG`` (a one-leg print that
carries a package condition).  A call and a put at different strikes whose sides are both unknown cannot be told
apart from a risk reversal; it is reported as a ``STRANGLE`` with ``VOL_UNKNOWN``.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from functools import reduce
from math import gcd
from typing import Iterable, Mapping, Optional, Sequence

CONTRACT_MULTIPLIER = 100
PACKAGE_CODES = frozenset({"m", "p", "t", "g", "h"})       # OPRA multi-leg floor / auction conditions
STOCK_TIED_CODES = frozenset({"k", "n", "o", "p", "q", "r", "s"})   # stock-options (tied to stock) conditions
MULTI_LEG_CODES = frozenset(set("fghijlmt") | STOCK_TIED_CODES)
STOCK_TIED_TAGS = frozenset({"STOCK_TIED", "TIED_TO_STOCK", "QCC_STOCK", "STOCK_CROSS", "STOCK_AUCTION"})
DEFAULT_TOLERANCES: dict[str, float] = {"SPY": 0.01, "XSP": 0.01, "SPXW": 0.05, "SPX": 0.05}
DEFAULT_TOLERANCE = 0.01


class QuoteAlignment(str, Enum):
    AT_ASK = "AT_ASK"
    AT_BID = "AT_BID"
    MID = "MID"
    UNKNOWN = "UNKNOWN"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class Structure(str, Enum):
    VERTICAL_CALL = "VERTICAL_CALL"
    VERTICAL_PUT = "VERTICAL_PUT"
    STRADDLE = "STRADDLE"
    STRANGLE = "STRANGLE"
    RISK_REVERSAL = "RISK_REVERSAL"
    SYNTHETIC = "SYNTHETIC"
    CALENDAR = "CALENDAR"
    DIAGONAL = "DIAGONAL"
    IRON_CONDOR = "IRON_CONDOR"
    IRON_FLY = "IRON_FLY"
    BUTTERFLY = "BUTTERFLY"
    RATIO_SPREAD = "RATIO_SPREAD"
    STOCK_TIED_COMBO = "STOCK_TIED_COMBO"
    SINGLE_LEG = "SINGLE_LEG"
    COMPLEX_CUSTOM = "COMPLEX_CUSTOM"


#: The spec's family name for calendars and diagonals (``structure_family`` on the result).
CALENDAR_DIAGONAL = "CALENDAR_DIAGONAL"


class Bias(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL_VOL = "NEUTRAL_VOL"
    UNKNOWN = "UNKNOWN"


class VolTag(str, Enum):
    LONG_VOL = "LONG_VOL"
    SHORT_VOL = "SHORT_VOL"
    VOL_UNKNOWN = "VOL_UNKNOWN"


class SpreadTag(str, Enum):
    DEBIT_SPREAD = "DEBIT_SPREAD"
    CREDIT_SPREAD = "CREDIT_SPREAD"


class Confidence(str, Enum):
    HIGH = "HIGH"      # every leg printed at the bid or the ask
    LOW = "LOW"        # some legs at bid/ask, others mid/unknown
    NONE = "NONE"      # no leg side could be inferred


# ------------------------------------------------------------------------------------------------ data types
@dataclass(frozen=True)
class Quote:
    timestamp: datetime
    bid: Optional[float]
    ask: Optional[float]


@dataclass(frozen=True)
class Leg:
    """One executed leg.  ``right`` is ``"C"``, ``"P"`` or ``"S"`` (a stock leg of a stock-tied package).
    ``bid`` / ``ask`` may be supplied pre-aligned; otherwise they are looked up in a :class:`QuoteBook`."""
    expiry: Optional[date]
    right: str
    strike: Optional[float]
    size: int
    price: float
    timestamp: datetime
    symbol: str = ""
    bid: Optional[float] = None
    ask: Optional[float] = None

    @property
    def contract_key(self) -> tuple:
        return (self.expiry, self.right, self.strike)


@dataclass(frozen=True)
class Package:
    timestamp: datetime
    underlying: str
    legs: tuple[Leg, ...]
    opra_codes: frozenset[str] = frozenset()
    tags: frozenset[str] = frozenset()
    exchange_id: Optional[str] = None
    package_id: Optional[str] = None
    bucket: Optional[str] = None


@dataclass
class AlignedLeg:
    leg: Leg
    alignment: QuoteAlignment
    side: Optional[Side]
    ratio: int = 1
    bid: Optional[float] = None
    ask: Optional[float] = None

    def as_dict(self) -> dict:
        lg = self.leg
        return {
            "symbol": lg.symbol, "expiry": lg.expiry.isoformat() if lg.expiry else None, "right": lg.right,
            "strike": lg.strike, "size": lg.size, "ratio": self.ratio, "price": lg.price,
            "timestamp": lg.timestamp.isoformat(), "bid": self.bid, "ask": self.ask,
            "alignment": self.alignment.value, "side": self.side.value if self.side else None,
        }


@dataclass
class ClassifiedPackage:
    package_id: str
    timestamp: datetime
    underlying: str
    bucket: str
    opra_codes: frozenset[str]
    exchange_id: Optional[str]
    structure_type: Structure
    structure_family: str
    directional_bias: Bias
    side_confidence: Confidence
    legs: list[AlignedLeg]
    vol_tag: Optional[VolTag] = None
    spread_tag: Optional[SpreadTag] = None
    net_package_price: float = 0.0
    net_price_signed: bool = False
    total_notional: float = 0.0
    signed_notional: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    @property
    def leg_count(self) -> int:
        return len(self.legs)


# --------------------------------------------------------------------------------------------- NBBO lookup
class QuoteBook:
    """NBBO history per contract with as-of lookup (latest quote at or before a time; never a later one)."""

    def __init__(self) -> None:
        self._times: dict[tuple, list[datetime]] = {}
        self._quotes: dict[tuple, list[Quote]] = {}

    def add(self, contract_key: tuple, quote: Quote) -> None:
        ts, qs = self._times.setdefault(contract_key, []), self._quotes.setdefault(contract_key, [])
        i = bisect.bisect_right(ts, quote.timestamp)
        ts.insert(i, quote.timestamp)
        qs.insert(i, quote)

    def nbbo_at(self, contract_key: tuple, when: datetime) -> Optional[Quote]:
        ts = self._times.get(contract_key)
        if not ts:
            return None
        i = bisect.bisect_right(ts, when) - 1
        return self._quotes[contract_key][i] if i >= 0 else None


def tolerance_for(underlying: str, overrides: Optional[Mapping[str, float]] = None) -> float:
    table = {**DEFAULT_TOLERANCES, **(overrides or {})}
    return table.get(underlying.upper(), DEFAULT_TOLERANCE)


def classify_quote(price: float, bid: Optional[float], ask: Optional[float], tol: float) -> QuoteAlignment:
    """Where a print sits against its NBBO.  Missing, negative or crossed quotes -> UNKNOWN."""
    if bid is None or ask is None or bid < 0 or ask <= 0 or bid > ask:
        return QuoteAlignment.UNKNOWN
    near_ask, near_bid = price >= ask - tol, price <= bid + tol
    if near_ask and near_bid:                         # market narrower than 2 x tol: the nearer side wins
        d_ask, d_bid = abs(ask - price), abs(price - bid)
        if abs(d_ask - d_bid) < 1e-9:
            return QuoteAlignment.MID
        return QuoteAlignment.AT_ASK if d_ask < d_bid else QuoteAlignment.AT_BID
    if near_ask:
        return QuoteAlignment.AT_ASK
    if near_bid:
        return QuoteAlignment.AT_BID
    return QuoteAlignment.MID


def align_leg(leg: Leg, tol: float, book: Optional[QuoteBook] = None) -> AlignedLeg:
    bid, ask = leg.bid, leg.ask
    if (bid is None or ask is None) and book is not None:
        q = book.nbbo_at(leg.contract_key, leg.timestamp)
        if q is not None:
            bid, ask = q.bid, q.ask
    if leg.right.upper() == "S" and (bid is None or ask is None):
        return AlignedLeg(leg, QuoteAlignment.UNKNOWN, None, bid=bid, ask=ask)
    a = classify_quote(leg.price, bid, ask, tol)
    side = {QuoteAlignment.AT_ASK: Side.BUY, QuoteAlignment.AT_BID: Side.SELL}.get(a)
    return AlignedLeg(leg, a, side, bid=bid, ask=ask)


def side_confidence(legs: Sequence[AlignedLeg]) -> Confidence:
    known = sum(1 for a in legs if a.side is not None)
    if known == 0:
        return Confidence.NONE
    return Confidence.HIGH if known == len(legs) else Confidence.LOW


# ------------------------------------------------------------------------------------------- classification
def _sort_key(a: AlignedLeg) -> tuple:
    lg = a.leg
    return (lg.expiry or date.min, lg.right.upper(), lg.strike if lg.strike is not None else float("-inf"))


def _merge_same_contract(legs: list[AlignedLeg]) -> list[AlignedLeg]:
    """Legs reported twice for one contract (e.g. a butterfly body as two prints) are merged when their sides
    agree, so 1:1:1:1 prints of a fly become 1:2:1."""
    out: list[AlignedLeg] = []
    for a in legs:
        prev = out[-1] if out else None
        if prev and prev.leg.contract_key == a.leg.contract_key and prev.side == a.side:
            total = prev.leg.size + a.leg.size
            px = (prev.leg.price * prev.leg.size + a.leg.price * a.leg.size) / total
            merged = Leg(prev.leg.expiry, prev.leg.right, prev.leg.strike, total, px, prev.leg.timestamp,
                         prev.leg.symbol, prev.bid, prev.ask)
            out[-1] = AlignedLeg(merged, prev.alignment, prev.side, bid=prev.bid, ask=prev.ask)
        else:
            out.append(a)
    return out


def _normalize_ratios(legs: list[AlignedLeg]) -> list[int]:
    sizes = [max(abs(a.leg.size), 1) for a in legs]
    g = reduce(gcd, sizes)
    ratios = [s // g for s in sizes]
    for a, r in zip(legs, ratios):
        a.ratio = r
    return ratios


def _fill_pair(s1: Optional[Side], s2: Optional[Side], opposite: bool) -> tuple[Optional[Side], Optional[Side]]:
    """Infer a missing leg side from the other leg of a two-leg structure (spread = opposite, vol = same)."""
    flip = {Side.BUY: Side.SELL, Side.SELL: Side.BUY}
    if s1 is None and s2 is not None:
        s1 = flip[s2] if opposite else s2
    elif s2 is None and s1 is not None:
        s2 = flip[s1] if opposite else s1
    return s1, s2


def _result(pkg: Package, legs: list[AlignedLeg], structure: Structure, bias: Bias, family: Optional[str] = None,
            vol: Optional[VolTag] = None, spread: Optional[SpreadTag] = None,
            notes: Optional[list[str]] = None) -> ClassifiedPackage:
    return ClassifiedPackage(
        package_id=pkg.package_id or package_id_for(pkg), timestamp=pkg.timestamp, underlying=pkg.underlying,
        bucket=pkg.bucket or dte_bucket(pkg), opra_codes=pkg.opra_codes, exchange_id=pkg.exchange_id,
        structure_type=structure, structure_family=family or structure.value, directional_bias=bias,
        side_confidence=side_confidence(legs), legs=legs, vol_tag=vol, spread_tag=spread, notes=notes or [])


def _vol_tag(sides: Iterable[Optional[Side]], long_when: Side = Side.BUY) -> VolTag:
    s = {x for x in sides if x is not None}
    if len(s) != 1:
        return VolTag.VOL_UNKNOWN
    return VolTag.LONG_VOL if s.pop() == long_when else VolTag.SHORT_VOL


def _classify_two_same_right(pkg, legs, ratios) -> ClassifiedPackage:
    lo, hi = legs                                         # sorted by strike
    call = lo.leg.right.upper() == "C"
    if ratios[0] != ratios[1]:
        # ratio spread: lean from the long leg (call: long the lower strike = bullish; put: long higher = bearish)
        bias = Bias.UNKNOWN
        long_leg = next((a for a in legs if a.side == Side.BUY), None)
        if long_leg is not None:
            if call:
                bias = Bias.BULLISH if long_leg is lo else Bias.BEARISH
            else:
                bias = Bias.BEARISH if long_leg is hi else Bias.BULLISH
        return _result(pkg, legs, Structure.RATIO_SPREAD, bias,
                       notes=[f"ratio {ratios[0]}:{ratios[1]}", "call" if call else "put"])
    if lo.leg.strike == hi.leg.strike:
        return _result(pkg, legs, Structure.COMPLEX_CUSTOM, Bias.UNKNOWN, notes=["same contract twice"])
    s_lo, s_hi = _fill_pair(lo.side, hi.side, opposite=True)
    structure = Structure.VERTICAL_CALL if call else Structure.VERTICAL_PUT
    if s_lo is None or s_hi is None or s_lo == s_hi:
        notes = ["both legs on the same side"] if s_lo is not None and s_lo == s_hi else []
        return _result(pkg, legs, structure, Bias.UNKNOWN, notes=notes)
    long_lower = s_lo == Side.BUY
    if call:     # long lower call = bull call (debit); short lower call = bear call (credit)
        spread = SpreadTag.DEBIT_SPREAD if long_lower else SpreadTag.CREDIT_SPREAD
        bias = Bias.BULLISH if long_lower else Bias.BEARISH
    else:        # long higher put = bear put (debit); short higher put = bull put (credit)
        spread = SpreadTag.CREDIT_SPREAD if long_lower else SpreadTag.DEBIT_SPREAD
        bias = Bias.BULLISH if long_lower else Bias.BEARISH
    return _result(pkg, legs, structure, bias, spread=spread)


def _classify_call_put_pair(pkg, legs) -> ClassifiedPackage:
    put = next(a for a in legs if a.leg.right.upper() == "P")
    call = next(a for a in legs if a.leg.right.upper() == "C")
    ps, cs = put.side, call.side
    if ps is not None and cs is not None and ps != cs:
        # opposite sides: synthetic at one strike, risk reversal otherwise
        bias = Bias.BULLISH if cs == Side.BUY else Bias.BEARISH
        if put.leg.strike == call.leg.strike:
            return _result(pkg, legs, Structure.SYNTHETIC, bias,
                           notes=["synthetic long stock" if cs == Side.BUY else "synthetic short stock"])
        notes = [] if put.leg.strike < call.leg.strike else ["put strike above call strike"]
        return _result(pkg, legs, Structure.RISK_REVERSAL, bias, notes=notes)
    ps, cs = _fill_pair(ps, cs, opposite=False)
    vol = _vol_tag([ps, cs])
    if put.leg.strike == call.leg.strike:
        return _result(pkg, legs, Structure.STRADDLE, Bias.NEUTRAL_VOL, vol=vol)
    notes = [] if put.leg.strike < call.leg.strike else ["guts (put strike above call strike)"]
    if ps is None and cs is None:
        notes.append("sides unknown: strangle vs risk reversal not separable")
    return _result(pkg, legs, Structure.STRANGLE, Bias.NEUTRAL_VOL, vol=vol, notes=notes)


def _classify_calendar(pkg, legs) -> ClassifiedPackage:
    near, far = sorted(legs, key=lambda a: a.leg.expiry)
    same_strike = near.leg.strike == far.leg.strike
    structure = Structure.CALENDAR if same_strike else Structure.DIAGONAL
    s_near, s_far = _fill_pair(near.side, far.side, opposite=True)
    if s_far is None or s_near == s_far:
        return _result(pkg, legs, structure, Bias.UNKNOWN, family=CALENDAR_DIAGONAL)
    vol = VolTag.LONG_VOL if s_far == Side.BUY else VolTag.SHORT_VOL     # long calendar = long vega
    if same_strike:
        return _result(pkg, legs, structure, Bias.NEUTRAL_VOL, family=CALENDAR_DIAGONAL, vol=vol)
    call = far.leg.right.upper() == "C"
    bias = (Bias.BULLISH if call else Bias.BEARISH) if s_far == Side.BUY else (Bias.BEARISH if call else Bias.BULLISH)
    return _result(pkg, legs, structure, bias, family=CALENDAR_DIAGONAL, vol=vol)


def _classify_four(pkg, legs, ratios) -> Optional[ClassifiedPackage]:
    puts = sorted((a for a in legs if a.leg.right.upper() == "P"), key=lambda a: a.leg.strike)
    calls = sorted((a for a in legs if a.leg.right.upper() == "C"), key=lambda a: a.leg.strike)
    if len(puts) != 2 or len(calls) != 2 or len(set(ratios)) != 1:
        return None
    outer_p, inner_p = puts
    inner_c, outer_c = calls
    if not (outer_p.leg.strike < inner_p.leg.strike and inner_c.leg.strike < outer_c.leg.strike):
        return None
    if inner_p.leg.strike == inner_c.leg.strike:
        structure = Structure.IRON_FLY
    elif inner_p.leg.strike < inner_c.leg.strike:
        structure = Structure.IRON_CONDOR
    else:
        return None
    # short iron condor / fly = sold the body, bought the wings -> SHORT_VOL
    inner = [inner_p.side, inner_c.side]
    outer = [{Side.BUY: Side.SELL, Side.SELL: Side.BUY}[s] if s else None for s in (outer_p.side, outer_c.side)]
    vol = _vol_tag(inner + outer)
    return _result(pkg, legs, structure, Bias.NEUTRAL_VOL, vol=vol)


def _classify_butterfly(pkg, legs, ratios) -> Optional[ClassifiedPackage]:
    if ratios != [1, 2, 1]:
        return None
    lo, body, hi = legs
    notes = []
    if abs((body.leg.strike - lo.leg.strike) - (hi.leg.strike - body.leg.strike)) > 1e-9:
        notes.append("broken wing")
    wing_sides = {s for s in (lo.side, hi.side) if s}
    body_side = body.side
    # long butterfly = long wings, short body = short vol
    long_fly = (Side.BUY in wing_sides and Side.SELL not in wing_sides) or body_side == Side.SELL
    short_fly = (Side.SELL in wing_sides and Side.BUY not in wing_sides) or body_side == Side.BUY
    vol = VolTag.SHORT_VOL if long_fly and not short_fly else VolTag.LONG_VOL if short_fly and not long_fly \
        else VolTag.VOL_UNKNOWN
    return _result(pkg, legs, Structure.BUTTERFLY, Bias.NEUTRAL_VOL, vol=vol, notes=notes)


def classify_package(pkg: Package, *, book: Optional[QuoteBook] = None,
                     tolerances: Optional[Mapping[str, float]] = None) -> ClassifiedPackage:
    """Align every leg with its NBBO, classify the structure and compute the package economics."""
    tol = tolerance_for(pkg.underlying, tolerances)
    legs = sorted((align_leg(lg, tol, book) for lg in pkg.legs), key=_sort_key)
    legs = _merge_same_contract(legs)
    ratios = _normalize_ratios(legs) if legs else []
    res = _classify(pkg, legs, ratios)
    _economics(res)
    return res


def _classify(pkg: Package, legs: list[AlignedLeg], ratios: list[int]) -> ClassifiedPackage:
    codes = set(pkg.opra_codes)
    tags = {t.upper() for t in pkg.tags}
    if codes & STOCK_TIED_CODES or tags & STOCK_TIED_TAGS or any(a.leg.right.upper() == "S" for a in legs):
        return _result(pkg, legs, Structure.STOCK_TIED_COMBO, Bias.UNKNOWN)
    if not legs:
        return _result(pkg, legs, Structure.COMPLEX_CUSTOM, Bias.UNKNOWN, notes=["no legs"])
    if any(a.leg.strike is None or a.leg.expiry is None or a.leg.right.upper() not in ("C", "P") for a in legs):
        return _result(pkg, legs, Structure.COMPLEX_CUSTOM, Bias.UNKNOWN, notes=["leg missing strike/expiry/right"])
    if len(legs) == 1:
        a = legs[0]
        bias = Bias.UNKNOWN
        if a.side is not None:
            call = a.leg.right.upper() == "C"
            bias = Bias.BULLISH if (a.side == Side.BUY) == call else Bias.BEARISH
        return _result(pkg, legs, Structure.SINGLE_LEG, bias)
    expiries = {a.leg.expiry for a in legs}
    rights = [a.leg.right.upper() for a in legs]
    try:
        if len(legs) == 2:
            if len(expiries) == 2:
                if rights[0] == rights[1] and ratios[0] == ratios[1]:
                    return _classify_calendar(pkg, legs)
            elif rights[0] == rights[1]:
                return _classify_two_same_right(pkg, legs, ratios)
            elif ratios[0] == ratios[1]:
                return _classify_call_put_pair(pkg, legs)
        elif len(expiries) == 1:
            if len(legs) == 3 and len(set(rights)) == 1:
                r = _classify_butterfly(pkg, legs, ratios)
                if r is not None:
                    return r
            if len(legs) == 4:
                r = _classify_four(pkg, legs, ratios)
                if r is not None:
                    return r
    except (TypeError, ValueError) as exc:                 # malformed leg (e.g. missing strike): keep the data
        return _result(pkg, legs, Structure.COMPLEX_CUSTOM, Bias.UNKNOWN, notes=[f"unclassifiable: {exc}"])
    return _result(pkg, legs, Structure.COMPLEX_CUSTOM, Bias.UNKNOWN,
                   notes=[f"{len(legs)} legs, ratios {':'.join(map(str, ratios))}"])


# ------------------------------------------------------------------------------------------------ economics
def _economics(res: ClassifiedPackage) -> None:
    """net_package_price = per package unit (legs weighted by their normalized ratio).  Signed (+ = net debit paid
    by the inferred buyer of the package legs, - = net credit) only when every leg side is known; otherwise the
    unsigned sum of leg prices.  total_notional = sum |price x size x 100|."""
    legs = res.legs
    res.total_notional = round(sum(abs(a.leg.price) * abs(a.leg.size) * CONTRACT_MULTIPLIER
                                   for a in legs if a.leg.right.upper() != "S"), 2)
    if legs and all(a.side is not None for a in legs if a.leg.right.upper() != "S"):
        sign = {Side.BUY: 1.0, Side.SELL: -1.0}
        opt = [a for a in legs if a.leg.right.upper() != "S"]
        res.net_package_price = round(sum(sign[a.side] * a.leg.price * a.ratio for a in opt), 4)
        res.signed_notional = round(sum(sign[a.side] * a.leg.price * abs(a.leg.size) * CONTRACT_MULTIPLIER
                                        for a in opt), 2)
        res.net_price_signed = True
    else:
        res.net_package_price = round(sum(abs(a.leg.price) * a.ratio for a in legs if a.leg.right.upper() != "S"), 4)
        res.net_price_signed = False
    if res.spread_tag is None and res.net_price_signed and res.structure_type in (
            Structure.RATIO_SPREAD, Structure.CALENDAR, Structure.DIAGONAL, Structure.BUTTERFLY,
            Structure.IRON_CONDOR, Structure.IRON_FLY):
        res.spread_tag = SpreadTag.DEBIT_SPREAD if res.net_package_price > 0 else SpreadTag.CREDIT_SPREAD


# --------------------------------------------------------------------------------------------- ids / buckets
def package_id_for(pkg: Package) -> str:
    raw = json.dumps([pkg.timestamp.isoformat(), pkg.underlying, pkg.exchange_id,
                      sorted([lg.expiry.isoformat() if lg.expiry else "", lg.right,
                              lg.strike if lg.strike is not None else -1.0, lg.size, lg.price]
                             for lg in pkg.legs)], default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def dte_bucket(pkg: Package) -> str:
    """Days to the nearest leg expiry: 0DTE, 1DTE, 2-7DTE, 8-30DTE, 31-90DTE, 90+DTE (UNKNOWN without expiries)."""
    exps = [lg.expiry for lg in pkg.legs if lg.expiry is not None]
    if not exps:
        return "UNKNOWN"
    dte = (min(exps) - pkg.timestamp.date()).days
    for lim, name in ((0, "0DTE"), (1, "1DTE"), (7, "2-7DTE"), (30, "8-30DTE"), (90, "31-90DTE")):
        if dte <= lim:
            return name
    return "90+DTE"


def is_package_print(opra_codes: Iterable[str], allowed: Iterable[str] = PACKAGE_CODES) -> bool:
    """Case-sensitive: OPRA uses lower-case letters for complex trades (upper-case 'I', 'S' are single-leg)."""
    return bool(set(opra_codes) & set(allowed))


# ------------------------------------------------------------------------------------------------- storage
SCHEMA = """
CREATE TABLE IF NOT EXISTS flow_packages (
    package_id        TEXT PRIMARY KEY,
    timestamp         TEXT NOT NULL,
    underlying        TEXT NOT NULL,
    bucket            TEXT,
    opra_codes        TEXT,
    exchange_id       TEXT,
    leg_count         INTEGER NOT NULL,
    structure_type    TEXT NOT NULL,
    directional_bias  TEXT NOT NULL,
    side_confidence   TEXT NOT NULL,
    total_notional    REAL NOT NULL,
    legs_json         TEXT NOT NULL,
    structure_family  TEXT,
    vol_tag           TEXT,
    spread_tag        TEXT,
    net_package_price REAL,
    net_price_signed  INTEGER,
    signed_notional   REAL
);
CREATE INDEX IF NOT EXISTS flow_packages_day ON flow_packages (underlying, timestamp);
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def save_packages(conn: sqlite3.Connection, packages: Iterable[ClassifiedPackage]) -> int:
    ensure_schema(conn)
    rows = [(p.package_id, p.timestamp.isoformat(), p.underlying.upper(), p.bucket,
             ",".join(sorted(p.opra_codes)), p.exchange_id, p.leg_count, p.structure_type.value,
             p.directional_bias.value, p.side_confidence.value, p.total_notional,
             json.dumps([a.as_dict() for a in p.legs]), p.structure_family,
             p.vol_tag.value if p.vol_tag else None, p.spread_tag.value if p.spread_tag else None,
             p.net_package_price, int(p.net_price_signed), p.signed_notional)
            for p in packages]
    conn.executemany("INSERT OR REPLACE INTO flow_packages VALUES (" + ",".join("?" * 18) + ")", rows)
    conn.commit()
    return len(rows)


@dataclass(frozen=True)
class FlowSummaryRow:
    structure_type: str
    directional_bias: str
    bucket: str
    packages: int
    total_notional: float
    signed_notional: float          # sum over packages whose sides are fully known (+ debit / - credit)
    high_confidence: int


def summarize_institutional_flow(trade_date: date | str, symbol: str,
                                 conn: sqlite3.Connection) -> list[FlowSummaryRow]:
    """Net notional per (structure_type, directional_bias, bucket) for one underlying and session, largest first."""
    ensure_schema(conn)
    day = trade_date.isoformat() if isinstance(trade_date, date) else str(trade_date)
    q = """SELECT structure_type, directional_bias, COALESCE(bucket, 'UNKNOWN'), COUNT(*), SUM(total_notional),
                  COALESCE(SUM(signed_notional), 0), SUM(side_confidence = 'HIGH')
           FROM flow_packages WHERE underlying = ? AND substr(timestamp, 1, 10) = ?
           GROUP BY 1, 2, 3 ORDER BY 5 DESC, 1, 2, 3"""
    return [FlowSummaryRow(s, b, k, int(n), round(float(tn or 0), 2), round(float(sn or 0), 2), int(h or 0))
            for s, b, k, n, tn, sn, h in conn.execute(q, (symbol.upper(), day))]


def classify_and_store(packages: Iterable[Package], conn: sqlite3.Connection, *, book: Optional[QuoteBook] = None,
                       tolerances: Optional[Mapping[str, float]] = None,
                       codes: Iterable[str] = PACKAGE_CODES) -> list[ClassifiedPackage]:
    """Classify every package carrying one of ``codes`` (default m/p/t/g/h) and store it."""
    allowed = set(codes)
    out = [classify_package(p, book=book, tolerances=tolerances) for p in packages
           if is_package_print(p.opra_codes, allowed)]
    save_packages(conn, out)
    return out


def prune_packages(conn: sqlite3.Connection, before: date) -> int:
    """Delete packages older than ``before`` (the ledger is downloaded by the dashboard: keep it small)."""
    ensure_schema(conn)
    cur = conn.execute("DELETE FROM flow_packages WHERE substr(timestamp, 1, 10) < ?", (before.isoformat(),))
    conn.commit()
    return cur.rowcount


def largest_packages(conn: sqlite3.Connection, trade_date: date | str, symbol: str, limit: int = 10,
                     min_legs: int = 2) -> list[dict]:
    """The day's biggest packages by notional (multi-leg only by default), newest first among equals."""
    ensure_schema(conn)
    day = trade_date.isoformat() if isinstance(trade_date, date) else str(trade_date)
    q = """SELECT timestamp, structure_type, directional_bias, side_confidence, bucket, leg_count, total_notional,
                  net_package_price, opra_codes, exchange_id, legs_json
           FROM flow_packages WHERE underlying = ? AND substr(timestamp, 1, 10) = ? AND leg_count >= ?
           ORDER BY total_notional DESC, timestamp DESC LIMIT ?"""
    cols = ["timestamp", "structure_type", "directional_bias", "side_confidence", "bucket", "leg_count",
            "total_notional", "net_package_price", "opra_codes", "exchange_id", "legs_json"]
    return [dict(zip(cols, r)) for r in conn.execute(q, (symbol.upper(), day, min_legs, limit))]

