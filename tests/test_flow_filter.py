"""src/strategy/flow_filter.py: NBBO side inference, structure classification, economics, storage."""
import sqlite3
from datetime import date, datetime, timedelta

import pytest

from src.strategy import flow_filter as ff
from src.strategy.flow_filter import (Bias, Confidence, Leg, Package, Quote, QuoteAlignment, QuoteBook,
                                      Side, SpreadTag, Structure, VolTag)

TS = datetime(2026, 12, 18, 10, 30)
EXP = date(2026, 12, 18)
EXP2 = date(2027, 1, 15)


def leg(right, strike, price, bid, ask, size=10, expiry=EXP, ts=TS):
    return Leg(expiry=expiry, right=right, strike=strike, size=size, price=price, timestamp=ts,
               symbol=f"SPY{right}{strike}", bid=bid, ask=ask)


def buy(right, strike, size=10, expiry=EXP, px=1.10):
    return leg(right, strike, px, px - 0.10, px, size, expiry)          # printed at the ask


def sell(right, strike, size=10, expiry=EXP, px=1.00):
    return leg(right, strike, px, px, px + 0.10, size, expiry)          # printed at the bid


def mid(right, strike, size=10, expiry=EXP):
    return leg(right, strike, 1.05, 1.00, 1.10, size, expiry)           # strictly inside


def unk(right, strike, size=10, expiry=EXP):
    return leg(right, strike, 1.05, None, None, size, expiry)           # no quote


def pkg(*legs, codes=("m",), underlying="SPY", **kw):
    return Package(timestamp=TS, underlying=underlying, legs=tuple(legs), opra_codes=frozenset(codes), **kw)


def classify(*legs, **kw):
    return ff.classify_package(pkg(*legs, **kw))


# ------------------------------------------------------------------------------------------- quote alignment
class TestQuoteAlignment:
    def test_at_ask_at_bid_mid(self):
        assert ff.classify_quote(1.10, 1.00, 1.10, 0.01) is QuoteAlignment.AT_ASK
        assert ff.classify_quote(1.095, 1.00, 1.10, 0.01) is QuoteAlignment.AT_ASK      # within tolerance
        assert ff.classify_quote(1.00, 1.00, 1.10, 0.01) is QuoteAlignment.AT_BID
        assert ff.classify_quote(1.05, 1.00, 1.10, 0.01) is QuoteAlignment.MID

    @pytest.mark.parametrize("bid,ask", [(None, 1.0), (1.0, None), (1.2, 1.1), (-0.1, 1.0), (0.0, 0.0)])
    def test_missing_or_crossed_is_unknown(self, bid, ask):
        assert ff.classify_quote(1.05, bid, ask, 0.01) is QuoteAlignment.UNKNOWN

    def test_narrow_market_nearer_side_wins(self):
        assert ff.classify_quote(1.00, 1.00, 1.01, 0.01) is QuoteAlignment.AT_BID
        assert ff.classify_quote(1.01, 1.00, 1.01, 0.01) is QuoteAlignment.AT_ASK
        assert ff.classify_quote(1.005, 1.00, 1.01, 0.01) is QuoteAlignment.MID

    def test_tolerance_per_underlying_and_override(self):
        assert ff.tolerance_for("SPY") == 0.01 and ff.tolerance_for("xsp") == 0.01
        assert ff.tolerance_for("SPXW") == 0.05
        assert ff.tolerance_for("QQQ") == ff.DEFAULT_TOLERANCE
        assert ff.tolerance_for("SPY", {"SPY": 0.02}) == 0.02
        # 4.96 vs ask 5.00: AT_ASK for SPXW (tol .05), MID for SPY (tol .01)
        lg = leg("C", 6000, 4.96, 4.80, 5.00)
        assert ff.classify_package(pkg(lg, underlying="SPXW")).legs[0].alignment is QuoteAlignment.AT_ASK
        assert ff.classify_package(pkg(lg, underlying="SPY")).legs[0].alignment is QuoteAlignment.MID

    def test_quote_book_uses_latest_quote_at_or_before_trade_never_after(self):
        book = QuoteBook()
        key = (EXP, "C", 600.0)
        book.add(key, Quote(TS - timedelta(seconds=5), 1.00, 1.10))
        book.add(key, Quote(TS, 1.05, 1.10))                              # at the trade time: allowed
        book.add(key, Quote(TS + timedelta(milliseconds=1), 1.20, 1.30))  # after: must be ignored
        q = book.nbbo_at(key, TS)
        assert (q.bid, q.ask) == (1.05, 1.10)
        assert book.nbbo_at(key, TS - timedelta(seconds=10)) is None
        lg = Leg(EXP, "C", 600.0, 10, 1.10, TS)
        res = ff.classify_package(pkg(lg), book=book)
        assert res.legs[0].alignment is QuoteAlignment.AT_ASK and res.legs[0].side is Side.BUY

    def test_quote_book_out_of_order_inserts(self):
        book = QuoteBook()
        key = (EXP, "P", 590.0)
        book.add(key, Quote(TS, 2.0, 2.1))
        book.add(key, Quote(TS - timedelta(seconds=30), 1.0, 1.1))
        assert book.nbbo_at(key, TS - timedelta(seconds=1)).bid == 1.0


# ---------------------------------------------------------------------------------------------- structures
class TestVerticals:
    def test_bull_call_debit(self):
        r = classify(buy("C", 600), sell("C", 605))
        assert r.structure_type is Structure.VERTICAL_CALL
        assert r.spread_tag is SpreadTag.DEBIT_SPREAD and r.directional_bias is Bias.BULLISH
        assert r.side_confidence is Confidence.HIGH

    def test_bear_call_credit(self):
        r = classify(sell("C", 600), buy("C", 605))
        assert (r.spread_tag, r.directional_bias) == (SpreadTag.CREDIT_SPREAD, Bias.BEARISH)

    def test_bear_put_debit_and_bull_put_credit(self):
        r = classify(buy("P", 600), sell("P", 595))
        assert r.structure_type is Structure.VERTICAL_PUT
        assert (r.spread_tag, r.directional_bias) == (SpreadTag.DEBIT_SPREAD, Bias.BEARISH)
        r = classify(sell("P", 600), buy("P", 595))
        assert (r.spread_tag, r.directional_bias) == (SpreadTag.CREDIT_SPREAD, Bias.BULLISH)

    def test_one_side_known_infers_other_low_confidence(self):
        r = classify(buy("C", 600), mid("C", 605))
        assert r.directional_bias is Bias.BULLISH and r.side_confidence is Confidence.LOW

    def test_all_mid_still_classified(self):
        r = classify(mid("C", 600), mid("C", 605))
        assert r.structure_type is Structure.VERTICAL_CALL
        assert r.directional_bias is Bias.UNKNOWN and r.spread_tag is None
        assert r.side_confidence is Confidence.NONE

    def test_unknown_quotes_still_classified(self):
        r = classify(unk("P", 600), unk("P", 595))
        assert r.structure_type is Structure.VERTICAL_PUT and r.side_confidence is Confidence.NONE
        assert all(a.alignment is QuoteAlignment.UNKNOWN for a in r.legs)

    def test_leg_order_does_not_matter(self):
        assert classify(sell("C", 605), buy("C", 600)).directional_bias is Bias.BULLISH


class TestVolStructures:
    def test_straddle_long_short_unknown(self):
        assert classify(buy("C", 600), buy("P", 600)).vol_tag is VolTag.LONG_VOL
        r = classify(sell("C", 600), sell("P", 600))
        assert r.structure_type is Structure.STRADDLE and r.vol_tag is VolTag.SHORT_VOL
        assert r.directional_bias is Bias.NEUTRAL_VOL
        r = classify(mid("C", 600), mid("P", 600))
        assert r.structure_type is Structure.STRADDLE and r.vol_tag is VolTag.VOL_UNKNOWN

    def test_strangle(self):
        r = classify(buy("P", 590), buy("C", 610))
        assert r.structure_type is Structure.STRANGLE and r.vol_tag is VolTag.LONG_VOL
        r = classify(sell("P", 590), sell("C", 610))
        assert r.vol_tag is VolTag.SHORT_VOL and r.directional_bias is Bias.NEUTRAL_VOL
        r = classify(unk("P", 590), unk("C", 610))
        assert r.structure_type is Structure.STRANGLE and r.vol_tag is VolTag.VOL_UNKNOWN

    def test_risk_reversal_bullish_and_bearish(self):
        r = classify(sell("P", 590), buy("C", 610))
        assert r.structure_type is Structure.RISK_REVERSAL and r.directional_bias is Bias.BULLISH
        r = classify(buy("P", 590), sell("C", 610))
        assert r.structure_type is Structure.RISK_REVERSAL and r.directional_bias is Bias.BEARISH

    def test_synthetic_same_strike_opposite_sides(self):
        r = classify(buy("C", 600), sell("P", 600))
        assert r.structure_type is Structure.SYNTHETIC and r.directional_bias is Bias.BULLISH


class TestCalendarDiagonal:
    def test_calendar(self):
        r = classify(sell("C", 600, expiry=EXP), buy("C", 600, expiry=EXP2))
        assert r.structure_type is Structure.CALENDAR and r.structure_family == ff.CALENDAR_DIAGONAL
        assert r.vol_tag is VolTag.LONG_VOL and r.directional_bias is Bias.NEUTRAL_VOL

    def test_diagonal(self):
        r = classify(sell("C", 610, expiry=EXP), buy("C", 600, expiry=EXP2))
        assert r.structure_type is Structure.DIAGONAL and r.structure_family == ff.CALENDAR_DIAGONAL
        assert r.directional_bias is Bias.BULLISH

    def test_calendar_unknown_sides(self):
        r = classify(mid("P", 600, expiry=EXP), unk("P", 600, expiry=EXP2))
        assert r.structure_type is Structure.CALENDAR and r.directional_bias is Bias.UNKNOWN
        assert r.side_confidence is Confidence.NONE


class TestIron:
    def test_short_iron_condor(self):
        r = classify(buy("P", 585, px=0.40), sell("P", 590, px=1.20), sell("C", 610, px=1.10),
                     buy("C", 615, px=0.30))
        assert r.structure_type is Structure.IRON_CONDOR
        assert r.directional_bias is Bias.NEUTRAL_VOL and r.vol_tag is VolTag.SHORT_VOL
        assert r.net_price_signed and r.net_package_price < 0 and r.spread_tag is SpreadTag.CREDIT_SPREAD

    def test_long_iron_fly(self):
        r = classify(sell("P", 590), buy("P", 600), buy("C", 600), sell("C", 610))
        assert r.structure_type is Structure.IRON_FLY and r.vol_tag is VolTag.LONG_VOL

    def test_iron_condor_mid_quotes(self):
        r = classify(mid("P", 585), mid("P", 590), mid("C", 610), mid("C", 615))
        assert r.structure_type is Structure.IRON_CONDOR and r.vol_tag is VolTag.VOL_UNKNOWN
        assert r.side_confidence is Confidence.NONE and not r.net_price_signed

    def test_overlapping_inner_strikes_is_custom(self):
        r = classify(buy("P", 585), sell("P", 605), sell("C", 595), buy("C", 615))
        assert r.structure_type is Structure.COMPLEX_CUSTOM


class TestButterflyAndRatio:
    def test_long_call_butterfly(self):
        r = classify(buy("C", 595, size=10), sell("C", 600, size=20), buy("C", 605, size=10))
        assert r.structure_type is Structure.BUTTERFLY and [a.ratio for a in r.legs] == [1, 2, 1]
        assert r.vol_tag is VolTag.SHORT_VOL and r.directional_bias is Bias.NEUTRAL_VOL

    def test_butterfly_body_reported_as_two_prints(self):
        r = classify(buy("P", 595, size=5), sell("P", 600, size=5), sell("P", 600, size=5), buy("P", 605, size=5))
        assert r.structure_type is Structure.BUTTERFLY and r.leg_count == 3

    def test_broken_wing_flagged(self):
        r = classify(mid("C", 595, size=1), mid("C", 600, size=2), mid("C", 610, size=1))
        assert r.structure_type is Structure.BUTTERFLY and "broken wing" in r.notes
        assert r.vol_tag is VolTag.VOL_UNKNOWN

    def test_ratio_spread(self):
        r = classify(buy("C", 600, size=10), sell("C", 610, size=20))
        assert r.structure_type is Structure.RATIO_SPREAD and r.directional_bias is Bias.BULLISH
        assert [a.ratio for a in r.legs] == [1, 2]
        r = classify(buy("P", 600, size=5), sell("P", 590, size=15))
        assert r.structure_type is Structure.RATIO_SPREAD and r.directional_bias is Bias.BEARISH
        r = classify(mid("P", 600, size=5), mid("P", 590, size=15))
        assert r.structure_type is Structure.RATIO_SPREAD and r.directional_bias is Bias.UNKNOWN

    def test_non_121_three_legs_is_custom(self):
        r = classify(buy("C", 595, size=10), sell("C", 600, size=30), buy("C", 605, size=10))
        assert r.structure_type is Structure.COMPLEX_CUSTOM


class TestStockTiedAndCustom:
    def test_opra_p_code_is_stock_tied(self):
        r = classify(buy("C", 600), sell("C", 605), codes=("p",))
        assert r.structure_type is Structure.STOCK_TIED_COMBO

    def test_stock_tied_tag_and_stock_leg(self):
        assert classify(buy("C", 600), sell("P", 590), tags=frozenset({"stock_tied"})).structure_type \
            is Structure.STOCK_TIED_COMBO
        stock = Leg(None, "S", None, 1000, 600.0, TS)
        r = classify(sell("C", 610), stock)
        assert r.structure_type is Structure.STOCK_TIED_COMBO and r.leg_count == 2

    def test_five_legs_preserved_as_custom(self):
        legs = [buy("C", 600), sell("C", 605), buy("P", 590), sell("P", 585), mid("C", 620, expiry=EXP2)]
        r = classify(*legs)
        assert r.structure_type is Structure.COMPLEX_CUSTOM and r.leg_count == 5
        assert {a.leg.strike for a in r.legs} == {600, 605, 590, 585, 620}

    def test_mixed_expiry_and_rights_is_custom(self):
        assert classify(buy("C", 600), sell("P", 600, expiry=EXP2)).structure_type is Structure.COMPLEX_CUSTOM

    def test_missing_strike_does_not_crash(self):
        bad = Leg(EXP, "C", None, 10, 1.0, TS, bid=0.9, ask=1.0)
        r = classify(bad, buy("C", 605))
        assert r.structure_type is Structure.COMPLEX_CUSTOM and r.leg_count == 2 and r.package_id
        assert "leg missing strike/expiry/right" in r.notes

    def test_single_leg(self):
        r = classify(buy("P", 590))
        assert r.structure_type is Structure.SINGLE_LEG and r.directional_bias is Bias.BEARISH


# --------------------------------------------------------------------------------------- economics + storage
class TestEconomics:
    def test_signed_net_price_and_notional(self):
        r = classify(buy("C", 600, px=2.00), sell("C", 605, px=0.80))
        assert r.net_price_signed
        assert r.net_package_price == pytest.approx(1.20)                     # debit per spread
        assert r.total_notional == pytest.approx((2.00 + 0.80) * 10 * 100)
        assert r.signed_notional == pytest.approx((2.00 - 0.80) * 10 * 100)

    def test_unsigned_when_side_unknown(self):
        r = classify(mid("C", 600), mid("C", 605))
        assert not r.net_price_signed and r.signed_notional is None
        assert r.net_package_price == pytest.approx(2.10)

    def test_dte_bucket(self):
        assert classify(buy("C", 600)).bucket == "0DTE"
        assert classify(buy("C", 600, expiry=EXP2)).bucket == "8-30DTE"
        assert classify(buy("C", 600), bucket="custom").bucket == "custom"

    def test_package_id_is_stable(self):
        a, b = classify(buy("C", 600)), classify(buy("C", 600))
        assert a.package_id == b.package_id
        assert classify(buy("C", 600), package_id="X1").package_id == "X1"


class TestStorage:
    def test_save_and_summarize(self):
        conn = sqlite3.connect(":memory:")
        packages = [
            pkg(buy("C", 600), sell("C", 605)),                                  # bullish vertical
            pkg(buy("C", 601), sell("C", 606)),                                  # bullish vertical
            pkg(sell("P", 590), sell("C", 610)),                                 # short strangle
            pkg(mid("P", 585), mid("P", 590), mid("C", 610), mid("C", 615)),     # condor, sides unknown
            pkg(buy("C", 600), codes=("I",)),                                    # not a package print: skipped
        ]
        out = ff.classify_and_store(packages, conn)
        assert len(out) == 4
        cols = [r[1] for r in conn.execute("PRAGMA table_info(flow_packages)")]
        for c in ("package_id", "timestamp", "underlying", "bucket", "opra_codes", "exchange_id", "leg_count",
                  "structure_type", "directional_bias", "side_confidence", "total_notional", "legs_json"):
            assert c in cols
        rows = ff.summarize_institutional_flow(TS.date(), "spy", conn)
        by = {(r.structure_type, r.directional_bias, r.bucket): r for r in rows}
        v = by[("VERTICAL_CALL", "BULLISH", "0DTE")]
        assert v.packages == 2 and v.high_confidence == 2
        assert by[("IRON_CONDOR", "NEUTRAL_VOL", "0DTE")].high_confidence == 0
        assert by[("STRANGLE", "NEUTRAL_VOL", "0DTE")].signed_notional < 0      # sold premium
        assert ff.summarize_institutional_flow("2026-12-17", "SPY", conn) == []

    def test_resave_is_idempotent(self):
        conn = sqlite3.connect(":memory:")
        p = pkg(buy("C", 600), sell("C", 605))
        ff.classify_and_store([p], conn)
        ff.classify_and_store([p], conn)
        assert conn.execute("SELECT COUNT(*) FROM flow_packages").fetchone()[0] == 1
