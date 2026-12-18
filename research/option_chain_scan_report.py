"""Report for research/option_chain_scan.py: which buckets make money, for the buyer or the seller, in EVERY period."""
import pandas as pd

PERIODS = ["2024", "2025", "2026 Jan2-Jun3", "2026 Jun4-Dec17"]


def main():
    df = pd.read_parquet("results/option_chain_scan.parquet")
    keys = ["style", "cp", "mbin", "entry"]
    g = df.groupby(keys + ["period"], observed=True).agg(n=("buy_pnl", "size"), buy=("buy_pnl", "mean"),
                                                         sell=("sell_pnl", "mean"), prem=("prem", "mean"),
                                                         win=("buy_pnl", lambda x: (x > 0).mean()))
    buy = g["buy"].unstack("period")[PERIODS]
    sell = g["sell"].unstack("period")[PERIODS]
    n = g["n"].unstack("period")[PERIODS].fillna(0)
    prem = g["prem"].unstack("period")[PERIODS].mean(axis=1)
    out = []
    for side, t in (("BUY", buy), ("SELL", sell)):
        ok = t.dropna()
        ok = ok[(ok > 0).all(axis=1) & (n.loc[ok.index].min(axis=1) >= 40)]
        for idx, row in ok.iterrows():
            out.append(dict(side=side, style=idx[0], cp="call" if idx[1] == "C" else "put", money=idx[2], entry=idx[3],
                            **{p: row[p] for p in PERIODS}, worst=row.min(), avg_prem=prem.loc[idx] * 100,
                            n_min=int(n.loc[idx].min())))
    res = pd.DataFrame(out).sort_values("worst", ascending=False)
    res.to_csv("results/option_chain_scan_winners.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(f"{len(df):,} simulated trades; {g.reset_index()[keys].drop_duplicates().shape[0]} buckets; "
          f"{len(res)} positive in all 4 periods (min 40 trades each)\n")
    print("$ per contract, average per trade:")
    print(res.round(1).head(40).to_string(index=False))
    # overview: share of buckets positive per period, buyer vs seller
    print("\nshare of buckets with a positive average:")
    print(pd.DataFrame({"buyer": (buy > 0).mean(), "seller": (sell > 0).mean()}).round(2).T.to_string())
    print("\nall buckets pooled, $ per contract (style x side x period):")
    pooled = df.groupby(["style", "period"]).agg(buy=("buy_pnl", "mean"), sell=("sell_pnl", "mean")).unstack("period")
    print(pooled.round(1).to_string())


if __name__ == "__main__":
    main()
