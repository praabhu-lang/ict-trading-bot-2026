import sys; sys.path.insert(0,'research')
import pandas as pd
import averaging_ladder_level4 as L, averaging_ladder_years as Y
L.VARIANTS = {
    "4 levels": dict(ladder=[1,3,5,8]),
    "4 lv + no entry 5d pre-earn": dict(ladder=[1,3,5,8], earn_block=5),
    "4 lv + no entry + exit pre-earn": dict(ladder=[1,3,5,8], earn_block=5, earn_exit=True),
    "4 lv + 200d": dict(ladder=[1,3,5,8], above200=True),
    "4 lv + 200d + no entry + exit": dict(ladder=[1,3,5,8], above200=True, earn_block=5, earn_exit=True),
    "5 lv + no entry + exit pre-earn": dict(ladder=[1,3,5,8,17], earn_block=5, earn_exit=True),
}
# sanity: NFLX Jan 2022 gap day
p=Y.prices(); d=p['NFLX']; te=L.sessions_to_earnings(d.index,L.EARN['NFLX'])
s=pd.Series(te,index=d.index).loc['2022-01-14':'2022-01-24']; print('NFLX to_earn Jan 2022:', s.to_dict())
Y.prices=lambda: p
L.main()
