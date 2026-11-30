import itertools, multiprocessing as mp, pandas as pd
from chad.sim import Params, run_one
def job(args):
    dem,wip,pol,cap,s=args
    p=Params(accel=("step",1.0,2.0,13),gamma=0.25,delta=0.0,eta=0.15,wip_cap=wip,review_cap=cap,demand=dem)
    o,_=run_one(p,pol,920000+s,w0=19,w1=52)
    return dict(demand=dem,wip=wip,policy=pol,cap=cap,seed=s,thr=o["throughput"],lead=o["lead_rmean"],arr=o["lead_arr_rmean"],wip_avg=float(o["wip_avg"]),backlog=o["backlog_end"])
J=list(itertools.product([10,12,16],[30,100000],["fixed","flow","adaptive"],["full","restricted"],range(20)))
with mp.Pool(2) as pool: d=pd.DataFrame(pool.map(job,J,chunksize=10))
d.to_csv("results/TD_arrival.csv",index=False)
m=d.groupby(["demand","cap","policy","wip"])[["thr","lead","arr","wip_avg","backlog"]].mean().round(2)
print(m.to_string())
