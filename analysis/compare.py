import sys,time,numpy as np; sys.path.insert(0,'/home/user/vectortoheightwavedisplacement')
from oceanbaker import *; from oceanbaker.bake import smooth,FAST
from scipy.ndimage import map_coordinates
def bil(f,u,v): return map_coordinates(f,[v,u],order=1,mode="grid-wrap")
def others(dx,h,dz,size):
    n=h.shape[0]; c=size/n; i,j=np.meshgrid(np.arange(n,dtype=float),np.arange(n,dtype=float)); out={"push ignored":h}; u,v=i.copy(),j.copy()
    for it in range(1,33):
        u,v=i-bil(dx,u,v)/c,j-bil(dz,u,v)/c
        if it in (1,4,32): out[f"{it} step{'s' if it>1 else ''} back"]=bil(h,u,v)
    return out
print("numba",FAST); bake(*wind_sea(n=64).at(0),200.)
for wind,chop in ((10,2.),(15,2.2),(20,2.6)):
    s=wind_sea(200.,512,wind,60e3,shortest=1.0); d=s.at(3.,chop); t=time.time(); r=bake(*d,200.); t1=time.time()-t; t=time.time(); q=bake(*d,200.,exact=False); t2=time.time()-t
    # the truth: the same sea computed eight times finer by its own waves, drawn from above, then looked up at the same pixels
    N=2048; f=Sea(np.zeros((N,N),complex),np.zeros((N,N)),200.); m=np.r_[0:256,N-256:N]; f.waves[np.ix_(m,m)]=s.waves; f.turn[np.ix_(m,m)]=s.turn
    n=512; half=0.5*200/n; kx,kz=f.k(); F=Sea(f.waves,f.turn,200.); D=F.at(3.,chop); T=bake(*D,200.,resolution=512); H=s.wave_height
    err=lambda y: "rms %.3f%%  99%% %.3f%%  worst %.1f%%"%tuple(100*v/H for v in (np.sqrt(np.mean((y-T.height)**2)),np.quantile(np.abs(y-T.height),.99),np.abs(y-T.height).max()))
    print("wind %d chop %.1f: waves %.2f m, folded %.2f%% of pixels, least squeeze %.2f"%(wind,chop,H,100*T.folded,T.squeeze.min()))
    for k,y in others(*d,200.).items(): print("   %-14s %s | folded part rms %.1f%%"%(k,err(y),100*np.sqrt(np.mean((y-T.height)[T.sheets>1]**2))/H))
    print("   %-14s %s  %.0f ms"%("drawn",err(q.height),t2*1e3)); print("   %-14s %s  %.0f ms | folded part rms %.1f%%"%("drawn+polished",err(r.height),t1*1e3,100*np.sqrt(np.mean((r.height-T.height)[T.sheets>1]**2))/H),flush=True)
