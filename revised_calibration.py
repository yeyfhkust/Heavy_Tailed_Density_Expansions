"""Calibrate a single asset and select, fit, and verify option cross-sections.

Run with a privately supplied configuration and option-chain directory.
"""
from decimal import Decimal
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import numpy as np
import mpmath as mp
from scipy.special import betaln, betainc, polygamma, roots_legendre, ndtr
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar, brentq

from study_inputs import input_name, study

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'code' / 'results'
FIGDIR = ROOT / 'code' / 'figures'
mp.mp.dps = 55

def moments(a, b, tilt=0, n=8, high_precision=False):
    if high_precision:
        a,b,t=mp.mpf(str(a)),mp.mpf(str(b)),mp.mpf(str(tilt))
        cum=[mp.mpf(0)]+[mp.polygamma(j-1,a+t)+(-1)**j*mp.polygamma(j-1,b-t) for j in range(1,n+1)]
        m=[mp.mpf(1)]
        for j in range(1,n+1):
            m.append(sum(mp.binomial(j-1,k)*cum[j-k]*m[k] for k in range(j)))
        return m
    cum=[0.]+[float(polygamma(j-1,a+tilt)+(-1)**j*polygamma(j-1,b-tilt)) for j in range(1,n+1)]
    m=[1.]
    for j in range(1,n+1):
        m.append(sum(math.comb(j-1,k)*cum[j-k]*m[k] for k in range(j)))
    return np.array(m)

class EGB2:
    def __init__(self,a,b):
        self.a,self.b=float(a),float(b)
        m=moments(a,b,high_precision=True)
        def ip(p,q):
            return sum(p[i]*q[j]*m[i+j] for i in range(len(p)) for j in range(len(q)))
        polys=[]; norms=[]
        for n in range(5):
            p=[mp.mpf(0)]*n+[mp.mpf(1)]
            for q,h in zip(polys,norms):
                c=ip(p,q)/h
                for j in range(len(q)): p[j]-=c*q[j]
            polys.append(p);norms.append(ip(p,p))
        self.p=[np.array([float(x) for x in p]) for p in polys]
        self.h=np.array([float(x) for x in norms])
        self.mean=float(m[1]);self.var=float(m[2]-m[1]**2)
        self.skew=float((m[3]-3*m[1]*m[2]+2*m[1]**3)/(m[2]-m[1]**2)**mp.mpf('1.5'))
        self.kurt=float((m[4]-4*m[1]*m[3]+6*m[1]**2*m[2]-3*m[1]**4)/(m[2]-m[1]**2)**2-3)
        self.cross=float(sum(polys[3][i]*m[i+4] for i in range(4)))
    def q(self,k3=0,k4=0):
        q=np.zeros(5);q[0]=1;q[:4]+=k3*self.p[3];q+=k4*self.p[4];return q
    def critical(self,k3,k4):
        if k4<0 or (k4==0 and k3!=0): return np.array([]),np.array([-np.inf])
        if k4==0:return np.array([]),np.array([1.])
        q=self.q(k3,k4); roots=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(q))
        real=roots.real[np.abs(roots.imag)<1e-7]
        return real,np.polynomial.polynomial.polyval(real,q)
    def ray(self,rho,t):
        p=self.p[4].copy();p[:4]+=rho*self.p[3]
        roots=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(p))
        real=roots.real[np.abs(roots.imag)<1e-7]
        hmin=float(min(np.polynomial.polynomial.polyval(real,p)))
        assert hmin<0
        k4=-t/hmin
        return rho*k4,k4
    def mgf(self,s,k3=0,k4=0):
        m=moments(self.a,self.b,s,n=4)
        return np.exp(betaln(self.a+s,self.b-s)-betaln(self.a,self.b))*(1+k3*np.dot(self.p[3],m[:4])+k4*np.dot(self.p[4],m))
    def calls(self,K,s,k3=0,k4=0,spot=100,R=.05,accurate=False):
        K=np.atleast_1d(K).astype(float)
        mu=R+np.log(spot)-np.log(self.mgf(s,k3,k4)); starts=(np.log(K)-mu)/s;q=self.q(k3,k4)
        def f(y):return np.exp(self.a*y-(self.a+self.b)*np.logaddexp(0,y)-betaln(self.a,self.b))*np.polynomial.polynomial.polyval(y,q)
        prices=[]
        for strike,start in zip(K,starts):
            if accurate:
                v=quad(lambda y:(np.exp(mu+s*y)-strike)*f(y),start,max(start,0)+65/(self.b-s),epsabs=1e-10,epsrel=2e-12,limit=250)[0]
            else:
                bounds=[start,0,65/(self.b-s)] if start<0 else [start,start+65/(self.b-s)]
                v=0.
                for lo,hi in zip(bounds[:-1],bounds[1:]):
                    y=lo+(GX+1)*(hi-lo)/2
                    v+=(hi-lo)/2*np.dot(GW,(np.exp(mu+s*y)-strike)*f(y))
            prices.append(np.exp(-R)*v)
        return np.array(prices)

GX,GW=roots_legendre(200)


def load_single_asset_targets():
    """Load and validate the privately supplied single-asset calibration targets."""
    path = ROOT / "data" / input_name("single_targets")
    if not path.is_file():
        raise FileNotFoundError("Supply the single-asset target file described in INPUTS.md.")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    strikes = np.array([int(row["strike"]) for row in rows])
    targets = np.array([float(row["mid"]) for row in rows])
    expected = study()["single_asset"]["contract_count"]
    if len(rows) != expected or np.any(np.diff(strikes) <= 0) or np.any(targets <= 0):
        raise ValueError(f"Expected {expected} positive call targets in increasing strike order.")
    return strikes, targets


def bs_calls(K,vol,spot,R,T):
    K=np.atleast_1d(K);v=vol*np.sqrt(T);d1=(np.log(spot/K)+R+.5*v*v)/v
    return spot*ndtr(d1)-K*np.exp(-R)*ndtr(d1-v)

def implied_vol(K,price,spot,R,T):
    return brentq(lambda v:float(bs_calls([K],v,spot,R,T)[0])-price,1e-5,4.,xtol=1e-13)

def fit_single_asset():
    strikes, targets = load_single_asset_targets()
    config = study()["single_asset"]
    T = config["horizon"]
    c1, c2 = map(float, config["base_shape"])
    base = EGB2(c1, c2)
    R = config["annual_rate"] * T
    spot = config["spot"] * np.exp(-config["dividend_yield"] * T)
    def loss(pr):return float(np.sum(((targets-pr)/targets)**2))
    br=minimize_scalar(lambda s:loss(base.calls(strikes,s,spot=spot,R=R)),bounds=(.015,.06),method='bounded',options={'xatol':1e-13})
    bs=minimize_scalar(lambda v:loss(bs_calls(strikes,v,spot,R,T)),bounds=(.05,.6),method='bounded',options={'xatol':1e-13})
    # Scale coordinates; retain a strictly positive global safety margin 1e-4.
    start_scale = Decimal(str(config["powell_start_scale"]))
    start_ray = Decimal(str(config["powell_start_ray"]))
    scale_step = Decimal("0.002")
    initial = np.array([float(start_scale) / .027, float(start_ray) / 20, .95])
    bounds = [
        (float(start_scale - scale_step) / .027, float(start_scale + scale_step) / .027),
        (float(start_ray - 5) / 20, float(start_ray + 5) / 20),
        (.90, .9999),
    ]
    def decode(v):
        s=.027*v[0];rho=20*v[1];t=v[2];k3,k4=base.ray(rho,t);return s,k3,k4
    def obj(v):
        s,k3,k4=decode(v);return loss(base.calls(strikes,s,k3,k4,spot=spot,R=R))
    result=minimize(obj,initial,method='Powell',bounds=bounds,options={'maxiter':80,'xtol':1e-9,'ftol':1e-12})
    s,k3,k4=decode(result.x);roots,values=base.critical(k3,k4)
    assert min(values)>=9.99e-5
    prices={
        'BS':bs_calls(strikes,bs.x,spot,R,T),
        'base':base.calls(strikes,br.x,spot=spot,R=R,accurate=True),
        'expansion':base.calls(strikes,s,k3,k4,spot=spot,R=R,accurate=True),
    }
    fast=base.calls(strikes,s,k3,k4,spot=spot,R=R)
    assert np.max(np.abs(fast-prices['expansion']))<1e-8
    summary=dict(c1=c1,c2=c2,base_sigma=float(br.x),bs_vol=float(bs.x),sigma=float(s),kappa3=float(k3),kappa4=float(k4),rho=float(20*result.x[1]),ray_scale=float(result.x[2]),min_Q=float(min(values)),critical_points=roots.tolist(),critical_values=values.tolist(),local_success=bool(result.success),local_message=str(result.message),local_iterations=int(result.nit),local_evaluations=int(result.nfev),search_bounds=bounds,prices={k:v.tolist() for k,v in prices.items()},SSE={k:loss(v) for k,v in prices.items()},RMSE={k:float(np.sqrt(np.mean((v-targets)**2))) for k,v in prices.items()},quadrature_max_difference=float(np.max(np.abs(fast-prices['expansion']))),attained_skew=float(base.skew+k3*base.h[3]/base.var**1.5),attained_kurt=float(base.kurt+(k3*(base.cross-4*base.mean*base.h[3])+k4*base.h[4])/base.var**2))
    summary['relative_SSE_improvement_pct']=100*(1-summary['SSE']['expansion']/summary['SSE']['base'])
    summary['max_price_gap']=float(np.max(np.abs(prices['expansion']-prices['base'])))
    summary['IV']={k:[implied_vol(K,p,spot,R,T) for K,p in zip(strikes,v)] for k,v in prices.items()}
    summary['market_IV']=[implied_vol(K,p,spot,R,T) for K,p in zip(strikes,targets)]
    summary['max_IV_gap']=float(np.max(np.abs(np.array(summary['IV']['expansion'])-summary['IV']['base'])))
    summary['note']='The best feasible solution found by a bounded Powell search at fixed base shape.'
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT / input_name("single_fit")).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (OUT / input_name("single_fit_prices")).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['strike','mid','BS_price','base_price','expansion_price','market_IV','BS_IV','base_IV','expansion_IV'])
        for i,K in enumerate(strikes):w.writerow([K,targets[i],*[prices[k][i] for k in ['BS','base','expansion']],summary['market_IV'][i],*[summary['IV'][k][i] for k in ['BS','base','expansion']]])
    print(json.dumps({k:v for k,v in summary.items() if k not in ['prices','IV','market_IV']},indent=2),flush=True)
    return summary

def extract_slices(data_root):
    config = study()["index_sample"]
    T = config["horizon"]
    R = config["annual_rate"] * T
    quote_date, expiry = config["quote_date"], config["expiry"]
    max_calls = config["max_calls"]
    summaries = {}
    allrows = []
    for name, params in config["initial_estimates"].items():
        path = data_root / config["raw_file_pattern"].format(symbol=name)
        selected=[]
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.startswith(f"{quote_date},"):continue
                p=line.rstrip().split(',')
                if p[2]!=expiry:continue
                selected.append(dict(strike=float(p[1]),kind=p[3],bid=float(p[5]),ask=float(p[6]),volume=float(p[9]),open_interest=float(p[10])))
        pairs={}
        for row in selected:
            mid=(row['bid']+row['ask'])/2
            if row['bid']>0 and row['ask']>row['bid'] and (row['ask']-row['bid'])/mid<=.20:
                pairs.setdefault(row['strike'],{})[row['kind']]=mid
        forwards=[(K,K+(cp['c']-cp['p'])*np.exp(R)) for K,cp in pairs.items() if 'c' in cp and 'p' in cp]
        initialF=float(np.median([x[1] for x in forwards]))
        near=[x[1] for x in forwards if abs(x[0]/initialF-1)<=.03]
        F=float(np.median(near)) if len(near)>=3 else initialF
        calls=[]
        for row in selected:
            mid=(row['bid']+row['ask'])/2
            if row['kind']=='c' and row['bid']>0 and row['ask']>row['bid'] and mid>=.05 and (row['ask']-row['bid'])/mid<=.15 and .85<=row['strike']/F<=1.15:
                calls.append(dict(row,mid=mid))
        calls.sort(key=lambda x:x['strike']);eligible=len(calls)
        if eligible>max_calls:
            idx=np.linspace(0,eligible-1,max_calls).round().astype(int)
            calls=[calls[i] for i in idx]
        K=np.array([x['strike'] for x in calls]);mid=np.array([x['mid'] for x in calls]);spot=F*np.exp(-R)
        # Refine only the scale near the existing base estimate. Shape estimates
        # are retained at their reported precision, so the comparison is fully
        # reproducible; we report the best feasible solution found.
        s0,a,b,_,_=params;base=EGB2(a,b)
        sr=minimize_scalar(lambda s:np.sum(((mid-base.calls(K,s,spot=spot,R=R))/mid)**2),bounds=(.95*s0,1.05*s0),method='bounded',options={'xatol':1e-12})
        s=float(sr.x)
        bs=minimize_scalar(lambda v:np.sum(((mid-bs_calls(K,v,spot,R,T))/mid)**2),bounds=(.03,1.8),method='bounded',options={'xatol':1e-12})
        nodes=np.r_[0.,np.geomspace(1e-5,2e-3,6)];signed=np.r_[-nodes[:0:-1],nodes]
        feasible=[]
        for k3 in signed:
            for k4 in nodes:
                if min(base.critical(k3,k4)[1])>=-1e-10:
                    prices=base.calls(K,s,k3,k4,spot=spot,R=R)
                    feasible.append((float(np.sum(((mid-prices)/mid)**2)),float(k3),float(k4)))
        _,k3,k4=min(feasible)
        bp=base.calls(K,s,spot=spot,R=R,accurate=True);ep=base.calls(K,s,k3,k4,spot=spot,R=R,accurate=True)
        roots,values=base.critical(k3,k4)
        assert min(values)>=-1e-10
        assert np.max(np.abs(ep-base.calls(K,s,k3,k4,spot=spot,R=R)))<1e-7
        summaries[name]=dict(source_file=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),eligible=eligible,used=len(calls),F=F,minimum_mid=float(min(mid)),BS_vol=float(bs.x),SSE_BS=float(bs.fun),SSE_base=float(np.sum(((mid-bp)/mid)**2)),SSE_expansion=float(np.sum(((mid-ep)/mid)**2)),params=[s,a,b,k3,k4],admissible_grid_points=len(feasible),min_Q=float(min(values)),critical_points=roots.tolist(),critical_values=values.tolist())
        for i,row in enumerate(calls):allrows.append(dict(underlying=name,quote_date=quote_date,expiry=expiry,F=F,**row,base_price=float(bp[i]),expansion_price=float(ep[i]),BS_price=float(bs_calls([K[i]],bs.x,spot,R,T)[0])))
        print(name,json.dumps(summaries[name]),flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / input_name("index_summary")).write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    with (OUT / input_name("selected_quotes")).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    return summaries

def sample_figures():
    config = study()["index_sample"]
    T = config["horizon"]
    R = config["annual_rate"] * T
    symbols = tuple(config["initial_estimates"])
    FIGDIR.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    rows=list(csv.DictReader((OUT / input_name("selected_quotes")).open(encoding='utf-8')))
    for smile in [True,False]:
        nrows = math.ceil(len(symbols) / 3)
        fig, axes = plt.subplots(nrows, 3, figsize=(10.2, 8.3 * nrows / 3), layout="constrained")
        for ax, name in zip(axes.flat, symbols):
            data=[r for r in rows if r['underlying']==name]
            K=np.array([float(r['strike']) for r in data]);F=float(data[0]['F']);spot=F*np.exp(-R)
            for key,label,col,ls in [('mid','Market mid','black','o'),('BS_price','Black-Scholes','#555555','--'),('base_price','EGB2 base','#0072B2','-')]:
                values=np.array([float(r[key]) for r in data])
                if smile:values=np.array([implied_vol(k,p,spot,R,T) for k,p in zip(K,values)])
                else:
                    if key=='mid':continue
                    values=np.array([float(r['mid']) for r in data])-values
                ax.plot(K/F,values,ls,color=col,label=label,ms=3,lw=1.3)
            if not smile:ax.axhline(0,color='#999999',lw=.6)
            ax.set(title=name,xlabel='Moneyness K/F',ylabel='Implied volatility' if smile else 'Mid minus model');ax.set_xlim(.85,1.15);ax.grid(alpha=.2)
        for ax in axes.flat[len(symbols):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=7)
        fig.savefig(FIGDIR / ("sample_smiles.pdf" if smile else "sample_price_errors.pdf"))
        plt.close(fig)

def verify_selected():
    """Reprice the provided selected quotes without requiring the raw archive."""
    config = study()["index_sample"]
    T = config["horizon"]
    R = config["annual_rate"] * T
    rows=list(csv.DictReader((OUT / input_name("selected_quotes")).open(encoding='utf-8')))
    summary=json.loads((OUT / input_name("index_summary")).read_text(encoding='utf-8'))
    for name,d in summary.items():
        data=[r for r in rows if r['underlying']==name]
        K=np.array([float(r['strike']) for r in data]);mid=np.array([float(r['mid']) for r in data])
        spot=d['F']*np.exp(-R);s,a,b,k3,k4=d['params'];base=EGB2(a,b)
        for key,args,sse in [('base_price',(0.,0.),'SSE_base'),('expansion_price',(k3,k4),'SSE_expansion')]:
            price=base.calls(K,s,*args,spot=spot,R=R,accurate=True)
            assert np.max(np.abs(price-np.array([float(r[key]) for r in data])))<1e-8
            assert abs(np.sum(((mid-price)/mid)**2)-d[sse])<1e-10
        bp=bs_calls(K,d['BS_vol'],spot,R,T)
        assert abs(np.sum(((mid-bp)/mid)**2)-d['SSE_BS'])<1e-10
        assert min(base.critical(k3,k4)[1])>=0
    assert len(rows) == config["retained_count"]
    print("Selected-quote repricing verified: the SSE values and global positivity certificates agree.", flush=True)

def plot_single_asset(result):
    symbol = study()["single_asset"]["symbol"]
    strikes, targets = load_single_asset_targets()
    FIGDIR.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.6),gridspec_kw={'width_ratios':[1.45,1]},layout='constrained')
    ax=axes[0];ax.plot(strikes,result['market_IV'],'o',color='black',ms=4,label='Market mid')
    ax.plot(strikes,result['IV']['BS'],'--',color='#555555',label='Black-Scholes')
    ax.plot(strikes,result['IV']['base'],color='#0072B2',lw=1.6,label='EGB2 base')
    ax.plot(strikes,result['IV']['expansion'],color='#D55E00',ls='-.',lw=1.6,label='EGB2 expansion (N=4)')
    ax.set(xlabel='Strike K',ylabel='Annualized implied volatility',title=f"(a) {symbol} smile and fitted calls");ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axes[1];ax.axhline(0,color='#888888',lw=.7);gap=100*(np.array(result['IV']['expansion'])-result['IV']['base'])
    ax.plot(strikes,gap,'o-',color='#D55E00',ms=3);ax.set(xlabel='Strike K',ylabel='IV difference (percentage points)',title='(b) Expansion minus base');ax.grid(alpha=.2)
    fig.savefig(FIGDIR/'empirical_iv_fit.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.6),gridspec_kw={'width_ratios':[1.45,1]},layout='constrained')
    ax=axes[0];ax.axhline(0,color='#888888',lw=.7)
    for name,label,col,ls in [('BS','Black-Scholes','#555555','--'),('base','EGB2 base','#0072B2','-'),('expansion','EGB2 expansion (N=4)','#D55E00','-.')]:
        ax.plot(strikes,targets-np.array(result['prices'][name]),ls,color=col,label=label,lw=1.6)
    ax.set(xlabel='Strike K',ylabel='Market mid minus model ($)',title=f"(a) {symbol} pricing errors");ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axes[1];ax.axhline(0,color='#888888',lw=.7);ax.plot(strikes,np.array(result['prices']['expansion'])-result['prices']['base'],'o-',color='#D55E00',ms=3)
    ax.set(xlabel='Strike K',ylabel='Call price difference ($)',title='(b) Expansion minus base');ax.grid(alpha=.2)
    fig.savefig(FIGDIR/'empirical_price_errors.pdf');plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path);ap.add_argument('--figures',action='store_true');ap.add_argument('--verify-selected',action='store_true');args=ap.parse_args()
    result=fit_single_asset()
    if args.data_root:extract_slices(args.data_root)
    if args.verify_selected:verify_selected()
    if args.figures:
        plot_single_asset(result)
        if args.data_root or args.verify_selected:sample_figures()
