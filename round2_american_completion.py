"""Calibrate the common-information American completion of an EGB2 law.

One profiled information probability is shared by every strike. Authorized
retained targets and discrete-dividend terms are loaded at run time.
"""
from pathlib import Path
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import hashlib
import time
import numpy as np
from scipy.optimize import differential_evolution, least_squares, minimize_scalar
from scipy.special import ndtr
import round2_continuous_calibration as continuous
from study_inputs import input_name, study

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'code' / 'results'
ANGLE = continuous.ANGLE_LIMIT


@dataclass(frozen=True)
class ContractTerms:
    horizon: float
    time_to_dividend: float
    annual_rate: float
    spot: float
    cash_dividend: float

    @property
    def horizon_return(self):
        return self.annual_rate * self.horizon

    def forward(self, entitlement):
        return (self.spot - entitlement * math.exp(-self.annual_rate * self.time_to_dividend)) * math.exp(self.horizon_return)


@lru_cache(maxsize=1)
def contract_terms():
    sample = study()['single_asset']
    return ContractTerms(
        horizon=sample['horizon'],
        time_to_dividend=sample['time_to_dividend'],
        annual_rate=sample['annual_rate'],
        spot=sample['spot'],
        cash_dividend=sample['cash_dividend'],
    )


def reference_fit():
    return json.loads((OUT / input_name('single_fit')).read_text(encoding='utf-8'))


def load():
    with (OUT / input_name('single_fit_prices')).open(newline='', encoding='utf-8') as stream:
        data = list(csv.DictReader(stream))
    return np.array([float(x['strike']) for x in data]), np.array([float(x['mid']) for x in data])


def metrics(prices, target):
    return dict(relative_SSE=float(np.sum(((prices-target)/target)**2)),
                RMSE=float(np.sqrt(np.mean((prices-target)**2))))


def bounds(european, strikes):
    terms = contract_terms()
    n = len(strikes)
    lower = np.maximum(european[:n], terms.spot-strikes*math.exp(-terms.annual_rate*terms.time_to_dividend))
    upper = european[n:]
    assert np.min(upper-lower) > -2e-8
    return lower, np.maximum(upper, lower)


def profile(lower, upper, target, weights):
    delta = upper-lower
    denom = float(np.sum((delta/weights)**2))
    probability = float(np.clip(np.sum(delta*(target-lower)/weights**2)/denom, 0, 1)) if denom else 0.0
    return probability, lower+probability*delta


def scanned_minimum(objective, interval):
    grid=np.linspace(interval[0],interval[1],81)
    values=np.array([objective(x) for x in grid])
    choices=[(float(values.min()),float(grid[np.argmin(values)]))]
    for i in np.argsort(values)[:6]:
        low,high=grid[max(0,i-1)],grid[min(len(grid)-1,i+1)]
        result=minimize_scalar(objective,bounds=(low,high),method='bounded',options={'xatol':1e-13})
        choices.append((float(result.fun),float(result.x)))
    return min(choices,key=lambda x:x[0])[1]


def bs_european(strikes, volatility, forward=None):
    terms = contract_terms()
    forward=terms.forward(terms.cash_dividend) if forward is None else forward
    sd = volatility*math.sqrt(terms.horizon)
    d1=(np.log(forward/strikes)+0.5*sd*sd)/sd
    return math.exp(-terms.horizon_return)*(forward*ndtr(d1)-strikes*ndtr(d1-sd))


def fit(loss, probability_fixed=None):
    strikes,target=load()
    terms = contract_terms()
    original = reference_fit()
    forward = terms.forward(terms.cash_dividend)
    beta=math.exp(-terms.annual_rate*(terms.horizon-terms.time_to_dividend))
    shifted=np.minimum(strikes,(strikes-terms.cash_dividend)/beta)
    both=np.r_[strikes,shifted]
    weights=target if loss=='relative' else np.ones_like(target)
    engine=continuous.FixedShapePricing(original['c1'],original['c2'],forward,both)
    discount_adjustment=math.exp(continuous.index_horizon_return()-terms.horizon_return)
    scale_bounds=np.log([.25*original['base_sigma'],4*original['base_sigma']])

    def choose(low,up):
        if probability_fixed is None:
            return profile(low,up,target,weights)
        return probability_fixed,low+probability_fixed*(up-low)

    def prices(x):
        sigma,k3,k4=engine.decode(x)
        return engine.calls(sigma,k3,k4)*discount_adjustment

    def residual(x):
        low,up=bounds(prices(x),strikes)
        _,american=choose(low,up)
        return (american-target)/weights

    def cost(x): return float(np.sum(residual(x)**2))
    base_log_scale=scanned_minimum(lambda z:cost([z,0,0]),scale_bounds)
    starts=[np.array([base_log_scale,0,0])]
    search_bounds=[tuple(scale_bounds),(-ANGLE,ANGLE),(0,1-1e-8)]
    de=differential_evolution(cost,search_bounds,seed=493 if loss=='relative' else 499,
                              popsize=12,maxiter=110,tol=1e-9,polish=False,workers=1)
    starts.append(de.x)
    rng=np.random.default_rng(167)
    starts.extend(np.array([base_log_scale,rng.uniform(-1.4,1.4),rng.uniform(.05,.95)]) for _ in range(12))
    candidates=[(cost(starts[0]),starts[0])]
    for initial in starts:
        result=least_squares(residual,initial,bounds=np.array(search_bounds).T,
                             max_nfev=650,xtol=1e-11,ftol=1e-11,gtol=1e-11)
        candidates.append((float(np.sum(result.fun**2)),result.x))
    best=min(candidates,key=lambda x:x[0])[1]
    result={}
    for model,x in [('EGB2 base',np.array([base_log_scale,0,0])),('EGB2 fourth order',best)]:
        sigma,k3,k4=engine.decode(x)
        exact,certificate=engine.validate(sigma,k3,k4)
        exact*=discount_adjustment
        low,up=bounds(exact,strikes)
        probability,american=choose(low,up)
        result[model]=dict(sigma=sigma,c1=original['c1'],c2=original['c2'],kappa3=k3,kappa4=k4,p=probability,
                           metrics=metrics(american,target),european_metrics=metrics(exact[:len(strikes)],target),
                           max_exercise_adjustment=float(np.max(american-exact[:len(strikes)])),
                           european_prices=exact[:len(strikes)].tolist(),american_prices=american.tolist(),
                           lower=low.tolist(),upper=up.tolist(),certificate=certificate)
    def bs_cost(vol):
        low,up=bounds(bs_european(both,vol),strikes)
        _,american=choose(low,up)
        return float(np.sum(((american-target)/weights)**2))
    bs_vol=math.exp(scanned_minimum(lambda z:bs_cost(math.exp(z)),np.log([.03,.8])))
    low,up=bounds(bs_european(both,bs_vol),strikes)
    probability,american=choose(low,up)
    result['Black-Scholes terminal']=dict(annualized_vol=bs_vol,p=probability,
                                         metrics=metrics(american,target),american_prices=american.tolist())
    # The old retained scale and coefficients, with dividend carry now matched.
    reference={}
    for model,scale,k3,k4 in [('base',original['base_sigma'],0,0),
                             ('expansion',original['sigma'],original['kappa3'],original['kappa4'])]:
        euro=engine.calls(scale,k3,k4)*discount_adjustment
        low,up=bounds(euro,strikes)
        reference[model]=dict(european=euro[:len(strikes)].tolist(),lower=low.tolist(),upper=up.tolist(),
                              max_upper_minus_european=float(np.max(up-euro[:len(strikes)])))
    return dict(loss=loss,probability_fixed=probability_fixed,models=result,old_parameter_envelopes=reference,
                strikes=strikes.tolist(),targets=target.tolist(),shifted_strikes=shifted.tolist(),
                parameter_bounds=dict(scale=np.exp(scale_bounds).tolist(),angle=[-ANGLE,ANGLE],radial=[0,1-1e-8]),
                search=dict(de_seed=493 if loss=='relative' else 499,de_popsize=12,de_maxiter=110,
                            local_starts=len(starts),local_max_nfev=650),
                forward=forward,entitlement=terms.cash_dividend,ex_date_days=round(365*terms.time_to_dividend),
                expiry_days=round(365*terms.horizon),rate=terms.annual_rate)


def verify(report):
    strikes,target=load()
    terms = contract_terms()
    original = reference_fit()
    discount_adjustment = math.exp(continuous.index_horizon_return()-terms.horizon_return)
    beta=math.exp(-terms.annual_rate*(terms.horizon-terms.time_to_dividend))
    both=np.r_[strikes,np.minimum(strikes,(strikes-terms.cash_dividend)/beta)]
    engine=continuous.FixedShapePricing(original['c1'],original['c2'],terms.forward(terms.cash_dividend),both)
    for case in report['fits']:
        weights=target if case['loss']=='relative' else np.ones_like(target)
        for name,data in case['models'].items():
            if name=='Black-Scholes terminal':
                euro=bs_european(both,data['annualized_vol'])
            else:
                exact,certificate=engine.validate(data['sigma'],data['kappa3'],data['kappa4'])
                euro=exact*discount_adjustment
            low,up=bounds(euro,strikes)
            if case.get('probability_fixed') is None:
                probability,american=profile(low,up,target,weights)
            else:
                probability=case['probability_fixed']
                american=low+probability*(up-low)
            assert np.max(np.abs(american-np.array(data['american_prices'])))<2e-7
            assert abs(probability-data['p'])<1e-7
            for key,value in metrics(american,target).items():
                assert abs(value-data['metrics'][key])<1e-7
            assert np.min(american-euro[:len(strikes)])>=-2e-8
            assert np.max(american-euro[:len(strikes)])<=terms.cash_dividend*math.exp(-terms.annual_rate*terms.time_to_dividend)+2e-8
    for scenario in report.get('payment_delay_sensitivity',[]):
        entitlement=scenario['entitlement']
        shifted=np.minimum(strikes,(strikes-entitlement)/beta)
        sensitivity_engine=continuous.FixedShapePricing(original['c1'],original['c2'],scenario['forward'],np.r_[strikes,shifted])
        exact,certificate=sensitivity_engine.validate(scenario['sigma'],0,0)
        euro=exact*discount_adjustment
        low,up=bounds(euro,strikes)
        weights=target if scenario['loss']=='relative' else np.ones_like(target)
        probability,american=profile(low,up,target,weights)
        for key,value in metrics(american,target).items():
            assert abs(value-scenario['metrics'][key])<1e-7
    print(f'American completion: two losses, three terminal families, same p across all {len(strikes)} strikes verified.')


def payment_delay_sensitivity():
    strikes,target=load()
    terms = contract_terms()
    original = reference_fit()
    discount_adjustment = math.exp(continuous.index_horizon_return()-terms.horizon_return)
    scenarios=[]
    for delay in study()['single_asset']['payment_delays_days']:
        entitlement=terms.cash_dividend*math.exp(-terms.annual_rate*delay/365)
        forward=terms.forward(entitlement)
        beta=math.exp(-terms.annual_rate*(terms.horizon-terms.time_to_dividend))
        both=np.r_[strikes,np.minimum(strikes,(strikes-entitlement)/beta)]
        engine=continuous.FixedShapePricing(original['c1'],original['c2'],forward,both)
        for loss in ['relative','dollar']:
            weights=target if loss=='relative' else np.ones_like(target)
            def evaluate(log_scale):
                euro=engine.calls(math.exp(log_scale))*discount_adjustment
                low,up=bounds(euro,strikes)
                probability,american=profile(low,up,target,weights)
                return probability,american
            best=minimize_scalar(lambda x:float(np.sum(((evaluate(x)[1]-target)/weights)**2)),
                                 bounds=np.log([.006,.11]),method='bounded',options={'xatol':1e-12})
            probability,american=evaluate(best.x)
            scenarios.append(dict(payment_delay_days=delay,loss=loss,entitlement=entitlement,
                                  forward=forward,sigma=math.exp(best.x),p=probability,
                                  metrics=metrics(american,target)))
    return scenarios


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    path=OUT/'round2_american_completion.json'
    if args.verify_only:
        verify(json.loads(path.read_text()))
        return
    started=time.perf_counter()
    report=dict(method='Common-information martingale completion; retrospective issuer-dividend sensitivity.',
                fits=[fit('relative'),fit('dollar'),fit('relative',0.0),fit('dollar',0.0)],
                payment_delay_sensitivity=payment_delay_sensitivity())
    report['runtime_seconds']=time.perf_counter()-started
    input_files = (input_name('single_fit_prices'), input_name('single_fit'), 'round2_dividend_sources.json')
    report['source_sha256']={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in input_files}
    report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    verify(report)
    for case in report['fits']:
        for name,data in case['models'].items():
            print(case['loss'],'fixed_p',case['probability_fixed'],name,json.dumps(dict(p=data['p'],**data['metrics'])),flush=True)
    print('runtime',report['runtime_seconds'],flush=True)


if __name__=='__main__': main()
