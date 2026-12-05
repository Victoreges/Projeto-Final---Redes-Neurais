"""Atributos causais de resíduos e quantis; referências ajustadas apenas no bloco limpo."""
import numpy as np

QUANTILE_METHODS = {
    'quantile_violation': 'pred_quantile_violation_max',
    'quantile_normalized': 'pred_quantile_normalized_max',
    'quantile_empirical': 'pred_quantile_empirical_max',
}


def _arrays(quantiles, targets):
    q, y = np.asarray(quantiles, float), np.asarray(targets, float)
    if q.ndim != 3 or q.shape[-1] != 3 or q.shape[:-1] != y.shape:
        raise ValueError('Expected quantiles [N,D,3], targets [N,D].')
    if not np.isfinite(q).all() or not np.isfinite(y).all() or (np.diff(q, axis=-1)<0).any():
        raise ValueError('Non-finite or crossed quantiles.')
    return q, y


def fit_quantile_reference(quantiles, targets):
    q, y = _arrays(quantiles, targets)
    if len(y) < 2:
        raise ValueError('At least two clean reference targets required.')
    width = q[...,2]-q[...,0]
    floor = np.maximum(1e-6, .05*np.median(width, axis=0))
    normalized = np.abs(y-q[...,1])/np.maximum(width,floor)
    return {'floor':floor,'sorted_normalized':np.sort(normalized,axis=0)}


def quantile_features(quantiles, targets, reference):
    q,y = _arrays(quantiles,targets)
    width=q[...,2]-q[...,0]
    violation=np.maximum(0.,np.maximum(q[...,0]-y,y-q[...,2]))
    normalized=np.abs(y-q[...,1])/np.maximum(width,reference['floor'])
    ref=reference['sorted_normalized']; n=len(ref)
    if ref.shape[1]!=y.shape[1]:
        raise ValueError('Incompatible reference.')
    empirical=np.empty_like(normalized)
    for j in range(y.shape[1]):
        idx=np.searchsorted(ref[:,j],normalized[:,j],side='left')
        empirical[:,j]=-np.log((1.+n-idx)/(n+1.))
    return {'quantile_violation':violation,'quantile_normalized':normalized,'quantile_empirical':empirical}


def interval_diagnostics(quantiles, targets, attacked, reference):
    q,y=_arrays(quantiles,targets); attacked=np.asarray(attacked,bool)
    if attacked.shape!=y.shape:
        raise ValueError('Incompatible labels.')
    lo,med,hi=q[...,0],q[...,1],q[...,2]
    width=hi-lo; inside=(y>=lo)&(y<=hi)
    def masked_mean(values,mask):
        return np.divide((values*mask).sum(axis=0),mask.sum(axis=0),out=np.full(y.shape[1],np.nan),where=mask.sum(axis=0)>0)
    err=y[...,None]-q; tau=np.array([.05,.5,.95])
    pinball=np.maximum(tau*err,(tau-1)*err)
    return {'coverage':inside.mean(axis=0),'coverage_normal_channel':masked_mean(inside,~attacked),
        'coverage_attacked_channel':masked_mean(inside,attacked),
        'below_interval_fraction':(y<lo).mean(axis=0),'above_interval_fraction':(y>hi).mean(axis=0),
        'mean_width':width.mean(axis=0),'median_width':np.median(width,axis=0),
        'width_floor_fraction':(width<reference['floor']).mean(axis=0),
        'pinball_q05':pinball[...,0].mean(axis=0),'pinball_q50':pinball[...,1].mean(axis=0),
        'pinball_q95':pinball[...,2].mean(axis=0),
        'interval_score':(width+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)).mean(axis=0)}


# Atributos adicionais de cinco quantis
# Descritores de cinco quantis; nenhuma estatística é ajustada fora da referência limpa.
import numpy as np
TAUS = np.array([.05,.25,.5,.75,.95])
NAMES = ('iqr','iqr_violation_normalized','signed_iqr_residual','cdf_interpolated',
         'central_asymmetry','tail_to_iqr','tail_asymmetry')


def validate(q,y):
    q,y=np.asarray(q,dtype=float),np.asarray(y,dtype=float)
    if y.ndim!=2 or y.shape[1]!=3 or q.shape!=(*y.shape,5) or not np.isfinite(q).all() or not np.isfinite(y).all() or (np.diff(q,axis=-1)<0).any():
        raise ValueError('Expected finite ordered N x 3 x 5 quantiles and N x 3 targets')
    return q,y


def fit_five_reference(q,y):
    q,y=validate(q,y)
    if len(y)<2: raise ValueError('Need clean reference')
    return {'iqr_floor':np.maximum(1e-6,.05*np.median(q[...,3]-q[...,1],axis=0)),
            'outer_floor':np.maximum(1e-6,.05*np.median(q[...,4]-q[...,0],axis=0))}


def augment_five(base,q,y,ref):
    q,y=validate(q,y); base=np.asarray(base,float)
    if base.shape!=(len(y),18) or not np.isfinite(base).all(): raise ValueError('Expected 18 baseline features')
    lo,l,m,u,hi=np.moveaxis(q,-1,0)
    iqr=u-l; outer=hi-lo; safe=np.maximum(iqr,ref['iqr_floor'])
    # Interpolate only between adjacent learned knots. Outside the outer
    # interval, saturate at .05/.95: no invented parametric tail extrapolation.
    cdf=np.full_like(y,.05)
    for j in range(4):
        a,b=q[...,j],q[...,j+1]
        frac=np.clip(np.divide(y-a,np.maximum(b-a,1e-12)),0.,1.)
        cdf+=(TAUS[j+1]-TAUS[j])*np.where(b>a,frac,(y>=b).astype(float))
    left=l-lo; right=hi-u
    extra=np.stack((iqr,np.maximum(0.,np.maximum(l-y,y-u))/safe,
        (y-m)/safe,cdf,((u-m)-(m-l))/safe,(left+right)/safe,
        (right-left)/np.maximum(outer,ref['outer_floor'])),axis=-1).reshape(len(y),21)
    out=np.column_stack((base,y-m,extra))
    if not np.isfinite(out).all(): raise ValueError('Non-finite extended quantile features')
    return out


def five_diagnostics(q,y,attacked,ref):
    q,y=validate(q,y); attacked=np.asarray(attacked,bool)
    if attacked.shape!=y.shape: raise ValueError('Invalid diagnostic mask')
    inside=(y>=q[...,1])&(y<=q[...,3]); iqr=q[...,3]-q[...,1]
    def masked(mask):
        return np.divide((inside&mask).sum(0),mask.sum(0),out=np.full(3,np.nan),where=mask.sum(0)>0)
    err=y[...,None]-q; loss=np.maximum(TAUS*err,(TAUS-1)*err)
    return {'q5_coverage_iqr':inside.mean(0),'q5_coverage_iqr_normal':masked(~attacked),
        'q5_coverage_iqr_attacked':masked(attacked),'q5_mean_iqr':iqr.mean(0),
        'q5_iqr_floor_fraction':(iqr<ref['iqr_floor']).mean(0),
        'q5_pinball_q25':loss[...,1].mean(0),'q5_pinball_q75':loss[...,3].mean(0),
        'q5_mean_pinball':loss.mean((0,2)),
        'q5_interval_score_iqr':(iqr+4*np.maximum(q[...,1]-y,0)+4*np.maximum(y-q[...,3],0)).mean(0)}


# Atributos temporais causais
# Resíduos temporais causais: sequências independentes por bloco cronológico.
import numpy as np

MODES = ('signed', 'temporal')

def augment_temporal(base, residuals, timestamps, mode, step_minutes=15):
    """18 baseline + signed residuals (21) or 8 per channel + availability (43).
    No future observations, labels, padding across gaps, or fitted statistics.
    Missing lags are zero, explicitly identified by history length (0..3).
    """
    x=np.asarray(base,float); r=np.asarray(residuals,float); ts=np.asarray(timestamps.asi8 if hasattr(timestamps,'asi8') else timestamps,dtype=np.int64)
    if x.shape!=(len(r),18) or r.shape!=(len(x),3) or ts.shape!=(len(x),) or not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError('Invalid temporal feature inputs')
    if len(ts)>1 and np.any(np.diff(ts)<=0): raise ValueError('Timestamps must increase strictly')
    if mode=='signed': return np.column_stack((x,r))
    if mode!='temporal': raise ValueError(mode)
    n=len(r); step=step_minutes*60*10**9
    lag=np.zeros((n,4,3)); lag[:,0]=r
    valid=np.zeros((n,4),bool); valid[:,0]=True
    for j in range(1,4):
        valid[j:,j]=valid[j:,j-1] & ((ts[j:]-ts[:-j])==j*step)
        lag[j:,j]=np.where(valid[j:,j,None],r[:-j],0.)
    count=valid.sum(axis=1)
    mean=lag.sum(axis=1)/count[:,None]
    std=np.sqrt(np.sum(np.where(valid[:,:,None],(lag-mean[:,None,:])**2,0.),axis=1)/count[:,None])
    delta=np.where(valid[:,1,None],r-lag[:,1],0.)
    # 1 when all available signs agree and are nonzero, 0 for cancellation/zeros.
    sign_consistency=np.abs(np.sign(lag).sum(axis=1))/count[:,None]
    extra=np.stack((r,lag[:,1],lag[:,2],lag[:,3],mean,std,delta,sign_consistency),axis=-1).reshape(n,24)
    out=np.column_stack((x,extra,(count-1)/3.))
    if not np.isfinite(out).all(): raise ValueError('Nonfinite temporal features')
    return out
