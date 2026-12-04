"""Diagnósticos exclusivamente descritivos; não alteram modelos ou limiares."""
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import average_precision_score, roc_auc_score
from classifiers import ATTRIBUTES
from features import NAMES, TAUS
from pipeline import FEATURES

PARTITIONS = ('train', 'reference', 'classifier', 'calibration', 'test')
ATTR_NAMES = (*ATTRIBUTES, 'signed_residual', *NAMES,
              'prediction_raw', 'observed_raw', 'relative_residual', 'absolute_relative_residual')
FILES = ('diagnostico_perfil.csv', 'diagnostico_predicao.csv',
         'diagnostico_ataques.csv', 'diagnostico_scores.csv')
STEP = 900_000_000_000


def stats(x, prefix=''):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    out = {prefix+'n': len(x)}
    names = ('mean', 'std', 'q05', 'q25', 'q50', 'q75', 'q95')
    values = [x.mean(), x.std(), *np.quantile(x, [.05,.25,.5,.75,.95])] if len(x) else [np.nan]*7
    out.update({prefix+k: float(v) for k,v in zip(names, values)})
    return out


def correlation(x, ts, lag):
    if len(x) <= lag:
        return np.nan, 0
    # Exige todo o intervalo regular, não apenas posições consecutivas no CSV.
    keep = ts[lag:] - ts[:-lag] == STEP*lag
    a,b = x[:-lag][keep],x[lag:][keep]
    return (float(np.corrcoef(a,b)[0,1]) if len(a)>1 and a.std()>0 and b.std()>0 else np.nan, len(a))


def drift(x, baseline, scale=1.):
    if not len(x) or not len(baseline):
        return dict(ks=np.nan, wasserstein_scaled=np.nan)
    return dict(ks=float(ks_2samp(x,baseline).statistic),
                wasserstein_scaled=float(wasserstein_distance(x,baseline)/max(float(scale),1e-12)))


def profile_rows(meta, raw, timestamps, blocks, scale, scaler):
    rows=[]
    for partition, sl in zip(PARTITIONS, blocks):
        ts=timestamps[sl].asi8
        for j,feature in enumerate(FEATURES):
            x=raw[sl,j]; base=raw[blocks[0],j]
            row=dict(meta, partition=partition, feature=feature,
                     start_utc=str(timestamps[sl][0]), end_utc=str(timestamps[sl][-1]),
                     gap_count=int((np.diff(ts)!=STEP).sum()),
                     zero_fraction=float((x==0).mean()), negative_fraction=float((x<0).mean()),
                     near_zero_threshold=float(.01*scale[j]),
                     near_zero_fraction=float((np.abs(x)<=.01*scale[j]).mean()),
                     attack_reference_scale=float(scale[j]), train_scaler_scale=float(scaler.scale_[j]),
                     **stats(x,'raw_'), **drift(x,base,scaler.scale_[j]))
            for lag in (1,4,96,672):
                row[f'autocorr_lag_{lag}'],row[f'n_pairs_lag_{lag}']=correlation(x,ts,lag)
            rows.append(row)
    return rows


def prediction_rows(meta, partition, sc, scaler, reference):
    rows=[]
    for j,f in enumerate(FEATURES):
        q=sc.quantiles_full[:,j,:].astype(float); y=sc.targets[:,j].astype(float)
        err=y-q[:,2]; width=q[:,4]-q[:,0]; iqr=q[:,3]-q[:,1]
        pin=np.maximum(TAUS*(y[:,None]-q),(TAUS-1)*(y[:,None]-q))
        masks={'all':np.ones(len(y),bool), 'event_normal':~sc.y_event.astype(bool),
               'channel_attacked':sc.y_var[:,j].astype(bool),
               'channel_normal_during_attack':sc.y_event.astype(bool)&~sc.y_var[:,j].astype(bool)}
        for group,mask in masks.items():
            if not mask.any(): continue
            e=err[mask]; w=width[mask]; v=iqr[mask]; yy=y[mask]; qq=q[mask]
            rows.append(dict(meta,partition=partition,feature=f,group=group,n_targets=int(mask.sum()),
                mae_std=float(np.abs(e).mean()),rmse_std=float(np.sqrt((e**2).mean())),
                mae_raw=float(np.abs(e).mean()*scaler.scale_[j]),
                mean_pinball_std=float(pin[mask].mean()),
                coverage_q05_q95=float(((yy>=qq[:,0])&(yy<=qq[:,4])).mean()),
                coverage_q25_q75=float(((yy>=qq[:,1])&(yy<=qq[:,3])).mean()),
                below_q05=float((yy<qq[:,0]).mean()),above_q95=float((yy>qq[:,4]).mean()),
                **stats(e,'residual_std_'),**stats(np.abs(e),'abs_residual_std_'),
                **stats(w,'outer_width_std_'),**stats(v,'iqr_std_'),
                **{f'abs_residual_vs_reference_{k}':z for k,z in drift(np.abs(e),np.abs(reference.residuals[:,j])).items()}))
    return rows


def history_flags(labels, starts, ctx):
    p=np.vstack([np.zeros((1,3),int),np.cumsum(labels,axis=0,dtype=int)])
    return (p[starts+ctx]-p[starts])>0


def paired_rows(meta, sc, clean, attack, raw, starts, ctx, scaler, reference):
    ix=starts+ctx
    if len(clean.targets)!=len(ix) or len(sc.targets)!=len(ix):
        raise ValueError('Janelas de diagnóstico não pareadas.')
    delta=(attack.data[ix]-raw[ix])/scaler.scale_
    # Confere os alvos pareados na mesma representação usada pelo dataset.
    np.testing.assert_array_equal(sc.targets, scaler.transform(attack.data[ix]).astype(np.float32))
    np.testing.assert_array_equal(clean.targets, scaler.transform(raw[ix]).astype(np.float32))
    hist=history_flags(attack.variable_labels, starts, ctx)
    event=sc.y_event.astype(bool)
    rows=[]
    for j,f in enumerate(FEATURES):
        y=sc.y_var[:,j].astype(bool)
        d=np.abs(delta[:,j]); history_shift=sc.predictions[:,j]-clean.predictions[:,j]
        q=clean.quantiles_full[:,j,:]; iqr=q[:,3]-q[:,1]; width=q[:,4]-q[:,0]
        mae=float(np.abs(reference.residuals[:,j]).mean())
        groups={'attacked':y,'attacked_no_history':y&~hist.any(1),
                'attacked_with_history':y&hist.any(1),'selective_negative':event&~y,
                'normal_no_history':~event&~hist.any(1),'normal_with_history':~event&hist.any(1)}
        for group,mask in groups.items():
            if not mask.any(): continue
            base=dict(meta,feature=f,group=group,n_targets=int(mask.sum()),
                      n_own_history_attacked=int((mask&hist[:,j]).sum()),reference_mae_std=mae,
                      ratio_floor_std=1e-8,zero_delta_fraction=float((d[mask]==0).mean()),
                      **stats(d[mask]*scaler.scale_[j],'absolute_delta_raw_'),
                      **stats(d[mask],'absolute_delta_std_'),
                      **stats(d[mask]/max(mae,1e-8),'delta_over_reference_mae_'),
                      **stats(d[mask]/np.maximum(iqr[mask],1e-8),'delta_over_clean_iqr_'),
                      **stats(d[mask]/np.maximum(width[mask],1e-8),'delta_over_clean_outer_width_'),
                      **stats(np.abs(history_shift[mask]),'history_prediction_shift_std_'),
                      **stats(np.abs(clean.residuals[mask,j]),'clean_abs_residual_std_'),
                      **stats(np.abs(sc.residuals[mask,j]),'observed_abs_residual_std_'))
            base['fraction_delta_below_reference_mae']=float((d[mask]<mae).mean())
            observed_q = sc.quantiles_full[:,j,:]
            base['coverage_clean_target_clean_history'] = float(((clean.targets[mask,j]>=q[mask,0])&(clean.targets[mask,j]<=q[mask,4])).mean())
            base['coverage_observed_target_clean_history'] = float(((sc.targets[mask,j]>=q[mask,0])&(sc.targets[mask,j]<=q[mask,4])).mean())
            base['coverage_observed_target_observed_history'] = float(((sc.targets[mask,j]>=observed_q[mask,0])&(sc.targets[mask,j]<=observed_q[mask,4])).mean())
            rows.append(base)
    return rows


def score_summary(meta, partition, feature, name, values, truth, event, threshold=np.nan, baseline=None):
    values=np.asarray(values,float); truth=np.asarray(truth,bool); event=np.asarray(event,bool)
    row=dict(meta,partition=partition,feature=feature,score=name,threshold=threshold,
             **stats(values[truth],'positive_'),**stats(values[~truth],'negative_'),
             **stats(values[~event],'event_normal_'),**stats(values[event&~truth],'selective_negative_'))
    row.update(prevalence=float(truth.mean()),roc_auc=np.nan,pr_auc=np.nan,
               roc_auc_within_attacks=np.nan,pr_auc_within_attacks=np.nan)
    for suffix,mask in (('',np.ones(len(truth),bool)),('_within_attacks',event)):
        if len(np.unique(truth[mask]))==2:
            row['roc_auc'+suffix]=float(roc_auc_score(truth[mask],values[mask]))
            row['pr_auc'+suffix]=float(average_precision_score(truth[mask],values[mask]))
    if np.isfinite(threshold):
        # Evento usa >, canais usam >=, como Candidate.predict.
        alarm=values>threshold if feature=='event' else values>=threshold
        for group,mask in (('event_normal',~event),('selective_negative',event&~truth),('positive',truth)):
            row[group+'_positive_rate']=float(alarm[mask].mean()) if mask.any() else np.nan
    if baseline is not None:
        row.update({f'vs_clean_calibration_{k}':v for k,v in drift(values[~event],baseline).items()})
    return row


def score_rows(meta, partition, sc, blocks, candidates, calibration_clean=None):
    rows=[]; stored={}; event=sc.y_event.astype(bool)
    x=blocks['relative'].reshape(len(event),3,len(ATTR_NAMES))
    def add(feature,name,values,truth,threshold=np.nan):
        key=(feature,name); values=np.asarray(values,float)
        rows.append(score_summary(meta,partition,feature,name,values,truth,event,threshold,
                    None if calibration_clean is None else calibration_clean[key]))
        stored[key]=values.copy()
    for j,f in enumerate(FEATURES):
        for i,name in enumerate(ATTR_NAMES):
            # Atributos assinados não são necessariamente scores crescentes de anomalia.
            add(f,'attribute_'+name,x[:,j,i],sc.y_var[:,j])
    for name,candidate in candidates.items():
        ev,vs,_=candidate.scores(blocks)
        add('event',name,ev,event,candidate.threshold)
        for j,f in enumerate(FEATURES):
            add(f,name,vs[:,j],sc.y_var[:,j],candidate.variable_thresholds[j])
    return rows,stored
