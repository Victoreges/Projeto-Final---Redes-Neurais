"""Perfil computacional W: medidas sincronizadas, sem alterar os modelos.

RSS do processo é amostrado (não é memória isolada do modelo); psutil opcional.
Tempo de inferência em janelas já construídas/padronizadas, sem I/O de rede/disco.
"""
from contextlib import contextmanager
from io import BytesIO
from time import perf_counter
import copy
import os
import platform
import threading
import numpy as np
import torch
import sklearn
from torch.utils.data import Subset
from individual_models import Classifier
from training_timing import FitTimer
from alora_core import score_loader, prediction_objective, tnn_geman_low_rank_loss
from pipeline import make_loader, empirical_tail_score
from features import quantile_features, augment_five
from classifiers import fusion_features
from improvements import relative_features
from o_refinement import regime_features
from ensemble_calibration import G_METHODS
from p_refinement import P_METHODS
from q_refinement import Q_METHODS

BASE_METHODS = (G_METHODS[0], P_METHODS[0], Q_METHODS[2])

def predictor_conditions():
    return [(0.025,'equal',0.30),(0.,'equal',0.30)]

def predictor_condition(lam,rate):
    return {(0.025,0.30):'reference',(0.,0.30):'no_lowrank'}[(lam,rate)]

def methods_for(lam,rate):
    return BASE_METHODS if predictor_condition(lam,rate)=='reference' else (Q_METHODS[2],)

def hardware(device):
    import sys
    try:
        import psutil
        ram=psutil.virtual_memory().total
    except ImportError:
        ram=np.nan
    return dict(w_device=str(device),w_platform=platform.platform(),w_cpu=os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine(),
                w_cpu_logical=os.cpu_count(),w_ram_total_bytes=ram,w_python=sys.version.split()[0],
                w_torch=str(torch.__version__),w_sklearn=sklearn.__version__,
                w_torch_threads=torch.get_num_threads(),w_torch_interop_threads=torch.get_num_interop_threads(),
                w_cuda_version=torch.version.cuda or '',
                w_gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else '',
                w_gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory if device.type=='cuda' else np.nan)

@contextmanager
def memory_sample(device):
    """Amostragem RSS em thread; pico CUDA alocado pelo PyTorch, não VRAM total."""
    d={}; stop=threading.Event(); th=None
    try:
        import psutil
        proc=psutil.Process()
        base=proc.memory_info().rss; peak=[base]
        def sample():
            while not stop.wait(.01):
                peak[0]=max(peak[0],proc.memory_info().rss)
        th=threading.Thread(target=sample,daemon=True); th.start()
    except ImportError:
        proc=None; base=np.nan; peak=[np.nan]
    if device.type=='cuda':
        torch.cuda.synchronize(device); cuda_base=torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else: cuda_base=np.nan
    try: yield d
    finally:
        stop.set()
        if th is not None: th.join()
        if proc is not None: peak[0]=max(peak[0],proc.memory_info().rss)
        d.update(w_rss_baseline_bytes=base,w_rss_sampled_peak_bytes=peak[0],
                 w_rss_sampled_delta_bytes=peak[0]-base)
        if device.type=='cuda':
            torch.cuda.synchronize(device); cp=torch.cuda.max_memory_allocated(device)
            d.update(w_cuda_baseline_bytes=cuda_base,w_cuda_peak_allocated_bytes=cp,w_cuda_peak_delta_bytes=cp-cuda_base)
        else: d.update(w_cuda_baseline_bytes=np.nan,w_cuda_peak_allocated_bytes=np.nan,w_cuda_peak_delta_bytes=np.nan)

class CostTimer(FitTimer):
    def __init__(self,rows,context,device):
        super().__init__(rows,context,device); self.fitted={}
    def measure(self,stage,method,fn,*args,**kwargs):
        # Medições de memória do ajuste completo; mantém a chamada original.
        with memory_sample(self.device) as mem:
            result=super().measure(stage,method,fn,*args,**kwargs)
        self.rows[-1].update(mem)
        self.fitted[(stage,method)]=result
        return result

def flatten_models(obj):
    if isinstance(obj,Classifier): return [obj]
    if hasattr(obj,'models'): return [m for x in obj.models for m in flatten_models(x)]
    raise TypeError(f'Objeto sem inventário de classificadores: {type(obj)}')

def inventory(timer,name):
    stages={G_METHODS[0]:['F1_joint','F2_specialists'],
            P_METHODS[0]:['O_regime_specialists','P_joint','P_context'],
            Q_METHODS[2]:['O_regime_specialists','Q_post_weighted_detector']}[name]
    items=[m for (stage,_),obj in timer.fitted.items() if stage in stages for m in flatten_models(obj)]
    return list({id(m):m for m in items}.values()),stages

def classifier_inventory(models):
    weights=[]; scaling=[]; mac=0; params=0
    for m in models:
        scaling.extend([m.scaler.mean_,m.scaler.scale_,m.classes])
        if m.model is not None:
            weights.extend(m.model.coefs_); weights.extend(m.model.intercepts_)
            mac+=sum(a.size for a in m.model.coefs_)
            params+=sum(a.size for a in m.model.coefs_+m.model.intercepts_)
    return dict(w_mlp_count=len(models),w_mlp_nonconstant_count=sum(m.model is not None for m in models),
                w_mlp_parameters=params,w_mlp_weight_bytes=sum(a.nbytes for a in weights),
                w_mlp_scaling_class_bytes=sum(a.nbytes for a in scaling),w_mlp_mac_per_unique_forward=mac)

def predictor_inventory(model):
    b=BytesIO(); torch.save(model.state_dict(),b)
    d=model.d_model; t=model.context_len; h=max(16,min(64,d)); f=model.n_features
    # MACs densas: projeções, FFN, produtos QK e AV, embedding e cabeças.
    mac=t*(f*h+h*d)+len(model.encoder)*(8*t*d*d+2*t*t*d)+d*(d//2)+(d//2)*f+4*d*f
    return dict(w_transformer_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                w_transformer_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                w_transformer_buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers()),
                w_transformer_state_dict_bytes=b.tell(),w_transformer_dense_mac_per_window=mac)

def operational_features(sc, raw, starts, ctx, empirical, qref, fref, scaler, floor, scale, include_regime=True):
    """Exatamente as colunas relative da U; não calcula blocos descartados."""
    matrices=quantile_features(sc.quantiles,sc.targets,qref)
    matrices['empirical_global']=empirical_tail_score(sc.residuals,empirical,per_feature=True)
    base=fusion_features(sc.residuals,sc.quantiles,matrices)
    q5=augment_five(base,sc.quantiles_full,sc.targets,fref)
    extra=relative_features(sc,scaler,floor); n=len(base)
    result={'relative':np.concatenate((base.reshape(n,3,6),q5[:,18:21,None],q5[:,21:].reshape(n,3,7),extra.reshape(n,3,4)),axis=2).reshape(n,54)}
    if include_regime: result['regime']=regime_features(raw,starts,ctx,scale)
    return result

def measure(fn, sync, device, repeats, warmups=3):
    for _ in range(warmups): fn()
    sync(); values=[]
    for _ in range(repeats):
        sync(); start=perf_counter(); fn(); sync(); values.append((perf_counter()-start)*1000)
    with memory_sample(device) as mem:
        fn(); sync()
    v=np.array(values)
    return dict(w_repetitions=repeats,w_warmups=warmups,w_latency_mean_ms=v.mean(),w_latency_std_ms=v.std(),
                w_latency_p50_ms=np.median(v),w_latency_p95_ms=np.quantile(v,.95),w_latency_min_ms=v.min(),**mem)

def profile(args,timer,model,ds,train,methods,empirical,qref,fref,scaler,floor,scale,meta,rows,legacy=None):
    from x_operational import score_operational, assert_equivalent
    device=timer.device; sync=timer.sync; model.eval(); ctx=model.context_len
    common={**{k:meta[k] for k in ('meter_id','lambda_reg','history_corruption_rate','window_size_total','u_predictor_condition','t_train_seed_offset')},**hardware(device)}
    pinv=predictor_inventory(model)
    ref_bytes=sum(a.nbytes for ref in (empirical,qref,fref) for a in ref.values() if isinstance(a,np.ndarray))
    ref_bytes+=sum(np.asarray(a).nbytes for a in (scaler.mean_,scaler.scale_,floor,scale))
    fits=[r for r in timer.rows if r.get('meter_id')==meta['meter_id'] and r.get('lambda_reg')==meta['lambda_reg'] and r.get('history_corruption_rate')==meta['history_corruption_rate'] and r.get('row_type')=='fit']
    pred_fit=next(r for r in fits if r['stage']=='predictor')
    for name,candidate in methods.items():
        models,stages=inventory(timer,name); inv=classifier_inventory(models)
        # P1 chama os especialistas locais duas vezes no código atual, mas armazena uma cópia.
        duplicate=classifier_inventory(flatten_models(timer.fitted[('O_regime_specialists','O2_regime_local')]))['w_mlp_mac_per_unique_forward'] if name==P_METHODS[0] else 0
        rows.append({**common,**pinv,**inv,'method':name,'stage':'inventory','w_reference_array_bytes':ref_bytes,
                     'w_mlp_mac_per_implemented_forward':inv['w_mlp_mac_per_unique_forward'],
                     'x_legacy_mlp_mac_per_implemented_forward':inv['w_mlp_mac_per_unique_forward']+duplicate+(classifier_inventory(inventory(timer,G_METHODS[0])[0])['w_mlp_mac_per_unique_forward'] if name==Q_METHODS[2] else 0),
                     'x_bundle_bytes':meta['x_bundle_bytes'],
                     'w_detector_threshold_bytes':np.asarray(candidate.threshold).nbytes+candidate.variable_thresholds.nbytes,
                     'w_total_trainable_parameters':pinv['w_transformer_parameters']+inv['w_mlp_parameters'],
                     'w_total_numeric_payload_bytes':pinv['w_transformer_parameter_bytes']+inv['w_mlp_weight_bytes']+inv['w_mlp_scaling_class_bytes']+ref_bytes+np.asarray(candidate.threshold).nbytes+candidate.variable_thresholds.nbytes,
                     'w_transformer_fit_seconds':pred_fit['elapsed_seconds'],'w_epochs':pred_fit['epochs_executed'],
                     'w_transformer_fit_seconds_per_epoch':pred_fit['elapsed_seconds']/pred_fit['epochs_executed'],
                     'w_mlp_fit_seconds_sum':sum(r['elapsed_seconds'] for r in fits if r['stage'] in stages),
                     'w_storage_scope':'numeric parameter payload + raw classifier arrays + reference arrays; excludes Python overhead and optimizer'})
    # Janelas determinísticas do teste limpo; mesma entrada para todos os métodos.
    for n in sorted({1,min(args.batch_size,len(ds))}):
        ids=np.linspace(0,len(ds)-1,n,dtype=int); starts=ds.starts[ids]
        # Cada janela tem seu próprio histórico; não varre toda a partição em cada chamada online.
        packed_raw=ds.regime_raw[starts[:,None]+np.arange(ctx+1)[None,:]].reshape(-1,3)
        packed_starts=np.arange(n)*(ctx+1)
        loader=make_loader(Subset(ds,ids.tolist()),n,False)
        x=torch.stack([ds[int(i)][0] for i in ids]).to(device)
        def forward():
            with torch.no_grad(): return model(x)
        def scoring(): return score_loader(model,loader,device,args.rank_threshold)
        def optimized_scoring(): return score_operational(model,loader,device)
        sc=scoring(); fast=optimized_scoring()
        for key in ("quantiles_full","quantiles","predictions","targets","residuals"):
            np.testing.assert_array_equal(getattr(sc,key),getattr(fast,key))
        repeats=5 if args.quick else (50 if n==1 else 20)
        def record(stage,name,fn):
            d=measure(fn,sync,device,repeats)
            rows.append({**common,'method':name,'stage':stage,'w_batch_windows':n,
                         'w_throughput_windows_per_sec':1000*n/d['w_latency_mean_ms'],**d})
        record('transformer_forward_device','shared',forward)
        record('score_loader_including_svd','shared',scoring)
        record('score_loader_without_svd','shared',optimized_scoring)
        for name,candidate in methods.items():
            def features(s): return operational_features(s,packed_raw,packed_starts,ctx,empirical,qref,fref,scaler,floor,scale,name!=G_METHODS[0])
            b=features(fast)
            if legacy is not None:
                assert_equivalent(legacy[name],candidate,b)
                record('legacy_classifier_decision',name,lambda:legacy[name].predict(b))
                record('legacy_end_to_end_prepared_windows',name,lambda:legacy[name].predict(features(scoring())))
            record('feature_extraction',name,lambda:features(sc))
            record('classifier_decision',name,lambda:candidate.predict(b))
            def end_to_end():
                e,v,a,p=candidate.predict(features(optimized_scoring())); return e,v,a,p&a[:,None]
            record('end_to_end_prepared_windows',name,end_to_end)
