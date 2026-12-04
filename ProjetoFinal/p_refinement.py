"""V6.8P: ablação de atributos de regime e desvio de distribuição.

Todos os ajustes usam apenas desenvolvimento. O histórico de resíduos no
scoring é observado, causal, limitado ao bloco cronológico, sem rótulos.
"""
from dataclasses import dataclass
import numpy as np
from classifiers import encode
from decision_stage import Candidate
from ensemble_calibration import average_outputs
from individual_features import specialist_features
from individual_models import fit_classifier, fit_joint, joint_outputs
from o_refinement import REGIME_NAMES, fit_regime_specialists, O_METHODS
from n_refinement import fixed_detector_candidate

P_METHODS = ('P1_regime_detector', 'P2_robust_residual_detector', 'P3_combined_detector')
DRIFT_NAMES = ('past_residual_center_signed_log', 'past_residual_log_scale_ratio',
               'centered_residual_signed_log', 'centered_residual_abs_log')
HISTORY = 96
MIN_HISTORY = 24
CADENCE_NS = 900_000_000_000


def robust_reference(residuals):
    r = np.asarray(residuals, float)
    if r.ndim != 2 or r.shape[1] != 3 or not len(r) or not np.isfinite(r).all():
        raise ValueError('Referência residual inválida.')
    center = np.median(r, axis=0)
    mad = 1.4826 * np.median(np.abs(r-center), axis=0)
    scale = np.maximum(np.maximum(mad, .25*np.mean(np.abs(r-center), axis=0)), 1e-6)
    return center, scale


def signed_log(x):
    return np.sign(x)*np.log1p(np.abs(x))


def drift_features(residuals, timestamps_ns, reference, lag, history=HISTORY, min_history=MIN_HISTORY):
    """Mediana/MAD em até 96 resíduos passados, terminando em t-lag.

    Reinicia após lacunas e em cada partição. Se menos de 24 resíduos
    elegíveis, usa referência limpa congelada. O alvo atual entra apenas
    no resíduo corrigido; nunca na estimação do centro/escala.
    Retorna atributos (n,3,4) e máscara de fallback (n,).
    """
    r = np.asarray(residuals, float)
    t = np.asarray(timestamps_ns, dtype=np.int64)
    ref_c, ref_s = (np.asarray(x, float) for x in reference)
    if (r.ndim != 2 or r.shape[1] != 3 or t.shape != (len(r),) or
            not len(r) or not np.isfinite(r).all() or np.any(np.diff(t)<=0) or
            ref_c.shape != (3,) or ref_s.shape != (3,) or
            not np.isfinite(ref_c).all() or not np.isfinite(ref_s).all() or
            np.any(ref_s<=0) or not 1<=min_history<=history or lag<1):
        raise ValueError('Histórico residual inválido.')
    center = np.broadcast_to(ref_c, r.shape).copy()
    scale = np.broadcast_to(ref_s, r.shape).copy()
    fallback = np.ones(len(r), bool)
    boundaries = np.r_[0, np.flatnonzero(np.diff(t)!=CADENCE_NS)+1, len(r)]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        # Índice mais recente elegível: i-lag, inclusive.
        first = lo+lag+min_history-1
        full = lo+lag+history-1
        for i in range(first, min(full,hi)):
            past = r[lo:i-lag+1]
            c = np.median(past,axis=0)
            center[i] = c
            scale[i] = np.maximum(1.4826*np.median(np.abs(past-c),axis=0), .25*ref_s)
            fallback[i] = False
        # Processamento vetorizado em blocos, para limitar uso de memória.
        if full < hi:
            windows = np.lib.stride_tricks.sliding_window_view(r[lo:hi-lag],history,axis=0)
            for a in range(0,len(windows),1024):
                w = windows[a:a+1024]
                c = np.median(w,axis=2)
                mad = 1.4826*np.median(np.abs(w-c[:,:,None]),axis=2)
                ix = slice(full+a,full+a+len(w))
                center[ix] = c
                scale[ix] = np.maximum(mad,.25*ref_s)
                fallback[ix] = False
    z = signed_log((r-center)/scale)
    result = np.stack((signed_log((center-ref_c)/ref_s), np.log(scale/ref_s), z, np.abs(z)),axis=2)
    if not np.isfinite(result).all():
        raise ValueError('Atributos de deslocamento não finitos.')
    return result, fallback


def extra_blocks(blocks, keys):
    n = len(blocks['relative'])
    arrays = [np.asarray(blocks[k],float) for k in keys]
    if any(a.shape != (n,3,len(REGIME_NAMES if k=='regime' else DRIFT_NAMES)) or
           not np.isfinite(a).all() for k,a in zip(keys,arrays)):
        raise ValueError('Atributos adicionais inválidos.')
    return np.concatenate(arrays,axis=2)


def joint_input(blocks, keys):
    x = blocks['relative']
    return np.column_stack((x,extra_blocks(blocks,keys).reshape(len(x),-1)))


def specialist_input(blocks, keys, channel, context):
    own = specialist_features(blocks['relative'],channel,context)
    ext = extra_blocks(blocks,keys)
    # Contextual: os atributos adicionais próprios e dos outros dois canais.
    # Ordem fixa: próprio, outros em ordem de índice.
    order = [channel]+[j for j in range(3) if j!=channel] if context else [channel]
    return np.column_stack((own,ext[:,order,:].reshape(len(own),-1)))


@dataclass
class AugmentedSpecialists:
    models: list
    keys: tuple
    context: bool
    def predict(self, blocks):
        return np.column_stack([m.predict(specialist_input(blocks,self.keys,j,self.context))[:,1]
                                for j,m in enumerate(self.models)])


def fit_augmented_specialists(blocks, labels, keys, context, seed, iterations):
    encode(labels)
    return AugmentedSpecialists([fit_classifier(specialist_input(blocks,keys,j,context),labels[:,j],
                                                'mlp',2,seed,iterations) for j in range(3)],keys,context)


def fit_p_candidates(args,timer,candidates,fit,cal,fit_labels,cal_labels,seed,only_regime=False):
    """Todos P usam O2 para identificação; somente detector e gate variam."""
    g1,local = candidates['G1_equal_ensemble'],candidates['F2_mlp_local']
    n1 = timer.measure('N_calibration','N1_g1_local',fixed_detector_candidate,
                       'N1_g1_local',g1,lambda b:local.scores(b)[1],cal,cal_labels,local.name)
    regime = timer.measure('O_regime_specialists',O_METHODS[1],fit_regime_specialists,
                           fit,fit_labels,seed,args.classifier_mlp_iterations)
    o2 = timer.measure('O_calibration',O_METHODS[1],fixed_detector_candidate,
                       O_METHODS[1],g1,regime.predict,cal,cal_labels,'O_regime_local',
                       {'o_regime_attributes':','.join(REGIME_NAMES),'o_local_dim':25,
                        'o_near_fraction_attack_scale':.01,'o_regime_source':'observed_history_only'})
    result = {c.name:c for c in (n1,o2)}
    for name,keys in zip(P_METHODS[:1] if only_regime else P_METHODS,(('regime',),('drift',),('regime','drift'))):
        joint = timer.measure('P_joint',name,fit_joint,joint_input(fit,keys),fit_labels,
                              'mlp',seed,args.classifier_mlp_iterations)
        loc = regime if keys==('regime',) else timer.measure('P_local',name,fit_augmented_specialists,
              fit,fit_labels,keys,False,seed,args.classifier_mlp_iterations)
        ctx = timer.measure('P_context',name,fit_augmented_specialists,fit,fit_labels,keys,True,
                            seed,args.classifier_mlp_iterations)
        def inference(b,j=joint,l=loc,c=ctx,k=keys):
            jp = joint_outputs(j.predict(joint_input(b,k)))
            lp,cp = l.predict(b),c.predict(b)
            event = average_outputs((jp,(lp.max(1),lp,None),(cp.max(1),cp,None)))[0]
            return event,regime.predict(b),None
        d = extra_blocks(fit,keys).shape[2]
        candidate = Candidate(name,name.split('_')[0],'multiple',inference,
                  source_model='P_augmented_equal_ensemble',metadata={
                    'p_detector_blocks':','.join(keys),'p_joint_dim':54+3*d,
                    'p_local_dim':18+d,'p_context_dim':36+3*d,
                    'p_individual_source':O_METHODS[1],'p_fusion':'equal',
                    'p_local_reused_O2':keys==('regime',)})
        result[name] = timer.measure('P_calibration',name,candidate.calibrate,cal,cal_labels)
    return result
