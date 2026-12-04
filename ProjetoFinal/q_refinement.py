"""V6.8Q: negativos pós-ataque e calibração global penalizada.

Os rótulos pós-ataque são usados somente no treino supervisionado,
na calibração e no cálculo de métricas. Nunca são entradas da inferência.
"""
import numpy as np
from classifiers import encode
from decision_stage import Candidate
from ensemble_calibration import average_outputs
from individual_models import fit_classifier, joint_outputs, fit_individual_thresholds
from individual_features import specialist_features
from p_refinement import AugmentedSpecialists, joint_input, specialist_input, P_METHODS
from pipeline import classification_counts

Q_METHODS = ('Q1_post_weighted_detector', 'Q2_post_calibrated_detector',
             'Q3_post_weighted_calibrated_detector')
POST_WEIGHT = 2.0
POST_PENALTY = .5
CADENCE_NS = 900_000_000_000


def immediate_post_mask(event_labels, timestamps_ns, target_indices):
    """Primeiro alvo normal após ataque, sem atravessar lacunas temporais.

    Usa os índices originais, inclusive quando as janelas foram amostradas.
    """
    labels = np.asarray(event_labels)
    t = np.asarray(timestamps_ns, dtype=np.int64)
    ix = np.asarray(target_indices)
    if (labels.ndim != 1 or t.shape != labels.shape or ix.ndim != 1 or
            not np.issubdtype(ix.dtype, np.integer) or
            not np.isin(labels, (0, 1)).all() or
            np.any(ix < 0) or np.any(ix >= len(labels))):
        raise ValueError('Rótulos, tempos ou índices pós-ataque inválidos.')
    post = np.zeros(len(ix), bool)
    good = ix > 0
    a = ix[good]
    post[good] = ((labels[a] == 0) & (labels[a-1] == 1) &
                  ((t[a]-t[a-1]) == CADENCE_NS))
    return post


def validate_post(truth, post):
    y, p = np.asarray(truth), np.asarray(post)
    if (y.ndim != 1 or y.shape != p.shape or not len(y) or
            not np.isin(y,(0,1)).all() or not np.isin(p,(0,1)).all() or
            np.any(y.astype(bool) & p.astype(bool))):
        raise ValueError('Pós-ataque deve ser subconjunto dos alvos normais.')
    return y.astype(bool), p.astype(bool)


def post_weights(truth, post, factor=POST_WEIGHT):
    _, p = validate_post(truth, post)
    if not np.isfinite(factor) or factor < 1:
        raise ValueError('Peso pós-ataque inválido.')
    w = np.where(p, factor, 1.)
    return w / w.mean()


def post_fpr(scores, threshold, post):
    return float(np.mean(scores[post] > threshold)) if post.any() else float('nan')


def penalized_threshold(scores, truth, post, base_threshold, penalty=POST_PENALTY):
    """Maximiza F1 - penalty * FPR pós-ataque na mesma grade da P1.

    Se não houver negativos pós-ataque na calibração, preserva o limiar
    convencional. Empates do objetivo: maior F1, depois maior limiar.
    """
    y,p = validate_post(truth, post)
    s = np.asarray(scores, float)
    if (s.shape != y.shape or not np.isfinite(s).all() or
            not np.isfinite(base_threshold) or not np.isfinite(penalty) or penalty < 0):
        raise ValueError('Calibração pós-ataque inválida.')
    if not p.any() or penalty == 0:
        return float(base_threshold)
    grid = np.unique(np.r_[np.quantile(s,np.linspace(.50,.999,300)),base_threshold])
    def objective(t):
        a = s > t
        f1 = 2 * np.count_nonzero(y & a) / max(1, y.sum()+a.sum())
        return (float(f1-penalty*a[p].mean()),float(f1),float(t))
    return float(max(grid,key=objective))


def weighted_detector(fit, labels, post, seed, iterations, keys=('regime',)):
    """Reajusta os sete MLPs do detector P1 com os mesmos pesos por evento."""
    classes = encode(labels)
    w = post_weights(np.asarray(labels).any(1),post)
    jinput = lambda b: joint_input(b,keys) if keys else b['relative']
    sinput = lambda b,j,c: specialist_input(b,keys,j,c) if keys else specialist_features(b['relative'],j,c)
    joint = fit_classifier(jinput(fit),classes,'mlp',8,seed,iterations,sample_weight=w)
    def specialists(context):
        models = [fit_classifier(sinput(fit,j,context),labels[:,j],
                    'mlp',2,seed,iterations,sample_weight=w) for j in range(3)]
        return AugmentedSpecialists(models,keys,context)
    local, context = specialists(False), specialists(True)
    def components(b):
        jp = joint_outputs(joint.predict(jinput(b)))
        def probabilities(s):
            if keys:
                return s.predict(b)
            return np.column_stack([m.predict(sinput(b,j,s.context))[:,1] for j,m in enumerate(s.models)])
        lp,cp = probabilities(local),probabilities(context)
        return (jp,(lp.max(1),lp,None),(cp.max(1),cp,None))
    def outputs(b):
        return average_outputs(components(b))
    def predict(b):
        return outputs(b)[0]
    predict.components = components
    predict.outputs = outputs
    predict.models = [joint, local, context]
    return predict


def finish_calibration(candidate, cal, labels, post, penalty=None, base_threshold=None):
    e,v,_ = candidate.scores(cal)
    truth = np.asarray(labels).any(1)
    _,p = validate_post(truth,post)
    if penalty is not None:
        candidate.threshold = penalized_threshold(e,truth,p,base_threshold,penalty)
    a = e > candidate.threshold
    candidate.validation_f1 = classification_counts(truth,a)['f1']
    candidate.validation_fpr = float(a[~truth].mean())
    candidate.variable_thresholds,candidate.variable_validation_f1 = fit_individual_thresholds(v,labels,a)
    candidate.validation_macro_f1 = float(candidate.variable_validation_f1.mean())
    fpr = post_fpr(e,candidate.threshold,p)
    candidate.metadata.update(q_cal_post_count=int(p.sum()),q_cal_post_fpr=fpr,
        q_cal_post_penalty=0. if penalty is None else penalty,
        q_cal_post_fallback=bool(penalty is not None and not p.any()),
        q_cal_objective=(candidate.validation_f1 if not p.any() or penalty is None else
                         candidate.validation_f1-penalty*fpr))
    return candidate


def fit_q_candidates(args,timer,candidates,fit,cal,fit_labels,cal_labels,fit_post,cal_post,seed,expose_weighted=False):
    p1 = candidates[P_METHODS[0]]
    _,fp = validate_post(np.asarray(fit_labels).any(1),fit_post)
    _,cp = validate_post(np.asarray(cal_labels).any(1),cal_post)
    p1.metadata.update(q_cal_post_count=int(cp.sum()),q_cal_post_fpr=post_fpr(p1.scores(cal)[0],p1.threshold,cp),
                       q_fit_post_count=int(fp.sum()),q_post_weight=1.,q_cal_post_penalty=0.)
    weighted = timer.measure('Q_post_weighted_detector',Q_METHODS[0],weighted_detector,
                             fit,fit_labels,fp,seed,args.classifier_mlp_iterations)
    # O2 permanece como fonte individual não ponderada em todas as condições.
    # O2 pode ser obtido sem executar novamente os 7 MLPs de P1.
    o2 = candidates['O2_regime_local']
    def weighted_inference(b):
        return weighted(b),o2.scores(b)[1],None
    def new(name, inference, weight, source):
        return Candidate(name,name.split('_')[0],'multiple',inference,source_model=source,
                 metadata={**{k:v for k,v in p1.metadata.items() if k.startswith('p_')},
                           'p_local_reused_O2':weight==1.,'q_post_weight':weight,
                           'q_fit_post_count':int(fp.sum()),'q_post_definition':'first_normal_contiguous_target',
                           'q_individual_source':'O2_regime_local'})
    q1 = new(Q_METHODS[0],weighted_inference,POST_WEIGHT,'Q_weighted_regime_equal_ensemble')
    q1 = timer.measure('Q_calibration',q1.name,q1.calibrate,cal,cal_labels)
    q1 = finish_calibration(q1,cal,cal_labels,cp)
    q2 = new(Q_METHODS[1],p1.scores,1.,P_METHODS[0])
    q2 = timer.measure('Q_calibration',q2.name,finish_calibration,q2,cal,cal_labels,cp,POST_PENALTY,p1.threshold)
    q3 = new(Q_METHODS[2],weighted_inference,POST_WEIGHT,'Q_weighted_regime_equal_ensemble')
    q3 = timer.measure('Q_calibration',q3.name,finish_calibration,q3,cal,cal_labels,cp,POST_PENALTY,q1.threshold)
    result = {c.name:c for c in (q1,q2,q3)}
    return (result, weighted) if expose_weighted else result
