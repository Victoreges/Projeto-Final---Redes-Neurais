"""Classificadores de segundo estágio e localização condicional da V6.8D."""
from dataclasses import dataclass
import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

METHODS = ('supervised_logistic_full', 'supervised_mlp_full',
           'supervised_logistic_traditional', 'supervised_mlp_traditional')
ATTRIBUTES = ('absolute_residual', 'interval_width', 'normalized_residual',
              'interval_violation', 'empirical_global', 'quantile_empirical')
TRADITIONAL_COLUMNS = np.array([6*j+i for j in range(3) for i in (0,4)])


def chronological_blocks(n):
    """Use the same final test boundary as V6.7U's floor(70%)+floor(15%)."""
    edges = (0, int(.60*n), int(.70*n), int(.80*n), int(.70*n)+int(.15*n), n)
    if min(np.diff(edges)) < 50:
        raise ValueError('Série curta demais para a divisão 60/10/10/5/15.')
    return tuple(slice(a,b) for a,b in zip(edges[:-1],edges[1:]))


def fusion_features(residuals, quantiles, matrices):
    """Feature order: six attributes for each of the three electrical channels."""
    r,q=np.asarray(residuals,float),np.asarray(quantiles,float)
    if r.ndim!=2 or r.shape[1]!=3 or q.shape!=(*r.shape,3):
        raise ValueError('Expected residuals N×3 and quantiles N×3×3.')
    parts=[np.abs(r),q[...,2]-q[...,0],matrices['quantile_normalized'],
           matrices['quantile_violation'],matrices['empirical_global'],matrices['quantile_empirical']]
    if any(np.shape(p)!=r.shape for p in parts):
        raise ValueError('Incompatible feature matrices.')
    x=np.stack(parts,axis=-1).reshape(len(r),18)
    if not np.isfinite(x).all() or (x<0).any():
        raise ValueError('Invalid fusion features.')
    return x


@dataclass
class FusionModel:
    columns: np.ndarray
    scaler: StandardScaler
    models: object
    mlp: bool
    convergence_warning: bool
    iterations: int

    def predict(self, features):
        z=self.scaler.transform(np.asarray(features,float)[:,self.columns])
        if self.mlp:
            p=self.models.predict_proba(z)
        else:
            p=np.column_stack([m.predict_proba(z)[:,1] if hasattr(m,'predict_proba')
                               else np.full(len(z),m) for m in self.models])
        p=np.asarray(p,dtype=np.float64)
        if p.shape!=(len(z),3) or not np.isfinite(p).all():
            raise RuntimeError('Invalid classifier output.')
        return p


def fit_fusion(features, labels, name, seed, mlp_iterations=100, full_feature_count=18,
               sample_weight=None, columns_override=None):
    if name not in METHODS:
        raise ValueError(name)
    x,y=np.asarray(features,float),np.asarray(labels,int)
    if x.shape!=(len(y),full_feature_count) or y.ndim!=2 or y.shape[1]!=3 or not np.isin(y,[0,1]).all():
        raise ValueError('Incompatible fusion training data.')
    if not len(y) or not y.any() or y.all(axis=1).all():
        raise ValueError('Classifier training needs positive and negative examples.')
    columns=TRADITIONAL_COLUMNS if name.endswith('_traditional') else np.arange(full_feature_count)
    if columns_override is not None:
        columns = np.asarray(columns_override, dtype=int)
        if columns.ndim != 1 or not len(columns) or len(np.unique(columns)) != len(columns) or np.any((columns < 0) | (columns >= full_feature_count)):
            raise ValueError("Colunas de entrada inválidas.")
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=float)
        if sample_weight.shape != (len(y),) or not np.isfinite(sample_weight).all() or np.any(sample_weight <= 0):
            raise ValueError("Pesos de amostras inválidos.")
    scaler=StandardScaler().fit(x[:,columns]); z=scaler.transform(x[:,columns])
    is_mlp='_mlp_' in name
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning)
        if is_mlp:
            model=MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',solver='adam',
                alpha=1e-4,batch_size=min(256,len(z)),learning_rate_init=1e-3,
                max_iter=mlp_iterations,early_stopping=False,shuffle=True,random_state=seed)
            if sample_weight is None:
                model.fit(z,y)
            else:
                model.fit(z,y,sample_weight=sample_weight)
            iterations=int(model.n_iter_)
        else:
            model=[]; iterations=0
            for j in range(3):
                if len(np.unique(y[:,j]))<2:
                    # Smoothed constant for a channel absent in a reduced run.
                    model.append(float((y[:,j].sum()+1)/(len(y)+2)))
                else:
                    m=LogisticRegression(C=1.,max_iter=500,solver='lbfgs',random_state=seed)
                    if sample_weight is None:
                        m.fit(z,y[:,j])
                    else:
                        m.fit(z,y[:,j],sample_weight=sample_weight)
                    model.append(m); iterations=max(iterations,int(m.n_iter_.max()))
        convergence=any(issubclass(w.category,ConvergenceWarning) for w in captured)
    return FusionModel(columns.copy(),scaler,model,is_mlp,convergence,iterations)


def shared_thresholds(threshold):
    """Legacy loc evaluator uses >=; event evaluator uses >. Make them equivalent."""
    return np.full(3,np.nextafter(float(threshold),np.inf),dtype=np.float64)


def fpr_budget_threshold(scores, labels, budget):
    """Strict > threshold with at most floor(budget*n) calibration false alarms."""
    scores=np.asarray(scores,float); labels=np.asarray(labels,bool)
    normal=np.sort(scores[~labels]); n=len(normal)
    if n==0 or not 0<=budget<1 or not np.isfinite(scores).all():
        raise ValueError('Invalid FPR calibration inputs.')
    return float(normal[n-1-int(np.floor(budget*n))])


# Localização condicional label-powerset
# Localização label-powerset com rejeição opcional, sem rótulos na inferência.
from dataclasses import dataclass
import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

BITS = np.array([1, 2, 4], dtype=int)
MASKS = (np.arange(8)[:, None] & BITS) != 0
SET_MODELS = ('x_multinomial_logistic', 'x_multiclass_mlp')
SET_METHODS = tuple(n + suffix for n in SET_MODELS for suffix in ('_argmax', '_reject'))


def encode(labels):
    y = np.asarray(labels)
    if y.ndim != 2 or y.shape[1] != 3 or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected binary N×3 labels.')
    return y.astype(int) @ BITS


@dataclass
class SetModel:
    scaler: StandardScaler
    model: object
    classes: np.ndarray
    counts: np.ndarray
    convergence_warning: bool
    iterations: int

    def predict(self, features):
        z = self.scaler.transform(np.asarray(features, float))
        p = np.zeros((len(z), 7), dtype=float)
        if self.model is None:
            p[:, self.classes[0]-1] = 1.
        else:
            p[:, self.classes-1] = self.model.predict_proba(z)
        if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
            raise RuntimeError('Invalid conditional class scores.')
        return p


def fit_set_model(features, labels, kind, seed, iterations=100, full_feature_count=18):
    x = np.asarray(features, float); y = encode(labels)
    if x.shape != (len(y), full_feature_count) or not np.isfinite(x).all() or not (y > 0).any():
        raise ValueError('Invalid training data for conditional localization.')
    x, y = x[y > 0], y[y > 0]
    scaler = StandardScaler().fit(x); z = scaler.transform(x)
    classes = np.unique(y); counts = np.bincount(y, minlength=8)[1:]
    if len(classes) == 1:
        return SetModel(scaler, None, classes, counts, False, 0)
    if kind == 'logistic':
        model = LogisticRegression(C=1., solver='lbfgs', max_iter=500, random_state=seed)
    elif kind == 'mlp':
        model = MLPClassifier(hidden_layer_sizes=(32,16), activation='relu', solver='adam',
            alpha=1e-4, batch_size=min(256,len(z)), learning_rate_init=1e-3,
            max_iter=iterations, early_stopping=False, shuffle=True, random_state=seed)
    else:
        raise ValueError(kind)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(z,y)
    return SetModel(scaler, model, np.asarray(model.classes_,int), counts,
                    any(issubclass(w.category,ConvergenceWarning) for w in caught),
                    int(np.max(model.n_iter_)))


def decode(scores, threshold=0.):
    p = np.asarray(scores,float)
    if p.ndim != 2 or p.shape[1] != 7 or not np.isfinite(p).all():
        raise ValueError('Expected N×7 finite scores.')
    c = p.argmax(axis=1)+1
    conf = p.max(axis=1)
    # Tie uses fixed class ID order. No cardinality/label oracle.
    return np.where(conf >= threshold,c,0), conf


def marginals(scores):
    """Conditional marginal scores for ranking/AUC, not operational decisions."""
    return np.asarray(scores,float) @ MASKS[1:].astype(float)


def calibration_stats(c, truth, gate, penalty=.25):
    """k=1/2 macro exact incl. missed attacks; wrong assignments penalized.
    If reduced calibration lacks k=1/2, use available k=3. False normal
    assignments penalized relative to all normal targets.
    """
    y = encode(truth); a = np.asarray(gate,bool); c = np.asarray(c,int)
    out = np.where(a,c,0); k = MASKS[y].sum(axis=1)
    groups = [i for i in (1,2) if (k==i).any()] or [i for i in (3,) if (k==i).any()]
    if not groups: raise ValueError('Calibration needs attacks.')
    exact = [np.mean(out[k==i]==y[k==i]) for i in groups]
    wrong = [np.mean((out[k==i]>0)&(out[k==i]!=y[k==i])) for i in groups]
    nfalse = a & (y==0)
    false_assignment = float(np.mean(out[y==0]>0)) if (y==0).any() else 0.
    ex, wr = float(np.mean(exact)),float(np.mean(wrong))
    return dict(exact_selective=ex, wrong_selective=wr, false_alarm_assignment=false_assignment,
        utility=ex-penalty*(wr+false_assignment), groups=groups,
        exact_k1=float(np.mean(out[k==1]==y[k==1])) if (k==1).any() else np.nan,
        exact_k2=float(np.mean(out[k==2]==y[k==2])) if (k==2).any() else np.nan,
        exact_k3=float(np.mean(out[k==3]==y[k==3])) if (k==3).any() else np.nan)


def fit_rejection(scores, truth, gate, penalty=.25):
    """Exact tied-score sweep, O(n log n), only dedicated calibration labels."""
    c,conf=decode(scores); y=encode(truth); a=np.asarray(gate,bool)
    k=MASKS[y].sum(axis=1)
    groups=[i for i in (1,2) if (k==i).any()] or [i for i in (3,) if (k==i).any()]
    if not groups: raise ValueError('Calibration needs attacks.')
    weights=np.zeros(len(y))
    for i in groups: weights[k==i]=1/(len(groups)*np.sum(k==i))
    normal=a & (y==0)
    correct=weights*(c==y); wrong=weights*(c!=y)
    false=normal.astype(float)/max(1,(y==0).sum())
    ids=np.flatnonzero(a); ids=ids[np.argsort(-conf[ids],kind='stable')]
    threshold=np.inf; best=(0.,0.,0.,0.)
    if len(ids):
        ends=np.flatnonzero(np.r_[conf[ids][1:]!=conf[ids][:-1],True])
        ex=np.cumsum(correct[ids])[ends]; wr=np.cumsum(wrong[ids])[ends]; fa=np.cumsum(false[ids])[ends]
        for e,w,f,i in zip(ex,wr,fa,ends):
            key=tuple(round(float(v),12) for v in (e-penalty*(w+f),e,-f,-w))
            if key>best:
                best=key; threshold=float(conf[ids[i]])
    c,_=decode(scores,threshold)
    return threshold,calibration_stats(c,truth,gate,penalty)


# Balanceamento de classes no bloco de ajuste
# Balanceamento somente no bloco de treinamento supervisionado.
from dataclasses import dataclass
import hashlib
import inspect
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning


BALANCED_SPECS = tuple((f'y_{model}_{balance}', kind, balance)
    for model, kind in [('multinomial_logistic','logistic'),('multiclass_mlp','mlp')]
    for balance in ('weighted','oversampled'))
Y_METHODS = tuple(name+suffix for name,_,_ in BALANCED_SPECS for suffix in ('_argmax','_reject'))


def balance_plan(y, policy, seed):
    """Indices into attacked training rows, optional normalized sample weights.
    Uniform mass over observed classes; oversampling retains every original row.
    No synthetic new features and no samples from absent classes.
    """
    y=np.asarray(y)
    if y.ndim!=1 or not len(y) or not np.isin(y,np.arange(1,8)).all():
        raise ValueError('Expected nonempty conditional labels 1..7.')
    y=y.astype(int)
    counts=np.bincount(y,minlength=8)[1:]
    seen=np.flatnonzero(counts)+1
    ids=np.arange(len(y)); weights=None
    if policy=='weighted':
        weights=len(y)/(len(seen)*counts[y-1].astype(float))
    elif policy=='oversampled':
        rng=np.random.default_rng(seed)
        parts=[ids]
        for c in seen:
            extra=int(counts.max()-counts[c-1])
            if extra: parts.append(rng.choice(ids[y==c],size=extra,replace=True))
        ids=np.concatenate(parts); ids=rng.permutation(ids)
    else:
        raise ValueError(policy)
    fit_counts=np.bincount(y[ids],minlength=8)[1:]
    mass=np.bincount(y[ids],weights=weights,minlength=8)[1:]
    return ids,weights,counts,fit_counts,mass


def require_weight_support():
    if 'sample_weight' not in inspect.signature(MLPClassifier.fit).parameters:
        raise RuntimeError('V6.7Y requer scikit-learn >= 1.7 para MLPClassifier.fit(sample_weight=...). '
                           'Atualize: python -m pip install "scikit-learn>=1.7"')


@dataclass
class BalancedSetModel(SetModel):
    balance_policy: str
    fit_counts: np.ndarray
    effective_mass: np.ndarray
    fit_indices_sha256: str
    sample_weights_sha256: str


def fit_balanced_set_model(features, labels, kind, policy, seed, iterations=100, full_feature_count=18):
    x=np.asarray(features,float); y=encode(labels)
    if x.shape!=(len(y),full_feature_count) or not np.isfinite(x).all() or not (y>0).any():
        raise ValueError('Invalid training data for conditional localization.')
    if kind not in ('logistic','mlp'): raise ValueError(kind)
    if kind=='mlp' and policy=='weighted': require_weight_support()
    x,y=x[y>0],y[y>0]
    # Same unweighted scaler as X. Only training objective/sampling is changed.
    scaler=StandardScaler().fit(x); z=scaler.transform(x)
    ids,weights,counts,fit_counts,mass=balance_plan(y,policy,seed)
    classes=np.unique(y); model=None; warning=False; n_iter=0
    if len(classes)>1:
        if kind=='logistic':
            model=LogisticRegression(C=1.,solver='lbfgs',max_iter=500,random_state=seed)
        else:
            model=MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',solver='adam',
                alpha=1e-4,batch_size=min(256,len(z)),learning_rate_init=1e-3,
                max_iter=iterations,early_stopping=False,shuffle=True,random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            if weights is None: model.fit(z[ids],y[ids])
            else: model.fit(z[ids],y[ids],sample_weight=weights)
        classes=np.asarray(model.classes_,int)
        warning=any(issubclass(w.category,ConvergenceWarning) for w in caught)
        n_iter=int(np.max(model.n_iter_))
    digest=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    return BalancedSetModel(scaler,model,classes,counts,warning,n_iter,policy,fit_counts,mass,
        digest(ids.astype('<i8')),digest((weights if weights is not None else np.ones(len(ids))).astype('<f8')))



def selection_key(stats, compromise=False):
    e, e3 = stats['exact_selective'], stats['exact_k3']
    h = e if not np.isfinite(e3) else (2*e*e3/(e+e3) if e+e3 else 0.)
    return ((round(h,12),round(e,12)) if compromise else (round(e,12),))+(round(stats['utility'],12),-stats['false_alarm_assignment'])
