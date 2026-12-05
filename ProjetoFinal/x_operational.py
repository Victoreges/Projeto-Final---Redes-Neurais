"""V6.8X: políticas serializáveis, scoring sem SVD e inferência offline causal."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import copy
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from alora_core import ALoRaFiveQuantilePredictor
from individual_models import joint_outputs
from ensemble_calibration import average_outputs, G_METHODS
from p_refinement import joint_input, P_METHODS
from q_refinement import Q_METHODS
from o_refinement import O_METHODS
from pipeline import FEATURES, REQUIRED_COLUMNS, PredictiveMeterDataset, make_loader, _read_csv_auto
from w_cost import operational_features

@torch.no_grad()
def score_operational(model, loader, device):
    """Somente quantis e resíduos; não calcula SVD nem usa rótulos."""
    model.eval()
    qs, ys, rs = [], [], []
    for batch in loader:
        q, _ = model(batch[0].to(device))
        y = batch[1].to(device)
        qs.append(q.cpu().numpy()); ys.append(y.cpu().numpy())
        rs.append((y-q[...,2]).cpu().numpy())
    if not qs:
        raise ValueError('Não há janelas contíguas suficientes.')
    q, y, r = map(np.concatenate, (qs,ys,rs))
    return SimpleNamespace(quantiles_full=q,quantiles=q[..., [0,2,4]],predictions=q[...,2],targets=y,residuals=r)

@dataclass
class OperationalPolicy:
    """Mesma aritmética do ensemble; reuso dos especialistas sem chamadas ocultas."""
    name: str
    joint: object
    local: object
    context: object
    individual: object = None
    def __call__(self,b):
        if self.name == G_METHODS[0]:
            x=b['relative']; jp=joint_outputs(self.joint.predict(x))
            lp,cp=self.local.predict(x),self.context.predict(x)
        else:
            jp=joint_outputs(self.joint.predict(joint_input(b,('regime',))))
            lp,cp=self.local.predict(b),self.context.predict(b)
        event, variables, _=average_outputs((jp,(lp.max(1),lp,None),(cp.max(1),cp,None)))
        if self.name == P_METHODS[0]: variables=lp
        elif self.name == Q_METHODS[2]: variables=self.individual.predict(b)
        return event,variables,None


def assert_equivalent(old,new,blocks):
    for a,b in zip(old.predict(blocks),new.predict(blocks)):
        np.testing.assert_array_equal(a,b)


def optimize_candidates(timer,methods,cal,weighted):
    f=timer.fitted
    regime=f['O_regime_specialists',O_METHODS[1]]
    policies={G_METHODS[0]:OperationalPolicy(G_METHODS[0],f['F1_joint','mlp'],f['F2_specialists','F2_mlp_local'],f['F2_specialists','F2_mlp_context']),
              P_METHODS[0]:OperationalPolicy(P_METHODS[0],f['P_joint',P_METHODS[0]],regime,f['P_context',P_METHODS[0]]),
              Q_METHODS[2]:OperationalPolicy(Q_METHODS[2],*weighted.models,regime)}
    result={}
    for name,old in methods.items():
        new=copy.copy(old); new.inference=policies[name]; new.mode='multiple'
        assert_equivalent(old,new,cal)
        result[name]=new
    return result


def save_bundle(path,model,methods,scaler,empirical,qref,fref,floor,scale,args,meta):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(schema='alora_fdi_v68x_1',meter_id=meta['meter_id'],sklearn_version=sklearn.__version__,
                 model_args=(model.context_len,model.n_features,args.d_model,args.n_heads,args.e_layers,args.dropout),
                 state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                 provenance={k:meta[k] for k in ('split_sha256','train_seed','lambda_reg','history_corruption_rate','initial_weights_sha256','s_cohort_sha256') if k in meta},
                 methods={k:v for k,v in methods.items() if k in (P_METHODS[0],Q_METHODS[2])},
                 scaler=scaler,empirical=empirical,qref=qref,fref=fref,floor=floor,scale=scale)
    tmp=path.with_suffix('.tmp'); joblib.dump(payload,tmp,compress=0); tmp.replace(path)
    return path.stat().st_size


def load_bundle(path,device,trust=False):
    if not trust: raise ValueError('Carregue apenas arquivos próprios/confiáveis: use --trust_model_file.')
    b=joblib.load(path)
    if b['schema']!='alora_fdi_v68x_1' or b['sklearn_version']!=sklearn.__version__:
        raise ValueError('Formato ou versão scikit-learn incompatível.')
    model=ALoRaFiveQuantilePredictor(*b['model_args']).to(device)
    model.load_state_dict(b['state'],strict=True); model.eval()
    return model,b


def infer_csv(args):
    if not args.model_file or not args.input_csv: raise ValueError('--model_file e --input_csv são obrigatórios.')
    device=torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    model,b=load_bundle(args.model_file,device,args.trust_model_file)
    if Path(args.input_csv).stem != b['meter_id']:
        raise ValueError('O nome do CSV deve ser o ID do medidor do modelo.')
    df=_read_csv_auto(Path(args.input_csv))
    df=df[REQUIRED_COLUMNS].copy(); df['timestamp_utc']=pd.to_datetime(df['timestamp_utc'],utc=True,errors='raise')
    for c in FEATURES: df[c]=pd.to_numeric(df[c],errors='raise')
    df=df.sort_values('timestamp_utc')
    raw=df[FEATURES].to_numpy(float); ts=pd.DatetimeIndex(df.timestamp_utc)
    if ts.has_duplicates or ts.hasnans or not np.isfinite(raw).all(): raise ValueError('Medições inválidas ou duplicadas.')
    ds=PredictiveMeterDataset(b['scaler'].transform(raw),ts,model.context_len+1)
    sc=score_operational(model,make_loader(ds,args.batch_size,False),device)
    blocks=operational_features(sc,raw,ds.starts,model.context_len,b['empirical'],b['qref'],b['fref'],b['scaler'],b['floor'],b['scale'])
    name=Q_METHODS[2] if args.inference_method=='Q3' else P_METHODS[0]
    e,v,a,p=b['methods'][name].predict(blocks)
    out=pd.DataFrame(dict(timestamp_utc=ts[ds.starts+model.context_len],meter_id=b['meter_id'],method=name,event_score=e,event_alarm=a))
    for j,c in enumerate(FEATURES): out[c+'_score']=v[:,j]; out[c+'_attack']=p[:,j]&a
    path=Path(args.output_dir); path.mkdir(parents=True,exist_ok=True)
    dest=path/'inference.csv'
    if dest.exists(): raise FileExistsError(dest)
    out.to_csv(dest,index=False); print(f'Inferência: {dest} | {len(out)} janelas',flush=True)
