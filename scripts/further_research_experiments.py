# ============================================================================
# PHASE 5 — SINGLE-CELL RESEARCH EXPERIMENTS
# Continuous Intracortical Kinematic Neural Decoder | DANDI 000404
#
# SELF-CONTAINED: all imports/configuration/discovery/training/metrics/export
# live in this cell. Add the Phase-2 output dataset as a Kaggle input and run.
# If available, also add the completed Phase-3/4 output as an input so its 117
# completed experiments can be audited and summarized without being rerun.
#
# This notebook does NOT rerun the old 117-model benchmark. It trains the
# prespecified TCN-V1 ablations: contexts {16,32,64} bins and channel fractions
# {50%,25%} across every session, with three reproducible channel-subset draws.
# At 50 Hz, 16/32/64 bins represent 0.32/0.64/1.28 s of causal history.
# ============================================================================

import os, sys, gc, json, math, time, random, shutil, platform, warnings, traceback
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception as e:
    raise RuntimeError('PyTorch is required. Use a Kaggle notebook image with PyTorch installed.') from e

# ---------------------------- CONFIGURATION -------------------------------
SEED = 42
TARGET_RATE_HZ = 50
BIN_SECONDS = 1.0 / TARGET_RATE_HZ
EXPECTED_SESSIONS = 13
EXPECTED_MAIN_EXPERIMENTS = 117   # existing Phase 3/4 benchmark; audit only
CONTEXT_BINS = [16, 32, 64]
CHANNEL_FRACTIONS = [0.50, 0.25]
CHANNEL_SUBSET_SEEDS = [42, 43, 44]  # subset variability; train seed remains fixed
TRAIN_SEED = 42
MAX_EPOCHS = 15
PATIENCE = 3
MIN_DELTA = 1e-7
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
DROPOUT = 0.10
TCN_SIZES = (32, 64, 64, 64)
KERNEL_SIZE = 3
NUM_WORKERS = 0
SAVE_PREDICTIONS = True
RUN_TRAINED_ABLATIONS = True
RUN_BASELINE_DIAGNOSTICS = True
BOOTSTRAP_REPS = 10000
DEADLINE_MS = 20.0   # research protocol reference only; Kaggle timings are not deployment claims
OUTPUT_ROOT = Path('/kaggle/working/phase5_research_experiments')
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
(OUTPUT_ROOT / 'runs').mkdir(exist_ok=True)
(OUTPUT_ROOT / 'predictions').mkdir(exist_ok=True)
(OUTPUT_ROOT / 'figures').mkdir(exist_ok=True)
(OUTPUT_ROOT / 'tables').mkdir(exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN_MEMORY = DEVICE.type == 'cuda'

# Candidate roots reflect the Phase-2 Kaggle output paths used in prior project notebooks.
PHASE2_CANDIDATES = [
    Path('/kaggle/input/notebooks/keerthikumarkj/project-1-phase-2-dandi-000404-data-pipeline/neural_decoder/artifacts'),
    Path('/kaggle/input/notebooks/keerthikumarkj/project-1-phase-2-dandi-000404-data-pipeline/neural_decoder'),
    Path('/kaggle/input/project-1-phase-2-dandi-000404-data-pipeline/neural_decoder/artifacts'),
    Path('/kaggle/input/project-1-phase-2-dandi-000404-data-pipeline/neural_decoder'),
    Path('/kaggle/input/neural-decoder-phase2/neural_decoder/artifacts'),
    Path('/kaggle/input/neural-decoder-phase2/artifacts'),
    Path('/kaggle/input/neural-decoder/artifacts'),
    Path('/kaggle/working/neural_decoder/artifacts'),
    Path('/kaggle/working/neural_decoder'),
]
REQUIRED_FILES = [
    'X_train.npy','X_val.npy','X_test.npy','Y_train.npy','Y_val.npy','Y_test.npy',
    'neural_mu.npy','neural_sigma.npy','velocity_mu.npy','velocity_sigma.npy',
    'metadata_train.csv','metadata_val.csv','metadata_test.csv'
]
PROTOCOL = 'phase5_tcn_ablation_v1_context_channel_subject_session_holdout'


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    # Do not force deterministic CUDA algorithms; avoid unsupported ops on some Kaggle builds.
    torch.backends.cudnn.benchmark = False


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    def _clean(x):
        if isinstance(x, dict): return {str(k): _clean(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)): return [_clean(v) for v in x]
        if isinstance(x, np.ndarray): return _clean(x.tolist())
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.bool_,)): return bool(x)
        if isinstance(x, (np.floating, float)):
            z=float(x); return z if math.isfinite(z) else None
        if isinstance(x, Path): return str(x)
        return x
    Path(path).write_text(json.dumps(_clean(obj), indent=2, default=str, allow_nan=False))


def has_artifacts(d):
    d = Path(d)
    return d.is_dir() and all((d / n).is_file() for n in REQUIRED_FILES)


def discover_phase2_root():
    # Fast path through known mount locations.
    for c in PHASE2_CANDIDATES:
        if has_artifacts(c): return c
        if c.exists():
            try:
                for x in c.rglob('X_train.npy'):
                    if has_artifacts(x.parent): return x.parent.parent if x.parent.name == 'artifacts' else x.parent
            except Exception: pass
    # Fallback only after known locations fail.
    for base in [Path('/kaggle/input'), Path('/kaggle/working')]:
        if not base.exists(): continue
        for x in base.rglob('X_train.npy'):
            if has_artifacts(x.parent):
                p = x.parent
                # Return ARTIFACT_ROOT itself, not a session directory.
                if p.parent.name == 'artifacts': return p.parent
                # Typical hierarchy: <neural_decoder>/artifacts/<subject>/<session>
                ancestors = [p, *p.parents]
                for a in ancestors:
                    if a.name == 'artifacts': return a
                return p.parent
    raise FileNotFoundError(
        'Phase-2 artifacts not found. In Kaggle, add the completed Phase-2 DANDI 000404 output as an input. '
        'Each session directory must contain ' + ', '.join(REQUIRED_FILES)
    )


def discover_sessions(artifact_root):
    found=[]
    for x in Path(artifact_root).rglob('X_train.npy'):
        d=x.parent
        if not has_artifacts(d): continue
        try: rel=d.relative_to(artifact_root).parts
        except Exception: rel=d.parts[-2:]
        subject=rel[-2] if len(rel)>=2 else 'unknown_subject'
        session=rel[-1] if len(rel)>=1 else d.name
        found.append({'subject':str(subject), 'session':str(session), 'path':d})
    # Deduplicate paths and sort deterministically.
    uniq={str(r['path']):r for r in found}
    return sorted(uniq.values(), key=lambda r:(r['subject'],r['session']))


def trial_col(df):
    prefs=['trial_id','trial','trial_idx','trial_index','trial_number']
    lower={c.lower():c for c in df.columns}
    for p in prefs:
        if p in lower: return lower[p]
    cols=[c for c in df.columns if 'trial' in c.lower()]
    return cols[0] if cols else None


def time_col(df):
    prefs=['bin_index','sample_index','time_bin','time_s','timestamp','time','window_end','t']
    lower={c.lower():c for c in df.columns}
    for p in prefs:
        if p in lower: return lower[p]
    # Conservative name-based fallback.
    for c in df.columns:
        cl=c.lower()
        if ('time' in cl or 'timestamp' in cl or 'bin' in cl or 'sample' in cl) and 'trial' not in cl:
            return c
    return None


def finite_array(a, name):
    if not np.isfinite(np.asarray(a)).all(): raise ValueError(f'{name} contains non-finite values')


# ------------------------------ METRICS -------------------------------------
def finite_mean(values):
    a=np.asarray(list(values) if not isinstance(values,np.ndarray) else values,dtype=float).reshape(-1)
    a=a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else np.nan


def corr_safe(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    if len(a)<2 or np.std(a)<1e-12 or np.std(b)<1e-12: return np.nan
    return float(np.corrcoef(a,b)[0,1])


def physical_metrics(y_true, y_pred):
    y=np.asarray(y_true,dtype=np.float64); p=np.asarray(y_pred,dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2: raise ValueError(f'Expected matching [N,2] arrays, got {y.shape}, {p.shape}')
    finite_array(y,'Y_true'); finite_array(p,'Y_pred')
    e=p-y; out={'n_test':int(len(y)), 'mse_all':float(np.mean(e**2)), 'mae_all':float(np.mean(np.abs(e))), 'rmse_all':float(np.sqrt(np.mean(e**2))), 'bias_all':float(np.mean(e))}
    rs=[]; r2s=[]; maes=[]; rmses=[]; nrmses=[]; evs=[]
    for j,axis in enumerate(['vx','vy']):
        yt=y[:,j]; yp=p[:,j]; err=yp-yt
        ss_tot=np.sum((yt-yt.mean())**2); r2=1-np.sum(err**2)/ss_tot if ss_tot>1e-12 else np.nan
        var_y=float(np.var(yt)); var_err=float(np.var(err)); ev=1-var_err/var_y if var_y>1e-12 else np.nan
        r=corr_safe(yt,yp); mae=float(np.mean(np.abs(err))); rmse=float(np.sqrt(np.mean(err**2)))
        std=float(np.std(yt)); nrmse=rmse/std if std>1e-12 else np.nan
        out.update({f'r_{axis}':r, f'r2_{axis}':float(r2), f'mae_{axis}':mae, f'rmse_{axis}':rmse, f'mse_{axis}':float(np.mean(err**2)), f'bias_{axis}':float(np.mean(err)), f'nrmse_{axis}':nrmse, f'explained_variance_{axis}':float(ev)})
        rs.append(r); r2s.append(r2); maes.append(mae); rmses.append(rmse); nrmses.append(nrmse); evs.append(ev)
    out.update({'r_mean':finite_mean(rs), 'r2_mean':finite_mean(r2s), 'mae_mean':finite_mean(maes), 'rmse_mean':finite_mean(rmses), 'nrmse_mean':finite_mean(nrmses), 'explained_variance_mean':finite_mean(evs)})
    mag_y=np.linalg.norm(y,axis=1); mag_p=np.linalg.norm(p,axis=1)
    out['velocity_magnitude_mae']=float(np.mean(np.abs(mag_p-mag_y)))
    denom=mag_y*mag_p; valid=denom>1e-9
    if valid.any():
        cos=np.clip(np.sum(y[valid]*p[valid],axis=1)/denom[valid],-1,1)
        out['direction_cosine_mean']=float(np.mean(cos)); out['direction_angle_deg_mean']=float(np.degrees(np.arccos(cos)).mean())
    else: out['direction_cosine_mean']=np.nan; out['direction_angle_deg_mean']=np.nan
    out['sign_agreement_elementwise']=float(np.mean(np.sign(y)==np.sign(p)))
    out['prediction_target_exact_match']=bool(np.array_equal(y,p))
    out['prediction_max_abs_error']=float(np.max(np.abs(e))) if e.size else 0.0
    return out


def temporal_metrics(y_true, y_pred, meta):
    # Compute finite differences only within a trial. Never differentiate across trial boundaries.
    y=np.asarray(y_true,dtype=np.float64); p=np.asarray(y_pred,dtype=np.float64)
    tc=trial_col(meta)
    if tc is None or len(meta)!=len(y):
        return {'temporal_trial_groups':0,'pred_accel_rms':np.nan,'true_accel_rms':np.nan,'pred_jerk_rms':np.nan,'true_jerk_rms':np.nan,'pred_tv_per_step':np.nan,'true_tv_per_step':np.nan,'lag1_target_r':np.nan}
    tc_vals=meta[tc].astype(str).to_numpy(); tcol=time_col(meta)
    pred_acc=[]; true_acc=[]; pred_jerk=[]; true_jerk=[]; pred_tv=[]; true_tv=[]; lagp=[]; lagt=[]; groups=0
    for tr in pd.unique(tc_vals):
        idx=np.flatnonzero(tc_vals==tr)
        if len(idx)<2: continue
        if tcol is not None:
            try:
                ord_idx=np.argsort(pd.to_numeric(meta.iloc[idx][tcol],errors='coerce').to_numpy(),kind='stable')
                idx=idx[ord_idx]
            except Exception: pass
        yy=y[idx]; pp=p[idx]; groups+=1
        dy=np.diff(yy,axis=0); dp=np.diff(pp,axis=0)
        true_tv.extend(np.linalg.norm(dy,axis=1).tolist()); pred_tv.extend(np.linalg.norm(dp,axis=1).tolist())
        true_acc.extend((dy/BIN_SECONDS).reshape(-1).tolist()); pred_acc.extend((dp/BIN_SECONDS).reshape(-1).tolist())
        if len(idx)>=3:
            d2y=np.diff(yy,n=2,axis=0)/(BIN_SECONDS**2); d2p=np.diff(pp,n=2,axis=0)/(BIN_SECONDS**2)
            true_jerk.extend(d2y.reshape(-1).tolist()); pred_jerk.extend(d2p.reshape(-1).tolist())
        lagt.extend(corr_safe(yy[:-1,j], yy[1:,j]) for j in range(2))
        lagp.extend(corr_safe(pp[:-1,j], pp[1:,j]) for j in range(2))
    def rms(v): return float(np.sqrt(np.mean(np.square(v)))) if len(v) else np.nan
    return {'temporal_trial_groups':int(groups), 'pred_accel_rms':rms(pred_acc),'true_accel_rms':rms(true_acc),'pred_jerk_rms':rms(pred_jerk),'true_jerk_rms':rms(true_jerk),'pred_tv_per_step':float(np.mean(pred_tv)) if pred_tv else np.nan,'true_tv_per_step':float(np.mean(true_tv)) if true_tv else np.nan,'lag1_target_r_mean':finite_mean(lagt),'lag1_prediction_r_mean':finite_mean(lagp)}


def summarize_ci(values, seed=42, reps=BOOTSTRAP_REPS):
    v=np.asarray(values,dtype=float); v=v[np.isfinite(v)]
    if not len(v): return {'n_sessions':0,'mean':np.nan,'std':np.nan,'ci95_low':np.nan,'ci95_high':np.nan}
    rng=np.random.default_rng(seed); boots=np.empty(reps,dtype=float)
    for i in range(reps): boots[i]=np.mean(rng.choice(v,size=len(v),replace=True))
    return {'n_sessions':int(len(v)),'mean':float(np.mean(v)),'std':float(np.std(v,ddof=1)) if len(v)>1 else 0.0,'ci95_low':float(np.quantile(boots,.025)),'ci95_high':float(np.quantile(boots,.975))}


def paired_comparison(df, metric, condition_col, ref, candidate, group_cols=('subject','session'), seed=42):
    # First collapse repeat subset draws within session, then pair sessions equally.
    try:
        amask = df[condition_col] == ref; bmask = df[condition_col] == candidate
    except Exception:
        amask = df[condition_col].astype(str) == str(ref); bmask = df[condition_col].astype(str) == str(candidate)
    a=df[amask].groupby(list(group_cols),dropna=False)[metric].mean()
    b=df[bmask].groupby(list(group_cols),dropna=False)[metric].mean()
    both=pd.concat([a.rename('ref'),b.rename('candidate')],axis=1).dropna()
    diff=(both['candidate']-both['ref']).to_numpy(dtype=float)
    rec={'metric':metric,'reference':str(ref),'candidate':str(candidate),'n_paired_sessions':int(len(diff)),'reference_mean':float(both['ref'].mean()) if len(diff) else np.nan,'candidate_mean':float(both['candidate'].mean()) if len(diff) else np.nan,'mean_difference_candidate_minus_reference':float(np.mean(diff)) if len(diff) else np.nan,'difference_ci95_low':np.nan,'difference_ci95_high':np.nan,'paired_t_p':np.nan,'wilcoxon_p':np.nan,'cohens_dz':np.nan}
    if len(diff):
        ci=summarize_ci(diff,seed=seed); rec['difference_ci95_low']=ci['ci95_low']; rec['difference_ci95_high']=ci['ci95_high']
        rec['cohens_dz']=float(np.mean(diff)/np.std(diff,ddof=1)) if len(diff)>1 and np.std(diff,ddof=1)>1e-12 else np.nan
        try:
            from scipy.stats import ttest_rel, wilcoxon
            if len(diff) >= 2 and np.std(diff,ddof=1) > 1e-12:
                rec['paired_t_p']=float(ttest_rel(both['candidate'],both['ref'],nan_policy='omit').pvalue)
            if len(diff) >= 2 and np.any(np.abs(diff)>1e-12): rec['wilcoxon_p']=float(wilcoxon(diff).pvalue)
        except Exception: pass
    return rec

# ------------------------------ MODEL ---------------------------------------
class Chomp1d(nn.Module):
    def __init__(self,n): super().__init__(); self.n=int(n)
    def forward(self,x): return x if self.n==0 else x[:,:,:-self.n].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self,cin,cout,k,d,drop=.1):
        super().__init__(); p=(k-1)*d
        self.c1=nn.Conv1d(cin,cout,k,padding=p,dilation=d); self.ch1=Chomp1d(p); self.a1=nn.ReLU(); self.do1=nn.Dropout(drop)
        self.c2=nn.Conv1d(cout,cout,k,padding=p,dilation=d); self.ch2=Chomp1d(p); self.a2=nn.ReLU(); self.do2=nn.Dropout(drop)
        self.ds=nn.Conv1d(cin,cout,1) if cin!=cout else None; self.af=nn.ReLU()
    def forward(self,x):
        r=x if self.ds is None else self.ds(x)
        z=self.do1(self.a1(self.ch1(self.c1(x))))
        z=self.do2(self.a2(self.ch2(self.c2(z))))
        return self.af(z+r)

class TCNDecoder(nn.Module):
    def __init__(self,n_channels,sizes=TCN_SIZES,k=KERNEL_SIZE,drop=DROPOUT):
        super().__init__(); layers=[]
        for i,cout in enumerate(sizes): layers.append(TemporalBlock(n_channels if i==0 else sizes[i-1],cout,k,2**i,drop))
        self.tcn=nn.Sequential(*layers); self.head=nn.Linear(sizes[-1],2)
    def forward(self,x): return self.head(self.tcn(x.transpose(1,2))[:,:,-1])

class ArrayDataset(Dataset):
    def __init__(self, X, Y, context, channels):
        self.X=X; self.Y=Y; self.context=int(context); self.channels=np.asarray(channels,dtype=np.int64)
    def __len__(self): return int(len(self.Y))
    def __getitem__(self,i):
        # X is the frozen Phase-2 representation. The rightmost bins end at the prediction time.
        xx=np.asarray(self.X[i, -self.context:, :],dtype=np.float32)[:, self.channels]
        yy=np.array(self.Y[i],dtype=np.float32,copy=True)
        return torch.from_numpy(np.ascontiguousarray(xx)),torch.from_numpy(np.ascontiguousarray(yy))


def make_loader(X,Y,context,channels,shuffle):
    ds=ArrayDataset(X,Y,context,channels)
    return DataLoader(ds,batch_size=BATCH_SIZE,shuffle=shuffle,num_workers=NUM_WORKERS,pin_memory=PIN_MEMORY,drop_last=False)


def inverse_y(y_norm, mu, sigma): return np.asarray(y_norm,dtype=np.float64)*np.asarray(sigma,dtype=np.float64).reshape(1,2)+np.asarray(mu,dtype=np.float64).reshape(1,2)


def infer(model, loader):
    model.eval(); ys=[]; ps=[]
    with torch.inference_mode():
        for xb,yb in loader:
            xb=xb.to(DEVICE,non_blocking=True)
            pred=model(xb).detach().cpu().numpy()
            ps.append(pred); ys.append(yb.numpy())
    if not ps: raise RuntimeError('Empty test/validation loader')
    return np.concatenate(ys),np.concatenate(ps)


def measure_forward_latency(model, context, n_channels, warmup=20, iters=100):
    # Same-device relative inference timing only; not the local C++/ONNX deployment benchmark.
    model.eval(); x=torch.zeros((1,int(context),int(n_channels)),dtype=torch.float32,device=DEVICE); samples=[]
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        if DEVICE.type=='cuda': torch.cuda.synchronize()
        for _ in range(iters):
            if DEVICE.type=='cuda': torch.cuda.synchronize()
            t0=time.perf_counter(); model(x)
            if DEVICE.type=='cuda': torch.cuda.synchronize()
            samples.append((time.perf_counter()-t0)*1000.0)
    a=np.asarray(samples,dtype=float)
    return {'kaggle_device_batch1_latency_mean_ms':float(np.mean(a)), 'kaggle_device_batch1_latency_std_ms':float(np.std(a)), 'kaggle_device_batch1_latency_p50_ms':float(np.percentile(a,50)), 'kaggle_device_batch1_latency_p95_ms':float(np.percentile(a,95)), 'kaggle_device_batch1_latency_p99_ms':float(np.percentile(a,99)), 'kaggle_device_batch1_latency_max_ms':float(np.max(a)), 'kaggle_device_batch1_throughput_samples_s':float(1000.0/np.mean(a)) if np.mean(a)>0 else np.nan, 'kaggle_device_batch1_deadline_miss_pct':float(np.mean(a>DEADLINE_MS)*100.0), 'kaggle_latency_is_deployment_metric':False}


def run_signature(meta):
    # Settings that affect scientific equivalence; protocol name guards caches.
    return {'protocol':PROTOCOL,'context_bins':int(meta['context_bins']),'channel_fraction':float(meta['channel_fraction']),'subset_seed':meta.get('subset_seed'),'train_seed':int(TRAIN_SEED),'max_epochs':int(MAX_EPOCHS),'patience':int(PATIENCE),'batch_size':int(BATCH_SIZE),'sizes':list(TCN_SIZES),'kernel':int(KERNEL_SIZE),'dropout':float(DROPOUT)}


def run_dir(session, context, fraction, subset_seed):
    ftag='all_channels' if fraction==1.0 else f'channels_{int(round(fraction*100)):02d}pct'
    stag='none' if subset_seed is None else f'subsetseed_{subset_seed}'
    return OUTPUT_ROOT/'runs'/session['subject']/session['session']/f'context_{context:02d}'/ftag/stag


def train_one(session, context_bins, channel_fraction=1.0, subset_seed=None):
    d=session['path']; runmeta={'subject':session['subject'],'session':session['session'],'context_bins':int(context_bins),'context_seconds':float(context_bins*BIN_SECONDS),'channel_fraction':float(channel_fraction),'subset_seed':subset_seed,'train_seed':TRAIN_SEED,'model':'TCN-V1','evaluation_protocol':PROTOCOL}
    rd=run_dir(session,context_bins,channel_fraction,subset_seed); rd.mkdir(parents=True,exist_ok=True)
    mp=rd/'metrics.json'; predp=OUTPUT_ROOT/'predictions'/f"{session['subject']}__{session['session']}__ctx{context_bins}__frac{int(round(channel_fraction*100))}__subset{subset_seed if subset_seed is not None else 'all'}.npz"
    sig=run_signature(runmeta)
    if mp.exists() and (not SAVE_PREDICTIONS or predp.exists()):
        try:
            cached=json.loads(mp.read_text())
            if cached.get('status')=='complete' and cached.get('run_signature')==sig:
                return cached
        except Exception: pass
    set_seed(TRAIN_SEED)
    Xtr=np.load(d/'X_train.npy',mmap_mode='r'); Xv=np.load(d/'X_val.npy',mmap_mode='r'); Xt=np.load(d/'X_test.npy',mmap_mode='r')
    Ytr=np.load(d/'Y_train.npy',mmap_mode='r'); Yv=np.load(d/'Y_val.npy',mmap_mode='r'); Yt=np.load(d/'Y_test.npy',mmap_mode='r')
    c=int(Xtr.shape[2]); n_select=max(1,int(math.floor(c*float(channel_fraction)+0.5)))
    if channel_fraction >= 0.999999: channels=np.arange(c,dtype=np.int64)
    else:
        rng=np.random.default_rng(int(subset_seed)); channels=np.sort(rng.choice(c,size=n_select,replace=False)).astype(np.int64)
    if Xtr.shape[1] != 64 or Xv.shape[1] != 64 or Xt.shape[1] != 64: raise ValueError(f'Expected 64-bin Phase-2 arrays in {d}; found {Xtr.shape}, {Xv.shape}, {Xt.shape}')
    if Ytr.shape != (len(Xtr),2) or Yv.shape != (len(Xv),2) or Yt.shape != (len(Xt),2): raise ValueError(f'Target shape mismatch in {d}')
    if not (1 <= context_bins <= Xtr.shape[1]): raise ValueError('Invalid context')
    # Baseline TCN-V1 has 4 causal residual blocks (dilations 1,2,4,8), identical for all variants.
    model=TCNDecoder(len(channels)).to(DEVICE)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_param_bytes=sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)
    train_loader=make_loader(Xtr,Ytr,context_bins,channels,True)
    val_loader=make_loader(Xv,Yv,context_bins,channels,False)
    test_loader=make_loader(Xt,Yt,context_bins,channels,False)
    opt=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    criterion=nn.MSELoss(); best=float('inf'); best_epoch=0; stale=0; history=[]; start=time.perf_counter()
    best_ckpt=rd/'best_state.pt'
    for epoch in range(1,MAX_EPOCHS+1):
        e0=time.perf_counter(); model.train(); tr_sum=0.0; tr_n=0
        for xb,yb in train_loader:
            xb=xb.to(DEVICE,non_blocking=True); yb=yb.to(DEVICE,non_blocking=True)
            opt.zero_grad(set_to_none=True); out=model(xb); loss=criterion(out,yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP); opt.step()
            tr_sum+=float(loss.detach().cpu())*len(yb); tr_n+=len(yb)
        model.eval(); va_sum=0.0; va_n=0
        with torch.inference_mode():
            for xb,yb in val_loader:
                xb=xb.to(DEVICE,non_blocking=True); yb=yb.to(DEVICE,non_blocking=True)
                lv=criterion(model(xb),yb); va_sum+=float(lv.cpu())*len(yb); va_n+=len(yb)
        tr_loss=tr_sum/max(tr_n,1); va_loss=va_sum/max(va_n,1); epoch_s=time.perf_counter()-e0
        history.append({'epoch':epoch,'train_mse_normalized':tr_loss,'val_mse_normalized':va_loss,'epoch_seconds':epoch_s})
        if va_loss < best - MIN_DELTA:
            best=va_loss; best_epoch=epoch; stale=0
            torch.save(model.state_dict(),best_ckpt)
        else:
            stale+=1
            if stale>=PATIENCE: break
    if not best_ckpt.exists(): raise RuntimeError('No best checkpoint was produced')
    try: state=torch.load(best_ckpt,map_location=DEVICE,weights_only=True)
    except TypeError: state=torch.load(best_ckpt,map_location=DEVICE)
    model.load_state_dict(state)
    ytrue_norm,ypred_norm=infer(model,test_loader)
    neural_mu=np.asarray(np.load(d/'neural_mu.npy'),dtype=np.float32)
    neural_sigma=np.asarray(np.load(d/'neural_sigma.npy'),dtype=np.float32)
    vel_mu=np.asarray(np.load(d/'velocity_mu.npy'),dtype=np.float32).reshape(2)
    vel_sigma=np.asarray(np.load(d/'velocity_sigma.npy'),dtype=np.float32).reshape(2)
    if len(vel_mu)!=2 or len(vel_sigma)!=2 or np.any(vel_sigma<=0): raise ValueError(f'Invalid velocity statistics at {d}')
    ytrue=inverse_y(ytrue_norm,vel_mu,vel_sigma); ypred=inverse_y(ypred_norm,vel_mu,vel_sigma)
    met=physical_metrics(ytrue,ypred)
    met.update(measure_forward_latency(model,context_bins,len(channels)))
    meta_test=pd.read_csv(d/'metadata_test.csv')
    met.update(temporal_metrics(ytrue,ypred,meta_test))
    elapsed=time.perf_counter()-start
    record={**runmeta,**met,'status':'complete','run_signature':sig,'n_channels_original':c,'n_channels_used':int(len(channels)),'selected_channel_indices':channels.tolist(),'parameters':int(params),'parameter_mb_fp32':float(n_param_bytes/(1024**2)),'best_epoch':int(best_epoch),'best_val_mse_normalized':float(best),'training_wall_seconds':float(elapsed),'epochs_completed':len(history),'device':str(DEVICE),'torch_version':str(torch.__version__),'python_version':platform.python_version(),'saved_checkpoint':str(best_ckpt),'prediction_file':str(predp) if SAVE_PREDICTIONS else None,'test_tuning_used':False,'input_note':'Frozen Phase-2 64-bin representation; last context_bins ending at prediction time; no new normalization fit.'}
    write_json(record,mp)
    pd.DataFrame(history).to_csv(rd/'training_history.csv',index=False)
    if SAVE_PREDICTIONS:
        np.savez_compressed(predp,y_true_physical=ytrue.astype(np.float32),y_pred_physical=ypred.astype(np.float32),y_true_normalized=ytrue_norm.astype(np.float32),y_pred_normalized=ypred_norm.astype(np.float32))
    del model, train_loader,val_loader,test_loader, Xtr,Xv,Xt,Ytr,Yv,Yt
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return record

# ---------------------------- AUDITS ----------------------------------------
def audit_session(session):
    d=session['path']; row={'subject':session['subject'],'session':session['session'],'path':str(d)}
    arrays={}
    for split in ['train','val','test']:
        X=np.load(d/f'X_{split}.npy',mmap_mode='r'); Y=np.load(d/f'Y_{split}.npy',mmap_mode='r')
        row[f'n_{split}']=int(len(X)); row[f'X_{split}_shape']=str(tuple(X.shape)); row[f'Y_{split}_shape']=str(tuple(Y.shape))
        row[f'X_{split}_finite_sample']=bool(np.isfinite(np.asarray(X[:min(len(X),4096)])).all())
        row[f'Y_{split}_finite']=bool(np.isfinite(np.asarray(Y)).all())
        arrays[split]=(X,Y)
    mu=np.asarray(np.load(d/'neural_mu.npy')); sig=np.asarray(np.load(d/'neural_sigma.npy'))
    vmu=np.asarray(np.load(d/'velocity_mu.npy')); vsig=np.asarray(np.load(d/'velocity_sigma.npy'))
    row['channels']=int(arrays['train'][0].shape[2]); row['window_bins']=int(arrays['train'][0].shape[1])
    row['neural_stats_shape_ok']=bool(mu.shape==(row['channels'],) and sig.shape==(row['channels'],) and np.isfinite(mu).all() and np.isfinite(sig).all() and np.all(sig>0))
    row['velocity_stats_shape_ok']=bool(vmu.shape==(2,) and vsig.shape==(2,) and np.isfinite(vmu).all() and np.isfinite(vsig).all() and np.all(vsig>0))
    mdfs={s:pd.read_csv(d/f'metadata_{s}.csv') for s in ['train','val','test']}
    for split in ['train','val','test']:
        row[f'metadata_{split}_rows_match']=bool(len(mdfs[split])==len(arrays[split][1]))
    tc=trial_col(mdfs['train']); row['trial_column']=tc
    if tc is None: raise RuntimeError(f'Cannot validate trial split leakage because no trial identifier exists in {d}/metadata_train.csv')
    sets={s:set(mdfs[s][tc].astype(str)) for s in ['train','val','test']}
    row['trial_leakage_ok']=bool(not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test']))
    row['n_train_trials']=len(sets['train']); row['n_val_trials']=len(sets['val']); row['n_test_trials']=len(sets['test'])
    row['all_core_checks_pass']=bool(row['window_bins']==64 and row['neural_stats_shape_ok'] and row['velocity_stats_shape_ok'] and all(row[f'X_{s}_finite_sample'] and row[f'Y_{s}_finite'] and row[f'metadata_{s}_rows_match'] for s in ['train','val','test']) and row['trial_leakage_ok'])
    return row


def find_existing_benchmark():
    candidates=[]
    for base in [Path('/kaggle/input'),Path('/kaggle/working')]:
        if not base.exists(): continue
        # Search expected locations first.
        for p in [base/'phase3_4_benchmark_final'/'all_experiments.csv',base/'all_experiments.csv']:
            if p.is_file(): candidates.append(p)
        # Walk only for the small, distinctive result filename.
        try:
            for p in base.rglob('all_experiments.csv'):
                if p.is_file(): candidates.append(p)
        except Exception: pass
    candidates=list(dict.fromkeys(candidates))
    if not candidates: return None
    # Prefer the file which sits next to a runs directory, then largest/recent.
    candidates.sort(key=lambda p:(int((p.parent/'runs').is_dir()),p.stat().st_size,p.stat().st_mtime),reverse=True)
    return candidates[0]


def audit_existing_benchmark(csv_path):
    p=Path(csv_path); df=pd.read_csv(p)
    required=['subject','session','model']
    out={'source_csv':str(p),'rows':int(len(df)),'columns':list(df.columns),'has_expected_key_columns':all(c in df.columns for c in required),'expected_rows_117':bool(len(df)==EXPECTED_MAIN_EXPERIMENTS),'unique_session_model_keys':None,'model_counts':{},'subjects':[],'sessions':[],'finite_primary_metrics':None,'prediction_integrity_field_present':False,'status':'REVIEW'}
    if all(c in df.columns for c in required):
        out['unique_session_model_keys']=int(df[required].drop_duplicates().shape[0]); out['model_counts']={str(k):int(v) for k,v in df['model'].value_counts(dropna=False).items()}; out['subjects']=sorted(df['subject'].dropna().astype(str).unique().tolist()); out['sessions']=sorted(df['session'].dropna().astype(str).unique().tolist()); out['n_subjects']=int(df['subject'].nunique()); out['n_sessions']=int(df[['subject','session']].drop_duplicates().shape[0]); out['n_models']=int(df['model'].nunique())
        metric_candidates=[c for c in ['physical_r_mean','physical_r2_mean','physical_mae_mean','physical_rmse_mean','physical_r_vx','physical_r_vy','physical_r2_vx','physical_r2_vy','physical_mae_vx','physical_mae_vy','physical_rmse_vx','physical_rmse_vy','params','parameter_mb','checkpoint_mb','device_latency_p50_ms','device_latency_p95_ms','device_latency_p99_ms','device_latency_p99_9_ms','device_latency_max_ms','device_latency_std_ms','device_latency_throughput_samples_s','device_latency_deadline_miss_pct','cpu_latency_p50_ms','cpu_latency_p95_ms','cpu_latency_p99_ms'] if c in df.columns]
        if metric_candidates:
            grouped=df.groupby('model')[metric_candidates].agg(['mean','std'])
            grouped.columns=[f'{c}_{stat}' for c,stat in grouped.columns]
            grouped.reset_index().to_csv(OUTPUT_ROOT/'tables'/'existing_benchmark_model_summary.csv',index=False)
        for metric in ['physical_r_mean','physical_r2_mean','physical_mae_mean','physical_rmse_mean']:
            if metric in df.columns:
                df.pivot_table(index=['subject','session'],columns='model',values=metric).to_csv(OUTPUT_ROOT/'tables'/f'existing_benchmark_matrix_{metric}.csv')
    metric_cols=[c for c in ['physical_r_mean','physical_r2_mean','physical_mae_mean','physical_rmse_mean'] if c in df]
    if metric_cols: out['finite_primary_metrics']=bool(np.isfinite(df[metric_cols].to_numpy(dtype=float)).all())
    if 'prediction_exact_match' in df:
        out['prediction_integrity_field_present']=True
        vals=df['prediction_exact_match'].astype(str).str.lower()
        out['reported_prediction_exact_match_count']=int(vals.isin(['true','1']).sum())
    # Re-open per-run saved arrays if the old benchmark tree is included.
    runs=p.parent/'runs'; checks=[]
    if runs.is_dir():
        for mp in runs.rglob('metrics.json'):
            try: r=json.loads(mp.read_text())
            except Exception: continue
            if r.get('status')!='complete': continue
            yt=mp.parent/'y_test_normalized.npy'; yp=mp.parent/'y_pred_normalized.npy'
            if yt.exists() and yp.exists():
                a=np.load(yt,mmap_mode='r'); b=np.load(yp,mmap_mode='r')
                checks.append({'metrics_json':str(mp),'same_shape':bool(a.shape==b.shape),'exact_match':bool(np.array_equal(a,b)),'max_abs_diff':float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) if a.shape==b.shape and a.size else np.nan})
    out['raw_prediction_pairs_checked']=len(checks)
    out['raw_prediction_exact_match_count']=sum(x['exact_match'] for x in checks)
    if checks: pd.DataFrame(checks).to_csv(OUTPUT_ROOT/'tables'/'existing_benchmark_prediction_recheck.csv',index=False)
    all_required_metrics = all(c in df.columns for c in ['physical_r_mean','physical_r2_mean','physical_mae_mean','physical_rmse_mean'])
    out['all_required_primary_metrics_present'] = bool(all_required_metrics)
    if out['has_expected_key_columns'] and out.get('unique_session_model_keys')==EXPECTED_MAIN_EXPERIMENTS and out['rows']==EXPECTED_MAIN_EXPERIMENTS and out.get('n_sessions')==13 and out.get('n_models')==9 and all_required_metrics and out.get('finite_primary_metrics') is True:
        out['status']='PASS_CSV_STRUCTURE_METRICS'
    return out,df

# ---------------------------- MAIN PIPELINE ---------------------------------
def main():
    set_seed(SEED)
    started=time.perf_counter()
    env={'created_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),'platform':platform.platform(),'torch':str(torch.__version__),'numpy':str(np.__version__),'pandas':str(pd.__version__),'device':str(DEVICE),'cuda_available':bool(torch.cuda.is_available()),'cuda_device_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'protocol':PROTOCOL,'context_bins':CONTEXT_BINS,'channel_fractions':CHANNEL_FRACTIONS,'channel_subset_seeds':CHANNEL_SUBSET_SEEDS,'train_seed':TRAIN_SEED,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'batch_size':BATCH_SIZE,'deadline_reference_ms':DEADLINE_MS,'note':'Kaggle GPU latency/training measurements are not local C++/ONNX deployment benchmarks.'}
    write_json(env,OUTPUT_ROOT/'environment_and_config.json')
    print('='*88+'\nPHASE 5 RESEARCH EXPERIMENTS | one-cell runner\n'+'='*88)
    print('Device:',DEVICE,'| Output:',OUTPUT_ROOT)
    artifact_root=discover_phase2_root()
    # Normalize root if discovery fell back to a session dir.
    if has_artifacts(artifact_root):
        sess_dirs=[artifact_root]
        artifact_parent=artifact_root.parent
        # If given an actual session, ascend toward an artifacts root.
        for a in [artifact_root.parent,*artifact_root.parents]:
            if a.name=='artifacts': artifact_root=a; break
    sessions=discover_sessions(artifact_root)
    if len(sessions)!=EXPECTED_SESSIONS:
        # A discovered single session path may have caused a root offset; search ancestors once.
        fixed=None
        for a in [artifact_root,*artifact_root.parents]:
            ss=discover_sessions(a)
            if len(ss)==EXPECTED_SESSIONS: fixed=(a,ss); break
        if fixed: artifact_root,sessions=fixed
    print('Phase-2 artifact root:',artifact_root)
    print('Discovered sessions:',len(sessions))
    if len(sessions)!=EXPECTED_SESSIONS:
        raise RuntimeError(f'Expected all {EXPECTED_SESSIONS} DANDI 000404 sessions, found {len(sessions)}. Do not silently run a partial experiment. Confirm that the Phase-2 output dataset is attached as a Kaggle input.')
    inventory=[]
    for i,s in enumerate(sessions,1):
        print(f'[{i:02d}/{len(sessions)}] audit {s["subject"]}/{s["session"]} ...')
        inventory.append(audit_session(s))
    audit_df=pd.DataFrame(inventory)
    audit_df.to_csv(OUTPUT_ROOT/'tables'/'phase2_artifact_audit.csv',index=False)
    if not audit_df['all_core_checks_pass'].all():
        audit_df.loc[~audit_df['all_core_checks_pass']].to_csv(OUTPUT_ROOT/'tables'/'phase2_audit_failures.csv',index=False)
        raise RuntimeError('Phase-2 artifact audit failed. Inspect tables/phase2_artifact_audit.csv; ablations were not started.')
    print('PASS: 13-session artifact, shape, finite-value, stats, metadata alignment and trial-leakage checks.')

    # Existing completed 117-run benchmark is audited, never retrained here.
    legacy_path=find_existing_benchmark(); legacy_df=None; legacy_info={'status':'NOT_FOUND','note':'No all_experiments.csv was mounted. The Phase-3/4 comparison remains a separate previous deliverable; this Phase-5 notebook will not recreate it.'}
    if legacy_path is not None:
        print('Existing Phase-3/4 results found:',legacy_path)
        legacy_info,legacy_df=audit_existing_benchmark(legacy_path)
        write_json(legacy_info,OUTPUT_ROOT/'tables'/'existing_benchmark_audit.json')
        try: shutil.copy2(legacy_path,OUTPUT_ROOT/'tables'/'existing_all_experiments.csv')
        except Exception: pass
        print('Existing benchmark audit:',legacy_info.get('status'),'| rows:',legacy_info.get('rows'),'| raw prediction pairs rechecked:',legacy_info.get('raw_prediction_pairs_checked'))
    else:
        write_json(legacy_info,OUTPUT_ROOT/'tables'/'existing_benchmark_audit.json')
        print('NOTE: prior all_experiments.csv not mounted. Attach the Phase-3/4 output if you want its CSV/prediction integrity rechecked in this run.')

    # Baseline and target persistence diagnostics (one entry per session).
    baseline_rows=[]; target_lag_rows=[]
    if RUN_BASELINE_DIAGNOSTICS:
        for s in sessions:
            d=s['path']; Ytr=np.asarray(np.load(d/'Y_train.npy',mmap_mode='r'),dtype=np.float32); Yt=np.asarray(np.load(d/'Y_test.npy',mmap_mode='r'),dtype=np.float32)
            vmu=np.asarray(np.load(d/'velocity_mu.npy'),dtype=np.float32).reshape(2); vsig=np.asarray(np.load(d/'velocity_sigma.npy'),dtype=np.float32).reshape(2)
            mtest=pd.read_csv(d/'metadata_test.csv'); ytrue=inverse_y(Yt,vmu,vsig)
            mean_norm=np.mean(Ytr,axis=0,keepdims=True); mean_pred=inverse_y(np.repeat(mean_norm,len(Yt),axis=0),vmu,vsig)
            row={'subject':s['subject'],'session':s['session'],'model':'Train-mean baseline','model_family':'baseline','deployable_baseline':True,**physical_metrics(ytrue,mean_pred)}
            baseline_rows.append(row)
            # Oracle lag-1 diagnostic: uses the previous observed ground-truth velocity within each test trial.
            tc=trial_col(mtest); pers=np.zeros_like(ytrue); groups=[]
            if tc is not None:
                tv=mtest[tc].astype(str).to_numpy(); tcol=time_col(mtest)
                for tr in pd.unique(tv):
                    idx=np.flatnonzero(tv==tr)
                    if tcol is not None:
                        try: idx=idx[np.argsort(pd.to_numeric(mtest.iloc[idx][tcol],errors='coerce').to_numpy(),kind='stable')]
                        except Exception: pass
                    if len(idx):
                        pers[idx[0]]=inverse_y(mean_norm,vmu,vsig)[0]
                        if len(idx)>1: pers[idx[1:]]=ytrue[idx[:-1]]
                        if len(idx)>1: groups.append((ytrue[idx[:-1]],ytrue[idx[1:]]))
                pr={'subject':s['subject'],'session':s['session'],'model':'Oracle lag-1 target','model_family':'diagnostic_not_deployable','deployable_baseline':False,**physical_metrics(ytrue,pers)}
                baseline_rows.append(pr)
                if groups:
                    prev=np.concatenate([g[0] for g in groups]); cur=np.concatenate([g[1] for g in groups])
                    target_lag_rows.append({'subject':s['subject'],'session':s['session'],'n_within_trial_pairs':len(cur),'lag1_r_vx':corr_safe(prev[:,0],cur[:,0]),'lag1_r_vy':corr_safe(prev[:,1],cur[:,1]),'lag1_r_mean':finite_mean([corr_safe(prev[:,0],cur[:,0]),corr_safe(prev[:,1],cur[:,1])])})
        pd.DataFrame(baseline_rows).to_csv(OUTPUT_ROOT/'tables'/'baseline_diagnostics.csv',index=False)
        pd.DataFrame(target_lag_rows).to_csv(OUTPUT_ROOT/'tables'/'target_lag1_autocorrelation.csv',index=False)
        print('Saved train-mean baseline and explicitly non-deployable oracle lag-1 diagnostic.')

    # Full planned ablation matrix: 3 context settings × 13 sessions, plus 2 channel fractions × 3 subset seeds × 13 sessions.
    total_expected=len(sessions)*(len(CONTEXT_BINS)+len(CHANNEL_FRACTIONS)*len(CHANNEL_SUBSET_SEEDS))
    done=[]; failures=[]
    if RUN_TRAINED_ABLATIONS:
        idx=0
        for s in sessions:
            for ctx in CONTEXT_BINS:
                idx+=1; desc=f'{s["subject"]}/{s["session"]} context={ctx} ({ctx*BIN_SECONDS:.2f}s) full channels'
                print(f'[{idx:03d}/{total_expected:03d}] {desc}')
                try:
                    r=train_one(s,ctx,1.0,None); done.append(r)
                    pd.DataFrame(done).to_csv(OUTPUT_ROOT/'tables'/'ablation_metrics_partial.csv',index=False)
                except Exception as e:
                    f={'subject':s['subject'],'session':s['session'],'context_bins':ctx,'channel_fraction':1.0,'subset_seed':None,'error_type':type(e).__name__,'error':repr(e),'traceback':traceback.format_exc()}
                    failures.append(f); write_json(f,OUTPUT_ROOT/'runs'/s['subject']/s['session']/f'context_{ctx:02d}'/'all_channels'/'failure.json')
                    print('FAILED:',repr(e))
            for frac in CHANNEL_FRACTIONS:
                for sub_seed in CHANNEL_SUBSET_SEEDS:
                    idx+=1; desc=f'{s["subject"]}/{s["session"]} context=64 channels={frac:.0%} subset_seed={sub_seed}'
                    print(f'[{idx:03d}/{total_expected:03d}] {desc}')
                    try:
                        r=train_one(s,64,frac,sub_seed); done.append(r)
                        pd.DataFrame(done).to_csv(OUTPUT_ROOT/'tables'/'ablation_metrics_partial.csv',index=False)
                    except Exception as e:
                        f={'subject':s['subject'],'session':s['session'],'context_bins':64,'channel_fraction':frac,'subset_seed':sub_seed,'error_type':type(e).__name__,'error':repr(e),'traceback':traceback.format_exc()}
                        failures.append(f); write_json(f,OUTPUT_ROOT/'runs'/s['subject']/s['session']/f'context_64'/f'channels_{int(round(frac*100)):02d}pct'/f'subsetseed_{sub_seed}'/'failure.json')
                        print('FAILED:',repr(e))
        # Recollect cached and newly completed run records from the run tree to support robust resume.
        records=[]
        for mp in (OUTPUT_ROOT/'runs').rglob('metrics.json'):
            try:
                rr=json.loads(mp.read_text())
                if rr.get('status')=='complete' and rr.get('evaluation_protocol')==PROTOCOL and rr.get('run_signature',{}).get('protocol')==PROTOCOL: records.append(rr)
            except Exception: pass
        ablation_df=pd.DataFrame(records)
    else:
        records=[]
        for mp in (OUTPUT_ROOT/'runs').rglob('metrics.json'):
            try:
                rr=json.loads(mp.read_text())
                if rr.get('status')=='complete' and rr.get('evaluation_protocol')==PROTOCOL: records.append(rr)
            except Exception: pass
        ablation_df=pd.DataFrame(records)
    ablation_df.to_csv(OUTPUT_ROOT/'tables'/'ablation_metrics.csv',index=False)
    pd.DataFrame(failures).to_csv(OUTPUT_ROOT/'tables'/'ablation_failures.csv',index=False)
    print('Ablations complete:',len(ablation_df),'of',total_expected,'expected | failures in current attempt:',len(failures))
    if ablation_df.empty: raise RuntimeError('No ablation completed. Check the failure table and GPU/runtime status.')

    # Summaries: per condition, equal weight per session, not per window.
    groupcols=['context_bins','context_seconds','channel_fraction','subset_seed']
    metric_cols=[c for c in ['r_mean','r2_mean','mae_mean','rmse_mean','nrmse_mean','direction_angle_deg_mean','pred_accel_rms','pred_jerk_rms','parameters','parameter_mb_fp32','best_epoch','training_wall_seconds'] if c in ablation_df]
    # Condition summary keeps subset-seed dispersion visible.
    condition=ablation_df.groupby(['context_bins','context_seconds','channel_fraction'],dropna=False).agg(
        n_session_runs=('session','count'), n_unique_sessions=('session','nunique'),
        r_mean=('r_mean','mean'),r_between_run_sd=('r_mean','std'),r2_mean=('r2_mean','mean'),
        mae_mean=('mae_mean','mean'),rmse_mean=('rmse_mean','mean'),nrmse_mean=('nrmse_mean','mean'),
        direction_angle_deg_mean=('direction_angle_deg_mean','mean'),pred_accel_rms=('pred_accel_rms','mean'),pred_jerk_rms=('pred_jerk_rms','mean'),
        parameters_mean=('parameters','mean'),parameter_mb_fp32_mean=('parameter_mb_fp32','mean'),training_wall_seconds_mean=('training_wall_seconds','mean'),best_epoch_mean=('best_epoch','mean'),kaggle_p50_ms_mean=('kaggle_device_batch1_latency_p50_ms','mean'),kaggle_p95_ms_mean=('kaggle_device_batch1_latency_p95_ms','mean'),kaggle_p99_ms_mean=('kaggle_device_batch1_latency_p99_ms','mean')
    ).reset_index()
    condition.to_csv(OUTPUT_ROOT/'tables'/'ablation_condition_summary.csv',index=False)
    ablation_df.to_csv(OUTPUT_ROOT/'tables'/'ablation_metrics.csv',index=False)

    # Session-level temporal comparison: pair models on exactly the same sessions.
    temporal_rows=[]
    cdf=ablation_df[(ablation_df['channel_fraction']==1.0)&(ablation_df['context_bins'].isin(CONTEXT_BINS))].copy()
    for metric in ['r_mean','r2_mean','mae_mean','rmse_mean','nrmse_mean','direction_angle_deg_mean','pred_accel_rms','pred_jerk_rms']:
        for ctx in [16,32,64]:
            v=cdf[cdf['context_bins']==ctx][metric].to_numpy(dtype=float)
            ci=summarize_ci(v,seed=SEED+ctx)
            temporal_rows.append({'analysis':'temporal_context','condition':f'{ctx}_bins','metric':metric,**ci})
        for candidate in [16,32]:
            temporal_rows.append({'analysis':'temporal_context_paired_vs_64','condition':f'{candidate}_vs_64','metric':metric,**paired_comparison(cdf,metric,'context_bins',64,candidate,seed=SEED+candidate)})
    pd.DataFrame(temporal_rows).to_csv(OUTPUT_ROOT/'tables'/'temporal_context_statistics.csv',index=False)

    # Channel ablation: average the 3 subset draws per session/condition before CI/test.
    channel_df=ablation_df[ablation_df['channel_fraction'].isin([1.0]+CHANNEL_FRACTIONS)].copy()
    channel_rows=[]
    full=cdf[cdf['context_bins']==64].copy(); full['condition']=1.0
    sub=channel_df[channel_df['channel_fraction'].isin(CHANNEL_FRACTIONS)].copy(); sub['condition']=sub['channel_fraction']
    channel_paired=pd.concat([full,sub],ignore_index=True)
    for metric in ['r_mean','r2_mean','mae_mean','rmse_mean','nrmse_mean','direction_angle_deg_mean','pred_accel_rms','pred_jerk_rms']:
        for frac in [1.0]+CHANNEL_FRACTIONS:
            if frac==1.0: tmp=full
            else: tmp=sub[sub['channel_fraction']==frac]
            per_session=tmp.groupby(['subject','session'])[metric].mean().to_numpy(dtype=float)
            ci=summarize_ci(per_session,seed=SEED+int(frac*1000))
            channel_rows.append({'analysis':'channel_reduction','condition':f'{int(frac*100)}pct','metric':metric,**ci})
        for frac in CHANNEL_FRACTIONS:
            channel_rows.append({'analysis':'channel_reduction_paired_vs_full','condition':f'{int(frac*100)}pct_vs_100pct','metric':metric,**paired_comparison(channel_paired,metric,'condition',1.0,frac,seed=SEED+int(frac*1000))})
    pd.DataFrame(channel_rows).to_csv(OUTPUT_ROOT/'tables'/'channel_reduction_statistics.csv',index=False)
    subset_variability=sub.groupby(['channel_fraction','subject','session']).agg(
        subset_draws=('subset_seed','nunique'),r_subset_mean=('r_mean','mean'),r_subset_sd=('r_mean','std'),r2_subset_mean=('r2_mean','mean'),r2_subset_sd=('r2_mean','std'),mae_subset_mean=('mae_mean','mean'),mae_subset_sd=('mae_mean','std'),rmse_subset_mean=('rmse_mean','mean'),rmse_subset_sd=('rmse_mean','std')
    ).reset_index()
    subset_variability.to_csv(OUTPUT_ROOT/'tables'/'channel_subset_seed_variability.csv',index=False)

    # Per-session long form and condition matrices for straightforward paper tables.
    session_condition=ablation_df.groupby(['subject','session','context_bins','channel_fraction']).agg(
        r_mean=('r_mean','mean'),r2_mean=('r2_mean','mean'),mae_mean=('mae_mean','mean'),rmse_mean=('rmse_mean','mean'),nrmse_mean=('nrmse_mean','mean'),direction_angle_deg_mean=('direction_angle_deg_mean','mean'),pred_accel_rms=('pred_accel_rms','mean'),pred_jerk_rms=('pred_jerk_rms','mean'),parameters=('parameters','mean'),n_channels_used=('n_channels_used','mean')
    ).reset_index()
    session_condition.to_csv(OUTPUT_ROOT/'tables'/'session_condition_metrics.csv',index=False)
    for metric in ['r_mean','r2_mean','mae_mean','rmse_mean','nrmse_mean']:
        piv=session_condition.pivot_table(index=['subject','session'],columns=['context_bins','channel_fraction'],values=metric)
        piv.to_csv(OUTPUT_ROOT/'tables'/f'matrix_{metric}.csv')

    # Training curves for all completed runs.
    hist_rows=[]
    for hp in (OUTPUT_ROOT/'runs').rglob('training_history.csv'):
        try:
            h=pd.read_csv(hp); parent=hp.parent; vals={}
            try: rr=json.loads((parent/'metrics.json').read_text()); vals={k:rr.get(k) for k in ['subject','session','context_bins','channel_fraction','subset_seed']}
            except Exception: pass
            for k,v in vals.items(): h[k]=v
            hist_rows.append(h)
        except Exception: pass
    if hist_rows: pd.concat(hist_rows,ignore_index=True).to_csv(OUTPUT_ROOT/'tables'/'training_history_all.csv',index=False)

    # Main figures: equal-session summaries, so long sessions do not dominate.
    fig_dir=OUTPUT_ROOT/'figures'
    if len(cdf):
        fig,ax=plt.subplots(figsize=(7.5,4.8))
        for met,label in [('r_mean','Pearson r'),('r2_mean','R²')]:
            agg=cdf.groupby('context_bins')[met].agg(['mean','std']).reset_index()
            ax.errorbar(agg['context_bins']*BIN_SECONDS,agg['mean'],yerr=agg['std'].fillna(0),marker='o',capsize=3,label=label)
        ax.set_xlabel('Causal context (seconds)'); ax.set_ylabel('Score'); ax.set_title('Temporal-context ablation (mean ± SD across sessions)'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(fig_dir/'temporal_context_accuracy.png',dpi=220); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.5,4.8))
        for frac in [1.0]+CHANNEL_FRACTIONS:
            tmp=channel_df[channel_df['channel_fraction']==frac]
            if frac==1.0: tmp=full
            agg=tmp.groupby('session')['r_mean'].mean()
            # Each point is session-level; scatter avoids misleading pseudo-replicate error bars.
            ax.scatter(np.full(len(agg),frac*100),agg.to_numpy(),alpha=.75,label=f'{int(frac*100)}% channels' if frac==1.0 else None)
        means=channel_df.groupby('channel_fraction')['r_mean'].mean()
        means.loc[1.0]=full['r_mean'].mean(); means=means.sort_index()
        ax.plot(means.index*100,means.values,marker='D',linewidth=2,label='Mean across sessions')
        ax.set_xlabel('Channels retained (%)'); ax.set_ylabel('Pearson r'); ax.set_title('Channel-reduction ablation'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(fig_dir/'channel_reduction_accuracy.png',dpi=220); plt.close(fig)
    # Pareto and per-session heatmap on full-channel context models.
    if len(cdf):
        agg=cdf.groupby('context_bins').agg(r_mean=('r_mean','mean'),params=('parameters','mean'),wall=('training_wall_seconds','mean')).reset_index()
        fig,ax=plt.subplots(figsize=(6.8,4.8)); sc=ax.scatter(agg['params'],agg['r_mean'],c=agg['context_bins'],s=90)
        for _,rr in agg.iterrows(): ax.annotate(f"{int(rr.context_bins)} bins",(rr.params,rr.r_mean),xytext=(5,4),textcoords='offset points')
        ax.set_xlabel('Trainable parameters'); ax.set_ylabel('Mean session Pearson r'); ax.set_title('Accuracy vs model parameter count'); ax.grid(alpha=.25); fig.colorbar(sc,ax=ax,label='Context bins'); fig.tight_layout(); fig.savefig(fig_dir/'accuracy_parameter_tradeoff.png',dpi=220); plt.close(fig)
        heat=cdf.pivot_table(index=['subject','session'],columns='context_bins',values='r_mean')
        if len(heat):
            fig,ax=plt.subplots(figsize=(7.5,max(4.5,.32*len(heat)))); im=ax.imshow(heat.to_numpy(),aspect='auto',interpolation='nearest',vmin=-1,vmax=1); ax.set_xticks(range(len(heat.columns)),[str(x) for x in heat.columns]); ax.set_xticklabels([f'{x} bins' for x in heat.columns]); ax.set_yticks(range(len(heat)),[f'{a}/{b}' for a,b in heat.index]); ax.set_title('Session-level Pearson r by temporal context'); fig.colorbar(im,ax=ax,label='Pearson r'); fig.tight_layout(); fig.savefig(fig_dir/'session_context_heatmap.png',dpi=220); plt.close(fig)

    # Same-device accuracy/latency/complexity summaries (descriptive only; not deployment latency).
    pareto=ablation_df.groupby(['context_bins','channel_fraction'],dropna=False).agg(
        n_runs=('session','count'),n_sessions=('session','nunique'),r_mean=('r_mean','mean'),r_sd=('r_mean','std'),
        r2_mean=('r2_mean','mean'),mae_mean=('mae_mean','mean'),rmse_mean=('rmse_mean','mean'),
        parameters_mean=('parameters','mean'),parameter_mb_fp32_mean=('parameter_mb_fp32','mean'),
        kaggle_p50_ms=('kaggle_device_batch1_latency_p50_ms','mean'),kaggle_p95_ms=('kaggle_device_batch1_latency_p95_ms','mean'),
        kaggle_p99_ms=('kaggle_device_batch1_latency_p99_ms','mean'),kaggle_max_ms=('kaggle_device_batch1_latency_max_ms','mean')
    ).reset_index()
    pareto.to_csv(OUTPUT_ROOT/'tables'/'accuracy_latency_parameter_tradeoff.csv',index=False)
    if len(pareto):
        fig,ax=plt.subplots(figsize=(7.5,4.8))
        for _,rr in pareto.iterrows():
            label=f"{int(rr.context_bins)} bins / {int(rr.channel_fraction*100)}% channels"
            ax.scatter(rr.kaggle_p95_ms,rr.r_mean,s=55+20*np.log1p(max(rr.parameters_mean,0)),alpha=.8)
            ax.annotate(label,(rr.kaggle_p95_ms,rr.r_mean),xytext=(4,3),textcoords='offset points',fontsize=8)
        ax.set_xlabel('Kaggle device batch-1 P95 latency (ms; hardware-specific)'); ax.set_ylabel('Pearson r'); ax.set_title('Accuracy–latency trade-off (non-deployment measurement)'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(fig_dir/'accuracy_kaggle_latency_tradeoff.png',dpi=220); plt.close(fig)

    # Copy a plain-text reporting guide and reproducibility manifest.
    expected_context=len(sessions)*len(CONTEXT_BINS); expected_channel=len(sessions)*len(CHANNEL_FRACTIONS)*len(CHANNEL_SUBSET_SEEDS)
    final_run_keys=set()
    for _,r in ablation_df.iterrows(): final_run_keys.add((str(r.get('subject')),str(r.get('session')),int(r.get('context_bins',-1)),float(r.get('channel_fraction',-1)),str(r.get('subset_seed'))))
    context_completed=int(((ablation_df['channel_fraction']==1.0)&ablation_df['context_bins'].isin(CONTEXT_BINS)).sum())
    channel_completed=int((ablation_df['channel_fraction'].isin(CHANNEL_FRACTIONS)).sum())
    acceptance={
        'protocol':PROTOCOL,'phase':'Phase 5 — temporal-context and channel-reduction ablations',
        'phase2_sessions_found':len(sessions),'phase2_audit_pass':bool(audit_df['all_core_checks_pass'].all()),
        'expected_ablation_runs':int(total_expected),'completed_ablation_runs':int(len(ablation_df)),
        'expected_context_runs':int(expected_context),'completed_context_runs':context_completed,
        'expected_channel_subset_runs':int(expected_channel),'completed_channel_subset_runs':channel_completed,
        'ablation_failures_recorded':int(len(failures)),
        'existing_phase3_4_benchmark_audit_status':legacy_info.get('status','NOT_FOUND'),
        'all_planned_ablation_runs_completed':bool(len(ablation_df)>=total_expected and context_completed==expected_context and channel_completed==expected_channel),
        'interpretation_note':'No universal superiority claim is made; compare paired session-level metrics and CIs. Windows are not independent experimental units.',
        'deployment_note':'Latency values from Kaggle are not a substitute for local C++/ONNX sustained streaming benchmark.'
    }
    write_json(acceptance,OUTPUT_ROOT/'tables'/'phase5_acceptance.json')
    write_json({'created_utc':datetime.now(timezone.utc).isoformat(),'environment':env,'phase2_artifact_root':str(artifact_root),'sessions':[{'subject':s['subject'],'session':s['session'],'path':str(s['path'])} for s in sessions],'output_root':str(OUTPUT_ROOT),'configuration':{'context_bins':CONTEXT_BINS,'context_seconds':[x*BIN_SECONDS for x in CONTEXT_BINS],'channel_fractions':CHANNEL_FRACTIONS,'channel_subset_seeds':CHANNEL_SUBSET_SEEDS,'train_seed':TRAIN_SEED,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'batch_size':BATCH_SIZE,'tcn_sizes':list(TCN_SIZES),'kernel_size':KERNEL_SIZE,'dropout':DROPOUT,'protocol':PROTOCOL},'acceptance':acceptance},OUTPUT_ROOT/'reproducibility_manifest.json')
    guide=f"""# Phase 5 research experiment handoff\n\nProtocol: `{PROTOCOL}`\n\n- Sessions audited: {len(sessions)} / expected {EXPECTED_SESSIONS}\n- Context variants completed: {context_completed} / {expected_context}\n- Channel subset variants completed: {channel_completed} / {expected_channel}\n- Total completed: {len(ablation_df)} / {total_expected}\n- Existing Phase-3/4 audit: {legacy_info.get("status","NOT_FOUND")}\n\n## Primary tables\n\n- `tables/ablation_metrics.csv`: one row per trained ablation and session/subset seed; physical-unit predictive and temporal metrics, best epoch, training wall time, parameter count.\n- `tables/ablation_condition_summary.csv`: across-run summary (use session-level inference below rather than treating subset draws as independent sessions).\n- `tables/temporal_context_statistics.csv`: session-level bootstrap CIs and paired tests comparing shorter context with 64 bins.\n- `tables/channel_reduction_statistics.csv`: session-level CIs and paired tests versus all-channel 64-bin TCN.\n- `tables/channel_subset_seed_variability.csv`: variability across the three random channel subsets.\n- `tables/accuracy_latency_parameter_tradeoff.csv`: parameter count and same-Kaggle-device P50/P95/P99 latency by condition (not deployment evidence).\n- `tables/session_condition_metrics.csv` and `tables/matrix_*.csv`: per-session values and pivots.\n- `tables/baseline_diagnostics.csv`: train-mean baseline and oracle lag-1 diagnostic. The oracle lag-1 metric uses true prior test labels and is explicitly NOT deployable.\n- `tables/phase2_artifact_audit.csv`: shape, finite-value, metadata alignment, and trial leakage checks.\n- `tables/existing_benchmark_audit.json`: structural audit of prior `all_experiments.csv` if mounted.\n- `figures/*.png`: figures for paper analysis.\n- `predictions/*.npz`: physical and normalized test targets/predictions per ablation, if enabled.\n\n## Interpretation safeguards\n\n1. The context ablation retrains the TCN separately for each context length; it does not crop inputs from a 64-bin-trained model.\n2. Test metrics are computed only after best epoch selection on validation data. No test-set tuning is performed.\n3. Confidence intervals and paired tests operate at the session level; overlapping windows are not treated as independent samples.\n4. Channel-subset seeds quantify selection sensitivity; subsets are sampled within each session because channel identities/counts differ. This is not cross-session transfer validation.\n5. The target persistence diagnostic is an autocorrelation ceiling-style diagnostic, not a deployable decoder.\n6. Do not report Kaggle GPU training/inference times as local C++/ONNX deployment latency. Complete the controlled local runtime/stream benchmark separately.\n7. DANDI 000070 and additional dataset validation are out of scope here and should be described as future work.\n\nAcceptance: `{acceptance["all_planned_ablation_runs_completed"] and acceptance["phase2_audit_pass"]}`\n"""
    (OUTPUT_ROOT/'PHASE5_HANDOFF.md').write_text(guide)
    # Bundle outputs; avoid including raw mounted inputs or notebook checkpoints.
    elapsed=time.perf_counter()-started
    zip_path=Path('/kaggle/working/phase5_research_experiments_bundle.zip')
    summary={'elapsed_seconds':float(elapsed),'elapsed_hours':float(elapsed/3600),'output_root':str(OUTPUT_ROOT),'zip_path':str(zip_path),'acceptance':acceptance,'top_level_files':sorted([p.name for p in OUTPUT_ROOT.iterdir()])}
    write_json(summary,OUTPUT_ROOT/'run_summary.json')
    if zip_path.exists(): zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix('')),'zip',root_dir=OUTPUT_ROOT)
    print('\n'+'='*88+'\nPHASE 5 SUMMARY\n'+'='*88)
    print(json.dumps(acceptance,indent=2))
    print('Results directory:',OUTPUT_ROOT)
    print('Bundle:',zip_path)
    print('Elapsed hours:',round(elapsed/3600,2))
    print('If any runs are missing, inspect tables/ablation_failures.csv. Completed runs are cached by protocol/config and may be resumed in the same persistent output directory.')
    return acceptance

# Default executes the full planned ablation matrix.
RUN_MAIN_PIPELINE = True
if RUN_MAIN_PIPELINE:
    PHASE5_ACCEPTANCE = main()
