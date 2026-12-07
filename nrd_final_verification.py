#!/usr/bin/env python3
"""Non-destructive final verification for the Neural Decoder research repository.
Run from the repository root: python nrd_final_verification.py
Writes a timestamped evidence bundle under results/final_verification_<timestamp>/.
Does not edit manuscript files, retrain models, or overwrite previous result directories.
"""
from __future__ import annotations
import ast, csv, hashlib, importlib, json, os, platform, re, shutil, subprocess, sys, time, traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path.cwd().resolve()
STAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT = ROOT / 'results' / f'final_verification_{STAMP}'
OUT.mkdir(parents=True, exist_ok=False)
REPORT: list[str] = []
CHECKS: list[tuple[str,str,str]] = []

def add(name: str, status: str, detail: str=''):
    CHECKS.append((name, status, detail.replace('\n',' ')[:900]))
    print(f'[{status:5}] {name}: {detail}')

def section(s: str):
    REPORT.append('\n## ' + s + '\n')

def save_text(name: str, text: str):
    (OUT/name).write_text(text, encoding='utf-8')

def run(cmd: list[str], timeout: int=180) -> tuple[int,str]:
    try:
        p = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, p.stdout
    except Exception as e:
        return 999, f'{type(e).__name__}: {e}'

def sha256(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

REPORT += [f'# Final verification report\n\nGenerated: {datetime.now().isoformat(timespec="seconds")}\n\nRepository: `{ROOT}`\n\nThis report is a verification snapshot, not proof of scientific validity by itself. A `PASS` means only the stated check passed.\n']

# 0. Repo identity and git state
section('Repository and version control')
rc, out = run(['git','rev-parse','--show-toplevel'])
if rc == 0 and Path(out.strip()).resolve() == ROOT:
    add('Git root matches current repository','PASS',out.strip())
else:
    add('Git root matches current repository','FAIL',out.strip() or 'Not a Git repository / wrong root')
REPORT.append(f'```text\n{out}\n```\n')
rc, out = run(['git','status','--short','--branch'])
add('Git status available','PASS' if rc==0 else 'WARN',out.strip())
REPORT.append(f'```text\n{out}\n```\n')
rc, out = run(['git','log','-1','--format=%H%n%s'])
REPORT.append(f'Latest commit:\n```text\n{out}\n```\n')

# 1. Python environment
section('Runtime environment')
REPORT.append(f'- Python: `{sys.version.split()[0]}`\n- Platform: `{platform.platform()}`\n- Processor: `{platform.processor()}`\n')
mods=['numpy','pandas','scipy','sklearn','torch','onnx','onnxruntime','pynwb','h5py']
vers=[]
for m in mods:
    try:
        x=importlib.import_module(m)
        vers.append(f'{m}: {getattr(x,"__version__","installed")}')
        add(f'Python package {m}','PASS',vers[-1])
    except Exception as e:
        vers.append(f'{m}: NOT AVAILABLE ({type(e).__name__}: {e})')
        add(f'Python package {m}','WARN',vers[-1])
REPORT.append('```text\n'+'\n'.join(vers)+'\n```\n')
rc,out=run([sys.executable,'-m','pip','check'],timeout=120)
add('pip dependency consistency','PASS' if rc==0 else 'WARN',out.strip() or f'exit={rc}')
REPORT.append(f'```text\n{out}\n```\n')

# 2. Python code, notebooks, JSON, CSV artifacts
section('Source and artifact integrity')
py_files=list((ROOT/'scripts').rglob('*.py')) if (ROOT/'scripts').exists() else []
py_files += list((ROOT/'export').rglob('*.py')) if (ROOT/'export').exists() else []
py_files += list((ROOT/'create_paper_artifacts.py').parent.glob('create_paper_artifacts.py')) if (ROOT/'create_paper_artifacts.py').exists() else []
syntax_errors=[]
for p in sorted(set(py_files)):
    try: ast.parse(p.read_text(encoding='utf-8',errors='replace'),filename=str(p))
    except Exception as e: syntax_errors.append(f'{p}: {e}')
add('Python AST syntax', 'PASS' if not syntax_errors else 'FAIL', f'{len(set(py_files))} files checked; '+('; '.join(syntax_errors[:5]) if syntax_errors else 'no syntax errors'))
if syntax_errors: save_text('python_syntax_errors.txt','\n'.join(syntax_errors))

notebooks=list((ROOT/'notebooks').rglob('*.ipynb')) if (ROOT/'notebooks').exists() else []
nb_errors=[]
for p in notebooks:
    try:
        d=json.loads(p.read_text(encoding='utf-8'))
        if not isinstance(d.get('cells'),list): raise ValueError('missing cells list')
    except Exception as e: nb_errors.append(f'{p}: {e}')
add('Notebook JSON validity','PASS' if notebooks and not nb_errors else ('WARN' if not notebooks else 'FAIL'),f'{len(notebooks)} notebooks checked; '+('; '.join(nb_errors[:5]) if nb_errors else 'valid'))
if nb_errors: save_text('notebook_errors.txt','\n'.join(nb_errors))

json_files=[p for p in ROOT.rglob('*.json') if '.git' not in p.parts and not any(x in p.parts for x in ['build','venv','.venv'])]
json_errors=[]
for p in json_files:
    try: json.loads(p.read_text(encoding='utf-8'))
    except Exception as e: json_errors.append(f'{p.relative_to(ROOT)}: {e}')
add('JSON validity','PASS' if not json_errors else 'FAIL',f'{len(json_files)} JSON files checked; '+('; '.join(json_errors[:8]) if json_errors else 'valid'))
if json_errors: save_text('json_errors.txt','\n'.join(json_errors))

# CSV schema inventory (never infer stats from ambiguous columns)
csv_files=[p for p in ROOT.rglob('*.csv') if '.git' not in p.parts and not any(x in p.parts for x in ['build','venv','.venv'])]
csv_lines=[]
for p in sorted(csv_files):
    try:
        with p.open(newline='',encoding='utf-8-sig',errors='replace') as f:
            r=csv.reader(f); head=next(r,[]); n=sum(1 for _ in r)
        csv_lines.append(f'{p.relative_to(ROOT)} | rows={n} | columns={head}')
    except Exception as e: csv_lines.append(f'{p.relative_to(ROOT)} | READ_ERROR: {e}')
save_text('csv_inventory.txt','\n'.join(csv_lines))
add('CSV inventory generated','PASS',f'{len(csv_files)} CSV files; see csv_inventory.txt')

# 3. Paper asset completeness based on references in main.tex
section('Manuscript asset completeness (no manuscript edits)')
maintex=ROOT/'paper_artifacts'/'main.tex'
missing=[]; refs=[]
if maintex.exists():
    tex=maintex.read_text(encoding='utf-8',errors='replace')
    for m in re.finditer(r'\\(?:includegraphics|input|include)\s*(?:\[[^]]*\])?\s*\{([^}]+)\}',tex):
        raw=m.group(1).strip()
        q=(ROOT/'paper_artifacts'/raw)
        candidates=[q]
        if not q.suffix: candidates += [q.with_suffix(s) for s in ['.pdf','.png','.tif','.jpg','.tex']]
        found=next((x for x in candidates if x.exists()),None)
        refs.append((raw,str(found.relative_to(ROOT)) if found else 'MISSING'))
        if not found: missing.append(raw)
    save_text('manuscript_asset_references.txt','\n'.join(f'{a} -> {b}' for a,b in refs))
    add('LaTeX referenced assets','PASS' if refs and not missing else ('WARN' if not refs else 'FAIL'),f'{len(refs)} references; missing={missing}')
else:
    add('LaTeX source present','FAIL','paper_artifacts/main.tex not found')
figs=list((ROOT/'paper_artifacts'/'figures').glob('*')) if (ROOT/'paper_artifacts'/'figures').exists() else []
tables=list((ROOT/'paper_artifacts'/'tables').glob('*')) if (ROOT/'paper_artifacts'/'tables').exists() else []
add('Paper figures present','PASS' if figs else 'FAIL',f'{len(figs)} files')
add('Paper tables present','PASS' if tables else 'FAIL',f'{len(tables)} files')
placeholders=[]
if maintex.exists():
    for i,line in enumerate(maintex.read_text(encoding='utf-8',errors='replace').splitlines(),1):
        if re.search(r'(TODO|FIXME|YOUR[_ ]EMAIL|example\.com|\[INSERT|TBD)',line,re.I): placeholders.append(f'main.tex:{i}: {line.strip()}')
    save_text('manuscript_placeholder_hits.txt','\n'.join(placeholders) if placeholders else 'No common placeholder tokens found.')
    add('Common manuscript placeholders','WARN' if placeholders else 'PASS',f'{len(placeholders)} hits; inspect manuscript_placeholder_hits.txt')

# 4. Deployment model and ONNX reference test
section('Deployment artifact and ONNX inference check')
manifest=ROOT/'deployment'/'deployment_manifest.json'
if manifest.exists():
    try:
        md=json.loads(manifest.read_text(encoding='utf-8'))
        save_text('deployment_manifest_pretty.json',json.dumps(md,indent=2))
        add('Deployment manifest JSON','PASS','parsed')
    except Exception as e: add('Deployment manifest JSON','FAIL',str(e))
else: add('Deployment manifest present','FAIL','deployment/deployment_manifest.json missing')
for rel in ['deployment/model/tcn_v1.onnx','deployment/model/tcn_v1.pt','deployment/golden/stream_windows_counts.npy','deployment/golden/stream_reference_prediction.npy','deployment/stats/neural_mu.bin','deployment/stats/neural_sigma.bin','deployment/stats/velocity_mu.bin','deployment/stats/velocity_sigma.bin']:
    p=ROOT/rel
    add(f'Artifact {rel}','PASS' if p.is_file() and p.stat().st_size>0 else 'FAIL',f'{p.stat().st_size} bytes' if p.exists() else 'missing')

onnx_report=[]
try:
    import numpy as np
    import onnxruntime as ort
    model=ROOT/'deployment/model/tcn_v1.onnx'
    if model.exists():
        sess=ort.InferenceSession(str(model),providers=['CPUExecutionProvider'])
        ins=sess.get_inputs(); outs=sess.get_outputs()
        onnx_report.append('providers='+str(sess.get_providers()))
        onnx_report.append('inputs='+str([(x.name,x.shape,x.type) for x in ins]))
        onnx_report.append('outputs='+str([(x.name,x.shape,x.type) for x in outs]))
        add('ONNX Runtime session creation','PASS','; '.join(onnx_report))
        # Try to reproduce stored Python reference from recorded input windows, without using labels.
        xfile=ROOT/'deployment/golden/stream_windows_counts.npy'
        yfile=ROOT/'deployment/golden/stream_reference_prediction.npy'
        if xfile.exists() and yfile.exists() and len(ins)==1 and len(outs)>=1:
            X=np.load(xfile,allow_pickle=False)
            Y=np.load(yfile,allow_pickle=False)
            mu=np.fromfile(ROOT/'deployment/stats/neural_mu.bin',dtype=np.float32)
            sig=np.fromfile(ROOT/'deployment/stats/neural_sigma.bin',dtype=np.float32)
            vmup=ROOT/'deployment/stats/velocity_mu.bin'; vsigp=ROOT/'deployment/stats/velocity_sigma.bin'
            vmu=np.fromfile(vmup,dtype=np.float32) if vmup.exists() else np.array([],dtype=np.float32)
            vsig=np.fromfile(vsigp,dtype=np.float32) if vsigp.exists() else np.array([],dtype=np.float32)
            if X.ndim==3 and mu.size==X.shape[-1] and sig.size==X.shape[-1] and np.all(np.isfinite(sig)) and np.all(sig!=0):
                Xn=(X.astype(np.float32)-mu.reshape(1,1,-1))/sig.reshape(1,1,-1)
                ishape=ins[0].shape
                # Resolve expected channel/time order from fixed ONNX dimensions where possible.
                fixed=[v if isinstance(v,int) else None for v in ishape]
                candidates=[]
                layouts=[Xn, np.transpose(Xn,(0,2,1))]
                for a in layouts:
                    if len(fixed)==3:
                        # Trim to expected static time/channel dimensions if they are unambiguous.
                        arr=a
                        if fixed[1] is not None and fixed[2] is not None:
                            if arr.shape[1:] != (fixed[1],fixed[2]): continue
                        candidates.append(arr)
                    elif len(fixed)==2:
                        candidates.append(a.reshape(a.shape[0],-1))
                # Evaluate a manageable first batch, then compare stored aligned reference.
                tested=False
                for arr in candidates:
                    arr=arr.astype(np.float32,copy=False)
                    try:
                        pred=sess.run(None,{ins[0].name:arr})[0]
                        pred=np.asarray(pred)
                        ref=np.asarray(Y)
                        if pred.shape != ref.shape:
                            if pred.size==ref.size: ref=ref.reshape(pred.shape)
                            else:
                                onnx_report.append(f'output shape mismatch: got {pred.shape}, stored reference {Y.shape}')
                                continue
                        comparisons=[('raw_output',pred,ref)]
                        if vmu.size and vsig.size and pred.shape[-1]==vmu.size==vsig.size:
                            comparisons.append(('physical_output',pred*vsig.reshape(1,-1)+vmu.reshape(1,-1),ref))
                        for label,a,b in comparisons:
                            err=np.abs(a-b)
                            maxe=float(np.max(err)); meane=float(np.mean(err))
                            onnx_report.append(f'{label}: max_abs_error={maxe:.9g}, mean_abs_error={meane:.9g}')
                            if np.all(np.isfinite(pred)) and maxe<=1e-4:
                                add('ONNX vs stored golden prediction','PASS',f'{label}; max_abs_error={maxe:.3g}; mean={meane:.3g}; shape={pred.shape}')
                                tested=True; break
                        if tested: break
                    except Exception as e: onnx_report.append(f'candidate {arr.shape} failed: {type(e).__name__}: {e}')
                if not tested:
                    add('ONNX vs stored golden prediction','WARN','Inference was attempted, but stored reference equivalence was not established. Inspect onnx_golden_test.txt; do not claim equivalence.')
            else:
                add('ONNX vs stored golden prediction','WARN',f'Cannot infer normalization shape: X={getattr(X,"shape",None)}, mu={mu.size}, sigma={sig.size}')
        else:
            add('ONNX vs stored golden prediction','WARN','Missing golden arrays, or ONNX input count is not one; inspect interface')
    else: add('ONNX Runtime session creation','FAIL','ONNX model missing')
except ImportError as e:
    add('ONNX Runtime verification','WARN',f'package unavailable: {e}')
except Exception as e:
    add('ONNX Runtime verification','FAIL',f'{type(e).__name__}: {e}')
if onnx_report: save_text('onnx_golden_test.txt','\n'.join(onnx_report))

# 5. C++ executable / shared library availability / quick rebuild
section('C++ deployment build and linkage')
exe=ROOT/'cpp/build_phase8/nrd_stream_server'
if exe.exists():
    add('C++ stream server executable','PASS',f'{exe.stat().st_size} bytes')
    rc,out=run(['ldd',str(exe)],timeout=30)
    missing_lib='not found' in out
    add('C++ dynamic library resolution','FAIL' if missing_lib or rc not in (0,) else 'PASS',out.strip()[:800])
    REPORT.append(f'```text\n{out}\n```\n')
else: add('C++ stream server executable','FAIL','cpp/build_phase8/nrd_stream_server missing')
if (ROOT/'cpp/build_phase8/CMakeCache.txt').exists():
    rc,out=run(['cmake','--build','cpp/build_phase8','--parallel','2'],timeout=240)
    add('C++ CMake rebuild','PASS' if rc==0 else 'FAIL',out.strip()[-800:])
    REPORT.append(f'```text\n{out[-3000:]}\n```\n')
else: add('C++ CMake rebuild','WARN','No existing CMake cache; build not attempted')

# 6. NWB metadata audit: read metadata and sample target-like TimeSeries only
section('Raw NWB target-unit provenance audit')
parent=ROOT.parent
candidate_roots=[]
if os.environ.get('NRD_RAW_ROOT'): candidate_roots.append(Path(os.environ['NRD_RAW_ROOT']).expanduser())
candidate_roots += [parent/'phase-2-datapipeline-outputs/neural_decoder/raw/000404', parent/'phase-2-datapipeline-outputs/raw/000404', parent/'raw/000404']
rawroot=next((x for x in candidate_roots if x.exists()),None)
if rawroot:
    nwb_files=sorted(rawroot.rglob('*.nwb'))
    add('Raw NWB dataset location','PASS',f'{rawroot}; files={len(nwb_files)}')
    try:
        from pynwb import NWBHDF5IO
        rows=[]; errs=[]
        for fp in nwb_files:
            try:
                with NWBHDF5IO(str(fp),'r',load_namespaces=True) as io:
                    nwb=io.read()
                    for obj in nwb.objects.values():
                        if not (hasattr(obj,'data') and hasattr(obj,'unit')): continue
                        try:
                            shp=tuple(obj.data.shape) if hasattr(obj.data,'shape') else None
                            name=str(getattr(obj,'name',''))
                            desc=str(getattr(obj,'description','')).replace('\n',' ')[:240]
                            unit=str(getattr(obj,'unit',''))
                            conv=float(getattr(obj,'conversion',1.0))
                            off=float(getattr(obj,'offset',0.0))
                            rate=getattr(obj,'rate',None)
                            starting=getattr(obj,'starting_time',None)
                            # Bounded sample only; stored data * conversion + offset per NWB semantics.
                            sample_min=sample_max=effective_min=effective_max=''
                            try:
                                if shp and shp[0]>0:
                                    n=min(int(shp[0]),10000)
                                    a=np.asarray(obj.data[:n],dtype=np.float64)
                                    finite=a[np.isfinite(a)]
                                    if finite.size:
                                        sample_min=float(np.min(finite)); sample_max=float(np.max(finite))
                                        eff=finite*conv+off
                                        effective_min=float(np.min(eff)); effective_max=float(np.max(eff))
                            except Exception: pass
                            rows.append([fp.name,name,type(obj).__name__,unit,conv,off,rate,starting,str(shp),desc,sample_min,sample_max,effective_min,effective_max])
                        except Exception as e: errs.append(f'{fp.name}/{getattr(obj,"name","?")}: {e}')
            except Exception as e: errs.append(f'{fp.name}: {type(e).__name__}: {e}')
        cols=['file','series_name','series_type','unit','conversion','offset','rate','starting_time','data_shape','description','sampled_stored_min','sampled_stored_max','sampled_effective_min','sampled_effective_max']
        with (OUT/'nwb_timeseries_metadata.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(cols); w.writerows(rows)
        target=[r for r in rows if re.search(r'cursor|position|velocity|target|kinematic',str(r[1])+' '+str(r[9]),re.I)]
        with (OUT/'nwb_target_candidate_series.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(cols); w.writerows(target)
        add('NWB TimeSeries metadata extraction','PASS' if rows else 'WARN',f'{len(nwb_files)} files; {len(rows)} series; target-like={len(target)}; see nwb_target_candidate_series.csv')
        if errs: save_text('nwb_read_errors.txt','\n'.join(errs))
        # A unit audit is only complete when every session's actual target series is identified by the researcher.
        add('Physical target-unit interpretation','MANUAL', 'Inspect nwb_target_candidate_series.csv and trace the exact selected series into preprocessing. This script does not guess which series generated labels.')
    except ImportError:
        add('NWB metadata extraction','WARN','pynwb not installed. Install with: python -m pip install pynwb')
else:
    add('Raw NWB dataset location','WARN','Not found at expected parent paths. Set NRD_RAW_ROOT=/absolute/path/to/000404')

# 7. Config/training provenance extraction
section('Training and preprocessing configuration evidence')
patterns=re.compile(r'optimizer|learning[_ ]?rate|\blr\b|batch[_ ]?size|epochs?|patience|early.?stopp|loss|dropout|weight[_ ]?decay|hidden|dilation|kernel|seed|train.*split|validation|normaliz|sampling.?rate|bin.?size|conversion|offset|unit',re.I)
search_roots=[ROOT/'configs',ROOT/'scripts',ROOT/'src',ROOT/'export',ROOT/'notebooks',ROOT/'paper_artifacts',parent/'phase-2-datapipeline-outputs/neural_decoder',parent/'phase-3-4-models-outpus/phase3_4_benchmark_final',parent/'kaggle_upload/neural-decoder-phase3-4-results',parent/'phase5_research_experiments_bundle',parent/'project-1-phase-2-dandi-000404-data-pipeline.ipynb',parent/'phase3_4_FINAL_ready_to_commit.ipynb',parent/'phase5_research_experiments_single_cell.ipynb']
hits=[]
for base in search_roots:
    if not base.exists(): continue
    for p in ([base] if base.is_file() else base.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.py','.json','.yaml','.yml','.toml','.ini','.ipynb','.md','.txt','.csv'}: continue
        if any(x in p.parts for x in ['.git','build','venv','.venv','predictions','runs']): continue
        try:
            txt=p.read_text(encoding='utf-8',errors='replace')
            for i,line in enumerate(txt.splitlines(),1):
                if patterns.search(line):
                    hits.append(f'{p}\t{i}\t{line.strip()[:500]}')
        except Exception: pass
save_text('training_preprocessing_config_hits.txt','\n'.join(hits))
add('Training/config evidence index','PASS' if hits else 'WARN',f'{len(hits)} matching lines indexed; inspect training_preprocessing_config_hits.txt')

# 8. System / stream evidence inventory
section('Existing Phase 8 evidence inventory')
phase8=ROOT/'results'/'phase8'
if phase8.exists():
    entries=[]
    for p in sorted(phase8.rglob('*')):
        if p.is_file(): entries.append(f'{p.relative_to(ROOT)} | {p.stat().st_size} bytes | sha256={sha256(p)}')
    save_text('phase8_artifact_hashes.txt','\n'.join(entries))
    add('Phase 8 artifacts present','PASS',f'{len(entries)} files inventoried with SHA-256')
else: add('Phase 8 artifacts present','WARN','results/phase8 not found')

# 9. Summary with explicit caveats
section('Verification result summary')
counts={s:sum(1 for _,st,_ in CHECKS if st==s) for s in ['PASS','WARN','FAIL','MANUAL']}
REPORT.append('| Status | Count |\n|---|---:|\n')
for s,n in counts.items(): REPORT.append(f'| {s} | {n} |\n')
REPORT.append('\n| Check | Status | Detail |\n|---|---|---|\n')
for name,status,detail in CHECKS:
    REPORT.append(f'| {name.replace("|","/")} | {status} | {detail.replace("|","/")} |\n')
REPORT.append('''\n## Mandatory interpretation before manuscript use\n
1. Do not treat this script's `PASS` as proof of data split integrity, absence of leakage, or correct scientific interpretation.
2. The NWB audit extracts metadata and bounded samples. A human must identify the exact target series used by the Phase 2 pipeline and verify the transformation into the model's target labels for every session.
3. The ONNX check only passes equivalence when the inferred preprocessing and output scaling match the stored reference within tolerance. A `WARN` is not equivalence evidence.
4. Session is the repeated-measures unit for the 13-session benchmark, not each model run/window. There are only two animals; do not make broad population-level claims from 13 nested sessions.
5. Do not claim cross-session or cross-subject generalization: the described experiment trains session-specific models.
6. Do not report a fresh latency figure from this audit. Use a separately logged benchmark with hardware, timing boundary, warm-up, sample count, and percentile calculation specified.
''')
(OUT/'FINAL_VERIFICATION_REPORT.md').write_text(''.join(REPORT),encoding='utf-8')
with (OUT/'checks.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['check','status','detail']); w.writerows(CHECKS)
print('\n'+'='*72)
print('FINAL VERIFICATION BUNDLE:',OUT)
print('SUMMARY:',counts)
print('REPORT:',OUT/'FINAL_VERIFICATION_REPORT.md')
print('No manuscript files were modified.')
print('='*72)
