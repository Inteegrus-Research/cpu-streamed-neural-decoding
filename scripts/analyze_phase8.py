#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np

def corr(a,b):
    a=np.asarray(a)-np.mean(a); b=np.asarray(b)-np.mean(b); d=np.sqrt(np.sum(a*a)*np.sum(b*b)); return float(np.sum(a*b)/d) if d>1e-12 else np.nan

def r2(y,p):
    ss=np.sum((y-p)**2); st=np.sum((y-y.mean(axis=0,keepdims=True))**2); return float(1-ss/st) if st>1e-12 else np.nan

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--log',type=Path,default=Path('results/phase8/stream_log.csv')); ap.add_argument('--order',type=Path,default=Path('results/phase8/stream_source_order.npy')); ap.add_argument('--truth',type=Path,default=Path('deployment/golden/stream_true_velocity.npy')); ap.add_argument('--reference',type=Path,default=Path('deployment/golden/stream_reference_prediction.npy')); ap.add_argument('--deadline-us',type=float,default=20000.0); a=ap.parse_args()
    rows=list(csv.DictReader(a.log.open()));
    if not rows:raise SystemExit('No runtime rows found.')
    obs_seq=np.asarray([int(r['replay_seq']) for r in rows],dtype=np.int64); obs_src=np.asarray([int(r['source_index']) for r in rows],dtype=np.int64); infer=np.asarray([float(r['inference_us']) for r in rows]); total=np.asarray([float(r['total_us']) for r in rows]); pred=np.asarray([[float(r['vx']),float(r['vy'])] for r in rows])
    expected_src=np.load(a.order).astype(np.int64).reshape(-1); expected_seq=np.arange(len(expected_src),dtype=np.int64)
    order_ok=np.array_equal(obs_seq,expected_seq) and np.array_equal(obs_src,expected_src)
    truth=np.load(a.truth); ref=np.load(a.reference); t=truth[obs_src]; py=ref[obs_src]
    dup=len(obs_seq)-len(np.unique(obs_seq)); misses=int(np.count_nonzero(obs_seq[1:]!=obs_seq[:-1]+1)) if len(obs_seq)>1 else 0
    summary={'packets':len(rows),'expected_packets':len(expected_src),'source_order_exact':bool(order_ok),'duplicate_sequences':int(dup),'sequence_breaks':misses,'deadline_us':a.deadline_us,'deadline_misses':int(np.count_nonzero(total>a.deadline_us)),
      'inference_us':{'p50':float(np.percentile(infer,50)),'p95':float(np.percentile(infer,95)),'p99':float(np.percentile(infer,99)),'p999':float(np.percentile(infer,99.9)),'max':float(np.max(infer))},
      'end_to_end_us':{'p50':float(np.percentile(total,50)),'p95':float(np.percentile(total,95)),'p99':float(np.percentile(total,99)),'p999':float(np.percentile(total,99.9)),'max':float(np.max(total))},
      'accuracy_vs_ground_truth':{'mean_axis_r':float(np.mean([corr(t[:,0],pred[:,0]),corr(t[:,1],pred[:,1])])),'R2':r2(t,pred),'RMSE':float(np.sqrt(np.mean((t-pred)**2)))},
      'cpp_vs_python_reference':{'max_abs':float(np.max(np.abs(py-pred))),'RMSE':float(np.sqrt(np.mean((py-pred)**2)))}}
    out=a.log.with_name('phase8_summary.json'); out.write_text(json.dumps(summary,indent=2));
    print('PHASE 8 FINAL ACCEPTANCE\n------------------------'); print(f"packets             : {summary['packets']}"); print(f"expected packets    : {summary['expected_packets']}"); print(f"source order exact  : {summary['source_order_exact']}"); print(f"duplicates          : {summary['duplicate_sequences']}"); print(f"sequence breaks     : {summary['sequence_breaks']}"); print(f"deadline misses     : {summary['deadline_misses']}"); print(f"inference P50       : {summary['inference_us']['p50']:.3f} us"); print(f"inference P99       : {summary['inference_us']['p99']:.3f} us"); print(f"E2E P50             : {summary['end_to_end_us']['p50']:.3f} us"); print(f"E2E P99             : {summary['end_to_end_us']['p99']:.3f} us"); print(f"E2E max             : {summary['end_to_end_us']['max']:.3f} us"); print(f"stream mean axis r  : {summary['accuracy_vs_ground_truth']['mean_axis_r']:.6f}"); print(f"stream R2           : {summary['accuracy_vs_ground_truth']['R2']:.6f}"); print(f"stream RMSE         : {summary['accuracy_vs_ground_truth']['RMSE']:.6f}"); print(f"C++ vs Python max   : {summary['cpp_vs_python_reference']['max_abs']:.9g}"); print(f"C++ vs Python RMSE  : {summary['cpp_vs_python_reference']['RMSE']:.9g}")
    ok=(summary['packets']==summary['expected_packets'] and summary['source_order_exact'] and summary['duplicate_sequences']==0 and summary['deadline_misses']==0 and summary['cpp_vs_python_reference']['max_abs']<1e-4)
    print('\n✓ PHASE 8 PASS' if ok else '\n✗ PHASE 8 NEEDS REVIEW'); print(f'summary: {out}')
if __name__=='__main__':main()
