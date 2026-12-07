#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np


def load_json(p: Path):
    try: return json.loads(p.read_text()) if p.is_file() else None
    except Exception as e: return {"read_error": str(e), "path": str(p)}


def read_csv_rows(p: Path):
    try:
        with p.open(newline="") as f: return list(csv.DictReader(f))
    except Exception: return []


def first_number(d, paths):
    for path in paths:
        cur = d
        try:
            for part in path.split("."): cur = cur[part]
            if isinstance(cur, (int, float)): return cur
        except Exception: pass
    return None


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--run-dir',type=Path,required=True)
    a=ap.parse_args(); root=a.root.resolve(); run=a.run_dir.resolve()
    runtime=load_json(run/'runtime/runtime_benchmark_summary.json') or {}
    stream=load_json(run/'streaming/streaming_benchmark_summary.json') or {}
    phase8=load_json(run/'streaming/server_workdir/results/phase8/phase8_summary.json') or {}
    phase5=load_json(root/'results/phase5/tables/phase5_acceptance.json')
    if phase5 is None: phase5=load_json(root/'results/phase5/run_summary.json')
    p5metrics=read_csv_rows(root/'results/phase5/tables/ablation_metrics.csv')
    p534=read_csv_rows(root/'results/phase5/tables/existing_all_experiments.csv')
    if not p534:
        p534=read_csv_rows(root/'research_data/phase3_4_benchmark/all_experiments.csv')
    integrity=stream.get('integrity',{}) if isinstance(stream,dict) else {}
    parity=runtime.get('equivalence',{}) if isinstance(runtime,dict) else {}
    benches=runtime.get('benchmarks',{}) if isinstance(runtime,dict) else {}
    modes=[]
    for mode,record in benches.items():
        lat=record.get('latency_us',{})
        modes.append({'mode':mode,'n':record.get('n'),'p50_us':lat.get('p50'),'p95_us':lat.get('p95'),
                      'p99_us':lat.get('p99'),'p99_9_us':lat.get('p99_9'),'max_us':lat.get('max'),
                      'wall_throughput_calls_s':record.get('wall_throughput_calls_s'),
                      'deadline_misses':record.get('deadline_misses')})
    if modes:
        with (run/'paper_ready_runtime_table.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(modes[0].keys())); w.writeheader(); w.writerows(modes)
    stream_modes=[]
    for name,key in [('C++ ONNX model inference','inference_latency_us'),('UDP send to inference completion','send_to_inference_completion_us')]:
        r=stream.get(key,{}) if isinstance(stream,dict) else {}
        stream_modes.append({'measurement':name,'n':r.get('n'),'mean_us':r.get('mean'),'p50_us':r.get('p50'),
          'p95_us':r.get('p95'),'p99_us':r.get('p99'),'p99_9_us':r.get('p99_9'),'max_us':r.get('max'),
          'deadline_misses':integrity.get('deadline_misses') if key=='send_to_inference_completion_us' else ''})
    if stream_modes:
        with (run/'paper_ready_streaming_table.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(stream_modes[0].keys())); w.writeheader(); w.writerows(stream_modes)

    # Acceptance values are observations, not a blanket paper-ready guarantee.
    report={
      'generated_local':time.strftime('%Y-%m-%d %H:%M:%S%z'), 'platform':platform.platform(),
      'run_directory':str(run), 'phase5_acceptance_source':phase5,
      'phase5_ablation_metric_rows':len(p5metrics), 'phase3_4_experiment_rows_visible':len(p534),
      'pytorch_onnx_equivalence':parity,
      'streaming_integrity':integrity,
      'streaming_cpp_vs_reference':stream.get('cpp_vs_saved_python_reference',{}) if isinstance(stream,dict) else {},
      'legacy_phase8_analyzer':phase8,
      'runtime_modes':modes,
      'stream_period_jitter':stream.get('server_period_jitter',{}) if isinstance(stream,dict) else {},
      'sender_pacing':stream.get('sender_pacing',{}) if isinstance(stream,dict) else {},
      'resource_usage':stream.get('resource_usage_samples',{}) if isinstance(stream,dict) else {},
      'limitations':[
        'CPU timing is hardware/OS/build specific; this report is not a hardware-independent latency guarantee.',
        'UDP localhost replay is not a remote transport or clinical/implant timing test.',
        'Repeated replay windows in the 10-minute load test are not independent validation observations.',
        'External dataset validation and cross-subject/session generalization were not evaluated in this run.',
        'Report actual latency/deadline misses including failures; do not describe the system as real-time safe solely because mean latency is low.'
      ]
    }
    (run/'final_benchmark_manifest.json').write_text(json.dumps(report,indent=2,default=str))
    lines=[]
    lines += ['# Final local systems benchmark report','',f'- Run directory: `{run}`',f'- Generated: {report["generated_local"]}','']
    lines += ['## Numerical equivalence','',
      f'- PyTorch vs ONNX max absolute normalized-output error: `{parity.get("normalized_output_max_abs_error")}`',
      f'- PyTorch vs ONNX normalized-output RMSE: `{parity.get("normalized_output_rmse")}`',
      f'- Equivalence pass: `{parity.get("pass")}`','']
    lines += ['## Local single-sample CPU latency','',
      '| Mode | P50 (µs) | P95 (µs) | P99 (µs) | P99.9 (µs) | Max (µs) | Throughput (calls/s) |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for m in modes:
        lines.append('| {mode} | {p50_us} | {p95_us} | {p99_us} | {p99_9_us} | {max_us} | {wall_throughput_calls_s} |'.format(**{k:(f'{v:.3f}' if isinstance(v,(int,float)) else (v or 'NA')) for k,v in m.items()}))
    lines += ['', '## Paced 50-Hz C++/ONNX UDP replay', '',
      f'- Requested/observed inference rows: `{integrity.get("expected_cycles")}` / `{integrity.get("observed_output_rows")}`',
      f'- Sequence contiguous / source order exact: `{integrity.get("sequence_contiguous")}` / `{integrity.get("source_order_matches")}`',
      f'- Missing outputs / extra outputs: `{integrity.get("outputs_missing")}` / `{integrity.get("outputs_extra")}`',
      f'- Deadline misses over {integrity.get("deadline_us")} µs: `{integrity.get("deadline_misses")}`',
      f'- Inference p50/p95/p99/p99.9/max (µs): `{stream.get("inference_latency_us",{}).get("p50")}` / `{stream.get("inference_latency_us",{}).get("p95")}` / `{stream.get("inference_latency_us",{}).get("p99")}` / `{stream.get("inference_latency_us",{}).get("p99_9")}` / `{stream.get("inference_latency_us",{}).get("max")}`',
      f'- Send-to-inference-completion p50/p95/p99/p99.9/max (µs): `{stream.get("send_to_inference_completion_us",{}).get("p50")}` / `{stream.get("send_to_inference_completion_us",{}).get("p95")}` / `{stream.get("send_to_inference_completion_us",{}).get("p99")}` / `{stream.get("send_to_inference_completion_us",{}).get("p99_9")}` / `{stream.get("send_to_inference_completion_us",{}).get("max")}`',
      f'- Observed inferences/s: `{stream.get("environment",{}).get("observed_inferences_per_wall_second")}`',
      f'- CPU/OS completion-period jitter summary: see `streaming_benchmark_summary.json` and `resource_usage_samples.csv`.', '',
      '## Interpretation cautions', '']
    lines += [f'- {x}' for x in report['limitations']]
    lines += ['', '## Main artifacts', '',
      '- `runtime/runtime_benchmark_summary.json` and `runtime/latency_samples.csv`',
      '- `streaming/streaming_benchmark_summary.json`',
      '- `streaming/stream_log.csv`, `streaming/sender_timing.csv`, `streaming/resource_usage_samples.csv`',
      '- `paper_ready_runtime_table.csv`, `paper_ready_streaming_table.csv`, `final_benchmark_manifest.json`',
      '- Legacy Phase 8 analyzer output: `streaming/server_workdir/results/phase8/phase8_summary.json`', '']
    (run/'SYSTEMS_BENCHMARK_REPORT.md').write_text('\n'.join(lines))
    print(f"Wrote {run/'SYSTEMS_BENCHMARK_REPORT.md'}")
    print(f"Wrote {run/'final_benchmark_manifest.json'}")
    return 0

if __name__=='__main__': raise SystemExit(main())
