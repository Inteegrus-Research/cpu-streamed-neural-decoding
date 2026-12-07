import os, json, shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort


# ============================================================
# CONFIG
# ============================================================

WINDOW = 64
KERNEL = 3
DILATIONS = [1, 2, 4, 8]
SIZES = (32, 64, 64, 64)
DROP = 0.10

RUN34 = Path(os.environ["RUN34"]).expanduser().resolve()
P2 = Path(os.environ["P2"]).expanduser().resolve()
OUT = Path(os.environ.get("DEPLOY", "deployment")).expanduser().resolve()

MODEL_OUT = OUT / "model" / "tcn_v1.onnx"
PT_OUT = OUT / "model" / "tcn_v1.pt"
STATS_OUT = OUT / "stats"
GOLD_OUT = OUT / "golden"

for p in [MODEL_OUT.parent, STATS_OUT, GOLD_OUT]:
    p.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXACT PHASE 3-4 MODEL
# ============================================================

class Chomp1d(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x if self.n == 0 else x[:, :, :-self.n].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, cin, cout, k, d, drop=0.1):
        super().__init__()
        p = (k - 1) * d

        self.c1 = nn.Conv1d(cin, cout, k, padding=p, dilation=d)
        self.ch1 = Chomp1d(p)
        self.a1 = nn.ReLU()
        self.do1 = nn.Dropout(drop)

        self.c2 = nn.Conv1d(cout, cout, k, padding=p, dilation=d)
        self.ch2 = Chomp1d(p)
        self.a2 = nn.ReLU()
        self.do2 = nn.Dropout(drop)

        self.ds = nn.Conv1d(cin, cout, 1) if cin != cout else None
        self.af = nn.ReLU()

    def forward(self, x):
        r = x if self.ds is None else self.ds(x)
        z = self.do1(self.a1(self.ch1(self.c1(x))))
        z = self.do2(self.a2(self.ch2(self.c2(z))))
        return self.af(z + r)


class TCNDecoder(nn.Module):
    def __init__(self, n_channels, sizes=SIZES, k=KERNEL, drop=DROP):
        super().__init__()
        layers = []

        for i, cout in enumerate(sizes):
            layers.append(
                TemporalBlock(
                    n_channels if i == 0 else sizes[i - 1],
                    cout,
                    k,
                    2 ** i,
                    drop
                )
            )

        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(sizes[-1], 2)

    def forward(self, x):
        return self.head(
            self.tcn(x.transpose(1, 2))[:, :, -1]
        )


def count_params(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# LOAD CHECKPOINT + STATS
# ============================================================

ckpt_path = RUN34 / "model.pt"
metrics_path = RUN34 / "metrics.json"

assert ckpt_path.exists(), ckpt_path
assert metrics_path.exists(), metrics_path

metrics = json.loads(metrics_path.read_text())

assert metrics.get("status") == "complete"

X_test = np.load(P2 / "X_test.npy", mmap_mode="r")

neural_mu = np.asarray(
    np.load(P2 / "neural_mu.npy"),
    dtype=np.float32
)

neural_sigma = np.asarray(
    np.load(P2 / "neural_sigma.npy"),
    dtype=np.float32
)

velocity_mu = np.asarray(
    np.load(P2 / "velocity_mu.npy"),
    dtype=np.float32
)

velocity_sigma = np.asarray(
    np.load(P2 / "velocity_sigma.npy"),
    dtype=np.float32
)

C = int(X_test.shape[-1])

assert C == 21
assert neural_mu.shape == (C,)
assert neural_sigma.shape == (C,)
assert velocity_mu.shape == (2,)
assert velocity_sigma.shape == (2,)
assert np.all(neural_sigma > 0)
assert np.all(velocity_sigma > 0)


# ============================================================
# RECONSTRUCT EXACT MODEL
# ============================================================

model = TCNDecoder(C).eval()

checkpoint = torch.load(
    ckpt_path,
    map_location="cpu",
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

params = count_params(model)

assert params == 76066, params

print("✓ checkpoint:", ckpt_path)
print("✓ channels:", C)
print("✓ parameters:", params)


# ============================================================
# CHECK AGAINST PHASE 3-4 SAVED PREDICTION
# ============================================================

x0 = np.asarray(X_test[0:1], dtype=np.float32)

with torch.inference_mode():
    pt0 = model(torch.from_numpy(x0)).numpy()

saved_pred = np.asarray(
    np.load(RUN34 / "y_pred_normalized.npy"),
    dtype=np.float32
)

saved_phys = np.asarray(
    np.load(RUN34 / "y_pred_physical.npy"),
    dtype=np.float32
)

err_saved = float(
    np.max(np.abs(pt0[0] - saved_pred[0]))
)

print("PyTorch vs saved Phase-3/4 prediction max|err|:", err_saved)

assert err_saved < 1e-5


# ============================================================
# EXPORT ONNX
# ============================================================

torch.onnx.export(
    model,
    (torch.from_numpy(x0),),
    str(MODEL_OUT),
    input_names=["input"],
    output_names=["velocity"],
    dynamo=True,
    opset_version=18,
    external_data=False,
)

assert MODEL_OUT.exists()

print("✓ ONNX written:", MODEL_OUT)


# ============================================================
# ONNX STRUCTURAL CHECK
# ============================================================

onnx_model = onnx.load(str(MODEL_OUT))
onnx.checker.check_model(onnx_model)

print("✓ ONNX structural validation passed")


# ============================================================
# ONNX RUNTIME CPU CHECK
# ============================================================

sess = ort.InferenceSession(
    str(MODEL_OUT),
    providers=["CPUExecutionProvider"]
)

inp = sess.get_inputs()[0]
out = sess.get_outputs()[0]

print("ORT input :", inp.name, inp.shape, inp.type)
print("ORT output:", out.name, out.shape, out.type)

assert list(inp.shape) == [1, WINDOW, C]
assert list(out.shape) == [1, 2]


max_ort_err = 0.0

for i in range(min(8, len(X_test))):
    x = np.asarray(X_test[i:i+1], dtype=np.float32)

    with torch.inference_mode():
        p = model(torch.from_numpy(x)).numpy()

    q = sess.run(
        ["velocity"],
        {inp.name: x}
    )[0]

    max_ort_err = max(
        max_ort_err,
        float(np.max(np.abs(p - q)))
    )

print("PyTorch vs ONNX Runtime max|err|:", max_ort_err)

assert max_ort_err < 1e-5

print("✓ ONNX Runtime numerical equivalence passed")


# ============================================================
# COPY ORIGINAL CHECKPOINT
# ============================================================

shutil.copy2(
    ckpt_path,
    PT_OUT
)


# ============================================================
# SAVE DEPLOYMENT STATS AS BINARY
# ============================================================

for name, arr in {
    "neural_mu": neural_mu,
    "neural_sigma": neural_sigma,
    "velocity_mu": velocity_mu,
    "velocity_sigma": velocity_sigma,
}.items():
    np.asarray(arr, dtype=np.float32).tofile(
        STATS_OUT / f"{name}.bin"
    )


# ============================================================
# GOLDEN NORMALIZED INPUT / OUTPUT
# ============================================================

x0[0].astype(np.float32).tofile(
    GOLD_OUT / "input_normalized.bin"
)

pt0[0].astype(np.float32).tofile(
    GOLD_OUT / "output_normalized.bin"
)

saved_phys[0].astype(np.float32).tofile(
    GOLD_OUT / "output_physical.bin"
)


# ============================================================
# RECONSTRUCT RAW SPIKE COUNTS
# ============================================================

raw0 = np.square(
    np.maximum(
        x0[0] * neural_sigma + neural_mu,
        0.0
    )
).astype(np.float32)

raw0.tofile(
    GOLD_OUT / "input_counts.bin"
)

reconstructed = (
    np.sqrt(np.maximum(raw0, 0.0))
    - neural_mu
) / neural_sigma

recon_err = float(
    np.max(np.abs(reconstructed - x0[0]))
)

print("raw-count reconstruction max|err|:", recon_err)

assert recon_err < 1e-5


# ============================================================
# PREPARE PHASE-8 STREAMING DATA
# ============================================================

X_all = np.asarray(X_test, dtype=np.float32)

raw_windows = np.square(
    np.maximum(
        X_all * neural_sigma[None, None, :]
        + neural_mu[None, None, :],
        0.0
    )
).astype(np.float32)

np.save(
    GOLD_OUT / "stream_windows_counts.npy",
    raw_windows
)

np.save(
    GOLD_OUT / "stream_true_velocity.npy",
    np.asarray(
        np.load(RUN34 / "y_test_physical.npy"),
        dtype=np.float32
    )
)

np.save(
    GOLD_OUT / "stream_reference_prediction.npy",
    saved_phys
)


# ============================================================
# DEPLOYMENT MANIFEST
# ============================================================

manifest = {
    "dataset": "DANDI 000404",
    "subject": "monk_j",
    "session": "sub-monk-j_ses-session3",
    "model": "TCN-V1",
    "channels": C,
    "window_bins": WINDOW,
    "target_rate_hz": 50,
    "dt_s": 0.02,
    "parameters": params,

    "tcn": {
        "sizes": list(SIZES),
        "kernel": KERNEL,
        "dilations": DILATIONS,
        "dropout": DROP,
        "receptive_field_bins": 61,
        "receptive_field_seconds": 1.22
    },

    "preprocessing": [
        "raw spike counts",
        "sqrt(count)",
        "train-only channel normalization"
    ],

    "postprocessing": [
        "velocity normalization reversal"
    ],

    "onnx": {
        "input_name": "input",
        "output_name": "velocity",
        "input_shape": [1, WINDOW, C],
        "output_shape": [1, 2],
        "opset": 18
    },

    "verification": {
        "saved_prediction_max_abs_error": err_saved,
        "onnxruntime_max_abs_error": max_ort_err,
        "raw_reconstruction_max_abs_error": recon_err
    }
}

(OUT / "deployment_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print()
print("=" * 72)
print("PHASE 6 LOCAL DEPLOYMENT ACCEPTANCE")
print("=" * 72)
print("✓ Exact TCN-V1 checkpoint loaded")
print("✓ 21-channel contract locked")
print("✓ 76,066 parameters confirmed")
print("✓ PyTorch checkpoint prediction reproduced")
print("✓ ONNX graph exported")
print("✓ ONNX checker passed")
print("✓ ONNX Runtime CPU equivalence passed")
print("✓ preprocessing stats exported")
print("✓ golden vectors exported")
print("✓ Phase-8 stream data prepared")
print("=" * 72)
