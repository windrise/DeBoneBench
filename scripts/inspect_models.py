#!/usr/bin/env python3
"""Inspect exact parameter counts, dtypes, and disk sizes of all benchmark checkpoints.
Runs each model in an isolated subprocess to avoid module-name clashes across repos.
"""
import json
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PY = sys.executable

SNIPPETS = {
    "debonedit": r"""
import sys, json, torch
from pathlib import Path
BASE = '__BASE__'
sys.path.insert(0, f'{BASE}/repos/DeBoneDiT/code')
ckpts = {
    'szch_dae': f'{BASE}/checkpoints/debonedit/2025-12-26-SZCH-X-Rays-VQGAN1.pth',
    'szch_dit': f'{BASE}/checkpoints/debonedit/dit-2000-2025-12-30-S-ema-noise-2000-dl-8c-s1-dep1.pth',
    'jsrt_dae': f'{BASE}/checkpoints/debonedit/2025-11-21-JSRT-VQGAN1.pth',
    'jsrt_dit': f'{BASE}/checkpoints/debonedit/dit-2000-2025-12-21-J-ema-noise-2000-dl-8c-s1-dep1.pth',
}
out = {}
for k, p in ckpts.items():
    m = torch.load(p, map_location='cpu', weights_only=False)
    n_params = sum(x.numel() for x in m.parameters())
    dtypes = sorted({str(x.dtype) for x in m.parameters()})
    sz = Path(p).stat().st_size
    out[k] = {'path': p, 'disk_bytes': sz, 'disk_mb': round(sz/1024/1024, 2), 'params': n_params, 'params_m': round(n_params/1e6, 3), 'dtypes': dtypes, 'class': type(m).__name__}
print(json.dumps(out))
""",
    "gl_lcm": r"""
import sys, json, torch
from pathlib import Path
BASE = '__BASE__'
sys.path.insert(0, f'{BASE}/repos/GL-LCM/codes')
ckpts = {
    'szch_vqgan': f'{BASE}/checkpoints/gl_lcm/2024-12-12-Mask-SZCH-VQGAN.pth',
    'szch_unet': f'{BASE}/checkpoints/gl_lcm/masked_lcm-600-2024-12-19-myModel.pth',
    'jsrt_vqgan': f'{BASE}/checkpoints/gl_lcm/2025-02-04-Mask-JSRT-VQGAN.pth',
    'jsrt_unet': f'{BASE}/checkpoints/gl_lcm/masked_lcm-600JSRT-2025-02-10-myModel.pth',
}
out = {}
for k, p in ckpts.items():
    m = torch.load(p, map_location='cpu', weights_only=False)
    n_params = sum(x.numel() for x in m.parameters())
    dtypes = sorted({str(x.dtype) for x in m.parameters()})
    sz = Path(p).stat().st_size
    out[k] = {'path': p, 'disk_bytes': sz, 'disk_mb': round(sz/1024/1024, 2), 'params': n_params, 'params_m': round(n_params/1e6, 3), 'dtypes': dtypes, 'class': type(m).__name__}
print(json.dumps(out))
""",
    "bs_diff": r"""
import sys, json, torch
from pathlib import Path
from generative.networks.nets import DiffusionModelUNet
BASE = '__BASE__'
out = {}
p1 = f'{BASE}/checkpoints/bs_diff/Aug_Final_ctrain.pth'
if Path(p1).exists():
    d = torch.load(p1, map_location='cpu', weights_only=False)
    keys = list(d.keys()) if isinstance(d, dict) else [type(d).__name__]
    model = DiffusionModelUNet(
        spatial_dims=2, in_channels=2, out_channels=2,
        num_res_blocks=3, num_channels=[64, 128, 256, 512, 768],
        attention_levels=[False, True, True, True, True],
        num_head_channels=[0, 128, 256, 512, 768], transformer_num_layers=3,
    )
    if isinstance(d, dict) and 'model' in d:
        model.load_state_dict(d['model'])
    n_params = sum(x.numel() for x in model.parameters())
    dtypes = sorted({str(x.dtype) for x in model.parameters()})
    sz = Path(p1).stat().st_size
    out['stage1_unet'] = {'path': p1, 'disk_bytes': sz, 'disk_mb': round(sz/1024/1024, 2), 'params': n_params, 'params_m': round(n_params/1e6, 3), 'dtypes': dtypes, 'keys': keys}
p2 = f'{BASE}/checkpoints/bs_diff/Aug_Hybrid_autoencoder.pth'
if Path(p2).exists():
    m2 = torch.load(p2, map_location='cpu', weights_only=False)
    if isinstance(m2, dict):
        keys2 = list(m2.keys())
        out['stage2_ae'] = {'path': p2, 'disk_bytes': Path(p2).stat().st_size, 'disk_mb': round(Path(p2).stat().st_size/1024/1024, 2), 'keys': keys2, 'is_dict': True}
    else:
        n_params = sum(x.numel() for x in m2.parameters())
        dtypes = sorted({str(x.dtype) for x in m2.parameters()})
        sz = Path(p2).stat().st_size
        out['stage2_ae'] = {'path': p2, 'disk_bytes': sz, 'disk_mb': round(sz/1024/1024, 2), 'params': n_params, 'params_m': round(n_params/1e6, 3), 'dtypes': dtypes, 'class': type(m2).__name__}
print(json.dumps(out))
""",
    "resnet_bs": r"""
import sys, json, torch
from pathlib import Path
BASE = '__BASE__'
sys.path.insert(0, f'{BASE}/repos/CXR-bone-suppression')
import RajaramanModel
base = Path(f'{BASE}/repos/CXR-bone-suppression')
out = {}
for name in ['network_intermediate_5.tar', 'trained_network_nonEqualised.tar', 'OLD_network_10KFold4000.tar']:
    p = base / name
    ckpt = torch.load(p, map_location='cpu', weights_only=False)
    net = RajaramanModel.ResNet_BS((1, 1, 256, 256))
    net.load_state_dict(ckpt['model_state_dict'])
    n_params = sum(x.numel() for x in net.parameters())
    dtypes = sorted({str(x.dtype) for x in net.parameters()})
    sz = p.stat().st_size
    out[name] = {'path': str(p), 'disk_bytes': sz, 'disk_mb': round(sz/1024/1024, 2), 'params': n_params, 'params_m': round(n_params/1e6, 3), 'dtypes': dtypes, 'epoch_next': ckpt.get('epoch_next'), 'reals_shown': ckpt.get('reals_shown')}
print(json.dumps(out))
""",
    "rpca_unet": r"""
import sys, json, torch
from pathlib import Path
BASE = '__BASE__'
sys.path.insert(0, f'{BASE}/repos/RPCA-UNet')
from network.RPCAUNet import RPCAUNet
p = Path(f'{BASE}/repos/RPCA-UNet/Results/XCA_RPCA-UNet_Model_al0.40_Tr12000_epoch50_lr1.00e-04.pkl')
net = RPCAUNet({'layers': 4, 'kernel': [(5, 1)]*2 + [(3, 1)]*2, 'coef_L': 0.4, 'coef_S': 1.8, 'CalInGPU': False})
sd = torch.load(p, map_location='cpu', weights_only=False)
net.load_state_dict(sd)
n_params = sum(x.numel() for x in net.parameters())
dtypes = sorted({str(x.dtype) for x in net.parameters()})
sz = p.stat().st_size
print(json.dumps({'rpca_unet': {'path': str(p), 'disk_bytes': sz, 'disk_mb': round(sz/1024/1024, 2), 'params': n_params, 'params_m': round(n_params/1e6, 3), 'dtypes': dtypes}}))
""",
}

def main():
    results = {}
    for name, code in SNIPPETS.items():
        print(f"Inspecting {name}...")
        rendered = code.replace("__BASE__", BASE.as_posix())
        proc = subprocess.run([PY, "-c", rendered], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"  ERROR in {name}: {proc.stderr[-1500:]}")
            results[name] = {"error": proc.stderr[-1500:]}
        else:
            last_line = proc.stdout.strip().splitlines()[-1]
            results[name] = json.loads(last_line)
            print(f"  OK: {json.dumps(results[name], indent=2)}")
    out_path = BASE / "outputs/model_stats.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
