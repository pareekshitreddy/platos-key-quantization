"""Paths, the upstream import, and a checked SVD fallback shared by the experiment scripts."""
import sys
from pathlib import Path
import scipy.linalg
import torch

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
if not (UPSTREAM / "transfer.py").exists():
    raise SystemExit("Upstream code not found. Run ./setup.sh first.")
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "src")]
FACTS = str(UPSTREAM / "data/facts.jsonl")
CACHE = ROOT / "cache"; CACHE.mkdir(exist_ok=True)

from platos_key import maps  # noqa: E402

# PyTorch 2.16's CPU SVD on Apple Silicon intermittently returned wrong factors in our runs. Upstream's svd_checked
# detects this; when it does, redo the SVD with SciPy and apply the same reconstruction and orthonormality checks.
_torch_svd_checked = maps.svd_checked
def _svd_with_fallback(M):
    try:
        return _torch_svd_checked(M)
    except maps.LinAlgCheckError:
        M = maps.f64(M).cpu()
        U, S, Vh = map(torch.as_tensor, scipy.linalg.svd(M.numpy(), full_matrices=False))
        bad = float(((U * S) @ Vh - M).norm()) > maps.LINALG_TOL * float(M.norm())
        if bad or max(maps._orth_err(U), maps._orth_err(Vh.T)) > maps.LINALG_TOL:
            raise
        print("  (SVD redone with SciPy)", flush=True)
        return U, S, Vh
maps.svd_checked = _svd_with_fallback
