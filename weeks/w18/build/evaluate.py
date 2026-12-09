"""Grade the Week 18 build: FID of flow-matching samples against the CIFAR-10 training set.

    # Part A (graded target): your sampler on the released TorchCFM I-CFM checkpoint
    python weeks/w18/build/evaluate.py --samples out/repro.npz --reproduce
    # Part B (report only): your own model, FID-10k
    python weeks/w18/build/evaluate.py --samples out/samples.npz

It reads what starter.py's `sample` and `reproduce` commands write:
    *.npz   images (N, 32, 32, 3) uint8, method (str), nfe (network evaluations per image)
and computes FID with clean-fid (Parmar et al. 2022) as the TorchCFM paper's script does:
mode="legacy_tensorflow" (the TensorFlow Inception weights and resizing used by DDPM and
most CIFAR-10 papers) against clean-fid's precomputed statistics of the 50,000 CIFAR-10
*training* images. Needs `pip install clean-fid==0.1.35` and a GPU for reasonable speed;
the first run downloads the Inception weights and the reference statistics.

Part A target (BUILD.md): FID-50k <= 4.8 with Euler, 100 steps (Tong et al. 2023, Table 5,
reports 4.461 for I-CFM with Euler 100). Exit code 0 on PASS, 1 on FAIL.
Part B prints a REPORT line and exits 0: there is no pass/fail for your own model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TARGET_FID = 4.8          # Part A: published 4.461 (Table 5, I-CFM, Euler 100) plus a margin, see BUILD.md
REPRO_N = 50_000          # Part A uses exactly the first 50,000 images
REPRO_NFE = 100           # Euler with 100 steps, as in Table 5
REPORT_N = 10_000         # Part B: FID-10k


def load_samples(path: Path) -> dict:
    """Read and validate a samples file. Raises ValueError with a readable message."""
    if not Path(path).exists():
        raise ValueError(f"{path} not found: run starter.py sample (or reproduce) first")
    with np.load(path, allow_pickle=False) as f:
        if "images" not in f:
            raise ValueError(f"{path} has no 'images' array")
        out = {"images": f["images"], "nfe": int(f["nfe"]) if "nfe" in f else None,
               "method": str(f["method"]) if "method" in f else None}
    x = out["images"]
    if x.dtype != np.uint8:
        raise ValueError(f"images must be uint8 in [0, 255], got {x.dtype}: convert with to_uint8 (TODO 4)")
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
        raise ValueError(f"images must have shape (N, 32, 32, 3), got {x.shape}")
    if x[: min(len(x), 1000)].std() < 1.0:
        raise ValueError("the images are (almost) constant: check the sampler and to_uint8")
    return out


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """Stable Frechet distance via symmetric eigendecompositions (Exercise 10's method).

    clean-fid 0.1.35's own frechet_distance calls scipy.linalg.sqrtm(..., disp=False), which
    SciPy 1.18 rejects with a TypeError, so the distance is computed here instead.
    """
    w, V = np.linalg.eigh(sigma1)
    root1 = (V * np.sqrt(np.clip(w, 0.0, None))) @ V.T
    m = root1 @ sigma2 @ root1
    cross = np.sqrt(np.clip(np.linalg.eigvalsh(0.5 * (m + m.T)), 0.0, None)).sum()
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * cross)


def compute_fid(images: np.ndarray, batch: int = 500, device: str | None = None) -> float:
    """FID of uint8 (N, 32, 32, 3) images vs CIFAR-10 train, clean-fid legacy_tensorflow mode.

    The same feature extractor, resizing and reference statistics as
    clean-fid's compute_fid(gen=..., dataset_name="cifar10", dataset_res=32,
    dataset_split="train", mode="legacy_tensorflow"), which the TorchCFM script calls.
    """
    try:
        import torch
        from cleanfid import fid
        from cleanfid.features import build_feature_extractor, get_reference_statistics
    except ImportError as e:
        raise RuntimeError("clean-fid is not installed: pip install clean-fid==0.1.35 (see BUILD.md, Setup)") from e
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    chw = np.ascontiguousarray(images.transpose(0, 3, 1, 2))    # generators return (B, 3, H, W) in [0, 255]
    pos = [0]

    def gen(z):                                                  # ignore the latent: hand out the stored images in order
        idx = (pos[0] + np.arange(z.shape[0])) % len(chw)        # wrap around; only the first num_gen features are kept
        pos[0] += z.shape[0]
        return torch.from_numpy(chw[idx]).to(dev)

    model = build_feature_extractor("legacy_tensorflow", dev, use_dataparallel=False)
    feats = fid.get_model_features(gen, model, mode="legacy_tensorflow", z_dim=1, num_gen=len(images),
                                   batch_size=batch, device=dev)
    ref_mu, ref_sigma = get_reference_statistics("cifar10", 32, mode="legacy_tensorflow", seed=0, split="train")
    return frechet_distance(feats.mean(0), np.cov(feats, rowvar=False), ref_mu, ref_sigma)


def main(argv=None, fid_fn=compute_fid) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default=str(HERE / "out" / "samples.npz"))
    ap.add_argument("--reproduce", action="store_true", help="Part A: grade against the published TorchCFM number")
    ap.add_argument("--n", type=int, default=None, help=f"images to score in report mode (default {REPORT_N})")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    try:
        s = load_samples(Path(args.samples))
        n = REPRO_N if args.reproduce else (args.n or REPORT_N)
        if len(s["images"]) < n:
            raise ValueError(f"need at least {n:,} images, got {len(s['images']):,}"
                             + (": FID is biased upward with fewer samples, so Part A needs all 50,000" if args.reproduce else ""))
        if args.reproduce and (s["nfe"] != REPRO_NFE or s["method"] != "euler"):
            raise ValueError(f"Part A is Euler with {REPRO_NFE} steps (Table 5); this file has method={s['method']}, nfe={s['nfe']}")
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    images = s["images"][:n]
    print(f"{args.samples}: {n:,} images, method={s['method']}, nfe={s['nfe']}")
    try:
        score = fid_fn(images, batch=args.batch, device=args.device)
    except RuntimeError as e:
        print(f"FAIL: {e}")
        return 1
    if not args.reproduce:
        print(f"REPORT FID-{n // 1000}k = {score:.2f} (method {s['method']}, nfe {s['nfe']}); "
              "no pass/fail for your own model, log it in the experiment table")
        return 0
    ok = score <= TARGET_FID
    print(f"FID-50k = {score:.3f} (target <= {TARGET_FID}; Tong et al. 2023 report 4.461)  {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
