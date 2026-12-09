"""Train the candidate ranker (decision 0028, layer 2) with torch and export it as ``.npz``.

Model: an MLP ``N_FEATURES -> 128 -> 128 -> 2`` with ReLU (about 22,000 parameters; the limit
is 200,000). Output 0 is the ranking score, output 1 the predicted verified gain. Loss per
decision: softmax cross-entropy of output 0 over the decision's candidates with the candidate the
search chose as the target (a listwise ranking loss; decisions without a choice are skipped),
plus ``0.5 x`` the squared error of output 1 against ``10 x`` the verified gain (clipped to
[-1, 1] before scaling; candidates the search did not verify have no gain and no such term).

Commands::

    # base weights from generated parts (seeds 1000 and above), with jittered variants
    python -m cadflash.model.train base --seeds 1000:1240 --augment 2 --epochs 60 \\
        --data cadflash_out/model/base_data.npz -o cadflash_out/model/ranker_base.npz
    # fine-tune on a decision set (e.g. one written by ``cadflash learn --ranker``)
    python -m cadflash.model.train finetune --data my_data.npz --init ranker_base.npz -o mine.npz

torch is imported inside the functions only; inference never needs it (``ranker.load_ranker``).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .dataset import DecisionSet
from .ranker import FEATURE_NAMES, N_FEATURES, NumpyRanker, load_ranker, save_ranker_npz

__all__ = ["HIDDEN", "MAX_CANDIDATES", "build_mlp", "count_params", "train_ranker", "hit_rates", "pick_device",
           "split_by_part", "main"]

HIDDEN = (128, 128)
MAX_CANDIDATES = 64
MAX_PARAMS = 200_000


def pick_device(device: str = "auto") -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda: no CUDA device is available")
    return device


def build_mlp(n_in: int = N_FEATURES, hidden=HIDDEN, n_out: int = 2):
    import torch.nn as nn

    layers = []
    d = n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _pad(ds: DecisionSet, mu, sd):
    """(X (D, C, F), mask (D, C), gain (D, C), chosen (D,)) padded to the largest decision."""
    D = ds.n_decisions
    sizes = np.diff(ds.offsets)
    C = int(min(MAX_CANDIDATES, sizes.max() if D else 1))
    X = np.zeros((D, C, N_FEATURES), np.float32)
    M = np.zeros((D, C), bool)
    G = np.zeros((D, C), np.float32)
    ch = np.full(D, -1, np.int64)
    for d in range(D):
        x, g, _p, c = ds.decision(d)
        n = min(len(x), C)
        X[d, :n] = (x[:n] - mu) / sd
        M[d, :n] = True
        G[d, :n] = g[:n]
        ch[d] = c if 0 <= c < n else -1
    return X, M, G, ch


def _layers_from_model(model) -> list:
    import torch.nn as nn

    out = []
    for m in model:
        if isinstance(m, nn.Linear):
            out.append((m.weight.detach().cpu().numpy().T.copy(), m.bias.detach().cpu().numpy().copy()))
    return out


def _load_into(model, ranker: NumpyRanker) -> None:
    import torch
    import torch.nn as nn

    lin = [m for m in model if isinstance(m, nn.Linear)]
    if len(lin) != len(ranker.layers):
        raise ValueError("initial weights have a different number of layers")
    with torch.no_grad():
        for m, (W, b) in zip(lin, ranker.layers):
            if tuple(m.weight.shape) != (W.shape[1], W.shape[0]):
                raise ValueError("initial weights have different layer sizes")
            m.weight.copy_(torch.from_numpy(np.ascontiguousarray(W.T)))
            m.bias.copy_(torch.from_numpy(b))


def train_ranker(ds: DecisionSet, *, epochs: int = 40, device: str = "auto", lr: float = 2e-3,
                 batch: int = 128, hidden=HIDDEN, init=None, seed: int = 0, weight_decay: float = 1e-4,
                 log=None):
    """Train on ``ds``; ``init`` (a NumpyRanker or a path) starts from existing weights and keeps
    their feature normalisation (fine-tuning). Returns ``(NumpyRanker, info)``."""
    import torch

    if ds.n_decisions == 0:
        raise ValueError("no decisions to train on")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = pick_device(device)
    if isinstance(init, (str, Path)):
        init = load_ranker(init)
    if init is not None:
        mu, sd = init.mu, init.sd
        hidden = tuple(int(W.shape[1]) for W, _ in init.layers[:-1])
    else:
        mu = ds.X.mean(axis=0).astype(np.float32)
        sd = ds.X.std(axis=0).astype(np.float32)
        sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    model = build_mlp(N_FEATURES, hidden, 2)
    if init is not None:
        _load_into(model, init)
    n_params = count_params(model)
    if n_params >= MAX_PARAMS:
        raise ValueError(f"model has {n_params} parameters (limit {MAX_PARAMS})")
    model.to(dev)
    X, M, G, ch = _pad(ds, mu, sd)
    tX = torch.from_numpy(X).to(dev)
    tM = torch.from_numpy(M).to(dev)
    known = np.isfinite(G) & M  # unverified candidates have no gain: no regression target
    tK = torch.from_numpy(known).to(dev)
    tG = torch.from_numpy(np.where(known, np.clip(np.nan_to_num(G), -1, 1) * 10.0, 0.0).astype(np.float32)).to(dev)
    tC = torch.from_numpy(ch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    D = len(ch)
    t0 = time.perf_counter()
    last = float("nan")
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(D)
        tot = 0.0
        for i in range(0, D, batch):
            idx = torch.from_numpy(perm[i:i + batch]).to(dev)
            out = model(tX[idx])  # (B, C, 2)
            m = tM[idx]
            score = out[..., 0].masked_fill(~m, -1e9)
            c = tC[idx]
            has = c >= 0
            loss = torch.zeros((), device=dev)
            if bool(has.any()):
                loss = loss + torch.nn.functional.cross_entropy(score[has], c[has])
            k = tK[idx]
            err = (out[..., 1] - tG[idx]) ** 2
            loss = loss + 0.5 * (err * k).sum() / k.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        last = tot / D
        if log and (ep == 0 or (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1):
            log(f"  epoch {ep + 1}/{epochs}: loss {last:.4f}")
    if dev == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    model.eval()
    ranker = NumpyRanker(_layers_from_model(model), mu, sd, FEATURE_NAMES)
    info = {"device": dev, "epochs": epochs, "train_s": round(train_s, 3), "n_params": n_params,
            "n_decisions": ds.n_decisions, "n_candidates": ds.n_candidates, "final_loss": round(last, 5),
            "hidden": list(hidden), "fine_tuned": init is not None,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}
    return ranker, info


def hit_rates(ds: DecisionSet, score_fn) -> dict:
    """Top-1 / top-4 hit rates: how often the candidate the search chose is the first / among the
    first 4 when candidates are sorted by ``score_fn(X, prior)`` (ties: the stored order)."""
    n = h1 = h4 = 0
    for d in range(ds.n_decisions):
        X, _g, p, c = ds.decision(d)
        if c < 0:
            continue
        s = np.asarray(score_fn(X, p), float)
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))
        r = order.index(c)
        n += 1
        h1 += r == 0
        h4 += r < 4
    return {"decisions": n, "top1": round(h1 / n, 4) if n else None, "top4": round(h4 / n, 4) if n else None}


def _base_name(part: str) -> str:
    """A jittered variant belongs to its source part (``name_aug3`` -> ``name``)."""
    return part.split("_aug", 1)[0]


def split_by_part(ds: DecisionSet, holdout: float = 0.2, seed: int = 0):
    """``(train, held_out)``: whole source parts (with all their jittered variants) are held out,
    so no held-out decision comes from a part the model saw."""
    bases = sorted({_base_name(p) for p in ds.parts})
    rng = np.random.default_rng(seed)
    n_out = max(1, int(round(holdout * len(bases)))) if holdout > 0 and len(bases) > 1 else 0
    out = set(rng.choice(bases, size=n_out, replace=False).tolist()) if n_out else set()
    is_out = np.array([_base_name(ds.parts[int(g)]) in out for g in ds.group], bool)
    return ds.subset(np.flatnonzero(~is_out)), ds.subset(np.flatnonzero(is_out))


def prior_score(X, p):
    return p


def ranker_score(ranker: NumpyRanker):
    return lambda X, p: ranker.score_features(X)


def _seed_range(s: str):
    a, _, b = s.partition(":")
    return range(int(a), int(b)) if b else range(int(a), int(a) + 1)


def build_base_data(seeds, augment: int, res: int = 64, seed: int = 0, log=print) -> DecisionSet:
    """Decisions of generated parts (seeds >= 1000) and ``augment`` jittered variants of each, in
    this process."""
    from .dataset import augmented_items, collect, generated_programs

    if min(seeds) < 1000:
        raise ValueError("base training uses generator seeds 1000 and above only")
    rng = np.random.default_rng(seed)
    items = augmented_items(generated_programs(seeds), augment, rng)
    return collect(items, res=res, log=log)


def build_base_data_sharded(seeds: range, augment: int, shard_dir, res: int = 64, block: int = 20,
                            attempts: int = 3, log=print) -> DecisionSet:
    """:func:`build_base_data` in child processes of ``block`` seeds each, saved as shards in
    ``shard_dir`` and reused when present: a native crash in the kernel loses one shard, which is
    retried (``attempts`` times, then left out and reported)."""
    import os
    import subprocess
    import sys

    if min(seeds) < 1000:
        raise ValueError("base training uses generator seeds 1000 and above only")
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    out = DecisionSet()
    lost = []
    for a in range(seeds.start, seeds.stop, block):
        b = min(a + block, seeds.stop)
        shard = shard_dir / f"shard_{a}_{b}_aug{augment}_res{res}.npz"
        for k in range(attempts):
            if shard.is_file():
                break
            t = time.perf_counter()
            cmd = [sys.executable, "-X", "faulthandler", "-m", "cadflash.model.train", "shard", "--seeds", f"{a}:{b}",
                   "--augment", str(augment), "--res", str(res), "-o", str(shard)]
            rc = subprocess.run(cmd, env=env).returncode
            log(f"  shard {a}:{b}: exit {rc} ({time.perf_counter() - t:.0f} s)" + ("" if rc == 0 else f", attempt {k + 1}"))
        if shard.is_file():
            out = out.extend(DecisionSet.load(shard))
        else:
            lost.append(f"{a}:{b}")
    if lost:
        log(f"  shards left out after {attempts} attempts: {', '.join(lost)}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cadflash.model.train", description="train the candidate ranker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base", help="base weights from generated parts (seeds >= 1000)")
    b.add_argument("--seeds", default="1000:1240", help="generator seed range A:B (A >= 1000)")
    b.add_argument("--augment", type=int, default=2, help="jittered variants per part")
    b.add_argument("--res", type=int, default=64)
    b.add_argument("--holdout", type=float, default=0.2,
                   help="share of source parts held out for the hit rates (their variants too)")
    sh = sub.add_parser("shard", help=argparse.SUPPRESS)
    sh.add_argument("--seeds", required=True)
    sh.add_argument("--augment", type=int, default=2)
    sh.add_argument("--res", type=int, default=64)
    sh.add_argument("-o", "--out", required=True)
    f = sub.add_parser("finetune", help="fine-tune existing weights on a decision set")
    f.add_argument("--init", required=True, help="weights to start from (.npz)")
    for p in (b, f):
        p.add_argument("--data", required=p is f, help="decision set (.npz); base: cache, built when missing")
        p.add_argument("--epochs", type=int, default=60 if p is b else 20)
        p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
        p.add_argument("--lr", type=float, default=2e-3 if p is b else 5e-4)
        p.add_argument("-o", "--out", required=True)
        p.add_argument("--json", default=None, help="write the training report here")
    a = ap.parse_args(argv)
    t = time.perf_counter()
    if a.cmd == "shard":
        r = _seed_range(a.seeds)
        ds = build_base_data(r, a.augment, a.res, seed=r.start)
        ds.save(a.out)
        return 0
    if a.cmd == "base":
        if a.data and Path(a.data).is_file():
            ds = DecisionSet.load(a.data)
            print(f"loaded {a.data}: {ds.n_decisions} decisions")
        else:
            shard_dir = Path(a.data or a.out).parent / "shards"
            ds = build_base_data_sharded(_seed_range(a.seeds), a.augment, shard_dir, a.res)
            if a.data:
                ds.save(a.data)
        data_s = time.perf_counter() - t
        print(f"data: {len(ds.parts)} parts, {ds.n_decisions} decisions, {ds.n_candidates} candidates "
              f"({data_s:.1f} s)")
        train_ds, held = split_by_part(ds, a.holdout)
        print(f"split by source part: {train_ds.n_decisions} decisions for training, {held.n_decisions} held out")
        ranker, info = train_ranker(train_ds, epochs=a.epochs, device=a.device, lr=a.lr, log=print)
        info["data_s"] = round(data_s, 1)
        info["n_parts"] = len(ds.parts)
        info["all_decisions"], info["all_candidates"] = ds.n_decisions, ds.n_candidates
    else:
        ds = DecisionSet.load(a.data)
        train_ds, held = ds, DecisionSet()
        ranker, info = train_ranker(ds, epochs=a.epochs, device=a.device, lr=a.lr, init=a.init, log=print)
    save_ranker_npz(a.out, ranker.layers, ranker.mu, ranker.sd,
                    {"n_decisions": info["n_decisions"], "n_candidates": info["n_candidates"]})
    info["hits"] = {}
    print(f"trained on {info['device']} in {info['train_s']:.1f} s, {info['n_params']} parameters")
    rows = [("training set", train_ds)] + ([("held out", held)] if held.n_decisions else [])
    for label, d in rows:
        hr, hp = hit_rates(d, ranker_score(ranker)), hit_rates(d, prior_score)
        info["hits"]["held_out" if label == "held out" else "train"] = {"ranker": hr, "prior": hp}
        print(f"{label}: {hr['decisions']} decisions with a choice; ranker top-1 {hr['top1']} / top-4 {hr['top4']}, "
              f"prior order top-1 {hp['top1']} / top-4 {hp['top4']}")
    if a.json:
        jp = Path(a.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
