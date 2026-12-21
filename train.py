"""Train any model of the registry with the shared loss.

    python train.py --config configs/transformer.yaml --seed 0
    python train.py --config configs/transformer.yaml --seed 0 --resume     # continue after a crash
    python train.py --config configs/transformer.yaml --smoke               # 1 epoch on a tiny slice

Writes
    checkpoints/{model}_seed{S}.pt       best validation epoch: weights, config, norm stats (team rule 4)
    checkpoints/{model}_seed{S}_last.pt  every epoch: + optimizer/scheduler/scaler state, for --resume
    results/curves_{model}_seed{S}.csv   one row per epoch
"""
import argparse, math, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torch.amp.grad_scaler import GradScaler

ROOT = Path(__file__).resolve().parent
from src.data import VibDataset, load_dataset_protocol
from src.losses import SharedLoss
from src.models import build_model


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, opt=None, scaler=None, sched=None, clip=1.0, amp=True):
    train = opt is not None
    if train and scaler is None:
        raise ValueError("training requires a gradient scaler")
    model.train(train)
    tot, parts, n = 0.0, {"time": 0.0, "freq": 0.0, "fault": 0.0}, 0
    with torch.set_grad_enabled(train):
        for x, t, y in loader:
            x, t, y = x.to(device, non_blocking=True), t.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                x_hat, logits = model(x)
            loss, p = loss_fn(x_hat, logits, t, y)
            if train:
                if scaler is None:
                    raise ValueError("training requires a gradient scaler")
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt); scaler.update()
                if sched is not None: sched.step()
            b = len(x); n += b; tot += float(loss.detach()) * b
            for k in parts: parts[k] += p[k] * b
    return tot / n, {k: v / n for k, v in parts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a tiny slice: checks the pipeline")
    ap.add_argument("--epochs", type=int, help="override config")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tr = cfg["train"]
    if args.epochs: tr["epochs"] = args.epochs
    tag = f"{cfg.get('run_name', cfg['model']['name'])}{'_smoke' if args.smoke else ''}_seed{args.seed}"
    ck_dir, res_dir = ROOT / "checkpoints", ROOT / "results"; ck_dir.mkdir(exist_ok=True); res_dir.mkdir(exist_ok=True)
    best_path, last_path, curve_path = ck_dir / f"{tag}.pt", ck_dir / f"{tag}_last.pt", res_dir / f"curves_{tag}.csv"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / cfg["data"]["processed_dir"]
    contract = yaml.safe_load((ROOT / "configs" / "contract.yaml").read_text())
    data_protocol = load_dataset_protocol(proc)
    if data_protocol["version"] != contract["data_protocol_version"]:
        raise ValueError(
            f"dataset protocol {data_protocol['version']} does not match contract "
            f"{contract['data_protocol_version']}; rebuild the dataset"
        )
    if data_protocol.get("generator_frequency_jitter_fraction") != contract["gen_freq_jitter_fraction"]:
        raise ValueError("dataset generator-frequency protocol does not match configs/contract.yaml")
    ns = np.load(proc / "norm_stats.npz")
    mean, std = ns["mean"].astype(np.float32), ns["std"].astype(np.float32)

    limit = 256 if args.smoke else None
    ds_tr = VibDataset(proc, "train", mean, std, limit=limit)
    ds_va = VibDataset(proc, "val", mean, std, limit=128 if args.smoke else None)

    # class weights from the train labels (Fault is the minority in the generated cases)
    frac = torch.bincount(ds_tr.y.flatten(), minlength=2).float() / ds_tr.y.numel()
    cw = (1.0 / (2.0 * frac.clamp_min(1e-3))).clamp(max=10.0).tolist()
    lc = cfg["loss"]
    loss_fn = SharedLoss(lc["w_time"], lc["w_freq"], lc["w_fault"], cw, lc.get("n_fft", 128), lc.get("hop", 32))

    # curriculum: easy windows (high SNR) first, all windows after `curriculum_epochs`
    easy_idx = np.where(ds_tr.meta.snr_db.values >= tr.get("curriculum_min_snr_db", 5.0))[0]
    g = torch.Generator().manual_seed(args.seed)
    bs = tr["batch_size"]
    dl_easy = DataLoader(Subset(ds_tr, easy_idx.tolist()), bs, shuffle=True, generator=g, drop_last=True)
    dl_all = DataLoader(ds_tr, bs, shuffle=True, generator=g, drop_last=True)
    dl_va = DataLoader(ds_va, 64)

    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {})).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    epochs = 1 if args.smoke else tr["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    steps_per_epoch = len(dl_all)
    total, warm = epochs * steps_per_epoch, tr.get("warmup_epochs", 2) * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = GradScaler("cuda", enabled=device.type == "cuda" and tr.get("amp", True))

    start, hist, best, best_ep, bad = 1, [], float("inf"), 0, 0
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=True)
        if st.get("data_protocol_version") != data_protocol["version"]:
            raise ValueError("resume checkpoint was trained with a different dataset protocol")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); hist, best, best_ep, bad = st["hist"], st["best"], st["best_ep"], st["bad"]
        start = st["epoch"] + 1
        torch.set_rng_state(st["rng_cpu"].cpu()); g.set_state(st["rng_loader"].cpu())
        print(f"resumed from epoch {st['epoch']}")
        if st.get("done"):
            print(f"{tag} already finished (best epoch {best_ep}); nothing to do"); return

    print(f"{tag}: {n_params:,} parameters, device {device}, train {len(ds_tr)} (easy {len(easy_idx)}), val {len(ds_va)}, "
          f"class weights {np.round(cw, 2).tolist()}")
    # model selection and early stopping use the validation DENOISING loss (w_time*time + w_freq*freq).
    # The Fault term is still trained, but it starts to overfit (val cross-entropy rises) while the
    # denoising error keeps improving, so it must not decide when training stops.
    sel = lambda p: lc["w_time"] * p["time"] + lc["w_freq"] * p["freq"]
    spent = sum(h["seconds"] for h in hist)          # time budget counts across resumes
    t_start = time.time() - spent
    done, why = False, "epoch complete"
    for ep in range(start, epochs + 1):
        t0 = time.time()
        easy = ep <= tr.get("curriculum_epochs", 0) and not args.smoke
        loader = dl_easy if easy else dl_all
        # keep the LR schedule in steps of the full loader even during the shorter easy epochs
        tl, tp = run_epoch(model, loader, loss_fn, device, opt, scaler, sched, tr.get("grad_clip", 1.0), tr.get("amp", True))
        if easy:
            for _ in range(steps_per_epoch - len(dl_easy)): sched.step()
        vl, vp = run_epoch(model, dl_va, loss_fn, device, amp=tr.get("amp", True))
        vsel = sel(vp)
        improved = vsel < best - 1e-5
        if improved:
            best, best_ep, bad = vsel, ep, 0
            torch.save({"model": model.state_dict(), "model_name": cfg["model"]["name"], "model_kwargs": model.cfg,
                        "config": cfg, "seed": args.seed, "epoch": ep, "val_loss": vl, "val_denoise": vsel, "val_parts": vp,
                        "data_protocol_version": data_protocol["version"],
                        "norm_mean": mean, "norm_std": std, "channels": ["ax", "ay", "az", "gx", "gy", "gz"]}, best_path)
        else:
            bad += 1
        hist.append(dict(epoch=ep, phase="easy" if easy else "all", lr=opt.param_groups[0]["lr"], train_loss=tl, val_loss=vl, val_denoise=vsel,
                         **{f"train_{k}": v for k, v in tp.items()}, **{f"val_{k}": v for k, v in vp.items()},
                         seconds=time.time() - t0))
        pd.DataFrame(hist).to_csv(curve_path, index=False)
        if not args.smoke and ep > tr.get("curriculum_epochs", 0) and bad >= tr["patience"]:
            done, why = True, f"early stop: no improvement of the val denoising loss for {bad} epochs"
        elif time.time() - t_start > tr.get("max_minutes", 40) * 60 or ep == epochs:
            done, why = True, "time budget reached" if ep < epochs else "last epoch reached"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": ep, "hist": hist, "best": best, "best_ep": best_ep, "bad": bad, "done": done,
                    "rng_cpu": torch.get_rng_state(), "rng_loader": g.get_state(), "config": cfg,
                    "data_protocol_version": data_protocol["version"]}, last_path)
        print(f"ep {ep:3d} [{'easy' if easy else 'all '}] train {tl:.4f} (t {tp['time']:.4f} f {tp['freq']:.4f} c {tp['fault']:.4f}) "
              f"| val {vl:.4f} (t {vp['time']:.4f} f {vp['freq']:.4f} c {vp['fault']:.4f}) sel {vsel:.4f} {'*' if improved else ' '} "
              f"{time.time() - t0:.1f}s", flush=True)
        if done:
            print(why); break
    print(f"best val denoising loss {best:.4f} at epoch {best_ep}; saved {best_path.name}")
    if args.smoke:
        if not math.isfinite(hist[0]["train_loss"]):
            raise RuntimeError("smoke training produced a non-finite loss")


if __name__ == "__main__":
    main()
