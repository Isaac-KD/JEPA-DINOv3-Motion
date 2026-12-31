# Gemini Update
from __future__ import annotations

import json
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def _get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k) if not isinstance(k, (str, int, float, bool)) and k is not None else k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.ndim == 0 else obj.detach().cpu().tolist()
    return obj


def _safe_fsync(f) -> None:
    try:
        os.fsync(f.fileno())
    except OSError:
        pass


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        _safe_fsync(f)
    os.replace(tmp, path)


def _atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        _safe_fsync(f)
    os.replace(tmp, path)


def _atomic_npy_save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        _safe_fsync(f)
    os.replace(tmp, path)


def _per_class_stats(preds: np.ndarray, targets: np.ndarray, num_classes: int):
    totals = np.bincount(targets, minlength=num_classes)
    correct = np.bincount(targets[preds == targets], minlength=num_classes)
    per_class_acc = {
        int(c): round(float(correct[c] / totals[c]), 6)
        for c in range(num_classes)
        if totals[c] > 0
    }
    per_class_total = {int(c): int(totals[c]) for c in range(num_classes) if totals[c] > 0}
    return per_class_acc, per_class_total


def _capture_rng_state(device: torch.device) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict | None, device: torch.device) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _unwrap(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def _make_scheduler(optimizer, name: str | None, total_steps: int):
    if not name or name == "none":
        return None
    if name == "wsd":
        warmup_steps = max(1, int(total_steps * 0.1))
        decay_steps = max(1, int(total_steps * 0.2))
        stable_end = max(warmup_steps, total_steps - decay_steps)
        min_lr_ratio = 0.01

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            if step < stable_end:
                return 1.0
            progress = min(1.0, float(step - stable_end) / float(max(1, total_steps - stable_end)))
            return max(min_lr_ratio, 1.0 - (1.0 - min_lr_ratio) * progress)

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    raise ValueError(f"Unknown scheduler: {name}")


def train(
    model: nn.Module,
    train_loader,
    val_loader=None,
    lr=1e-3,
    weight_decay=1e-2,
    max_iter=50,
    seed=28092004,
    val_every: int = 5,
    feature_dropout: float = 0.0,
    scheduler: str | None = None,
    meta: dict | None = None,
    ckpt_path: str | Path | None = None,
    return_artifacts: bool = False,
    verbose: bool = True,
):
    set_seed(seed)
    raw = _unwrap(model)
    optimizer = optim.AdamW(raw.parameters(), lr=lr, weight_decay=weight_decay)
    sched = _make_scheduler(optimizer, scheduler, total_steps=max_iter * len(train_loader))
    criterion = nn.CrossEntropyLoss()
    device = next(raw.parameters()).device
    non_blocking = device.type == "cuda"
    nb_parm = sum(p.numel() for p in raw.parameters() if p.requires_grad)

    hist = {
        "model_class": raw.__class__.__name__,
        "lr": lr,
        "weight_decay": weight_decay,
        "feature_dropout": feature_dropout,
        "scheduler": scheduler or "none",
        "max_iter": max_iter,
        "seed": seed,
        "nb_parm": nb_parm,
        "device": str(device),
        "torch_version": torch.__version__,
        "git_commit": _get_git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "meta": dict(meta) if meta else {},
        "best_val_acc": None,
        "best_val_top5": None,
        "best_epoch": None,
        "last_val_acc": None,
        "last_val_top5": None,
        "train loss": {},
        "train_acc": {},
        "val loss": {},
        "val_top5": {},
        "per_class_acc": {},
        "per_class_total": {},
        "epoch_times_s": {},
        "total_time_s": 0.0,
        "sec_per_epoch": 0.0,
    }

    best_val_acc = -1.0
    best_state = None
    best_val_preds = None
    last_val_preds = None
    start_epoch = 0
    elapsed_prev = 0.0

    ckpt_file = Path(ckpt_path) if ckpt_path is not None else None
    if ckpt_file is not None and ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        raw.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if sched is not None and ckpt.get("scheduler") is not None:
            sched.load_state_dict(ckpt["scheduler"])
        hist = ckpt["hist"]
        best_val_acc = ckpt["best_val_acc"]
        best_state = ckpt["best_state"]
        best_val_preds = ckpt["best_val_preds"]
        last_val_preds = ckpt.get("last_val_preds")
        start_epoch = ckpt["epoch"] + 1
        elapsed_prev = float(hist.get("total_time_s", 0.0))
        _restore_rng_state(ckpt.get("rng"), device)
        if verbose:
            print(f"[resume] reprise a l'epoch {start_epoch}/{max_iter} depuis {ckpt_file}", flush=True)

    t_start = time.perf_counter()

    for epoch in range(start_epoch, max_iter):
        ep_t0 = time.perf_counter()
        model.train()
        train_loss = 0.0
        train_correct = 0
        n = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=non_blocking).float()
            if feature_dropout > 0.0:
                x = F.dropout(x, p=feature_dropout, training=True)
            y = y.to(device, non_blocking=non_blocking)
            logits, pred = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if sched is not None:
                sched.step()

            batch_size = y.size(0)
            train_loss += loss.item() * batch_size
            train_correct += torch.sum(pred == y).item()
            n += batch_size

        train_loss /= n
        train_acc = train_correct / n
        hist["train loss"][epoch] = train_loss
        hist["train_acc"][epoch] = train_acc

        is_val_epoch = val_loader is not None and (epoch % val_every == 0 or epoch == max_iter - 1)
        if is_val_epoch:
            model.eval()
            with torch.no_grad():
                val_total_loss = 0.0
                correct_top1 = 0
                correct_top5 = 0
                n_val = 0
                num_classes = 0
                preds_chunks = []
                targets_chunks = []

                for x, y in val_loader:
                    targets_chunks.append(y.detach().cpu().numpy())
                    x = x.to(device, non_blocking=non_blocking).float()
                    y = y.to(device, non_blocking=non_blocking)
                    logits, pred = model(x)
                    loss = criterion(logits, y)
                    batch_size = y.size(0)
                    num_classes = logits.size(1)

                    k_top = min(5, num_classes)
                    top5_idx = logits.topk(k_top, dim=1).indices
                    correct_top5 += (top5_idx == y.unsqueeze(1)).any(dim=1).sum().item()
                    correct_top1 += torch.sum(pred == y).item()
                    val_total_loss += loss.item() * batch_size
                    n_val += batch_size

                    preds_chunks.append(pred.detach().cpu().numpy())

                val_total_loss /= n_val
                acc = correct_top1 / n_val
                top5 = correct_top5 / n_val

                all_preds = np.concatenate(preds_chunks)
                all_targets = np.concatenate(targets_chunks)
                last_val_preds = all_preds.astype(np.uint16)

                hist["val loss"][epoch] = [val_total_loss, acc]
                hist["val_top5"][epoch] = top5
                hist["last_val_acc"] = acc
                hist["last_val_top5"] = top5

                if acc > best_val_acc:
                    best_val_acc = acc
                    hist["best_val_acc"] = acc
                    hist["best_val_top5"] = top5
                    hist["best_epoch"] = epoch
                    per_cls_acc, per_cls_tot = _per_class_stats(all_preds, all_targets, num_classes)
                    hist["per_class_acc"] = per_cls_acc
                    hist["per_class_total"] = per_cls_tot
                    best_state = {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}
                    best_val_preds = last_val_preds.copy()

                if verbose:
                    print(
                        f"Epoch : {epoch},  val loss : {val_total_loss:.4f},  "
                        f"train loss : {train_loss:.4f}, train acc : {train_acc:.4f}, "
                        f"val acc : {acc:.4f}, val top5 : {top5:.4f}",
                        flush=True,
                    )

        ep_dt = time.perf_counter() - ep_t0
        hist["epoch_times_s"][epoch] = round(ep_dt, 3)
        hist["total_time_s"] = round(elapsed_prev + (time.perf_counter() - t_start), 3)
        hist["sec_per_epoch"] = round(hist["total_time_s"] / (epoch + 1), 3)

        if ckpt_file is not None and (is_val_epoch or epoch == max_iter - 1):
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "model": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": sched.state_dict() if sched is not None else None,
                    "hist": hist,
                    "best_val_acc": best_val_acc,
                    "best_state": best_state,
                    "best_val_preds": best_val_preds,
                    "last_val_preds": last_val_preds,
                    "rng": _capture_rng_state(device),
                },
                ckpt_file,
            )

    if return_artifacts:
        artifacts = {
            "best_state": best_state,
            "best_val_preds": best_val_preds,
            "last_val_preds": last_val_preds,
        }
        return hist, artifacts
    return hist


def save(hist, nom):
    """Sauvegarde hist de facon sure (append + fsync pour .jsonl, atomique pour .json)."""
    path = Path(nom)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _to_jsonable(hist)

    if path.suffix == ".jsonl":
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            _safe_fsync(f)
    else:
        _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def save_run(
    run_dir: str | Path,
    hist: dict,
    model: nn.Module | None = None,
    artifacts: dict | None = None,
    meta: dict | None = None,
    save_last: bool = True,
) -> Path:
    """Sauvegarde atomiquement un run complet (poids, preds val, metrics.json en dernier)."""
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)

    if artifacts:
        if artifacts.get("best_state") is not None:
            _atomic_torch_save(artifacts["best_state"], out / "best_model.pt")
        preds = artifacts.get("best_val_preds")
        if preds is None:
            preds = artifacts.get("last_val_preds")
        if preds is not None:
            _atomic_npy_save(np.asarray(preds, dtype=np.uint16), out / "val_preds.npy")

    if model is not None and save_last:
        last_state = {k: v.detach().cpu() for k, v in _unwrap(model).state_dict().items()}
        _atomic_torch_save(last_state, out / "last_model.pt")

    hist_to_save = dict(hist)
    if meta:
        merged_meta = dict(hist_to_save.get("meta") or {})
        merged_meta.update(meta)
        hist_to_save["meta"] = merged_meta

    # Ecrit en dernier : sa presence garantit que tous les artefacts du run sont complets.
    save(hist_to_save, out / "metrics.json")
    return out


def set_seed(seed=28092004):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
