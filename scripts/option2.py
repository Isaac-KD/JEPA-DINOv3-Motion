import argparse
import csv
import gc
import json
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scripts.run_exp import (
    ARCHS,
    KEY_TO_DIR,
    KEY_TO_FILE,
    SIZE_TO_DIM,
    SIZE_TO_DIR,
    build_model,
    log_error,
    pick_device,
)
from src.data import OrderDataset, make_loader
from src.train import _atomic_write_text, _per_class_stats, save, save_run, set_seed, train

CONDITIONS = ("normal", "reversed", "shuffled", "strided")
CLIP_FILES = {
    "normal": "vjepa_clip.npy",
    "reversed": "vjepa_clip_rev.npy",
    "shuffled": "vjepa_clip_shuf.npy",
    "strided": "vjepa_clip_stride.npy",
}
ORDER_NAMES = ("normal", "reversed", "shuffled")
KEY_ORDER = ["dino", "image", "clip"]
SIZE_ORDER = ["vitl", "vitb"]


def _system_ram_gb() -> float:
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        return 16.0


def ensure_file(size: str, split: str, filename: str, data_root: Path, drive_data: Path | None) -> Path:
    dst = data_root / size / split / filename
    if not dst.exists():
        if drive_data is None:
            raise FileNotFoundError(f"Fichier introuvable: {dst}")
        src = drive_data / size / split / filename
        if not src.exists():
            raise FileNotFoundError(f"Fichier introuvable (local et drive): {dst} / {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{filename}.part.{os.getpid()}"
        print(f"[copy] {src} -> {dst}", flush=True)
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    return dst


def check_file_exists(size: str, split: str, filename: str, data_root: Path, drive_data: Path | None) -> None:
    loc = data_root / size / split / filename
    drv = (drive_data / size / split / filename) if drive_data is not None else None
    if not loc.exists() and (drv is None or not drv.exists()):
        raise FileNotFoundError(f"Missing {size}/{split}/{filename} in {data_root}" + (f" or {drive_data}" if drive_data else ""))


def cleanup_local_files(size: str, split: str, filenames: list[str], data_root: Path, drive_data: Path | None) -> None:
    if drive_data is None or data_root.resolve() == drive_data.resolve():
        return
    for name in filenames:
        p = data_root / size / split / name
        backup = drive_data / size / split / name
        if p.exists() and backup.exists():
            p.unlink()
            print(f"[cleanup] supprime {p}", flush=True)


def discover_option1_runs(option1_dir: Path, sizes: list[str], keys: list[str], only_models: set[str] | None = None):
    """Trouve tous les runs Option 1 complets (metrics.json + best_model.pt)."""
    found = defaultdict(list)
    if not option1_dir.exists():
        return found
    for mpath in sorted(option1_dir.rglob("metrics.json")):
        ckpt = mpath.parent / "best_model.pt"
        if not ckpt.exists():
            continue
        h = json.loads(mpath.read_text(encoding="utf-8"))
        meta = h.get("meta") or {}
        size = meta.get("size")
        key = meta.get("key")
        job_name = meta.get("job_name")
        arch = meta.get("arch") or h.get("model_class")
        if not (size and key and job_name and arch):
            continue
        if size not in sizes or key not in keys:
            continue
        if only_models is not None and job_name not in only_models:
            continue
        found[(size, key)].append({
            "size": size,
            "key": key,
            "job_name": job_name,
            "arch": arch,
            "hidden_dim": int(meta.get("hidden_dim", 256)),
            "kwargs": dict(meta.get("kwargs") or {}),
            "mamba_backend": meta.get("mamba_backend"),
            "seed": int(h["seed"]),
            "nb_parm": int(h.get("nb_parm", 0)),
            "best_val_acc_opt1": float(h["best_val_acc"]),
            "metrics_path": mpath,
            "ckpt_path": ckpt,
        })
    return found


def build_option1_model(rec: dict, c: int = 174):
    arch = rec["arch"]
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch: {arch}")
    cls = ARCHS[arch]
    D = SIZE_TO_DIM[rec["size"]]
    kw = dict(rec["kwargs"])
    if arch == "Mamba":
        kw["use_fast"] = rec.get("mamba_backend") == "mamba_ssm"
    if arch == "LinearProbing":
        return cls(D, c=c, **kw)
    return cls(D, c=c, hidden_dim=rec["hidden_dim"], **kw)


@torch.no_grad()
def eval_array(model: nn.Module, x_np: np.ndarray, y_np: np.ndarray, batch_size: int, device: torch.device, mean_pool: bool = False):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    n = len(y_np)
    total_loss = 0.0
    correct1 = 0
    correct5 = 0
    num_classes = 0
    preds_all = np.empty(n, dtype=np.uint16)

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(np.array(x_np[i:i + batch_size], copy=True)).to(device).float()
        if mean_pool and xb.ndim == 3:
            xb = xb.mean(dim=1)
        yb = torch.from_numpy(y_np[i:i + batch_size]).to(device)
        logits, pred = model(xb)
        loss = criterion(logits, yb)
        bs = yb.size(0)
        num_classes = logits.size(1)
        k_top = min(5, num_classes)
        top5 = logits.topk(k_top, dim=1).indices
        correct5 += (top5 == yb.unsqueeze(1)).any(dim=1).sum().item()
        correct1 += (pred == yb).sum().item()
        total_loss += loss.item() * bs
        preds_all[i:i + bs] = pred.detach().cpu().numpy().astype(np.uint16)

    per_cls_acc, per_cls_tot = _per_class_stats(preds_all, y_np, num_classes)
    return {
        "loss": round(total_loss / n, 6),
        "top1": round(correct1 / n, 6),
        "top5": round(correct5 / n, 6),
        "per_class_acc": per_cls_acc,
        "per_class_total": per_cls_tot,
    }, preds_all


def run_ablation(args, cfg, device: torch.device, data_root: Path, drive_data: Path | None, option1_dir: Path, out_dir: Path) -> int:
    common = cfg["common"]
    sizes = args.sizes if args.sizes is not None else list(common["sizes"])
    keys = args.keys if args.keys is not None else list(common["keys"])
    bs = int(args.batch_size if args.batch_size is not None else common["batch_size"])
    abl_cfg = cfg.get("ablation", {})
    conditions = list(abl_cfg.get("conditions", CONDITIONS))
    if args.only is not None:
        only_set = set(args.only)
    elif abl_cfg.get("models"):
        only_set = set(abl_cfg["models"])
    else:
        only_set = None

    discovered = discover_option1_runs(option1_dir, sizes, keys, only_models=only_set)
    todo_by_pair = defaultdict(list)
    total = 0
    skipped = 0
    for (size, key), recs in sorted(discovered.items()):
        for rec in recs:
            if args.seeds is not None and rec["seed"] not in args.seeds:
                continue
            total += 1
            rdir = out_dir / "ablation" / KEY_TO_DIR[key] / SIZE_TO_DIR[size] / rec["job_name"] / f"seed_{rec['seed']}"
            if (rdir / "ablation.json").exists() and not args.force:
                skipped += 1
                continue
            todo_by_pair[(size, key)].append((rec, rdir))

    todo = total - skipped
    print(f"\n[ablation] option1_dir={option1_dir} | total={total} | todo={todo} | skipped={skipped}", flush=True)
    if todo == 0 or args.dry_run:
        if args.dry_run and todo > 0:
            for (sz, k), items in todo_by_pair.items():
                print(f"  [dry-run] {sz}/{k}: {len(items)} modeles a evaluer", flush=True)
        return 0

    # Pre-flight files check
    for size, key in todo_by_pair:
        check_file_exists(size, "val", "label.npy", data_root, drive_data)
        if key == "clip":
            for cond in conditions:
                check_file_exists(size, "val", CLIP_FILES[cond], data_root, drive_data)
        else:
            check_file_exists(size, "val", KEY_TO_FILE[key], data_root, drive_data)
            if "shuffled" in conditions:
                check_file_exists(size, "val", "perm.npy", data_root, drive_data)

    completed = 0
    failed = 0
    for (size, key), items in todo_by_pair.items():
        t0 = time.perf_counter()
        print(f"\n=== [ablation] Load val {size} / {key} ({len(items)} runs) ===", flush=True)
        y_path = ensure_file(size, "val", "label.npy", data_root, drive_data)
        y_val = np.load(y_path).astype(np.int64)
        if args.quick:
            y_val = y_val[:256]
        n_val = len(y_val)

        cond_arrays = {}
        copied_files = []
        if key == "clip":
            for cond in conditions:
                fn = CLIP_FILES[cond]
                p = ensure_file(size, "val", fn, data_root, drive_data)
                copied_files.append(fn)
                arr = np.load(p, mmap_mode="r")
                cond_arrays[cond] = np.array(arr[:n_val], copy=True)
        else:
            fn = KEY_TO_FILE[key]
            p = ensure_file(size, "val", fn, data_root, drive_data)
            copied_files.append(fn)
            base = np.array(np.load(p, mmap_mode="r")[:n_val], copy=True)
            if "normal" in conditions:
                cond_arrays["normal"] = base
            if "reversed" in conditions:
                cond_arrays["reversed"] = base[:, ::-1].copy()
            if "shuffled" in conditions:
                perm_p = ensure_file(size, "val", "perm.npy", data_root, drive_data)
                perm = np.load(perm_p).astype(np.int64)[:n_val]
                cond_arrays["shuffled"] = base[np.arange(n_val)[:, None], perm]
            if "strided" in conditions:
                cond_arrays["strided"] = base[:, ::2].copy()

        for rec, rdir in items:
            try:
                model = build_option1_model(rec, c=174)
                sd = torch.load(rec["ckpt_path"], map_location="cpu", weights_only=True)
                model.load_state_dict(sd)
                model = model.to(device)
                mean_pool = rec["arch"] == "LinearProbing"

                t_m = time.perf_counter()
                results = {}
                for cond in conditions:
                    res, _ = eval_array(model, cond_arrays[cond], y_val, batch_size=bs, device=device, mean_pool=mean_pool)
                    results[cond] = res

                norm_acc = results["normal"]["top1"] if "normal" in results else rec["best_val_acc_opt1"]
                drops = {
                    cond: round(norm_acc - results[cond]["top1"], 6)
                    for cond in conditions
                    if cond != "normal"
                }
                normal_diff = abs(norm_acc - rec["best_val_acc_opt1"]) if "normal" in results and not args.quick else 0.0
                if not args.quick and normal_diff > 1e-3:
                    print(f"  [WARN] normal acc mismatch {rec['job_name']} seed={rec['seed']}: eval={norm_acc:.4f} vs opt1={rec['best_val_acc_opt1']:.4f}", flush=True)

                payload = {
                    "size": size,
                    "key": key,
                    "encoder_dir": KEY_TO_DIR[key],
                    "size_dir": SIZE_TO_DIR[size],
                    "job_name": rec["job_name"],
                    "arch": rec["arch"],
                    "seed": rec["seed"],
                    "nb_parm": rec["nb_parm"],
                    "best_val_acc_opt1": rec["best_val_acc_opt1"],
                    "normal_eval_diff": round(normal_diff, 6),
                    "quick": args.quick,
                    "eval_time_s": round(time.perf_counter() - t_m, 2),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "results": results,
                    "drops_vs_normal": drops,
                }
                rdir.mkdir(parents=True, exist_ok=True)
                save(payload, rdir / "ablation.json")
                completed += 1
                msg = " | ".join(f"{c}={100*results[c]['top1']:.2f}%" for c in conditions)
                print(f"  [OK] {rec['job_name']:18s} seed={rec['seed']:<8d} | {msg} ({payload['eval_time_s']:.1f}s)", flush=True)
                del model
            except Exception as exc:
                failed += 1
                log_error(out_dir, rdir, exc)
                print(f"  [FAIL] {rdir}: {type(exc).__name__}: {exc}", flush=True)
                if args.fail_fast:
                    raise

        del cond_arrays, y_val
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.cleanup_local:
            cleanup_local_files(size, "val", copied_files, data_root, drive_data)
        print(f"=== [ablation] Fin {size}/{key} en {time.perf_counter() - t0:.1f}s ===", flush=True)

    print(f"[ablation] FIN: completed={completed} | skipped={skipped} | failed={failed}", flush=True)
    return 1 if failed else 0


def _order_per_ssv2_class(preds: np.ndarray, val_y_ssv2: np.ndarray, num_ssv2: int = 174):
    """Calcule l'accuracy d'ordre (3 classes + normal/rev uniquement) par classe SSv2."""
    n = len(val_y_ssv2)
    assert len(preds) == 3 * n
    p = preds.reshape(3, n)
    true_ord = np.arange(3, dtype=np.int64)[:, None]
    correct = p == true_ord  # [3, N]

    # Accuracy globale par condition (normal, reversed, shuffled)
    per_order = {ORDER_NAMES[o]: round(float(correct[o].mean()), 6) for o in range(3)}

    # Par classe SSv2
    acc_all = {}
    acc_fwd_rev = {}
    totals = {}
    for c in range(num_ssv2):
        mask = val_y_ssv2 == c
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        totals[c] = cnt
        acc_all[c] = round(float(correct[:, mask].mean()), 6)
        acc_fwd_rev[c] = round(float(correct[:2, mask].mean()), 6)

    return per_order, acc_all, acc_fwd_rev, totals


def run_order_clf(args, cfg, device: torch.device, data_root: Path, drive_data: Path | None, out_dir: Path) -> int:
    common = cfg["common"]
    keys = args.keys if args.keys is not None else list(common["keys"])
    bs = int(args.batch_size if args.batch_size is not None else common["batch_size"])
    lr = float(common["lr"])
    wd = float(common["weight_decay"])
    feat_drop = float(common.get("feature_dropout", 0.0))
    sched_name = common.get("scheduler")
    epochs = int(args.epochs if args.epochs is not None else common["epochs"])
    val_every = int(common.get("val_every", 1))
    c_ord = int(common.get("num_classes", 3))
    if args.quick:
        epochs = min(epochs, 2)
        val_every = 1

    jobs = cfg["order_jobs"]
    if args.only is not None:
        wanted = set(args.only)
        jobs = [j for j in jobs if j["name"] in wanted]
        if not jobs:
            print(f"[order] Aucun order_job correspondant a --only {sorted(wanted)}", flush=True)
            return 0

    grouped = defaultdict(list)
    total = 0
    skipped = 0
    for job in jobs:
        mean_pool = job["arch"] == "LinearProbing"
        for size, cfg_seeds in job["sizes"].items():
            if args.sizes is not None and size not in args.sizes:
                continue
            seeds = args.seeds if args.seeds is not None else cfg_seeds
            for key in keys:
                for seed in seeds:
                    total += 1
                    rdir = out_dir / "order_clf" / KEY_TO_DIR[key] / SIZE_TO_DIR[size] / job["name"] / f"seed_{seed}"
                    if (rdir / "metrics.json").exists() and not args.force:
                        skipped += 1
                        continue
                    grouped[(size, key, mean_pool)].append((job, seed, rdir))

    todo = total - skipped
    print(f"\n[order] total={total} | todo={todo} | skipped={skipped}", flush=True)
    if todo == 0 or args.dry_run:
        if args.dry_run and todo > 0:
            for (sz, k, mp), items in grouped.items():
                print(f"  [dry-run] {sz}/{k} (mean_pool={mp}): {len(items)} runs", flush=True)
        return 0

    # Pre-flight model & files check
    print("[order] Verification des modeles et fichiers...", flush=True)
    for job in jobs:
        for size in sorted({s for s, _, _ in grouped}):
            if size not in job["sizes"]:
                continue
            D = SIZE_TO_DIM[size]
            hdim = int(job.get("hidden_dim", 64))
            m = build_model(job, D, c_ord, hdim).to(device)
            n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
            if job["arch"] == "LinearProbing":
                lg, pr = m(torch.randn(2, D, device=device))
                assert lg.shape == (2, c_ord) and pr.shape == (2,)
                lg.sum().backward()
            else:
                for T in (16, 8):
                    m.zero_grad(set_to_none=True)
                    lg, pr = m(torch.randn(2, T, D, device=device))
                    assert lg.shape == (2, c_ord) and pr.shape == (2,)
                    lg.sum().backward()
            print(f"  OK {job['name']:16s} {size} ({D}) : {n_p:>9,} params", flush=True)
            del m

    seen_sk = set()
    for size, key, _ in grouped:
        if (size, key) in seen_sk:
            continue
        seen_sk.add((size, key))
        check_file_exists(size, "val", "label.npy", data_root, drive_data)
        for split in ("train", "val"):
            if key == "clip":
                for fn in (CLIP_FILES["normal"], CLIP_FILES["reversed"], CLIP_FILES["shuffled"]):
                    check_file_exists(size, split, fn, data_root, drive_data)
            else:
                check_file_exists(size, split, KEY_TO_FILE[key], data_root, drive_data)
                check_file_exists(size, split, "perm.npy", data_root, drive_data)

    pin_mem = device.type == "cuda"
    ram_gb = _system_ram_gb()
    completed = 0
    failed = 0
    group_keys = list(grouped.keys())

    for g_idx, (size, key, mean_pool) in enumerate(group_keys):
        items = grouped[(size, key, mean_pool)]
        print(f"\n=== [order] Load {size} / {key} (mean_pool={mean_pool}, RAM={ram_gb:.1f} Go) ===", flush=True)
        val_y_ssv2 = np.load(ensure_file(size, "val", "label.npy", data_root, drive_data)).astype(np.int64)
        max_tr = 512 if args.quick else None
        max_va = 256 if args.quick else None
        if max_va is not None:
            val_y_ssv2 = val_y_ssv2[:max_va]

        copied_tr = []
        copied_va = []
        if key == "clip":
            tr_paths = [ensure_file(size, "train", CLIP_FILES[c], data_root, drive_data) for c in ORDER_NAMES]
            va_paths = [ensure_file(size, "val", CLIP_FILES[c], data_root, drive_data) for c in ORDER_NAMES]
            copied_tr = [CLIP_FILES[c] for c in ORDER_NAMES]
            copied_va = [CLIP_FILES[c] for c in ORDER_NAMES]
            # Sur T4 (12.7 Go RAM), evite de charger 3x2.8 Go + val en RAM si non mean_pool
            preload_tr = True if (mean_pool or ram_gb >= 20.0 or args.quick) else False
            if not preload_tr:
                print(f"[order] RAM={ram_gb:.1f} Go < 20 Go: utilisation mmap pour clip train", flush=True)
            train_ds = OrderDataset(clip_paths=tr_paths, mean_pool=mean_pool, preload=preload_tr, max_clips=max_tr)
            val_ds = OrderDataset(clip_paths=va_paths, mean_pool=mean_pool, preload=True, max_clips=max_va)
        else:
            fn = KEY_TO_FILE[key]
            tr_x = ensure_file(size, "train", fn, data_root, drive_data)
            va_x = ensure_file(size, "val", fn, data_root, drive_data)
            tr_perm = ensure_file(size, "train", "perm.npy", data_root, drive_data)
            va_perm = ensure_file(size, "val", "perm.npy", data_root, drive_data)
            copied_tr = [fn]
            copied_va = [fn]
            train_ds = OrderDataset(x_path=tr_x, perm_path=tr_perm, mean_pool=mean_pool, preload=True, max_clips=max_tr)
            val_ds = OrderDataset(x_path=va_x, perm_path=va_perm, mean_pool=mean_pool, preload=True, max_clips=max_va)

        D = train_ds.D
        val_loader = make_loader(val_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=pin_mem)
        train_loader = None

        for job, seed, rdir in items:
            try:
                rdir.mkdir(parents=True, exist_ok=True)
                ckpt_path = rdir / ".mid.ckpt.pt"
                if args.force and ckpt_path.exists():
                    ckpt_path.unlink()

                set_seed(seed)
                hdim = int(job.get("hidden_dim", 64))
                model = build_model(job, D, c_ord, hdim).to(device)
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                train_loader = make_loader(train_ds, batch_size=bs, shuffle=True, seed=seed, num_workers=0, pin_memory=pin_mem)
                meta = {
                    "task": "order_clf",
                    "size": size,
                    "key": key,
                    "encoder_dir": KEY_TO_DIR[key],
                    "size_dir": SIZE_TO_DIR[size],
                    "job_name": job["name"],
                    "arch": job["arch"],
                    "hidden_dim": hdim,
                    "kwargs": job.get("kwargs", {}),
                    "batch_size": bs,
                    "feature_dropout": feat_drop,
                    "scheduler": sched_name or "none",
                    "quick": args.quick,
                }
                print(f"\n--- [order] {KEY_TO_DIR[key]}/{SIZE_TO_DIR[size]}/{job['name']}/seed_{seed} ({n_params:,} params) ---", flush=True)
                h, artifacts = train(
                    model,
                    train_loader,
                    val_loader,
                    lr=lr,
                    weight_decay=wd,
                    max_iter=epochs,
                    seed=seed,
                    val_every=val_every,
                    feature_dropout=feat_drop,
                    scheduler=sched_name,
                    meta=meta,
                    ckpt_path=ckpt_path,
                    return_artifacts=True,
                )

                best_preds = artifacts.get("best_val_preds")
                if best_preds is None:
                    best_preds = artifacts.get("last_val_preds")
                if best_preds is not None:
                    per_ord, acc_ssv2, acc_fwd_rev, tot_ssv2 = _order_per_ssv2_class(best_preds, val_y_ssv2)
                    h["order_per_condition"] = per_ord
                    h["order_acc_per_ssv2_class"] = acc_ssv2
                    h["order_fwd_rev_acc_per_ssv2_class"] = acc_fwd_rev
                    h["ssv2_class_total"] = tot_ssv2

                save_run(rdir, h, model=model, artifacts=artifacts)
                if ckpt_path.exists():
                    ckpt_path.unlink()
                completed += 1
                ord_str = " ".join(f"{k}={100*v:.1f}%" for k, v in h.get("order_per_condition", {}).items())
                print(
                    f"[done] {job['name']} | best={100*h['best_val_acc']:.2f}% (ep {h['best_epoch']}) | "
                    f"{ord_str} | {h['total_time_s']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                log_error(out_dir, rdir, exc)
                print(f"[FAIL] {rdir}: {type(exc).__name__}: {exc}", flush=True)
                if args.fail_fast:
                    raise

        del train_ds, val_ds, val_loader, train_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if args.cleanup_local:
            later = group_keys[g_idx + 1:]
            if not any(s == size and k == key for (s, k, _) in later):
                cleanup_local_files(size, "train", copied_tr, data_root, drive_data)
                cleanup_local_files(size, "val", copied_va, data_root, drive_data)

    print(f"[order] FIN: completed={completed} | skipped={skipped} | failed={failed}", flush=True)
    return 1 if failed else 0


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    s = a[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j] == s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    return _pearson(_rankdata(x), _rankdata(y))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def summarize_option2(option1_dir: Path, out_dir: Path) -> None:
    analyse_dir = out_dir / "analyse"
    analyse_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ablation summary
    abl_dir = out_dir / "ablation"
    abl_groups = defaultdict(list)
    if abl_dir.exists():
        for p in sorted(abl_dir.rglob("ablation.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            abl_groups[(d["size"], d["job_name"], d["key"])].append(d)

    abl_lines = ["# Option 2 — Ablation d'ordre (Top-1 % et chutes vs normal)"]
    abl_rows = []
    for size in SIZE_ORDER:
        sub = {k: v for k, v in abl_groups.items() if k[0] == size}
        if not sub:
            continue
        abl_lines.append(f"\n## {size}\n")
        abl_lines.append("| Model | Key | n | Normal (%) | Reversed (%) | Δ Rev | Shuffled (%) | Δ Shuf | Strided (%) | Δ Stride |")
        abl_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for model in sorted({k[1] for k in sub}):
            for key in KEY_ORDER:
                if (size, model, key) not in sub:
                    continue
                items = sub[(size, model, key)]
                vals = {}
                for cond in CONDITIONS:
                    xs = [100.0 * it["results"][cond]["top1"] for it in items if cond in it["results"]]
                    vals[cond] = (float(np.mean(xs)), float(np.std(xs))) if xs else (float("nan"), float("nan"))
                norm = vals["normal"][0]
                d_rev = vals["reversed"][0] - norm
                d_shuf = vals["shuffled"][0] - norm
                d_str = vals["strided"][0] - norm
                abl_lines.append(
                    f"| `{model}` | `{key}` | {len(items)} | "
                    f"{norm:.2f} ± {vals['normal'][1]:.2f} | "
                    f"{vals['reversed'][0]:.2f} | {d_rev:+.2f} | "
                    f"{vals['shuffled'][0]:.2f} | {d_shuf:+.2f} | "
                    f"{vals['strided'][0]:.2f} | {d_str:+.2f} |"
                )
                abl_rows.append({
                    "size": size,
                    "model": model,
                    "key": key,
                    "n": len(items),
                    "normal_mean": round(norm, 4),
                    "normal_std": round(vals["normal"][1], 4),
                    "reversed_mean": round(vals["reversed"][0], 4),
                    "delta_rev": round(d_rev, 4),
                    "shuffled_mean": round(vals["shuffled"][0], 4),
                    "delta_shuf": round(d_shuf, 4),
                    "strided_mean": round(vals["strided"][0], 4),
                    "delta_stride": round(d_str, 4),
                })
    if abl_rows:
        _atomic_write_text(analyse_dir / "option2_ablation.md", "\n".join(abl_lines) + "\n")
        _write_csv(analyse_dir / "option2_ablation.csv", abl_rows)

    # 2. Order classifier summary
    ord_dir = out_dir / "order_clf"
    ord_groups = defaultdict(list)
    if ord_dir.exists():
        for p in sorted(ord_dir.rglob("metrics.json")):
            h = json.loads(p.read_text(encoding="utf-8"))
            m = h.get("meta") or {}
            ord_groups[(m["size"], m["job_name"], m["key"])].append(h)

    ord_lines = ["# Option 2 — Classifieur d'ordre (3 classes : normal / reversed / shuffled)"]
    ord_rows = []
    for size in SIZE_ORDER:
        sub = {k: v for k, v in ord_groups.items() if k[0] == size}
        if not sub:
            continue
        ord_lines.append(f"\n## {size}\n")
        ord_lines.append("| Order Head | Key | Params | n | Best Acc (%) | Normal (%) | Reversed (%) | Shuffled (%) | Time (s) |")
        ord_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for model in sorted({k[1] for k in sub}):
            for key in KEY_ORDER:
                if (size, model, key) not in sub:
                    continue
                items = sub[(size, model, key)]
                bests = [100.0 * x["best_val_acc"] for x in items]
                p_norm = [100.0 * x["order_per_condition"]["normal"] for x in items if "order_per_condition" in x]
                p_rev = [100.0 * x["order_per_condition"]["reversed"] for x in items if "order_per_condition" in x]
                p_shuf = [100.0 * x["order_per_condition"]["shuffled"] for x in items if "order_per_condition" in x]
                times = [x.get("total_time_s", 0.0) for x in items]
                ord_lines.append(
                    f"| `{model}` | `{key}` | {items[0].get('nb_parm', 0):,} | {len(items)} | "
                    f"{np.mean(bests):.2f} ± {np.std(bests):.2f} | "
                    f"{np.mean(p_norm) if p_norm else float('nan'):.2f} | "
                    f"{np.mean(p_rev) if p_rev else float('nan'):.2f} | "
                    f"{np.mean(p_shuf) if p_shuf else float('nan'):.2f} | {np.mean(times):.1f} |"
                )
                ord_rows.append({
                    "size": size,
                    "order_head": model,
                    "key": key,
                    "params": items[0].get("nb_parm", 0),
                    "n": len(items),
                    "best_mean": round(float(np.mean(bests)), 4),
                    "best_std": round(float(np.std(bests)), 4),
                    "normal_acc": round(float(np.mean(p_norm)), 4) if p_norm else None,
                    "reversed_acc": round(float(np.mean(p_rev)), 4) if p_rev else None,
                    "shuffled_acc": round(float(np.mean(p_shuf)), 4) if p_shuf else None,
                    "time_s_mean": round(float(np.mean(times)), 2),
                })
    if ord_rows:
        _atomic_write_text(analyse_dir / "option2_order.md", "\n".join(ord_lines) + "\n")
        _write_csv(analyse_dir / "option2_order.csv", ord_rows)

    # 3. Correlation order_acc vs action_acc (and vs ablation drops) per SSv2 class
    opt1_cls = defaultdict(list)
    if option1_dir.exists():
        for p in sorted(option1_dir.rglob("metrics.json")):
            h = json.loads(p.read_text(encoding="utf-8"))
            m = h.get("meta") or {}
            if m.get("size") and m.get("key") and m.get("job_name") and h.get("per_class_acc"):
                opt1_cls[(m["size"], m["job_name"], m["key"])].append(h["per_class_acc"])

    corr_lines = ["# Option 2 — Corrélation `order_acc` vs `action_acc` & chutes d'ablation (174 classes)"]
    corr_rows = []
    for (size, ord_head, key), ord_items in sorted(ord_groups.items()):
        cls_dicts = [x["order_acc_per_ssv2_class"] for x in ord_items if x.get("order_acc_per_ssv2_class")]
        fr_dicts = [x["order_fwd_rev_acc_per_ssv2_class"] for x in ord_items if x.get("order_fwd_rev_acc_per_ssv2_class")]
        if not cls_dicts:
            continue
        common_cls = sorted(set.intersection(*(set(d.keys()) for d in cls_dicts)), key=int)
        ord_vec = {c: float(np.mean([d[c] for d in cls_dicts])) for c in common_cls}
        fr_vec = {c: float(np.mean([d[c] for d in fr_dicts])) for c in common_cls} if fr_dicts else {}

        for (s2, act_model, k2), act_dicts in sorted(opt1_cls.items()):
            if s2 != size or k2 != key:
                continue
            shared = [c for c in common_cls if all(c in ad for ad in act_dicts)]
            if len(shared) < 10:
                continue
            x_ord = np.array([ord_vec[c] for c in shared], dtype=np.float64)
            y_act = np.array([np.mean([ad[c] for ad in act_dicts]) for c in shared], dtype=np.float64)
            r_act, rho_act = _pearson(x_ord, y_act), _spearman(x_ord, y_act)

            r_drev = rho_drev = r_dshuf = rho_dshuf = float("nan")
            abl_items = abl_groups.get((size, act_model, key), [])
            if abl_items and all("normal" in it["results"] and "reversed" in it["results"] for it in abl_items):
                shared_a = [c for c in shared if all(c in it["results"]["normal"]["per_class_acc"] for it in abl_items)]
                if len(shared_a) >= 10:
                    xa = np.array([ord_vec[c] for c in shared_a], dtype=np.float64)
                    xfr = np.array([fr_vec[c] for c in shared_a], dtype=np.float64) if fr_vec else xa
                    drev = np.array([
                        np.mean([it["results"]["normal"]["per_class_acc"][c] - it["results"]["reversed"]["per_class_acc"][c] for it in abl_items])
                        for c in shared_a
                    ])
                    dshuf = np.array([
                        np.mean([it["results"]["normal"]["per_class_acc"][c] - it["results"]["shuffled"]["per_class_acc"][c] for it in abl_items])
                        for c in shared_a
                    ])
                    r_drev, rho_drev = _pearson(xfr, drev), _spearman(xfr, drev)
                    r_dshuf, rho_dshuf = _pearson(xa, dshuf), _spearman(xa, dshuf)

            corr_rows.append({
                "size": size,
                "key": key,
                "order_head": ord_head,
                "action_model": act_model,
                "n_classes": len(shared),
                "pearson_order_vs_action": round(r_act, 4),
                "spearman_order_vs_action": round(rho_act, 4),
                "pearson_fwdrev_vs_drop_rev": round(r_drev, 4) if not np.isnan(r_drev) else None,
                "spearman_fwdrev_vs_drop_rev": round(rho_drev, 4) if not np.isnan(rho_drev) else None,
                "pearson_order_vs_drop_shuf": round(r_dshuf, 4) if not np.isnan(r_dshuf) else None,
                "spearman_order_vs_drop_shuf": round(rho_dshuf, 4) if not np.isnan(rho_dshuf) else None,
            })

    if corr_rows:
        corr_lines.append("\n| Size | Key | Order Head | Action Model | r (order vs action) | ρ (order vs action) | r (fwd/rev vs Δrev) | r (order vs Δshuf) |")
        corr_lines.append("|---|---|---|---|---:|---:|---:|---:|")
        for r in corr_rows:
            ra = f"{r['pearson_order_vs_action']:+.3f}" if not np.isnan(r["pearson_order_vs_action"]) else "—"
            sa = f"{r['spearman_order_vs_action']:+.3f}" if not np.isnan(r["spearman_order_vs_action"]) else "—"
            rd = f"{r['pearson_fwdrev_vs_drop_rev']:+.3f}" if r["pearson_fwdrev_vs_drop_rev"] is not None else "—"
            rs = f"{r['pearson_order_vs_drop_shuf']:+.3f}" if r["pearson_order_vs_drop_shuf"] is not None else "—"
            corr_lines.append(
                f"| `{r['size']}` | `{r['key']}` | `{r['order_head']}` | `{r['action_model']}` | "
                f"{ra} | {sa} | {rd} | {rs} |"
            )
        _atomic_write_text(analyse_dir / "option2_correlation.md", "\n".join(corr_lines) + "\n")
        _write_csv(analyse_dir / "option2_correlation.csv", corr_rows)

    print(f"[analyse] Option 2 sauvegarde dans {analyse_dir}", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Runner Option 2 : ablation d'ordre, classifieur d'ordre 3 classes & correlation")
    ap.add_argument("--config", required=True, help="Chemin du JSON de config Option 2 (ex: configs/option2_isaac.json)")
    ap.add_argument("--tasks", nargs="+", default=None, choices=["ablation", "order", "summarize"])
    ap.add_argument("--only", nargs="+", help="Filtrer sur certains noms de modeles")
    ap.add_argument("--sizes", nargs="+", choices=list(SIZE_TO_DIR))
    ap.add_argument("--keys", nargs="+", choices=list(KEY_TO_FILE))
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--drive-data", type=Path)
    ap.add_argument("--option1-dir", type=Path, help="Dossier logs Option 1 contenant les best_model.pt")
    ap.add_argument("--out-dir", type=Path, help="Dossier racine de sortie Option 2")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Smoke test: 512 train / 256 val, 2 epochs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--cleanup-local", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    common = cfg["common"]

    data_root = args.data_root if args.data_root is not None else Path(common["data_root"])
    drive_data = args.drive_data if args.drive_data is not None else (Path(common["drive_data"]) if common.get("drive_data") else None)
    option1_dir = args.option1_dir if args.option1_dir is not None else Path(common["option1_dir"])
    out_dir = args.out_dir if args.out_dir is not None else Path(common["out_dir"])
    device = pick_device(args.device)
    tasks = args.tasks if args.tasks is not None else list(cfg.get("tasks", ["ablation", "order", "summarize"]))

    print(f"Option 2 | config={args.config} | tasks={tasks} | device={device} | out_dir={out_dir}", flush=True)

    rc = 0
    if "ablation" in tasks:
        rc |= run_ablation(args, cfg, device, data_root, drive_data, option1_dir, out_dir)
    if "order" in tasks:
        rc |= run_order_clf(args, cfg, device, data_root, drive_data, out_dir)
    if "summarize" in tasks and not args.dry_run:
        try:
            summarize_option2(option1_dir, out_dir)
        except Exception as exc:
            print(f"[analyse] avertissement: {exc}", flush=True)
            traceback.print_exc()
    return rc


if __name__ == "__main__":
    sys.exit(main())
