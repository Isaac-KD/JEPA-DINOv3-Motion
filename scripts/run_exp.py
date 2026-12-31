import argparse
import gc
import json
import os
import shutil
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from scripts.summarize import summarize_dir
from src.data import SSv2FeaturesDataset, make_loader
from src.model import CNN, GRU, MLP, TCN, LinearProbing, Mamba, Transformer
from src.train import save_run, set_seed, train

ARCHS = {
    "LinearProbing": LinearProbing,
    "MLP": MLP,
    "CNN": CNN,
    "TCN": TCN,
    "Transformer": Transformer,
    "GRU": GRU,
    "Mamba": Mamba,
}
KEY_TO_FILE = {
    "dino": "dinov3_frame.npy",
    "image": "vjepa_img_frame.npy",
    "clip": "vjepa_clip.npy",
}
KEY_TO_DIR = {
    "dino": "DINOV3",
    "image": "VJEPA_image",
    "clip": "VJEPA_video",
}
SIZE_TO_DIR = {
    "vitb": "Vit_B",
    "vitl": "Vit_L",
}
SIZE_TO_DIM = {
    "vitb": 768,
    "vitl": 1024,
}


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def build_model(job: dict, D: int, c: int, hidden_dim: int):
    arch = job["arch"]
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch: {arch} (dispo: {list(ARCHS)})")
    cls = ARCHS[arch]
    kw = dict(job.get("kwargs", {}))
    if arch == "LinearProbing":
        return cls(D, c=c, **kw)
    return cls(D, c=c, hidden_dim=hidden_dim, **kw)


def run_output_dir(out_dir: Path, key: str, size: str, job_name: str, seed: int) -> Path:
    return out_dir / KEY_TO_DIR[key] / SIZE_TO_DIR[size] / job_name / f"seed_{seed}"


def ensure_local(size: str, filename: str, data_root: Path, drive_data: Path | None) -> tuple[tuple[Path, Path], tuple[Path, Path]]:
    paths = {}
    for split in ("train", "val"):
        dst_dir = data_root / size / split
        for name in (filename, "label.npy"):
            dst = dst_dir / name
            if not dst.exists():
                if drive_data is None:
                    raise FileNotFoundError(f"Fichier introuvable: {dst}")
                src = drive_data / size / split / name
                if not src.exists():
                    raise FileNotFoundError(f"Fichier introuvable (local et drive): {dst} / {src}")
                dst_dir.mkdir(parents=True, exist_ok=True)
                tmp = dst_dir / f".{name}.part.{os.getpid()}"
                print(f"[copy] {src} -> {dst}", flush=True)
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
        paths[split] = (dst_dir / filename, dst_dir / "label.npy")
    return paths["train"], paths["val"]


def check_data_exists(size: str, filename: str, data_root: Path, drive_data: Path | None) -> None:
    for split in ("train", "val"):
        for name in (filename, "label.npy"):
            loc = data_root / size / split / name
            drv = (drive_data / size / split / name) if drive_data is not None else None
            if not loc.exists() and (drv is None or not drv.exists()):
                raise FileNotFoundError(f"Missing {size}/{split}/{name} in {data_root}" + (f" or {drive_data}" if drive_data else ""))


def preflight(jobs: list[dict], pairs: list[tuple[str, str, bool]], c: int, hidden_dim: int, data_root: Path, drive_data: Path | None, device: torch.device | None = None, check_files: bool = True) -> dict[tuple[str, str], int]:
    dev = device if device is not None else torch.device("cpu")
    params = {}
    sizes_needed = sorted({s for s, _, _ in pairs})
    print("[preflight] Verification des modeles...", flush=True)
    for job in jobs:
        mean_pool = job["arch"] == "LinearProbing"
        for size in sizes_needed:
            if size not in job["sizes"]:
                continue
            D = SIZE_TO_DIM[size]
            m = build_model(job, D, c, hidden_dim).to(dev)
            n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
            params[(job["name"], size)] = n_p
            if mean_pool:
                x = torch.randn(2, D, device=dev)
                lg, pr = m(x)
                assert lg.shape == (2, c) and pr.shape == (2,)
                lg.sum().backward()
            else:
                for T in (16, 8):
                    x = torch.randn(2, T, D, device=dev)
                    lg, pr = m(x)
                    assert lg.shape == (2, c) and pr.shape == (2,)
                    m.zero_grad(set_to_none=True)
                    lg.sum().backward()
            tag = f" [{m.backend}]" if hasattr(m, "backend") else ""
            print(f"  OK {job['name']:18s} {size} ({D}) : {n_p:>10,} params{tag}", flush=True)
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    if check_files:
        print("[preflight] Verification des fichiers .npy...", flush=True)
        seen = set()
        for size, key, _ in pairs:
            if (size, key) in seen:
                continue
            seen.add((size, key))
            check_data_exists(size, KEY_TO_FILE[key], data_root, drive_data)
            print(f"  OK {size}/{key} ({KEY_TO_FILE[key]})", flush=True)
    return params


def log_error(out_dir: Path, run_dir: Path, exc: Exception) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    err_file = out_dir / "errors.log"
    ts = datetime.now(timezone.utc).isoformat()
    tb = traceback.format_exc()
    with open(err_file, "a", encoding="utf-8") as f:
        f.write(f"\n[{ts}] FAIL {run_dir}\n{type(exc).__name__}: {exc}\n{tb}\n")
        f.flush()
        os.fsync(f.fileno())


def parse_args():
    ap = argparse.ArgumentParser(description="Runner robuste Option 1 (JEPA-DINOv3-Motion)")
    ap.add_argument("--config", required=True, help="Chemin du JSON de config")
    ap.add_argument("--only", nargs="+", help="Filtrer sur certains noms de jobs")
    ap.add_argument("--sizes", nargs="+", choices=list(SIZE_TO_DIR), help="Filtrer sizes")
    ap.add_argument("--keys", nargs="+", choices=list(KEY_TO_FILE), help="Filtrer keys")
    ap.add_argument("--seeds", nargs="+", type=int, help="Surcharger les seeds")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--data-root", type=Path, help="Dossier local contenant <size>/<split>/*.npy")
    ap.add_argument("--drive-data", type=Path, help="Dossier Drive source pour copie auto")
    ap.add_argument("--out-dir", type=Path, help="Dossier racine de sortie")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--val-every", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Smoke test: 512 train / 256 val, 2 epochs")
    ap.add_argument("--force", action="store_true", help="Relancer meme si metrics.json existe")
    ap.add_argument("--fail-fast", action="store_true", help="Stopper au 1er crash")
    ap.add_argument("--cleanup-local", action="store_true", help="Supprimer les .npy locaux apres chaque paire")
    ap.add_argument("--compile", default="mamba", choices=["none", "mamba", "all"], help="Activer torch.compile sur CUDA (defaut: mamba si pur PyTorch)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    common = cfg["common"]

    hidden_dim = int(common["hidden_dim"])
    c = int(common["num_classes"])
    bs = int(args.batch_size if args.batch_size is not None else common["batch_size"])
    lr = float(common["lr"])
    wd = float(common["weight_decay"])
    feat_drop = float(common.get("feature_dropout", 0.0))
    sched_name = common.get("scheduler")
    epochs = int(args.epochs if args.epochs is not None else common["epochs"])
    val_every = int(args.val_every if args.val_every is not None else common.get("val_every", 5))
    keys = args.keys if args.keys is not None else list(common["keys"])
    data_root = args.data_root if args.data_root is not None else Path(common["data_root"])
    drive_data = args.drive_data if args.drive_data is not None else (Path(common["drive_data"]) if common.get("drive_data") else None)
    out_dir = args.out_dir if args.out_dir is not None else Path(common["out_dir"])

    if args.quick:
        epochs = min(epochs, 2)
        val_every = 1

    device = pick_device(args.device)
    pin_mem = device.type == "cuda"

    jobs = cfg["jobs"]
    if args.only is not None:
        wanted = set(args.only)
        jobs = [j for j in jobs if j["name"] in wanted]
        missing = wanted - {j["name"] for j in jobs}
        if missing:
            raise ValueError(f"Jobs inconnus dans --only: {sorted(missing)}")

    # Group runs by (size, key, mean_pool) so each .npy is loaded once per mode
    grouped = defaultdict(list)
    total_runs = 0
    skipped_runs = 0
    for job in jobs:
        mean_pool = job["arch"] == "LinearProbing"
        for size, cfg_seeds in job["sizes"].items():
            if args.sizes is not None and size not in args.sizes:
                continue
            seeds = args.seeds if args.seeds is not None else cfg_seeds
            for key in keys:
                for seed in seeds:
                    total_runs += 1
                    rdir = run_output_dir(out_dir, key, size, job["name"], seed)
                    done = (rdir / "metrics.json").exists()
                    if done and not args.force:
                        skipped_runs += 1
                        continue
                    grouped[(size, key, mean_pool)].append((job, seed, rdir))

    todo_runs = total_runs - skipped_runs
    pairs = list(grouped.keys())
    print(f"Config: {args.config} | device={device} | out_dir={out_dir}", flush=True)
    print(f"Plan: total={total_runs} | todo={todo_runs} | skipped={skipped_runs}", flush=True)

    if todo_runs == 0:
        print("Rien a faire, tous les runs sont deja termines.", flush=True)
        if not args.dry_run:
            try:
                analyse_dir = out_dir / "analyse"
                summarize_dir(out_dir, md_path=analyse_dir / "summary.md", csv_path=analyse_dir / "summary.csv", print_md=False)
                print(f"[analyse] mis a jour : {analyse_dir / 'summary.md'} et {analyse_dir / 'summary.csv'}", flush=True)
            except Exception as exc:
                print(f"[analyse] avertissement: {exc}", flush=True)
        return 0

    preflight(jobs, pairs, c, hidden_dim, data_root, drive_data, device=device, check_files=True)

    print("\nRuns a executer :", flush=True)
    for (size, key, mp), items in grouped.items():
        print(f"  [{size} / {key} / mean_pool={mp}] ({len(items)} runs)", flush=True)
        for job, seed, rdir in items:
            tag = " [RESUME]" if (rdir / ".mid.ckpt.pt").exists() and not args.force else ""
            print(f"    - {rdir}{tag}", flush=True)

    if args.dry_run:
        print("\n[dry-run] Aucun entrainement lance.", flush=True)
        return 0

    completed = 0
    failed = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for (size, key, mean_pool), items in grouped.items():
        filename = KEY_TO_FILE[key]
        (x_tr, y_tr), (x_va, y_va) = ensure_local(size, filename, data_root, drive_data)
        print(f"\n=== Load {size} / {key} (mean_pool={mean_pool}) ===", flush=True)
        train_ds = SSv2FeaturesDataset(x_tr, y_tr, mean_pool=mean_pool, preload=True)
        val_ds = SSv2FeaturesDataset(x_va, y_va, mean_pool=mean_pool, preload=True)

        if args.quick:
            train_ds.x = train_ds.x[:512]
            train_ds.y = train_ds.y[:512]
            val_ds.x = val_ds.x[:256]
            val_ds.y = val_ds.y[:256]

        D = int(train_ds.x.shape[-1])
        val_loader = make_loader(val_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=pin_mem)
        train_loader = None

        for job, seed, rdir in items:
            try:
                rdir.mkdir(parents=True, exist_ok=True)
                ckpt_path = rdir / ".mid.ckpt.pt"
                if args.force and ckpt_path.exists():
                    ckpt_path.unlink()

                set_seed(seed)
                raw_model = build_model(job, D, c, hidden_dim).to(device)
                n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
                backend = getattr(raw_model, "backend", None)
                should_compile = (
                    device.type == "cuda"
                    and (args.compile == "all" or (args.compile == "mamba" and job["arch"] == "Mamba" and backend == "pytorch"))
                )
                model = raw_model
                compiled = False
                if should_compile:
                    try:
                        model = torch.compile(raw_model)
                        compiled = True
                        print(f"[compile] torch.compile actif pour {job['name']}", flush=True)
                    except Exception as exc:
                        print(f"[compile] avertissement, continue en eager: {exc}", flush=True)
                train_loader = make_loader(train_ds, batch_size=bs, shuffle=True, seed=seed, num_workers=0, pin_memory=pin_mem)
                meta = {
                    "size": size,
                    "key": key,
                    "encoder_dir": KEY_TO_DIR[key],
                    "size_dir": SIZE_TO_DIR[size],
                    "job_name": job["name"],
                    "arch": job["arch"],
                    "hidden_dim": hidden_dim,
                    "kwargs": job.get("kwargs", {}),
                    "batch_size": bs,
                    "feature_dropout": feat_drop,
                    "scheduler": sched_name or "none",
                    "quick": args.quick,
                    "compiled": compiled,
                }
                if backend is not None:
                    meta["mamba_backend"] = backend
                print(f"\n--- {KEY_TO_DIR[key]}/{SIZE_TO_DIR[size]}/{job['name']}/seed_{seed} ({n_params:,} params) ---", flush=True)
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
                save_run(rdir, h, model=model, artifacts=artifacts)
                if ckpt_path.exists():
                    ckpt_path.unlink()
                completed += 1
                print(
                    f"[done] {job['name']} | last={100*h['last_val_acc']:.2f}% | "
                    f"best={100*h['best_val_acc']:.2f}% (ep {h['best_epoch']}) | "
                    f"top5={100*h['best_val_top5']:.2f}% | {h['total_time_s']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                failed.append((str(rdir), f"{type(exc).__name__}: {exc}"))
                log_error(out_dir, rdir, exc)
                print(f"[FAIL] {rdir}: {type(exc).__name__}: {exc}", flush=True)
                if args.fail_fast:
                    raise

        del train_ds, val_ds, val_loader, train_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if args.cleanup_local and drive_data is not None and data_root.resolve() != drive_data.resolve():
            later_groups = list(grouped.keys())[list(grouped.keys()).index((size, key, mean_pool)) + 1:]
            if not any(s == size and k == key for (s, k, _) in later_groups):
                for split in ("train", "val"):
                    p = data_root / size / split / filename
                    backup = drive_data / size / split / filename
                    if p.exists() and backup.exists():
                        p.unlink()
                        print(f"[cleanup] supprime {p}", flush=True)

    print(f"\n=== FIN: completed={completed} | skipped={skipped_runs} | failed={len(failed)} ===", flush=True)
    try:
        analyse_dir = out_dir / "analyse"
        summarize_dir(out_dir, md_path=analyse_dir / "summary.md", csv_path=analyse_dir / "summary.csv", print_md=False)
        print(f"[analyse] sauvegarde : {analyse_dir / 'summary.md'} et {analyse_dir / 'summary.csv'}", flush=True)
    except Exception as exc:
        print(f"[analyse] avertissement: {exc}", flush=True)
    if failed:
        for p, msg in failed:
            print(f"  FAIL {p} -> {msg}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
