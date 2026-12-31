import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

DIR_TO_KEY = {"DINOV3": "dino", "VJEPA_image": "image", "VJEPA_video": "clip"}
DIR_TO_SIZE = {"Vit_B": "vitb", "Vit_L": "vitl"}
KEY_ORDER = ["dino", "image", "clip"]
SIZE_ORDER = ["vitl", "vitb"]


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def parse_record(path: Path) -> dict:
    h = json.loads(path.read_text(encoding="utf-8"))
    meta = h.get("meta") or {}
    parts = path.parts
    size = meta.get("size") or (DIR_TO_SIZE.get(parts[-4], parts[-4]) if len(parts) >= 4 else "?")
    key = meta.get("key") or (DIR_TO_KEY.get(parts[-5], parts[-5]) if len(parts) >= 5 else "?")
    model = meta.get("job_name") or (parts[-3] if len(parts) >= 3 else h.get("model_class", "?"))
    seed = h.get("seed")
    if seed is None and len(parts) >= 2 and parts[-2].startswith("seed_"):
        seed = int(parts[-2].replace("seed_", ""))

    last_acc = h.get("last_val_acc")
    if last_acc is None and h.get("val loss"):
        last_acc = list(h["val loss"].values())[-1][1]
    best_acc = h.get("best_val_acc") if h.get("best_val_acc") is not None else last_acc
    best_top5 = h.get("best_val_top5")
    if best_top5 is None and h.get("val_top5"):
        best_top5 = max(h["val_top5"].values())

    return {
        "size": size,
        "model": model,
        "key": key,
        "seed": seed,
        "params": h.get("nb_parm", 0),
        "last": 100.0 * last_acc if last_acc is not None else float("nan"),
        "best": 100.0 * best_acc if best_acc is not None else float("nan"),
        "top5": 100.0 * best_top5 if best_top5 is not None else float("nan"),
        "time_s": float(h.get("total_time_s", 0.0)),
        "ts": h.get("timestamp") or "",
        "path": str(path),
    }


def summarize_dir(out_dir: Path, md_path: Path | None = None, csv_path: Path | None = None, print_md: bool = True) -> str:
    latest = {}
    for p in sorted(out_dir.rglob("metrics.json")):
        rec = parse_record(p)
        rk = (rec["size"], rec["model"], rec["key"], rec["seed"])
        if rk not in latest or rec["ts"] >= latest[rk]["ts"]:
            latest[rk] = rec

    if not latest:
        msg = f"Aucun metrics.json trouve dans {out_dir}"
        if print_md:
            print(msg)
        return ""

    grouped = defaultdict(list)
    for rec in latest.values():
        grouped[(rec["size"], rec["model"], rec["key"])].append(rec)

    lines = ["# Analyse Option 1"]
    csv_rows = []
    sizes = [s for s in SIZE_ORDER if any(r["size"] == s for r in latest.values())]
    sizes += sorted({r["size"] for r in latest.values()} - set(sizes))

    for size in sizes:
        lines.append(f"\n## {size}\n")
        lines.append("| Model | Key | Params | Last (%) | Best (%) | Top5 (%) | Time (s) | n |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        models = sorted({m for (s, m, _) in grouped if s == size})
        best_map = {}

        for model in models:
            keys = [k for k in KEY_ORDER if (size, model, k) in grouped]
            keys += sorted({k for (s, m, k) in grouped if s == size and m == model} - set(keys))
            for key in keys:
                runs = grouped[(size, model, key)]
                params = runs[0]["params"]
                lasts = [r["last"] for r in runs]
                bests = [r["best"] for r in runs]
                top5s = [r["top5"] for r in runs]
                times = [r["time_s"] for r in runs]
                best_map[(model, key)] = float(np.nanmean(bests))
                n = len(runs)
                lines.append(
                    f"| `{model}` | `{key}` | {params:,} | "
                    f"{np.nanmean(lasts):.2f} ± {np.nanstd(lasts):.2f} | "
                    f"{np.nanmean(bests):.2f} ± {np.nanstd(bests):.2f} | "
                    f"{np.nanmean(top5s):.2f} | {np.mean(times):.1f} | {n} |"
                )
                csv_rows.append({
                    "size": size,
                    "model": model,
                    "key": key,
                    "params": params,
                    "last_mean": round(float(np.nanmean(lasts)), 4),
                    "last_std": round(float(np.nanstd(lasts)), 4),
                    "best_mean": round(float(np.nanmean(bests)), 4),
                    "best_std": round(float(np.nanstd(bests)), 4),
                    "top5_mean": round(float(np.nanmean(top5s)), 4),
                    "time_s_mean": round(float(np.mean(times)), 2),
                    "n": n,
                })

        lines.append("\n### Ecarts (Best Top-1, points)\n")
        for model in models:
            gaps = []
            if (model, "clip") in best_map and (model, "dino") in best_map:
                gaps.append(f"clip-dino={best_map[(model, 'clip')] - best_map[(model, 'dino')]:+.2f}")
            if (model, "image") in best_map and (model, "dino") in best_map:
                gaps.append(f"image-dino={best_map[(model, 'image')] - best_map[(model, 'dino')]:+.2f}")
            if gaps:
                lines.append(f"- `{model}` : " + ", ".join(gaps))

        for key in KEY_ORDER:
            pairs = [
                ("Transformer_rope", "Transformer_nope"),
                ("Looped_2x3_rope", "Looped_2x3_nope"),
                ("Looped_2x3_rope", "Transformer_rope"),
                ("Looped_1x3_rope", "Looped_1x3_nope"),
                ("Looped_1x3_rope", "Transformer_rope"),
                ("Mamba", "GRU"),
            ]
            gaps = [
                f"{a}-{b}={best_map[(a, key)] - best_map[(b, key)]:+.2f}"
                for a, b in pairs
                if (a, key) in best_map and (b, key) in best_map
            ]
            if gaps:
                lines.append(f"- `{key}` : " + ", ".join(gaps))

    md_text = "\n".join(lines) + "\n"
    if print_md:
        print(md_text)

    if md_path is not None:
        _atomic_write(md_path, md_text)
        if print_md:
            print(f"[saved] {md_path}")

    if csv_path is not None and csv_rows:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = csv_path.with_name(f".{csv_path.name}.tmp.{os.getpid()}")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, csv_path)
        if print_md:
            print(f"[saved] {csv_path}")

    return md_text


def main():
    ap = argparse.ArgumentParser(description="Synthese des runs Option 1")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs"))
    ap.add_argument("--md", type=Path, default=None, help="Chemin du fichier Markdown (defaut: <out-dir>/analyse/summary.md si --save)")
    ap.add_argument("--csv", type=Path, default=None, help="Chemin du fichier CSV")
    ap.add_argument("--save", action="store_true", help="Sauvegarde dans <out-dir>/analyse/summary.{md,csv}")
    args = ap.parse_args()

    md_path = args.md or (args.out_dir / "analyse" / "summary.md" if args.save else None)
    csv_path = args.csv or (args.out_dir / "analyse" / "summary.csv" if args.save else None)
    summarize_dir(args.out_dir, md_path=md_path, csv_path=csv_path, print_md=True)


if __name__ == "__main__":
    main()
