# Handoff — JEPA-DINOv3-Motion (RecVis Project D)

## 1. Contexte projet
- **Repo** : `/Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion` (`main` propre et pushé sur `origin/main`, commit `89a9b46`).
- **Sujet (`README.md`)** : *What is time?* (Alexis Marouani) — étude SSv2 (174 classes) sur features gelées DINOv3 vs V-JEPA 2.1 (`ViT-B` `D=768`, `ViT-L` `D=1024`).
- **Binôme (Isaac + Samy)** → **Option 1 ET Option 2 sont obligatoires**.
- **Préférences Isaac** : style de code **compact et direct** (comme `src/model.py`), **0 dépendance externe** (stdlib + PyTorch/NumPy uniquement, pas d'Hydra), pas de bidirectionnel sur `GRU` / `Mamba`.

## 2. État actuel (tout est codé, testé et pushé)
- **Étape 2 (`LinearProbing`)** : déjà faite, logs `*_linear.jsonl` présents sur Drive.
- **`src/model.py`** : `LinearProbing`, `MLP`, `CNN` (2× `Conv1d`, `replicate`, `adaptive_avg_pool1d(4)`), `TCN` (3× `Conv1d` dilatées `1, 2, 4` + résiduels + `Dropout1d`), `RoPE`, `TransformerBlock` (Pre-LN, `F.scaled_dot_product_attention`, MLP 4×), `Transformer` (`num_bloc`, `num_loops`, `input_injection`, `rope`, `mean(dim=1)`), `GRU` (`LayerNorm(D)`, unidirectionnel par défaut), `MambaBlock` + `Mamba` (causal, pur PyTorch, `num_bloc=2`). Tous acceptent `T = 4, 8, 16` (prêts pour Option 2).
- **`src/data.py`** : `SSv2FeaturesDataset(preload=True)` charge en `float16` en RAM ; `make_loader` slice des batches entiers (`num_workers=0`, `pin_memory=True` sur CUDA).
- **`src/train.py`** :
  - `train()` logge `train_acc`, `val_top5`, `per_class_acc`, `per_class_total`, `best_val_acc`/`top5`/`epoch`, temps, `git_commit`, `meta`, garde `best_state` CPU + `val_preds` (`uint16`), supporte reprise mid-run via `ckpt_path` (`.mid.ckpt.pt`).
  - `save()` / `save_run()` : écriture atomique `.tmp -> os.replace` + `_safe_fsync` (FUSE-safe) -> `best_model.pt`, `last_model.pt`, `val_preds.npy`, `metrics.json` (écrit en dernier).
  - Seed par défaut : `28092004`.
- **Configs Option 1** (`hidden_dim=256`, `batch_size=256`, `lr=1e-3`, `weight_decay=1e-2`, `epochs=50`, `val_every=5`, `keys=["dino","image","clip"]`) :
  - `configs/isaac.json` (**42 runs**) : `MLP`, `TCN`, `Mamba` (`vitl` seeds `[28092004,0,1]`, `vitb` `[28092004]`) + `Looped_1x3_nope` / `Looped_1x3_rope` (`num_bloc=1, num_loops=3`, `vitl` `[28092004]`).
  - `configs/samy.json` (**48 runs**) : `Transformer_nope` / `Transformer_rope` (`num_bloc=2, num_loops=1`), `CNN`, `GRU` (`vitl` seeds `[28092004,0,1]`, `vitb` `[28092004]`).
- **Scripts d'exécution** :
  - `scripts/run_exp.py` : pre-flight check, groupement `(size, key, mean_pool)`, copie atomique Drive → `/content`, `--cleanup-local` sécurisé (vérifie l'existence du backup Drive), skip si `metrics.json` présent, reprise `.mid.ckpt.pt`, auto-génération `<out_dir>/analyse/summary.{md,csv}` en fin de run.
  - `scripts/summarize.py` : tableaux Markdown + écarts (`clip-dino`, `image-dino`, `rope-nope`, `loop-trans`, `Mamba-GRU`) + export CSV.
  - `ColabScript/run_colab.sh` + `ColabScript/run_until_done.sh` : lanceur Colab CLI (`colab 0.8.0`, ~197 CU dispo, `L4` recommandé : 53 Go RAM + ~2× T4), vérif git push, `caffeinate -i`, retry auto + arrêt après 2 échecs rapides, `trap cleanup` → `colab stop`.
  - Smoke test `--quick` déjà validé sur vrai Colab T4 (`completed=1 | skipped=0 | failed=0`).
- **Google Drive** (`RecVis_Project_D_SSv2`, ID `1qg57hTdm9sinoZm1Na4vSxRS4907cbsu`, compte `kinane.isaac@gmail.com`) :
  - `logs/` (`1-ahvltMFrNMPok93UdccW-G_QTPM3-PS`) : dossiers déjà pré-créés :
    - `{DINOV3, VJEPA_image, VJEPA_video}/{Vit_B, Vit_L}/{MLP, TCN, CNN, GRU, Transformer_nope, Transformer_rope, Mamba}/` (+ `Looped_1x3_nope`, `Looped_1x3_rope` dans `Vit_L/`)
    - `logs/_run_logs/` et `logs/analyse/`
  - Les `seed_<seed>/` sont créés automatiquement par `save_run()`.
- **Docs annexes** : `TacheAfaire.md`, `MAMBA_COLAB.md` (protocole wheels CUDA `mamba-ssm`), `NoteBooks/` (anciens notebooks archivés), `step3_colab/step3.ipynb`.

## 3. Pièges critiques à connaître
1. **`Mamba` pur PyTorch est ~12× plus lent que `TCN`** (boucle 16 pas sur état `[256, 512, 16]` : ~558 ms/batch sur Mac MPS, ~7–10 h sur L4 pour ses 12 runs). Avant de lancer `Mamba`, soit ajouter `--compile` (`torch.compile` sur CUDA en sauvegardant `model._orig_mod.state_dict()`), soit utiliser `mamba-ssm` CUDA (`MAMBA_COLAB.md`).
2. **Ne jamais activer `non_blocking=True` sur MPS** : bug PyTorch MPS qui corrompt silencieusement `y` en `int64` (`non_blocking = device.type == "cuda"` dans `src/train.py` doit rester tel quel).
3. **Ne jamais lancer `--quick` vers le vrai `--out-dir` Drive** (utiliser `--out-dir /tmp/test_quick`), sinon le `metrics.json` factice fait skipper le vrai run.

## 4. Prochaines étapes (dans l'ordre)
1. **Lancer le gros train Option 1 sur Colab L4** :
   - D'abord les 30 runs rapides (~2 h 15 sur L4, ~13 CU) :
     `./ColabScript/run_until_done.sh --gpu L4 --config configs/isaac.json --only MLP TCN Looped_1x3_nope Looped_1x3_rope --cleanup-local`
   - Accélérer `Mamba` (`--compile` ou `mamba-ssm` CUDA) puis lancer `--only Mamba`.
   - Samy lance `configs/samy.json` (~4 h 15 sur L4).
2. **Option 2 (obligatoire)** : créer `scripts/option2.py` :
   - Évaluer sans ré-entraîner chaque `best_model.pt` sur `normal`, `reversed`, `shuffled` (avec `perm.npy` officiel) et `strided` (`vjepa_clip_{rev,shuf,stride}.npy` et transformations correspondantes sur `dino`/`image`).
   - Entraîner un petit classifieur d'ordre 3 classes (`forward / reversed / shuffled`) sur features gelées.
   - Corréler `order_acc` et `action_acc` par classe (à partir de `per_class_acc` dans `metrics.json`).
3. **Analyses & figures (`README.md` L19)** : courbe `top-1 vs nb_parm`, analyse par classe / paires directionnelles (*pushing left vs right*, *covering vs uncovering* via `val_preds.npy`), embedding plots / galeries succès-échec.
4. **Part 2 (bonus optionnel)** : `Conv2d` / `GCN + TCN` / `Mamba` sur grilles `16×16` (`1 740` train / `870` val ViT-B).