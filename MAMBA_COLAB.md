# Protocole Mamba sur Colab (Option 1)

## 1. Choix de l'implémentation
- Sur la Part 1 (`T = 16` pour `dinov3_frame` / `vjepa_img_frame`, `T = 8` pour `vjepa_clip`), le gain vitesse des kernels CUDA est marginal.
- **Priorité** : garder un **fallback pur PyTorch** (boucle sur `t in range(T)`, ~35 lignes, compatible CPU / MPS / Colab).
- N'installer `mamba-ssm` (CUDA) que si la version officielle est explicitement demandée.

## 2. Installation `mamba-ssm` sur Colab (wheels précompilés uniquement)
Ne pas compiler depuis les sources sur Colab (lent, fragile). Toujours passer par des `.whl` précompilés assortis à l'environnement actif.

1. **Relever les 4 versions exactes du runtime GPU :**
   ```python
   import sys, torch
   print("python:", sys.version_info[:2])
   print("torch:", torch.__version__)
   print("cuda:", torch.version.cuda)
   print("cxx11_abi:", torch._C._GLIBCXX_USE_CXX11_ABI)
   assert torch.cuda.is_available(), "Activer un runtime GPU CUDA avant d'installer mamba-ssm"
   ```

2. **Récupérer la paire de wheels correspondante** (ne pas coder en dur une ancienne version) sur :
   - `https://github.com/Dao-AILab/causal-conv1d/releases`
   - `https://github.com/state-spaces/mamba/releases`

   Les 4 critères (`cuXX`, `torchX.Y`, `cxx11abiTRUE/FALSE`, `cp3XX`) doivent correspondre **exactement** entre les deux wheels et le runtime Colab.

3. **Installer la paire :**
   ```bash
   pip install -q packaging ninja uv
   uv pip install <URL_WHEEL_CAUSAL_CONV1D> <URL_WHEEL_MAMBA_SSM>
   ```
   *(En cas d'erreur `incompatible function arguments` / ABI : `pip uninstall -y mamba-ssm causal-conv1d`, puis réinstaller la bonne paire.)*

4. **Smoke test obligatoire :**
   ```python
   import torch
   from mamba_ssm import Mamba
   m = Mamba(d_model=160, d_state=16, d_conv=4, expand=2).cuda()
   x = torch.randn(2, 16, 160, device="cuda")
   assert m(x).shape == (2, 16, 160)
   ```

## 3. Intégration dans le repo (`src/model.py`)
Respecter exactement le contrat de `src/train.py` et la symétrie de `README.md` :

- **Entrée** : `LayerNorm(D) -> Linear(D, hidden_dim)` (`hidden_dim=160` pour rester dans le même ordre de grandeur que `CNN`, `TCN`, `Transformer`).
- **Corps** : bloc(s) Mamba (`d_state=16, d_conv=4, expand=2`).
  - Tester **causal (forward)** et/ou **Bi-Mamba** (forward + `x.flip(1)`, recommandé sur SSv2 hors-ligne).
  - **Pas de RoPE** : Mamba est déjà intrinsèquement sensible à l'ordre.
  - Garder `A_log` et `dt` en `float32` si entraînement en mixed precision (`fp16` / `bf16`).
- **Sortie** : `LayerNorm(hidden_dim) -> mean(dim=1) -> Linear(hidden_dim, c)` (`c=174`).
- **Retour de `forward`** : `(logits, torch.argmax(logits, dim=1))`.
- **Fallback portable** : si `not torch.cuda.is_available()` ou `mamba_ssm` absent, utiliser l'implémentation pur PyTorch.

## 4. Protocole expérimental
- Mêmes splits, seeds, optimiseur (`AdamW`, `lr=1e-3`, `weight_decay=1e-2`), `max_iter=50` que les autres têtes Option 1.
- Évaluer **à l'identique** sur `dinov3_frame` et `vjepa_img_frame` (et `vjepa_clip` en topline optionnelle).
- Enregistrer `nb_parm`, courbes `train loss` / `val loss` / `val acc`, et noter quelle implémentation a tourné (`mamba_ssm` CUDA vs pur PyTorch).

## 5. Pièges connus
- `mamba-ssm` ne fonctionne pas sur Mac (`mps`) ni sur CPU.
- Ne jamais mélanger un `causal-conv1d` et un `mamba-ssm` compilés pour des versions PyTorch différentes.
- Si Colab met à jour PyTorch/CUDA avant qu'un wheel existe, basculer directement sur le fallback pur PyTorch (identique mathématiquement sur `T = 16`).
