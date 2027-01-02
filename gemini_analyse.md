# Analyse complète — RecVis Projet D : *What is time?*

**DINOv3 vs. V-JEPA 2.1 sur Something-Something V2 (174 classes, 24 777 vidéos de validation)**  
*Synthèse intégrale : Partie 2 (Linéaire), Option 1 (162 runs) et Option 2 Parties 1–3 (162 ablations + 36 classifieurs d'ordre + corrélations par classe).*

---

## 1. Résumé exécutif (les 6 résultats majeurs)

1. **Le biais inductif temporel domine largement la capacité brute (Option 1).** À nombre de paramètres strictement identique (`1.89M` sur ViT-L, `1.82M` sur ViT-B), ajouter RoPE au Transformer fait bondir DINOv3 de **+8.81 à +8.93 pp** sur ViT-L (`+9.05 à +9.12 pp` sur ViT-B), tout en n'apportant que **+0.20 à +0.52 pp** à V-JEPA 2.1 *clip* (déjà temporel).
2. **Une tête légère ferme ~60–65 % de l'écart, et le poids partagé itératif (`Looped_2x3_rope`) bat le Transformer standard partout.** L'écart `V-JEPA clip − DINOv3` passe de **+25.72 pp** (`MLP`) / **+22.21 pp** (`Linéaire`) à **+9.28 pp** sur ViT-L (`+7.96 pp` sur ViT-B). À iso-paramètres, `Looped_2x3_rope` surpasse `Transformer_rope` sur les 6 combinaisons encodeur × taille (`+1.36 / +1.60 / +0.54 pp` sur ViT-L ; `+1.34 / +1.72 / +0.80 pp` sur ViT-B).
3. **Inversion d'échelle ViT-B vs. ViT-L entre DINOv3 et V-JEPA *image*.** Sur ViT-B, DINOv3 devance V-JEPA *image* sur toutes les 10 têtes (`+0.46` à `+2.86 pp`). Sur ViT-L, la hiérarchie s'inverse légèrement en faveur de V-JEPA *image* (`+0.12` à `+1.87 pp`).
4. **Où l'écart se ferme — et où persistent les 9.3 pp restants.** Sur les **13 paires directionnelles opposées** (26 classes), `Looped_2x3_rope` fait passer DINOv3 de `40.93 %` (`NoPE`) à **`61.40 %`** (**+20.47 pp**), réduisant presque à néant l'écart sur les changements d'état sémantiques (*Folding ↔ Unfolding* : gap `+1.2 pp` ; *Covering ↔ Uncovering* : `+5.9 pp`). En revanche, le gap résiduel se concentre massivement sur le **mouvement caméra / ego-motion** (*Turning camera right* : **+44.9 pp** pour V-JEPA clip, *Moving away w/ camera* : **+29.9 pp**), parce que le *spatial mean-pooling* des patchs DINOv3 détruit le flux optique 2D avant la tête temporelle. À l'inverse, DINOv3 **bat** V-JEPA clip sur les classes purement statiques/sémantiques (*Showing something to the camera* : **+11.5 pp** pour DINOv3).
5. **La flèche du temps est linéairement lisible dans V-JEPA *clip*, absente par frame dans DINOv3 (Option 2, Parties 1–2).** Même après moyenne temporelle (qui détruit l'ordre des tokens), un classifieur linéaire de 3 075 paramètres (`Order_Linear`) prédit `normal / reversed / shuffled` à **84.92 %** sur V-JEPA *clip* ViT-L (**99.48 %** sur `shuffled`), contre **33.33 %** (hasard exact) sur DINOv3 et V-JEPA *image*. En ablation, les têtes sans position (`MLP`, `NoPE`) sont strictement invariantes (`0.00 pp`) sur `dino`/`image` mais chutent de **-28.7 à -38.7 pp** sur `clip`. Sur `strided` (8 frames), les convolutions (`CNN -1.7`, `TCN -2.9 pp`) et `RoPE` (`-4.2 pp`) résistent bien, tandis que les récurrentes (`GRU -11.5 à -15.8 pp`, `Mamba -8.9 à -11.7 pp`) décrochent.
6. **Corrélations par classe (Option 2, Partie 3) : gravité irréversible vs. actions réversibles.** Sur `dino`/`image`, `order_acc` (`Order_GRU`) ne corrèle pas avec `action_acc` ($r = +0.055, p = 0.475$), mais corrèle **positivement et fortement** avec la chute au mélange $\Delta\text{shuf}$ ($r = +0.390, \rho = +0.499, p < 10^{-7}$ sur `image` `GRU`). Sur `V-JEPA clip`, `Order_Linear` corrèle **négativement** avec `action_acc` ($r = -0.244, p = 0.0012$ sur `Looped_2x3_rope`, jusqu'à $-0.265$ sur `TCN`) : les actions **irréversibles soumises à la gravité** (*Spilling*, *Dropping*, *Throwing*) rendent la flèche du temps linéairement triviale (`90–93 %`) tout en restant finement ambiguës en 174 classes, alors que les mouvements **réversibles** (*Camera pan*, *Folding*, *Pushing L→R*) sont faciles à reconnaître (`72–98 %`) mais restent physiquement plausibles à l'envers (`77–81 %`).

---

## 2. Protocole expérimental & limites assumées

- **Données** : features pré-extraites et figées de Something-Something V2 (`168 913` clips d'entraînement, `24 777` clips de validation, `174` classes), 16 frames uniformes par clip (moyenne spatiale des patch tokens) :
  - `dino` (`dinov3_frame.npy`) : `[N, 16, D]`, DINOv3 frame par frame.
  - `image` (`vjepa_img_frame.npy`) : `[N, 16, D]`, V-JEPA 2.1 appliqué frame par frame (contrôle sans temps).
  - `clip` (`vjepa_clip.npy`) : `[N, 8, D]`, V-JEPA 2.1 vidéo natif (8 tubelets de 2 frames) + versions `rev`, `shuf` (permutation fixée `perm.npy`), `stride` (`[N, 4, D]`).
  - Tailles d'encodeurs : `ViT-L` ($D = 1024$) et `ViT-B` ($D = 768$).
- **Protocole symétrique commun (Option 1 — 9 têtes neuronales × 2 tailles × 3 clés × 3 seeds = 162 runs)** :
  - Seeds `[28092004, 0, 1]`, `hidden_dim = 256`, `batch_size = 256`, `AdamW(lr = 5e-4, weight_decay = 0.1)`, scheduler `WSD` (10 % warmup, 70 % stable, 20 % linear decay vers `0.01 * lr`), `feature_dropout = 0.2` appliqué symétriquement sur l'entrée en entraînement, `CrossEntropyLoss()` sans label smoothing, 25 epochs avec évaluation à chaque epoch.
- **Limites méthodologiques à énoncer explicitement dans le rapport** :
  1. **Exposition pré-entraînement** : V-JEPA 2.1 inclut des vidéos SSv2 (sans labels) dans son pré-entraînement auto-supervisé, contrairement à DINOv3 (images uniquement) — une partie du gap résiduel de ~9.3 pp peut donc provenir d'un avantage de domaine plutôt que uniquement de la modélisation temporelle.
  2. **Sélection `best_val_acc` sur la validation** : le split de validation sert à sélectionner la meilleure epoch sur 25 ; les scores `Best` sont donc légèrement optimistes (en pratique de `+0.3` à `+2.3 pp` par rapport à `Last`, voir tableaux ci-dessous où les deux sont rapportés).
  3. **Baseline linéaire** : `LinearProbing` (1 couche sur moyenne temporelle) a été entraînée avec son protocole dédié initial (cf. [NoteBooks/scores_option1.csv](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/NoteBooks/scores_option1.csv)), donc comparable sur l'ordre de grandeur et la direction du gap plutôt qu'au centième près.

---

## 3. Partie 2 & Option 1 : La sémantique suffit-elle ?

### 3.1 Résultats complets — ViT-L ($D = 1024$, moyenne ± écart-type sur 3 seeds)

| Tête | Type | Params | DINOv3 Best (Last) | V-JEPA image Best (Last) | V-JEPA clip Best (Last) | Top-5 `dino` / `clip` | Gap `clip − dino` | Gap `img − dino` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LinearProbing` | Ordre-aveugle | 178,350 | 26.52 (26.41) | 27.25 (26.99) | 48.73 (48.18) | — | **+22.21** | +0.73 |
| `MLP` | Ordre-aveugle | 374,958 | 29.90 ± 0.12 (29.86) | 31.29 ± 0.17 (31.27) | 55.62 ± 0.22 (55.62) | 61.24 / 84.48 | **+25.72** | +1.39 |
| `Transformer_nope` | Ordre-aveugle | 1,887,662 | 41.24 ± 0.06 (40.67) | 41.95 ± 0.16 (41.52) | 60.07 ± 0.06 (59.57) | 73.34 / 87.84 | **+18.83** | +0.71 |
| `Looped_2x3_nope` | Ordre-aveugle | 1,887,662 | 42.72 ± 0.19 (42.39) | 43.74 ± 0.12 (42.95) | 60.28 ± 0.14 (60.13) | 74.53 / 87.57 | **+17.56** | +1.01 |
| `CNN` | Conv locale | 1,163,950 | 42.58 ± 0.16 (41.97) | 43.27 ± 0.16 (42.37) | 56.08 ± 0.31 (55.62) | 71.54 / 84.86 | **+13.50** | +0.69 |
| `GRU` | Récurrent | 1,031,342 | 43.43 ± 0.03 (43.32) | 45.30 ± 0.07 (45.26) | 58.06 ± 0.17 (58.06) | 72.73 / 86.11 | **+14.63** | +1.87 |
| `TCN` | Conv dilatée | 1,360,814 | 43.68 ± 0.34 (43.27) | 44.53 ± 0.22 (43.40) | 56.12 ± 0.29 (55.65) | 72.62 / 84.72 | **+12.44** | +0.85 |
| `Mamba` | SSM sélectif | 1,186,222 | 47.38 ± 0.43 (45.08) | 48.07 ± 0.26 (45.59) | 58.47 ± 0.18 (57.23) | 76.60 / 86.97 | **+11.09** | +0.69 |
| `Transformer_rope` | Attn + RoPE | 1,887,662 | 50.17 ± 0.24 (49.43) | 50.28 ± 0.11 (49.67) | 60.27 ± 0.13 (59.83) | 79.45 / 87.84 | **+10.10** | +0.12 |
| **`Looped_2x3_rope`** | **Looped + RoPE** | **1,887,662** | **51.53 ± 0.34 (50.91)** | **51.88 ± 0.10 (51.28)** | **60.81 ± 0.16 (60.25)** | **80.45 / 88.46** | **+9.28** | **+0.35** |

### 3.2 Résultats complets — ViT-B ($D = 768$, moyenne ± écart-type sur 3 seeds)

| Tête | Params | DINOv3 Best (Last) | V-JEPA image Best (Last) | V-JEPA clip Best (Last) | Gap `clip − dino` | Gap `img − dino` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LinearProbing` | 133,806 | 24.61 (24.57) | 22.86 (22.79) | 42.52 (42.49) | **+17.91** | **-1.75** |
| `MLP` | 308,910 | 27.80 ± 0.23 (27.80) | 26.80 ± 0.11 (26.80) | 51.74 ± 0.29 (51.74) | **+23.95** | **-0.99** |
| `Transformer_nope` | 1,821,614 | 38.49 ± 0.29 (37.60) | 35.64 ± 0.45 (34.32) | 55.55 ± 0.30 (54.97) | **+17.05** | **-2.86** |
| `Looped_2x3_nope` | 1,821,614 | 39.77 ± 0.07 (39.10) | 36.91 ± 0.19 (35.69) | 55.93 ± 0.28 (55.61) | **+16.16** | **-2.86** |
| `CNN` | 966,830 | 40.80 ± 0.22 (39.85) | 38.65 ± 0.10 (38.43) | 52.59 ± 0.14 (52.54) | **+11.79** | **-2.14** |
| `TCN` | 1,163,694 | 41.66 ± 0.12 (40.46) | 40.40 ± 0.17 (39.46) | 52.73 ± 0.04 (51.92) | **+11.07** | **-1.26** |
| `GRU` | 834,222 | 42.19 ± 0.17 (42.19) | 41.73 ± 0.11 (41.73) | 55.70 ± 0.17 (55.70) | **+13.51** | **-0.46** |
| `Mamba` | 1,120,174 | 44.56 ± 0.30 (42.17) | 43.06 ± 0.20 (39.17) | 54.48 ± 0.28 (52.48) | **+9.92** | **-1.50** |
| `Transformer_rope` | 1,821,614 | 47.55 ± 0.49 (46.45) | 44.98 ± 0.22 (43.74) | 56.05 ± 0.21 (55.92) | **+8.50** | **-2.57** |
| **`Looped_2x3_rope`** | **1,821,614** | **48.89 ± 0.14 (48.05)** | **46.70 ± 0.29 (45.43)** | **56.85 ± 0.16 (56.58)** | **+7.96** | **-2.19** |

![Option 1 — Capacité vs biais inductif temporel](figures/fig1_option1_params_vs_acc.png)

![Option 1 — Réduction du gap et inversion ViT-B vs ViT-L](figures/fig2_option1_gap_and_inversion.png)

### 3.3 Réponse directe à la question d'Option 1 (*« L'écart dépend-il seulement du nombre de paramètres ? »*)

**Non.** Trois expériences contrôlées le démontrent sans ambiguïté :

1. **Contrôle iso-paramètres `RoPE − NoPE` (`1.89M` ViT-L / `1.82M` ViT-B)** :
   - Sur `dino` : **+8.93 pp** (`Transformer`) et **+8.81 pp** (`Looped_2x3`) en ViT-L ; **+9.05 pp** et **+9.12 pp** en ViT-B.
   - Sur `image` : **+8.33 / +8.14 pp** en ViT-L ; **+9.34 / +9.79 pp** en ViT-B.
   - Sur `clip` : seulement **+0.20 / +0.52 pp** en ViT-L (`+0.50 / +0.92 pp` en ViT-B).
   - *Conclusion* : le saut de ~9 points vient **exclusivement** du biais inductif positionnel relatif, pas de la taille du modèle.
2. **Efficacité architecturale à budget réduit (`~1.0–1.4M` params)** :
   - `Mamba` (`1.19M` params sur ViT-L) atteint **47.38 %** sur DINOv3 — soit **+6.14 pp au-dessus de `Transformer_nope`** (`1.89M`, 60 % plus gros !) et **+3.95 pp au-dessus de `GRU`** (`1.03M`). Son gating sélectif dépendant du contenu permet de suivre les transitions inter-frames bien plus efficacement qu'un GRU ou une convolution locale (`CNN 42.58 %`, `TCN 43.68 %`).
3. **Gain de profondeur effective à poids constants (`Looped_2x3` vs. `Transformer`)** :
   - Réutiliser 2 blocs Transformer × 3 boucles avec injection résiduelle `h = h + h0` offre **+1.36 pp** (`dino`), **+1.60 pp** (`image`), **+0.54 pp** (`clip`) sur ViT-L (et **+1.34 / +1.72 / +0.80 pp** sur ViT-B) sans ajouter un seul paramètre.
4. **Rôle du self-attention même sans ordre (`NoPE − MLP`)** :
   - Sur `dino` ViT-L, `Looped_2x3_nope` passe de `29.90 %` (`MLP`) à `42.72 %` (**+12.82 pp**) *sans connaître l'ordre des frames*. L'auto-attention sur l'ensemble non ordonné compare déjà les états visuels extrêmes (ex. objet ouvert vs. fermé, déformé vs. intact) — elle reconnaît qu'un changement a eu lieu, mais pas dans quel sens.

### 3.4 Analyse par classe & les 13 paires directionnelles opposées (ViT-L)

En reprenant les 13 paires de gestes symétriques définies dans [NoteBooks/bilan.ipynb](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/NoteBooks/bilan.ipynb) (26 classes sur 174) :

| Tête (ViT-L) | DINOv3 — 13 paires (26 cls) | DINOv3 — Autres 148 cls | V-JEPA clip — 13 paires | V-JEPA clip — Autres 148 cls | Gap `clip − dino` (paires) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `MLP` | 23.98 % | 31.57 % | 66.11 % | 52.65 % | +42.13 pp |
| `Transformer_nope` | 40.09 % | 41.57 % | 71.17 % | 56.93 % | +31.08 pp |
| `Looped_2x3_nope` | 40.93 % | 43.23 % | 71.33 % | 57.16 % | +30.40 pp |
| `CNN` | 50.80 % | 40.25 % | 67.99 % | 52.71 % | +17.19 pp |
| `GRU` | 50.95 % | 41.30 % | 68.67 % | 55.06 % | +17.72 pp |
| `TCN` | 53.27 % | 40.96 % | 67.33 % | 52.95 % | +14.06 pp |
| `Mamba` | 56.65 % | 44.76 % | 70.53 % | 55.06 % | +13.88 pp |
| `Transformer_rope` | 59.69 % | 47.47 % | 71.82 % | 57.00 % | +12.13 pp |
| **`Looped_2x3_rope`** | **61.40 %** | **48.73 %** | **72.57 %** | **57.48 %** | **+11.17 pp** |

![Analyse des 13 paires directionnelles opposées](figures/fig6_per_class_directional_pairs.png)

**Ce que révèle la décomposition fine par classe (`n >= 40` clips de val) :**

- **Les plus gros gains de RoPE sur DINOv3** sont presque exclusivement des paires directionnelles :
  - *Moving away from something with your camera* : `25.4 % → 63.3 %` (**+37.9 pp**)
  - *Taking something out of something* : `26.4 % → 62.2 %` (**+35.8 pp**)
  - *Moving something away from the camera* : `35.1 % → 67.3 %` (**+32.1 pp**)
  - *Unfolding something* : `47.3 % → 77.7 %` (**+30.4 pp**)
  - *Moving something down* : `22.4 % → 52.5 %` (**+30.1 pp**)
- **Sur les transitions d'état sémantique**, DINOv3 + `Looped_2x3_rope` rejoint presque V-JEPA *clip* : *Folding ↔ Unfolding* (`78.9 % vs 80.1 %`, gap `+1.2 pp`), *Moving closer ↔ away* (`49.3 % vs 55.1 %`, gap `+5.8 pp`), *Covering ↔ Uncovering* (`75.0 % vs 80.9 %`, gap `+5.9 pp`).
- **Où se concentre le gap résiduel de +9.28 pp ?** Avant tout sur le **mouvement caméra / ego-motion** et le flux optique fin :
  - *Turning the camera right while filming something* : DINOv3 `53.3 %` vs V-JEPA clip **`98.1 %`** (**+44.9 pp**)
  - *Pretending to turn something upside down* : `48.4 %` vs `80.0 %` (**+31.6 pp**)
  - *Letting something roll along a flat surface* : `18.4 %` vs `49.0 %` (**+30.6 pp**)
  - *Moving away from something with your camera* : `63.3 %` vs **`93.2 %`** (**+29.9 pp**)
  - *Turning the camera left while filming something* : `67.6 %` vs **`97.4 %`** (**+29.8 pp**)
  - *Moving something towards the camera* : `54.1 %` vs **`83.8 %`** (**+29.7 pp**)
  - *Explication mécanique* : la moyenne spatiale des patchs DINOv3 par frame **détruit les coordonnées 2D** ; une rotation panoramique de caméra gauche/droite modifie très faiblement la moyenne sémantique globale, alors que les tubelets 3D de V-JEPA 2.1 encodent le déplacement spatial des patchs *avant* pooling.
- **Où DINOv3 bat V-JEPA *clip*** : sur les actions purement statiques / d'apparition d'objet, où la richesse sémantique par image de DINOv3 prime :
  - *Showing something to the camera* : DINOv3 **`27.7 %`** vs clip `16.2 %` (**+11.5 pp** pour DINOv3)
  - *Showing that something is inside something* : **`43.8 %`** vs `35.0 %` (**+8.8 pp**)
  - *Showing something behind something* : **`63.9 %`** vs `59.8 %` (**+4.1 pp**)

---

## 4. Option 2 : Où l'ordre temporel compte-t-il ?

### 4.1 Partie 1 — Ablation d'ordre (`normal / reversed / shuffled / strided`, 162 runs)

**Tableau complet — ViT-L (Top-1 % et chutes $\Delta$ vs. normal, moyenne sur 3 seeds) :**

| Modèle | Clé | Normal (%) | Reversed ($\Delta$) | Shuffled ($\Delta$) | Strided ($\Delta$) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `MLP` | `dino` | 29.90 | 29.90 (`+0.00`) | 29.90 (`+0.00`) | 29.32 (`-0.58`) |
| `Transformer_nope` | `dino` | 41.24 | 41.24 (`+0.00`) | 41.24 (`+0.00`) | 39.73 (`-1.51`) |
| `Looped_2x3_nope` | `dino` | 42.72 | 42.72 (`+0.00`) | 42.72 (`+0.00`) | 40.91 (`-1.81`) |
| `CNN` | `dino` | 42.58 | 13.26 (`-29.32`) | 21.39 (`-21.19`) | 40.86 (`-1.72`) |
| `TCN` | `dino` | 43.68 | 13.15 (`-30.53`) | 21.23 (`-22.44`) | 40.81 (`-2.87`) |
| `GRU` | `dino` | 43.43 | 14.47 (`-28.96`) | 22.46 (`-20.97`) | 31.91 (`-11.52`) |
| `Mamba` | `dino` | 47.38 | 16.42 (`-30.96`) | 23.06 (`-24.32`) | 36.59 (`-10.79`) |
| `Transformer_rope` | `dino` | 50.17 | 16.45 (`-33.72`) | 29.57 (`-20.60`) | 45.53 (`-4.63`) |
| `Looped_2x3_rope` | `dino` | **51.53** | 16.72 (`-34.81`) | 29.68 (`-21.85`) | 47.31 (`-4.21`) |
| `MLP` | `clip` | 55.62 | 26.91 (`-28.71`) | 20.82 (`-34.79`) | 49.62 (`-6.00`) |
| `Transformer_nope` | `clip` | 60.07 | 25.91 (`-34.16`) | 23.19 (`-36.88`) | 53.21 (`-6.86`) |
| `Looped_2x3_nope` | `clip` | 60.28 | 25.72 (`-34.56`) | 21.64 (`-38.65`) | 52.86 (`-7.43`) |
| `CNN` | `clip` | 56.09 | 20.74 (`-35.34`) | 19.48 (`-36.60`) | 49.29 (`-6.79`) |
| `TCN` | `clip` | 56.11 | 19.97 (`-36.14`) | 17.99 (`-38.12`) | 47.64 (`-8.47`) |
| `GRU` | `clip` | 58.06 | 21.52 (`-36.54`) | 19.19 (`-38.87`) | 42.23 (`-15.83`) |
| `Mamba` | `clip` | 58.47 | 22.15 (`-36.32`) | 20.28 (`-38.20`) | 49.57 (`-8.90`) |
| `Transformer_rope` | `clip` | 60.27 | 23.44 (`-36.83`) | 21.07 (`-39.20`) | 53.83 (`-6.44`) |
| `Looped_2x3_rope` | `clip` | **60.81** | 22.97 (`-37.84`) | 20.68 (`-40.13`) | 54.74 (`-6.07`) |

*(Les tendances sur `V-JEPA image` sont quasiment identiques à `dino`, et ViT-B reproduit fidèlement chaque phénomène — voir [logs_option2/analyse/option2_ablation.md](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/logs_option2/analyse/option2_ablation.md).)*

![Option 2 Partie 1 — Ablations temporelles ViT-L](figures/fig3_option2_ablation.png)

**Trois enseignements clés de l'ablation :**
1. **Contrôle de validité & temporalité native de V-JEPA** : `MLP`, `Transformer_nope` et `Looped_2x3_nope` sont **mathématiquement invariants (`+0.00 pp`)** à `reversed` et `shuffled` sur `dino`/`image`, mais s'effondrent déjà de **-28.7 à -38.7 pp** sur `clip` — preuve que la temporalité est encodée *à l'intérieur* des représentations tubelets de V-JEPA 2.1.
2. **Inversion de la sévérité `reversed` vs. `shuffled`** :
   - Sur `dino`/`image` (têtes temporelles), **`reversed` fait beaucoup plus mal que `shuffled`** (`~13–17 %` vs `~21–30 %`). L'analyse par classe montre pourquoi : sur les 13 paires opposées, `Looped_2x3_rope` perd **`-61.04 pp`** en moyenne sous inversion (contre **`-21.64 pp`** sur les 148 autres classes), plusieurs classes tombant à **0.0 %** (*Approaching* `79.3 % → 0.0 %`, *Pulling R→L* `69.1 % → 0.0 %`, *Uncovering* `75.2 % → 0.1 %`). Comme vérifié dans [NoteBooks/bilan.ipynb](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/NoteBooks/bilan.ipynb), le modèle ne devine pas au hasard : il prédit activement le **geste opposé** (**47 %** du temps pour DINOv3, **60 %** pour V-JEPA clip). À l'opposé, les classes symétriques dans le temps ne chutent pas (*Pouring out of* `72.6 % → 72.2 %`, *Trying to bend unbendable* `43.3 % → 43.0 %`, *Showing next to* `46.0 % → 45.0 %`).
   - Sur `clip`, **`shuffled` chute plus bas que `reversed`** (`~18–23 %` vs `~20–27 %`), car permuter les frames brise la continuité locale à l'intérieur des tubelets 3D de V-JEPA (features hors-distribution).
3. **Sensibilité à la cadence (`strided`, 16 → 8 frames)** : les têtes convolutives (`CNN -1.7`, `TCN -2.9 pp`) et `RoPE` (`-4.2 pp`) tolèrent très bien la division par 2 du framerate, alors que les têtes récurrentes (**`GRU -11.5 à -17.1 pp`**, **`Mamba -8.9 à -11.7 pp`**) souffrent nettement car leurs portes récurrentes / pas de discrétisation $\Delta t$ sont calibrés sur un nombre fixe de pas temporels.

---

### 4.2 Partie 2 — Classifieurs d'ordre 3 classes (`normal / reversed / shuffled`, 36 runs)

| Taille | Tête d'ordre | Clé | Params | Best Acc (%) | Normal (%) | Reversed (%) | Shuffled (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `ViT-L` | `Order_Linear` (mean-pool) | `dino` | 3,075 | 33.33 ± 0.00 | 46.78 | 14.27 | 38.94 |
| `ViT-L` | `Order_Linear` (mean-pool) | `image` | 3,075 | 33.33 ± 0.00 | 26.66 | 34.21 | 39.12 |
| `ViT-L` | **`Order_Linear` (mean-pool)** | **`clip`** | **3,075** | **84.92 ± 0.02** | **76.64** | **78.63** | **99.48** |
| `ViT-L` | `Order_GRU` (1 couche, $h=64$) | `dino` | 211,523 | **90.34 ± 0.19** | 90.77 | 90.54 | 89.72 |
| `ViT-L` | `Order_GRU` (1 couche, $h=64$) | `image` | 211,523 | **89.74 ± 0.27** | 90.85 | 91.10 | 87.26 |
| `ViT-L` | **`Order_GRU` (1 couche, $h=64$)** | **`clip`** | **211,523** | **97.80 ± 0.03** | **96.96** | **96.60** | **99.83** |
| `ViT-B` | `Order_Linear` (mean-pool) | `dino` / `image` | 2,307 | 33.33 / 33.33 | — | — | — |
| `ViT-B` | **`Order_Linear` (mean-pool)** | **`clip`** | **2,307** | **80.54 ± 0.03** | **68.93** | **73.19** | **99.52** |
| `ViT-B` | `Order_GRU` (1 couche, $h=64$) | `dino` / `image` / `clip` | 161,859 | **90.00 / 90.22 / 97.77** | 91.0 / 90.5 / 97.3 | 89.8 / 92.2 / 96.2 | 89.2 / 88.0 / 99.8 |

![Option 2 Partie 2 — Classifieurs d'ordre Linéaire vs GRU](figures/fig4_option2_order_classifiers.png)

- **Signature linéaire du temps dans V-JEPA 2.1** : `Order_Linear` opère sur un unique vecteur moyenné sur le temps ($\bar{x} \in \mathbb{R}^D$). Pour `dino` et `image`, la moyenne temporelle est strictement invariante à toute permutation des frames → impossible de faire mieux que le hasard (**33.33 %**). Pour `V-JEPA clip`, une simple projection linéaire atteint **84.92 %** (`ViT-L`) et **80.54 %** (`ViT-B`), séparant les clips mélangés à **99.5 %** et distinguant `normal` de `reversed` à **~77–79 %** !
- **Lisibilité séquentielle sur DINOv3** : avec un tout petit GRU unidirectionnel (`211k` params), les features figées de DINOv3 permettent déjà de retrouver l'ordre à **90.34 %** (vs **97.80 %** pour V-JEPA clip). Les classes les plus faciles pour `Order_GRU` (`dino`) sont les actions gravitationnelles ou irréversibles (*Putting onto* `97.3 %`, *Tipping so sth falls out* `97.0 %`, *Turning upside down* `96.8 %`, *Tearing into two pieces* `95.8 %`), et les plus dures sont les classes quasi statiques (*Showing something to the camera* `71.4 %`, *Showing a photo* `76.5 %`, *Holding something* `81.0 %`).

---

### 4.3 Partie 3 — Corrélation `order_acc` vs. `action_acc` & chutes d'ablation (174 classes)

**Synthèse statistique — ViT-L (Pearson $r$, Spearman $\rho$ et $p$-values bilatérales sur les 174 classes) :**

| Clé | Classifieur d'ordre | Modèle d'action | $r$ (`order` vs `action`) | $p$-value | $\rho$ (`order` vs `action`) | $r$ (`order` vs $\Delta\text{shuf}$) | $p$-value ($\Delta\text{shuf}$) | $r$ (`fwd/rev` vs $\Delta\text{rev}$) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dino` | `Order_GRU` | `Looped_2x3_rope` | +0.055 | 0.475 | +0.086 | **+0.261** | `5.1e-4` | +0.045 |
| `dino` | `Order_GRU` | `Transformer_rope` | +0.053 | 0.489 | +0.079 | **+0.263** | `4.6e-4` | +0.049 |
| `dino` | `Order_GRU` | `Mamba` | +0.065 | 0.398 | +0.087 | **+0.294** | `8.0e-5` | +0.027 |
| `dino` | `Order_GRU` | `TCN` | +0.062 | 0.418 | +0.059 | **+0.337** | `5.0e-6` | +0.054 |
| `dino` | `Order_GRU` | `GRU` | +0.079 | 0.299 | +0.074 | **+0.339** | `5.0e-6` | +0.069 |
| `image` | `Order_GRU` | `Looped_2x3_rope` | +0.002 | 0.978 | +0.070 | **+0.281** | `1.7e-4` | +0.040 |
| `image` | `Order_GRU` | `TCN` | -0.007 | 0.929 | +0.073 | **+0.374** | `< 1e-6` | +0.051 |
| `image` | `Order_GRU` | `GRU` | +0.019 | 0.799 | +0.083 | **+0.390** | `1.0e-7` | +0.058 |
| `clip` | `Order_GRU` | `Looped_2x3_rope` | -0.078 | 0.304 | -0.012 | +0.020 | 0.799 | -0.128 |
| `clip` | **`Order_Linear`** | **`Looped_2x3_rope`** | **-0.244** | **`0.0012`** | **-0.240** | -0.127 | 0.095 | **-0.257** (`p=6e-4`) |
| `clip` | **`Order_Linear`** | **`TCN`** | **-0.265** | **`0.0004`** | **-0.258** | -0.191 | 0.012 | **-0.231** (`p=0.002`) |
| `clip` | **`Order_Linear`** | **`Mamba`** | **-0.259** | **`0.0006`** | **-0.253** | -0.154 | 0.043 | **-0.241** (`p=0.001`) |

*(Le tableau complet des 108 combinaisons `ViT-L` et `ViT-B` est disponible dans [logs_option2/analyse/option2_correlation.md](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/logs_option2/analyse/option2_correlation.md).)*

![Option 2 Partie 3 — Corrélations par classe sur les 174 classes SSv2](figures/fig5_option2_part3_correlations.png)

**Interprétation approfondie des trois régimes de corrélation :**

1. **Panneau A (`dino` `Order_GRU` vs. `action_acc` : $r = +0.055$, non significatif)** :
   - La difficulté d'une classe d'action sur SSv2 est dominée par la **granularité sémantique** (ex. 5 variantes de *Dropping*, 20 variantes de *Pretending*, 18 variantes de *Putting*), alors que `Order_GRU` atteint un plafond élevé (~89–90 %) presque partout — aussi bien sur les 13 paires opposées (`89.05 %`) que sur les 148 autres classes (`90.23 %`).
   - D'où les 4 quadrants visibles sur le graphe : *Tearing into two pieces* (`ord=95.8 %`, `act=85.6 %`), *Approaching w/ camera* (`ord=78.1 %`, `act=79.3 %`), *Pulling sth out of sth* (`ord=96.1 %`, `act=10.4 %` — ordre trivial mais confondu avec *Taking out of*), et *Showing sth to camera* (`ord=71.4 %`, `act=27.7 %`).
2. **Panneau B (`image`/`dino` `Order_GRU` vs. $\Delta\text{shuf}$ : $r = +0.26 \text{ à } +0.39$, $\rho$ jusqu'à $+0.499$, $p < 10^{-7}$)** :
   - C'est la corrélation positive la plus robuste de l'étude : dès qu'on remplace `action_acc` par la **dépendance effective à l'ordre** ($\Delta\text{shuf} = \text{Normal} - \text{Shuffled}$), la corrélation devient hautement significative pour **toutes** les têtes temporelles sur `dino` et `image`. Les classes statiques (*Showing a photo*, *Rolling on a flat surface*) ont un ordre peu lisible et ne souffrent pas du mélange ; les actions à forte transition physique (*Turning upside down*, *Folding*, *Covering*) ont un ordre très lisible et s'effondrent quand on mélange les frames.
3. **Panneau C (`V-JEPA clip` `Order_Linear` vs. `action_acc` : $r = -0.244$, $p = 0.0012$)** :
   - Résultat contre-intuitif mais physiquement limpide :
     - Les classes au **sommet d'`Order_Linear`** (`90.0–93.3 %`) sont des **phénomènes gravitationnels / irréversibles** (*Spilling sth next to sth* `93.3 %`, *Dropping sth next to/behind sth* `91.1 / 90.0 %`, *Letting sth roll up a slanted surface so it rolls back down* `90.7 %`, *Throwing sth onto a surface* `89.7 %`). Inverser la gravité produit une signature physique impossible, immédiatement lisible linéairement dans les tubelets V-JEPA — même si la classification fine de l'action reste difficile (`21–65 %`).
     - Les classes au **bas d'`Order_Linear`** (`76.6–80.5 %`) sont des **actions physiquement réversibles** (*Moving towards camera* `76.6 %`, *Turning camera upwards* `80.3 %`, *Pushing L→R* `80.5 %`, *Folding* `80.5 %`) : très faciles à classer en tant qu'actions (`72–89 %`), mais leur version inversée reste une vidéo physiquement valide (un panoramique vers le bas, une poussée R→L, un dépliage), donc moins séparable par un hyperplan unique sur la moyenne temporelle.

---

## 5. Synthèse pour le rapport & ouverture

### Ce qu'il faut retenir en 1 paragraphe de conclusion
Une représentation image forte comme DINOv3 **ne suffit pas seule** sur SSv2 (`26.5 %` en linéaire, `29.9 %` en MLP), mais elle contient déjà l'essentiel de l'information nécessaire pour reconnaître la plupart des transformations d'état : une simple tête temporelle légère (`Looped_2x3_rope`, 1.89M params) ferme **~60 % de l'écart** sur ViT-L (de `+22.2` / `+25.7 pp` à `+9.28 pp`) et **~67 %** sur ViT-B (jusqu'à `+7.96 pp`), en résolvant largement les paires directionnelles sémantiques (`+20.5 pp` sur les 13 paires). Les ablations et classifieurs d'ordre montrent que V-JEPA 2.1 encode la flèche du temps **linéairement dans ses tubelets** (`84.9 %` en `Order_Linear`, particulièrement sur les phénomènes gravitationnels irréversibles), alors que DINOv3 exige une tête séquentielle pour reconstruire l'ordre (`90.3 %` en `Order_GRU`). L'écart résiduel de ~9.3 pp provient principalement de deux facteurs : (1) la perte de structure spatiale 2D causée par le *spatial mean-pooling* sur les mouvements caméra/ego-motion (où V-JEPA clip garde `+25 à +45 pp` d'avance), et (2) l'exposition de V-JEPA 2.1 aux vidéos SSv2 durant son pré-entraînement.

### Piste d'ouverture naturelle (Part 2 du dataset)
Les résultats par classe prédisent exactement l'expérience suivante : remplacer le vecteur moyenné spatialement par la grille `16×16` de patchs DINOv3 (fournie dans la Part 2 ViT-B) couplée à une tête spatio-temporelle légère (ex. `Conv2d` / `Axial Attention` avant pooling) devrait combler spécifiquement les `+25 à +45 pp` perdus sur les mouvements caméra (*Turning camera left/right/up/down*) sans dégeler DINOv3.

### Index des figures générées (prêtes pour le rapport / slides)
- [fig1_option1_params_vs_acc.png](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/figures/fig1_option1_params_vs_acc.png) — Option 1 : Top-1 vs. nombre de paramètres (`ViT-L` & `ViT-B`) et saut iso-paramètres `NoPE → RoPE`.
- [fig2_option1_gap_and_inversion.png](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/figures/fig2_option1_gap_and_inversion.png) — Option 1 : réduction du gap `clip − dino` et inversion d'échelle `image − dino` entre `ViT-B` et `ViT-L`.
- [fig3_option2_ablation.png](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/figures/fig3_option2_ablation.png) — Option 2 (Partie 1) : ablations `normal / strided / shuffled / reversed` sur les 9 têtes (`ViT-L`).
- [fig4_option2_order_classifiers.png](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/figures/fig4_option2_order_classifiers.png) — Option 2 (Partie 2) : `Order_Linear` vs. `Order_GRU` (`ViT-L` & `ViT-B`).
- [fig5_option2_part3_correlations.png](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/figures/fig5_option2_part3_correlations.png) — Option 2 (Partie 3) : scatter plots annotés sur les 174 classes (`order_acc` vs `action_acc` et vs $\Delta\text{shuf}$).
- [fig6_per_class_directional_pairs.png](file:///Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion/figures/fig6_per_class_directional_pairs.png) — Analyse fine : 13 paires directionnelles opposées vs. 148 autres classes et trajectoires `NoPE → RoPE → V-JEPA clip`.
