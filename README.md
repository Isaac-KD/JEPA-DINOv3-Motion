# JEPA-DINOv3-Motion


data link : https://drive.google.com/drive/folders/1qg57hTdm9sinoZm1Na4vSxRS4907cbsu


---
Project :

Topic D: What is time? Investigating how motion understanding can emerge from visual encoders


Image: PCA visualization of DINO features from a video
Proposed by: Alexis Marouani amarouani@meta.com

Motivation: Self-supervised foundation models now dominate visual understanding and among them we can identify two families: image encoders such as DINOv3 [2], which see single frames with no notion of time, and video encoders such as V-JEPA 2.1 [1], which learn joint spatio-temporal representations. 
While DINOv3 dominates most visual benchmarks, it falls behind on some motion-understanding datasets. One concrete example: V-JEPA 2.1 reaches 77.7% top-1 accuracy on the Something-Something V2 dataset [3] against 70.1% for DINOv3 under the same evaluation protocol — i.e., a dataset built to require physical common-sense understanding of motion [3]. This raises a question: is strong per-frame semantics enough? If we freeze DINOv3 and add only a tiny temporal fusion head over its frame features, how much of the SSv2 gap to V-JEPA 2.1 can we close — and on which classes? Direction-confusable pairs ("pushing left" vs. "pushing right", "covering" vs. "uncovering") should require true temporal reasoning, while visually distinctive classes should be solvable from semantics alone. This project tests exactly that, with a symmetric protocol that isolates representation quality from head capacity.

Description: The goal of the project is to build a SSv2 [3] motion-understanding study on frozen V-JEPA 2.1 [1] and DINOv3 [2] backbones (we suggest selecting a lightweight version such as ViT-S to keep track of computational costs, ViT-B, ViT-L at most; no backbone retraining needed). You will implement a linear-probing module applied identically to both encoders, reproduce the performance gap on a SSv2 subset (the training set is made of 200k 4sec videos, you can select a subset to reduce computational requirements), then compare lightweight fusion heads trained on frozen per-frame features from each encoder, with native V-JEPA clip encoding as the topline reference. Evaluation is quantitative (per-split top-1, order-ablation drops, head cost) and qualitative (embedding plots, success/failure clip galleries).

Project Plan
1. Literature review and setup. Read V-JEPA 2.1 [1], DINOv3 [2], and the SSv2 dataset paper [3]. Fetch both open-source repos and their checkpoint loaders. Obtain SSv2, select a subset and store frozen features with small size encoders (ViT-B, ViT-L).
2. Implement a linear probing module (single layer on frozen features, fixed optimizer/epochs/seeds) applied identically to: (a) native V-JEPA mean-pooled clip features, (b) V-JEPA per-frame mean-pooled features via its image path, (c) DINOv3 per-frame mean-pooled features. Token rule fixed across all variants: spatial mean of patch tokens per frame. Expected: V-JEPA beats DINOv3. Limitation stated openly: the published SSv2 numbers in V-JEPA paper use a heavy attentive protocol, so our linear-only numbers claim only the gap direction, not absolute values, students should expect top-1 accuracy results way lower than published results.
3. Extension — pick one (duo: pick two).
Option 1: is semantics enough? On frozen per-frame features from both encoders, design and evaluate different heads. (eg self-attention blocks, temporal convolutions, etc). Is the gap between encoders only a function of head number of parameters or does some architecture enhance temporality?
Option 2: where does order matter? Measure for each model the accuracy drop under shuffled, reversed, and strided sampling; train a tiny order classifier (forward/reversed/shuffled) on frozen features; correlate order-prediction accuracy with action accuracy per class.

Remark: 
I (Alexis) will try to upload frozen features so you save on compute.

References
  [1] V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning. Mur-Labadia et al., 2026. (https://arxiv.org/html/2603.14482v3). Code and checkpoints: https://github.com/facebookresearch/vjepa2
  [2] DINOv3. Siméoni et al., 2025. (https://arxiv.org/abs/2508.10104). Code and checkpoints: https://github.com/facebookresearch/dinov3
  [3] The "something something" video database for learning and evaluating visual common sense. Goyal et al., 2017. https://www.qualcomm.com/developer/software/something-something-v-2-dataset


---
RecVis project D: SSv2 features, download instructions
======================================================

Precomputed features of Something-Something-V2 (SSv2) from DINOv3 (image model)
and V-JEPA 2.1 (video model), at ViT-B and ViT-L sizes.
The download links stay open until 21 December 2026.


1. BEFORE YOU DOWNLOAD
----------------------

- The data is about 115 GB in total, split into two parts.
- Storing it on a personal computer is not recommended. A Google Cloud VM
  works well, and your $50 credit covers the disk (see section 7). You can
  also keep a private copy on Hugging Face and fetch only the files you need
  from a Google Cloud VM, Colab or Kaggle (see section 8).
- One copy per team is enough: download it once and share it within the team.
- Only download the part you need (see section 2).


2. WHICH PART YOU NEED
----------------------

Part 1: pooled features (49 GB download, 53 GB extracted)
  README, splits, extraction code, and pooled features (one vector per frame
  or tubelet) for ViT-B and ViT-L, on train (168,913 clips) and val (24,777).
  Enough for the linear probes.
  https://filesender.renater.fr/?s=download&token=0b56a2c1-2751-4e24-9b05-732a8c761c50

Part 2: ViT-B patch grids (57 GB download, 62 GB extracted)
  README, splits, and the full 16x16 patch tokens for ViT-B only, on a
  class-balanced subset (1,740 train and 870 val clips).
  Only needed for specific heads, embedding plots and qualitative analysis.
  https://filesender.renater.fr/?s=download&token=0b75444e-5a9e-4540-b9f8-07ce9d9a6cb7

These links open a download page in your browser.


3. DOWNLOADING STRAIGHT TO A SERVER
-----------------------------------

On a machine or server, wget downloads the archives directly (no browser, no
login). Copy each command as one line:

  wget -O ssv2_features_pooled.tar.gz "https://filesender.renater.fr/download.php?token=0b56a2c1-2751-4e24-9b05-732a8c761c50&files_ids=81664937"

  wget -O ssv2_features_grids.tar.gz "https://filesender.renater.fr/download.php?token=0b75444e-5a9e-4540-b9f8-07ce9d9a6cb7&files_ids=81664763"

- Keep the quotes around each link: without them the shell cuts it at the "&".
- Run the download inside tmux or screen so that it survives a dropped SSH
  connection.

Saving disk space: download and extract in one step, without keeping the
archive. Part 1 then needs 53 GB of disk instead of 102 GB:

  wget -O - "https://filesender.renater.fr/download.php?token=0b56a2c1-2751-4e24-9b05-732a8c761c50&files_ids=81664937" | tar -xzf -

You can also keep only some folders, for example part 1 with the ViT-B
features only (23 GB):

  wget -O - "https://filesender.renater.fr/download.php?token=0b56a2c1-2751-4e24-9b05-732a8c761c50&files_ids=81664937" | tar -xzf - ssv2_features_pooled/README.md ssv2_features_pooled/SHA256SUMS ssv2_features_pooled/splits ssv2_features_pooled/features/vitb

If the connection drops during a one-step download, run it again from the
start.


4. EXTRACTING AND CHECKING
--------------------------

Nothing to install. This works on Linux, macOS, and Windows 10/11 (built-in
tar in PowerShell, or 7-Zip):

  tar -xzf ssv2_features_pooled.tar.gz     (creates ssv2_features_pooled/)
  tar -xzf ssv2_features_grids.tar.gz      (creates ssv2_features_grids/)

To check that every file is intact, run this inside the extracted folder
(each line should end in OK):

  sha256sum -c SHA256SUMS                  (on macOS: shasum -a 256 -c SHA256SUMS)

If you kept only some folders, add --ignore-missing to check just those.

- Extracting a downloaded archive needs room for the archive and its
  contents, about twice the part size: 102 GB for part 1, 119 GB for part 2
  (or use the one-step download in section 3).
- Delete the .tar.gz once extracted and checked.
- Each feature key is a separate .npy file: you can delete the ones you do
  not use.
- Both parts share one layout, so merging the two folders gives the full tree.


5. WHAT'S INSIDE
----------------

  README.md     full description: models, preprocessing, every array
  SHA256SUMS    checksums of every file
  splits/       train.csv, val.csv, grid_train.csv, grid_val.csv, labels.json
  features/     <size>/<split>/<key>.npy
                  size:  vitb (D = 768), vitl (D = 1024)
                  split: train, val (part 1); grid_train, grid_val (part 2)
  code/         extraction code (part 1 only)

All features are float16 last-layer tokens, computed on 16 frames sampled
uniformly per video (256x256 centre crop).

Feature keys (shapes in part 1):
  dinov3_frame        [N, 16, D]  DINOv3 on each frame, mean of the patch tokens
  dinov3_frame_cls    [N, 16, D]  DINOv3 CLS token of each frame (part 1 only)
  vjepa_img_frame     [N, 16, D]  V-JEPA 2.1 image path on each frame alone
  vjepa_clip          [N, 8, D]   V-JEPA 2.1 video path, one vector per 2-frame tubelet
  vjepa_clip_rev      [N, 8, D]   same, on the time-reversed clip
  vjepa_clip_shuf     [N, 8, D]   same, on shuffled frames (order stored in perm)
  vjepa_clip_stride   [N, 4, D]   same, on every second frame (0, 2, ..., 14)
  label, video_id, perm           class index, SSv2 video id, frame permutation

In part 2, each key keeps the 16x16 patch grid instead of its mean, for
example vjepa_clip is [N, 8, 16, 16, 768].


6. LOADING THE FEATURES
-----------------------

Open the files memory-mapped (mmap_mode="r") so that only the rows you index
are read from disk. Row i of every feature file matches row i of the split CSV
in splits/.

  import json
  import numpy as np

  root = "ssv2_features_pooled/features/vitl"
  x = np.load(f"{root}/train/dinov3_frame.npy", mmap_mode="r")  # [168913, 16, 1024]
  y = np.load(f"{root}/train/label.npy")                        # [168913] class index
  labels = json.load(open("ssv2_features_pooled/splits/labels.json"))  # labels[str(y[i])]

  # mean-pooled clip feature [168913, 1024] (reads 2.8 GB)
  clip = np.load(f"{root}/train/vjepa_clip.npy", mmap_mode="r").mean(1)

The README.md inside each folder has the full details (model checkpoints,
preprocessing, every array, per-key file sizes). Please read it before you
start.


7. RUNNING ON GOOGLE CLOUD
--------------------------

Approximate Google Cloud prices (US regions, November 2026; Europe is
slightly higher):

  Disk (balanced persistent disk)   about $0.10 per GB per month
    part 1 (53 GB)                  about $5 per month
    both parts (115 GB)             about $12 per month
  Downloading into Google Cloud     free
  T4 GPU                            about $0.35 per hour, plus the VM itself

- Use the one-step download (section 3), so the disk only holds the
  extracted files, plus the VM's own boot disk.
- Disks are billed even while the VM is stopped. Delete the disk when the
  project is over.
- Linear probes on the pooled features run fine on CPU. Add a GPU only when
  you need one (stop the VM, change its machine type, start it again).
- One copy per team is enough: one teammate hosts the VM and gives the
  others access.


8. KEEPING A COPY ON HUGGING FACE (OPTIONAL)
--------------------------------------------

The FileSender links close on 21 December 2026, and Colab or Kaggle sessions
start with an empty disk. A private Hugging Face dataset solves both: one
teammate downloads the data once and uploads the files the team needs, then
everyone fetches single files from any notebook in a minute or two.

Set up the hf command and log in (create a token at
https://huggingface.co/settings/tokens, with write access for the upload):

  pip install -U huggingface_hub
  hf auth login

Upload once, from the machine where you extracted the files (keep only the
files you need first, see section 3). If the upload is interrupted, run the
same command again and it resumes:

  hf upload <name>/ssv2-features ssv2_features_pooled . --repo-type dataset --private

Then fetch only what you need, in any notebook or machine. For example, the
splits, the labels and the ViT-B vjepa_clip features (2.4 GB):

  hf download <name>/ssv2-features --repo-type dataset --local-dir ssv2 --include "splits/*" --include "features/vitb/*/label.npy" --include "features/vitb/train/vjepa_clip.npy" --include "features/vitb/val/vjepa_clip.npy"

- Keep the repo private: this data is shared for the course only.
- <name> is your Hugging Face username or, better, a free organization for
  your team, so that every teammate can read the repo.
- A free account has 100 GB of private storage: part 1 (53 GB) fits, both
  parts (115 GB) do not, so upload only what your team needs.
- Uploading from a Google Cloud VM counts as outgoing traffic, about $0.12 per
  GB (20 GB is about $2.40). After the upload you can delete the VM and its
  disk.
