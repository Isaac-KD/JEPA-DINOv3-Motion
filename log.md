(.ml_base_env) isaac@MacBook-Air-de-Isaac JEPA-DINOv3-Motion % pwd
/Users/isaac/Documents/GitHub/JEPA-DINOv3-Motion
(.ml_base_env) isaac@MacBook-Air-de-Isaac JEPA-DINOv3-Motion % ./ColabScript/run_until_done.sh --gpu L4 --config configs/isaac.json --cleanup-local

=== [retry] Tentative 1/8 (2026-12-31 22:08:46) ===
[colab] new session=exp-option1 gpu=L4

[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.
[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json

[colab] Creating session 'exp-option1'...
[colab] Session READY.

[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.
[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json

[colab] Mounting Google Drive to '/content/drive' on exp-option1...

[colab] Intercepted Drive Auth Request. Connecting to https://colab.research.google.com...

[colab] REQUIRED: Google Drive Authorization needed.
Please visit:

https://accounts.google.com/o/oauth2/v2/auth?access_type=offline&client_id=947318989803-rvmefmc9rok273go8589cmo21dkvjb2q.apps.googleusercontent.com&enable_granular_consent=true&login_hint=kinane.isaac%40gmail.com&prompt=consent&redirect_uri=https%3A%2F%2Fcolab.research.google.com%2Ftun%2Fm%2Fauthorize-for-drive-credentials-ephem&response_type=none+gsession&scope=email+https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fclient_channel+https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdocs.test+https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive+https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive.activity.readonly+https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive.photos.readonly+https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fexperimentsandconfigs+https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fpeopleapi.readonly&state=%7B%22token%22%3A%22RsujaKT8xAJuCmDNdBTHQdZkBwA%3A1798751363665%22%2C%22endpoint%22%3A%22gpu-l4-s-ut-ase1b1-2ytmodytkh2k2%22%2C%22scopes%22%3A%5B%22email%22%2C%22https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fclient_channel%22%2C%22https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdocs.test%22%2C%22https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive%22%2C%22https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive.activity.readonly%22%2C%22https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive.photos.readonly%22%2C%22https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fexperimentsandconfigs%22%2C%22https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fpeopleapi.readonly%22%5D%7D

[colab] Opened the authorization page in your default browser.
Press Enter after you have granted access... 
[colab] Authorizing VM...
[colab] Credentials propagated. Resuming mount...
Mounted at /content/drive
[colab] clone du depot...

[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.
[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json

Cloning into '/content/JEPA-DINOv3-Motion'...
remote: Enumerating objects: 32, done.
remote: Counting objects: 100% (32/32), done.
remote: Compressing objects: 100% (31/31), done.
remote: Total 32 (delta 2), reused 19 (delta 0), pack-reused 0 (from 0)
Receiving objects: 100% (32/32), 50.55 MiB | 27.43 MiB/s, done.
Resolving deltas: 100% (2/2), done.
[colab] lancement: python3 -u -m scripts.run_exp --config configs/isaac.json --cleanup-local 
Config: configs/isaac.json | device=cuda | out_dir=/content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs
Plan: total=36 | todo=36 | skipped=0
[preflight] Verification des modeles...
  OK MLP                vitb (768) :    308,910 params
  OK MLP                vitl (1024) :    374,958 params
  OK TCN                vitb (768) :  1,163,694 params
  OK TCN                vitl (1024) :  1,360,814 params
  OK Looped_2x3_nope    vitl (1024) :  1,887,662 params
  OK Looped_2x3_rope    vitl (1024) :  1,887,662 params
  OK Mamba              vitb (768) :  1,120,174 params [pytorch]
  OK Mamba              vitl (1024) :  1,186,222 params [pytorch]
[preflight] Verification des fichiers .npy...
  OK vitl/dino (dinov3_frame.npy)
  OK vitl/image (vjepa_img_frame.npy)
  OK vitl/clip (vjepa_clip.npy)
  OK vitb/dino (dinov3_frame.npy)
  OK vitb/image (vjepa_img_frame.npy)
  OK vitb/clip (vjepa_clip.npy)

Runs a executer :
  [vitl / dino / mean_pool=False] (9 runs)
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/MLP/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/MLP/seed_0
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/MLP/seed_1
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/TCN/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/TCN/seed_0
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/TCN/seed_1
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/Looped_2x3_nope/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/Looped_2x3_rope/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_L/Mamba/seed_28092004
  [vitl / image / mean_pool=False] (9 runs)
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/MLP/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/MLP/seed_0
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/MLP/seed_1
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/TCN/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/TCN/seed_0
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/TCN/seed_1
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/Looped_2x3_nope/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/Looped_2x3_rope/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_L/Mamba/seed_28092004
  [vitl / clip / mean_pool=False] (9 runs)
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/MLP/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/MLP/seed_0
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/MLP/seed_1
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/TCN/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/TCN/seed_0
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/TCN/seed_1
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/Looped_2x3_nope/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/Looped_2x3_rope/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_L/Mamba/seed_28092004
  [vitb / dino / mean_pool=False] (3 runs)
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_B/MLP/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_B/TCN/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/DINOV3/Vit_B/Mamba/seed_28092004
  [vitb / image / mean_pool=False] (3 runs)
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_B/MLP/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_B/TCN/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_image/Vit_B/Mamba/seed_28092004
  [vitb / clip / mean_pool=False] (3 runs)
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_B/MLP/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_B/TCN/seed_28092004
    - /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/VJEPA_video/Vit_B/Mamba/seed_28092004
[copy] /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/train/dinov3_frame.npy -> /content/ssv2_features_pooled/features/vitl/train/dinov3_frame.npy
[copy] /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/train/label.npy -> /content/ssv2_features_pooled/features/vitl/train/label.npy
[copy] /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/val/dinov3_frame.npy -> /content/ssv2_features_pooled/features/vitl/val/dinov3_frame.npy
[copy] /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/val/label.npy -> /content/ssv2_features_pooled/features/vitl/val/label.npy

=== Load vitl / dino (mean_pool=False) ===

--- DINOV3/Vit_L/MLP/seed_28092004 (374,958 params) ---
Epoch : 0,  val loss : 3.1657,  train loss : 3.0741, train acc : 0.2637, val acc : 0.2394, val top5 : 0.5478
Epoch : 5,  val loss : 3.1285,  train loss : 1.6295, train acc : 0.5395, val acc : 0.2914, val top5 : 0.6055
Epoch : 10,  val loss : 3.5156,  train loss : 1.2455, train acc : 0.6269, val acc : 0.2777, val top5 : 0.5924
Epoch : 15,  val loss : 3.9656,  train loss : 1.0100, train acc : 0.6871, val acc : 0.2744, val top5 : 0.5815
Epoch : 20,  val loss : 4.4511,  train loss : 0.8387, train acc : 0.7320, val acc : 0.2715, val top5 : 0.5696
Epoch : 25,  val loss : 4.9344,  train loss : 0.7128, train acc : 0.7673, val acc : 0.2644, val top5 : 0.5697
Epoch : 30,  val loss : 5.4422,  train loss : 0.6134, train acc : 0.7941, val acc : 0.2615, val top5 : 0.5635
Epoch : 35,  val loss : 5.9454,  train loss : 0.5330, train acc : 0.8184, val acc : 0.2603, val top5 : 0.5572
Epoch : 40,  val loss : 6.4511,  train loss : 0.4734, train acc : 0.8378, val acc : 0.2548, val top5 : 0.5508
Epoch : 45,  val loss : 6.8991,  train loss : 0.4204, train acc : 0.8547, val acc : 0.2544, val top5 : 0.5566
Epoch : 49,  val loss : 7.1932,  train loss : 0.3860, train acc : 0.8649, val acc : 0.2508, val top5 : 0.5488
[done] MLP | last=25.08% | best=29.14% (ep 5) | top5=60.55% | 133.7s

--- DINOV3/Vit_L/MLP/seed_0 (374,958 params) ---
Epoch : 0,  val loss : 3.1352,  train loss : 3.0751, train acc : 0.2620, val acc : 0.2443, val top5 : 0.5567
Epoch : 5,  val loss : 3.1292,  train loss : 1.6319, train acc : 0.5388, val acc : 0.2854, val top5 : 0.6084
Epoch : 10,  val loss : 3.4944,  train loss : 1.2516, train acc : 0.6279, val acc : 0.2799, val top5 : 0.5948
Epoch : 15,  val loss : 3.9438,  train loss : 1.0132, train acc : 0.6870, val acc : 0.2697, val top5 : 0.5805
Epoch : 20,  val loss : 4.3936,  train loss : 0.8441, train acc : 0.7309, val acc : 0.2668, val top5 : 0.5709
Epoch : 25,  val loss : 4.9009,  train loss : 0.7158, train acc : 0.7658, val acc : 0.2632, val top5 : 0.5637
Epoch : 30,  val loss : 5.3886,  train loss : 0.6141, train acc : 0.7955, val acc : 0.2585, val top5 : 0.5633
Epoch : 35,  val loss : 5.8639,  train loss : 0.5363, train acc : 0.8183, val acc : 0.2590, val top5 : 0.5585
Epoch : 40,  val loss : 6.3067,  train loss : 0.4742, train acc : 0.8375, val acc : 0.2549, val top5 : 0.5527
Epoch : 45,  val loss : 6.7445,  train loss : 0.4210, train acc : 0.8547, val acc : 0.2534, val top5 : 0.5485
Epoch : 49,  val loss : 7.0660,  train loss : 0.3907, train acc : 0.8635, val acc : 0.2511, val top5 : 0.5500
[done] MLP | last=25.11% | best=28.54% (ep 5) | top5=60.84% | 132.7s

--- DINOV3/Vit_L/MLP/seed_1 (374,958 params) ---
Epoch : 0,  val loss : 3.1517,  train loss : 3.0712, train acc : 0.2633, val acc : 0.2417, val top5 : 0.5557
Epoch : 5,  val loss : 3.0971,  train loss : 1.6379, train acc : 0.5374, val acc : 0.2874, val top5 : 0.6044
Epoch : 10,  val loss : 3.5116,  train loss : 1.2542, train acc : 0.6275, val acc : 0.2807, val top5 : 0.5961
Epoch : 15,  val loss : 3.9131,  train loss : 1.0141, train acc : 0.6860, val acc : 0.2766, val top5 : 0.5826
Epoch : 20,  val loss : 4.3991,  train loss : 0.8462, train acc : 0.7292, val acc : 0.2686, val top5 : 0.5725
Epoch : 25,  val loss : 4.9118,  train loss : 0.7177, train acc : 0.7658, val acc : 0.2647, val top5 : 0.5692
Epoch : 30,  val loss : 5.3676,  train loss : 0.6222, train acc : 0.7924, val acc : 0.2594, val top5 : 0.5611
Epoch : 35,  val loss : 5.8935,  train loss : 0.5414, train acc : 0.8176, val acc : 0.2619, val top5 : 0.5591
Epoch : 40,  val loss : 6.3941,  train loss : 0.4819, train acc : 0.8346, val acc : 0.2542, val top5 : 0.5518
Epoch : 45,  val loss : 6.7687,  train loss : 0.4270, train acc : 0.8520, val acc : 0.2527, val top5 : 0.5491
Epoch : 49,  val loss : 7.1161,  train loss : 0.3910, train acc : 0.8651, val acc : 0.2512, val top5 : 0.5484
[done] MLP | last=25.12% | best=28.74% (ep 5) | top5=60.44% | 133.7s

--- DINOV3/Vit_L/TCN/seed_28092004 (1,360,814 params) ---
Epoch : 0,  val loss : 2.5949,  train loss : 2.3985, train acc : 0.4194, val acc : 0.3772, val top5 : 0.6710
Epoch : 5,  val loss : 2.7476,  train loss : 0.9155, train acc : 0.7378, val acc : 0.4205, val top5 : 0.7161
Epoch : 10,  val loss : 3.6240,  train loss : 0.5102, train acc : 0.8414, val acc : 0.4112, val top5 : 0.6966
Epoch : 15,  val loss : 4.5854,  train loss : 0.3287, train acc : 0.8929, val acc : 0.3988, val top5 : 0.6861
Epoch : 20,  val loss : 5.3618,  train loss : 0.2550, train acc : 0.9168, val acc : 0.3997, val top5 : 0.6824
Epoch : 25,  val loss : 5.9498,  train loss : 0.2086, train acc : 0.9323, val acc : 0.3974, val top5 : 0.6808
Epoch : 30,  val loss : 6.4201,  train loss : 0.1753, train acc : 0.9435, val acc : 0.3985, val top5 : 0.6804
Epoch : 35,  val loss : 6.7974,  train loss : 0.1600, train acc : 0.9485, val acc : 0.3961, val top5 : 0.6827
Epoch : 40,  val loss : 6.9727,  train loss : 0.1399, train acc : 0.9551, val acc : 0.3983, val top5 : 0.6829
Epoch : 45,  val loss : 7.2909,  train loss : 0.1299, train acc : 0.9586, val acc : 0.4015, val top5 : 0.6803
Epoch : 49,  val loss : 7.2275,  train loss : 0.1286, train acc : 0.9586, val acc : 0.4003, val top5 : 0.6849
[done] TCN | last=40.03% | best=42.05% (ep 5) | top5=71.61% | 200.2s

--- DINOV3/Vit_L/TCN/seed_0 (1,360,814 params) ---
Epoch : 0,  val loss : 2.6118,  train loss : 2.4011, train acc : 0.4184, val acc : 0.3757, val top5 : 0.6724
Epoch : 5,  val loss : 2.7081,  train loss : 0.9125, train acc : 0.7393, val acc : 0.4254, val top5 : 0.7222
Epoch : 10,  val loss : 3.5944,  train loss : 0.5065, train acc : 0.8430, val acc : 0.4082, val top5 : 0.7011
Epoch : 15,  val loss : 4.4529,  train loss : 0.3264, train acc : 0.8952, val acc : 0.4030, val top5 : 0.6961
Epoch : 20,  val loss : 5.2985,  train loss : 0.2434, train acc : 0.9209, val acc : 0.3998, val top5 : 0.6898
Epoch : 25,  val loss : 5.8750,  train loss : 0.2000, train acc : 0.9349, val acc : 0.4008, val top5 : 0.6895
Epoch : 30,  val loss : 6.2755,  train loss : 0.1752, train acc : 0.9436, val acc : 0.4014, val top5 : 0.6875
Epoch : 35,  val loss : 6.5185,  train loss : 0.1596, train acc : 0.9492, val acc : 0.4049, val top5 : 0.6888
Epoch : 40,  val loss : 6.8478,  train loss : 0.1444, train acc : 0.9532, val acc : 0.4081, val top5 : 0.6901
Epoch : 45,  val loss : 7.0743,  train loss : 0.1264, train acc : 0.9596, val acc : 0.4099, val top5 : 0.6898
Epoch : 49,  val loss : 7.2128,  train loss : 0.1221, train acc : 0.9616, val acc : 0.4000, val top5 : 0.6872
[done] TCN | last=40.00% | best=42.54% (ep 5) | top5=72.22% | 200.8s

--- DINOV3/Vit_L/TCN/seed_1 (1,360,814 params) ---
Epoch : 0,  val loss : 2.6091,  train loss : 2.3978, train acc : 0.4197, val acc : 0.3739, val top5 : 0.6699
Epoch : 5,  val loss : 2.7330,  train loss : 0.9202, train acc : 0.7358, val acc : 0.4268, val top5 : 0.7150
Epoch : 10,  val loss : 3.6281,  train loss : 0.5152, train acc : 0.8395, val acc : 0.4106, val top5 : 0.6988
Epoch : 15,  val loss : 4.5880,  train loss : 0.3280, train acc : 0.8936, val acc : 0.4066, val top5 : 0.6953
Epoch : 20,  val loss : 5.3133,  train loss : 0.2448, train acc : 0.9203, val acc : 0.3992, val top5 : 0.6864
Epoch : 25,  val loss : 5.9829,  train loss : 0.2073, train acc : 0.9316, val acc : 0.3951, val top5 : 0.6830
Epoch : 30,  val loss : 6.3863,  train loss : 0.1765, train acc : 0.9431, val acc : 0.3987, val top5 : 0.6841
Epoch : 35,  val loss : 6.7257,  train loss : 0.1555, train acc : 0.9502, val acc : 0.3979, val top5 : 0.6827
Epoch : 40,  val loss : 7.0525,  train loss : 0.1490, train acc : 0.9522, val acc : 0.3956, val top5 : 0.6767
Epoch : 45,  val loss : 7.2556,  train loss : 0.1359, train acc : 0.9568, val acc : 0.3959, val top5 : 0.6787
Epoch : 49,  val loss : 7.3617,  train loss : 0.1324, train acc : 0.9577, val acc : 0.3989, val top5 : 0.6804
[done] TCN | last=39.89% | best=42.68% (ep 5) | top5=71.50% | 201.0s

--- DINOV3/Vit_L/Looped_2x3_nope/seed_28092004 (1,887,662 params) ---
Epoch : 0,  val loss : 2.5927,  train loss : 2.7395, train acc : 0.3144, val acc : 0.3342, val top5 : 0.6819
Epoch : 5,  val loss : 2.3631,  train loss : 0.8825, train acc : 0.7264, val acc : 0.4389, val top5 : 0.7584
Epoch : 10,  val loss : 3.0539,  train loss : 0.3677, train acc : 0.8766, val acc : 0.4222, val top5 : 0.7399
Epoch : 15,  val loss : 3.6686,  train loss : 0.2104, train acc : 0.9290, val acc : 0.4241, val top5 : 0.7290
Epoch : 20,  val loss : 4.0652,  train loss : 0.1457, train acc : 0.9518, val acc : 0.4211, val top5 : 0.7255
Epoch : 25,  val loss : 4.2964,  train loss : 0.1221, train acc : 0.9598, val acc : 0.4185, val top5 : 0.7237
Epoch : 30,  val loss : 4.4741,  train loss : 0.1009, train acc : 0.9671, val acc : 0.4241, val top5 : 0.7228
Epoch : 35,  val loss : 4.6530,  train loss : 0.0875, train acc : 0.9714, val acc : 0.4200, val top5 : 0.7233
Epoch : 40,  val loss : 4.7306,  train loss : 0.0787, train acc : 0.9746, val acc : 0.4207, val top5 : 0.7226
Epoch : 45,  val loss : 4.8364,  train loss : 0.0846, train acc : 0.9720, val acc : 0.4241, val top5 : 0.7225
Epoch : 49,  val loss : 4.8763,  train loss : 0.0723, train acc : 0.9769, val acc : 0.4281, val top5 : 0.7248
[done] Looped_2x3_nope | last=42.81% | best=43.89% (ep 5) | top5=75.84% | 818.8s

--- DINOV3/Vit_L/Looped_2x3_rope/seed_28092004 (1,887,662 params) ---
Epoch : 0,  val loss : 2.2835,  train loss : 2.5143, train acc : 0.3815, val acc : 0.4216, val top5 : 0.7383
Epoch : 5,  val loss : 2.0429,  train loss : 0.6621, train acc : 0.7984, val acc : 0.5201, val top5 : 0.8069
Epoch : 10,  val loss : 2.6790,  train loss : 0.2573, train acc : 0.9154, val acc : 0.4998, val top5 : 0.7885
Epoch : 15,  val loss : 3.1901,  train loss : 0.1419, train acc : 0.9534, val acc : 0.4967, val top5 : 0.7851
^C[cleanup] arret de la session Colab 'exp-option1'...

[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
[colab] Run 'colab update' to update.
[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json

[colab] Stopping session 'exp-option1'...
[colab] Session terminated.

[retry] interruption recue, arret de la boucle.
(.ml_base_env) isaac@MacBook-Air-de-Isaac JEPA-DINOv3-Motion % ./ColabScript/run_until_done.sh --gpu L4 --config configs/isaac.json --cleanup-local