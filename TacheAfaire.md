# Modèles — Option 1

| Modèle | Temporel | Fini | Le Code | Compute | 
|---|:---:|:---:|:---:|:---:|
| `LinearProbing`                  | Non | [x] | x     | x | 
| `MLP`                            | Non | [x] | Isaac | Isaac |
| `Transformer` (sans RoPE)        | Non | [x] | Isaac | Samy |
| `Transformer + RoPE`             | Oui | [x] | Isaac | Samy |
| `Looped Transformer` (sans RoPE) | Non | [x] | Isaac | Isaac |
| `Looped Transformer + RoPE`      | Oui | [x] | Isaac | Isaac |
| `TCN` (`Conv1d`)                 | Oui | [x] | Isaac | Isaac |
| `CNN` (`Conv1d`)                 | Oui | [x] | Isaac | Samy  |
| `GRU`                            | Oui | [x] | Isaac | Samy  |
| `Manba`                          | Oui | [x] | bib   | |
| `Conv2d` *(Part 2)*              | Oui | [ ] |       | |
| `GCN + TCN` *(Part 2)*           | Oui | [ ] |       | |



hidden_dim = 256 
vitl , 3 seed , 0,1,28092004
vitb 1 seed 28092004
looped transformer 1 couche, 1 seed sur vitl , 3 loop

trasnformer 2 couche