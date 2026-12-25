# Kernels NVIDIA et motifs d’exclusion

Les trois scripts sélectionnent 96 des 121 fichiers PTX. La colonne de chaque
architecture renvoie au fichier source. **Inclus** signifie que le script lance
la vérification du premier bloc (CTA 0). Un échec de vérification reste donc
inclus. Un tiret indique une variante absente de cette architecture.

| Architecture | Fichiers | Inclus | Exclus | Commande pour afficher les exclusions |
|---|---:|---:|---:|---|
| Ada (`sm_89`) | 29 | 22 | 7 | `.venv/bin/python verify_ada.py --list-excluded` |
| Hopper (`sm_90a`) | 30 | 25 | 5 | `.venv/bin/python verify_hopper.py --list-excluded` |
| Blackwell (`sm_100a`) | 62 | 49 | 13 | `.venv/bin/python verify_blackwell.py --list-excluded` |

## Pourquoi certains kernels sont exclus

Chaque motif ci-dessous correspond à un libellé dans l’inventaire. Ces limites
concernent le modèle de vérification ou la spécification disponible.

| Motif | Variantes | Explication |
|---|---:|---|
| erf approchée | 11 | GELU et les GEMM fusionnés utilisent une approximation de la fonction d’erreur. La formule de référence emploie la fonction exacte, ce qui empêche une preuve d’égalité symbolique. |
| Table FP16 | 2 | GELU FP8 sur Hopper et Blackwell utilise chaque octet d’entrée pour choisir une des 256 valeurs FP16. Cette adresse dépend d’une entrée symbolique. |
| Signe du maximum | 2 | Softmax sur Ada exécute une seconde réduction de warp si le maximum est négatif. Le signe dépend des données. |
| Réduction mixte | 1 | La somme FP8 sur Hopper combine un produit MMA E4M3/E5M2, une mise à l’échelle, une réduction entière et un vote sur les NaN. Le modèle des réels finis ne couvre pas cette chaîne. |
| Bits de signe | 2 | BitDelta transforme des bits compactés en poids FP16 de valeur +1 ou −1 avec `lop3.b32`. Le lien entre ces bits et les poids reste à modéliser. |
| Indices de U | 1 | Dion lit une table d’indices d’entrée pour choisir les colonnes de U. Les adresses de lecture varient avec les indices. |
| Colonne cible | 1 | Liger Forward utilise la cible d’entrée pour choisir la colonne du vocabulaire à lire. |
| Branchement | 1 | Liger Backward choisit le chemin d’exécution en fonction de la cible et du gradient. |
| Log-sum-exp | 1 | FlashSinkhorn combine les maxima et sommes exponentielles de plusieurs tuiles. Il manque la preuve d’équivalence de cette fusion avec la réduction globale. |
| Décroissance | 1 | ForgettingAttention associe un softmax incrémental à une décroissance logarithmique par clé. La spécification de cette combinaison reste à établir. |
| Récurrence | 1 | Mamba ICLR 2026 applique des rotations trigonométriques à Q et K, puis propage l’état sur 16 segments. Il manque une spécification de cette récurrence. |
| Attention INT8 | 1 | SageAttention combine des produits QK en INT8, des facteurs d’échelle, un softmax incrémental et une accumulation PV en FP16. La spécification de ce calcul quantifié reste à établir. |

## Inventaire des fichiers PTX

Les noms de la première colonne sont acceptés par les scripts. Les variantes
numérotées et les fichiers corrigés `_fixed` sont comptés séparément.

| Variante | Ada | Hopper | Blackwell |
|---|---|---|---|
| `BitDeltaNeurIPS2024BatchedMatmul` | — | — | [Bits de signe](compiler_results/sm_100a/BitDeltaNeurIPS2024BatchedMatmul/kernel.ptx) |
| `BitDeltaNeurIPS2024Matmul` | — | — | [Bits de signe](compiler_results/sm_100a/BitDeltaNeurIPS2024Matmul/kernel.ptx) |
| `Convolution2DFloat16Kernel` | [Inclus](compiler_results/sm_89/Convolution2DFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/Convolution2DFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/Convolution2DFloat16Kernel/kernel.ptx) |
| `Convolution2DFloat8Kernel` | [Inclus](compiler_results/sm_89/Convolution2DFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/Convolution2DFloat8Kernel/kernel.ptx) | — |
| `Convolution2DFloat8Kernel_1` | — | — | [Inclus](compiler_results/sm_100a/Convolution2DFloat8Kernel/kernel_1.ptx) |
| `Convolution2DFloat8Kernel_2` | — | — | [Inclus](compiler_results/sm_100a/Convolution2DFloat8Kernel/kernel_2.ptx) |
| `Convolution2DFloat8Kernel_3` | — | — | [Inclus](compiler_results/sm_100a/Convolution2DFloat8Kernel/kernel_3.ptx) |
| `Convolution2DFloat8Kernel_4` | — | — | [Inclus](compiler_results/sm_100a/Convolution2DFloat8Kernel/kernel_4.ptx) |
| `Convolution2DFloat8Kernel_5` | — | — | [Inclus](compiler_results/sm_100a/Convolution2DFloat8Kernel/kernel_5.ptx) |
| `Dion2TritonPostOrthogonalize` | — | — | [Indices de U](compiler_results/sm_100a/Dion2TritonPostOrthogonalize/kernel.ptx) |
| `FlashAttentionNeurIPS2022Forward_1` | — | — | [Inclus](compiler_results/sm_100a/FlashAttentionNeurIPS2022Forward/kernel_1.ptx) |
| `FlashAttentionNeurIPS2022Forward_2` | — | — | [Inclus](compiler_results/sm_100a/FlashAttentionNeurIPS2022Forward/kernel_2.ptx) |
| `FlashAttentionNeurIPS2022Forward_3` | — | — | [Inclus](compiler_results/sm_100a/FlashAttentionNeurIPS2022Forward/kernel_3.ptx) |
| `FlashAttentionNeurIPS2022Forward_4` | — | — | [Inclus](compiler_results/sm_100a/FlashAttentionNeurIPS2022Forward/kernel_4.ptx) |
| `FlashAttentionNeurIPS2022Forward_5` | — | — | [Inclus](compiler_results/sm_100a/FlashAttentionNeurIPS2022Forward/kernel_5.ptx) |
| `FlashSinkhornFusedSchurMatvec` | — | — | [Log-sum-exp](compiler_results/sm_100a/FlashSinkhornFusedSchurMatvec/kernel.ptx) |
| `ForgettingAttentionICLR2025Forward` | — | — | [Décroissance](compiler_results/sm_100a/ForgettingAttentionICLR2025Forward/kernel.ptx) |
| `FracChunkReadoutForward` | — | — | [Inclus](compiler_results/sm_100a/FracChunkReadoutForward/kernel.ptx) |
| `FracChunkStateForward` | — | — | [Inclus](compiler_results/sm_100a/FracChunkStateForward/kernel.ptx) |
| `FusedGEMMAddGELUFloat16Kernel` | [erf approchée](compiler_results/sm_89/FusedGEMMAddGELUFloat16Kernel/kernel.ptx) | [erf approchée](compiler_results/sm_90a/FusedGEMMAddGELUFloat16Kernel/kernel.ptx) | [erf approchée](compiler_results/sm_100a/FusedGEMMAddGELUFloat16Kernel/kernel.ptx) |
| `FusedGEMMAddGELUFloat8Kernel` | [erf approchée](compiler_results/sm_89/FusedGEMMAddGELUFloat8Kernel/kernel.ptx) | [erf approchée](compiler_results/sm_90a/FusedGEMMAddGELUFloat8Kernel/kernel.ptx) | [erf approchée](compiler_results/sm_100a/FusedGEMMAddGELUFloat8Kernel/kernel.ptx) |
| `FusedGEMMAddSiLUFloat16Kernel` | [Inclus](compiler_results/sm_89/FusedGEMMAddSiLUFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/FusedGEMMAddSiLUFloat16Kernel/kernel.ptx) | — |
| `FusedGEMMAddSiLUFloat16Kernel_1` | — | — | [Inclus](compiler_results/sm_100a/FusedGEMMAddSiLUFloat16Kernel/kernel_1.ptx) |
| `FusedGEMMAddSiLUFloat16Kernel_2` | — | — | [Inclus](compiler_results/sm_100a/FusedGEMMAddSiLUFloat16Kernel/kernel_2.ptx) |
| `FusedGEMMAddSiLUFloat8Kernel` | [Inclus](compiler_results/sm_89/FusedGEMMAddSiLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/FusedGEMMAddSiLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/FusedGEMMAddSiLUFloat8Kernel/kernel.ptx) |
| `GELUFloat16Kernel` | — | [erf approchée](compiler_results/sm_90a/GELUFloat16Kernel/kernel.ptx) | [erf approchée](compiler_results/sm_100a/GELUFloat16Kernel/kernel.ptx) |
| `GELUFloat16Kernel_1` | [erf approchée](compiler_results/sm_89/GELUFloat16Kernel/kernel_1.ptx) | — | — |
| `GELUFloat16Kernel_2` | [erf approchée](compiler_results/sm_89/GELUFloat16Kernel/kernel_2.ptx) | — | — |
| `GELUFloat8Kernel` | [erf approchée](compiler_results/sm_89/GELUFloat8Kernel/kernel.ptx) | [Table FP16](compiler_results/sm_90a/GELUFloat8Kernel/kernel.ptx) | [Table FP16](compiler_results/sm_100a/GELUFloat8Kernel/kernel.ptx) |
| `LigerSelectiveLogprobBackward` | — | — | [Branchement](compiler_results/sm_100a/LigerSelectiveLogprobBackward/kernel.ptx) |
| `LigerSelectiveLogprobForward` | — | — | [Colonne cible](compiler_results/sm_100a/LigerSelectiveLogprobForward/kernel.ptx) |
| `LionNeurIPS2023Optimizer` | — | — | [Inclus](compiler_results/sm_100a/LionNeurIPS2023Optimizer/kernel.ptx) |
| `Mamba2ChunkScanForward` | — | — | [Inclus](compiler_results/sm_100a/Mamba2ChunkScanForward/kernel.ptx) |
| `Mamba2ChunkScanForward_fixed` | — | — | [Inclus](compiler_results/sm_100a/Mamba2ChunkScanForward/kernel_fixed.ptx) |
| `Mamba2ChunkStateForward` | — | — | [Inclus](compiler_results/sm_100a/Mamba2ChunkStateForward/kernel.ptx) |
| `MambaICLR2026Forward` | — | — | [Récurrence](compiler_results/sm_100a/MambaICLR2026Forward/kernel.ptx) |
| `MatrixMultiplicationFloat16` | [Inclus](compiler_results/sm_89/MatrixMultiplicationFloat16/kernel.ptx) | — | — |
| `MatrixMultiplicationFloat16_1` | — | [Inclus](compiler_results/sm_90a/MatrixMultiplicationFloat16/kernel_1.ptx) | [Inclus](compiler_results/sm_100a/MatrixMultiplicationFloat16/kernel_1.ptx) |
| `MatrixMultiplicationFloat16_2` | — | [Inclus](compiler_results/sm_90a/MatrixMultiplicationFloat16/kernel_2.ptx) | [Inclus](compiler_results/sm_100a/MatrixMultiplicationFloat16/kernel_2.ptx) |
| `MatrixMultiplicationFloat16_2_fixed` | — | — | [Inclus](compiler_results/sm_100a/MatrixMultiplicationFloat16/kernel_2_fixed.ptx) |
| `MatrixMultiplicationFloat16_3` | — | — | [Inclus](compiler_results/sm_100a/MatrixMultiplicationFloat16/kernel_3.ptx) |
| `MatrixMultiplicationFloat16_3_fixed` | — | — | [Inclus](compiler_results/sm_100a/MatrixMultiplicationFloat16/kernel_3_fixed.ptx) |
| `MatrixMultiplicationFloat16_4` | — | — | [Inclus](compiler_results/sm_100a/MatrixMultiplicationFloat16/kernel_4.ptx) |
| `MatrixMultiplicationFloat16_5` | — | — | [Inclus](compiler_results/sm_100a/MatrixMultiplicationFloat16/kernel_5.ptx) |
| `MatrixMultiplicationFloat8` | [Inclus](compiler_results/sm_89/MatrixMultiplicationFloat8/kernel.ptx) | [Inclus](compiler_results/sm_90a/MatrixMultiplicationFloat8/kernel.ptx) | — |
| `MatrixVectorMultiplicationFloat16Kernel` | [Inclus](compiler_results/sm_89/MatrixVectorMultiplicationFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/MatrixVectorMultiplicationFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/MatrixVectorMultiplicationFloat16Kernel/kernel.ptx) |
| `MatrixVectorMultiplicationFloat8Kernel` | [Inclus](compiler_results/sm_89/MatrixVectorMultiplicationFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/MatrixVectorMultiplicationFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/MatrixVectorMultiplicationFloat8Kernel/kernel.ptx) |
| `RMSNormFloat16Kernel` | [Inclus](compiler_results/sm_89/RMSNormFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/RMSNormFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/RMSNormFloat16Kernel/kernel.ptx) |
| `RMSNormFloat8Kernel` | [Inclus](compiler_results/sm_89/RMSNormFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/RMSNormFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/RMSNormFloat8Kernel/kernel.ptx) |
| `ReLUFloat16Kernel` | [Inclus](compiler_results/sm_89/ReLUFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/ReLUFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/ReLUFloat16Kernel/kernel.ptx) |
| `ReLUFloat8Kernel` | [Inclus](compiler_results/sm_89/ReLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/ReLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/ReLUFloat8Kernel/kernel.ptx) |
| `ReductionSumFloat16Kernel` | [Inclus](compiler_results/sm_89/ReductionSumFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/ReductionSumFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/ReductionSumFloat16Kernel/kernel.ptx) |
| `ReductionSumFloat8Kernel` | [Inclus](compiler_results/sm_89/ReductionSumFloat8Kernel/kernel.ptx) | [Réduction mixte](compiler_results/sm_90a/ReductionSumFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/ReductionSumFloat8Kernel/kernel.ptx) |
| `RoPEFloat16Kernel` | [Inclus](compiler_results/sm_89/RoPEFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/RoPEFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/RoPEFloat16Kernel/kernel.ptx) |
| `RoPEFloat8Kernel` | [Inclus](compiler_results/sm_89/RoPEFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/RoPEFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/RoPEFloat8Kernel/kernel.ptx) |
| `SageAttentionICLR2025` | — | — | [Attention INT8](compiler_results/sm_100a/SageAttentionICLR2025/kernel.ptx) |
| `SiLUFloat16Kernel` | [Inclus](compiler_results/sm_89/SiLUFloat16Kernel/kernel.ptx) | — | [Inclus](compiler_results/sm_100a/SiLUFloat16Kernel/kernel.ptx) |
| `SiLUFloat16Kernel_1` | — | [Inclus](compiler_results/sm_90a/SiLUFloat16Kernel/kernel_1.ptx) | — |
| `SiLUFloat16Kernel_2` | — | [Inclus](compiler_results/sm_90a/SiLUFloat16Kernel/kernel_2.ptx) | — |
| `SiLUFloat8Kernel` | [Inclus](compiler_results/sm_89/SiLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/SiLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/SiLUFloat8Kernel/kernel.ptx) |
| `SigmoidFloat16Kernel` | [Inclus](compiler_results/sm_89/SigmoidFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/SigmoidFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/SigmoidFloat16Kernel/kernel.ptx) |
| `SigmoidFloat8Kernel` | [Inclus](compiler_results/sm_89/SigmoidFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/SigmoidFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/SigmoidFloat8Kernel/kernel.ptx) |
| `SoftmaxFloat16Kernel` | [Signe du maximum](compiler_results/sm_89/SoftmaxFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/SoftmaxFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/SoftmaxFloat16Kernel/kernel.ptx) |
| `SoftmaxFloat8Kernel` | [Signe du maximum](compiler_results/sm_89/SoftmaxFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/SoftmaxFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/SoftmaxFloat8Kernel/kernel.ptx) |
| `SwiGLUFloat16Kernel` | [Inclus](compiler_results/sm_89/SwiGLUFloat16Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/SwiGLUFloat16Kernel/kernel.ptx) | — |
| `SwiGLUFloat16Kernel_1` | — | — | [Inclus](compiler_results/sm_100a/SwiGLUFloat16Kernel/kernel_1.ptx) |
| `SwiGLUFloat16Kernel_2` | — | — | [Inclus](compiler_results/sm_100a/SwiGLUFloat16Kernel/kernel_2.ptx) |
| `SwiGLUFloat16Kernel_3` | — | — | [Inclus](compiler_results/sm_100a/SwiGLUFloat16Kernel/kernel_3.ptx) |
| `SwiGLUFloat16Kernel_4` | — | — | [Inclus](compiler_results/sm_100a/SwiGLUFloat16Kernel/kernel_4.ptx) |
| `SwiGLUFloat16Kernel_5` | — | — | [Inclus](compiler_results/sm_100a/SwiGLUFloat16Kernel/kernel_5.ptx) |
| `SwiGLUFloat8Kernel` | [Inclus](compiler_results/sm_89/SwiGLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_90a/SwiGLUFloat8Kernel/kernel.ptx) | [Inclus](compiler_results/sm_100a/SwiGLUFloat8Kernel/kernel.ptx) |
