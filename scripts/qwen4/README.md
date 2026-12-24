# Qwen4-35B-A3B sur une RTX 4090 et une RTX 5000 Ada

Une seule branche et un seul build pour les deux cartes ; seuls les réglages de lancement changent.

| Carte | Lanceur | Port | Modèle | Contexte | 20 questions, température 0 |
|---|---|---|---|---|---|
| RTX 4090 | `run-4090-fork.sh` | 8185 | UD-IQ4_XS | 204 800 | 359 t/s |
| RTX 5000 Ada | `run-ada-fork.sh` | 8186 | UD-Q4_K_M | 262 144 | 217 t/s |

Les lanceurs attendent un dossier (`QWEN4_INST`) avec `bin/` (copie de `build/bin`), le brouillon DFlash2 et, selon la carte,
`llama-server-4090` ou `llama-server-ada`. Les modèles sont dans `~/models/qwen4-35b-a3b-sc117` (`SC117_DIR`).
Le brouillon doit avoir la clé `dflash.target_feature_tap = attn_input`, sinon presque aucun mot n'est accepté.

Mémoire mesurée : pic de 23 841 Mio sur la 4090 (elle échoue vers 24 050), de 29 760 Mio sur l'Ada.
`GGML_CUDA_GRAPH_MEM_RESERVE_MIB=320` garde la 4090 sous cette limite.
