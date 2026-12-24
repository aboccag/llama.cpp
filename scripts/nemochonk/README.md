# NemoChonk-Nano-95B sur une RTX 4090 et une RTX 5000 Ada

`run-2gpu.sh` : UD-Q4_K_XL réparti par couches sur les deux cartes, 204 800 tokens, port 8187, brouillon MTP et n-grammes.
Les autres serveurs doivent être arrêtés : le pic mesuré est de 23 905 Mio sur la 4090 et de 31 830 Mio sur l'Ada.

| Mesure (température 0) | Vitesse |
|---|---|
| Texte libre, contexte court (20 questions) | 139 t/s |
| Texte libre, 190 000 tokens de contexte | 103 t/s |
| Réécriture de code | 266 à 275 t/s |
| Lecture de 28 000 / 190 000 tokens | 2 257 / 1 339 t/s |

`NEMO_INST` contient `bin/` (copie de `build/bin`). `NEMO_DRAFT` est le brouillon MTP Q8_0 d'Unsloth avec `output.weight` et les
experts requantifiés en Q3_K, sinon il ne tient pas en VRAM avec ce contexte.
L'ordre `CUDA1,CUDA0` (l'Ada d'abord) permet au brouillon, sur la 4090, de partager le tampon de calcul du modèle.
