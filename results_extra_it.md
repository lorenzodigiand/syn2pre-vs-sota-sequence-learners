# Esperimenti aggiuntivi 9 e 10

### Esp. 10 — B2 mescolato sulle sorgenti a stati finiti: accuratezza di test (media di 3 semi); IC appaiato al 95 %, grassetto = esclude 0

**parità sparsa, attenzione morbida**

| N | B2 spento | B2 sostituisce (originale) | B2 mescolato | β scelto (3 semi) | mescolato − originale (punti) | mescolato − spento (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,764 | 0,556 | 0,764 | 0,0, 0,0, 0,0 | **+20,8 [+19,2, +22,5]** | +0,0 [+0,0, +0,0] |
| 300 | 0,910 | 0,644 | 0,908 | 0,75, 0,0, 0,0 | **+26,4 [+24,6, +28,5]** | -0,2 [-1,0, +0,2] |
| 1000 | 0,938 | 0,774 | 0,920 | 0,9, 0,9, 0,0 | **+14,6 [+12,9, +16,4]** | **-1,7 [-3,0, -0,8]** |
| 3000 | 0,945 | 0,900 | 0,944 | 0,0, 0,25, 0,75 | **+4,4 [+3,7, +5,2]** | **-0,1 [-0,1, -0,0]** |
| 10000 | 0,945 | 0,940 | 0,945 | 0,1, 0,1, 0,5 | **+0,4 [+0,2, +0,7]** | -0,0 [-0,1, +0,0] |

**parità sparsa, attenzione esatta**

| N | B2 spento | B2 sostituisce (originale) | B2 mescolato | β scelto (3 semi) | mescolato − originale (punti) | mescolato − spento (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,689 | 0,690 | 0,690 | 1,0, 0,0, 0,0 | +0,0 [+0,0, +0,0] | **+0,1 [+0,1, +0,2]** |
| 300 | 0,878 | 0,877 | 0,878 | 1,0, 0,0, 0,0 | **+0,1 [+0,1, +0,2]** | +0,0 [+0,0, +0,0] |
| 1000 | 0,921 | 0,912 | 0,912 | 0,9, 0,9, 1,0 | +0,0 [+0,0, +0,0] | **-0,9 [-1,5, -0,4]** |
| 3000 | 0,943 | 0,940 | 0,942 | 0,5, 0,25, 1,0 | +0,2 [+0,0, +0,6] | **-0,1 [-0,1, -0,0]** |
| 10000 | 0,945 | 0,945 | 0,945 | 0,25, 0,1, 0,5 | +0,0 [+0,0, +0,0] | -0,0 [-0,1, +0,0] |

**automa rumoroso, attenzione morbida**

| N | B2 spento | B2 sostituisce (originale) | B2 mescolato | β scelto (3 semi) | mescolato − originale (punti) | mescolato − spento (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,678 | 0,639 | 0,666 | 0,75, 0,75, 0,25 | **+2,7 [+2,0, +3,3]** | **-1,1 [-1,7, -0,6]** |
| 300 | 0,695 | 0,676 | 0,695 | 0,9, 0,25, 0,25 | **+2,0 [+1,4, +2,4]** | +0,1 [-0,3, +0,4] |
| 1000 | 0,706 | 0,688 | 0,713 | 0,0, 0,25, 0,5 | **+2,5 [+2,1, +3,0]** | **+0,7 [+0,4, +1,1]** |
| 3000 | 0,721 | 0,718 | 0,725 | 1,0, 0,5, 0,75 | **+0,6 [+0,3, +0,9]** | **+0,3 [+0,0, +0,5]** |
| 10000 | 0,731 | 0,724 | 0,731 | 1,0, 0,75, 0,75 | **+0,7 [+0,4, +1,0]** | +0,0 [-0,3, +0,4] |

**automa rumoroso, attenzione esatta**

| N | B2 spento | B2 sostituisce (originale) | B2 mescolato | β scelto (3 semi) | mescolato − originale (punti) | mescolato − spento (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,661 | 0,673 | 0,681 | 0,75, 0,75, 0,75 | **+0,9 [+0,6, +1,1]** | **+2,1 [+1,7, +2,4]** |
| 300 | 0,693 | 0,697 | 0,699 | 0,9, 0,75, 0,25 | +0,2 [-0,1, +0,6] | **+0,6 [+0,2, +0,9]** |
| 1000 | 0,704 | 0,706 | 0,711 | 0,75, 0,5, 0,5 | **+0,5 [+0,1, +0,8]** | **+0,6 [+0,3, +1,0]** |
| 3000 | 0,721 | 0,722 | 0,725 | 0,1, 0,5, 0,75 | **+0,3 [+0,0, +0,5]** | **+0,3 [+0,1, +0,6]** |
| 10000 | 0,730 | 0,730 | 0,731 | 1,0, 0,75, 0,75 | +0,1 [-0,1, +0,3] | +0,1 [-0,1, +0,3] |

### Esp. 10 — B2 mescolato sulle serie caotiche: NRMSE a un passo, attenzione morbida (media geometrica di 3 semi)

| serie | N | B2 spento | B2 sostituisce (originale) | B2 mescolato | β scelto |
|---|---|---|---|---|---|
| Mackey–Glass | 250 | 0,1152 | 0,3907 | 0,1080 | 0,5, 0,75, 0,25 |
| Mackey–Glass | 1000 | 0,0437 | 0,4007 | 0,0422 | 0,25, 0,5, 0,25 |
| Mackey–Glass | 4000 | 0,0188 | 0,2041 | 0,0189 | 0,5, 0,25, 0,25 |
| Mackey–Glass, rumore 5 % | 250 | 0,1331 | 0,3582 | 0,1198 | 0,5, 0,9, 0,5 |
| Mackey–Glass, rumore 5 % | 1000 | 0,0826 | 0,3113 | 0,0670 | 0,75, 0,75, 0,75 |
| Mackey–Glass, rumore 5 % | 4000 | 0,0679 | 0,1876 | 0,0533 | 0,75, 0,75, 0,75 |
| Lorenz-63 | 250 | 0,0912 | 0,3718 | 0,0912 | 0,0, 0,0, 0,0 |
| Lorenz-63 | 1000 | 0,0365 | 0,4733 | 0,0365 | 0,0, 0,0, 0,0 |
| Lorenz-63 | 4000 | 0,0148 | 0,3950 | 0,0148 | 0,0, 0,0, 0,0 |

### Esp. 10 — B2 mescolato sul richiamo ritardato (finestra T + 4): episodi richiamati per intero, combinazioni viste / mai viste, media di 3 semi

| T | attenzione | β = 0,0 | β = 0,1 | β = 0,25 | β = 0,5 | β = 0,75 | β = 0,9 | β = 1,0 |
|---|---|---|---|---|---|---|---|---|
| 5 | morbida | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 |
| 5 | esatta | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 |
| 20 | morbida | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 |
| 20 | esatta | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 | 1,00 / 0,00 |

### Esp. 9 — baseline neurali sul testo senza limite di tempo (8 thread, arresto anticipato)

| modello | N | acc. (Esp. 3) | bpc (Esp. 3) | passi (Esp. 3) | acc. (senza limite) | bpc (senza limite) | passi (senza limite) | fermato da |
|---|---|---|---|---|---|---|---|---|
| LSTM | 391186 | 0,698 | 1,46 | 2300 | 0,692 | 1,46 | 2300 | arresto anticipato |
| Transformer | 391186 | 0,615 | 1,79 | 1000 | 0,701 | 1,45 | 7000 | arresto anticipato |
| Transformer | 128000 | 0,614 | 1,83 | 1100 | 0,643 | 1,80 | 3100 | arresto anticipato |
| Transformer | 32000 | 0,534 | 2,62 | 1100 | 0,534 | 2,62 | 1700 | arresto anticipato |
| Transformer | 8000 | 0,345 | 3,54 | 1100 | 0,345 | 3,54 | 1300 | arresto anticipato |
| Transformer | 2000 | 0,222 | 4,11 | 1100 | 0,222 | 4,11 | 1100 | arresto anticipato |
