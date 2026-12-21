# Tabelle: ablazione dell’attenzione ed efficienza

### Ablazione dell’attenzione — Exp. 1 parity: accuratezza ± IC 95 % / log-loss calibrata (nat)

| variante | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 spento | 0.764 ±0.014 / 0.49 | 0.910 ±0.009 / 0.29 | 0.938 ±0.008 / 0.27 | 0.945 ±0.005 / 0.23 | 0.945 ±0.005 / 0.22 |
| morbida, B2 acceso | 0.556 ±0.018 / 0.69 | 0.644 ±0.021 / 0.66 | 0.774 ±0.020 / 0.55 | 0.900 ±0.009 / 0.34 | 0.940 ±0.006 / 0.23 |
| esatta, B2 spento | 0.689 ±0.016 / 0.51 | 0.878 ±0.011 / 0.31 | 0.921 ±0.013 / 0.27 | 0.943 ±0.006 / 0.23 | 0.945 ±0.005 / 0.22 |
| esatta, B2 acceso | 0.690 ±0.016 / 0.51 | 0.877 ±0.011 / 0.31 | 0.912 ±0.017 / 0.31 | 0.940 ±0.008 / 0.25 | 0.945 ±0.005 / 0.22 |
| top-1, B2 spento | 0.707 ±0.020 / 0.63 | 0.896 ±0.010 / 0.34 | 0.922 ±0.015 / 0.28 | 0.941 ±0.008 / 0.23 | 0.945 ±0.005 / 0.21 |
| top-1, B2 acceso | 0.559 ±0.018 / 0.69 | 0.643 ±0.021 / 0.65 | 0.774 ±0.020 / 0.54 | 0.900 ±0.009 / 0.33 | 0.940 ±0.006 / 0.23 |
| nessuna, B2 spento | 0.495 ±0.011 / 0.69 | 0.499 ±0.008 / 0.69 | 0.495 ±0.011 / 0.69 | 0.502 ±0.012 / 0.69 | 0.502 ±0.012 / 0.69 |
| nessuna, B2 acceso | 0.549 ±0.016 / 0.69 | 0.596 ±0.021 / 0.68 | 0.759 ±0.021 / 0.56 | 0.895 ±0.010 / 0.35 | 0.940 ±0.006 / 0.23 |
| Kneser–Ney n-gram | 0.528 ±0.018 | 0.823 ±0.023 | 0.908 ±0.020 | 0.941 ±0.008 | 0.945 ±0.005 |
| LSTM | 0.567 ±0.016 | 0.613 ±0.015 | 0.812 ±0.022 | 0.897 ±0.011 | 0.936 ±0.006 |
| Transformer | 0.499 ±0.012 | 0.590 ±0.015 | 0.876 ±0.008 | 0.870 ±0.011 | 0.856 ±0.011 |
| Bayes optimum | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 |

### Exp. 1 parity: differenze appaiate di accuratezza rispetto all’attenzione morbida con B2 (grassetto = IC 95 % esclude 0)

| confronto | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 acceso − morbida, B2 spento | **-0.208** | **-0.266** | **-0.163** | **-0.045** | **-0.005** |
| morbida, B2 acceso − esatta, B2 spento | **-0.133** | **-0.234** | **-0.147** | **-0.043** | **-0.005** |
| morbida, B2 acceso − esatta, B2 acceso | **-0.134** | **-0.233** | **-0.137** | **-0.040** | **-0.004** |
| morbida, B2 acceso − top-1, B2 spento | **-0.151** | **-0.252** | **-0.148** | **-0.041** | **-0.005** |
| morbida, B2 acceso − top-1, B2 acceso | -0.003 | +0.001 | +0.000 | -0.000 | +0.000 |
| morbida, B2 acceso − nessuna, B2 spento | **+0.061** | **+0.145** | **+0.279** | **+0.398** | **+0.438** |
| morbida, B2 acceso − nessuna, B2 acceso | **+0.007** | **+0.048** | **+0.015** | **+0.005** | +0.000 |

### Ablazione dell’attenzione — Exp. 1 pfa: accuratezza ± IC 95 % / log-loss calibrata (nat)

| variante | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 spento | 0.678 ±0.010 / 0.80 | 0.695 ±0.010 / 0.66 | 0.706 ±0.010 / 0.63 | 0.721 ±0.010 / 0.58 | 0.731 ±0.010 / 0.57 |
| morbida, B2 acceso | 0.639 ±0.011 / 0.87 | 0.676 ±0.012 / 0.72 | 0.688 ±0.011 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.010 / 0.57 |
| esatta, B2 spento | 0.661 ±0.010 / 0.82 | 0.693 ±0.011 / 0.67 | 0.704 ±0.011 / 0.64 | 0.721 ±0.010 / 0.58 | 0.730 ±0.010 / 0.56 |
| esatta, B2 acceso | 0.673 ±0.009 / 0.81 | 0.697 ±0.011 / 0.67 | 0.706 ±0.011 / 0.64 | 0.722 ±0.010 / 0.58 | 0.730 ±0.010 / 0.56 |
| top-1, B2 spento | 0.677 ±0.010 / 0.98 | 0.689 ±0.010 / 0.96 | 0.711 ±0.011 / 0.92 | 0.720 ±0.011 / 0.90 | 0.726 ±0.011 / 0.89 |
| top-1, B2 acceso | 0.639 ±0.011 / 1.05 | 0.668 ±0.012 / 1.00 | 0.696 ±0.011 / 0.95 | 0.719 ±0.010 / 0.90 | 0.729 ±0.010 / 0.88 |
| nessuna, B2 spento | 0.427 ±0.009 / 1.23 | 0.429 ±0.009 / 1.23 | 0.429 ±0.009 / 1.22 | 0.429 ±0.009 / 1.22 | 0.429 ±0.009 / 1.22 |
| nessuna, B2 acceso | 0.620 ±0.010 / 0.86 | 0.683 ±0.011 / 0.72 | 0.693 ±0.011 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.010 / 0.57 |
| Kneser–Ney n-gram | 0.669 ±0.011 | 0.679 ±0.011 | 0.707 ±0.010 | 0.724 ±0.010 | 0.726 ±0.011 |
| LSTM | 0.631 ±0.010 | 0.693 ±0.010 | 0.712 ±0.010 | 0.729 ±0.009 | 0.734 ±0.009 |
| Transformer | 0.491 ±0.012 | 0.629 ±0.011 | 0.708 ±0.010 | 0.725 ±0.010 | 0.733 ±0.009 |
| Bayes optimum | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 |

### Exp. 1 pfa: differenze appaiate di accuratezza rispetto all’attenzione morbida con B2 (grassetto = IC 95 % esclude 0)

| confronto | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 acceso − morbida, B2 spento | **-0.038** | **-0.019** | **-0.018** | **-0.003** | **-0.007** |
| morbida, B2 acceso − esatta, B2 spento | **-0.021** | **-0.017** | **-0.017** | **-0.003** | **-0.006** |
| morbida, B2 acceso − esatta, B2 acceso | **-0.033** | **-0.021** | **-0.019** | **-0.003** | **-0.006** |
| morbida, B2 acceso − top-1, B2 spento | **-0.037** | **-0.013** | **-0.024** | -0.002 | -0.003 |
| morbida, B2 acceso − top-1, B2 acceso | +0.000 | **+0.008** | **-0.009** | -0.001 | **-0.005** |
| morbida, B2 acceso − nessuna, B2 spento | **+0.213** | **+0.247** | **+0.259** | **+0.290** | **+0.295** |
| morbida, B2 acceso − nessuna, B2 acceso | **+0.020** | **-0.007** | **-0.005** | +0.000 | +0.000 |

### Ablazione dell’attenzione — Exp. 2: NRMSE a un passo (media geometrica di 3 semi) / tempo di previsione valido (tempi di Lyapunov, Lorenz)

| sistema | variante | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|---|
| mg0.0 | morbida, B2 spento | 0.1152 | 0.0565 | 0.0437 | 0.0288 | 0.0188 |
| mg0.0 | morbida, B2 acceso | 0.3907 | 0.2586 | 0.4007 | 0.2346 | 0.2041 |
| mg0.0 | top-1, B2 spento | 0.1335 | 0.0736 | 0.0552 | 0.0370 | 0.0240 |
| mg0.0 | top-1, B2 acceso | 0.3912 | 0.2590 | 0.4008 | 0.2346 | 0.2081 |
| mg0.0 | nessuna, B2 spento | 1.0002 | 1.0002 | 1.0000 | 1.0000 | 1.0000 |
| mg0.0 | nessuna, B2 acceso | 0.3997 | 0.2685 | 0.4049 | 0.2449 | 0.2078 |
| mg0.05 | morbida, B2 spento | 0.1331 | 0.0937 | 0.0826 | 0.0727 | 0.0679 |
| mg0.05 | morbida, B2 acceso | 0.3582 | 0.2749 | 0.3113 | 0.1890 | 0.1876 |
| mg0.05 | top-1, B2 spento | 0.1575 | 0.1182 | 0.1036 | 0.0950 | 0.0886 |
| mg0.05 | top-1, B2 acceso | 0.3586 | 0.2751 | 0.3115 | 0.1890 | 0.1876 |
| mg0.05 | nessuna, B2 spento | 1.0002 | 1.0002 | 1.0000 | 1.0000 | 1.0000 |
| mg0.05 | nessuna, B2 acceso | 0.3694 | 0.2849 | 0.3141 | 0.1923 | 0.1935 |
| lorenz | morbida, B2 spento | 0.0912 / 0.9 | 0.0480 / 1.0 | 0.0365 / 1.4 | 0.0229 / 2.0 | 0.0148 / 2.2 |
| lorenz | morbida, B2 acceso | 0.3718 | 0.3956 | 0.4733 | 0.3812 | 0.3950 |
| lorenz | top-1, B2 spento | 0.0994 / 0.9 | 0.0556 / 1.1 | 0.0428 / 1.5 | 0.0274 / 2.0 | 0.0188 / 2.1 |
| lorenz | top-1, B2 acceso | 0.3702 | 0.3968 | 0.4734 | 0.3812 | 0.3950 |
| lorenz | nessuna, B2 spento | 0.6546 / 0.0 | 0.6331 / 0.0 | 0.6256 / 0.0 | 0.6183 / 0.0 | 0.6167 / 0.0 |
| lorenz | nessuna, B2 acceso | 0.3871 | 0.4112 | 0.4912 | 0.4007 | 0.4055 |

### Ablazione dell’attenzione — Exp. 3 testo: accuratezza / bpc calibrati (ordine scelto in validazione, copertura)

Syn²Pre ora addestrato fino all’intero corpus di 391k caratteri con il motore ottimizzato. Baseline: esecuzioni v1 (bpc non calibrati).

| variante | N=2000 | N=8000 | N=32000 | N=128000 | N=391186 |
|---|---|---|---|---|---|
| morbida, B2 spento | 0.339 / 3.87 (k=3, cov 1.00) | 0.454 / 3.08 (k=3, cov 1.00) | 0.531 / 2.55 (k=3, cov 1.00) | 0.621 / 2.14 (k=4, cov 1.00) | 0.652 / 1.94 (k=4, cov 1.00) |
| morbida, B2 acceso | 0.195 / 4.41 (k=2, cov 1.00) | 0.343 / 3.84 (k=2, cov 1.00) | 0.469 / 3.06 (k=2, cov 1.00) | 0.517 / 2.89 (k=3, cov 1.00) | 0.595 / 2.42 (k=3, cov 1.00) |
| esatta, B2 spento | 0.276 / 3.88 (k=3, cov 0.59) | 0.426 / 3.17 (k=3, cov 0.82) | 0.513 / 2.62 (k=3, cov 0.92) | 0.577 / 2.12 (k=3, cov 0.98) | 0.646 / 1.96 (k=4, cov 0.98) |
| esatta, B2 acceso | 0.339 / 3.81 (k=2, cov 0.90) | 0.453 / 3.19 (k=3, cov 0.82) | 0.530 / 2.59 (k=2, cov 0.97) | 0.624 / 2.11 (k=3, cov 0.98) | 0.671 / 1.93 (k=4, cov 0.98) |
| top-1, B2 spento | 0.325 / 4.07 (k=3, cov 1.00) | 0.445 / 3.62 (k=4, cov 1.00) | 0.534 / 3.27 (k=4, cov 1.00) | 0.617 / 2.80 (k=4, cov 1.00) | 0.650 / 2.61 (k=4, cov 1.00) |
| top-1, B2 acceso | 0.196 / 4.44 (k=2, cov 1.00) | 0.341 / 3.98 (k=2, cov 1.00) | 0.468 / 3.57 (k=2, cov 1.00) | 0.518 / 3.27 (k=3, cov 1.00) | 0.572 / 3.03 (k=4, cov 1.00) |
| nessuna, B2 spento | 0.151 / 4.58 (k=3, cov 1.00) | 0.151 / 4.51 (k=4, cov 1.00) | 0.151 / 4.54 (k=4, cov 1.00) | 0.151 / 4.50 (k=4, cov 1.00) | 0.151 / 4.45 (k=4, cov 1.00) |
| nessuna, B2 acceso | 0.176 / 4.45 (k=2, cov 1.00) | 0.323 / 3.90 (k=2, cov 1.00) | 0.462 / 3.09 (k=2, cov 1.00) | 0.499 / 3.02 (k=3, cov 1.00) | 0.581 / 2.49 (k=3, cov 1.00) |
| Kneser–Ney n-gram | 0.367 / 3.47 | 0.512 / 2.76 | 0.588 / 2.21 | 0.644 / 1.78 | 0.697 / 1.52 |
| LSTM | 0.310 / 4.69 | 0.457 / 3.01 | 0.565 / 2.31 | 0.641 / 1.75 | 0.698 / 1.46 |
| Transformer | 0.222 / 4.11 | 0.345 / 3.54 | 0.534 / 2.62 | 0.614 / 1.83 | 0.615 / 1.79 |

### Exp. 3: tempo di addestramento del motore ottimizzato (s, un thread) e testimoni memorizzati

| N | ordine | s addestr. | testimoni |
|---|---|---|---|
| 2000 | 2 | 2 | 792 |
| 2000 | 3 | 3 | 1097 |
| 2000 | 4 | 4 | 1282 |
| 8000 | 2 | 18 | 1638 |
| 8000 | 3 | 33 | 2844 |
| 8000 | 4 | 54 | 3772 |
| 32000 | 2 | 157 | 2906 |
| 32000 | 3 | 410 | 6533 |
| 32000 | 4 | 705 | 10253 |
| 128000 | 3 | 2670 | 14079 |
| 128000 | 4 | 3875 | 25954 |
| 391186 | 3 | 7442 | 24643 |
| 391186 | 4 | 12007 | 49395 |

### Ablazione dell’attenzione — Exp. 4: episodi completamente corretti (combinazioni viste / non viste, oppure n ≤ 12 / n = 13…24), media di 3 semi

| compito | T / n | finestra | variante | A | B |
|---|---|---|---|---|---|
| counting | 12 | 2 | morbida, B2 spento | 0.00 | 0.00 |
| counting | 12 | 2 | morbida, B2 acceso | 0.08 | 0.00 |
| counting | 12 | 2 | esatta, B2 spento | 0.00 | 0.00 |
| counting | 12 | 2 | esatta, B2 acceso | 0.08 | 0.00 |
| counting | 12 | 2 | top-1, B2 spento | 0.00 | 0.00 |
| counting | 12 | 2 | top-1, B2 acceso | 0.08 | 0.00 |
| counting | 12 | 2 | nessuna, B2 spento | 0.00 | 0.00 |
| counting | 12 | 2 | nessuna, B2 acceso | 0.08 | 0.00 |
| counting | 12 | 4 | morbida, B2 spento | 0.08 | 0.00 |
| counting | 12 | 4 | morbida, B2 acceso | 0.17 | 0.00 |
| counting | 12 | 4 | esatta, B2 spento | 0.08 | 0.00 |
| counting | 12 | 4 | esatta, B2 acceso | 0.17 | 0.00 |
| counting | 12 | 4 | top-1, B2 spento | 0.08 | 0.00 |
| counting | 12 | 4 | top-1, B2 acceso | 0.17 | 0.00 |
| counting | 12 | 4 | nessuna, B2 spento | 0.00 | 0.00 |
| counting | 12 | 4 | nessuna, B2 acceso | 0.17 | 0.00 |
| counting | 12 | 8 | morbida, B2 spento | 0.25 | 0.00 |
| counting | 12 | 8 | morbida, B2 acceso | 0.33 | 0.00 |
| counting | 12 | 8 | esatta, B2 spento | 0.25 | 0.00 |
| counting | 12 | 8 | esatta, B2 acceso | 0.33 | 0.00 |
| counting | 12 | 8 | top-1, B2 spento | 0.25 | 0.00 |
| counting | 12 | 8 | top-1, B2 acceso | 0.33 | 0.00 |
| counting | 12 | 8 | nessuna, B2 spento | 0.00 | 0.00 |
| counting | 12 | 8 | nessuna, B2 acceso | 0.33 | 0.00 |
| counting | 12 | 16 | morbida, B2 spento | 0.67 | 0.00 |
| counting | 12 | 16 | morbida, B2 acceso | 0.75 | 0.00 |
| counting | 12 | 16 | esatta, B2 spento | 0.67 | 0.00 |
| counting | 12 | 16 | esatta, B2 acceso | 0.75 | 0.00 |
| counting | 12 | 16 | top-1, B2 spento | 0.67 | 0.00 |
| counting | 12 | 16 | top-1, B2 acceso | 0.75 | 0.00 |
| counting | 12 | 16 | nessuna, B2 spento | 0.00 | 0.00 |
| counting | 12 | 16 | nessuna, B2 acceso | 0.75 | 0.00 |
| counting | 12 | 25 | morbida, B2 spento | 1.00 | 0.00 |
| counting | 12 | 25 | morbida, B2 acceso | 1.00 | 0.00 |
| counting | 12 | 25 | esatta, B2 spento | 1.00 | 0.00 |
| counting | 12 | 25 | esatta, B2 acceso | 1.00 | 0.00 |
| counting | 12 | 25 | top-1, B2 spento | 1.00 | 0.00 |
| counting | 12 | 25 | top-1, B2 acceso | 1.00 | 0.00 |
| counting | 12 | 25 | nessuna, B2 spento | 0.00 | 0.00 |
| counting | 12 | 25 | nessuna, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 4 | morbida, B2 spento | 1.00 | 1.00 |
| recall | 0 | 4 | morbida, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 4 | esatta, B2 spento | 1.00 | 0.00 |
| recall | 0 | 4 | esatta, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 4 | top-1, B2 spento | 1.00 | 0.00 |
| recall | 0 | 4 | top-1, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 4 | nessuna, B2 spento | 0.00 | 0.05 |
| recall | 0 | 4 | nessuna, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 8 | morbida, B2 spento | 1.00 | 0.00 |
| recall | 0 | 8 | morbida, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 8 | esatta, B2 spento | 1.00 | 0.00 |
| recall | 0 | 8 | esatta, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 8 | top-1, B2 spento | 1.00 | 0.00 |
| recall | 0 | 8 | top-1, B2 acceso | 1.00 | 0.00 |
| recall | 0 | 8 | nessuna, B2 spento | 0.00 | 0.05 |
| recall | 0 | 8 | nessuna, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 4 | morbida, B2 spento | 0.03 | 0.00 |
| recall | 5 | 4 | morbida, B2 acceso | 0.03 | 0.00 |
| recall | 5 | 4 | esatta, B2 spento | 0.01 | 0.00 |
| recall | 5 | 4 | esatta, B2 acceso | 0.01 | 0.00 |
| recall | 5 | 4 | top-1, B2 spento | 0.03 | 0.00 |
| recall | 5 | 4 | top-1, B2 acceso | 0.03 | 0.00 |
| recall | 5 | 4 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 5 | 4 | nessuna, B2 acceso | 0.02 | 0.00 |
| recall | 5 | 8 | morbida, B2 spento | 0.11 | 0.00 |
| recall | 5 | 8 | morbida, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 8 | esatta, B2 spento | 0.09 | 0.00 |
| recall | 5 | 8 | esatta, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 8 | top-1, B2 spento | 0.11 | 0.00 |
| recall | 5 | 8 | top-1, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 8 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 5 | 8 | nessuna, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 9 | morbida, B2 spento | 1.00 | 1.00 |
| recall | 5 | 9 | morbida, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 9 | esatta, B2 spento | 1.00 | 0.00 |
| recall | 5 | 9 | esatta, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 9 | top-1, B2 spento | 1.00 | 0.00 |
| recall | 5 | 9 | top-1, B2 acceso | 1.00 | 0.00 |
| recall | 5 | 9 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 5 | 9 | nessuna, B2 acceso | 1.00 | 0.00 |
| recall | 20 | 4 | morbida, B2 spento | 0.03 | 0.00 |
| recall | 20 | 4 | morbida, B2 acceso | 0.03 | 0.00 |
| recall | 20 | 4 | esatta, B2 spento | 0.01 | 0.00 |
| recall | 20 | 4 | esatta, B2 acceso | 0.01 | 0.00 |
| recall | 20 | 4 | top-1, B2 spento | 0.03 | 0.00 |
| recall | 20 | 4 | top-1, B2 acceso | 0.03 | 0.00 |
| recall | 20 | 4 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 20 | 4 | nessuna, B2 acceso | 0.02 | 0.00 |
| recall | 20 | 8 | morbida, B2 spento | 0.03 | 0.00 |
| recall | 20 | 8 | morbida, B2 acceso | 0.03 | 0.00 |
| recall | 20 | 8 | esatta, B2 spento | 0.01 | 0.00 |
| recall | 20 | 8 | esatta, B2 acceso | 0.01 | 0.00 |
| recall | 20 | 8 | top-1, B2 spento | 0.03 | 0.00 |
| recall | 20 | 8 | top-1, B2 acceso | 0.03 | 0.00 |
| recall | 20 | 8 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 20 | 8 | nessuna, B2 acceso | 0.02 | 0.00 |
| recall | 20 | 24 | morbida, B2 spento | 1.00 | 1.00 |
| recall | 20 | 24 | morbida, B2 acceso | 1.00 | 0.00 |
| recall | 20 | 24 | esatta, B2 spento | 1.00 | 0.00 |
| recall | 20 | 24 | esatta, B2 acceso | 1.00 | 0.00 |
| recall | 20 | 24 | top-1, B2 spento | 1.00 | 0.00 |
| recall | 20 | 24 | top-1, B2 acceso | 1.00 | 0.00 |
| recall | 20 | 24 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 20 | 24 | nessuna, B2 acceso | 1.00 | 0.00 |
| recall | 50 | 4 | morbida, B2 spento | 0.03 | 0.00 |
| recall | 50 | 4 | morbida, B2 acceso | 0.03 | 0.00 |
| recall | 50 | 4 | esatta, B2 spento | 0.01 | 0.00 |
| recall | 50 | 4 | esatta, B2 acceso | 0.01 | 0.00 |
| recall | 50 | 4 | top-1, B2 spento | 0.03 | 0.00 |
| recall | 50 | 4 | top-1, B2 acceso | 0.03 | 0.00 |
| recall | 50 | 4 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 50 | 4 | nessuna, B2 acceso | 0.02 | 0.00 |
| recall | 50 | 8 | morbida, B2 spento | 0.03 | 0.00 |
| recall | 50 | 8 | morbida, B2 acceso | 0.03 | 0.00 |
| recall | 50 | 8 | esatta, B2 spento | 0.01 | 0.00 |
| recall | 50 | 8 | esatta, B2 acceso | 0.01 | 0.00 |
| recall | 50 | 8 | top-1, B2 spento | 0.03 | 0.00 |
| recall | 50 | 8 | top-1, B2 acceso | 0.03 | 0.00 |
| recall | 50 | 8 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 50 | 8 | nessuna, B2 acceso | 0.02 | 0.00 |
| recall | 50 | 54 | morbida, B2 spento | 1.00 | 1.00 |
| recall | 50 | 54 | morbida, B2 acceso | 1.00 | 0.00 |
| recall | 50 | 54 | esatta, B2 spento | 1.00 | 0.00 |
| recall | 50 | 54 | esatta, B2 acceso | 1.00 | 0.00 |
| recall | 50 | 54 | top-1, B2 spento | 1.00 | 0.00 |
| recall | 50 | 54 | top-1, B2 acceso | 1.00 | 0.00 |
| recall | 50 | 54 | nessuna, B2 spento | 0.00 | 0.00 |
| recall | 50 | 54 | nessuna, B2 acceso | 1.00 | 0.00 |

### Ablazione dell’attenzione — Exp. 6 accuratezza di riempimento (finestra di 8 token; _local = finestra di 5)

| modello | N=300 | N=1000 | N=3000 |
|---|---|---|---|
| oracle | 0.885 ±0.006 | 0.881 ±0.007 | 0.880 ±0.006 |
| bilstm_mlm | 0.848 ±0.008 | 0.867 ±0.007 | 0.878 ±0.007 |
| hard | 0.658 ±0.008 | 0.774 ±0.007 | 0.845 ±0.008 |
| hard_local | 0.801 ±0.008 | 0.839 ±0.007 | 0.847 ±0.007 |
| kn_bayes | 0.850 ±0.007 | 0.864 ±0.007 | 0.876 ±0.007 |
| none | 0.429 ±0.010 | 0.434 ±0.010 | 0.430 ±0.010 |
| none_local | 0.429 ±0.010 | 0.434 ±0.010 | 0.430 ±0.010 |
| soft | 0.776 ±0.008 | 0.824 ±0.007 | 0.860 ±0.008 |
| soft_local | 0.816 ±0.008 | 0.830 ±0.007 | 0.847 ±0.008 |
| top1 | 0.765 ±0.008 | 0.817 ±0.007 | 0.858 ±0.008 |
| top1_local | 0.811 ±0.008 | 0.830 ±0.007 | 0.847 ±0.008 |
| transformer_mlm | 0.830 ±0.007 | 0.862 ±0.007 | 0.864 ±0.007 |

### Latenza, memoria e throughput sulla CPU del portatile (macchina inattiva, alimentazione di rete, governor performance; un processo nuovo per riga)

| compito | metodo | s addestr. | s / passo | p50 ms | p95 ms | MB | q/s (16 proc) | accelerazione |
|---|---|---|---|---|---|---|---|---|
| parity_1000 | syn2pre_original_soft_indep | 0.766 | – | 0.379 | 0.439 | 0.801 | – | – |
| parity_1000 | syn2pre_fast_soft_indep | 0.285 | – | 0.104 | 0.129 | 0.832 | – | – |
| parity_1000 | syn2pre_original_hard_indep | 0.762 | – | 0.35 | 0.417 | 0.984 | – | – |
| parity_1000 | syn2pre_fast_hard_indep | 0.287 | – | 0.0319 | 0.0392 | 1.08 | – | – |
| parity_1000 | syn2pre_original_soft_live | 0.78 | – | 1.15 | 1.27 | 0.727 | – | – |
| parity_1000 | syn2pre_fast_soft_live | 0.282 | – | 0.302 | 0.345 | 0.922 | – | – |
| parity_1000 | syn2pre_original_hard_live | 0.772 | – | 1.06 | 1.18 | 0.844 | – | – |
| parity_1000 | syn2pre_fast_hard_live | 0.282 | – | 0.136 | 0.174 | 1.04 | – | – |
| parity_1000 | syn2pre_fast_top1_indep | 0.293 | – | 0.105 | 0.171 | 0.742 | – | – |
| parity_1000 | syn2pre_fast_none_indep | 0.287 | – | 0.031 | 0.0401 | 0.867 | – | – |
| parity_1000 | syn2pre_fast_nopsi_hard_indep | 0.00507 | – | 0.0322 | 0.046 | 0.43 | – | – |
| parity_1000 | syn2pre_fast_nopsi_hard_live | 0.00419 | – | 0.138 | 0.181 | 0.43 | – | – |
| parity_1000 | kneser_ney | 0.00257 | – | 0.0197 | 0.0205 | 0 | – | – |
| parity_1000 | lstm_1thr | – | 0.0196 | 0.157 | 0.2 | 183 | – | – |
| parity_1000 | lstm_8thr | – | 0.0105 | 0.161 | 0.175 | 181 | – | – |
| parity_1000 | lstm_16thr | – | 0.0142 | 0.193 | 0.254 | 182 | – | – |
| parity_1000 | transformer_1thr | – | 0.0545 | 0.594 | 0.654 | 214 | – | – |
| parity_1000 | transformer_8thr | – | 0.0327 | 0.455 | 0.513 | 218 | – | – |
| parity_1000 | transformer_16thr | – | 0.0477 | 0.582 | 1.01 | 220 | – | – |
| text_2000 | syn2pre_original_soft_indep | 7.32 | – | 3.4 | 3.71 | 10.4 | – | – |
| text_2000 | syn2pre_fast_soft_indep | 0.945 | – | 0.2 | 0.219 | 2.13 | – | – |
| text_2000 | syn2pre_original_hard_indep | 7.16 | – | 2.92 | 3.53 | 10.2 | – | – |
| text_2000 | syn2pre_fast_hard_indep | 0.939 | – | 0.0388 | 0.0424 | 2.07 | – | – |
| text_2000 | syn2pre_original_soft_live | 7.21 | – | 9.24 | 10.4 | 10.2 | – | – |
| text_2000 | syn2pre_fast_soft_live | 0.935 | – | 0.638 | 0.686 | 2.14 | – | – |
| text_2000 | syn2pre_original_hard_live | 7.17 | – | 6.22 | 9.26 | 10.4 | – | – |
| text_2000 | syn2pre_fast_hard_live | 0.941 | – | 0.0771 | 0.213 | 2.31 | – | – |
| text_2000 | syn2pre_fast_top1_indep | 0.932 | – | 0.198 | 0.213 | 2.24 | – | – |
| text_2000 | syn2pre_fast_none_indep | 0.935 | – | 0.0406 | 0.0461 | 2.13 | – | – |
| text_2000 | syn2pre_fast_nopsi_hard_indep | 0.0119 | – | 0.039 | 0.0458 | 0.949 | – | – |
| text_2000 | syn2pre_fast_nopsi_hard_live | 0.0119 | – | 0.0709 | 0.212 | 1.07 | – | – |
| text_2000 | kneser_ney | 0.00822 | – | 0.0258 | 0.0344 | 0.668 | – | – |
| text_2000 | lstm_1thr | – | 0.312 | 0.41 | 0.431 | 294 | – | – |
| text_2000 | lstm_8thr | – | 0.0935 | 0.254 | 0.286 | 292 | – | – |
| text_2000 | lstm_16thr | – | 0.11 | 0.297 | 0.327 | 295 | – | – |
| text_2000 | transformer_1thr | – | 0.51 | 3.85 | 3.97 | 578 | – | – |
| text_2000 | transformer_8thr | – | 0.271 | 1.6 | 1.69 | 592 | – | – |
| text_2000 | transformer_16thr | – | 0.33 | 1.88 | 1.97 | 592 | – | – |
| text_32000 | syn2pre_fast_soft_indep | 88.9 | – | 0.782 | 0.838 | 14.7 | – | – |
| text_32000 | syn2pre_fast_hard_indep | 78.4 | – | 0.134 | 0.153 | 14.9 | – | – |
| text_32000 | syn2pre_fast_soft_live | 86.7 | – | 2.85 | 2.96 | 14.9 | – | – |
| text_32000 | syn2pre_fast_hard_live | 87.3 | – | 0.692 | 0.708 | 15.9 | – | – |
| text_32000 | syn2pre_fast_top1_indep | 87.1 | – | 0.781 | 0.839 | 14.8 | – | – |
| text_32000 | syn2pre_fast_none_indep | 80.5 | – | 0.301 | 0.323 | 15.8 | – | – |
| text_32000 | syn2pre_fast_nopsi_hard_indep | 0.435 | – | 0.204 | 0.243 | 11.6 | – | – |
| text_32000 | syn2pre_fast_nopsi_hard_live | 0.45 | – | 1.74 | 1.81 | 11.9 | – | – |
| text_32000 | kneser_ney | 0.215 | – | 0.0886 | 0.126 | 8.18 | – | – |
| text_32000 | lstm_1thr | – | 0.324 | 0.404 | 0.426 | 296 | – | – |
| text_32000 | lstm_8thr | – | 0.0943 | 0.261 | 0.306 | 290 | – | – |
| text_32000 | lstm_16thr | – | 0.109 | 0.303 | 0.35 | 298 | – | – |
| text_32000 | transformer_1thr | – | 0.508 | 3.92 | 3.98 | 597 | – | – |
| text_32000 | transformer_8thr | – | 0.316 | 3.14 | 3.31 | 589 | – | – |
| text_32000 | transformer_16thr | – | 0.322 | 1.84 | 1.93 | 584 | – | – |
| text_32000 | syn2pre_fast_soft_parallel16 | – | – | – | – | – | 3.72e+03 | 2.94 |
| text_32000 | syn2pre_fast_hard_parallel16 | – | – | – | – | – | 7.85e+04 | 6.18 |
| mg_2000 | syn2pre_original_soft_indep | 4.96 | – | 1.15 | 1.17 | 0 | – | – |
| mg_2000 | syn2pre_fast_soft_indep | 0.876 | – | 0.204 | 0.215 | 0 | – | – |
| mg_2000 | syn2pre_original_soft_live | 4.97 | – | 4.39 | 5.53 | 0 | – | – |
| mg_2000 | syn2pre_fast_soft_live | 0.889 | – | 0.983 | 1.04 | 0 | – | – |
| mg_2000 | gp | 15.7 | – | 0.105 | 0.114 | 571 | – | – |
| mg_2000 | nvar | 0.00935 | – | 0.193 | 0.208 | 1.29 | – | – |
| mg_2000 | esn | 0.204 | – | 0.0415 | 0.0576 | 25.2 | – | – |
