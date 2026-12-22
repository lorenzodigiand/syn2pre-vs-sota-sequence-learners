# Risultati dell’Esperimento 11 (generati da analysis_exp11.py)

Macchina: AMD Ryzen 7 5825U with Radeon Graphics, 16 CPU logiche, 15.0 GB di RAM visibili; Python 3.12.3, numpy 2.5.4; Linux-7.0.0-44-generic-x86_64-with-glibc2.39; 1 thread per ogni metodo; limiti 30 min e 4 GB per prova; checksum di Syn2Pre corretti: sì.

## Parte 1: verifica controllata (bit ripetuti; accuratezza sul primo bit di ogni coppia)
**N = 250 finestre di addestramento** (media di 3 semi, intervallo tra parentesi se i semi differiscono)

| metodo | (i) tutti gli scostamenti: A | (i) B | (i) C | (ii) allineate: A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, attenzione morbida | 50,3 % (49,6 %–51,2 %) | 95,8 % (87,3 %–100,0 %) | 50,1 % (50,0 %–50,1 %) | 49,5 % (48,8 %–50,1 %) | 100,0 % | 49,4 % (48,8 %–49,7 %) |
| LF3, corrispondenza esatta | 50,3 % (49,6 %–51,2 %) | 87,7 % (87,3 %–88,1 %) | 50,1 % (50,0 %–50,1 %) | 49,0 % (48,2 %–50,1 %) | 100,0 % | 49,4 % (48,8 %–49,7 %) |
| LF3, top-1 | 49,8 % (48,9 %–50,8 %) | 87,5 % (75,3 %–100,0 %) | 49,6 % (48,9 %–50,0 %) | 49,4 % (48,2 %–50,9 %) | 100,0 % | 50,0 % (49,6 %–50,2 %) |
| LF3, nessuna attenzione | 49,7 % (48,9 %–50,2 %) | 49,7 % (48,9 %–50,2 %) | 49,7 % (48,9 %–50,2 %) | 49,8 % (48,8 %–50,3 %) | 49,8 % (48,8 %–50,3 %) | 49,8 % (48,8 %–50,3 %) |
| 1-vicino più prossimo | 50,3 % (49,6 %–51,2 %) | 87,7 % (87,3 %–88,1 %) | 50,1 % (50,0 %–50,1 %) | 49,3 % (48,8 %–50,1 %) | 100,0 % | 49,4 % (48,8 %–49,7 %) |
| copia il bit successivo (solo B) | – | 100,0 % | – | – | 100,0 % | – |

**N = 500 finestre di addestramento** (media di 3 semi, intervallo tra parentesi se i semi differiscono)

| metodo | (i) tutti gli scostamenti: A | (i) B | (i) C | (ii) allineate: A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, attenzione morbida | 50,3 % (49,7 %–51,3 %) | 87,6 % (87,4 %–88,0 %) | 50,0 % (49,7 %–50,2 %) | 49,3 % (48,6 %–50,4 %) | 100,0 % | 49,5 % (49,1 %–50,0 %) |
| LF3, corrispondenza esatta | 50,3 % (49,8 %–50,9 %) | 87,6 % (87,4 %–88,0 %) | 50,0 % (49,7 %–50,2 %) | 49,3 % (48,6 %–50,4 %) | 100,0 % | 49,5 % (49,1 %–50,0 %) |
| LF3, top-1 | 50,1 % (48,8 %–51,7 %) | 87,6 % (75,4 %–100,0 %) | 49,6 % (48,8 %–50,2 %) | 50,0 % (49,6 %–50,8 %) | 100,0 % | 49,5 % (49,1 %–50,0 %) |
| LF3, nessuna attenzione | 49,8 % (48,8 %–50,3 %) | 49,8 % (48,8 %–50,3 %) | 49,8 % (48,8 %–50,3 %) | 49,6 % (49,4 %–50,0 %) | 49,6 % (49,4 %–50,0 %) | 49,6 % (49,4 %–50,0 %) |
| 1-vicino più prossimo | 50,5 % (50,0 %–50,9 %) | 87,6 % (87,4 %–88,0 %) | 50,0 % (49,7 %–50,2 %) | 49,2 % (48,6 %–50,0 %) | 100,0 % | 49,5 % (49,1 %–50,0 %) |
| copia il bit successivo (solo B) | – | 100,0 % | – | – | 100,0 % | – |

**N = 1000 finestre di addestramento** (media di 3 semi, intervallo tra parentesi se i semi differiscono)

| metodo | (i) tutti gli scostamenti: A | (i) B | (i) C | (ii) allineate: A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, attenzione morbida | 50,8 % (50,0 %–51,4 %) | 87,6 % (87,2 %–88,0 %) | 50,5 % (50,0 %–50,9 %) | 50,7 % (48,4 %–52,8 %) | 100,0 % | 49,2 % (48,4 %–50,2 %) |
| LF3, corrispondenza esatta | 51,0 % (50,0 %–52,2 %) | 87,7 % (87,2 %–88,0 %) | 50,5 % (50,0 %–50,9 %) | 49,3 % (48,4 %–51,0 %) | 100,0 % | 49,7 % (48,4 %–50,7 %) |
| LF3, top-1 | 51,1 % (50,8 %–51,4 %) | 91,6 % (87,2 %–100,0 %) | 50,5 % (50,0 %–50,9 %) | 50,4 % (49,1 %–51,6 %) | 100,0 % | 49,6 % (48,4 %–50,3 %) |
| LF3, nessuna attenzione | 49,6 % (49,5 %–50,0 %) | 49,6 % (49,5 %–50,0 %) | 49,6 % (49,5 %–50,0 %) | 49,6 % (48,4 %–50,3 %) | 49,6 % (48,4 %–50,3 %) | 49,6 % (48,4 %–50,3 %) |
| 1-vicino più prossimo | 50,9 % (50,0 %–51,8 %) | 87,7 % (87,2 %–88,0 %) | 50,5 % (50,0 %–50,9 %) | 49,3 % (48,4 %–51,0 %) | 100,0 % | 49,5 % (48,4 %–50,2 %) |
| copia il bit successivo (solo B) | – | 100,0 % | – | – | 100,0 % | – |

Stato congelato: 18 checkpoint LF3 su 18 invariati dopo aver risposto ad A, B e C (436 320 interrogazioni; avanzano solo i due contatori di lavoro, esattamente di uno per interrogazione). Motore veloce sulle stesse interrogazioni: differenza massima dall’originale 2,8e-16.
## Parte 2: domanda elettrica oraria di un’abitazione
**MAE sul test in kW con N = 1000 finestre di addestramento** (1410 obiettivi di test, marzo–aprile 2010; più basso è meglio; tra parentesi l’impostazione scelta in validazione)

| metodo | A previsione (−4…−1) | B buco (−2,−1,+1,+2) | C previsione breve (−2,−1) |
|---|---|---|---|
| ultimo valore / interp. lineare | 0,389 | 0,300 | 0,389 |
| 1-vicino più prossimo | 0,564 | 0,408 | 0,552 |
| k vicini più prossimi | 0,418 (k = 20) | 0,302 (k = 20) | 0,403 (k = 50) |
| regressione ridge | 0,419 (α = 0.001) | 0,302 (α = 10) | 0,413 (α = 0.001) |
| LF3, attenzione morbida | 0,493 | 0,346 | 0,470 |
| LF3, top-1 | 0,570 | 0,409 | 0,552 |
| LF3, nessuna attenzione | 0,668 | 0,668 | 0,668 |
| LF3 (lettura scelta in validazione) | 0,493 (morbida) | 0,346 (morbida) | 0,470 (morbida) |

**MAE sul test (kW) al crescere dell’addestramento: LF3 / 1-NN / miglior metodo di riferimento**

| N | A | B | C |
|---|---|---|---|
| 250 | 0,500 / 0,566 / 0,389 (regola) | 0,333 / 0,368 / 0,300 (regola) | 0,487 / 0,548 / 0,389 (regola) |
| 500 | 0,489 / 0,558 / 0,389 (regola) | 0,346 / 0,405 / 0,300 (regola) | 0,484 / 0,573 / 0,389 (regola) |
| 1 000 | 0,493 / 0,564 / 0,389 (regola) | 0,346 / 0,408 / 0,300 (regola) | 0,470 / 0,552 / 0,389 (regola) |
| 2 000 | 0,489 / 0,574 / 0,389 (regola) | 0,341 / 0,400 / 0,295 (k-NN) | 0,505 / 0,596 / 0,389 (regola) |
| 4 000 | 0,453 / 0,540 / 0,389 (ridge) | 0,334 / 0,392 / 0,287 (k-NN) | 0,469 / 0,559 / 0,387 (k-NN) |
| 8 000 | 0,442 / 0,521 / 0,389 (regola) | 0,324 / 0,378 / 0,288 (k-NN) | 0,463 / 0,547 / 0,386 (k-NN) |

**Cosa aggiunge il secondo lato: differenza di MAE in kW (negativa = B migliore), IC 95 % bootstrap a blocchi**

| N | LF3: B − C | LF3: B − A | 1-NN: B − C | 1-NN: B − A | ridge: B − C | ridge: B − A |
|---|---|---|---|---|---|---|
| 250 | **-0,154 [-0,175, -0,134]** | **-0,167 [-0,186, -0,145]** | **-0,180 [-0,207, -0,154]** | **-0,198 [-0,226, -0,171]** | **-0,114 [-0,123, -0,104]** | **-0,122 [-0,133, -0,110]** |
| 500 | **-0,138 [-0,168, -0,116]** | **-0,143 [-0,165, -0,123]** | **-0,168 [-0,202, -0,139]** | **-0,153 [-0,180, -0,126]** | **-0,109 [-0,120, -0,098]** | **-0,114 [-0,126, -0,102]** |
| 1 000 | **-0,124 [-0,149, -0,101]** | **-0,147 [-0,169, -0,121]** | **-0,144 [-0,175, -0,115]** | **-0,156 [-0,182, -0,124]** | **-0,111 [-0,122, -0,100]** | **-0,118 [-0,130, -0,106]** |
| 2 000 | **-0,164 [-0,190, -0,141]** | **-0,148 [-0,173, -0,124]** | **-0,196 [-0,228, -0,169]** | **-0,174 [-0,204, -0,144]** | **-0,107 [-0,118, -0,097]** | **-0,111 [-0,123, -0,099]** |
| 4 000 | **-0,135 [-0,160, -0,115]** | **-0,119 [-0,140, -0,101]** | **-0,167 [-0,202, -0,139]** | **-0,148 [-0,175, -0,124]** | **-0,091 [-0,102, -0,083]** | **-0,091 [-0,100, -0,082]** |
| 8 000 | **-0,138 [-0,161, -0,119]** | **-0,118 [-0,139, -0,096]** | **-0,168 [-0,200, -0,140]** | **-0,143 [-0,176, -0,111]** | **-0,095 [-0,105, -0,085]** | **-0,094 [-0,104, -0,084]** |

**LF3 (lettura scelta in validazione) meno ciascun metodo di riferimento: differenza di MAE in kW (negativa = LF3 migliore)**

| N | maschera | − ultimo valore / interp. | − 1-NN | − k-NN | − ridge |
|---|---|---|---|---|---|
| 250 | A | **+0,110 [+0,087, +0,130]** | **-0,066 [-0,080, -0,055]** | **+0,054 [+0,035, +0,072]** | **+0,076 [+0,054, +0,095]** |
| 250 | B | **+0,033 [+0,020, +0,046]** | **-0,035 [-0,046, -0,025]** | **+0,018 [+0,005, +0,030]** | **+0,031 [+0,017, +0,043]** |
| 250 | C | **+0,097 [+0,075, +0,118]** | **-0,062 [-0,075, -0,048]** | **+0,076 [+0,058, +0,094]** | **+0,071 [+0,050, +0,092]** |
| 500 | A | **+0,100 [+0,077, +0,121]** | **-0,069 [-0,081, -0,057]** | **+0,063 [+0,042, +0,083]** | **+0,074 [+0,052, +0,096]** |
| 500 | B | **+0,046 [+0,032, +0,059]** | **-0,060 [-0,072, -0,049]** | **+0,035 [+0,023, +0,046]** | **+0,045 [+0,031, +0,058]** |
| 500 | C | **+0,095 [+0,069, +0,123]** | **-0,089 [-0,106, -0,073]** | **+0,085 [+0,064, +0,107]** | **+0,074 [+0,053, +0,099]** |
| 1 000 | A | **+0,104 [+0,076, +0,127]** | **-0,072 [-0,086, -0,056]** | **+0,075 [+0,055, +0,091]** | **+0,073 [+0,050, +0,092]** |
| 1 000 | B | **+0,046 [+0,030, +0,062]** | **-0,062 [-0,073, -0,052]** | **+0,043 [+0,030, +0,059]** | **+0,044 [+0,028, +0,061]** |
| 1 000 | C | **+0,080 [+0,060, +0,103]** | **-0,082 [-0,097, -0,068]** | **+0,067 [+0,051, +0,086]** | **+0,057 [+0,039, +0,078]** |
| 2 000 | A | **+0,100 [+0,074, +0,126]** | **-0,084 [-0,101, -0,069]** | **+0,078 [+0,058, +0,098]** | **+0,078 [+0,058, +0,098]** |
| 2 000 | B | **+0,042 [+0,024, +0,059]** | **-0,059 [-0,070, -0,048]** | **+0,046 [+0,032, +0,060]** | **+0,041 [+0,023, +0,058]** |
| 2 000 | C | **+0,116 [+0,095, +0,140]** | **-0,091 [-0,104, -0,079]** | **+0,103 [+0,088, +0,120]** | **+0,097 [+0,078, +0,118]** |
| 4 000 | A | **+0,063 [+0,045, +0,083]** | **-0,087 [-0,102, -0,072]** | **+0,057 [+0,043, +0,073]** | **+0,064 [+0,048, +0,080]** |
| 4 000 | B | **+0,034 [+0,017, +0,049]** | **-0,058 [-0,072, -0,046]** | **+0,047 [+0,033, +0,061]** | **+0,035 [+0,018, +0,050]** |
| 4 000 | C | **+0,080 [+0,062, +0,100]** | **-0,090 [-0,108, -0,076]** | **+0,082 [+0,068, +0,100]** | **+0,079 [+0,063, +0,097]** |
| 8 000 | A | **+0,053 [+0,033, +0,073]** | **-0,079 [-0,094, -0,064]** | **+0,048 [+0,032, +0,063]** | **+0,049 [+0,032, +0,067]** |
| 8 000 | B | **+0,024 [+0,010, +0,039]** | **-0,054 [-0,065, -0,043]** | **+0,037 [+0,023, +0,051]** | **+0,025 [+0,010, +0,040]** |
| 8 000 | C | **+0,073 [+0,056, +0,092]** | **-0,084 [-0,100, -0,071]** | **+0,076 [+0,062, +0,093]** | **+0,069 [+0,054, +0,086]** |

**Costo sul portatile (1 thread, processo nuovo per ogni prova; tempi di interrogazione per la maschera B)**

| N | metodo | preparazione dati (s) | adattamento / educazione (s) | interrogazione mediana / p95 (ms) | RAM di picco (MB) | modello salvato (KB) |
|---|---|---|---|---|---|---|
| 250 | ultimo valore / interp. lineare | 0,09 | 0 | 0,0003 / 0,0004 | 49 | 0,0 |
| 250 | 1-vicino più prossimo | 0,09 | 0,000 | 0,0128 / 0,0168 | 50 | 13,7 |
| 250 | regressione ridge | 0,09 | 0,000 | 0,0025 / 0,0025 | 49 | 0,1 |
| 250 | LF3, attenzione morbida | 0,09 | 0,213 | 0,3571 / 0,3965 | 49 | 40,3 |
| 250 | LF3, attenzione morbida, motore veloce | 0,09 | 0,056 | 0,0902 / 0,1075 | 49 | 40,3 |
| 500 | ultimo valore / interp. lineare | 0,09 | 0 | 0,0004 / 0,0004 | 50 | 0,0 |
| 500 | 1-vicino più prossimo | 0,09 | 0,000 | 0,0148 / 0,0199 | 49 | 27,3 |
| 500 | regressione ridge | 0,09 | 0,000 | 0,0025 / 0,0026 | 49 | 0,1 |
| 500 | LF3, attenzione morbida | 0,09 | 0,548 | 0,4765 / 0,5318 | 50 | 79,8 |
| 500 | LF3, attenzione morbida, motore veloce | 0,09 | 0,127 | 0,1067 / 0,1318 | 50 | 79,8 |
| 1 000 | ultimo valore / interp. lineare | 0,09 | 0 | 0,0004 / 0,0004 | 50 | 0,0 |
| 1 000 | 1-vicino più prossimo | 0,09 | 0,000 | 0,0181 / 0,0246 | 50 | 54,7 |
| 1 000 | regressione ridge | 0,09 | 0,000 | 0,0025 / 0,0026 | 49 | 0,1 |
| 1 000 | LF3, attenzione morbida | 0,09 | 1,607 | 0,7300 / 0,7730 | 49 | 158,9 |
| 1 000 | LF3, attenzione morbida, motore veloce | 0,09 | 0,316 | 0,1415 / 0,1608 | 49 | 158,9 |
| 2 000 | ultimo valore / interp. lineare | 0,09 | 0 | 0,0004 / 0,0004 | 50 | 0,0 |
| 2 000 | 1-vicino più prossimo | 0,09 | 0,000 | 0,0249 / 0,0315 | 49 | 109,4 |
| 2 000 | regressione ridge | 0,09 | 0,000 | 0,0025 / 0,0025 | 49 | 0,1 |
| 2 000 | LF3, attenzione morbida | 0,09 | 5,191 | 1,2017 / 1,2896 | 49 | 320,0 |
| 2 000 | LF3, attenzione morbida, motore veloce | 0,09 | 0,881 | 0,2103 / 0,2381 | 49 | 320,0 |
| 4 000 | ultimo valore / interp. lineare | 0,09 | 0 | 0,0003 / 0,0004 | 50 | 0,0 |
| 4 000 | 1-vicino più prossimo | 0,09 | 0,000 | 0,0381 / 0,0475 | 49 | 218,8 |
| 4 000 | regressione ridge | 0,09 | 0,000 | 0,0024 / 0,0025 | 49 | 0,1 |
| 4 000 | LF3, attenzione morbida | 0,09 | 18,614 | 5,3077 / 5,5512 | 49 | 642,3 |
| 4 000 | LF3, attenzione morbida, motore veloce | 0,09 | 2,669 | 0,3390 / 0,3718 | 49 | 642,3 |
| 8 000 | ultimo valore / interp. lineare | 0,10 | 0 | 0,0003 / 0,0004 | 49 | 0,0 |
| 8 000 | 1-vicino più prossimo | 0,09 | 0,000 | 0,0578 / 0,0736 | 50 | 437,5 |
| 8 000 | regressione ridge | 0,09 | 0,000 | 0,0024 / 0,0025 | 49 | 0,1 |
| 8 000 | LF3, attenzione morbida | 0,09 | 75,778 | 4,9554 / 5,2265 | 52 | 1286,6 |
| 8 000 | LF3, attenzione morbida, motore veloce | 0,09 | 9,021 | 0,5832 / 0,6423 | 52 | 1286,6 |

**Stesse interrogazioni, implementazione cambiata: LF3 originale → nostro motore veloce; e verifica dello stato congelato**

| N | educazione s | interrogazione ms (mediana, morbida, media di A/B/C) | max |differenza nelle risposte| (kW) | stesse mancate risposte | stato invariato | interrogazioni |
|---|---|---|---|---|---|---|
| 250 | 0,21 → 0,056 (×3,8) | 0,353 → 0,088 (×4,0) | 0.0e+00 | sì | sì | 24 768 |
| 500 | 0,55 → 0,127 (×4,3) | 0,472 → 0,104 (×4,5) | 0.0e+00 | sì | sì | 24 768 |
| 1 000 | 1,61 → 0,316 (×5,1) | 0,715 → 0,136 (×5,2) | 0.0e+00 | sì | sì | 24 768 |
| 2 000 | 5,19 → 0,881 (×5,9) | 1,182 → 0,199 (×5,9) | 0.0e+00 | sì | sì | 24 768 |
| 4 000 | 18,61 → 2,669 (×7,0) | 3,150 → 0,315 (×10,0) | 0.0e+00 | sì | sì | 24 768 |
| 8 000 | 75,78 → 9,021 (×8,4) | 4,227 → 0,586 (×7,2) | 0.0e+00 | sì | sì | 24 768 |

Nessuna prova ha raggiunto i limiti dichiarati (30 min, 4 GB).
## Un’interrogazione in cui LF3 e 1-NN non sono d’accordo (N = 1000, maschera B)
Ora obiettivo 2010-03-14 12:00 (maschera B: LF3 vede solo i valori agli scostamenti −2, −1, +1, +2). Valore vero 1,78 kW; LF3 dice 2,48 kW, 1-NN dice 3,81 kW.

| finestra (scostamenti −4 … +2, kW; grassetto = visibile) | ruolo |
|---|---|
| 0,33 · 0,87 · **1,15** · **1,03** · 1,78 · **1,76** · **1,03** | interrogazione di test (finestra vera) |
| 0,54 · 0,83 · **0,91** · **1,05** · 3,81 · **1,86** · **0,65** | 1-NN: la finestra di addestramento più vicina; risponde il suo valore in t |
| 0,54 · 0,83 · **0,91** · **1,05** · 3,81 · **1,86** · **0,65** | testimone LF3, peso di attenzione 0,36 |
| 1,58 · 1,37 · **0,81** · **0,82** · 2,08 · **1,65** · **0,75** | testimone LF3, peso di attenzione 0,25 |
| 0,31 · 0,33 · **0,91** · **1,05** · 1,22 · **1,44** · **1,45** | testimone LF3, peso di attenzione 0,08 |

I tre testimoni più pesanti portano il 69,2 % dell’attenzione di LF3; la sua risposta è la media pesata dall’attenzione di tutte le finestre memorizzate in t, quindi un solo vicino insolito non può decidere da solo.
