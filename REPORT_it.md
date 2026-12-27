# Syn²Pre a confronto con solidi metodi di riferimento per le sequenze: qualità del completamento, attenzione ed efficienza su un portatile senza GPU

*Advanced Machine Learning — progetto del corso.*

## Sommario

Syn²Pre (Core 3 LF3) è una macchina di apprendimento sperimentale. Invece di un modello parametrico ottimizzato, memorizza una relazione finita di “testimoni” osservati, con conteggi e contrasti locali appresi, e la accoppia a una tabella sparsa di transizioni tra testimoni. Spieghiamo prima, a partire dal codice sorgente, come apprende e come inferisce. In termini standard è una memoria a nucleo online, a passata singola e a banda adattiva su finestre di ordine fisso, e la sua legge di inferenza è un’attenzione softmax sulle finestre memorizzate, anche se la distribuzione non la chiama mai così.

La confrontiamo poi con solidi metodi di riferimento per le sequenze, moderni e classici (n-grammi Kneser–Ney, LSTM, Transformer, echo state network, reservoir computing di nuova generazione e processi gaussiani) su quattro famiglie di sequenze e quattro compiti di completamento. La studiamo con e senza il suo meccanismo di attenzione (attenzione morbida, esatta, top-1 o nessuna, ciascuna con l’attenzione temporale B2 accesa o spenta) e misuriamo accuratezza, latenza, memoria e fattibilità su un portatile con sola CPU. Ogni modello riceve la stessa calibrazione ottimizzata sulla validazione, e le differenze sono verificate con intervalli di confidenza bootstrap a blocchi appaiati.

È l’attenzione che apprende: senza di essa Syn²Pre riproduce solo le frequenze dei simboli. L’attenzione morbida è il suo modo migliore finché i dati sono scarsi, mentre l’attenzione temporale B2 per lo più vi si sostituisce e abbassa l’accuratezza; mescolare B2 con B1 invece di lasciarla sostituire B1 elimina quel danno. Su una regola deterministica a stati finiti con pochi dati, Syn²Pre con attenzione morbida è il metodo più accurato (76 % contro 50–57 % dopo 100 token di una ricorrenza di parità sparsa), un vantaggio che resiste all’ottimizzazione degli iperparametri delle baseline neurali. Con B2 spenta generalizza anche il richiamo ritardato a combinazioni di simboli mai viste a ogni intervallo, ribaltando una conclusione precedente che valeva solo con B2 accesa. Sulle serie caotiche a valori reali è 10–1000× meno accurata del reservoir computing e dei processi gaussiani, e sul testo inglese resta 2–6 punti sotto Kneser–Ney a ogni dimensione. Contare oltre le lunghezze di addestramento resta fuori portata.

Quanto all’efficienza, gran parte del costo dell’implementazione di riferimento si rivela dovuta all’implementazione. Una reimplementazione che dà le stesse risposte (identiche bit per bit o entro 10⁻¹³) è 3–80× più veloce e addestra Syn²Pre sull’intero corpus di 391k caratteri in 2,1 ore su un solo core del portatile, contro circa 40 ore stimate. Senza la plasticità dei contrasti, che non ha effetto, l’addestramento esatto richiede meno di un secondo. La sua latenza è allora paragonabile a quella di una LSTM, e le bastano 15 MB di memoria contro i 290–590 MB dei modelli neurali.

Infine, seguendo il riscontro sul progetto, un esperimento mirato chiede cosa aggiunge il secondo lato di un buco. Sulla domanda elettrica oraria di un’abitazione, vedere due ore dopo l’obiettivo oltre a due ore prima abbassa l’errore di LF3 di circa un quarto o un terzo rispetto a due ore passate, e un unico stato congelato di LF3 risponde sia alle interrogazioni in avanti sia a quelle sui due lati. LF3 batte una ricerca del vicino più prossimo tra le stesse finestre di addestramento, ma l’ultimo valore o l’interpolazione lineare, i k vicini più prossimi e la regressione ridge sono più accurati.

# Sintesi

**La macchina.** Syn²Pre memorizza ogni osservazione distinta che vede (un “testimone”) con un conteggio. Risponde a una query, cioè a un’osservazione con parti mancanti, con una media dei testimoni memorizzati pesata da una softmax: un’attenzione sulla propria memoria. Una seconda tabella (B2) conta le transizioni tra testimoni consecutivi, un’attenzione temporale che dà a una sequenza live un passo di contesto in più. In termini standard è una **memoria a nucleo basata su conteggi, online e a passata singola, su finestre di ordine fisso**.

**Lo studio.** L’abbiamo confrontata con n-grammi Kneser–Ney, LSTM, Transformer, echo state network, NVAR e processi gaussiani su undici esperimenti. Abbiamo ripetuto ogni esperimento in otto varianti di attenzione e misurato latenza, memoria e fattibilità sul portatile assegnato: 8 core, 16 GB, nessuna GPU.
- Tutti i modelli hanno visto gli stessi dati, sono stati ottimizzati sugli stessi insiemi di validazione e hanno avuto le probabilità calibrate nello stesso modo.
- Le differenze sono verificate con intervalli di confidenza al 95 %; i numeri sono controllati automaticamente contro i file dei risultati.
- Syn²Pre è stata pilotata esattamente come lo pilota la sua console (verificato: differenza nulla su 960 previsioni). Il motore ottimizzato dà le stesse risposte dell’originale in ogni condizione.
- **La distribuzione di Syn²Pre non è mai stata modificata** (checksum verificati). Le ablazioni, il motore più veloce e la correzione di B2 sono codice nostro, tenuto fuori da essa (§2.11).

| # | domanda | Syn²Pre | miglior concorrente | esito |
|---|---|---|---|---|
| 1, 8 | regola deterministica a stati finiti (parità sparsa), 100–300 token | **76 % / 91 %** di accuratezza | Transformer ottimizzato 50 % / 71 %; Kneser–Ney 53 % / 82 % | **punto di forza netto**, robusto all’ottimizzazione |
| 1, 8 | automa a stati finiti rumoroso, 100–1000 token | 67–71 % | LSTM ottimizzato, circa 1 punto meglio da 300 token | alla pari |
| 2 | serie caotiche a valori reali (Mackey–Glass, Lorenz) | errore a un passo su Lorenz 0,005; previsione valida ≈ 2 tempi di Lyapunov | echo state network: 1,7·10⁻⁶; 8,8 tempi di Lyapunov | **debolezza** (10–1000× peggio) |
| 3 | inglese a livello di carattere | 67,1 % di accuratezza, 1,9 bit/carattere sull’intero corpus di 391k | Transformer, Kneser–Ney, LSTM: 70 %, 1,5 bit/carattere | 2,6–3,0 punti sotto |
| 4 | memoria a lungo raggio | richiamo ritardato: 100 % sulle combinazioni escluse con attenzione morbida e B2 spenta (0 % con B2 accesa); conteggio: 0 % oltre le lunghezze di addestramento | Transformer 100 % sul richiamo; LSTM 83 % sulle stringhe più lunghe | **richiamo: generalizza; conteggio: fallisce** |
| A | attenzione accesa/spenta (tutti gli esperimenti) | senza attenzione: solo frequenze dei simboli; attenzione morbida migliore con pochi dati; B2 accesa si sostituisce all’attenzione B1 | — | è la softmax sulla memoria che apprende |
| 5 | ablazione dei contrasti appresi ψ | nessun effetto misurabile | — | ψ si può togliere |
| 6 | riempire un buco in qualunque punto di una finestra | 82–86 %, senza riaddestramento | modelli mascherati / KN + regola di Bayes: 85–88 % | comodità, non un vantaggio |
| E | efficienza sulla CPU del portatile | stesse risposte 3–80× più veloce; intero corpus in 2,1 h; 0,03–0,8 ms per previsione; 15 MB | Kneser–Ney 0,09 ms, LSTM 0,4 ms / 290 MB, Transformer 3,9 ms / 590 MB | **fattibile e leggera** |
| 11 | cosa aggiunge il secondo lato (esperimento del riscontro): maschere A (passato), B (entrambi i lati), C (passato breve) sullo stesso obiettivo | bit: 100 % su B quando l’allineamento delle coppie non è ambiguo; elettricità: B abbassa l’errore di LF3 del 26–30 % con N = 1000; un unico stato congelato risponde a tutte le maschere; invariato quando la finestra è scelta in validazione | ultimo valore / interpolazione lineare, k-NN, ridge: 0,300 kW su B contro 0,346 di LF3 | **il secondo lato aiuta ogni metodo; LF3 batte l’1-NN, non le regole semplici** |
| F | correggere B2: mescolarlo con B1 invece di sostituire B1 (Esp. 10) | parità: da 15 a 26 punti sopra la B2 originale, di nuovo al livello di B2 spenta; Mackey–Glass rumoroso: errore dal 10 al 22 % più basso che con B2 spenta | — | **B2 si corregge con una riga** |

**Quando usare Syn²Pre.** Piccoli insiemi di dati simbolici, in particolare regole deterministiche e non lisce come la parità, dove poche centinaia di osservazioni vanno usate subito e ogni risposta deve essere tracciabile. Va usata con attenzione morbida e B2 spenta. Non richiede ciclo di addestramento né ottimizzazione, gira comodamente sulla CPU di un portatile, e una sola relazione appresa risponde a domande in qualunque direzione.

**Quando non usarla.**
- Segnali continui: reservoir computing e processi gaussiani sono più accurati di ordini di grandezza, e B2 peggiora le previsioni.
- Dati grandi e ad alta entropia come il testo: n-grammi, LSTM e Transformer restano più accurati, anche ora che Syn²Pre si può addestrare su questi dati.
- Qualunque dipendenza più lunga della finestra, o la generalizzazione a lunghezze mai viste.
- Applicazioni che richiedono probabilità calibrate così come escono: le uscite grezze vanno smussate esternamente.

# Introduzione

Il compito di questo progetto, concordato con il docente, è confrontare Syn²Pre (Core 3 LF3) con baseline dello stato dell’arte su sequenze di tipo diverso e su compiti di completamento che rappresentano problemi difficili di machine learning. Oltre alla qualità del completamento, chiede di valutare l’efficienza pratica di Syn²Pre e il suo potenziale di ottimizzazione con risorse limitate: un portatile senza GPU dedicata né altra accelerazione hardware, che dà un quadro realistico, vincolato dalla CPU, dei compromessi tra accuratezza, latenza e fattibilità. Chiede infine come sia implementato il meccanismo di attenzione di Syn²Pre e come si comporti la macchina con e senza di esso.

La macchina è distribuita come implementazione di riferimento in Python (cartella `Syn2Pre_Core3_LF3/`), con una console web, un “linguaggio di osservazione” e un ampio insieme di documenti storici. Gli autori la descrivono con una terminologia propria (OS bipolare, CoreISA, diade B1/B2, attualità, identificazione φ, differenziazione ψ). Un primo contributo di questo report è tradurre quel progetto in termini standard di machine learning (Parte 1), compresa la collocazione del suo meccanismo di attenzione (§1.7), il che rende chiaro il suo bias induttivo.

Lo studio sperimentale è **organizzato per tipo di sequenza**, non per dataset. Ci aspettiamo che il comportamento di Syn²Pre dipenda da tre proprietà della sequenza:
- valori **simbolici o continui**;
- memoria **breve o lunga** necessaria per prevedere l’elemento successivo;
- quantità **piccola o grande** di dati disponibili.

Abbiamo quindi scelto quattro problemi che vanno dalla combinazione più favorevole alla meno favorevole (Parte 3). Ogni problema include una scansione (dimensione dell’addestramento o lunghezza della dipendenza), così le figure mostrano *dove* vince ciascun metodo invece di un singolo numero. Altre analisi completano il quadro:
- un’**ablazione** dei due meccanismi adattivi della macchina, ψ e B2 (Esperimento 5);
- una prova della sua capacità di **completamento bidirezionale**, cioè di riempire un token mancante in qualunque punto di una finestra (Esperimento 6);
- **tempi puliti** dell’implementazione di riferimento (Esperimento 7);
- un controllo di robustezza contro **baseline neurali ottimizzate e deterministiche** (Esperimento 8);
- le baseline neurali sul testo riaddestrate **senza limite di tempo** (Esperimento 9);
- la ripetizione di ogni esperimento **con e senza attenzione** (Parte 4), e una **correzione di B2** messa alla prova (Esperimento 10, §4.6);
- uno **studio di efficienza** sulla CPU del portatile, con un motore ottimizzato che dà le stesse risposte (Parte 5);
- un esperimento mirato chiesto nel riscontro sul progetto: **cosa aggiunge il secondo lato di un buco**, su una sequenza di bit controllata e sulla domanda elettrica oraria reale, con acquisizione e uso cronometrati separatamente (Esperimento 11, §3.11).

La §2.12 precisa la portata del confronto: le baseline sono metodi di riferimento solidi a parità di budget, non riproduzioni di risultati pubblicati dello stato dell’arte.

| # | tipo di sequenza | problema | ci si aspetta che Syn²Pre… |
|---|---|---|---|
| 1 | simbolica, memoria finita, pochi dati | ricorrenza di parità sparsa; automa probabilistico casuale | **eccella** |
| 2 | a valori reali, caos deterministico liscio | Mackey–Glass (τ = 17), Lorenz-63 | sia **altalenante / debole** |
| 3 | simbolica, alta entropia, contesti sparsi | inglese a livello di carattere, fino a 391k caratteri | sia **competitiva solo con pochi dati** |
| 4 | memoria a lungo raggio / illimitata | richiamo ritardato (intervallo T ≤ 50); conteggio aⁿbⁿ con estrapolazione della lunghezza | **fallisca** |

# Parte 1 — Come funziona Syn²Pre

*Macchina studiata:* **Syn²Pre Core 3 LF3** (P. Caianiello, DISIM, Università dell’Aquila, versione del 15 dicembre 2026). L’analisi deriva dalla lettura del codice sorgente (`synpre/*.py`, circa 1000 righe, più il front end `observations.py`) e dall’esecuzione della suite di verifica degli autori (`verify_lf3.py`, che passa). Nessun file della distribuzione è stato modificato: `sha256sum -c CORE3_LF3_SHA256SUMS` passa ancora.

![Figura 1. Architettura di Syn²Pre come implementata nel codice di riferimento. L’apprendimento (in alto) aggiunge o rinforza una riga-testimone per ogni osservazione completa e conta le transizioni tra testimoni consecutivi; l’inferenza (in basso) pesa i testimoni memorizzati rispetto a un’osservazione parziale e ne restituisce la media pesata, eventualmente condizionata dall’attualità precedente tramite B2.](figures/architecture_it.png)

## 1.1 Architettura del software

| livello | file | ruolo |
|---|---|---|
| leggi costitutive | `synpre/plasticity.py` (21 righe) | φ (accumulo della massa) e ψ (aggiornamento del contrasto) |
| legge di campo | `synpre/field.py` | un’unica legge di risposta e normalizzazione (softmax con prior log-massa) e la sua “realizzazione” (media pesata) |
| nucleo B1/B2 | `synpre/coupled.py`, `synpre/unified.py` | campo di testimoni B1 con contrasti per coordinata; popolazione sparsa di transizioni B2 |
| core | `synpre/core.py`, `synpre/actuality.py` | `Instruction` (la relazione), `Core.observe` / `Core.maintain_actuality`, operazioni legacy (compose, quotient, reverse, …) |
| OS | `synpre/os.py` | istruzioni con nome, salvataggio/caricamento, curriculum, ricerca di programmi (`study`) |
| front end | `observations.py`, `console.py`, `lab.py`, `*.html` | linguaggio di osservazione tipizzato (`:relation`, `:sequence`, `:learn`, `:freeze`, `?`), console web e da terminale |

Una tipica sessione nella console:

```
:new
:sequence parity 1 s        # relazione: finestra di 1 simbolo -> simbolo successivo
:learn
0 1 1 0 1 1 0 1 1 0 1 1      # ogni finestra completa diventa / rinforza un testimone
:freeze                     # ferma l'acquisizione
:context                    # azzera lo stato temporale live
0 1
?                           # chiede il simbolo successivo (live)
```

## 1.2 Gli oggetti: relazioni-istruzione fatte di testimoni

Syn²Pre non ha un “modello” nel senso usuale, cioè pesi addestrati da un ottimizzatore. La sua unità di conoscenza è una **relazione finita** (`Instruction`) tra un bordo *sinistro* (minus) e un bordo *destro* (plus), memorizzata come tabella di **testimoni**:

| elemento | significato | dove nel codice |
|---|---|---|
| riga-testimone `Y_b = [minus_b, plus_b]` | un’osservazione completa, memorizzata così com’è | `Instruction.minus/plus` |
| massa `m_b` | quante volte quell’esatta osservazione è stata vista (φ: `m ← m+1`) | `plasticity.phi`, `observations.acquire` |
| contrasto `h_bj` | coefficiente appreso per testimone e per coordinata (log-precisione = −h/2) | `dyad_state['contrast1']` |
| popolazione B2 | conteggi sparsi delle transizioni *testimone u → testimone v* | `dyad_state['population']` |
| plasticità B2 | 2 coefficienti di contrasto per transizione B2 (solo per attualità distribuite) | `dyad_state['plastic2']` |

Le osservazioni tipizzate sono codificate così:
- una coordinata reale (`r`) diventa uno scalare;
- un simbolo (`s`) diventa un blocco one-hot il cui vocabolario cresce online.

Una relazione `:sequence NAME k` è semplicemente la relazione *finestra di k token → token successivo*. La macchina memorizza ogni (k+1)-gramma distinto come un testimone. Una relazione `:relation NAME r*4 s` è un classificatore da 4 reali a un simbolo, memorizzato allo stesso modo.

**L’apprendimento è memorizzazione più plasticità locale.** Ogni osservazione completa crea un nuovo testimone (B1 cresce di una riga) oppure, se esiste già una riga identica, ne incrementa la massa. Lo stesso evento esegue anche due regole di “plasticità”:

- **φ (identificazione):** `massa ← massa + 1`, per il testimone B1 e per la transizione B2 *attualità precedente → testimone corrente*.
- **ψ (differenziazione):** `h ← h + (target − previsto)/(1+m) · (1 − 1/(1+q))`.
    - `target − previsto` è l’errore tra l’indicatore del testimone vero e l’attivazione che la macchina avrebbe prodotto dalla sola metà *sinistra* (o *destra*).
    - `q` è il residuo quadratico normalizzato della coordinata.
    - È un aggiornamento modulato dal residuo e attenuato dalla massa, vicino alla learning vector quantisation (LVQ) e al metric learning discriminativo. Allarga il campo recettivo dei testimoni sotto-previsti e rende più netti i concorrenti sovra-previsti.
    - In pratica ψ non ha un effetto misurabile nei nostri esperimenti (ablazione, §3.6): nessuno in modalità rigida, dove sono ammesse solo corrispondenze esatte, e al più ±1,7 punti di accuratezza, senza direzione coerente, in modalità graduata.

Non ci sono discesa del gradiente, epoche, funzione di perdita globale né ricerca di iperparametri. L’apprendimento è **a passata singola, online e incrementale**.

## 1.3 Inferenza: un’unica legge di risposta e contrazione

Una query è un’osservazione parziale: qualunque sottoinsieme di coordinate può mancare (`?`), su entrambi i lati. Per ogni testimone `b` la macchina calcola una log-risposta solo sulle coordinate **osservate** (`coupled.psi`):

```
r_bj = (Y_bj − x_j) / σ_j                  σ_j = deviazione standard corrente della coordinata j
ρ    = min(dist. dal 2° miglior testimone, dist. migliore→vicino più prossimo) / n. coordinate variabili
ℓ_b  = Σ_j [ h_bj − ½ · exp(−h_bj/2) · r_bj² / ρ ]
a_b  = m_b · exp(ℓ_b) / Σ_c m_c · exp(ℓ_c)          (field.reflect)
ŷ    = Σ_b a_b · Y_b                                (field.realize)
```

Il campo B1 è quindi uno **stimatore a nucleo di Nadaraya–Watson con banda adattiva** (una memoria a vicini più prossimi “morbida”) con un prior sui conteggi.
- La banda `ρ` è fissata automaticamente dalla spaziatura locale dei testimoni: per questo gli autori lo definiscono “senza temperatura”.
- Le coordinate mancanti si leggono dalla media pesata `ŷ`; per i simboli, il blocco one-hot di `ŷ` è una distribuzione di probabilità sul vocabolario.
- Poiché la relazione è simmetrica, la stessa tabella può essere interrogata da sinistra a destra, da destra a sinistra o per qualunque valore interno mancante (imputazione).

Ci sono due modalità di inferenza:
- **Modalità rigida** (`hard`, predefinita per le relazioni simboliche): sono ammessi solo i testimoni che coincidono esattamente con le coordinate osservate. L’output è la distribuzione condizionata empirica `count(contesto, y) / count(contesto)`, cioè una **tabella di frequenze non smussata**. Un contesto mai visto restituisce `contradiction`, cioè nessuna risposta.
- **Modalità graduata** (`graded`, predefinita per i dati reali): ogni testimone partecipa con il proprio peso di nucleo.

## 1.4 La “diade” temporale: B1 + B2 e attualità live

Il `Core` ha solo due punti d’ingresso di transizione di stato, `observe(...)` e `maintain_actuality(...)`. Tra un evento e l’altro mantiene un’**attualità B1**: la distribuzione `a` sui testimoni che hanno realizzato l’ultimo evento osservato. Durante una sequenza live (`:freeze` seguito da query `?` semplici), i conteggi di transizione B2 combinano l’attualità precedente con l’evidenza corrente:

```
p(v | precedente, evidenza)  ∝  Σ_u a_prec(u) · m_uv / Σ_w m_uw  ·  evidenza(v)
```

Con finestre simboliche esatte questo è esattamente un **modello di Markov di ordine k+1 costruito da finestre di ordine k**: B2 aggiunge esattamente un passo di contesto in più, come notano gli autori in `CORE03_README.md`. Nei nostri esperimenti ciò significa che una relazione live con finestra k si comporta come una relazione indipendente con finestra k+1 (§3.1): B2 fa risparmiare un passo di finestra, ma non aggiunge accuratezza oltre a questo. La suite di verifica degli autori lo mostra su una sequenza rumorosa `x_t = x_{t−1} ⊕ x_{t−2}`: una relazione di ordine 1 ottiene il 44–56 % in modalità indipendente e il 91–94 % in modalità live. Lo abbiamo riprodotto (43,8 % → 92,0 %) con il nostro wrapper (§2.8). Le interrogazioni indipendenti (`execute`, `:test`) non usano mai B2 e non cambiano lo stato.

## 1.5 Complessità (misurata)

- B1 memorizza ogni finestra **distinta**. Sui dati reali ogni finestra è distinta, quindi la memoria è l’intero insieme di addestramento.
- Ogni acquisizione ricostruisce l’istruzione (`np.vstack`), ridimensiona la matrice dei contrasti e ricalcola la risposta su tutti i testimoni, quindi **l’addestramento costa O(N²·d)**. Misurato su una macchina inattiva con un solo thread (§3.8): 2 000 finestre reali richiedono 5 s e 16 000 caratteri di testo 6 minuti, con un esponente stimato di 1,7–1,9. Oltre circa 10⁴ testimoni distinti diventa impraticabile.
- Una query costa O(N·d) più una passata Python sul dizionario B2: 1–70 ms nelle nostre misure, contro 0,03–0,1 ms per le baseline.
- Gran parte di questo costo è dovuta all’implementazione: un motore che dà le stesse risposte è 3–80× più veloce (§5.1).

## 1.6 Cosa Syn²Pre può e non può fare (dal progetto)

**Può**

- Apprendere online, in una sola passata, da pochissimi esempi. Ogni osservazione è utilizzabile subito (memorizzazione one-shot).
- Rappresentare *qualunque* mappa finita deterministica o stocastica in modo esatto, comprese quelle non lisce come XOR o la parità, se interrogata in modalità rigida. A differenza dei modelli addestrati col gradiente non ha un bias verso funzioni lisce o di basso grado.
- Rispondere a query di completamento arbitrarie (in avanti, all’indietro, imputazione) con la stessa tabella, mescolando coordinate reali e simboliche. Funziona senza alcun riaddestramento, anche se i modelli dedicati addestrati per la query sono più accurati (§3.7).
- Ottenere gratuitamente un passo di contesto temporale in più dall’attualità live B2.
- Restare del tutto trasparente: ogni risposta può essere ricondotta ai testimoni e alle transizioni che l’hanno prodotta (`:inspect`, campi `trace`).

**Non può / limiti**

- **Nessuna generalizzazione oltre i testimoni memorizzati**, salvo l’interpolazione a nucleo. La modalità rigida non dice nulla sui contesti mai visti. La modalità graduata usa una similarità di Hamming/euclidea che non sa quali coordinate contino (nessun apprendimento di feature, nessuna composizionalità).
- **Finestra fissa, scelta dall’educatore.** Le dipendenze più lunghe di `order + 1` sono invisibili, e allargare la finestra fa crescere esponenzialmente il numero di contesti distinti.
- **Nessuno smussamento o calibrazione** in modalità rigida. Le probabilità sono frequenze relative grezze, quindi una sola osservazione sfortunata può dare probabilità 0 al valore vero (log-loss infinita). Uno smussamento esterno a un parametro risolve gran parte del problema (§3.1).
- **Nessuna estrapolazione** sui dati reali: le previsioni sono combinazioni convesse dei target memorizzati.
- **Addestramento quadratico e costo di query lineare** nell’implementazione di riferimento (la Parte 5 mostra quanto di questo costo si possa eliminare).
- Il percorso live B2 presuppone **ricorrenze esatte**. Sui dati continui l’attualità collassa su un solo testimone e blocca la previsione sulla traiettoria di addestramento (§3.4).
- Non reimmette mai le proprie previsioni (la console dichiara “Predictions never feed themselves back”), quindi la previsione a più passi va fatta fuori dalla macchina.

## 1.7 Dov’è l’attenzione

La distribuzione non usa mai la parola “attenzione”: non compare nel codice, nella documentazione né nel manuale. La sua legge di inferenza, però, è attenzione a tutti gli effetti tranne che nel nome. Messe a confronto:

```
Attenzione del Transformer:  a_b = softmax_b( q·k_b / √d ),                 uscita = Σ_b a_b v_b
B1 di Syn²Pre:               a_b = softmax_b( log m_b + Σ_{j osservate} [ h_bj − ½ e^(−h_bj/2) (Y_bj − x_j)² / (σ_j² ρ) ] ),
                                                                            uscita = Σ_b a_b Y_b
```

| concetto di attenzione | in Syn²Pre | codice |
|---|---|---|
| query | l’osservazione parziale x: le sue coordinate osservate | `observe(...)`, `coupled.execute` |
| chiavi | i testimoni memorizzati, ristretti alle coordinate osservate | `I.Y[:, mask]` |
| valori | le righe-testimone intere, da cui si leggono le coordinate mancanti | `field.realize` |
| punteggio | distanza quadratica scalata cambiata di segno (non un prodotto scalare), più il prior log-conteggio | `coupled.psi` |
| temperatura | fissata automaticamente dalla spaziatura locale dei testimoni ρ (raggio di distinzione) | `distinction_radius` |
| nitidezza appresa per dimensione | i contrasti h_bj (plasticità ψ) | `contrast1` |
| attenzione mascherata / rigida | la modalità rigida ammette solo corrispondenze esatte | `hard=True` |
| attenzione argmax (top-1) | il `readout=map` della console legge il solo testimone più attenzionato | `map_plus` |
| attenzione ricorrente / temporale | B2: l’attualità precedente, pesata dai conteggi di transizione, distribuisce l’attenzione sul testimone successivo | `reflect2` |

Due differenze rispetto all’attenzione del Transformer contano per i risultati. Primo, le chiavi sono **gli esempi di addestramento stessi**, non proiezioni apprese: Syn²Pre presta attenzione alla propria memoria, come un regressore a nucleo o un modello a vicini più prossimi, e non esiste uno spazio query/chiave appreso. Secondo, il punteggio è una **distanza sulle coordinate grezze**, quindi per i simboli conta le posizioni discordanti: ogni posizione pesa allo stesso modo finché i contrasti ψ non lo cambiano (il §3.6 ha mostrato che lo fanno a malapena).

Definiamo quindi cinque condizioni di attenzione, usate in tutta la Parte 4:

| condizione | cosa fa Syn²Pre | equivalente nella console |
|---|---|---|
| **morbida** | softmax graduata su tutti i testimoni | `hard=false` |
| **esatta** | softmax ristretta ai testimoni che coincidono su ogni coordinata osservata | `hard=true` (predefinita per i simboli) |
| **top-1** | attenzione morbida, letta sul solo testimone più attenzionato | `hard=false readout=map` |
| **nessuna** | nessuna query: ogni coordinata di ingresso è mascherata, i pesi sono i conteggi dei testimoni (un prior) | una query di soli `?` |
| **B2 accesa / spenta** | attenzione temporale sulle transizioni accesa (modalità live) o spenta (interrogazioni indipendenti) | `:freeze` + `?` contro finestre esplicite |

# Parte 2 — Metodologia

## 2.1 Come viene pilotato Syn²Pre

Tutti gli esperimenti usano `experiments/syn2pre_wrapper.py`. Importa il pacchetto non modificato e lo pilota esattamente come fa la console:
- **educazione** (`:learn`): chiama `observations.acquire` su ogni finestra completa, in ordine temporale, in una sola passata; ogni episodio inizia con un contesto nuovo (`:context`);
- **valutazione** (`:freeze` + `?`): interroga l’elemento successivo con l’attualità live senza registrarlo, poi osserva la finestra vera come evento live, esattamente come fa `observations.observe` nella politica freeze.

Riportiamo fino a quattro varianti:
- **live** (diade B1 + B2) contro **indipendente** (solo B1, cioè la semantica di `:test`);
- inferenza **rigida** contro **graduata**.

**Ogni variante sceglie il proprio ordine di finestra sull’insieme di validazione.** Ciò conta: la modalità live ottiene un passo di contesto in più da B2, quindi spesso le serve una finestra più corta di un passo rispetto alla modalità indipendente (§3.1). Una query che restituisce `contradiction` (contesto mai visto in modalità rigida) viene valutata come la distribuzione di base del passo di calibrazione descritto sotto (uniforme, o l’unigramma di addestramento per il testo).

## 2.2 Baseline

| famiglia | modello | configurazione e addestramento |
|---|---|---|
| simbolica classica | n-gramma **Kneser–Ney** interpolato (sconto 0,75) | ordine scelto sulla log-loss di validazione (1–11 nell’Esp. 1; 1–8 nell’Esp. 3) |
| ricorrente | modello **LSTM** del token successivo | Esp. 1: 2×64 (67k parametri); Esp. 3: 2×256 (1,08M); Esp. 4: 2×128 (267k) |
| attenzione | **Transformer** causale (pre-LN, GELU, posizioni apprese) | Esp. 1: 2 strati, d=64 (105k); Esp. 3: 4 strati, d=128, 4 teste, contesto 128 (822k); Esp. 4: 2 strati, d=128 (408k) |
| reservoir | **Echo state network** (con leak, readout ridge) | 500–600 unità; raggio spettrale, leak e ridge scelti in validazione (18 combinazioni) |
| reservoir | **NVAR / reservoir computing di nuova generazione** (Gauthier et al. 2021) | monomi lineari + quadratici di 2 ritardi (Lorenz) o dei 4 ritardi classici (grado polinomiale 2–4, MG); ridge scelto in validazione |
| nucleo | regressione con **processo gaussiano** | ARD-RBF + rumore bianco, massima verosimiglianza di tipo II |
| ricorrente | **regressore LSTM** | 2×64, finestra di 4 (MG) o 8 (Lorenz) ingressi, predice l’incremento |

Tutti i modelli neurali usano AdamW (weight decay 0,01), clipping del gradiente a 1,0 e ritagli casuali (o episodi interi) per batch. La loss di validazione è valutata ogni 50–100 passi, con early stopping (pazienza di 10–15 valutazioni, almeno 500–1500 passi, al più 6000–8000 passi, budget di 10–25 min). Si ripristina il checkpoint migliore. Nell’Esperimento 4 i modelli neurali ricevono la loss **solo sulle posizioni valutate**, un vantaggio di cui Syn²Pre non può usufruire.

## 2.3 Passo di calibrazione (applicato a ogni modello)

Le probabilità grezze di Syn²Pre in modalità rigida sono frequenze relative: un contesto visto una volta viene previsto con certezza e un contesto mai visto non riceve risposta. Una log-loss calcolata su tali uscite misura soprattutto la soglia arbitraria usata per evitare log 0. Applichiamo quindi la stessa calibrazione a un parametro a **ogni** modello simbolico:

```
P_λ(y | contesto) = (1 − λ) · P(y | contesto) + λ · q(y)
```

- `q` è la distribuzione uniforme (Esperimento 1) o l’unigramma di addestramento con add-one (Esperimento 3; smussamento di Jelinek–Mercer).
- `λ ∈ {10⁻⁴, …, 0,9}` è scelto sulla log-loss di **validazione**, separatamente per ogni modello ed esecuzione.

Ciò non cambia l’accuratezza. I valori calibrati e non calibrati (λ = 10⁻⁴) sono riportati nell’Appendice B.

## 2.4 Metriche

- **Simboliche:** accuratezza top-1 (i massimi a pari merito si dividono il credito; nessuna risposta vale 1/V); log-loss calibrata in nat/token o bit/carattere; errore di calibrazione atteso (ECE, 15 intervalli); **copertura**, la frazione di query a cui Syn²Pre risponde.
- **Reali:** NRMSE = RMSE / dev. std.(target). Per le corse libere di Lorenz, il **tempo di previsione valido (VPT)**: il tempo finché l’errore normalizzato per coordinata supera 0,4, in tempi di Lyapunov (λ_max = 0,906).
- **Compiti a episodi:** frazione di episodi in cui *tutti* i token valutati sono corretti.

## 2.5 Analisi statistica

- **Esperimenti su sequenze (Esp. 1 e 3).** Le posizioni consecutive sono correlate, quindi usiamo un **bootstrap a blocchi mobili** sulle posizioni di test (blocchi di 50, 300–2000 ricampionamenti), aggregato sui 3 semi nell’Esp. 1. I confronti tra Syn²Pre e una baseline sono **appaiati**: la differenza per posizione è ricampionata sulle stesse posizioni. Una differenza è detta significativa quando il suo intervallo al 95 % esclude lo 0.
- **Esp. 2.** Media e intervallo t al 95 % sui 3 semi (media geometrica per gli errori).
- **Esp. 4.** Intervalli di Wilson al 95 % sui conteggi di episodi.

## 2.6 Suddivisione dei dati e semi

Ogni metodo vede esattamente gli stessi flussi di addestramento, validazione e test. Tutti i modelli sono valutati sulle stesse posizioni: dalla posizione 9 nell’Esp. 1 (la finestra Syn²Pre più grande) e dalla posizione 8 nell’Esp. 3. Gli Esperimenti 1, 2 e 4 usano 3 semi (dati e inizializzazioni diversi); l’Esperimento 3 usa una suddivisione fissa del corpus. Syn²Pre è deterministico. (Nella Parte 3 i risultati di richiamo di Syn²Pre usavano il solo seme 0; la ripetizione della Parte 4 usa tutti e 3 i semi.)

## 2.7 Risorse di calcolo

Tutto è stato eseguito su un solo portatile (HP Pavilion 15): AMD Ryzen 7 5825U (Zen 3, 8 core / 16 thread, fino a 4,5 GHz, AVX2, 16 MB di L3), 16 GB di RAM, nessuna GPU né altro acceleratore (la grafica Radeon integrata non è stata usata), Linux Mint 22.3. Software: Python 3.12, NumPy 2.5, PyTorch 2.14 (CPU), scikit-learn 1.9. Questo limita i modelli neurali a circa 1M di parametri. Per sfruttare a pieno la macchina senza falsare le misure:
- i job indipendenti girano in processi paralleli, al più uno per thread hardware (15 worker, uno lasciato al sistema), ciascuno con BLAS e PyTorch limitati a un thread per evitare la sovrasottoscrizione;
- latenza e memoria sono misurate un metodo alla volta, in un processo nuovo, su una macchina altrimenti inattiva e alimentata dalla rete (§5.3).

I tempi citati nei §3.1–3.5 sono stati misurati mentre molti job condividevano la CPU; i tempi puliti a un thread sono nel §3.8 (implementazione di riferimento) e nella Parte 5 (motore ottimizzato). Il primo giro di esperimenti ha richiesto circa 6 ore di tempo reale, le revisioni altre 4 e l’ablazione dell’attenzione con il motore ottimizzato 2,1 ore.

## 2.8 Controlli di validità eseguiti

1. **Riproduzione del risultato degli autori.** Il nostro wrapper riproduce il risultato live contro indipendente della suite di verifica sulla ricorrenza XOR rumorosa: 43,8 % → 92,0 %, identico a `lf3_evidence/actuality_verification.json`.
2. **Integrità della distribuzione.** `sha256sum -c CORE3_LF3_SHA256SUMS` passa. L’unico file toccato è `lf3_evidence/actuality_verification.json`, che lo stesso `verify_lf3.py` degli autori riscrive in modo deterministico.
3. **Correttezza dell’addestramento neurale.** Una prima versione si fermava dopo circa 16 passi di gradiente sui dati piccoli. È stata sostituita, prima di registrare qualsiasi risultato, da un arresto anticipato basato sui passi con un numero minimo di passi.
4. **Equivalenza con la console reale.** `experiments/verify_wrapper.py` esegue sessioni identiche attraverso il controller della console della macchina (`Controller(Syn2Lab(...)).control(line)`, l’oggetto dietro la console web e gli script batch degli autori) e attraverso il nostro wrapper.
    - Casi: `:sequence` simbolica in modalità rigida e graduata, live (`:freeze` + `?` semplice) e indipendente (sonde esplicite `x1 … xk ?`); una `:sequence` a valori reali, live e indipendente; e l’API a finestre usata per le relazioni con ritardi e 3-D, confrontata con l’API a sequenza.
    - Su tutte le 960 previsioni confrontate (768 delle quali con la console stessa) la differenza assoluta massima è **0,0**: ogni numero di Syn²Pre in questo report è esattamente ciò che risponderebbe la console.
5. **Determinismo.** Syn²Pre è deterministico. La ripetizione delle baseline sul testo ha riprodotto esattamente ogni numero della v1. Le baseline neurali ottimizzate dell’Esperimento 8 girano in modalità deterministica (un thread, kernel deterministici, nessun budget di tempo); due esecuzioni indipendenti dello stesso job hanno dato previsioni **identiche bit per bit**.
6. **Il risultato negativo della modalità live sui dati continui** (§3.4) è stato verificato su una sinusoide quasi periodica pulita, per escludere un errore del wrapper: l’NRMSE sale da 0,027 (indipendente) a 0,075 (live), con l’attualità che collassa su un solo testimone di peso ≈ 1.
7. **Equivalenza del motore ottimizzato.** `experiments/verify_fastsyn.py` confronta il motore ottimizzato del §5.1 con il codice originale in ogni condizione di attenzione, live e indipendente, su casi simbolici, testuali, a valori reali e di riempimento: stessa copertura e stessa previsione top-1 ovunque, uscite identiche bit per bit sui dati reali e per le risposte a corrispondenza esatta e top-1, e differenze di al più 10⁻¹³ negli altri casi. Il sorprendente risultato sul richiamo del §4.4 è stato confermato direttamente con il codice originale.
8. **Revisioni di equità.** Una prima versione di questo studio aveva tre debolezze metodologiche, tutte corrette qui (dettagli nell’Appendice C):
    - una soglia di probabilità arbitraria nella log-loss;
    - un unico ordine di finestra condiviso da tutte le varianti di Syn²Pre;
    - target assoluti anziché incrementali per Syn²Pre sui flussi, con una selezione degli iperparametri non uniforme.

## 2.9 Riepilogo dell’equità

| esperimento | ottimizzato sulla validazione | vantaggi dati alle baseline | vantaggi dati a Syn²Pre | asimmetria residua |
|---|---|---|---|---|
| 1 stati finiti | Syn²Pre: ordine della finestra per variante; KN: ordine; reti: arresto anticipato (Esp. 8: anche 8 configurazioni ciascuna); tutti: λ | molte epoche con arresto anticipato; nell’Esp. 8 una ricerca degli iperparametri | il suo ordine di finestra è ottimizzato per variante | modelli neurali piccoli (≤ 105k parametri nell’Esp. 1, fino a 400k nell’Esp. 8) |
| 2 caos | Syn²Pre: ordine, target Δ; ESN: 18 configurazioni; NVAR: ridge; stessa regola per tutti | la ESN vede la serie di Mackey–Glass a piena risoluzione | parametrizzazione Δ provata solo per Syn²Pre | GP e LSTM usano una sola configurazione fissa |
| 3 testo | Syn²Pre: ordine; KN: ordine; reti: arresto anticipato; tutti: λ | baseline addestrate anche a 128k e 391k | — | reti limitate a 25 min di CPU; nella Parte 3 Syn²Pre limitata a 32k dal costo dell’implementazione di riferimento (la Parte 4 arriva a 391k con il motore ottimizzato) |
| 4 lungo raggio | reti: arresto anticipato | loss solo sulle posizioni valutate | finestre fino alla dimensione oracolo che copre l’intervallo | episodi di Syn²Pre riempiti con simboli di inizio (scelta dell’adattatore) |
| 6 riempimento | Syn²Pre: nessuno (larghezze fisse, entrambe riportate); KN: ordine; reti: arresto anticipato; tutti: λ | modelli mascherati addestrati appositamente per il riempimento | due larghezze di finestra riportate | KN usa il modello in avanti più la regola di Bayes |
| 7 tempi | — | — | — | un thread di CPU per ogni metodo |

## 2.10 Condizioni di attenzione e motore ottimizzato

La Parte 4 ripete ogni esperimento nelle otto varianti di attenzione del §1.7: attenzione morbida, a corrispondenza esatta, top-1 o nessuna, ciascuna con B2 accesa o spenta (la corrispondenza esatta è omessa sui dati reali, dove una finestra mai vista non corrisponde mai esattamente). Ogni variante sceglie il proprio ordine di finestra sulla validazione; dati, suddivisioni, semi e posizioni valutate sono quelli della Parte 3, e si riusano le previsioni salvate delle baseline. Queste esecuzioni usano il motore ottimizzato (§5.1), che dà le stesse risposte dell’originale, così che tutti i 144 job, compreso il corpus completo di 391k caratteri, stiano in 2,1 ore.

## 2.11 Cosa è stato modificato in Syn²Pre e cosa no

**La distribuzione di Syn²Pre non è mai stata modificata.** Nessun file di `Syn2Pre_Core3_LF3/` è stato cambiato in nessun momento: `sha256sum -c CORE3_LF3_SHA256SUMS` passa dopo tutte le esecuzioni, e la cartella è invariata dal primo commit del repository di questo progetto. (Il `verify_lf3.py` degli autori rigenera `lf3_evidence/actuality_verification.json` con lo stesso contenuto.) Tutto il resto è codice nostro, tenuto fuori dalla distribuzione:

| cosa abbiamo fatto | dove | come tocca Syn²Pre |
|---|---|---|
| Pilotare la macchina | `experiments/syn2pre_wrapper.py` | importa il pacchetto non modificato e lo chiama esattamente come fa la sua console (risposte identiche, §2.8) |
| Spegnere ψ o B2 (Esperimento 5) | `experiments/exp5_ablation.py` | sostituisce tre funzioni **solo in memoria**, dentro il processo di quell’esperimento; nessun file cambia |
| Farla girare più veloce (Parti 4–5) | `experiments/fastsyn.py` | una **reimplementazione separata** degli stessi calcoli, verificata: dà le stesse risposte dell’originale (§2.8, §5.1) |
| Addestrare senza ψ (§5.2) | opzione di `fastsyn.py` | salta l’aggiornamento di ψ nel nostro motore; le risposte esatte restano identiche |
| Mescolare B2 invece di sostituire (Esperimento 10, §4.6) | una riga in `fastsyn.py` | una **modifica proposta al metodo**, provata solo nel nostro motore; con l’opzione non impostata il motore riproduce il riferimento |

Quindi ogni risultato indicato come implementazione di riferimento o originale viene dal codice degli autori così come è distribuito. Ogni risultato del motore ottimizzato è verificato equivalente a esso, oppure è presentato esplicitamente come una modifica (addestramento senza ψ, B2 mescolata).

## 2.12 Portata dell’affermazione

Il riscontro sul progetto ha osservato che dichiarare un confronto con lo stato dell’arte richiede, per ogni compito, un metodo pubblicato riprodotto con le sue impostazioni pubblicate. Questo studio non fa questa affermazione in senso stretto. Le sue baseline sono **metodi di riferimento solidi e standard** delle famiglie principali, cioè quelli che chi lavora sul campo proverebbe per primi su ciascun tipo di sequenza:

- l’n-gramma Kneser–Ney interpolato;
- reti LSTM e Transformer;
- echo state network;
- NVAR, il reservoir computing di nuova generazione di Gauthier et al. (2021), con la struttura di ritardi pubblicata;
- processi gaussiani.

Li abbiamo implementati tutti noi, ottimizzati in validazione con lo stesso budget di CPU e calibrati nello stesso modo (§2.2–2.3). Non sono riproduzioni dei risultati di un articolo specifico sugli stessi dati. Dove questo rapporto dice “stato dell’arte”, intende queste famiglie e questo protocollo. Ciò che i dati sostengono è un confronto più ristretto, con metodi di riferimento a parità di budget. L’Esperimento 11 (§3.11) segue esattamente il disegno più ristretto proposto nel riscontro.

# Parte 3 — Risultati

## 3.1 Esperimento 1 — sorgenti simboliche a memoria finita (il terreno di Syn²Pre)

**Compito.** Due sorgenti di cui si conosce il predittore ottimo di Bayes:
- **parità sparsa:** `x_t = x_{t−1} ⊕ x_{t−4} ⊕ x_{t−7}`, con ogni bit invertito con probabilità 0,05 (accuratezza di Bayes 94,5 %). È un problema difficile per chi apprende col gradiente, perché la parità non ha correlazioni di basso ordine da seguire (Barak et al. 2022);
- **automa finito probabilistico casuale (PFA):** 10 stati nascosti, 4 simboli, 2 transizioni uscenti per stato. Il predittore ottimo è il filtro in avanti sull’automa vero (accuratezza di Bayes 73,8 %).

**Protocollo.** Lunghezza di addestramento N ∈ {100, 300, 1000, 3000, 10000} token; un flusso fisso di validazione (1000 token) per la scelta dell’ordine, la calibrazione e l’early stopping; 3000 token di test; 3 semi.

![Esperimento 1. Accuratezza (a sinistra) e log-loss calibrata (a destra) al variare della dimensione di addestramento, per la ricorrenza di parità sparsa (in alto) e l’automa casuale (in basso). Bande: intervalli di confidenza al 95 % con bootstrap a blocchi, aggregati su 3 semi; linea grigia tratteggiata: predittore ottimo di Bayes.](figures/exp1_finite_state_it.png)

| parità: accuratezza / log-loss calibrata | N=100 | 300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|---|
| **Syn²Pre graduata, indipendente** | **0,764** / **0,49** | **0,910** / **0,29** | **0,938** / **0,27** | **0,945** / 0,23 | **0,945** / 0,22 |
| Syn²Pre rigida, live | 0,690 / 0,51 | 0,877 / 0,31 | 0,912 / 0,31 | 0,940 / 0,25 | **0,945** / 0,22 |
| Syn²Pre rigida, indipendente | 0,689 / 0,51 | 0,878 / 0,31 | 0,921 / 0,27 | 0,943 / 0,23 | **0,945** / 0,22 |
| Syn²Pre graduata, live | 0,556 / 0,69 | 0,644 / 0,66 | 0,774 / 0,55 | 0,900 / 0,34 | 0,940 / 0,23 |
| Kneser–Ney | 0,528 / 0,68 | 0,823 / 0,41 | 0,908 / 0,29 | 0,941 / 0,23 | **0,945** / 0,22 |
| LSTM | 0,567 / 0,69 | 0,613 / 0,66 | 0,812 / 0,47 | 0,897 / 0,31 | 0,936 / 0,24 |
| Transformer | 0,499 / 0,69 | 0,590 / 0,65 | 0,876 / 0,35 | 0,870 / 0,35 | 0,856 / 0,37 |
| Ottimo di Bayes | 0,945 / 0,21 | 0,945 / 0,21 | 0,945 / 0,21 | 0,945 / 0,21 | 0,945 / 0,21 |

Le semi-ampiezze degli intervalli al 95 % sono 0,005–0,023 (Appendice B).

**Analisi.**

- **Efficienza campionaria.** Con **100 token di addestramento** Syn²Pre prevede correttamente il 69–76 % dei bit. Tutti gli altri modelli sono al caso: Kneser–Ney 53 %, LSTM 57 %, Transformer 50 %.
    - A 300 token Syn²Pre arriva all’88–91 %, contro l’82 % di Kneser–Ney e circa il 60 % dei modelli neurali.
    - Le differenze appaiate rispetto a ogni baseline sono significative fino a N = 300 (da +5 a +29 punti di accuratezza); rispetto ai modelli neurali restano significative a ogni N.
    - Syn²Pre apprende in una passata in meno di un secondo; le reti richiedono minuti di addestramento con early stopping, e il Transformer non raggiunge mai l’ottimo entro il budget.
- **Calibrate, le probabilità di Syn²Pre sono anche le migliori a N piccolo sulla parità.** La sua log-loss è 0,49–0,51 nat a N = 100 contro 0,68–0,69 di tutte le baseline, e 0,29–0,31 contro 0,41 di Kneser–Ney a N = 300.
    - Non calibrata era 0,62–0,75 nat, peggio di Kneser–Ney, perché i contesti visti una sola volta sono previsti con certezza. Un solo parametro scelto in validazione (λ = 0,1–0,2 a N piccolo, → 0 al crescere dei dati) elimina il problema.
    - Da N = 1000 in poi Kneser–Ney e Syn²Pre differiscono al più di 0,02 nat; il piccolo vantaggio di Kneser–Ney è statisticamente significativo.
- **L’inferenza graduata indipendente è la variante migliore.** Su una finestra di 7 bit mai vista, le finestre memorizzate più vicine in distanza di Hamming differiscono per lo più in una delle quattro posizioni *irrilevanti*, quindi portano la risposta giusta più spesso che no. È un utile bias induttivo che la pura ricerca esatta (modalità rigida, Kneser–Ney) non ha. La variante graduata *live*, al contrario, è la peggiore: la diade sostituisce l’evidenza graduata con i successori di un’attualità collassata (il meccanismo del §3.4).
- **Cosa apporta davvero la diade B2.** La modalità rigida live sceglie una finestra di 6 mentre quella indipendente sceglie 7, e con queste scelte le due sono statisticamente pari. B2 fornisce esattamente un passo di contesto, quindi basta una finestra più corta, ma non aggiunge accuratezza oltre a quella di una finestra più lunga di un passo.

**Automa casuale.** Tutti i metodi convergono entro 1–2 punti dall’ottimo.
- A N ≤ 300 Syn²Pre è accurata quanto la migliore baseline non ottimizzata (67–70 %) e significativamente migliore del Transformer (+18 punti a N = 100). Un LSTM *ottimizzato* lo supera di circa un punto da N = 300 (§3.9).
- Da N = 1000 in poi tutti i metodi, tranne il Transformer a N piccolo, sono entro un punto l’uno dall’altro.
- In log-loss calibrata Syn²Pre è leggermente peggiore di Kneser–Ney a ogni N (da +0,002 a +0,04 nat, significativo fino a N = 3000) e peggiore della LSTM da N = 300 (da +0,02 a +0,05 nat); a N = 100 è migliore della LSTM (−0,03). Su una sorgente realmente stocastica, una semplice tabella di frequenze con un unico parametro di smussamento globale è meno raffinata dello sconto e del back-off di Kneser–Ney.

<div class="verdict">

**Verdetto.** Su sequenze simboliche a memoria breve con pochi dati, Syn²Pre è il modello più accurato che abbiamo provato, con margini significativi fino a qualche centinaio di token sulla regola deterministica di parità, un risultato che resiste all’ottimizzazione delle baseline neurali (§3.9). Sull’automa stocastico i margini sono piccoli e una LSTM ottimizzata è leggermente migliore da N = 300. Con le probabilità smussate da un solo parametro scelto in validazione, è anche il meglio calibrato a N piccolo sulla parità. Con più dati converge allo stimatore n-gramma classico, di cui è essenzialmente un’istanza.

</div>

## 3.2 Esperimento 2 — dinamiche caotiche (valori reali, lisce)

**Compiti.**
- **Mackey–Glass** (τ = 17), il benchmark classico di Jang (1993): `[x(t−18), x(t−12), x(t−6), x(t)] → x(t+6)`. Pulito e con rumore di osservazione pari al 5 % della deviazione standard del segnale; gli errori sono sempre misurati rispetto al target pulito.
- **Lorenz-63** (σ = 10, ρ = 28, β = 8/3, Δt = 0,025): previsione a un passo dello stato 3-D e corse libere autonome di 400 passi da 20 punti di partenza del segmento di test.

**Protocollo.** N ∈ {250, 500, 1000, 2000, 4000} campioni di addestramento; 3 semi.
- Syn²Pre usa l’inferenza graduata (la modalità rigida non trova mai corrispondenza per una finestra reale mai vista). È eseguito in due parametrizzazioni della stessa relazione:
    - **assoluta** (finestra → valore successivo);
    - **Syn²Pre-Δ** (finestra → incremento), il target usato da GP, NVAR e LSTM.
- Gli iperparametri (ordine della finestra di Syn²Pre 1–2, ESN, NVAR) sono scelti sull’errore a un passo in validazione per la metrica a un passo, e sul VPT in corsa libera in validazione per la metrica in corsa libera.
- Le corse libere sono fatte fuori dalla macchina, reimmettendo le sue previsioni come nuove query indipendenti.

![Esperimento 2. NRMSE a un passo (scala logaritmica) su Mackey–Glass senza e con rumore e su Lorenz-63, e tempo di previsione valido in corsa libera su Lorenz-63. Media e intervallo t al 95 % su 3 semi. Syn²Pre-Δ: la stessa macchina con l’incremento come target.](figures/exp2_chaos_it.png)

| N = 4000 | NRMSE MG pulito | NRMSE MG rumore 5 % | NRMSE Lorenz | VPT Lorenz (tempi di Lyapunov) |
|---|---|---|---|---|
| Syn²Pre indipendente | 0,0193 | 0,0680 | 0,0149 | 2,2 ± 1,0 |
| Syn²Pre-Δ indipendente | 0,0177 | 0,0729 | 0,0050 | 2,0 ± 0,8 |
| Syn²Pre live | 0,245 | 0,190 | 0,328 | – |
| Processo gaussiano | 0,0020 | 0,0562 | 9,8e-06 | 6,5 ± 0,9 |
| Echo state network | **1,5e-04** | **0,0235** | **1,7e-06** | **8,8 ± 0,2** |
| NVAR | 0,0224 | 0,0664 | 7,6e-05 | 5,5 ± 0,6 |
| LSTM | 0,0101 | 0,0607 | 0,0039 | 1,5 ± 0,6 |
| Persistenza | 0,82 | 0,82 | 0,116 | 0 |

**Analisi.**

- **Impara la dinamica, ma debolmente.** L’errore di Syn²Pre scende con continuità al crescere di N ed è 40 volte migliore della persistenza su Mackey–Glass (8 volte su Lorenz). Sui dati puliti, però, è il modello appreso più debole: 10 volte peggio del GP su Mackey–Glass e oltre 1000 volte peggio di GP o ESN su Lorenz.
- **La parametrizzazione Δ aiuta, ma non colma il divario.**
    - Su Lorenz migliora l’errore a un passo di circa 3 volte a ogni N (0,0149 → 0,0050 a N = 4000), perché l’incremento è una quantità molto più piccola e liscia. Resta 65 volte peggiore di NVAR e 500 volte peggiore del GP.
    - Su Mackey–Glass (target 6 passi avanti) non fa differenza.
    - Non allunga l’orizzonte in corsa libera (2,0 contro 2,2 tempi di Lyapunov).
- **Perché.** Syn²Pre è una media di Nadaraya–Watson dei target memorizzati. Non può modellare la *struttura lineare locale* del flusso né estrapolare fuori dall’inviluppo convesso dei punti memorizzati, quindi il suo errore è limitato da quanto densamente i punti memorizzati coprono l’attrattore. Il GP, che è la stessa idea a nucleo risolta come vera regressione, mostra quanto si perde.
- **Corsa libera.** Syn²Pre mantiene una traiettoria valida per circa 2 tempi di Lyapunov, contro 5,5–8,8 di NVAR, GP ed ESN, con gli iperparametri di ogni metodo scelti su corse libere in validazione. Anche la LSTM è debole qui (1,2–3,8) e instabile a N = 4000.
- **Il rumore riduce il divario.** Con il 5 % di rumore di osservazione ogni metodo si avvicina al pavimento del rumore. La media di Syn²Pre arriva allora entro 0,002–0,012 da GP, NVAR e LSTM (0,068 contro 0,056–0,066); l’ESN resta nettamente la migliore (0,024).
- **La diade live peggiora i dati continui** (NRMSE 0,07–0,48 contro 0,005–0,14 in modalità indipendente, per entrambe le parametrizzazioni). Il meccanismo è spiegato nel §3.4.

<div class="verdict">

**Verdetto.** Su sequenze reali lisce Syn²Pre è un previsore analogico funzionante ma debole, anche con la parametrizzazione del target più favorevole. Reservoir computing e GP lo dominano, e la sua diade temporale andrebbe spenta.

</div>

## 3.3 Esperimento 3 — inglese a livello di carattere (alta entropia, contesti sparsi)

**Compito.** Previsione del carattere successivo sulla prosa inglese della Python language reference, inclusa in CPython (`pydoc_data.topics`, quindi senza download). Il testo è portato in minuscolo, gli spazi sono compattati e i simboli rari sono mappati su `#`, ottenendo un alfabeto di 49 simboli. Le suddivisioni sono 391k caratteri di addestramento, 23k di validazione e 46k di test; tutti i modelli sono valutati sulle stesse 1 992 posizioni di test.

**Protocollo.** Dimensione di addestramento N ∈ {2k, 8k, 32k, 128k, 391k}.
- Syn²Pre è eseguita con ordini 2, 3 e 4 a N ≤ 8k e con ordine 3 a 32k. Con l’implementazione di riferimento non era possibile andare oltre, a causa dell’addestramento O(N²); con il motore ottimizzato del §5.1, la Parte 4 lo addestra fino all’intero corpus (§4.3).
- L’ordine indicato come “Syn²Pre ★” è scelto sulla log-loss calibrata di **validazione**.
- Le baseline sono eseguite a ogni N; a N ≤ 32k le loro previsioni sono salvate per il confronto appaiato.

![Esperimento 3. Accuratezza top-1 sul carattere successivo (a sinistra) e bit per carattere (a destra) al variare della dimensione di addestramento. Bande: intervalli al 95 % con bootstrap a blocchi. Syn²Pre (ordine scelto in validazione) con l’implementazione di riferimento non poteva essere addestrato oltre 32k caratteri; i suoi bpc non calibrati sono a puntini.](figures/exp3_text_it.png)

| N caratteri | 2k | 8k | 32k | 128k | 391k |
|---|---|---|---|---|---|
| Syn²Pre ★: accuratezza / bpc calibrati | 0,339 / 3,81 | 0,453 / 3,19 | 0,539 / 2,71 | (§4.3) | (§4.3) |
| Kneser–Ney: accuratezza / bpc | **0,367** / **3,44** | **0,512** / **2,74** | **0,588** / **2,21** | **0,644** / 1,78 | 0,697 / 1,52 |
| LSTM: accuratezza / bpc | 0,310 / 3,87 | 0,457 / 2,97 | 0,565 / 2,31 | 0,641 / **1,75** | **0,698** / **1,46** |
| Transformer: accuratezza / bpc | 0,222 / 4,02 | 0,345 / 3,44 | 0,534 / 2,60 | 0,614 / 1,83 | 0,615 / 1,79 |

Tutti i modelli a N ≤ 32k sono calibrati con la stessa interpolazione con l’unigramma scelta in validazione. I valori a 128k e 391k delle baseline non sono calibrati.

**Analisi.**

- **Accuratezza.** Differenze appaiate sulle stesse posizioni, con intervalli al 95 %:

  | Syn²Pre ★ meno | 2k | 8k | 32k |
  |---|---|---|---|
  | Kneser–Ney | −2,8 punti (significativa) | −5,9 (significativa) | −4,9 (significativa) |
  | LSTM | +2,8 (significativa) | −0,4 (pari) | −2,6 (significativa) |
  | Transformer | +11,7 (significativa) | +10,8 (significativa) | +0,5 (pari) |

  A 2k–8k caratteri Syn²Pre si colloca tra l’n-gramma classico e i modelli neurali. A 32k la LSTM lo supera e il Transformer lo raggiunge. È sempre sotto Kneser–Ney, che usa lo stesso tipo di stimatore più sconto e back-off tra ordini.
- **Probabilità.**
    - Calibrato, Syn²Pre raggiunge 2,7–3,8 bit/carattere: ben sotto l’ipotesi uniforme (5,6), meglio del Transformer a 2k–8k (pari a 32k), pari alla LSTM a 2k e 0,4–0,5 bit peggio di Kneser–Ney a ogni dimensione.
    - Non calibrato era 4,5–8,8 bit/carattere, per lo più peggio dell’ipotesi uniforme. La prima versione di questo studio lo presentava come una proprietà della macchina; è soprattutto l’effetto delle frequenze relative non smussate più i rifiuti sui contesti mai visti.
    - Il peso di interpolazione scelto è grande (λ = 0,2–0,5, contro 10⁻⁴–0,5 delle baseline): Syn²Pre ha bisogno di uno smussamento forte.
- **Copertura e ordine.** Gli ordini più alti sono più specifici ma rispondono a meno query in modalità rigida (l’ordine 4 a 2k risponde solo al 34 %). La macchina non ha un meccanismo di back-off come quello di Kneser–Ney per combinare gli ordini.
- **La scalabilità era il vero limite dell’implementazione di riferimento.** Addestrare Syn²Pre su 32k caratteri richiedeva 1,3 h (ordine 3), tutto in Python/NumPy con costo O(N²), contro pochi secondi di Kneser–Ney su 391k caratteri e 26 minuti della LSTM. Il motore ottimizzato (Parte 5) rimuove questo limite e la Parte 4 confronta Syn²Pre anche a 128k e 391k (§4.3).
- **Nota sul Transformer.** Si ferma a 1,79 bpc sui dati completi per il budget di tempo CPU (25 min): a questa scala è sotto-addestrato rispetto alla LSTM. L’Esperimento 9 (§3.10) lo riaddestra senza limite: 70,1 % e 1,45 bpc sull’intero corpus, il migliore di tutti i modelli.

<div class="verdict">

**Verdetto.** Sul testo naturale Syn²Pre si comporta come un n-gramma non smussato ma calibrabile. Con pochissimi dati eguaglia o supera i modelli neurali; resta sempre sotto Kneser–Ney. Nella sua implementazione di riferimento non scala oltre qualche decina di migliaia di caratteri; il motore ottimizzato rimuove questo limite (§4.3, Parte 5).

</div>

## 3.4 Meccanismo del fallimento della modalità live sui dati continui

Sui dati simbolici esatti l’attualità precedente è un vettore one-hot sul testimone effettivamente occorso. B2 dà allora la distribuzione empirica dei suoi successori, cioè esattamente un passo in più di contesto markoviano.

Sui dati continui nessuna finestra si ripete mai:
1. L’attualità precedente è una distribuzione a nucleo e, dopo pochi passi live, collassa praticamente su un solo testimone memorizzato (peso ≈ 1 nella nostra traccia).
2. B2 sostituisce allora l’evidenza a nucleo corrente con il successore registrato di quel solo testimone. Il passo `if dst.sum(): a = dst` in `coupled.execute` sostituisce l’evidenza invece di combinarsi con essa.
3. La previsione resta quindi **bloccata sulla traiettoria di addestramento** che per caso era la più vicina un passo prima.

In un sistema caotico le traiettorie vicine divergono, quindi questo blocco costa accuratezza anche su una sinusoide pulita. La stessa sostituzione spiega perché la variante *graduata live* è la più debole sulla parità (§3.1). È un limite di progetto della diade: presuppone ricorrenze esatte, non similarità.

## 3.5 Esperimento 4 — dipendenze a lungo raggio

**Compito A — richiamo ritardato.** Ogni episodio è `^ s1 s2 s3 . . . (T riempitivi) : s1 s2 s3 $`, dove gli s_i vengono da 4 simboli; il modello deve riprodurre i tre simboli dopo `:`. Intervallo T ∈ {0, 5, 20, 50}. Ci sono 1000 episodi di addestramento, e le 16 combinazioni con s1 = s3 non compaiono mai in addestramento. Il test usa 300 episodi di combinazioni viste e 300 di combinazioni escluse.

**Compito B — conteggio aⁿbⁿ.** Gli episodi sono `^ aⁿ bⁿ $`; ogni token dopo la prima `b` è determinato da n. L’addestramento usa 1000 episodi con n ≤ 12; il test usa n = 1…12 (in distribuzione) e n = 13…24 (estrapolazione).

**Protocollo.** Gli episodi di Syn²Pre sono preceduti da simboli di inizio, così che ogni posizione abbia una finestra completa. Finestre w ∈ {4, 8, T+4} (richiamo) e w ∈ {2, 4, 8, 16, 25} (conteggio); w = T+4 è la finestra più piccola che copre l’intervallo. In questa sezione Syn²Pre è valutata nella sola modalità live (B2 accesa); l’ablazione completa è nel §4.4.

![Esperimento 4. A sinistra: frazione di episodi di richiamo riprodotti per intero, per ogni modello e intervallo T, su combinazioni viste e escluse. A destra: conteggio aⁿbⁿ, episodi del tutto corretti entro le lunghezze di addestramento (pieno) e su stringhe più lunghe (sbiadito). Intervalli di Wilson al 95 % nell’Appendice B.](figures/exp4_long_range_it.png)

**Richiamo ritardato.**

- Con una finestra più corta dell’intervallo Syn²Pre è al caso per costruzione. La finestra 8 riesce ancora a T = 5, perché il simbolo da richiamare è 9 passi indietro e B2 live aggiunge quel nono passo.
- Con una finestra che **copre** l’intervallo (w = T+4), Syn²Pre in modalità live richiama il 100 % delle combinazioni viste e lo **0 % di quelle escluse** (IC 95 % [0; 0,013] su 300 episodi), a ogni T e sia con inferenza rigida sia graduata. **Questa conclusione vale solo con B2 accesa:** il §4.4 mostra che con B2 spenta l’attenzione morbida richiama il 100 % delle combinazioni escluse.
- La finestra larga è anche molto costosa con l’implementazione di riferimento: T = 20 richiedeva 53 min e T = 50 circa 4 ore di un core per configurazione (14 873 s rigida, 14 269 s graduata), contro 12–37 min per i modelli neurali. Il motore ottimizzato riduce questi tempi (Parte 5).
- Il **Transformer** risolve ogni intervallo, comprese le combinazioni escluse (100 %), perché l’attenzione realizza una copia basata sul contenuto.
- L’**LSTM** generalizza in parte: dall’80 % al 47 % delle combinazioni escluse al crescere di T da 5 a 20, e crolla a T = 50 (circa al caso anche sulle combinazioni viste).

**Conteggio aⁿbⁿ.**

- L’accuratezza in distribuzione di Syn²Pre cresce con la finestra: 8 % → 17 % → 33 % → 75 % → 100 % per w = 2, 4, 8, 16, 25. Deve vedere *l’intera stringa* per contare. L’estrapolazione è **0 % per ogni finestra** (IC 95 % [0; 0,24] su 12 lunghezze), perché le stringhe più lunghe contengono finestre mai viste.
- L’**LSTM** impara un contatore: 100 % in distribuzione e 83 % [68; 92] sulle stringhe più lunghe, il risultato classico di Gers & Schmidhuber (2001).
- Il **Transformer** si adatta alle lunghezze di addestramento (100 %) ma estrapola allo 0 %, il noto fallimento di generalizzazione in lunghezza delle posizioni assolute apprese (Delétang et al. 2023).

<div class="verdict">

**Verdetto.** Syn²Pre non ha uno stato interno oltre la finestra più un passo di B2. Le dipendenze più lunghe della finestra e la generalizzazione in lunghezza sono fuori portata. Con B2 accesa memorizza gli episodi senza generalizzare; con B2 spenta, l’attenzione morbida generalizza il richiamo alle combinazioni escluse purché la finestra copra l’intervallo (§4.4).

</div>

## 3.6 Esperimento 5 — ablazione di ψ e B2

**Domanda.** Quale dei due meccanismi adattivi della macchina conta davvero?
- **ψ**: i contrasti appresi per testimone e per coordinata di B1, e i coefficienti di contrasto di B2.
- **B2**: la tabella delle transizioni.

**Protocollo.** Ogni meccanismo è spento sostituendo in memoria la funzione corrispondente (`plasticity.psi` restituisce il contrasto invariato; `coupled.reflect2` / `coupled.acquire2` diventano no-op). I file della distribuzione non sono toccati. I compiti sono la parità a N = 100, 300, 1000 (ordini di finestra fissati a 7 indipendente e 6 live) e Mackey–Glass e Lorenz-63 a N = 1000; 3 semi ciascuno.

| compito | variante | completo | ψ spento | B2 spenta | entrambi spenti |
|---|---|---|---|---|---|
| parità N=300, accuratezza | rigida, indipendente | 0,878 | 0,878 | 0,878 | 0,878 |
| parità N=300, accuratezza | graduata, indipendente | 0,910 | 0,917 | 0,910 | 0,917 |
| parità N=300, accuratezza | rigida, live (finestra 6) | 0,829 | 0,829 | 0,484 | 0,484 |
| parità N=300, accuratezza | graduata, live (finestra 6) | 0,649 | 0,648 | 0,487 | 0,477 |
| Mackey–Glass, NRMSE | live | 0,426 | 0,410 | **0,044** | **0,044** |
| Lorenz-63, NRMSE | live | 0,478 | 0,484 | **0,039** | **0,039** |

I risultati completi per tutte le dimensioni sono nell’Appendice B.

**Analisi.**

- **ψ è praticamente inerte.** In modalità rigida spegnerlo non cambia nulla, bit per bit, perché sono ammessi solo i testimoni esattamente corrispondenti e la loro risposta non dipende dai contrasti. In modalità graduata sposta l’accuratezza al più di ±1,7 punti, senza segno coerente, e la log-loss di ≤ 0,02 nat. Sui dati reali l’effetto è al più 0,016 di NRMSE. Ogni risultato di questo studio viene quindi dalla tabella dei testimoni, dai conteggi, dalla banda adattiva e da B2, non dalla plasticità dei contrasti.
- **B2 è ciò che fa funzionare la modalità live sui dati simbolici.** Con una finestra di 6 la modalità rigida live arriva all’83–90 % sulla parità per N ≥ 300 perché B2 fornisce il settimo bit; senza B2 scende al caso (48–49 %). La modalità indipendente non usa B2 e non è influenzata.
- **Sui dati continui, togliere B2 ripara la modalità live.** L’NRMSE live scende da 0,43–0,48 al livello indipendente (0,04): il blocco di traiettoria descritto nel §3.4 è dovuto interamente a B2.

<div class="verdict">

**Verdetto.** Dei due meccanismi adattivi solo B2 ha un effetto: positivo sulle ricorrenze simboliche esatte, fortemente negativo sui dati continui. La plasticità dei contrasti ψ non cambia in modo misurabile alcun risultato.

</div>

## 3.7 Esperimento 6 — completamento bidirezionale (riempimento)

**Domanda.** Le relazioni di Syn²Pre possono essere interrogate con qualunque coordinata mancante, quindi una relazione appresa come *finestra → token successivo* può anche riempire un buco in mezzo o all’inizio di una finestra. Questa capacità nativa è competitiva con modelli addestrati per il compito?

**Compito.** Finestre di 8 token dall’automa casuale dell’Esperimento 1, con una posizione j ∈ {0,…,7} mascherata a caso. L’oracolo di Bayes somma la verosimiglianza della finestra sotto l’automa vero sui 4 candidati. I flussi di addestramento hanno N ∈ {300, 1000, 3000} token; ci sono 1000 finestre di validazione e 3000 di test, e 3 semi.

**Modelli.**
- **Syn²Pre:** la sua normale relazione `:sequence`, appresa in avanti, con la finestra mascherata posta come osservazione parziale. Due ampiezze: la finestra completa di 8 token (ordine 7) e una finestra di 5 token (ordine 4) centrata sul buco.
- **Kneser–Ney + regola di Bayes:** l’n-gramma in avanti valuta l’intera finestra per ciascun candidato.
- **Modelli mascherati BiLSTM e Transformer** (stile BERT), addestrati specificamente su finestre mascherate a caso.

Tutti i modelli ricevono la stessa calibrazione λ.

![Esperimento 6. Accuratezza di riempimento (a sinistra) e log-loss calibrata (a destra) al variare della dimensione di addestramento. Bande: intervalli bootstrap al 95 % sulle finestre di test, aggregati su 3 semi.](figures/exp6_infill_it.png)

| accuratezza di riempimento | N=300 | 1 000 | 3 000 |
|---|---|---|---|
| Oracolo di Bayes | 0,885 | 0,881 | 0,880 |
| Syn²Pre graduata, finestra di 5 token | 0,816 | 0,830 | 0,847 |
| Syn²Pre graduata, finestra di 8 token | 0,776 | 0,824 | 0,860 |
| Syn²Pre rigida, finestra di 8 token | 0,658 (copertura 68 %) | 0,774 | 0,845 |
| Kneser–Ney + regola di Bayes | **0,850** | 0,864 | 0,876 |
| Modello mascherato BiLSTM | 0,848 | **0,867** | **0,878** |
| Modello mascherato Transformer | 0,830 | 0,862 | 0,864 |

**Analisi.**

- **Il completamento nativo funziona, ma è l’opzione meno accurata.** La migliore variante di Syn²Pre è 1,4–3,6 punti sotto ciascuna baseline, in modo significativo a ogni N (intervalli appaiati nell’Appendice B). Il divario è minimo rispetto al Transformer mascherato a N piccolo.
- **Ricompare il compromesso sull’ampiezza.** Condizionare su tutti gli altri 7 token è in principio il più informativo, ma le corrispondenze esatte sono rare: la modalità rigida con la finestra completa risponde solo al 68 % delle query a N = 300. Una finestra di 5 token intorno al buco è migliore con pochi dati; la finestra completa la raggiunge a N = 3000.
- **Perché le baseline fanno meglio.** Kneser–Ney + regola di Bayes combina moltiplicativamente l’evidenza di molti contesti brevi, e i modelli mascherati imparano quali vicini contano. Syn²Pre ha bisogno di finestre intere simili tra loro.

<div class="verdict">

**Verdetto.** Le query bidirezionali di Syn²Pre sono una comodità reale: una relazione, appresa una volta, risponde a domande in avanti, all’indietro e di riempimento senza alcun riaddestramento. Non sono un vantaggio di accuratezza: un n-gramma in avanti usato con la regola di Bayes, o un piccolo modello mascherato, riempiono i buchi con più precisione.

</div>

## 3.8 Esperimento 7 — costo di calcolo su una macchina inattiva (implementazione di riferimento)

**Domanda.** I tempi citati altrove sono stati misurati mentre molti processi condividevano la CPU. Come si confrontano i metodi quando ciascuno gira da solo, su un thread, su una macchina inattiva? Questa sezione misura l’implementazione di riferimento di Syn²Pre; la Parte 5 misura il motore ottimizzato.

**Protocollo.** La macchina era altrimenti inattiva e ogni metodo usava un thread della CPU.
- Syn²Pre: tempo di addestramento e di query live sul testo (ordine 3) per N = 1k…16k caratteri, e sulle finestre di Mackey–Glass per N = 500…4000.
- Kneser–Ney (ordine 5): tempo di adattamento e di query fino a 391k caratteri.
- LSTM e Transformer (configurazioni dell’Esperimento 3): secondi per passo di addestramento e per carattere previsto. Il tempo fino alla convergenza è il numero di passi usati nell’Esperimento 3 per i secondi per passo.

![Esperimento 7. Tempo di addestramento al variare della dimensione dei dati, un thread per metodo, assi log–log. L’esponente stimato del tempo di addestramento di Syn²Pre è in legenda; un esponente 2 è quadratico.](figures/exp7_timing_it.png)

| metodo | addestramento (N = 2k / 16k / 391k caratteri) | query per previsione |
|---|---|---|
| Syn²Pre (riferimento), testo ordine 3 | 7,4 s / **6,1 min** / ≈ 40 h (estrapolato) | 8 ms a 2k, **69 ms** a 16k |
| Kneser–Ney, ordine 5 | 0,01 s / 0,1 s / **1,1 s** | 0,03–0,05 ms |
| LSTM (1,08M parametri) | ≈ 10 min / ≈ 10 min / 21 min | 0,10 ms |
| Transformer (0,82M parametri) | ≈ 10 min / ≈ 10 min / 9 min (limitato dal budget) | 0,06 ms |

**Analisi.**

- **Il costo di addestramento è quadratico, come previsto dal codice.** L’esponente stimato del tempo di addestramento rispetto a N è 1,87 sul testo e 1,69 sulle finestre reali; si avvicina al teorico O(N²·d) al crescere di N. Raddoppiare i dati moltiplica il tempo di addestramento di Syn²Pre per circa 3,7.
- **C’è un punto di incrocio.** A N piccolo Syn²Pre è la più rapida ad apprendere dopo Kneser–Ney (7 s a 2k caratteri contro circa 10 minuti di addestramento neurale con early stopping). Verso 16k caratteri diventa più lento dei modelli neurali, e sull’intero corpus richiederebbe circa 40 ore contro 21 minuti della LSTM e circa 1 secondo di Kneser–Ney.
- **Anche le query sono lente.** Ogni previsione scorre in Python tutti i testimoni memorizzati e il dizionario B2: 69 ms per carattere a 16k, circa 1 500 volte più lento di Kneser–Ney e 700–1 100 volte più lento dei modelli neurali.
- **La memoria** cresce con il numero di finestre distinte (4 545 testimoni a 16k caratteri, ciascuno con una riga densa di contrasti). I dati reali non si ripetono mai, quindi lì ogni finestra di addestramento viene memorizzata.

<div class="verdict">

**Verdetto.** L’implementazione di riferimento di Syn²Pre è economica proprio dove è accurata: con pochi dati. Scala quadraticamente in addestramento e linearmente nel tempo di query, il che la esclude per insiemi di dati oltre qualche decina di migliaia di finestre. La Parte 5 mostra quanto di questo costo è dovuto all’implementazione e non al metodo.

</div>

## 3.9 Esperimento 8 — robustezza rispetto a baseline neurali ottimizzate e deterministiche

**Domanda.** Il principale risultato positivo di Syn²Pre è la vittoria con pochi dati dell’Esperimento 1. Lì LSTM e Transformer usavano una sola configurazione ed erano addestrati in multi-thread (non riproducibile bit per bit). La vittoria resiste a reti ottimizzate come si deve?

**Protocollo.** Stesse sorgenti, dati, suddivisioni, semi e posizioni valutate dell’Esperimento 1, a N ∈ {100, 300, 1000}.
- Ogni rete è addestrata con 8 configurazioni: ampiezza 16–128, 1–2 strati, dropout 0–0,3, weight decay 0–0,1, learning rate 10⁻³–10⁻². Si tiene, per seme, la configurazione con la loss di validazione più bassa.
- L’addestramento è deterministico: un thread, kernel deterministici, limiti in passi invece che un budget di tempo. Due esecuzioni dello stesso lavoro hanno prodotto previsioni identiche bit per bit.
- Calibrazione e bootstrap appaiato come nell’Esperimento 1.

![Esperimento 8. Accuratezza di test delle reti predefinite (a puntini) e ottimizzate (piene) rispetto a Syn²Pre e Kneser–Ney, nel regime con pochi dati dell’Esperimento 1. Media di 3 semi.](figures/exp8_tuning_it.png)

| accuratezza | parità N=100 | 300 | 1 000 | automa N=100 | 300 | 1 000 |
|---|---|---|---|---|---|---|
| Syn²Pre graduata, indipendente | **0,764** | **0,910** | **0,938** | **0,678** | 0,695 | 0,706 |
| Syn²Pre rigida, live | 0,690 | 0,877 | 0,912 | 0,673 | 0,697 | 0,706 |
| LSTM, predefinito → ottimizzato | 0,567 → 0,532 | 0,613 → 0,642 | 0,812 → 0,847 | 0,631 → 0,667 | 0,693 → **0,704** | 0,712 → **0,722** |
| Transformer, predefinito → ottimizzato | 0,499 → 0,498 | 0,590 → 0,707 | 0,876 → 0,895 | 0,491 → 0,551 | 0,629 → 0,661 | 0,708 → 0,712 |

**Analisi.**

- **L’ottimizzazione aiuta le reti, a volte molto** (Transformer sulla parità a N = 300: 0,59 → 0,71), ma dove i dati sono più scarsi non può creare informazione. A N = 100 le reti ottimizzate sono ancora al caso sulla parità.
- **Il risultato sulla parità è robusto.** La variante graduata indipendente di Syn²Pre batte entrambe le reti ottimizzate di **da +4 a +27 punti di accuratezza** e di 0,06–0,34 nat di log-loss calibrata, in modo significativo a ogni N. L’unico confronto non significativo è la modalità rigida live contro il Transformer ottimizzato a N = 1000 (+1,7 punti, IC [−0,4; +3,3]).
- **Sull’automa stocastico il quadro è più vicino.** Syn²Pre batte ancora il Transformer ottimizzato fino a N = 300 (+12 punti a N = 100, +3,5 a N = 300). La LSTM ottimizzata, però, è significativamente avanti da N = 300 (di 0,7–1,6 punti) e ha una log-loss calibrata migliore a ogni N (di 0,03–0,06 nat).

<div class="verdict">

**Verdetto.** Il punto di forza principale resiste a baseline ottimizzate e riproducibili: su una regola deterministica a stati finiti con qualche centinaio di osservazioni Syn²Pre è nettamente davanti a ogni rete. Su una sorgente a stati finiti realmente stocastica con ≥ 300 osservazioni, una LSTM ben ottimizzata è di poco migliore.

</div>

## 3.10 Esperimento 9 — baseline neurali sul testo senza limite di tempo

**Perché.** Nell’Esperimento 3 i modelli neurali sono stati addestrati con un budget di 25 minuti di tempo reale su una CPU condivisa. Ogni esecuzione del Transformer, e la LSTM sull’intero corpus, si sono fermate su quel budget, quindi i loro risultati sul testo potevano essere limiti inferiori (§6.3).

**Protocollo.** Quelle sei esecuzioni sono ripetute con gli stessi modelli, dati, ritagli e iperparametri, ma con 8 thread di PyTorch (uno per core fisico, l’impostazione più veloce su questo portatile, §5.3) e senza limite di tempo: al più 30 000 passi, con l’arresto anticipato sulla loss di validazione a decidere quando fermarsi (`experiments/exp9_neural_text.py`). Ogni esecuzione è terminata per arresto anticipato. L’accuratezza è sulle stesse 1 992 posizioni di test dell’Esperimento 3, e i bit per carattere non sono calibrati, come per le baseline dell’Esperimento 3.

| modello | N | acc. (Esp. 3) | bpc (Esp. 3) | passi (Esp. 3) | acc. (senza limite) | bpc (senza limite) | passi (senza limite) | fermato da |
|---|---|---|---|---|---|---|---|---|
| LSTM | 391186 | 0,698 | 1,46 | 2300 | 0,692 | 1,46 | 2300 | arresto anticipato |
| Transformer | 391186 | 0,615 | 1,79 | 1000 | 0,701 | 1,45 | 7000 | arresto anticipato |
| Transformer | 128000 | 0,614 | 1,83 | 1100 | 0,643 | 1,80 | 3100 | arresto anticipato |
| Transformer | 32000 | 0,534 | 2,62 | 1100 | 0,534 | 2,62 | 1700 | arresto anticipato |
| Transformer | 8000 | 0,345 | 3,54 | 1100 | 0,345 | 3,54 | 1300 | arresto anticipato |
| Transformer | 2000 | 0,222 | 4,11 | 1100 | 0,222 | 4,11 | 1100 | arresto anticipato |

- **Solo le due esecuzioni più grandi del Transformer erano state interrotte.** Con abbastanza passi il Transformer arriva al 70,1 % e a 1,45 bit/carattere sull’intero corpus, contro il 61,5 % e 1,79 dopo 1 000 passi, ed è di poco davanti a Kneser–Ney (69,7 %, 1,52) e alla LSTM (69,8 %, 1,46). A 128k sale dal 61,4 % al 64,3 %.
- **Le altre esecuzioni erano già arrivate a convergenza.** Da 2k a 32k caratteri il miglior checkpoint del Transformer arrivava prima del vecchio limite, quindi i risultati sono identici. La LSTM sull’intero corpus si ferma agli stessi 2 300 passi; la sua accuratezza differisce di 0,6 punti perché l’addestramento su più thread non è riproducibile bit per bit.
- **Cosa cambia per Syn²Pre.** Sull’intero corpus la sua variante migliore (67,1 %, §4.3) è 3,0 punti sotto il modello migliore invece di 2,6, e a 128k è circa 2 punti sotto tutte e tre le baseline. I risultati con pochi dati, dove Syn²Pre vince, non sono mai dipesi dal limite di tempo.
- **Costo.** Il Transformer sull’intero corpus ha richiesto circa 40 minuti (7 000 passi) con 8 thread, mentre giravano altri job.

## 3.11 Esperimento 11 — cosa aggiunge il secondo lato?

**Perché.** Il riscontro sul progetto chiedeva, prima di qualsiasi confronto ampio, un esperimento piccolo, in cui si possano spiegare sia la qualità di una risposta sia il lavoro necessario per produrla. Poneva due domande. A parità di CPU e di memoria, quanto migliora l’accuratezza di completamento di LF3 se vede osservazioni su **entrambi i lati** di un buco? E lo **stesso stato acquisito** può rispondere sia a interrogazioni in avanti sia a interrogazioni sui due lati? Il piano, con maschere, dati, baseline, metrica e budget, è stato scritto prima di qualsiasi prova (`EXP11_PLAN.md`), insieme a una riga pilota misurata prima della prova completa. Lo script è `experiments/exp11_two_sided.py`, e le tabelle seguenti vengono da `analysis_exp11.py` (`results_exp11_it.md`).

**Disegno.** LF3 impara finestre complete di 7 posizioni (scostamenti −4 … +2 attorno a un obiettivo t). Poi riceve tre domande sullo stesso obiettivo:

| domanda | scostamenti visibili | scopo |
|---|---|---|
| A, previsione | −4, −3, −2, −1 | solo passato |
| B, riempire un buco | −2, −1, +1, +2 | stesso numero di osservazioni di A |
| C, previsione breve | −2, −1 | stesso passato di B |

- **B − C** misura cosa aggiungono due osservazioni future.
- **B − A** chiede se valgono più di due osservazioni più vecchie.
- Solo A e C sono possibili in una previsione dal vivo.

In ogni confronto tutti i metodi vedono esattamente le stesse posizioni. LF3 è sempre il **codice originale, non modificato** (`observations.acquire` e `observations.query`). Le interrogazioni sono **congelate**: B2 è spenta, e dopo una risposta non viene registrato nulla. LF3 originale viene educata una volta per ogni dimensione dell’addestramento, e quell’**unico checkpoint risponde a tutte e tre le maschere**. Ogni combinazione di compito, dimensione e metodo gira in un processo nuovo, con un solo thread, entro limiti dichiarati prima: 30 minuti e 4 GB per prova. Nessuna prova li ha raggiunti.

**Parte 1: una verifica controllata, con risposta nota.** I bit sono indipendenti ed equiprobabili, ciascuno ripetuto due volte, e si valuta solo il primo bit di ogni coppia. Il passato non dice nulla su quel bit, quindi A e C dovrebbero stare al 50 %. L’osservazione successiva lo rivela, quindi una regola che copia il bit successivo fa 100 % su B. Questo controlla mascheramento, indici e lettura della risposta. L’impostazione è N = 250, 500 e 1000 finestre di addestramento, 2000 obiettivi di test da una sequenza separata, 3 semi.

Costruendo questa verifica è emersa una sottigliezza, che è la lezione principale della Parte 1. Se le finestre di addestramento si prendono a ogni scostamento, come le vedrebbe chi impara da un flusso, contengono entrambi gli allineamenti delle coppie. Lo schema visibile (a, a, b, b) con a ≠ b è allora ugualmente probabile quando l’obiettivo è il primo bit di una coppia (risposta b) e quando è il secondo (risposta a). Capita in un quarto delle interrogazioni di test, quindi **nessun metodo può superare l’87,5 % su B se non conosce l’allineamento**. La regola “copia il successivo” arriva al 100 % solo perché il disegno del test le dice quale bit è il primo. Abbiamo quindi eseguito la verifica in due modi:

- **(i) tutti gli scostamenti:** finestre di addestramento a ogni scostamento;
- **(ii) allineate:** finestre allineate come il test, così l’indizio non è ambiguo.

| metodo (N = 1000, media di 3 semi) | (i) A | (i) B | (i) C | (ii) A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, attenzione morbida | 50,8 % | 87,6 % | 50,5 % | 50,7 % | **100 %** | 49,2 % |
| LF3, corrispondenza esatta | 51,0 % | 87,7 % | 50,5 % | 49,3 % | **100 %** | 49,7 % |
| LF3, top-1 | 51,1 % | 91,6 % (87,2–100 %) | 50,5 % | 50,4 % | **100 %** | 49,6 % |
| LF3, nessuna attenzione | 49,6 % | 49,6 % | 49,6 % | 49,6 % | 49,6 % | 49,6 % |
| 1-vicino più prossimo | 50,9 % | 87,7 % | 50,5 % | 49,3 % | **100 %** | 49,5 % |
| copia il bit successivo (solo B) | – | 100 % | – | – | 100 % | – |

- **La verifica è superata.** Con finestre allineate, ogni variante di LF3 con attenzione e l’1-NN fanno 100 % su B, a ogni dimensione e con ogni seme. A e C restano tra il 48 e il 53 % in ogni prova, quindi non c’è traccia di informazione che trapeli dalle posizioni future. Senza attenzione LF3 tira a caso ovunque, come previsto.
- **Al tetto dell’87,5 % o vicino.** Con finestre a ogni scostamento, LF3 a corrispondenza esatta e l’1-NN fanno tra l’87,2 e l’88,1 %, esattamente il tetto.
- **Esame dei completamenti.** L’attenzione morbida e il top-1 a volte fanno di più, per esempio 100 % per l’attenzione morbida con N = 250 e seme 0. Esaminare i singoli completamenti, come suggerisce il riscontro, mostra il perché. Sui due schemi ambigui, i pesi dell’attenzione morbida per le due risposte sono 0,500 contro 0,500 e 0,479 contro 0,521: quasi pareggi che i contrasti appresi rompono dalla parte giusta in alcuni semi. Tra semi e dimensioni l’attenzione morbida fa in media dall’87,6 al 95,8 %, e con N = 1000 fa il 49 % sulle interrogazioni ambigue. È un caso, non conoscenza.
- **Stato congelato.** Tutti i 18 checkpoint di LF3 della Parte 1 sono rimasti invariati dopo aver risposto ad A, B e C (436 320 interrogazioni). L’intero stato della macchina viene confrontato foglia per foglia, e cambiano solo due contatori di lavoro (`core.ticks`, `core.audit.execute`). Avanzano esattamente di uno per interrogazione, e nessun codice di inferenza li legge.

**Parte 2: una sequenza reale.** Abbiamo usato la domanda elettrica oraria di una sola abitazione: il data set UCI “Individual household electric power consumption” (CC BY 4.0), con letture al minuto mediate in potenza attiva media oraria, in kW. Un’ora con anche un solo minuto mancante è considerata mancante, e nessuna finestra può contenerne.

- **Periodi, fissati prima di costruire le finestre:** addestramento fino al 31 dicembre 2009, validazione a gennaio–febbraio 2010, test a marzo–aprile 2010 (1410 obiettivi di test). Ogni finestra sta tutta dentro un periodo.
- **Dimensioni dell’addestramento:** N = 250, 500, 1000, 2000, 4000 e 8000 finestre, tutte terminanti alla stessa ora, quindi annidate. La prova pilota ha usato lo 0,3 % del limite di tempo, perciò è stata eseguita l’estensione oltre 1000 prevista dal piano.
- **Scala:** stimata solo sulle finestre di addestramento; gli errori sono riportati in kW.
- **Metodi:**
  - **ultimo valore osservato** per A e C, e **interpolazione lineare** tra t−1 e t+1 per B;
  - **1-vicino più prossimo** sulle stesse coordinate visibili;
  - **k vicini più prossimi** e **regressione ridge**, con k e la penalità scelti in validazione;
  - **LF3**, con la lettura (morbida o top-1) scelta in validazione; la validazione ha scelto l’attenzione morbida in tutti i 18 casi.
- **Incertezza:** intervalli al 95 % da un bootstrap a blocchi mobili appaiato, con blocchi di 24 ore.

| MAE sul test in kW, N = 1000 | A previsione | B buco | C previsione breve |
|---|---|---|---|
| ultimo valore (A, C) / interpolazione lineare (B) | **0,389** | **0,300** | **0,389** |
| 1-vicino più prossimo | 0,564 | 0,408 | 0,552 |
| k vicini più prossimi (k scelto in validazione) | 0,418 | 0,302 | 0,403 |
| regressione ridge (penalità scelta in validazione) | 0,419 | 0,302 | 0,413 |
| LF3, attenzione morbida (scelta in validazione) | 0,493 | 0,346 | 0,470 |
| LF3, top-1 | 0,570 | 0,409 | 0,552 |
| LF3, nessuna attenzione | 0,668 | 0,668 | 0,668 |

![Esperimento 11: errore e latenza mediana per interrogazione, per ciascuna maschera, N = 1000, un thread. Cerchi vuoti e frecce: le stesse risposte di LF3 dal nostro motore più veloce.](figures/exp11_tradeoff_it.png)

- **Il secondo lato aiuta molto, e aiuta tutti i metodi.** Per LF3, con N = 1000 l’errore di B è più basso del 26 % rispetto a C e del 30 % rispetto ad A. In kW, B − C vale −0,124 [−0,149, −0,101] e B − A vale −0,147 [−0,169, −0,121]. A ogni dimensione dell’addestramento B − C sta tra −0,12 e −0,16 kW e B − A tra −0,12 e −0,17 kW, sempre con intervalli che escludono lo zero. Due ore future valgono chiaramente più di due ore più vecchie: le ore t+1 e t+2 vincolano l’obiettivo dai due lati. Lo stesso vale per l’1-NN (da −0,14 a −0,20 kW) e per la ridge (da −0,09 a −0,12 kW).
- **Un solo stato risponde a ogni tipo di domanda.** Lo stesso checkpoint educato risponde a interrogazioni in avanti e sui due lati, senza riaddestramento. Il suo stato è invariato dopo 24 768 interrogazioni a ogni N, e gli unici cambiamenti sono ancora i due contatori di lavoro. La regressione ridge, invece, richiede un modello separato per ogni maschera.
- **LF3 batte una semplice ricerca tra le finestre di addestramento, ma non i metodi di riferimento semplici.** A ogni N e per ogni maschera LF3 è migliore dell’1-NN di 0,035–0,091 kW. È peggiore di 0,018–0,116 kW rispetto all’ultimo valore o all’interpolazione, ai k vicini e alla ridge, e ognuno di questi intervalli esclude lo zero. Il divario si riduce con più dati: con N = 8000 LF3 arriva a 0,442 / 0,324 / 0,463 kW su A / B / C, contro 0,389 / 0,300 / 0,389 delle regole semplici. L’attenzione morbida di LF3 si concentra su pochi testimoni, quindi si comporta come un voto tra pochi vicini, mentre la validazione sceglie k = 10–50 per i k vicini. Su un carico domestico rumoroso, una media più ampia (k vicini), un modello lineare (ridge) e la semplice persistenza fanno tutti meglio. I mesi di test cadono inoltre in una stagione diversa da quella delle finestre di addestramento, il che favorisce i metodi che copiano il livello attuale invece di richiamare finestre passate.

![Esperimento 11: MAE sul test al crescere del numero di finestre di addestramento, per ciascuna maschera.](figures/exp11_scaling_it.png)

**Costo sul portatile (un thread).**

| N = 1000, maschera B | preparazione dati | adattamento / educazione | interrogazione mediana / p95 | RAM di picco | modello salvato |
|---|---|---|---|---|---|
| ultimo valore / interpolazione | 0,09 s | – | 0,0004 / 0,0004 ms | 50 MB | – |
| 1-vicino più prossimo | 0,09 s | < 0,001 s | 0,018 / 0,025 ms | 50 MB | 55 KB |
| regressione ridge | 0,09 s | < 0,001 s | 0,002 / 0,003 ms | 49 MB | 0,1 KB |
| LF3, codice originale | 0,09 s | 1,6 s | 0,73 / 0,77 ms | 49 MB | 159 KB |
| LF3, il nostro motore più veloce | 0,09 s | 0,32 s | 0,14 / 0,16 ms | 49 MB | 159 KB |

La memoria di picco è circa 50 MB per ogni metodo, di cui 31 MB sono l’interprete Python e numpy dopo il caricamento. L’educazione di LF3 cresce all’incirca con N²: 76 s con N = 8000, con 5,0 ms per interrogazione e uno stato salvato di 1,3 MB. La tabella completa per ogni N è in `results_exp11_it.md`.

**Un dettaglio dell’implementazione cambiato, stesse interrogazioni.** Abbiamo ricronometrato le stesse interrogazioni con il nostro motore separato (§5.1), controllando prima le risposte. Sono **identiche** a ogni N (differenza massima 0,0 kW, stesse interrogazioni senza risposta). L’educazione è 3,8–8,4× più veloce e le interrogazioni 4–10× più veloci; solo dopo questo controllo il cambiamento si può chiamare un’accelerazione.

**Un solo dettaglio del codice originale.** Il riscontro suggerisce di cambiare *un* dettaglio dell’implementazione, mentre il motore veloce ne cambia molti. Abbiamo quindi anche profilato il codice originale mentre risponde a interrogazioni congelate. Un’espressione in `synpre/coupled.py` (`execute`) spiccava: costruisce un registro diagnostico per testimone, il peso di ogni finestra memorizzata, con un ciclo Python su tutte, anche se quasi ogni testimone ha peso non nullo. Abbiamo sostituito solo quell’espressione con lo stesso dizionario costruito con conversioni vettoriali. Il cambiamento è fatto in memoria, nel processo dell’esperimento, come nell’Esperimento 5; nessun file della distribuzione cambia, e i checksum restano corretti (`experiments/exp11c_detail.py`). Per ogni N, un unico checkpoint educato ha risposto a tutte le 8460 interrogazioni di test (maschere A, B e C, morbida e top-1) tre volte: con il codice originale, con il cambiamento e di nuovo con l’originale.

- **Stesse risposte:** l’**intero record restituito** (completamento, pesi e ogni campo diagnostico) è identico per 8460 interrogazioni su 8460 a ogni N, e lo stato congelato resta invariato.
- **Accelerazione:** il tempo mediano per interrogazione scende del 5,1 % con N = 250, sale al 12,7 % con N = 4000 (2,68 → 2,34 ms) e al 21,5 % con N = 8000 (4,58 → 3,59 ms). Il confronto è con la media delle due prove dell’originale. Con N = 8000 quelle due prove differiscono già tra loro del 9 %, quindi quel valore è il meno preciso.

Solo dopo il controllo delle risposte identiche parliamo di accelerazione. È reale ma modesta: il costo restante sta nel calcolo dell’attenzione stesso.

**Un’interrogazione in cui LF3 e 1-NN non sono d’accordo** (N = 1000, maschera B, 14 marzo 2010 alle 12:00). LF3 vede solo i valori a t−2, t−1, t+1 e t+2: 1,15, 1,03, 1,76 e 1,03 kW. Il valore vero è 1,78 kW.

- **L’1-NN** trova l’unica finestra di addestramento più vicina su quei quattro valori (0,91, 1,05, 1,86, 0,65 kW). Quella finestra aveva un picco di 3,81 kW in t, quindi l’1-NN risponde 3,81 kW.
- **LF3** dà a quella stessa finestra il peso di attenzione più alto, 0,36. Pesa anche una finestra con 2,08 kW in t (0,25) e altre. La sua risposta, la media pesata dall’attenzione delle finestre memorizzate in t, è 2,48 kW. I tre testimoni più pesanti portano il 69 % dell’attenzione.

Mediare su più vicini protegge LF3 da una sola finestra insolita. La stessa media, fatta su più finestre, è ciò che rende k vicini e ridge ancora migliori.

**Scegliere la finestra in validazione (emendamento).** Il riscontro chiede che sia la sola validazione a scegliere la dimensione della finestra, mentre la prova descritta sopra la fissava a 7 posizioni. Un emendamento al piano, scritto prima di eseguirlo, aggiunge un parametro di finestra h, il numero di ore visibili, e lascia intatti i tre confronti:

- A vede le h ore prima di t;
- B vede h/2 ore prima e h/2 dopo (lo stesso numero di A);
- C vede le h/2 ore prima (lo stesso passato di B).

h = 4 è il disegno descritto sopra. La griglia è h ∈ {2, 4, 6, 8, 12, 24}, con gli stessi 1320 obiettivi di test per ogni h: le ore di test con dati completi da t−24 a t+12. Con h = 4 il nuovo codice riproduce esattamente le risposte della prima prova. Ogni metodo, e ogni lettura di LF3, viene rieseguito per ogni h e ogni N (108 prove, nessuna arrivata a un limite). La validazione fa poi due scelte:

- **La finestra propria di ogni metodo** mostra quanto lo aiuta la scelta. Rispetto a h = 4 cambia gli errori sul test da −0,047 a +0,040 kW, e a volte la scelta fatta in validazione è leggermente peggiore sul test. I due metodi di riferimento che guadagnano di più:
  - la regressione ridge con un giorno intero di passato su A (h = 24) arriva a 0,364–0,365 kW con N ≥ 4000. È l’unico metodo che batte “copia l’ultimo valore” (0,386 kW).
  - i k vicini con h = 2 su B arrivano a 0,281–0,284 kW, sotto lo 0,294 dell’interpolazione lineare.
  - Le finestre proprie di LF3 (h = 2–12) cambiano il suo errore sul test solo da −0,028 a +0,014 kW.
- **Una finestra comune per ogni N** è quella con l’errore di validazione più basso in media su quattro metodi e tre maschere: h = 2, 2, 4, 6, 6 e 6 per N da 250 a 8000. Tutti i metodi vedono allora le stesse posizioni, quindi questo è il confronto equo. Con questa finestra ogni conclusione precedente resta valida, e ogni intervallo esclude lo zero:
  - B abbassa l’errore di LF3 di 0,117–0,172 kW rispetto a C e di 0,127–0,154 kW rispetto ad A.
  - LF3 è migliore dell’1-NN di 0,049–0,088 kW.
  - LF3 è peggiore di 0,029–0,122 kW rispetto a ultimo valore / interpolazione, k vicini e ridge.

![Emendamento all’Esperimento 11: MAE di validazione rispetto al numero di ore visibili h, N = 1000, ogni metodo con le altre impostazioni scelte in validazione per ogni h. Linea punteggiata: la finestra comune.](figures/exp11_window_it.png)

Le finestre più lunghe costano poco a LF3: con N = 8000, passare da h = 2 a h = 24 porta l’educazione da 75 a 122 s e l’interrogazione mediana da 4,1 a 8,4 ms, con al massimo 71 MB di memoria. Le tabelle complete sono in `results_exp11b_it.md` e nell’Appendice D.

**Risposta alle domande del riscontro.** A parità di budget sul portatile (un thread, circa 50 MB, meno di 1 ms per interrogazione), vedere entrambi i lati del buco abbassa l’errore di LF3 di circa un quarto o un terzo, molto più di due osservazioni passate in più. Un unico stato congelato di LF3 risponde allo stesso modo a interrogazioni in avanti e sui due lati, verificato foglia per foglia. Su questa sequenza reale, però, metodi di riferimento semplici sono più accurati di LF3 a ogni dimensione provata, anche quando è la validazione a scegliere la dimensione della finestra. Il vantaggio del secondo lato è una proprietà dei dati che ogni metodo sfrutta, non un vantaggio specifico di LF3.

# Parte 4 — Syn²Pre con e senza attenzione

Ogni esperimento della Parte 3 è stato rieseguito nelle otto varianti del §1.7: attenzione morbida, esatta, top-1 o nessuna, ciascuna con l’attenzione temporale B2 accesa o spenta. Il motore verificato come equivalente del §5.1 ha reso possibile questo lavoro. Ogni variante sceglie il proprio ordine di finestra sull’insieme di validazione, e dati, suddivisioni, semi e posizioni valutate sono quelli della Parte 3, così che le previsioni salvate delle baseline siano confrontate posizione per posizione. Dove le due esecuzioni si sovrappongono, la nuova riproduce esattamente i numeri della Parte 3 (ad esempio sulla parità a N = 100: 0,764 per l’attenzione morbida con B2 spenta, 0,690 per l’attenzione esatta con B2 accesa).

## 4.1 Sorgenti a stati finiti

![Ablazione dell’attenzione sulle sorgenti a stati finiti dell’Esperimento 1. Linee tratteggiate: B2 spenta; linee piene: B2 accesa. Colori: attenzione morbida, esatta, top-1 e nessuna. Media di 3 semi; ogni variante sceglie la propria finestra in validazione.](figures/attn_exp1_it.png)

| parità, accuratezza | N=100 | 300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|---|
| **morbida, B2 spenta** | **0,764** | **0,910** | **0,938** | **0,945** | **0,945** |
| top-1, B2 spenta | 0,707 | 0,896 | 0,922 | 0,941 | 0,945 |
| esatta, B2 spenta | 0,689 | 0,878 | 0,921 | 0,943 | 0,945 |
| esatta, B2 accesa | 0,690 | 0,877 | 0,912 | 0,940 | 0,945 |
| morbida, B2 accesa | 0,556 | 0,644 | 0,774 | 0,900 | 0,940 |
| nessuna, B2 accesa | 0,549 | 0,596 | 0,759 | 0,895 | 0,940 |
| nessuna, B2 spenta | 0,495 | 0,499 | 0,495 | 0,502 | 0,502 |
| Kneser–Ney / LSTM / Transformer | 0,528 / 0,567 / 0,499 | 0,823 / 0,613 / 0,590 | 0,908 / 0,812 / 0,876 | 0,941 / 0,897 / 0,870 | 0,945 / 0,936 / 0,856 |

Intervalli di confidenza al 95 %, log-loss, l’automa e i test appaiati sono nell’Appendice D.

- **È l’attenzione che apprende.** Senza attenzione e senza B2 Syn²Pre può solo restituire le frequenze complessive dei simboli: il caso sulla parità (0,50) e 0,43 sull’automa, costanti in N. Ogni guadagno oltre questo livello viene dal prestare attenzione alle finestre memorizzate.
- **L’attenzione morbida è la modalità migliore.** Sulla parità supera l’attenzione esatta di 7,5, 3,3 e 1,7 punti a N = 100, 300 e 1000, e la top-1 di 5,7, 1,5 e 1,5 punti (tutte differenze significative); da N = 3000 le tre sono pari all’ottimo. Distribuire il peso sulle corrispondenze vicine generalizza a partire dalle finestre mai viste che la corrispondenza esatta deve rifiutare; leggere solo il testimone migliore butta via parte di quel voto.
- **Con B2 accesa, B2 prevale sull’attenzione B1.** Con B2 accesa, attenzione morbida, top-1 e nessuna danno praticamente la stessa accuratezza (0,556, 0,559 e 0,549 a N = 100; morbida e top-1 non differiscono mai di più di 0,3 punti, e “nessuna” resta indietro al più di 1,5 punti, tranne a N = 300 dove il distacco è di 4,8). Il motivo è nel codice: quando la tabella delle transizioni produce una risposta, sostituisce i pesi di attenzione di B1 (§3.4). B2 da sola, senza alcuna attenzione B1 (“nessuna, B2 accesa”), è una catena di Markov sulle finestre memorizzate e, con abbastanza dati, impara la parità come le altre varianti (0,940 a N = 10 000).
- **B2 peggiora l’attenzione morbida anche sui simboli**, di 4–27 punti sulla parità fino a N = 3000. Aiuta solo l’attenzione esatta quando la finestra è troppo corta di un passo (§3.1). Sull’automa tutte le varianti con attenzione sono entro 4 punti. L’attenzione morbida con B2 spenta è significativamente la migliore a N = 100 ed entro mezzo punto dalla migliore variante altrove; la top-1 la supera di 0,5 punti a N = 1000.
- **La top-1 costa calibrazione.** La sua accuratezza è vicina a quella dell’attenzione morbida, ma un solo testimone dà una risposta one-hot: la sua log-loss calibrata è 0,89–0,98 nat sull’automa contro 0,57–0,80 dell’attenzione morbida (entrambe con B2 spenta).

## 4.2 Serie caotiche

![Ablazione dell’attenzione sulle serie caotiche dell’Esperimento 2: NRMSE a un passo (scala logaritmica), media geometrica di 3 semi. Tratteggiato: B2 spenta; pieno: B2 accesa.](figures/attn_exp2_it.png)

| N = 4000, NRMSE a un passo | Mackey–Glass | MG, rumore 5 % | Lorenz-63 | VPT Lorenz (tempi di Lyapunov) |
|---|---|---|---|---|
| **morbida, B2 spenta** | **0,0188** | **0,0679** | **0,0148** | **2,2** |
| top-1, B2 spenta | 0,0240 | 0,0886 | 0,0188 | 2,1 |
| nessuna, B2 spenta | 1,0000 | 1,0000 | 0,617 | 0,0 |
| morbida, B2 accesa | 0,204 | 0,188 | 0,395 | – |
| top-1, B2 accesa | 0,208 | 0,188 | 0,395 | – |
| nessuna, B2 accesa | 0,208 | 0,194 | 0,406 | – |

- **L’attenzione morbida vince di nuovo**: l’errore della top-1 è più alto del 27–30 % su tutte e tre le serie. Fare la media degli stati memorizzati più vicini interpola meglio che copiare il solo più vicino. Senza attenzione la previsione è la media di addestramento (NRMSE 1 su Mackey–Glass).
- **Con B2 accesa la modalità di B1 è irrilevante** (tutte e tre entro il 4 %) e tutte sono 3–27 volte peggio dell’attenzione morbida da sola: il blocco di traiettoria del §3.4 sostituisce qualunque cosa B1 abbia attenzionato.

## 4.3 Inglese a livello di carattere

![Ablazione dell’attenzione sull’inglese a livello di carattere, con il motore ottimizzato fino all’intero corpus. Varianti di Syn²Pre (colori come sopra) contro Kneser–Ney, LSTM e Transformer.](figures/attn_exp3_it.png)

| accuratezza / bpc calibrato | 2k | 8k | 32k | 128k | 391k |
|---|---|---|---|---|---|
| morbida, B2 spenta | **0,339** / 3,87 | **0,454** / **3,08** | 0,531 / **2,55** | 0,621 / 2,14 | 0,652 / 1,94 |
| esatta, B2 accesa | **0,339** / **3,81** | 0,453 / 3,19 | 0,530 / 2,59 | **0,624** / **2,11** | **0,671** / **1,93** |
| esatta, B2 spenta | 0,276 / 3,88 | 0,426 / 3,17 | 0,513 / 2,62 | 0,577 / 2,12 | 0,646 / 1,96 |
| top-1, B2 spenta | 0,325 / 4,07 | 0,445 / 3,62 | **0,534** / 3,27 | 0,617 / 2,80 | 0,650 / 2,61 |
| morbida, B2 accesa | 0,195 / 4,41 | 0,343 / 3,84 | 0,469 / 3,06 | 0,517 / 2,89 | 0,595 / 2,42 |
| nessuna, B2 accesa | 0,176 / 4,45 | 0,323 / 3,90 | 0,462 / 3,09 | 0,499 / 3,02 | 0,581 / 2,49 |
| nessuna, B2 spenta | 0,151 / 4,58 | 0,151 / 4,51 | 0,151 / 4,54 | 0,151 / 4,50 | 0,151 / 4,45 |
| Kneser–Ney | 0,367 / 3,47 | 0,512 / 2,76 | 0,588 / 2,21 | 0,644 / 1,78 | 0,697 / 1,52 |
| LSTM | 0,310 / 4,69 | 0,457 / 3,01 | 0,565 / 2,31 | 0,641 / 1,75 | 0,698 / 1,46 |
| Transformer | 0,222 / 4,11 | 0,345 / 3,54 | 0,534 / 2,62 | 0,614 / 1,83 | 0,615 / 1,79 |

Ogni variante di Syn²Pre usa l’ordine di finestra (2, 3 o 4; 3 o 4 a 391k) scelto sulla validazione; il grassetto indica il miglior valore di Syn²Pre per colonna. I valori delle baseline sono quelli della Parte 3 (bpc non calibrato).

- **Syn²Pre ora arriva all’intero corpus.** Con il motore ottimizzato, l’addestramento su tutti i 391k caratteri ha richiesto 2,1 ore su un solo core con l’ordine 3 (24 643 testimoni) e 3,3 ore con l’ordine 4 (49 395 testimoni), e su 128k caratteri 45 minuti (ordine 3) o 65 minuti (ordine 4), tutto misurato mentre altri job condividevano la CPU. Per l’implementazione di riferimento si stimano circa 40 ore per l’intero corpus (§3.8).
- **Il modo di attenzione migliore cambia con la quantità di dati.** Fino a 128k caratteri l’attenzione morbida con B2 spenta e quella esatta con B2 accesa restano entro 0,3 punti l’una dall’altra a ogni dimensione (la top-1 è altrettanto vicina a 32k). A 391k entrambe scelgono l’ordine di finestra 4, e l’attenzione esatta con B2 accesa è avanti di 1,9 punti (0,671 contro 0,652; IC appaiato al 95 % [0,8, 3,1] punti). Con così tanti dati quasi ogni contesto ha corrispondenze esatte (copertura 0,98), quindi la tabella esatta è affidabile, e B2 aggiunge un ulteriore passo di contesto esatto. La finestra conta più del modo di attenzione: con l’ordine 3 il divario era di 5 punti (0,655 contro 0,604), e l’ordine 4 fa guadagnare all’attenzione morbida 4,8 punti.
- **Rispetto alle baseline.** A 391k la migliore variante di Syn²Pre è 2,6 punti sotto Kneser–Ney (0,697) e 2,7 sotto la LSTM (0,698), e 3,0 sotto il Transformer addestrato fino a convergenza (0,701, Esperimento 9; 0,615 con il limite di tempo dell’Esperimento 3). A 128k è circa 2 punti sotto tutti e tre (Transformer 0,643 nell’Esperimento 9). Le sue probabilità restano il lato debole: 1,93 bit/carattere nel caso migliore, contro 1,45–1,52.
- **Senza attenzione** Syn²Pre restituisce le frequenze dei caratteri (0,151); B2 da sola, una catena di Markov sulle finestre memorizzate, arriva a 0,581 a 391k.

## 4.4 Memoria a lungo raggio

![Richiamo ritardato con una finestra che copre l’intervallo (w = T + 4): frazione di episodi richiamati per intero, sulle combinazioni viste in addestramento e su quelle escluse, per ogni variante di attenzione. Media di 3 semi.](figures/attn_exp4_it.png)

Qui l’ablazione cambia una conclusione della Parte 3. Lì l’esperimento a lungo raggio era stato eseguito solo in modalità live (B2 accesa), e Syn²Pre richiamava lo 0 % delle combinazioni di simboli escluse a ogni intervallo. L’ablazione mostra che quel fallimento appartiene a B2, non alla macchina:

- **L’attenzione morbida con B2 spenta richiama il 100 % delle combinazioni escluse** a T = 0, 5, 20 e 50, su 3 semi. Ogni altra variante ottiene al più il 5 % su di esse, e tutte le varianti con attenzione ottengono ancora il 100 % sulle combinazioni viste. Abbiamo confermato il risultato con il codice originale su 40 episodi esclusi (40 su 40 con B2 spenta, 0 su 40 con B2 accesa).
- **Perché l’attenzione morbida generalizza.** Un episodio escluso non coincide esattamente con nessuna finestra memorizzata, quindi l’attenzione esatta non ha nulla a cui prestare attenzione. L’attenzione morbida distribuisce il proprio peso su tutte le finestre che differiscono in una sola posizione. Ciascuna di queste prevede il proprio simbolo, ma quello corretto raccoglie il peso maggiore. Nel primo episodio escluso, ad esempio, il simbolo corretto riceve 0,50 dell’attenzione e nessun simbolo sbagliato più di 0,22. La generalizzazione è un voto pesato tra vicini prossimi. L’attenzione top-1 segue un solo vicino, spesso sbagliato, e B2 riporta la previsione sulla continuazione di un episodio memorizzato.
- **I limiti non cambiano.** La finestra deve comunque coprire l’intervallo: con finestre di 4 o 8 ogni variante è al caso. Neppure il conteggio aⁿbⁿ viene salvato: ogni variante ottiene lo 0 % sulle stringhe più lunghe di quelle viste in addestramento (con finestra 25, il 100 % entro le lunghezze di addestramento per ogni variante con attenzione).

## 4.5 Riempimento

| accuratezza di riempimento, N = 3000 (finestra di 8 token / di 5 token) | |
|---|---|
| morbida | **0,860** / 0,847 |
| top-1 | 0,858 / 0,847 |
| esatta | 0,845 / 0,847 |
| nessuna | 0,430 / 0,430 |
| modello mascherato BiLSTM / KN + regola di Bayes / modello mascherato Transformer | 0,878 / 0,876 / 0,864 |

L’attenzione morbida è di nuovo la migliore modalità di Syn²Pre, e il suo vantaggio è massimo quando le corrispondenze esatte sono rare. Con la finestra completa di 8 token a N = 300 l’attenzione morbida arriva a 0,776 contro 0,658 della corrispondenza esatta, che risponde solo al 68 % delle query. Nessuna modalità raggiunge i modelli mascherati dedicati (§3.7).

## 4.6 Correggere B2: mescolare invece di sostituire (Esperimento 10)

L’ablazione mostra perché B2 peggiora le cose: quando è accesa, il codice *sostituisce* l’attenzione B1 con la previsione di B2 (`if dst.sum(): a = dst`, §1.4). L’Esperimento 10 prova la correzione proposta nel §6.4: mescolare le due, a = (1 − β) · a_B1 + β · a_B2. β = 1 è la modalità live di riferimento e β = 0 è B2 spenta. β ∈ {0, 0,1, 0,25, 0,5, 0,75, 0,9, 1} è scelto sulla validazione insieme all’ordine della finestra, con i dati, le suddivisioni e i semi della Parte 4. La modifica è una riga nel motore ottimizzato (`experiments/exp10_b2mix.py`); se non impostata, il motore riproduce il riferimento, e β = 1 e β = 0 riproducono le previsioni live e con B2 spenta entro 10⁻¹⁵.

| compito | B2 spenta | B2 sostituisce (riferimento) | B2 mescolata |
|---|---|---|---|
| parità, attenzione morbida, N = 100 | 0,764 | 0,556 | 0,764 |
| parità, attenzione morbida, N = 1000 | 0,938 | 0,774 | 0,920 |
| automa rumoroso, attenzione morbida, N = 1000 | 0,706 | 0,688 | 0,713 |
| automa rumoroso, esatta, N = 100 | 0,661 | 0,673 | 0,681 |
| Mackey–Glass, rumore 5 %, N = 4000 (NRMSE) | 0,0679 | 0,1876 | 0,0533 |
| Lorenz-63, N = 4000 (NRMSE) | 0,0148 | 0,3950 | 0,0148 |

Le accuratezze sono medie di 3 semi, gli NRMSE medie geometriche; tutte le dimensioni e gli intervalli di confidenza appaiati sono nell’Appendice D.

- **Mescolare elimina il danno.** Sulla parità la versione mescolata è da 15 a 26 punti sopra il riferimento a N = 100–1000 (gli IC appaiati al 95 % escludono lo 0), e sulle serie caotiche l’errore a un passo torna da 2,6–27 volte peggiore al livello di B2 spenta o sotto.
- **Aiuta dove i dati sono rumorosi.** Sull’automa rumoroso guadagna fino a 2,1 punti rispetto a B2 spenta (attenzione esatta, N = 100; significativo fino a N = 3000). Su Mackey–Glass con il 5 % di rumore il suo errore è dal 10 al 22 % più basso che con B2 spenta a ogni dimensione: fare la media tra il successore di B2 e il voto corrente smussa il rumore.
- **Non aiuta su una regola deterministica o su un flusso pulito.** Sulla parità e su Lorenz-63 la validazione sceglie β vicino a 0 (sempre 0 su Lorenz-63), e i risultati mescolati coincidono con B2 spenta. Sulla parità a N = 1000 la validazione ha scelto β = 0,9 su due semi, e il risultato è 1,7 punti sotto B2 spenta.
- **Il richiamo richiede un limite, non un’ottimizzazione.** Con l’attenzione morbida, β ≤ 0,5 mantiene il 100 % sulle combinazioni mai viste a T = 5 e 20, e β ≥ 0,75 lo fa scendere allo 0 %. Gli episodi di validazione contengono solo combinazioni viste, su cui ogni β ottiene il 100 %, quindi la validazione non può trovare questo limite: la generalizzazione va protetta per costruzione, tenendo β ≤ 0,5.
- **La classifica non cambia.** B2 mescolata resta molto dietro la echo state network e il processo gaussiano sulle serie caotiche. La correzione rende B2, da dannosa che era, neutra o un po’ utile; non trasforma Syn²Pre in un buon previsore.

<div class="verdict">

**Verdetto sull’attenzione.** La softmax di Syn²Pre sulle finestre memorizzate è il meccanismo che apprende. Nella forma morbida è anche il modo migliore di usarla finché i dati sono scarsi o moderati: è la migliore o entro mezzo punto dalla migliore su ogni compito fino a 128k caratteri di testo, nettamente davanti all’attenzione esatta e alla top-1 sui dati piccoli, ed è l’unica variante che generalizza nel richiamo ritardato. L’attenzione temporale B2 per lo più le va contro: quando è accesa prevale sull’attenzione B1 e abbassa l’accuratezza, tranne in due casi in cui fornisce un passo mancante di contesto esatto: una finestra troppo corta di un passo, e il testo abbondante, dove l’attenzione esatta con B2 diventa il modo migliore. Mescolare B2 con B1 invece di sostituirla (§4.6) elimina questo danno e rende B2 un po’ utile sui dati rumorosi.

</div>

# Parte 5 — Efficienza e fattibilità su un portatile con sola CPU

Il compito chiede come Syn²Pre bilanci accuratezza, latenza e fattibilità quando l’unico hardware è la CPU di un portatile. Tutti i numeri di questa parte vengono da quella macchina: un AMD Ryzen 7 5825U (Zen 3, 8 core / 16 thread, fino a 4,5 GHz, AVX2, 16 MB di L3), 16 GB di RAM, nessuna GPU né altro acceleratore, alimentato dalla rete con il governor della CPU `performance`. Ogni misura di latenza è stata eseguita in un processo nuovo, su una macchina altrimenti inattiva, un metodo alla volta.

## 5.1 Perché l’implementazione di riferimento è lenta, e un motore equivalente che non lo è

La lettura e la profilazione del codice di riferimento mostrano che gran parte del suo costo è dovuta all’implementazione, non al metodo:

1. **Ogni nuovo testimone ricostruisce l’intera relazione.** `observations.acquire` crea una nuova `Instruction` impilando di nuovo tutte le righe (`np.vstack`), rivalida ogni valore memorizzato e copia in profondità l’intero stato della diade, compresi tutti i contrasti e il dizionario B2. Sono O(n·d) di traffico in memoria per evento, prima ancora che avvenga qualsiasi apprendimento.
2. **I simboli sono trattati come vettori one-hot densi.** L’aggiornamento di ψ e ogni query calcolano distanze su tutte le n·k·V colonne one-hot, anche se ogni posizione differisce al più in due di esse.
3. **Ogni query rianalizza B2.** Le transizioni sono memorizzate con chiavi stringa (`"u:v"`), che vengono riconvertite in interi a ogni query, e per ogni risposta si costruisce un dizionario di traccia completo.

`experiments/fastsyn.py` esegue gli stessi calcoli, passo per passo, senza questi costi aggiuntivi. Usa array preallocati, B2 come array di interi e, per i simboli, distanze e aggiornamenti di ψ sugli identificativi dei simboli, con un costo di O(n·k) per passo invece di O(n·k·V). Si trova fuori dalla distribuzione e non vi cambia nulla. **Dà le stesse risposte.** `verify_fastsyn.py` esegue fianco a fianco l’originale (attraverso lo stesso percorso di codice della console, §2.8) e il motore, in ogni condizione di attenzione, live e indipendente:

| caso | finestre memorizzate | addestramento, originale → ottimizzato | accelerazione delle query | differenza max. | stesse risposte e top-1 |
|---|---|---|---|---|---|
| parità, N = 1000, finestra 6 | 124 | 0,74 s → 0,27 s (×2,7) | ×3,7–10,4 | 2,4·10⁻¹⁵ | sì |
| automa casuale, N = 1000, finestra 3 | 44 | 0,60 s → 0,23 s (×2,6) | ×3,4–10,0 | 9,7·10⁻¹⁶ | sì |
| testo inglese, N = 2000, finestra 3 | 1 097 | 7,5 s → 0,95 s (×7,9) | ×14–75 | 9,7·10⁻¹⁴ | sì |
| Mackey–Glass, N = 500 | 500 | 0,53 s → 0,13 s (×4,1) | ×4,5–7,5 | 0 | sì |
| Lorenz-63, N = 300, finestra 2 | 300 | 0,27 s → 0,07 s (×3,6) | ×3,9–6,4 | 0 | sì |

Le differenze sono arrotondamenti in virgola mobile (0 sui dati reali, identiche bit per bit per le risposte esatte e top-1), e in ogni caso vengono risposte le stesse posizioni con la stessa previsione top-1. **Il guadagno cresce con la dimensione del modello:** su 32k caratteri di testo l’addestramento scende da 1,3 ore (§3.3) a 78–89 secondi, e le esecuzioni di richiamo con intervallo 50 da circa 4 ore a 54 minuti. Nei modi graduati il costo di addestramento resta quadratico, perché ogni aggiornamento di ψ tocca ogni finestra memorizzata, ma con una costante molto più piccola.

## 5.2 Un’ottimizzazione strutturale: addestrare senza ψ

L’Esperimento 5 ha mostrato che la plasticità dei contrasti ψ non influisce mai sull’attenzione esatta e cambia i risultati graduati al più di 1,7 punti. Senza ψ l’apprendimento è solo conteggio: una ricerca in tabella e due incrementi per evento. Su 32k caratteri di testo l’addestramento richiede allora **0,44 s invece di 78–89 s** (≈ 200× più veloce, e circa 10 000× più veloce dell’implementazione di riferimento). Le risposte esatte restano **identiche bit per bit**, come abbiamo verificato su 1 000 posizioni di test, live e indipendenti. Le risposte graduate cambierebbero come nell’Esperimento 5.

## 5.3 Latenza, memoria e parallelismo

![Accuratezza contro latenza mediana per previsione sulla CPU del portatile, un thread. Quadrati: Syn²Pre con B2 spenta; cerchi: con B2 accesa; rombi: baseline. I cerchi vuoti uniti da frecce mostrano la stessa variante nell’implementazione di riferimento e nel motore ottimizzato (stessa accuratezza, latenza minore).](figures/tradeoff_it.png)

| testo inglese, N = 32 000 (un thread) | addestramento | latenza mediana per previsione | memoria |
|---|---|---|---|
| Syn²Pre ottimizzata, attenzione morbida, B2 spenta | 89 s | 0,78 ms | 15 MB |
| Syn²Pre ottimizzata, esatta, B2 spenta | 78 s | 0,13 ms | 15 MB |
| Syn²Pre ottimizzata, attenzione morbida, B2 accesa | 87 s | 2,85 ms | 15 MB |
| Syn²Pre ottimizzata, esatta, B2 accesa | 87 s | 0,69 ms | 16 MB |
| Syn²Pre senza ψ, esatta, B2 spenta | **0,44 s** | 0,20 ms | 12 MB |
| Kneser–Ney (ordine 5) | 0,2 s | **0,09 ms** | 8 MB |
| LSTM (1,08M parametri) | 0,32 s / passo (≈ 21 min) | 0,40 ms | ≈ 290 MB |
| Transformer (0,82M parametri) | 0,51 s / passo | 3,9 ms (senza cache KV) | ≈ 590 MB |

La memoria è il picco di memoria residente sopra la base del processo, misurata dopo aver caricato librerie e dati. Le misure complete, compresi l’implementazione di riferimento, la parità e Mackey–Glass, sono nell’Appendice D.

- **Latenza.** Syn²Pre ottimizzata risponde in 0,13–0,8 ms in modalità indipendente e in 0,7–2,9 ms in modalità live: lo stesso ordine della LSTM (0,40 ms) e fino a 30 volte più veloce del Transformer senza cache chiave-valore (3,9 ms). Kneser–Ney è il più veloce. L’implementazione di riferimento era 3,6–11× più lenta sulla parità e 14–81× più lenta sul testo (Appendice D).
- **Memoria.** A Syn²Pre bastano 15 MB per 32k caratteri, contro circa 290 MB per la LSTM e 590 MB per il Transformer (la memoria di lavoro di PyTorch). Dopo Kneser–Ney è il modello appreso più leggero.
- **Thread per i modelli neurali.** PyTorch addestra più in fretta con **8 thread, uno per core fisico**: 3,4× più veloce di un thread per la LSTM e 1,6–1,9× per il Transformer. Con 16 thread (due per core, SMT) è leggermente *più lento* che con 8, perché i due thread di un core si contendono le sue unità di esecuzione. In una prima misura, presa mentre girava un altro job a un solo thread, 16 thread erano addirittura 4–10× più lenti di uno: ogni passo aspetta il thread che condivide il core con il job occupato. Su questo portatile il numero giusto di thread è quello dei core fisici, su una macchina altrimenti inattiva.
- **Query di Syn²Pre in parallelo.** Le query indipendenti distribuite su 16 processi arrivano a 78 500 previsioni esatte al secondo (6,2× un processo) e 3 700 previsioni con attenzione morbida al secondo (2,9×). Le query morbide scalano meno perché ciascuna scorre l’intera tabella dei testimoni, quindi sono limitate dalla banda di memoria del portatile più che dai suoi core.

## 5.4 Accuratezza contro latenza

La figura del §5.3 mette insieme accuratezza e latenza.
- **Parità sparsa (N = 1000).** Syn²Pre con attenzione morbida è il modello più accurato, a 0,10 ms per previsione. Con l’attenzione esatta è più accurata della LSTM e del Transformer e più veloce di entrambi (0,03 ms). Solo Kneser–Ney è più veloce, ed è leggermente meno accurato.
- **Testo inglese (32k).** Kneser–Ney è il modello più accurato e il più veloce. Syn²Pre eguaglia il Transformer in accuratezza con un quinto della sua latenza, e la LSTM è più accurata di 3 punti con una latenza simile.

## 5.5 Cosa si può fare su questo portatile

| compito | Syn²Pre di riferimento | Syn²Pre ottimizzata | senza ψ (esatta) | baseline neurali |
|---|---|---|---|---|
| addestrare su 32k caratteri di testo | 1,3 h | 78–89 s | 0,44 s | LSTM ≈ 3 min con 8 thread |
| addestrare sull’intero corpus di 391k | ≈ 40 h (estrapolate, ordine 3) | **2,1 h** (ordine 3, un core); 3,3 h con l’ordine 4 | secondi | LSTM ≈ 4 min con 8 thread (≈ 21 min con uno) |
| richiamo con una finestra di 55 token (T = 50) | ≈ 4 h per configurazione | 54 min | — | 12–37 min |
| ablazione completa dell’attenzione (144 job, 15 worker) | giorni (stima) | 2,1 h di tempo reale | — | — |

<div class="verdict">

**Verdetto.** Gran parte del costo dell’implementazione di riferimento appartiene all’implementazione, non al metodo. Un motore che calcola esattamente le stesse risposte è 3–80× più veloce. Esegue Syn²Pre sull’intero corpus di testo in due ore su un solo core del portatile, e togliere la plasticità ψ, che non ha effetto, rende l’addestramento esatto di fatto gratuito. Su questa macchina con sola CPU Syn²Pre ha allora una latenza competitiva e il minore ingombro di memoria tra i modelli appresi. I suoi limiti di accuratezza, descritti nelle Parti 3 e 4, restano invariati, dato che queste ottimizzazioni non cambiano le risposte.

</div>

# Parte 6 — Discussione

## 6.1 Mappa dei punti di forza

| proprietà della sequenza | Syn²Pre | miglior concorrente |
|---|---|---|
| memoria esatta breve, simbolica, ≤ 300 token | **la migliore**, in modo significativo, anche contro reti ottimizzate (parità: 76 % contro 50–57 % a N = 100) | Kneser–Ney a N ≥ 1000 (pareggio); LSTM ottimizzato sull’automa stocastico (+1 punto) |
| regole non lisce (parità / XOR) | **esatta** in modalità rigida; la modalità graduata aggiunge una generalizzazione utile | le reti a gradiente richiedono ≥ 10× più dati |
| apprendimento one-shot / online, una passata, nessuna ottimizzazione | **sì** | le reti richiedono epoche e arresto anticipato |
| interpretabilità (ogni risposta → testimoni) | **completa** | n-gramma: completa; reti: nessuna |
| completamento bidirezionale (riempimento) | nativo, senza riaddestramento, ma 1,4–3,6 punti meno accurato | modello mascherato BiLSTM, KN + regola di Bayes |
| contributo dei contrasti appresi ψ | nessuno misurabile (ablazione) | — |
| probabilità calibrate | scarse se grezze; **buone dopo un parametro di smussamento** sui dati a stati finiti; sotto Kneser–Ney sul testo | Kneser–Ney, LSTM |
| dinamiche reali lisce | debole: errore 10–1000× più alto, 65–500× anche con target Δ | ESN, GP |
| previsione a più passi | circa 2 tempi di Lyapunov | ESN 8,8 |
| modo di attenzione | attenzione morbida migliore con pochi dati; B2 accesa vi si sostituisce, a meno che non venga mescolata con B1 (§4.6) | — |
| dati grandi (> 10⁴ finestre) | riferimento: impraticabile (≈ 40 h per 391k caratteri); motore ottimizzato: 2,1 h; senza ψ (esatta): secondi | Kneser–Ney (1 s), LSTM (≈ 4 min con 8 thread) |
| latenza e memoria sulla CPU di un portatile | 0,03–0,8 ms per previsione, 15 MB a 32k caratteri | Kneser–Ney 0,09 ms / 8 MB; LSTM 0,4 ms / 290 MB; Transformer 3,9 ms / 590 MB |
| dipendenze più lunghe della finestra | **impossibile** | Transformer, LSTM |
| generalizzazione a combinazioni mai viste | **sì** con attenzione morbida e B2 spenta (richiamo: 100 % sulle escluse), nessuna con B2 accesa | Transformer (copia) |
| generalizzazione a lunghezze mai viste | **nessuna** | LSTM (conteggio) |

## 6.2 Interpretazione

Ogni risultato si può prevedere da un solo fatto: **Syn²Pre è un’attenzione sulle proprie finestre memorizzate, con i conteggi come prior, più una tabella di transizioni a un passo.** L’attenzione morbida le permette di votare tra vicini prossimi, ed è da lì che viene la sua generalizzazione (parità, richiamo sulle combinazioni escluse); l’attenzione esatta la riduce a una tabella di ricerca; e B2, quando è accesa, sostituisce l’attenzione con il successore registrato dello stato precedente. I suoi errori hanno due fonti, che spiegano tutti e quattro gli esperimenti:

- La **copertura** (questa finestra esatta, o una vicina, è già stata vista?) domina sui dati simbolici:
    - con pochi contesti distinti il problema è risolto dopo poche centinaia di token — Esperimento 1;
    - con molti contesti distinti non lo è — Esperimento 3;
    - con contesti che crescono esponenzialmente con la lunghezza della dipendenza non lo è mai — Esperimento 4.
- La **densità** (quanto è vicino il punto memorizzato più prossimo?) domina sui dati reali — Esperimento 2.

I metodi concorrenti hanno tutti qualcosa che a Syn²Pre manca:
- smussamento e back-off (Kneser–Ney);
- feature e stato appresi (LSTM);
- indirizzamento per contenuto (Transformer);
- un prior dinamico (ESN, NVAR);
- una vera posteriore di regressione (GP).

## 6.3 Minacce alla validità

- **Calcolo.** Tutti i modelli sono stati addestrati su CPU, e i modelli neurali sono piccoli (≤ 1,1M parametri). Nell’Esperimento 3 il Transformer a 128k e 391k caratteri si è fermato su un limite di 25 minuti; l’Esperimento 9 riaddestra fino a convergenza ogni esecuzione limitata (§3.10), quindi il confronto sul testo non sottostima più i modelli neurali. Reti più grandi, che un portatile non può addestrare in tempi ragionevoli, farebbero probabilmente ancora meglio sull’intero corpus; ciò non tocca le conclusioni con pochi dati.
- **Variabilità tra esecuzioni dei modelli neurali.** Negli Esperimenti 1–4 e 6 i modelli neurali sono stati addestrati su più thread con un budget di tempo, il che non è riproducibile bit per bit: ripetere l’Esperimento 1 ha cambiato l’accuratezza del Transformer sulla parità a N = 10 000 da 0,895 a 0,856. L’Esperimento 8 elimina il problema per i confronti con pochi dati su cui poggia l’affermazione positiva principale: addestra in modo deterministico, e due esecuzioni sono risultate identiche bit per bit. Le conclusioni degli altri esperimenti dipendono da differenze grandi o strutturali che questa variabilità non può spiegare.
- **Famiglia di calibrazione.** Tutti i modelli ricevono la stessa interpolazione a un parametro. Una calibrazione più ricca (per esempio un back-off alla Kneser–Ney per Syn²Pre) potrebbe aiutarla ancora, ma non valuterebbe più la macchina così come è distribuita.
- **Semi.** L’Esperimento 3 usa un’unica suddivisione del corpus; i suoi intervalli riflettono solo il campionamento sulle posizioni di test.
- **Finestra a 391k.** Sull’intero corpus sono stati eseguiti gli ordini di finestra 3 e 4; l’ordine 5 (circa 6 ore in più) no. L’ordine 4 ha migliorato ogni variante con attenzione, quindi una finestra più lunga potrebbe ridurre ancora il divario da Kneser–Ney.
- **Misure di latenza.** Sono state prese su un solo portatile, con una politica di clock fissa (governor `performance`) e con alimentazione di rete; i tempi assoluti saranno diversi su altre macchine, ma i rapporti tra i metodi dovrebbero valere su CPU simili. La memoria indicata è il picco di memoria residente sopra una base presa dopo il caricamento delle librerie.
- **Motore ottimizzato.** Tutti i risultati della Parte 4 vengono dalla reimplementazione, verificata equivalente sui casi del §2.8 (punto 7) ma non confrontata in modo esaustivo su ogni esecuzione; i controlli a campione con l’originale (§4.4) coincidono esattamente.
- **Corpus.** Il corpus inglese è prosa tecnica, più ripetitiva di un testo letterario; ciò favorisce i metodi che memorizzano.
- **Riempimento.** La larghezza della finestra di Syn²Pre è una nostra scelta, non ottimizzata sulla validazione; sono riportate entrambe le larghezze, e nessuna delle due raggiunge le baseline.
- **Compiti a finestra lunga.** Nell’Esperimento 4 i modelli neurali ricevono la loss solo sulle posizioni valutate, e gli episodi di Syn²Pre sono riempiti con simboli di inizio (una scelta del nostro adattatore).
- **Esperimento 11.** La sequenza reale è una sola abitazione con una sola suddivisione cronologica, quindi i suoi intervalli riflettono solo il campionamento sulle ore di test. Le finestre di addestramento finiscono in inverno e il test è in primavera, il che favorisce i metodi che copiano il livello attuale. Le maschere seguono il disegno del riscontro. La finestra, fissata prima a 7 posizioni, è stata poi scelta in validazione in un emendamento (h = 2–24 ore visibili), che non ha cambiato nessuna conclusione. La verifica controllata ha mostrato che il 100 % atteso su B vale solo se le finestre di addestramento hanno lo stesso allineamento delle coppie del test (§3.11).

## 6.4 Possibili miglioramenti suggeriti dagli esperimenti

1. **Back-off e smussamento dentro la macchina.** Un solo peso di interpolazione globale rende già competitive le probabilità di Syn²Pre sui dati a stati finiti. Un back-off alla Kneser–Ney tra ordini di finestra affronterebbe anche la copertura sul testo.
2. **Mescolare invece di sostituire nella diade.** Provato in questo studio (§4.6): mescolare la previsione di B2 con l’attenzione B1, con il peso β scelto sulla validazione, elimina il danno di B2 (fino a 26 punti sulla parità, da 2,6 a 27 volte l’errore sulle serie caotiche) e la rende un po’ utile sui dati rumorosi. Il richiamo ritardato mantiene la sua generalizzazione solo con β ≤ 0,5, un limite che la validazione sulle combinazioni viste non può trovare, quindi il peso va limitato per costruzione.
3. **Strutture dati incrementali.** Fatto in questo studio (§5.1): array preallocati, B2 a interi e distanze sugli identificativi dei simboli danno le stesse risposte 3–80× più in fretta. Hashing per le corrispondenze esatte e vicini approssimati (per esempio KD-tree) per l’attenzione morbida eliminerebbero la scansione lineare residua per query.
4. **Regressione lineare locale** invece di una media pesata nella modalità graduata, per avvicinarsi all’accuratezza di GP/NVAR sui flussi.
5. **Togliere ψ.** Non ha effetto misurabile (Esperimento 5), e senza di essa l’addestramento esatto diventa un aggiornamento a tempo costante (§5.2).

# Conclusione

Syn²Pre è una memoria associativa online, esatta e trasparente su finestre di ordine fisso, e la sua legge di inferenza è un’attenzione softmax su quelle finestre memorizzate. È quell’attenzione che apprende. L’attenzione morbida, che permette alla macchina di votare tra vicini prossimi, è il suo modo migliore: su una piccola regola deterministica a stati finiti è il metodo più accurato tra quelli provati, con margini significativi su Kneser–Ney, LSTM e Transformer, comprese reti ottimizzate e riproducibili. Con B2 spenta generalizza anche il richiamo ritardato a combinazioni di simboli mai viste. L’attenzione temporale B2 per lo più le va contro: quando è accesa sostituisce l’attenzione B1 con il successore registrato dello stato precedente, il che è giusto per le ricorrenze esatte e sbagliato quasi ovunque altrove. Mescolare le due invece, una modifica di una riga, elimina quel danno e rende B2 un po’ utile sui dati rumorosi. La plasticità dei contrasti ψ non ha effetto misurabile.

I metodi standard vincono non appena i dati sono continui, grandi e ad alta entropia, o richiedono memoria oltre la finestra. Il reservoir computing e i processi gaussiani sono più accurati di ordini di grandezza sulle serie caotiche, e n-grammi, LSTM e un Transformer addestrato a fondo restano avanti sul testo anche quando Syn²Pre è addestrata sull’intero corpus.

Su un portatile con sola CPU il quadro è migliore di quanto suggerisca l’implementazione di riferimento. Un motore che dà le stesse risposte è fino a 80× più veloce e addestra Syn²Pre sull’intero corpus di testo in due ore su un solo core. Senza ψ l’addestramento esatto è di fatto gratuito. La sua latenza è allora paragonabile a quella di una LSTM e il suo ingombro di memoria è il più piccolo tra i modelli appresi. Syn²Pre è praticabile su hardware modesto; dove non è accurata, la causa è il suo bias induttivo, non il suo costo.

L’esperimento chiesto nel riscontro conferma questo quadro su una sequenza reale. Vedere entrambi i lati di un buco vale molto più di altro passato (errore più basso di un quarto o un terzo). Un unico stato congelato di LF3 risponde a ogni tipo di domanda, una comodità pratica reale. Ma sulla domanda elettrica oraria di un’abitazione i metodi di riferimento semplici sono più accurati a ogni dimensione provata.

# Bibliografia

- Barak, B., Edelman, B., Goel, S., Kakade, S., Malach, E., Zhang, C. (2022). Hidden progress in deep learning: SGD learns parities near the computational limit. *NeurIPS*.
- Chen, S. F., Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech & Language* 13(4).
- Delétang, G. et al. (2023). Neural networks and the Chomsky hierarchy. *ICLR*.
- Gauthier, D. J., Bollt, E., Griffith, A., Barbosa, W. A. S. (2021). Next generation reservoir computing. *Nature Communications* 12, 5564.
- Hebrail, G., Berard, A. (2006). Individual household electric power consumption [data set]. UCI Machine Learning Repository, doi:10.24432/C58K54. Licenza CC BY 4.0; usato nell’Esperimento 11, mediato in valori orari (`experiments/prep_household.py`).
- Gers, F. A., Schmidhuber, J. (2001). LSTM recurrent networks learn simple context-free and context-sensitive languages. *IEEE Trans. Neural Networks* 12(6).
- Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. *Neural Computation* 9(8).
- Jaeger, H. (2001). The "echo state" approach to analysing and training recurrent neural networks. GMD Report 148.
- Jang, J.-S. R. (1993). ANFIS: adaptive-network-based fuzzy inference system. *IEEE Trans. SMC* 23(3).
- Kneser, R., Ney, H. (1995). Improved backing-off for m-gram language modeling. *ICASSP*.
- Lorenz, E. N. (1963). Deterministic nonperiodic flow. *J. Atmospheric Sciences* 20.
- Lukoševičius, M. (2012). A practical guide to applying echo state networks. In *Neural Networks: Tricks of the Trade*, Springer.
- Mackey, M. C., Glass, L. (1977). Oscillation and chaos in physiological control systems. *Science* 197.
- Nadaraya, E. A. (1964). On estimating regression. *Theory of Probability and its Applications* 9; Watson, G. S. (1964). Smooth regression analysis. *Sankhyā A* 26.
- Pathak, J., Hunt, B., Girvan, M., Lu, Z., Ott, E. (2018). Model-free prediction of large spatiotemporally chaotic systems from data: a reservoir computing approach. *Physical Review Letters* 120.
- Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
- Vlachas, P. R. et al. (2020). Backpropagation algorithms and reservoir computing in recurrent neural networks for the forecasting of complex spatiotemporal dynamics. *Neural Networks* 126.
- Caianiello, P. (2026). Syn²Pre Core 3 LF3 — implementazione di riferimento e documentazione (`LF3_README.md`, `CORE03_README.md`, `TECHNICAL_MANUAL.md`).

# Appendice A — Riproducibilità

Tutto si può rigenerare con un solo comando dalla radice del progetto: `bash run_all.sh` (circa 27 ore su 16 thread), oppure `bash run_all.sh quick` (circa 7 ore, riusando i risultati lenti degli Esperimenti 3 e 4). Le versioni esatte dei pacchetti sono fissate in `requirements.txt`, e `experiments/README.md` associa ogni script alla sezione di questo report che produce. `experiments/audit_report.py` ricalcola dai file dei risultati i 237 numeri delle tabelle del testo principale della versione inglese e li confronta con il documento (0 incongruenze); `experiments/audit_attention.py` fa lo stesso per tabelle e numeri principali delle Parti 4–5 e dell’Esperimento 11 con il suo emendamento (§3.11), e confronta ogni tabella e i numeri di ogni sezione di questo report con la versione inglese (543 controlli, 0 incongruenze). I singoli passi sono:

```
cd experiments
PY=../../machine_learning/bin/python               # l’ambiente virtuale del corso
OPENBLAS_NUM_THREADS=1 $PY exp1_finite_state.py     # ~1 h su 16 thread
OPENBLAS_NUM_THREADS=1 $PY exp2_chaos.py            # ~1,5 h
$PY exp2_nvar_vpt.py                                # NVAR con ridge scelto in corsa libera (2 min)
OPENBLAS_NUM_THREADS=1 $PY exp3_text.py             # diverse ore (domina Syn²Pre a 32k)
OPENBLAS_NUM_THREADS=1 $PY exp4_long_range.py       # molte ore (dominano le finestre T=50)
OPENBLAS_NUM_THREADS=1 $PY exp1_v2.py               # revisione: ordini per variante, calibrazione (~1,5 h)
OPENBLAS_NUM_THREADS=1 $PY exp2_v2.py               # revisione: Syn2Pre-Δ, selezione uniforme (~45 min)
OPENBLAS_NUM_THREADS=1 $PY exp3_v2.py               # revisione: previsioni salvate per N <= 32k (~2,5 h)
$PY verify_wrapper.py                               # wrapper contro la console reale: differenza max 0,0
OPENBLAS_NUM_THREADS=1 $PY exp8_tuning.py repro      # controllo di determinismo (stesso job due volte)
OPENBLAS_NUM_THREADS=1 $PY exp8_tuning.py            # baseline neurali ottimizzate per l’Esp. 1 (~1 h)
OPENBLAS_NUM_THREADS=1 $PY exp5_ablation.py          # ablazione ψ / B2 (~5 min)
OPENBLAS_NUM_THREADS=1 $PY exp6_infill.py            # riempimento (~5 min)
OPENBLAS_NUM_THREADS=1 $PY exp7_timing.py            # tempi, da eseguire DA SOLO a macchina inattiva (~40 min)
$PY verify_fastsyn.py                                # motore ottimizzato contro l’originale (~10 min)
$PY exp_attention.py                                # ablazione dell’attenzione, 144 job su 15 worker (~2,1 h)
$PY exp_latency.py                                  # latenza / memoria / throughput, DA SOLO a macchina inattiva (~30 min)
$PY exp10_b2mix.py                                  # Esp. 10: B2 mescolata con B1 invece di sostituirla (~1 h su 6 worker)
$PY exp9_neural_text.py                             # Esp. 9: baseline neurali sul testo senza limite di tempo (8 thread, ~3 h)
LANG_REPORT=it $PY analysis_b2mix.py                # tabelle degli Esp. 9-10 (results_extra_it.md)
$PY -I prep_household.py household.zip             # dati dell’Esp. 11: consumi domestici UCI (zip da 20,6 MB, sha256 verificato) -> data/household_hourly.csv
$PY exp11_two_sided.py all                         # Esp. 11: verifica sui bit + elettricità, un processo nuovo a 1 thread per prova (~10 min)
LANG_REPORT=it $PY analysis_exp11.py               # tabelle e figure dell’Esp. 11 (results_exp11_it.md)
$PY exp11b_window.py all                           # emendamento all’Esp. 11: finestra scelta in validazione, h = 2..24 (~50 min)
LANG_REPORT=it $PY analysis_exp11b.py              # sue tabelle e figura (results_exp11b_it.md)
$PY exp11c_detail.py all                           # Esp. 11: un dettaglio del codice originale cambiato in memoria, risposte identiche, tempi (~25 min)
EXTRA=1 $PY analysis_attn.py                        # figure e tabelle delle Parti 4-5 (inglese)
LANG_REPORT=it EXTRA=1 $PY analysis_attn.py         # le stesse in italiano (*_it.png, results_attention_it.md)
$PY diagram.py                                      # figures/architecture.png
$PY plots.py                                        # figures/ e results_tables.md
FIG_LANG=it $PY plots.py; FIG_LANG=it $PY diagram.py   # versioni italiane delle figure (*_it.png)
$PY audit_attention.py                              # controllo delle Parti 4-5 e del report italiano
bash ../report_build/build.sh it                    # REPORT_it.pdf da REPORT_it.md
```

| file | contenuto |
|---|---|
| `experiments/syn2pre_wrapper.py` | pilota fedele del pacchetto Syn²Pre non modificato |
| `experiments/baselines.py` | Kneser–Ney, LSTM, Transformer, ESN, NVAR, regressore LSTM |
| `experiments/exp1…exp4*.py` | i quattro esperimenti (v1) |
| `experiments/exp1_v2.py`, `exp2_v2.py`, `exp3_v2.py` | le esecuzioni di revisione (Appendice C) |
| `experiments/calib.py`, `analysis_v2.py` | calibrazione, bootstrap a blocchi, intervalli di Wilson, figure e tabelle v2 |
| `experiments/results/*.json` | risultati grezzi (per seme e per modello) |
| `experiments/logs/*.log` | log di avanzamento; `from_logs.py` ricostruisce da essi i risultati se un’esecuzione si interrompe |
| `experiments/fastsyn.py` | motore Syn²Pre ottimizzato, stesse risposte dell’originale (§5.1) |
| `experiments/verify_fastsyn.py`, `results/verify_fastsyn.json` | prova di equivalenza del motore con l’originale |
| `experiments/exp_attention.py`, `results/attn/*.json` | ablazione dell’attenzione (Parte 4) |
| `experiments/exp_latency.py`, `results/exp_latency.json` | latenza, memoria e throughput sulla CPU del portatile (Parte 5) |
| `experiments/analysis_attn.py` | figure e tabelle delle Parti 4–5 |
| `experiments/exp9_neural_text.py`, `exp10_b2mix.py`, `analysis_b2mix.py` | Esperimenti 9 (baseline neurali sul testo senza limite di tempo) e 10 (B2 mescolata), e le loro tabelle |
| `results_tables.md` | tutte le tabelle della Parte 3 (anche Appendice B) |
| `results_attention_it.md` | tutte le tabelle delle Parti 4–5 (anche Appendice D) |

# Appendice B — Tabelle complete dei risultati

Le tabelle di questa appendice sono generate automaticamente da `experiments/plots.py` e mantengono le intestazioni in inglese (*accuracy* = accuratezza, *calibrated log-loss* = log-loss calibrata, *seed* = seme, *mean of 3 seeds* = media di 3 semi).

<!-- TABLES -->

### Exp. 1 — parity: accuracy ± 95 % CI half-width / calibrated log-loss (nats); mean of 3 seeds

| model | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Bayes optimum | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 |
| Kneser–Ney n-gram | 0.528 ±0.017 / 0.68 | 0.823 ±0.023 / 0.41 | 0.908 ±0.019 / 0.29 | 0.941 ±0.008 / 0.23 | 0.945 ±0.005 / 0.22 |
| LSTM | 0.567 ±0.017 / 0.69 | 0.613 ±0.016 / 0.66 | 0.812 ±0.021 / 0.47 | 0.897 ±0.011 / 0.31 | 0.936 ±0.006 / 0.24 |
| Transformer | 0.499 ±0.012 / 0.69 | 0.590 ±0.016 / 0.65 | 0.876 ±0.009 / 0.35 | 0.870 ±0.011 / 0.35 | 0.856 ±0.012 / 0.37 |
| Syn²Pre (hard, live) | 0.690 ±0.017 / 0.51 | 0.877 ±0.012 / 0.31 | 0.912 ±0.017 / 0.31 | 0.940 ±0.008 / 0.25 | 0.945 ±0.005 / 0.22 |
| Syn²Pre (hard, independent) | 0.689 ±0.017 / 0.51 | 0.878 ±0.012 / 0.31 | 0.921 ±0.014 / 0.27 | 0.943 ±0.006 / 0.23 | 0.945 ±0.005 / 0.22 |
| Syn²Pre (graded, live) | 0.556 ±0.019 / 0.69 | 0.644 ±0.021 / 0.66 | 0.774 ±0.021 / 0.55 | 0.900 ±0.010 / 0.34 | 0.940 ±0.006 / 0.23 |
| Syn²Pre (graded, independent) | 0.764 ±0.015 / 0.49 | 0.910 ±0.009 / 0.29 | 0.938 ±0.008 / 0.27 | 0.945 ±0.005 / 0.23 | 0.945 ±0.005 / 0.22 |

### Exp. 1 — parity: Syn²Pre selected order per seed · tuned λ per seed · uncalibrated log-loss

| variant | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre (hard, live) | 7/7/7 · λ 0.2/0.1/0.2 · raw 0.74 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.62 | 6/6/7 · λ 0.1/0.1/0.1 · raw 0.66 | 6/6/7 · λ 0.03/0.03/0.1 · raw 0.37 | 6/6/7 · λ 0.03/0.003/0.03 · raw 0.24 |
| Syn²Pre (hard, independent) | 7/7/7 · λ 0.2/0.1/0.2 · raw 0.75 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.62 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.54 | 7/7/7 · λ 0.03/0.03/0.1 · raw 0.32 | 7/7/7 · λ 0.03/0.003/0.03 · raw 0.23 |
| Syn²Pre (graded, live) | 5/5/4 · λ 0.7/0.7/0.7 · raw 1.92 | 7/7/6 · λ 0.5/0.7/0.7 · raw 2.92 | 6/6/6 · λ 0.3/0.3/0.5 · raw 1.64 | 6/6/6 · λ 0.1/0.03/0.2 · raw 0.52 | 6/6/6 · λ 0.03/0.003/0.03 · raw 0.25 |
| Syn²Pre (graded, independent) | 7/7/7 · λ 0.2/0.1/0.3 · raw 0.62 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.39 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.34 | 7/7/7 · λ 0.03/0.03/0.1 · raw 0.26 | 7/7/7 · λ 0.01/0.0001/0.03 · raw 0.22 |

### Exp. 1 — parity: paired differences, accuracy / calibrated log-loss (bold = 95 % CI excludes 0)

| comparison | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre hard live − Kneser–Ney n-gram | **+0.162** / **-0.167** | **+0.053** / **-0.099** | +0.004 / **+0.021** | **-0.001** / **+0.016** | -0.000 / **+0.002** |
| Syn²Pre hard live − LSTM | **+0.123** / **-0.180** | **+0.264** / **-0.352** | **+0.099** / **-0.157** | **+0.043** / **-0.063** | **+0.009** / **-0.020** |
| Syn²Pre hard live − Transformer | **+0.192** / **-0.185** | **+0.287** / **-0.339** | **+0.035** / -0.040 | **+0.070** / **-0.099** | **+0.089** / **-0.152** |

### Exp. 1 — pfa: accuracy ± 95 % CI half-width / calibrated log-loss (nats); mean of 3 seeds

| model | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Bayes optimum | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 |
| Kneser–Ney n-gram | 0.669 ±0.011 / 0.77 | 0.679 ±0.011 / 0.65 | 0.707 ±0.010 / 0.62 | 0.724 ±0.010 / 0.57 | 0.726 ±0.011 / 0.56 |
| LSTM | 0.631 ±0.010 / 0.84 | 0.693 ±0.010 / 0.65 | 0.712 ±0.010 / 0.59 | 0.729 ±0.009 / 0.56 | 0.734 ±0.009 / 0.55 |
| Transformer | 0.491 ±0.012 / 1.14 | 0.629 ±0.011 / 0.80 | 0.708 ±0.010 / 0.62 | 0.725 ±0.010 / 0.56 | 0.733 ±0.009 / 0.55 |
| Syn²Pre (hard, live) | 0.673 ±0.010 / 0.81 | 0.697 ±0.010 / 0.67 | 0.706 ±0.011 / 0.64 | 0.722 ±0.011 / 0.58 | 0.730 ±0.010 / 0.56 |
| Syn²Pre (hard, independent) | 0.661 ±0.010 / 0.82 | 0.693 ±0.010 / 0.67 | 0.704 ±0.011 / 0.64 | 0.721 ±0.011 / 0.58 | 0.730 ±0.010 / 0.56 |
| Syn²Pre (graded, live) | 0.639 ±0.011 / 0.87 | 0.676 ±0.012 / 0.72 | 0.688 ±0.012 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.011 / 0.57 |
| Syn²Pre (graded, independent) | 0.678 ±0.011 / 0.80 | 0.695 ±0.010 / 0.66 | 0.706 ±0.011 / 0.63 | 0.721 ±0.011 / 0.58 | 0.731 ±0.010 / 0.57 |

### Exp. 1 — pfa: Syn²Pre selected order per seed · tuned λ per seed · uncalibrated log-loss

| variant | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre (hard, live) | 2/2/1 · λ 0.1/0.1/0.2 · raw 1.10 | 2/2/2 · λ 0.03/0.01/0.03 · raw 0.74 | 2/3/2 · λ 0.03/0.01/0.03 · raw 0.68 | 2/4/3 · λ 0.0001/0.003/0.01 · raw 0.59 | 2/5/4 · λ 0.0001/0.003/0.003 · raw 0.57 |
| Syn²Pre (hard, independent) | 3/3/2 · λ 0.1/0.1/0.2 · raw 1.08 | 3/3/3 · λ 0.03/0.01/0.03 · raw 0.72 | 3/4/3 · λ 0.03/0.01/0.03 · raw 0.68 | 3/5/4 · λ 0.0001/0.003/0.01 · raw 0.59 | 3/6/5 · λ 0.0001/0.003/0.003 · raw 0.57 |
| Syn²Pre (graded, live) | 1/2/1 · λ 0.03/0.1/0.2 · raw 1.03 | 1/2/2 · λ 0.01/0.01/0.03 · raw 0.75 | 1/3/2 · λ 0.0001/0.01/0.03 · raw 0.73 | 2/4/3 · λ 0.0001/0.01/0.01 · raw 0.61 | 2/4/3 · λ 0.0001/0.0001/0.003 · raw 0.57 |
| Syn²Pre (graded, independent) | 3/3/2 · λ 0.03/0.03/0.01 · raw 0.86 | 3/3/3 · λ 0.03/0.0001/0.001 · raw 0.67 | 3/4/3 · λ 0.0001/0.003/0.003 · raw 0.63 | 3/5/4 · λ 0.0001/0.003/0.001 · raw 0.58 | 4/6/5 · λ 0.0001/0.001/0.003 · raw 0.57 |

### Exp. 1 — pfa: paired differences, accuracy / calibrated log-loss (bold = 95 % CI excludes 0)

| comparison | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre hard live − Kneser–Ney n-gram | +0.004 / **+0.037** | **+0.017** / **+0.018** | -0.000 / **+0.019** | -0.002 / **+0.007** | **+0.004** / +0.002 |
| Syn²Pre hard live − LSTM | **+0.041** / **-0.033** | +0.004 / **+0.025** | -0.006 / **+0.052** | **-0.007** / **+0.025** | -0.004 / **+0.018** |
| Syn²Pre hard live − Transformer | **+0.182** / **-0.330** | **+0.068** / **-0.132** | -0.002 / **+0.024** | -0.004 / **+0.019** | -0.003 / **+0.017** |

### Exp. 2 — mackey_glass (noise 0.0): one-step NRMSE

| model | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|
| Syn²Pre (independent) | 0.1181 | 0.0596 | 0.0439 | 0.0289 | 0.0193 |
| Syn²Pre (live) | 0.4102 | 0.2645 | 0.4265 | 0.2876 | 0.2453 |
| Syn²Pre-Δ (independent) | 0.1105 | 0.0602 | 0.0442 | 0.0272 | 0.0177 |
| Syn²Pre-Δ (live) | 0.3390 | 0.2663 | 0.3562 | 0.3256 | 0.1782 |
| Gaussian process | 0.0281 | 0.0095 | 0.0064 | 0.0028 | 0.0020 |
| Echo state network | 0.0268 | 0.0071 | 0.0021 | 1.9e-04 | 1.5e-04 |
| NVAR (poly ridge) | 0.0291 | 0.0251 | 0.0244 | 0.0227 | 0.0224 |
| LSTM | 0.0312 | 0.0228 | 0.0155 | 0.0119 | 0.0101 |
| Persistence | 0.8215 | 0.8215 | 0.8215 | 0.8215 | 0.8215 |

### Exp. 2 — mackey_glass (noise 0.05): one-step NRMSE

| model | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|
| Syn²Pre (independent) | 0.1355 | 0.0941 | 0.0826 | 0.0727 | 0.0680 |
| Syn²Pre (live) | 0.3667 | 0.2806 | 0.3336 | 0.1917 | 0.1903 |
| Syn²Pre-Δ (independent) | 0.1350 | 0.1033 | 0.0915 | 0.0786 | 0.0729 |
| Syn²Pre-Δ (live) | 0.2854 | 0.2309 | 0.3726 | 0.2020 | 0.1896 |
| Gaussian process | 0.0719 | 0.0690 | 0.0665 | 0.0638 | 0.0562 |
| Echo state network | 0.0840 | 0.0505 | 0.0343 | 0.0288 | 0.0235 |
| NVAR (poly ridge) | 0.0801 | 0.0737 | 0.0702 | 0.0674 | 0.0664 |
| LSTM | 0.0783 | 0.0693 | 0.0652 | 0.0628 | 0.0607 |
| Persistence | 0.8210 | 0.8210 | 0.8210 | 0.8210 | 0.8210 |

### Exp. 2 — lorenz (noise 0.0): one-step NRMSE / valid prediction time ± 95 % CI half-width (Lyapunov times)

| model | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|
| Syn²Pre (independent) | 0.0968 / 0.9 ±0.2 | 0.0496 / 1.0 ±0.9 | 0.0388 / 1.4 ±0.8 | 0.0230 / 2.0 ±0.2 | 0.0149 / 2.2 ±1.0 |
| Syn²Pre (live) | 0.3819 | 0.4554 | 0.4781 | 0.3837 | 0.3275 |
| Syn²Pre-Δ (independent) | 0.0298 / 1.0 ±0.7 | 0.0148 / 1.2 ±1.2 | 0.0117 / 1.3 ±0.8 | 0.0074 / 1.6 ±0.2 | 0.0050 / 2.0 ±0.8 |
| Syn²Pre-Δ (live) | 0.0733 | 0.0880 | 0.0860 | 0.0817 | 0.0786 |
| Gaussian process | 2.1e-04 / 5.1 ±1.5 | 2.1e-05 / 5.9 ±1.0 | 1.6e-05 / 6.1 ±0.8 | 1.2e-05 / 6.3 ±0.5 | 9.8e-06 / 6.5 ±0.9 |
| Echo state network | 0.0054 / 2.5 ±2.6 | 6.8e-05 / 5.1 ±3.5 | 2.1e-05 / 7.4 ±2.6 | 7.4e-06 / 8.2 ±0.4 | 1.7e-06 / 8.8 ±0.2 |
| NVAR | 2.3e-04 / 5.2 ±1.0 | 8.5e-05 / 5.0 ±1.8 | 8.4e-05 / 5.5 ±1.0 | 7.8e-05 / 5.4 ±0.4 | 7.6e-05 / 5.5 ±0.6 |
| LSTM | 0.0210 / 1.2 ±0.8 | 0.0026 / 2.5 ±1.2 | 0.0015 / 3.4 ±0.9 | 6.9e-04 / 3.8 ±1.0 | 0.0039 / 1.5 ±0.6 |
| Persistence | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 |

### Exp. 3 — character-level English, N ≤ 32k: accuracy [95 % CI], bpc and expected calibration error (ECE)

All models: calibrated value (uncalibrated in brackets); λ = validation-tuned interpolation weight with the training unigram. ★ = Syn²Pre order chosen on validation.

| model | N | accuracy [95 % CI] | bpc | ECE | coverage | λ |
|---|---|---|---|---|---|---|
| Kneser–Ney n-gram | 2000 | 0.367 [0.342, 0.392] | 3.44 (3.47) | 0.084 (0.106) | 1.00 | 0.1 |
| LSTM | 2000 | 0.310 [0.287, 0.333] | 3.87 (4.69) | 0.068 (0.293) | 1.00 | 0.5 |
| Transformer | 2000 | 0.222 [0.202, 0.239] | 4.02 (4.11) | 0.055 (0.122) | 1.00 | 0.3 |
| Syn²Pre graded, live, k=2 | 2000 | 0.195 [0.173, 0.214] | 4.41 (12.45) | 0.041 (0.457) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=2 | 2000 | 0.303 [0.278, 0.328] | 3.82 (7.42) | 0.054 (0.242) | 0.90 | 0.5 |
| Syn²Pre hard, live, k=2 ★ | 2000 | 0.339 [0.312, 0.365] | 3.81 (8.75) | 0.052 (0.332) | 0.90 | 0.5 |
| Syn²Pre graded, live, k=3 | 2000 | 0.152 [0.131, 0.172] | 4.50 (14.63) | 0.021 (0.620) | 1.00 | 0.9 |
| Syn²Pre hard, indep, k=3 | 2000 | 0.276 [0.251, 0.302] | 3.88 (7.19) | 0.022 (0.245) | 0.59 | 0.5 |
| Syn²Pre hard, live, k=3 | 2000 | 0.278 [0.253, 0.304] | 3.90 (7.51) | 0.019 (0.274) | 0.59 | 0.5 |
| Syn²Pre graded, live, k=4 | 2000 | 0.144 [0.123, 0.164] | 4.49 (15.05) | 0.030 (0.664) | 1.00 | 0.9 |
| Syn²Pre hard, indep, k=4 | 2000 | 0.197 [0.176, 0.221] | 4.12 (6.24) | 0.035 (0.186) | 0.34 | 0.5 |
| Syn²Pre hard, live, k=4 | 2000 | 0.198 [0.176, 0.220] | 4.12 (6.33) | 0.039 (0.196) | 0.34 | 0.5 |
| Kneser–Ney n-gram | 8000 | 0.512 [0.482, 0.540] | 2.74 (2.76) | 0.031 (0.054) | 1.00 | 0.1 |
| LSTM | 8000 | 0.457 [0.432, 0.484] | 2.97 (3.01) | 0.049 (0.075) | 1.00 | 0.2 |
| Transformer | 8000 | 0.345 [0.320, 0.368] | 3.44 (3.54) | 0.070 (0.148) | 1.00 | 0.3 |
| Syn²Pre graded, live, k=2 | 8000 | 0.343 [0.316, 0.372] | 3.84 (8.50) | 0.111 (0.282) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=2 | 8000 | 0.368 [0.345, 0.393] | 3.35 (4.61) | 0.049 (0.153) | 0.95 | 0.3 |
| Syn²Pre hard, live, k=2 | 8000 | 0.463 [0.437, 0.491] | 3.17 (5.89) | 0.104 (0.213) | 0.95 | 0.5 |
| Syn²Pre graded, live, k=3 | 8000 | 0.278 [0.253, 0.307] | 4.11 (11.38) | 0.057 (0.455) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=3 | 8000 | 0.426 [0.398, 0.455] | 3.17 (5.50) | 0.063 (0.196) | 0.82 | 0.3 |
| Syn²Pre hard, live, k=3 ★ | 8000 | 0.453 [0.424, 0.483] | 3.19 (6.19) | 0.061 (0.235) | 0.82 | 0.3 |
| Syn²Pre graded, live, k=4 | 8000 | 0.225 [0.199, 0.253] | 4.30 (13.05) | 0.057 (0.519) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=4 | 8000 | 0.380 [0.350, 0.411] | 3.40 (5.64) | 0.053 (0.176) | 0.62 | 0.3 |
| Syn²Pre hard, live, k=4 | 8000 | 0.383 [0.350, 0.414] | 3.43 (5.91) | 0.050 (0.193) | 0.62 | 0.3 |
| Kneser–Ney n-gram | 32000 | 0.588 [0.558, 0.619] | 2.21 (2.21) | 0.066 (0.068) | 1.00 | 0.003 |
| LSTM | 32000 | 0.565 [0.534, 0.592] | 2.31 (2.31) | 0.053 (0.053) | 1.00 | 0.0001 |
| Transformer | 32000 | 0.534 [0.502, 0.564] | 2.60 (2.62) | 0.121 (0.127) | 1.00 | 0.01 |
| Syn²Pre graded, live, k=3 | 32000 | 0.404 [0.372, 0.438] | 3.69 (7.99) | 0.096 (0.286) | 1.00 | 0.3 |
| Syn²Pre hard, indep, k=3 | 32000 | 0.513 [0.481, 0.544] | 2.62 (3.50) | 0.054 (0.096) | 0.92 | 0.1 |
| Syn²Pre hard, live, k=3 ★ | 32000 | 0.539 [0.506, 0.572] | 2.71 (4.47) | 0.037 (0.157) | 0.92 | 0.2 |

### Exp. 3 — paired differences on the same test positions: accuracy [95 % CI] / bpc (bold = CI excludes 0)

| comparison | N=2000 | N=8000 | N=32000 |
|---|---|---|---|
| Syn²Pre ★ − Kneser–Ney n-gram | **-0.028** [-0.041, -0.016] / **+0.37** bpc | **-0.059** [-0.070, -0.044] / **+0.45** bpc | **-0.049** [-0.060, -0.039] / **+0.51** bpc |
| Syn²Pre ★ − LSTM | **+0.028** [+0.006, +0.050] / -0.06 bpc | -0.004 [-0.028, +0.020] / **+0.22** bpc | **-0.026** [-0.042, -0.006] / **+0.40** bpc |
| Syn²Pre ★ − Transformer | **+0.117** [+0.091, +0.148] / **-0.21** bpc | **+0.108** [+0.081, +0.137] / **-0.25** bpc | +0.005 [-0.013, +0.025] / +0.12 bpc |

### Exp. 3 — baselines at larger N (v1 run; Syn²Pre cannot be trained at this size)

| model | N | accuracy | bpc |
|---|---|---|---|
| Kneser–Ney n-gram | 128000 | 0.644 | 1.78 |
| LSTM | 128000 | 0.641 | 1.75 |
| Transformer | 128000 | 0.614 | 1.83 |
| Kneser–Ney n-gram | 391186 | 0.697 | 1.52 |
| LSTM | 391186 | 0.698 | 1.46 |
| Transformer | 391186 | 0.615 | 1.79 |

### Exp. 4a — delayed recall: episodes fully recalled, seen / unseen combinations [95 % Wilson CI]

Neural models: 3 seeds × 300 episodes per cell; Syn²Pre (deterministic): 300 episodes.

| model | T=0 | T=5 | T=20 | T=50 |
|---|---|---|---|---|
| LSTM | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 0.80 [0.78, 0.83] | 1.00 [1.00, 1.00] / 0.47 [0.44, 0.50] | 0.02 [0.01, 0.03] / 0.00 [0.00, 0.00] |
| Transformer | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] |
| Syn²Pre hard, window 4 | – / – | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] |
| Syn²Pre hard, window 8 | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] |
| Syn²Pre hard, window T+4 (spans gap) | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] |
| Syn²Pre graded, window T+4 | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] |

### Exp. 4b — counting aⁿbⁿ: episodes fully correct [95 % Wilson CI]

12 test lengths per split; neural models pooled over 3 seeds (36 episodes); Syn²Pre is deterministic, so its 3 runs are identical and count once (12 episodes).

| model | n ≤ 12 | n = 13…24 |
|---|---|---|
| LSTM | 1.00 [0.90, 1.00] | 0.83 [0.68, 0.92] |
| Transformer | 1.00 [0.90, 1.00] | 0.00 [0.00, 0.10] |
| Syn²Pre hard, window 2 | 0.08 [0.01, 0.35] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 4 | 0.17 [0.05, 0.45] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 8 | 0.33 [0.14, 0.61] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 16 | 0.75 [0.47, 0.91] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 25 | 1.00 [0.76, 1.00] | 0.00 [0.00, 0.24] |
| Syn²Pre graded, window 8 | 0.33 [0.14, 0.61] | 0.00 [0.00, 0.24] |
| Syn²Pre graded, window 25 | 1.00 [0.76, 1.00] | 0.00 [0.00, 0.24] |

### Exp. 5 — ablation of ψ (learned contrasts) and B2 (transition table); mean of 3 seeds

Parity windows are fixed (order 7 independent, 6 live); λ-calibrated log-losses move by ≤ 0.02 nats except where B2 is removed from live mode.

| task | variant | metric | full | ψ off | B2 off | both off |
|---|---|---|---|---|---|---|
| parity, N=100 | hard, live | accuracy | 0.572 | 0.572 | 0.484 | 0.484 |
| parity, N=100 | hard, indep | accuracy | 0.689 | 0.689 | 0.689 | 0.689 |
| parity, N=100 | graded, live | accuracy | 0.528 | 0.526 | 0.480 | 0.477 |
| parity, N=100 | graded, indep | accuracy | 0.764 | 0.747 | 0.762 | 0.747 |
| parity, N=300 | hard, live | accuracy | 0.829 | 0.829 | 0.484 | 0.484 |
| parity, N=300 | hard, indep | accuracy | 0.878 | 0.878 | 0.878 | 0.878 |
| parity, N=300 | graded, live | accuracy | 0.649 | 0.648 | 0.487 | 0.477 |
| parity, N=300 | graded, indep | accuracy | 0.910 | 0.917 | 0.910 | 0.917 |
| parity, N=1000 | hard, live | accuracy | 0.904 | 0.904 | 0.491 | 0.491 |
| parity, N=1000 | hard, indep | accuracy | 0.921 | 0.921 | 0.921 | 0.921 |
| parity, N=1000 | graded, live | accuracy | 0.774 | 0.774 | 0.494 | 0.490 |
| parity, N=1000 | graded, indep | accuracy | 0.938 | 0.938 | 0.938 | 0.938 |
| Mackey–Glass, N=1000 | indep | NRMSE | 0.044 | 0.044 | 0.044 | 0.044 |
| Mackey–Glass, N=1000 | live | NRMSE | 0.426 | 0.410 | 0.044 | 0.044 |
| Lorenz-63, N=1000 | indep | NRMSE | 0.039 | 0.039 | 0.039 | 0.039 |
| Lorenz-63, N=1000 | live | NRMSE | 0.478 | 0.484 | 0.039 | 0.039 |

### Exp. 6 — infilling: accuracy ± 95 % CI half-width / calibrated log-loss · accuracy at window edges (j = 0, 7) · interior (j = 1…6)

| model | N=300 | N=1000 | N=3000 |
|---|---|---|---|
| Bayes oracle | 0.885 ±0.006 / 0.26 · edge 0.77 · inner 0.92 | 0.881 ±0.007 / 0.27 · edge 0.77 · inner 0.92 | 0.880 ±0.006 / 0.26 · edge 0.76 · inner 0.92 |
| Syn²Pre graded, 5-token window | 0.816 ±0.007 / 0.47 · edge 0.73 · inner 0.85 | 0.830 ±0.007 / 0.39 · edge 0.75 · inner 0.86 | 0.847 ±0.008 / 0.35 · edge 0.74 · inner 0.88 |
| Syn²Pre hard, 5-token window | 0.801 ±0.007 / 0.48 · edge 0.72 · inner 0.83 · cov 0.95 | 0.839 ±0.007 / 0.39 · edge 0.75 · inner 0.87 · cov 0.99 | 0.847 ±0.007 / 0.35 · edge 0.74 · inner 0.88 · cov 1.00 |
| Syn²Pre graded, 8-token window | 0.776 ±0.008 / 0.66 · edge 0.65 · inner 0.82 | 0.824 ±0.008 / 0.51 · edge 0.72 · inner 0.86 | 0.860 ±0.008 / 0.37 · edge 0.73 · inner 0.90 |
| Syn²Pre hard, 8-token window | 0.658 ±0.007 / 0.77 · edge 0.59 · inner 0.68 · cov 0.68 | 0.774 ±0.007 / 0.55 · edge 0.68 · inner 0.80 · cov 0.86 | 0.845 ±0.007 / 0.39 · edge 0.72 · inner 0.89 · cov 0.96 |
| Kneser–Ney + Bayes rule | 0.850 ±0.007 / 0.37 · edge 0.73 · inner 0.89 | 0.864 ±0.007 / 0.32 · edge 0.75 · inner 0.90 | 0.876 ±0.007 / 0.28 · edge 0.75 · inner 0.92 |
| BiLSTM masked model | 0.848 ±0.007 / 0.38 · edge 0.72 · inner 0.89 | 0.867 ±0.007 / 0.31 · edge 0.75 · inner 0.91 | 0.878 ±0.007 / 0.27 · edge 0.76 · inner 0.92 |
| Transformer masked model | 0.830 ±0.007 / 0.44 · edge 0.71 · inner 0.87 | 0.862 ±0.007 / 0.33 · edge 0.75 · inner 0.90 | 0.864 ±0.007 / 0.30 · edge 0.73 · inner 0.91 |

### Exp. 6 — paired accuracy differences (bold = 95 % CI excludes 0)

| comparison | N=300 | N=1000 | N=3000 |
|---|---|---|---|
| Syn²Pre graded 5-token − Kneser–Ney + Bayes rule | **-0.034** [-0.039, -0.028] | **-0.034** [-0.040, -0.029] | **-0.030** [-0.034, -0.025] |
| Syn²Pre graded 5-token − BiLSTM masked model | **-0.032** [-0.039, -0.025] | **-0.036** [-0.042, -0.030] | **-0.031** [-0.037, -0.026] |
| Syn²Pre graded 5-token − Transformer masked model | **-0.014** [-0.021, -0.007] | **-0.031** [-0.038, -0.025] | **-0.018** [-0.024, -0.012] |

### Exp. 7 — timings (one CPU thread, idle machine). Fitted exponent of Syn²Pre training time: text 1.87, real 1.69

| method | N | training time (s) | query (ms / prediction) | stored witnesses |
|---|---|---|---|---|
| Syn²Pre text (order 3) | 1000 | 2.1 | 3.6 | 597 |
| Syn²Pre text (order 3) | 2000 | 7.4 | 7.9 | 1097 |
| Syn²Pre text (order 3) | 4000 | 27.1 | 13.9 | 1741 |
| Syn²Pre text (order 3) | 8000 | 96.1 | 26.1 | 2844 |
| Syn²Pre text (order 3) | 16000 | 366.9 | 69.2 | 4545 |
| Syn²Pre real (4 delays) | 500 | 0.54 | 0.49 | 500 |
| Syn²Pre real (4 delays) | 1000 | 1.60 | 0.74 | 1000 |
| Syn²Pre real (4 delays) | 2000 | 5.17 | 1.17 | 2000 |
| Syn²Pre real (4 delays) | 4000 | 18.23 | 2.07 | 4000 |
| Kneser–Ney (order 5) | 2000 | 0.01 | 0.03 | – |
| Kneser–Ney (order 5) | 8000 | 0.09 | 0.03 | – |
| Kneser–Ney (order 5) | 32000 | 0.09 | 0.04 | – |
| Kneser–Ney (order 5) | 128000 | 0.38 | 0.04 | – |
| Kneser–Ney (order 5) | 391186 | 1.09 | 0.05 | – |
| LSTM (1.08M params) | 391186 | 0.540 s/step × 2300 steps | 0.10 | – |
| Transformer (0.82M params) | 391186 | 0.532 s/step × 1000 steps | 0.06 | – |

### Exp. 8 — tuned, deterministic neural baselines on Exp. 1 (accuracy / calibrated log-loss; mean of 3 seeds)

Config index refers to `CONFIGS` in `exp8_tuning.py` (chosen per seed on validation loss).

| source | model | N | default (Exp. 1) | tuned [± 95 % CI] | chosen configs |
|---|---|---|---|---|---|
| parity | LSTM | 100 | 0.567 / 0.69 | 0.532 ±0.014 / 0.69 | 2/1/5 |
| parity | LSTM | 300 | 0.613 / 0.66 | 0.642 ±0.018 / 0.63 | 4/6/1 |
| parity | LSTM | 1000 | 0.812 / 0.47 | 0.847 ±0.019 / 0.40 | 4/0/4 |
| parity | Transformer | 100 | 0.499 / 0.69 | 0.498 ±0.011 / 0.69 | 0/1/1 |
| parity | Transformer | 300 | 0.590 / 0.65 | 0.707 ±0.014 / 0.56 | 3/2/2 |
| parity | Transformer | 1000 | 0.876 / 0.35 | 0.895 ±0.009 / 0.32 | 4/3/3 |
| pfa | LSTM | 100 | 0.631 / 0.84 | 0.667 ±0.011 / 0.77 | 0/3/1 |
| pfa | LSTM | 300 | 0.693 / 0.65 | 0.704 ±0.010 / 0.63 | 5/5/4 |
| pfa | LSTM | 1000 | 0.712 / 0.59 | 0.722 ±0.010 / 0.58 | 5/0/4 |
| pfa | Transformer | 100 | 0.491 / 1.14 | 0.551 ±0.012 / 1.00 | 0/0/0 |
| pfa | Transformer | 300 | 0.629 / 0.80 | 0.661 ±0.010 / 0.72 | 4/5/4 |
| pfa | Transformer | 1000 | 0.708 / 0.62 | 0.712 ±0.011 / 0.60 | 5/5/2 |

### Exp. 8 — paired differences Syn²Pre − tuned network (bold = 95 % CI excludes 0)

| source | comparison | N | accuracy | calibrated log-loss |
|---|---|---|---|---|
| parity | Syn²Pre (graded, independent) − tuned LSTM | 100 | **+0.232** [+0.215, +0.249] | **-0.202** |
| parity | Syn²Pre (hard, live) − tuned LSTM | 100 | **+0.158** [+0.139, +0.177] | **-0.185** |
| parity | Syn²Pre (graded, independent) − tuned LSTM | 300 | **+0.269** [+0.254, +0.286] | **-0.339** |
| parity | Syn²Pre (hard, live) − tuned LSTM | 300 | **+0.235** [+0.221, +0.249] | **-0.326** |
| parity | Syn²Pre (graded, independent) − tuned LSTM | 1000 | **+0.090** [+0.078, +0.106] | **-0.138** |
| parity | Syn²Pre (hard, live) − tuned LSTM | 1000 | **+0.064** [+0.053, +0.075] | **-0.097** |
| parity | Syn²Pre (graded, independent) − tuned Transformer | 100 | **+0.266** [+0.245, +0.284] | **-0.203** |
| parity | Syn²Pre (hard, live) − tuned Transformer | 100 | **+0.192** [+0.172, +0.209] | **-0.186** |
| parity | Syn²Pre (graded, independent) − tuned Transformer | 300 | **+0.204** [+0.191, +0.219] | **-0.270** |
| parity | Syn²Pre (hard, live) − tuned Transformer | 300 | **+0.170** [+0.158, +0.183] | **-0.257** |
| parity | Syn²Pre (graded, independent) − tuned Transformer | 1000 | **+0.043** [+0.033, +0.051] | **-0.056** |
| parity | Syn²Pre (hard, live) − tuned Transformer | 1000 | +0.017 [-0.004, +0.033] | -0.015 |
| pfa | Syn²Pre (graded, independent) − tuned LSTM | 100 | **+0.011** [+0.004, +0.019] | **+0.028** |
| pfa | Syn²Pre (hard, live) − tuned LSTM | 100 | **+0.006** [+0.000, +0.012] | **+0.038** |
| pfa | Syn²Pre (graded, independent) − tuned LSTM | 300 | **-0.009** [-0.015, -0.002] | **+0.026** |
| pfa | Syn²Pre (hard, live) − tuned LSTM | 300 | **-0.007** [-0.014, -0.000] | **+0.041** |
| pfa | Syn²Pre (graded, independent) − tuned LSTM | 1000 | **-0.016** [-0.022, -0.010] | **+0.048** |
| pfa | Syn²Pre (hard, live) − tuned LSTM | 1000 | **-0.015** [-0.022, -0.009] | **+0.056** |
| pfa | Syn²Pre (graded, independent) − tuned Transformer | 100 | **+0.127** [+0.118, +0.138] | **-0.201** |
| pfa | Syn²Pre (hard, live) − tuned Transformer | 100 | **+0.122** [+0.114, +0.131] | **-0.191** |
| pfa | Syn²Pre (graded, independent) − tuned Transformer | 300 | **+0.034** [+0.026, +0.043] | **-0.067** |
| pfa | Syn²Pre (hard, live) − tuned Transformer | 300 | **+0.036** [+0.028, +0.045] | **-0.052** |
| pfa | Syn²Pre (graded, independent) − tuned Transformer | 1000 | **-0.006** [-0.010, -0.001] | **+0.028** |
| pfa | Syn²Pre (hard, live) − tuned Transformer | 1000 | **-0.006** [-0.010, -0.001] | **+0.036** |

<!-- /TABLES -->

# Appendice C — Note di revisione

Una prima versione di questo report è stata rivista dopo un esame critico del proprio flusso di lavoro. Le modifiche, e il loro effetto sulle conclusioni:

| problema nella v1 | correzione in questa versione | effetto |
|---|---|---|
| La log-loss usava una soglia uniforme fissa di 10⁻⁴, quindi le probabilità non smussate di Syn²Pre erano penalizzate da una costante arbitraria | ogni modello riceve la stessa interpolazione ottimizzata sulla validazione (§2.3); i valori non calibrati restano nell’Appendice B | Syn²Pre passa da peggio calibrata a meglio calibrata a N piccolo sulla parità; sul testo da “peggio dell’uniforme” (4,5–8,8 bpc) a 2,7–3,8 bpc |
| Tutte le varianti di Syn²Pre condividevano l’ordine di finestra scelto per la modalità live | ogni variante sceglie il proprio ordine sulla validazione | “modalità indipendente vicina al caso” e “la modalità graduata richiede 10× più dati” erano artefatti; la graduata indipendente è la variante migliore |
| Testo: ordine di Syn²Pre scelto sull’insieme di test | scelto sulla validazione | piccolo cambiamento (8k: ordine 3 invece di 2) |
| Caos: Syn²Pre prevedeva valori assoluti mentre GP/NVAR/LSTM prevedevano incrementi; NVAR selezionato in corsa libera, gli altri sull’errore a un passo | aggiunto Syn²Pre-Δ; regola di selezione uniforme per tutti i modelli ottimizzati | errore a un passo su Lorenz 3× migliore; orizzonte in corsa libera e classifica complessiva invariati |
| I punti di forza dichiarati del progetto (query bidirezionali) non erano provati | Esperimento 6 (riempimento) | il completamento nativo funziona ma è 1,4–3,6 punti sotto i modelli dedicati |
| Il ruolo di ψ e B2 era spiegato ma non misurato | Esperimento 5 (ablazione) | ψ non ha effetto misurabile; B2 è l’unico meccanismo attivo, positivo sui simboli e negativo sui flussi |
| Si presumeva, senza mostrarlo, che il wrapper si comportasse come la console | `verify_wrapper.py` contro il vero controller della console | differenza massima 0,0 su 960 previsioni |
| Le baseline neurali dell’Esp. 1 usavano una sola configurazione fissa e non erano riproducibili bit per bit | Esperimento 8: 8 configurazioni per modello, addestramento deterministico | le vittorie sulla parità reggono (da +4 a +27 punti); sull’automa stocastico una LSTM ottimizzata è ~1 punto meglio da N = 300 |
| Tempi misurati su una macchina sovraccarica | Esperimento 7, un thread per metodo su macchina inattiva | vedi §3.8 |
| Dopo varie revisioni i numeri nel testo potevano non coincidere con i risultati rigenerati | `audit_report.py` (tutte le tabelle del testo principale) e un controllo manuale della prosa | tabelle: 0 numeri incongruenti su 237; prosa: corrette 15 affermazioni superate o troppo generali |
| Il meccanismo di attenzione non era individuato né provato, e l’efficienza era misurata solo sull’implementazione di riferimento | §1.7 (dov’è l’attenzione), Parte 4 (ogni esperimento in otto varianti di attenzione), Parte 5 (motore ottimizzato equivalente, latenza e memoria sulla CPU del portatile) | il richiamo ritardato generalizza con B2 spenta (lo 0 % precedente valeva solo con B2 accesa); l’intero corpus di testo è ora praticabile (2,1 h) |
| Le baseline neurali sul testo si fermavano su un limite di tempo; il danno di B2 era diagnosticato ma nessuna correzione era provata | Esperimento 9 (esecuzioni limitate riaddestrate fino a convergenza, 8 thread) ed Esperimento 10 (B2 mescolata con B1, §4.6) | il Transformer diventa il miglior modello sul testo sull’intero corpus (70,1 %); mescolare elimina il danno di B2 e aiuta un po’ sui dati rumorosi |
| Il riscontro sul progetto chiedeva un esperimento mirato su cosa aggiunge il secondo lato di un buco, con acquisizione e uso cronometrati separatamente, interrogazioni congelate verificate e la portata dell’affermazione sullo stato dell’arte precisata | Esperimento 11 (§3.11), pianificato in anticipo con una riga pilota (`EXP11_PLAN.md`); §2.12 (portata dell’affermazione) | il secondo lato abbassa l’errore di un quarto o un terzo per ogni metodo; un unico stato congelato di LF3 risponde a tutte le maschere; sulla domanda reale LF3 batte l’1-NN ma non i metodi di riferimento semplici; il 100 % della verifica sui bit richiede l’allineamento delle coppie del test; scegliere la finestra in validazione (emendamento) non cambia nessuna conclusione |
| Nessuna quantificazione dell’incertezza | IC bootstrap a blocchi appaiati (Esp. 1, 3), intervalli t (Esp. 2), intervalli di Wilson (Esp. 4) | confronti del tipo “Syn²Pre 53,9 % contro Transformer 53,4 %” sono ora verificati invece che solo ordinati |

Il quadro qualitativo (eccellente su piccoli dati simbolici a stati finiti, debole sui flussi, limitata sul testo) è invariato, con una correzione venuta dallo studio dell’attenzione: entro la sua finestra, Syn²Pre con attenzione morbida e B2 spenta generalizza a combinazioni mai viste; restano fuori portata solo le dipendenze oltre la finestra e la generalizzazione in lunghezza. Le revisioni hanno rafforzato il primo punto, corretto diverse affermazioni secondarie e aggiunto nuovi risultati: il riempimento nativo è meno accurato dei modelli dedicati; la plasticità dei contrasti ψ non ha effetto misurabile; e sull’automa stocastico una LSTM ottimizzata è di poco migliore di Syn²Pre da 300 token, mentre le vittorie sulla parità resistono all’ottimizzazione.

# Appendice D — Tabelle dell’ablazione dell’attenzione e dell’efficienza

Generate da `experiments/analysis_attn.py` a partire da `experiments/results/attn/` e `experiments/results/exp_latency.json`.

### Ablazione dell’attenzione — Exp. 1 parity: accuratezza ± IC 95 % / log-loss calibrata (nat)

| variante | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 spenta | 0.764 ±0.014 / 0.49 | 0.910 ±0.009 / 0.29 | 0.938 ±0.008 / 0.27 | 0.945 ±0.005 / 0.23 | 0.945 ±0.005 / 0.22 |
| morbida, B2 accesa | 0.556 ±0.018 / 0.69 | 0.644 ±0.021 / 0.66 | 0.774 ±0.020 / 0.55 | 0.900 ±0.009 / 0.34 | 0.940 ±0.006 / 0.23 |
| esatta, B2 spenta | 0.689 ±0.016 / 0.51 | 0.878 ±0.011 / 0.31 | 0.921 ±0.013 / 0.27 | 0.943 ±0.006 / 0.23 | 0.945 ±0.005 / 0.22 |
| esatta, B2 accesa | 0.690 ±0.016 / 0.51 | 0.877 ±0.011 / 0.31 | 0.912 ±0.017 / 0.31 | 0.940 ±0.008 / 0.25 | 0.945 ±0.005 / 0.22 |
| top-1, B2 spenta | 0.707 ±0.020 / 0.63 | 0.896 ±0.010 / 0.34 | 0.922 ±0.015 / 0.28 | 0.941 ±0.008 / 0.23 | 0.945 ±0.005 / 0.21 |
| top-1, B2 accesa | 0.559 ±0.018 / 0.69 | 0.643 ±0.021 / 0.65 | 0.774 ±0.020 / 0.54 | 0.900 ±0.009 / 0.33 | 0.940 ±0.006 / 0.23 |
| nessuna, B2 spenta | 0.495 ±0.011 / 0.69 | 0.499 ±0.008 / 0.69 | 0.495 ±0.011 / 0.69 | 0.502 ±0.012 / 0.69 | 0.502 ±0.012 / 0.69 |
| nessuna, B2 accesa | 0.549 ±0.016 / 0.69 | 0.596 ±0.021 / 0.68 | 0.759 ±0.021 / 0.56 | 0.895 ±0.010 / 0.35 | 0.940 ±0.006 / 0.23 |
| Kneser–Ney n-gram | 0.528 ±0.018 | 0.823 ±0.023 | 0.908 ±0.020 | 0.941 ±0.008 | 0.945 ±0.005 |
| LSTM | 0.567 ±0.016 | 0.613 ±0.015 | 0.812 ±0.022 | 0.897 ±0.011 | 0.936 ±0.006 |
| Transformer | 0.499 ±0.012 | 0.590 ±0.015 | 0.876 ±0.008 | 0.870 ±0.011 | 0.856 ±0.011 |
| Bayes optimum | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 |

### Exp. 1 parity: differenze appaiate di accuratezza rispetto all’attenzione morbida con B2 (grassetto = IC 95 % esclude 0)

| confronto | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 accesa − morbida, B2 spenta | **-0.208** | **-0.266** | **-0.163** | **-0.045** | **-0.005** |
| morbida, B2 accesa − esatta, B2 spenta | **-0.133** | **-0.234** | **-0.147** | **-0.043** | **-0.005** |
| morbida, B2 accesa − esatta, B2 accesa | **-0.134** | **-0.233** | **-0.137** | **-0.040** | **-0.004** |
| morbida, B2 accesa − top-1, B2 spenta | **-0.151** | **-0.252** | **-0.148** | **-0.041** | **-0.005** |
| morbida, B2 accesa − top-1, B2 accesa | -0.003 | +0.001 | +0.000 | -0.000 | +0.000 |
| morbida, B2 accesa − nessuna, B2 spenta | **+0.061** | **+0.145** | **+0.279** | **+0.398** | **+0.438** |
| morbida, B2 accesa − nessuna, B2 accesa | **+0.007** | **+0.048** | **+0.015** | **+0.005** | +0.000 |

### Ablazione dell’attenzione — Exp. 1 pfa: accuratezza ± IC 95 % / log-loss calibrata (nat)

| variante | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 spenta | 0.678 ±0.010 / 0.80 | 0.695 ±0.010 / 0.66 | 0.706 ±0.010 / 0.63 | 0.721 ±0.010 / 0.58 | 0.731 ±0.010 / 0.57 |
| morbida, B2 accesa | 0.639 ±0.011 / 0.87 | 0.676 ±0.012 / 0.72 | 0.688 ±0.011 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.010 / 0.57 |
| esatta, B2 spenta | 0.661 ±0.010 / 0.82 | 0.693 ±0.011 / 0.67 | 0.704 ±0.011 / 0.64 | 0.721 ±0.010 / 0.58 | 0.730 ±0.010 / 0.56 |
| esatta, B2 accesa | 0.673 ±0.009 / 0.81 | 0.697 ±0.011 / 0.67 | 0.706 ±0.011 / 0.64 | 0.722 ±0.010 / 0.58 | 0.730 ±0.010 / 0.56 |
| top-1, B2 spenta | 0.677 ±0.010 / 0.98 | 0.689 ±0.010 / 0.96 | 0.711 ±0.011 / 0.92 | 0.720 ±0.011 / 0.90 | 0.726 ±0.011 / 0.89 |
| top-1, B2 accesa | 0.639 ±0.011 / 1.05 | 0.668 ±0.012 / 1.00 | 0.696 ±0.011 / 0.95 | 0.719 ±0.010 / 0.90 | 0.729 ±0.010 / 0.88 |
| nessuna, B2 spenta | 0.427 ±0.009 / 1.23 | 0.429 ±0.009 / 1.23 | 0.429 ±0.009 / 1.22 | 0.429 ±0.009 / 1.22 | 0.429 ±0.009 / 1.22 |
| nessuna, B2 accesa | 0.620 ±0.010 / 0.86 | 0.683 ±0.011 / 0.72 | 0.693 ±0.011 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.010 / 0.57 |
| Kneser–Ney n-gram | 0.669 ±0.011 | 0.679 ±0.011 | 0.707 ±0.010 | 0.724 ±0.010 | 0.726 ±0.011 |
| LSTM | 0.631 ±0.010 | 0.693 ±0.010 | 0.712 ±0.010 | 0.729 ±0.009 | 0.734 ±0.009 |
| Transformer | 0.491 ±0.012 | 0.629 ±0.011 | 0.708 ±0.010 | 0.725 ±0.010 | 0.733 ±0.009 |
| Bayes optimum | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 |

### Exp. 1 pfa: differenze appaiate di accuratezza rispetto all’attenzione morbida con B2 (grassetto = IC 95 % esclude 0)

| confronto | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| morbida, B2 accesa − morbida, B2 spenta | **-0.038** | **-0.019** | **-0.018** | **-0.003** | **-0.007** |
| morbida, B2 accesa − esatta, B2 spenta | **-0.021** | **-0.017** | **-0.017** | **-0.003** | **-0.006** |
| morbida, B2 accesa − esatta, B2 accesa | **-0.033** | **-0.021** | **-0.019** | **-0.003** | **-0.006** |
| morbida, B2 accesa − top-1, B2 spenta | **-0.037** | **-0.013** | **-0.024** | -0.002 | -0.003 |
| morbida, B2 accesa − top-1, B2 accesa | +0.000 | **+0.008** | **-0.009** | -0.001 | **-0.005** |
| morbida, B2 accesa − nessuna, B2 spenta | **+0.213** | **+0.247** | **+0.259** | **+0.290** | **+0.295** |
| morbida, B2 accesa − nessuna, B2 accesa | **+0.020** | **-0.007** | **-0.005** | +0.000 | +0.000 |

### Ablazione dell’attenzione — Exp. 2: NRMSE a un passo (media geometrica di 3 semi) / tempo di previsione valido (tempi di Lyapunov, Lorenz)

| sistema | variante | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|---|
| mg0.0 | morbida, B2 spenta | 0.1152 | 0.0565 | 0.0437 | 0.0288 | 0.0188 |
| mg0.0 | morbida, B2 accesa | 0.3907 | 0.2586 | 0.4007 | 0.2346 | 0.2041 |
| mg0.0 | top-1, B2 spenta | 0.1335 | 0.0736 | 0.0552 | 0.0370 | 0.0240 |
| mg0.0 | top-1, B2 accesa | 0.3912 | 0.2590 | 0.4008 | 0.2346 | 0.2081 |
| mg0.0 | nessuna, B2 spenta | 1.0002 | 1.0002 | 1.0000 | 1.0000 | 1.0000 |
| mg0.0 | nessuna, B2 accesa | 0.3997 | 0.2685 | 0.4049 | 0.2449 | 0.2078 |
| mg0.05 | morbida, B2 spenta | 0.1331 | 0.0937 | 0.0826 | 0.0727 | 0.0679 |
| mg0.05 | morbida, B2 accesa | 0.3582 | 0.2749 | 0.3113 | 0.1890 | 0.1876 |
| mg0.05 | top-1, B2 spenta | 0.1575 | 0.1182 | 0.1036 | 0.0950 | 0.0886 |
| mg0.05 | top-1, B2 accesa | 0.3586 | 0.2751 | 0.3115 | 0.1890 | 0.1876 |
| mg0.05 | nessuna, B2 spenta | 1.0002 | 1.0002 | 1.0000 | 1.0000 | 1.0000 |
| mg0.05 | nessuna, B2 accesa | 0.3694 | 0.2849 | 0.3141 | 0.1923 | 0.1935 |
| lorenz | morbida, B2 spenta | 0.0912 / 0.9 | 0.0480 / 1.0 | 0.0365 / 1.4 | 0.0229 / 2.0 | 0.0148 / 2.2 |
| lorenz | morbida, B2 accesa | 0.3718 | 0.3956 | 0.4733 | 0.3812 | 0.3950 |
| lorenz | top-1, B2 spenta | 0.0994 / 0.9 | 0.0556 / 1.1 | 0.0428 / 1.5 | 0.0274 / 2.0 | 0.0188 / 2.1 |
| lorenz | top-1, B2 accesa | 0.3702 | 0.3968 | 0.4734 | 0.3812 | 0.3950 |
| lorenz | nessuna, B2 spenta | 0.6546 / 0.0 | 0.6331 / 0.0 | 0.6256 / 0.0 | 0.6183 / 0.0 | 0.6167 / 0.0 |
| lorenz | nessuna, B2 accesa | 0.3871 | 0.4112 | 0.4912 | 0.4007 | 0.4055 |

### Ablazione dell’attenzione — Exp. 3 testo: accuratezza / bpc calibrati (ordine scelto in validazione, copertura)

Syn²Pre ora addestrata fino all’intero corpus di 391k caratteri con il motore ottimizzato. Baseline: esecuzioni v1 (bpc non calibrati).

| variante | N=2000 | N=8000 | N=32000 | N=128000 | N=391186 |
|---|---|---|---|---|---|
| morbida, B2 spenta | 0.339 / 3.87 (k=3, cov 1.00) | 0.454 / 3.08 (k=3, cov 1.00) | 0.531 / 2.55 (k=3, cov 1.00) | 0.621 / 2.14 (k=4, cov 1.00) | 0.652 / 1.94 (k=4, cov 1.00) |
| morbida, B2 accesa | 0.195 / 4.41 (k=2, cov 1.00) | 0.343 / 3.84 (k=2, cov 1.00) | 0.469 / 3.06 (k=2, cov 1.00) | 0.517 / 2.89 (k=3, cov 1.00) | 0.595 / 2.42 (k=3, cov 1.00) |
| esatta, B2 spenta | 0.276 / 3.88 (k=3, cov 0.59) | 0.426 / 3.17 (k=3, cov 0.82) | 0.513 / 2.62 (k=3, cov 0.92) | 0.577 / 2.12 (k=3, cov 0.98) | 0.646 / 1.96 (k=4, cov 0.98) |
| esatta, B2 accesa | 0.339 / 3.81 (k=2, cov 0.90) | 0.453 / 3.19 (k=3, cov 0.82) | 0.530 / 2.59 (k=2, cov 0.97) | 0.624 / 2.11 (k=3, cov 0.98) | 0.671 / 1.93 (k=4, cov 0.98) |
| top-1, B2 spenta | 0.325 / 4.07 (k=3, cov 1.00) | 0.445 / 3.62 (k=4, cov 1.00) | 0.534 / 3.27 (k=4, cov 1.00) | 0.617 / 2.80 (k=4, cov 1.00) | 0.650 / 2.61 (k=4, cov 1.00) |
| top-1, B2 accesa | 0.196 / 4.44 (k=2, cov 1.00) | 0.341 / 3.98 (k=2, cov 1.00) | 0.468 / 3.57 (k=2, cov 1.00) | 0.518 / 3.27 (k=3, cov 1.00) | 0.572 / 3.03 (k=4, cov 1.00) |
| nessuna, B2 spenta | 0.151 / 4.58 (k=3, cov 1.00) | 0.151 / 4.51 (k=4, cov 1.00) | 0.151 / 4.54 (k=4, cov 1.00) | 0.151 / 4.50 (k=4, cov 1.00) | 0.151 / 4.45 (k=4, cov 1.00) |
| nessuna, B2 accesa | 0.176 / 4.45 (k=2, cov 1.00) | 0.323 / 3.90 (k=2, cov 1.00) | 0.462 / 3.09 (k=2, cov 1.00) | 0.499 / 3.02 (k=3, cov 1.00) | 0.581 / 2.49 (k=3, cov 1.00) |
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
| counting | 12 | 2 | morbida, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 2 | morbida, B2 accesa | 0.08 | 0.00 |
| counting | 12 | 2 | esatta, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 2 | esatta, B2 accesa | 0.08 | 0.00 |
| counting | 12 | 2 | top-1, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 2 | top-1, B2 accesa | 0.08 | 0.00 |
| counting | 12 | 2 | nessuna, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 2 | nessuna, B2 accesa | 0.08 | 0.00 |
| counting | 12 | 4 | morbida, B2 spenta | 0.08 | 0.00 |
| counting | 12 | 4 | morbida, B2 accesa | 0.17 | 0.00 |
| counting | 12 | 4 | esatta, B2 spenta | 0.08 | 0.00 |
| counting | 12 | 4 | esatta, B2 accesa | 0.17 | 0.00 |
| counting | 12 | 4 | top-1, B2 spenta | 0.08 | 0.00 |
| counting | 12 | 4 | top-1, B2 accesa | 0.17 | 0.00 |
| counting | 12 | 4 | nessuna, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 4 | nessuna, B2 accesa | 0.17 | 0.00 |
| counting | 12 | 8 | morbida, B2 spenta | 0.25 | 0.00 |
| counting | 12 | 8 | morbida, B2 accesa | 0.33 | 0.00 |
| counting | 12 | 8 | esatta, B2 spenta | 0.25 | 0.00 |
| counting | 12 | 8 | esatta, B2 accesa | 0.33 | 0.00 |
| counting | 12 | 8 | top-1, B2 spenta | 0.25 | 0.00 |
| counting | 12 | 8 | top-1, B2 accesa | 0.33 | 0.00 |
| counting | 12 | 8 | nessuna, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 8 | nessuna, B2 accesa | 0.33 | 0.00 |
| counting | 12 | 16 | morbida, B2 spenta | 0.67 | 0.00 |
| counting | 12 | 16 | morbida, B2 accesa | 0.75 | 0.00 |
| counting | 12 | 16 | esatta, B2 spenta | 0.67 | 0.00 |
| counting | 12 | 16 | esatta, B2 accesa | 0.75 | 0.00 |
| counting | 12 | 16 | top-1, B2 spenta | 0.67 | 0.00 |
| counting | 12 | 16 | top-1, B2 accesa | 0.75 | 0.00 |
| counting | 12 | 16 | nessuna, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 16 | nessuna, B2 accesa | 0.75 | 0.00 |
| counting | 12 | 25 | morbida, B2 spenta | 1.00 | 0.00 |
| counting | 12 | 25 | morbida, B2 accesa | 1.00 | 0.00 |
| counting | 12 | 25 | esatta, B2 spenta | 1.00 | 0.00 |
| counting | 12 | 25 | esatta, B2 accesa | 1.00 | 0.00 |
| counting | 12 | 25 | top-1, B2 spenta | 1.00 | 0.00 |
| counting | 12 | 25 | top-1, B2 accesa | 1.00 | 0.00 |
| counting | 12 | 25 | nessuna, B2 spenta | 0.00 | 0.00 |
| counting | 12 | 25 | nessuna, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 4 | morbida, B2 spenta | 1.00 | 1.00 |
| recall | 0 | 4 | morbida, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 4 | esatta, B2 spenta | 1.00 | 0.00 |
| recall | 0 | 4 | esatta, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 4 | top-1, B2 spenta | 1.00 | 0.00 |
| recall | 0 | 4 | top-1, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 4 | nessuna, B2 spenta | 0.00 | 0.05 |
| recall | 0 | 4 | nessuna, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 8 | morbida, B2 spenta | 1.00 | 0.00 |
| recall | 0 | 8 | morbida, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 8 | esatta, B2 spenta | 1.00 | 0.00 |
| recall | 0 | 8 | esatta, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 8 | top-1, B2 spenta | 1.00 | 0.00 |
| recall | 0 | 8 | top-1, B2 accesa | 1.00 | 0.00 |
| recall | 0 | 8 | nessuna, B2 spenta | 0.00 | 0.05 |
| recall | 0 | 8 | nessuna, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 4 | morbida, B2 spenta | 0.03 | 0.00 |
| recall | 5 | 4 | morbida, B2 accesa | 0.03 | 0.00 |
| recall | 5 | 4 | esatta, B2 spenta | 0.01 | 0.00 |
| recall | 5 | 4 | esatta, B2 accesa | 0.01 | 0.00 |
| recall | 5 | 4 | top-1, B2 spenta | 0.03 | 0.00 |
| recall | 5 | 4 | top-1, B2 accesa | 0.03 | 0.00 |
| recall | 5 | 4 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 5 | 4 | nessuna, B2 accesa | 0.02 | 0.00 |
| recall | 5 | 8 | morbida, B2 spenta | 0.11 | 0.00 |
| recall | 5 | 8 | morbida, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 8 | esatta, B2 spenta | 0.09 | 0.00 |
| recall | 5 | 8 | esatta, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 8 | top-1, B2 spenta | 0.11 | 0.00 |
| recall | 5 | 8 | top-1, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 8 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 5 | 8 | nessuna, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 9 | morbida, B2 spenta | 1.00 | 1.00 |
| recall | 5 | 9 | morbida, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 9 | esatta, B2 spenta | 1.00 | 0.00 |
| recall | 5 | 9 | esatta, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 9 | top-1, B2 spenta | 1.00 | 0.00 |
| recall | 5 | 9 | top-1, B2 accesa | 1.00 | 0.00 |
| recall | 5 | 9 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 5 | 9 | nessuna, B2 accesa | 1.00 | 0.00 |
| recall | 20 | 4 | morbida, B2 spenta | 0.03 | 0.00 |
| recall | 20 | 4 | morbida, B2 accesa | 0.03 | 0.00 |
| recall | 20 | 4 | esatta, B2 spenta | 0.01 | 0.00 |
| recall | 20 | 4 | esatta, B2 accesa | 0.01 | 0.00 |
| recall | 20 | 4 | top-1, B2 spenta | 0.03 | 0.00 |
| recall | 20 | 4 | top-1, B2 accesa | 0.03 | 0.00 |
| recall | 20 | 4 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 20 | 4 | nessuna, B2 accesa | 0.02 | 0.00 |
| recall | 20 | 8 | morbida, B2 spenta | 0.03 | 0.00 |
| recall | 20 | 8 | morbida, B2 accesa | 0.03 | 0.00 |
| recall | 20 | 8 | esatta, B2 spenta | 0.01 | 0.00 |
| recall | 20 | 8 | esatta, B2 accesa | 0.01 | 0.00 |
| recall | 20 | 8 | top-1, B2 spenta | 0.03 | 0.00 |
| recall | 20 | 8 | top-1, B2 accesa | 0.03 | 0.00 |
| recall | 20 | 8 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 20 | 8 | nessuna, B2 accesa | 0.02 | 0.00 |
| recall | 20 | 24 | morbida, B2 spenta | 1.00 | 1.00 |
| recall | 20 | 24 | morbida, B2 accesa | 1.00 | 0.00 |
| recall | 20 | 24 | esatta, B2 spenta | 1.00 | 0.00 |
| recall | 20 | 24 | esatta, B2 accesa | 1.00 | 0.00 |
| recall | 20 | 24 | top-1, B2 spenta | 1.00 | 0.00 |
| recall | 20 | 24 | top-1, B2 accesa | 1.00 | 0.00 |
| recall | 20 | 24 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 20 | 24 | nessuna, B2 accesa | 1.00 | 0.00 |
| recall | 50 | 4 | morbida, B2 spenta | 0.03 | 0.00 |
| recall | 50 | 4 | morbida, B2 accesa | 0.03 | 0.00 |
| recall | 50 | 4 | esatta, B2 spenta | 0.01 | 0.00 |
| recall | 50 | 4 | esatta, B2 accesa | 0.01 | 0.00 |
| recall | 50 | 4 | top-1, B2 spenta | 0.03 | 0.00 |
| recall | 50 | 4 | top-1, B2 accesa | 0.03 | 0.00 |
| recall | 50 | 4 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 50 | 4 | nessuna, B2 accesa | 0.02 | 0.00 |
| recall | 50 | 8 | morbida, B2 spenta | 0.03 | 0.00 |
| recall | 50 | 8 | morbida, B2 accesa | 0.03 | 0.00 |
| recall | 50 | 8 | esatta, B2 spenta | 0.01 | 0.00 |
| recall | 50 | 8 | esatta, B2 accesa | 0.01 | 0.00 |
| recall | 50 | 8 | top-1, B2 spenta | 0.03 | 0.00 |
| recall | 50 | 8 | top-1, B2 accesa | 0.03 | 0.00 |
| recall | 50 | 8 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 50 | 8 | nessuna, B2 accesa | 0.02 | 0.00 |
| recall | 50 | 54 | morbida, B2 spenta | 1.00 | 1.00 |
| recall | 50 | 54 | morbida, B2 accesa | 1.00 | 0.00 |
| recall | 50 | 54 | esatta, B2 spenta | 1.00 | 0.00 |
| recall | 50 | 54 | esatta, B2 accesa | 1.00 | 0.00 |
| recall | 50 | 54 | top-1, B2 spenta | 1.00 | 0.00 |
| recall | 50 | 54 | top-1, B2 accesa | 1.00 | 0.00 |
| recall | 50 | 54 | nessuna, B2 spenta | 0.00 | 0.00 |
| recall | 50 | 54 | nessuna, B2 accesa | 1.00 | 0.00 |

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

## Esperimenti 9 e 10

Generate da `experiments/analysis_b2mix.py` a partire da `experiments/results/b2mix/` e `experiments/results/exp9_neural_text.json`.

### Esp. 10 — B2 mescolata sulle sorgenti a stati finiti: accuratezza di test (media di 3 semi); IC appaiato al 95 %, grassetto = esclude 0

**parità sparsa, attenzione morbida**

| N | B2 spenta | B2 sostituisce (originale) | B2 mescolata | β scelto (3 semi) | mescolata − originale (punti) | mescolata − spenta (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,764 | 0,556 | 0,764 | 0,0, 0,0, 0,0 | **+20,8 [+19,2, +22,5]** | +0,0 [+0,0, +0,0] |
| 300 | 0,910 | 0,644 | 0,908 | 0,75, 0,0, 0,0 | **+26,4 [+24,6, +28,5]** | -0,2 [-1,0, +0,2] |
| 1000 | 0,938 | 0,774 | 0,920 | 0,9, 0,9, 0,0 | **+14,6 [+12,9, +16,4]** | **-1,7 [-3,0, -0,8]** |
| 3000 | 0,945 | 0,900 | 0,944 | 0,0, 0,25, 0,75 | **+4,4 [+3,7, +5,2]** | **-0,1 [-0,1, -0,0]** |
| 10000 | 0,945 | 0,940 | 0,945 | 0,1, 0,1, 0,5 | **+0,4 [+0,2, +0,7]** | -0,0 [-0,1, +0,0] |

**parità sparsa, attenzione esatta**

| N | B2 spenta | B2 sostituisce (originale) | B2 mescolata | β scelto (3 semi) | mescolata − originale (punti) | mescolata − spenta (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,689 | 0,690 | 0,690 | 1,0, 0,0, 0,0 | +0,0 [+0,0, +0,0] | **+0,1 [+0,1, +0,2]** |
| 300 | 0,878 | 0,877 | 0,878 | 1,0, 0,0, 0,0 | **+0,1 [+0,1, +0,2]** | +0,0 [+0,0, +0,0] |
| 1000 | 0,921 | 0,912 | 0,912 | 0,9, 0,9, 1,0 | +0,0 [+0,0, +0,0] | **-0,9 [-1,5, -0,4]** |
| 3000 | 0,943 | 0,940 | 0,942 | 0,5, 0,25, 1,0 | +0,2 [+0,0, +0,6] | **-0,1 [-0,1, -0,0]** |
| 10000 | 0,945 | 0,945 | 0,945 | 0,25, 0,1, 0,5 | +0,0 [+0,0, +0,0] | -0,0 [-0,1, +0,0] |

**automa rumoroso, attenzione morbida**

| N | B2 spenta | B2 sostituisce (originale) | B2 mescolata | β scelto (3 semi) | mescolata − originale (punti) | mescolata − spenta (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,678 | 0,639 | 0,666 | 0,75, 0,75, 0,25 | **+2,7 [+2,0, +3,3]** | **-1,1 [-1,7, -0,6]** |
| 300 | 0,695 | 0,676 | 0,695 | 0,9, 0,25, 0,25 | **+2,0 [+1,4, +2,4]** | +0,1 [-0,3, +0,4] |
| 1000 | 0,706 | 0,688 | 0,713 | 0,0, 0,25, 0,5 | **+2,5 [+2,1, +3,0]** | **+0,7 [+0,4, +1,1]** |
| 3000 | 0,721 | 0,718 | 0,725 | 1,0, 0,5, 0,75 | **+0,6 [+0,3, +0,9]** | **+0,3 [+0,0, +0,5]** |
| 10000 | 0,731 | 0,724 | 0,731 | 1,0, 0,75, 0,75 | **+0,7 [+0,4, +1,0]** | +0,0 [-0,3, +0,4] |

**automa rumoroso, attenzione esatta**

| N | B2 spenta | B2 sostituisce (originale) | B2 mescolata | β scelto (3 semi) | mescolata − originale (punti) | mescolata − spenta (punti) |
|---|---|---|---|---|---|---|
| 100 | 0,661 | 0,673 | 0,681 | 0,75, 0,75, 0,75 | **+0,9 [+0,6, +1,1]** | **+2,1 [+1,7, +2,4]** |
| 300 | 0,693 | 0,697 | 0,699 | 0,9, 0,75, 0,25 | +0,2 [-0,1, +0,6] | **+0,6 [+0,2, +0,9]** |
| 1000 | 0,704 | 0,706 | 0,711 | 0,75, 0,5, 0,5 | **+0,5 [+0,1, +0,8]** | **+0,6 [+0,3, +1,0]** |
| 3000 | 0,721 | 0,722 | 0,725 | 0,1, 0,5, 0,75 | **+0,3 [+0,0, +0,5]** | **+0,3 [+0,1, +0,6]** |
| 10000 | 0,730 | 0,730 | 0,731 | 1,0, 0,75, 0,75 | +0,1 [-0,1, +0,3] | +0,1 [-0,1, +0,3] |

### Esp. 10 — B2 mescolata sulle serie caotiche: NRMSE a un passo, attenzione morbida (media geometrica di 3 semi)

| serie | N | B2 spenta | B2 sostituisce (originale) | B2 mescolata | β scelto |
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

### Esp. 10 — B2 mescolata sul richiamo ritardato (finestra T + 4): episodi richiamati per intero, combinazioni viste / mai viste, media di 3 semi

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

## Esperimento 11

Generato da `experiments/analysis_exp11.py` a partire da `experiments/results/exp11/`.

Macchina: AMD Ryzen 7 5825U with Radeon Graphics, 16 CPU logiche, 15.0 GB di RAM visibili; Python 3.12.3, numpy 2.5.4; Linux-7.0.0-44-generic-x86_64-with-glibc2.39; 1 thread per ogni metodo; limiti 30 min e 4 GB per prova; checksum di Syn2Pre corretti: sì.

### Esp. 11 — Parte 1: verifica controllata (bit ripetuti; accuratezza sul primo bit di ogni coppia)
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
### Esp. 11 — Parte 2: domanda elettrica oraria di un’abitazione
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
### Esp. 11 — Un’interrogazione in cui LF3 e 1-NN non sono d’accordo (N = 1000, maschera B)
Ora obiettivo 2010-03-14 12:00 (maschera B: LF3 vede solo i valori agli scostamenti −2, −1, +1, +2). Valore vero 1,78 kW; LF3 dice 2,48 kW, 1-NN dice 3,81 kW.

| finestra (scostamenti −4 … +2, kW; grassetto = visibile) | ruolo |
|---|---|
| 0,33 · 0,87 · **1,15** · **1,03** · 1,78 · **1,76** · **1,03** | interrogazione di test (finestra vera) |
| 0,54 · 0,83 · **0,91** · **1,05** · 3,81 · **1,86** · **0,65** | 1-NN: la finestra di addestramento più vicina; risponde il suo valore in t |
| 0,54 · 0,83 · **0,91** · **1,05** · 3,81 · **1,86** · **0,65** | testimone LF3, peso di attenzione 0,36 |
| 1,58 · 1,37 · **0,81** · **0,82** · 2,08 · **1,65** · **0,75** | testimone LF3, peso di attenzione 0,25 |
| 0,31 · 0,33 · **0,91** · **1,05** · 1,22 · **1,44** · **1,45** | testimone LF3, peso di attenzione 0,08 |

I tre testimoni più pesanti portano il 69,2 % dell’attenzione di LF3; la sua risposta è la media pesata dall’attenzione di tutte le finestre memorizzate in t, quindi un solo vicino insolito non può decidere da solo.

### Esp. 11 — emendamento: la finestra scelta in validazione (`analysis_exp11b.py`)

**Ogni metodo con la propria finestra, scelta in validazione: MAE sul test in kW (tra parentesi: h e impostazione scelte, e lo stesso metodo con l’h = 4 originale)** (1320 obiettivi di test, gli stessi per ogni h)

| N | metodo | A | B | C |
|---|---|---|---|---|
| 250 | ultimo valore / interp. lineare | 0,386 | 0,294 | 0,386 |
| 250 | 1-vicino più prossimo | 0,539 (h = 2; h = 4: 0,559) | 0,358 (h = 4; h = 4: 0,358) | 0,541 (h = 4; h = 4: 0,541) |
| 250 | k vicini più prossimi | 0,404 (h = 2, k = 20; h = 4: 0,441) | 0,300 (h = 2, k = 10; h = 4: 0,307) | 0,405 (h = 4, k = 20; h = 4: 0,405) |
| 250 | regressione ridge | 0,434 (h = 6, α = 10; h = 4: 0,421) | 0,294 (h = 2, α = 0.001; h = 4: 0,297) | 0,427 (h = 12, α = 10; h = 4: 0,413) |
| 250 | LF3 (codice originale) | 0,483 (h = 2, morbida; h = 4: 0,488) | 0,335 (h = 2, morbida; h = 4: 0,324) | 0,467 (h = 6, morbida; h = 4: 0,481) |
| 500 | ultimo valore / interp. lineare | 0,386 | 0,294 | 0,386 |
| 500 | 1-vicino più prossimo | 0,573 (h = 2; h = 4: 0,551) | 0,439 (h = 8; h = 4: 0,399) | 0,573 (h = 4; h = 4: 0,573) |
| 500 | k vicini più prossimi | 0,396 (h = 2, k = 50; h = 4: 0,422) | 0,295 (h = 2, k = 20; h = 4: 0,304) | 0,397 (h = 2, k = 50; h = 4: 0,395) |
| 500 | regressione ridge | 0,402 (h = 24, α = 10; h = 4: 0,412) | 0,295 (h = 4, α = 1; h = 4: 0,295) | 0,414 (h = 12, α = 0.001; h = 4: 0,407) |
| 500 | LF3 (codice originale) | 0,484 (h = 2, morbida; h = 4: 0,483) | 0,337 (h = 2, morbida; h = 4: 0,338) | 0,483 (h = 4, morbida; h = 4: 0,483) |
| 1 000 | ultimo valore / interp. lineare | 0,386 | 0,294 | 0,386 |
| 1 000 | 1-vicino più prossimo | 0,555 (h = 2; h = 4: 0,556) | 0,400 (h = 4; h = 4: 0,400) | 0,551 (h = 4; h = 4: 0,551) |
| 1 000 | k vicini più prossimi | 0,399 (h = 2, k = 50; h = 4: 0,414) | 0,290 (h = 2, k = 20; h = 4: 0,296) | 0,399 (h = 4, k = 50; h = 4: 0,399) |
| 1 000 | regressione ridge | 0,399 (h = 24, α = 10; h = 4: 0,417) | 0,295 (h = 2, α = 0.001; h = 4: 0,296) | 0,420 (h = 24, α = 10; h = 4: 0,410) |
| 1 000 | LF3 (codice originale) | 0,469 (h = 2, morbida; h = 4: 0,486) | 0,337 (h = 4, morbida; h = 4: 0,337) | 0,466 (h = 4, morbida; h = 4: 0,466) |
| 2 000 | ultimo valore / interp. lineare | 0,386 | 0,294 | 0,386 |
| 2 000 | 1-vicino più prossimo | 0,558 (h = 6; h = 4: 0,566) | 0,391 (h = 4; h = 4: 0,391) | 0,551 (h = 12; h = 4: 0,598) |
| 2 000 | k vicini più prossimi | 0,408 (h = 4, k = 50; h = 4: 0,408) | 0,282 (h = 2, k = 50; h = 4: 0,288) | 0,408 (h = 6, k = 20; h = 4: 0,399) |
| 2 000 | regressione ridge | 0,384 (h = 24, α = 1; h = 4: 0,409) | 0,295 (h = 4, α = 0.001; h = 4: 0,295) | 0,407 (h = 24, α = 0.001; h = 4: 0,406) |
| 2 000 | LF3 (codice originale) | 0,479 (h = 6, morbida; h = 4: 0,484) | 0,332 (h = 4, morbida; h = 4: 0,332) | 0,475 (h = 12, morbida; h = 4: 0,504) |
| 4 000 | ultimo valore / interp. lineare | 0,386 | 0,294 | 0,386 |
| 4 000 | 1-vicino più prossimo | 0,535 (h = 6; h = 4: 0,532) | 0,382 (h = 6; h = 4: 0,384) | 0,531 (h = 12; h = 4: 0,561) |
| 4 000 | k vicini più prossimi | 0,384 (h = 2, k = 50; h = 4: 0,389) | 0,284 (h = 2, k = 50; h = 4: 0,279) | 0,383 (h = 4, k = 50; h = 4: 0,383) |
| 4 000 | regressione ridge | 0,364 (h = 24, α = 1; h = 4: 0,387) | 0,294 (h = 12, α = 10; h = 4: 0,293) | 0,386 (h = 12, α = 0.001; h = 4: 0,387) |
| 4 000 | LF3 (codice originale) | 0,458 (h = 6, morbida; h = 4: 0,448) | 0,323 (h = 6, morbida; h = 4: 0,325) | 0,454 (h = 12, morbida; h = 4: 0,467) |
| 8 000 | ultimo valore / interp. lineare | 0,386 | 0,294 | 0,386 |
| 8 000 | 1-vicino più prossimo | 0,526 (h = 6; h = 4: 0,521) | 0,373 (h = 4; h = 4: 0,373) | 0,530 (h = 12; h = 4: 0,546) |
| 8 000 | k vicini più prossimi | 0,384 (h = 2, k = 50; h = 4: 0,392) | 0,281 (h = 4, k = 50; h = 4: 0,281) | 0,383 (h = 4, k = 50; h = 4: 0,383) |
| 8 000 | regressione ridge | 0,365 (h = 24, α = 0.001; h = 4: 0,391) | 0,295 (h = 12, α = 100; h = 4: 0,294) | 0,391 (h = 12, α = 0.001; h = 4: 0,392) |
| 8 000 | LF3 (codice originale) | 0,454 (h = 6, morbida; h = 4: 0,440) | 0,327 (h = 6, morbida; h = 4: 0,318) | 0,454 (h = 12, morbida; h = 4: 0,461) |

**Una finestra comune per ogni N (MAE di validazione più basso in media su quattro metodi e tre maschere): MAE sul test in kW, LF3 / 1-NN / miglior metodo di riferimento**

| N | h comune | A | B | C |
|---|---|---|---|---|
| 250 | 2 | 0,483 / 0,539 / 0,386 | 0,335 / 0,384 / 0,294 | 0,507 / 0,572 / 0,386 |
| 500 | 2 | 0,484 / 0,573 / 0,386 | 0,337 / 0,403 / 0,294 | 0,491 / 0,574 / 0,386 |
| 1 000 | 4 | 0,486 / 0,556 / 0,386 | 0,337 / 0,400 / 0,294 | 0,466 / 0,551 / 0,386 |
| 2 000 | 6 | 0,479 / 0,558 / 0,386 | 0,326 / 0,379 / 0,294 | 0,463 / 0,536 / 0,386 |
| 4 000 | 6 | 0,458 / 0,535 / 0,386 | 0,323 / 0,382 / 0,290 | 0,450 / 0,524 / 0,382 |
| 8 000 | 6 | 0,454 / 0,526 / 0,386 | 0,327 / 0,382 / 0,292 | 0,443 / 0,521 / 0,382 |

**Cosa aggiunge il secondo lato con la finestra comune: differenza di MAE in kW (negativa = B migliore), IC 95 % bootstrap a blocchi**

| N | h | LF3: B − C | LF3: B − A | 1-NN: B − C | 1-NN: B − A | ridge: B − C | ridge: B − A |
|---|---|---|---|---|---|---|---|
| 250 | 2 | **-0,172 [-0,193, -0,147]** | **-0,147 [-0,168, -0,127]** | **-0,187 [-0,220, -0,151]** | **-0,155 [-0,180, -0,128]** | **-0,117 [-0,127, -0,106]** | **-0,118 [-0,128, -0,108]** |
| 500 | 2 | **-0,154 [-0,175, -0,129]** | **-0,147 [-0,170, -0,122]** | **-0,171 [-0,201, -0,140]** | **-0,170 [-0,200, -0,136]** | **-0,112 [-0,123, -0,101]** | **-0,112 [-0,122, -0,101]** |
| 1 000 | 4 | **-0,129 [-0,155, -0,106]** | **-0,149 [-0,173, -0,123]** | **-0,151 [-0,182, -0,122]** | **-0,156 [-0,184, -0,124]** | **-0,114 [-0,124, -0,103]** | **-0,121 [-0,133, -0,108]** |
| 2 000 | 6 | **-0,137 [-0,159, -0,109]** | **-0,154 [-0,177, -0,130]** | **-0,157 [-0,186, -0,123]** | **-0,179 [-0,210, -0,147]** | **-0,112 [-0,123, -0,101]** | **-0,116 [-0,129, -0,102]** |
| 4 000 | 6 | **-0,126 [-0,152, -0,102]** | **-0,134 [-0,158, -0,113]** | **-0,141 [-0,179, -0,104]** | **-0,153 [-0,184, -0,123]** | **-0,094 [-0,104, -0,085]** | **-0,093 [-0,103, -0,084]** |
| 8 000 | 6 | **-0,117 [-0,138, -0,094]** | **-0,127 [-0,150, -0,106]** | **-0,138 [-0,167, -0,101]** | **-0,144 [-0,173, -0,116]** | **-0,098 [-0,108, -0,088]** | **-0,097 [-0,107, -0,087]** |

**LF3 meno ciascun metodo di riferimento con la finestra comune: differenza di MAE in kW (negativa = LF3 migliore)**

| N | h | maschera | − ultimo valore / interp. | − 1-NN | − k-NN | − ridge |
|---|---|---|---|---|---|---|
| 250 | 2 | A | **+0,097 [+0,074, +0,120]** | **-0,057 [-0,070, -0,041]** | **+0,079 [+0,061, +0,097]** | **+0,071 [+0,052, +0,093]** |
| 250 | 2 | B | **+0,041 [+0,030, +0,054]** | **-0,049 [-0,060, -0,038]** | **+0,036 [+0,024, +0,048]** | **+0,042 [+0,030, +0,054]** |
| 250 | 2 | C | **+0,122 [+0,095, +0,142]** | **-0,064 [-0,080, -0,050]** | **+0,104 [+0,081, +0,122]** | **+0,097 [+0,073, +0,117]** |
| 500 | 2 | A | **+0,099 [+0,069, +0,125]** | **-0,088 [-0,105, -0,071]** | **+0,089 [+0,065, +0,111]** | **+0,077 [+0,052, +0,100]** |
| 500 | 2 | B | **+0,043 [+0,029, +0,058]** | **-0,066 [-0,078, -0,056]** | **+0,042 [+0,030, +0,056]** | **+0,041 [+0,027, +0,056]** |
| 500 | 2 | C | **+0,105 [+0,080, +0,127]** | **-0,084 [-0,100, -0,068]** | **+0,094 [+0,075, +0,111]** | **+0,083 [+0,061, +0,104]** |
| 1 000 | 4 | A | **+0,100 [+0,070, +0,123]** | **-0,070 [-0,085, -0,054]** | **+0,071 [+0,052, +0,089]** | **+0,068 [+0,045, +0,089]** |
| 1 000 | 4 | B | **+0,043 [+0,026, +0,057]** | **-0,063 [-0,075, -0,053]** | **+0,041 [+0,026, +0,054]** | **+0,041 [+0,023, +0,056]** |
| 1 000 | 4 | C | **+0,081 [+0,055, +0,103]** | **-0,084 [-0,101, -0,070]** | **+0,067 [+0,050, +0,085]** | **+0,056 [+0,035, +0,077]** |
| 2 000 | 6 | A | **+0,094 [+0,066, +0,119]** | **-0,078 [-0,092, -0,065]** | **+0,060 [+0,043, +0,081]** | **+0,069 [+0,050, +0,090]** |
| 2 000 | 6 | B | **+0,032 [+0,017, +0,047]** | **-0,053 [-0,065, -0,041]** | **+0,029 [+0,015, +0,044]** | **+0,031 [+0,016, +0,047]** |
| 2 000 | 6 | C | **+0,077 [+0,047, +0,100]** | **-0,073 [-0,088, -0,062]** | **+0,055 [+0,035, +0,072]** | **+0,056 [+0,033, +0,073]** |
| 4 000 | 6 | A | **+0,072 [+0,053, +0,092]** | **-0,078 [-0,092, -0,064]** | **+0,064 [+0,049, +0,083]** | **+0,072 [+0,055, +0,091]** |
| 4 000 | 6 | B | **+0,029 [+0,012, +0,047]** | **-0,059 [-0,072, -0,048]** | **+0,034 [+0,018, +0,050]** | **+0,030 [+0,013, +0,049]** |
| 4 000 | 6 | C | **+0,064 [+0,041, +0,086]** | **-0,074 [-0,090, -0,060]** | **+0,067 [+0,051, +0,086]** | **+0,063 [+0,044, +0,081]** |
| 8 000 | 6 | A | **+0,068 [+0,045, +0,089]** | **-0,073 [-0,089, -0,059]** | **+0,066 [+0,049, +0,085]** | **+0,064 [+0,045, +0,083]** |
| 8 000 | 6 | B | **+0,033 [+0,016, +0,049]** | **-0,056 [-0,070, -0,045]** | **+0,035 [+0,022, +0,048]** | **+0,033 [+0,016, +0,051]** |
| 8 000 | 6 | C | **+0,058 [+0,032, +0,077]** | **-0,078 [-0,091, -0,062]** | **+0,062 [+0,044, +0,079]** | **+0,052 [+0,031, +0,069]** |

**Costo di LF3 per finestra (codice originale, 1 thread)**

| N | h | educazione s | interrogazione ms (mediana, morbida, media di A/B/C) | RAM di picco MB | salvato KB | stato invariato |
|---|---|---|---|---|---|---|
| 250 | 2 | 0,22 | 0,382 | 43 | 28 | sì |
| 250 | 4 | 0,23 | 0,400 | 43 | 40 | sì |
| 250 | 6 | 0,22 | 0,364 | 43 | 52 | sì |
| 250 | 8 | 0,22 | 0,377 | 43 | 64 | sì |
| 250 | 12 | 0,23 | 0,399 | 44 | 87 | sì |
| 250 | 24 | 0,25 | 0,456 | 44 | 158 | sì |
| 500 | 2 | 0,54 | 0,457 | 43 | 56 | sì |
| 500 | 4 | 0,61 | 0,478 | 43 | 80 | sì |
| 500 | 6 | 0,57 | 0,505 | 43 | 103 | sì |
| 500 | 8 | 0,58 | 0,517 | 43 | 127 | sì |
| 500 | 12 | 0,60 | 0,674 | 44 | 174 | sì |
| 500 | 24 | 0,85 | 0,695 | 44 | 315 | sì |
| 1 000 | 2 | 1,57 | 0,676 | 43 | 112 | sì |
| 1 000 | 4 | 1,61 | 0,710 | 43 | 159 | sì |
| 1 000 | 6 | 1,66 | 0,759 | 43 | 206 | sì |
| 1 000 | 8 | 1,70 | 0,781 | 43 | 253 | sì |
| 1 000 | 12 | 1,81 | 0,858 | 44 | 347 | sì |
| 1 000 | 24 | 2,36 | 1,097 | 46 | 628 | sì |
| 2 000 | 2 | 5,13 | 1,141 | 43 | 226 | sì |
| 2 000 | 4 | 5,39 | 1,199 | 44 | 320 | sì |
| 2 000 | 6 | 5,80 | 2,233 | 44 | 414 | sì |
| 2 000 | 8 | 5,91 | 1,314 | 44 | 508 | sì |
| 2 000 | 12 | 6,48 | 1,443 | 45 | 695 | sì |
| 2 000 | 24 | 7,47 | 1,806 | 48 | 1258 | sì |
| 4 000 | 2 | 18,18 | 2,004 | 43 | 455 | sì |
| 4 000 | 4 | 19,21 | 2,520 | 43 | 642 | sì |
| 4 000 | 6 | 20,26 | 2,627 | 45 | 830 | sì |
| 4 000 | 8 | 21,03 | 2,472 | 45 | 1017 | sì |
| 4 000 | 12 | 22,60 | 3,004 | 46 | 1393 | sì |
| 4 000 | 24 | 28,43 | 3,864 | 55 | 2518 | sì |
| 8 000 | 2 | 75,24 | 4,073 | 46 | 912 | sì |
| 8 000 | 4 | 86,06 | 4,453 | 47 | 1287 | sì |
| 8 000 | 6 | 89,98 | 4,619 | 49 | 1662 | sì |
| 8 000 | 8 | 93,39 | 5,069 | 49 | 2037 | sì |
| 8 000 | 12 | 102,13 | 5,878 | 54 | 2787 | sì |
| 8 000 | 24 | 121,80 | 8,394 | 71 | 5037 | sì |

Prove che hanno raggiunto un limite dichiarato: nessuna.
