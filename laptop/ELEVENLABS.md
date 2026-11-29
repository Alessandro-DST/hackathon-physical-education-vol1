# ElevenLabs: comandi vocali, musica di Natale, voce arrabbiata, pagina demo

Cosa fa il robot con ElevenLabs, com'è collegato ai due orchestratori di questo repo, e cosa serve per farlo
funzionare sul robot vero.

## Cosa fa

| Funzione | Come si usa | Dove sta nel codice |
|---|---|---|
| Comandi vocali | `just voice`: premi Invio e parla (registra 4 s), oppure scrivi il comando | [voice.py](voice.py), `COMMANDS` |
| Stop durante un ciclo | di' o scrivi `stop` / `ferma` / `basta` mentre il robot lavora: torna in HOME e si ferma | [voice.py](voice.py), `STOP_WORDS` |
| Musica di Natale durante le pick | box, Santa, lighthouse: la canzone parte con lo stage e si ferma quando lo stage finisce o dici stop | [voice.py](voice.py), `SONGS` |
| Voce arrabbiata quando sbaglia | in tutti e sei i task: dopo un tentativo fallito dice una frase a caso tra `MISS_LINES`, quando rinuncia una tra `GIVE_UP_LINES` | [voice.py](voice.py) |
| Pagina demo | `just demo`, poi apri http://localhost:8000 | [demo_web.py](demo_web.py), [demo.html](demo.html) |

### I sei task

Gli stage stanno in due orchestratori: lo stacking in [orchestrate.py](orchestrate.py) (`just run-all`), il task 3
in [orchestrate_task3.py](orchestrate_task3.py) (`just run-task3`). La voce e la pagina scelgono da sole quello giusto.

| Task (pagina) | Stage | Comando vocale | Orchestratore | Canta | Come capisce che ha sbagliato |
|---|---|---|---|---|---|
| `pick_box` | `box` | "box" / "scatola" | `run-task3` | sì | tempo scaduto |
| `pick_lighthouse` | `lighthouse` | "lighthouse" / "faro" | `run-task3` | sì | tempo scaduto |
| `pick_santa` | `santa` | "santa" / "babbo natale" | `run-task3` | sì | tempo scaduto |
| `stack_1` | `pick1` | "first" / "primo" | `run-all` | no | tempo scaduto |
| `stack_2` | `pick2` | "second" / "secondo" | `run-all` | no | tempo scaduto |
| `push` | `push` | "push" / "spingi" | `run-all` | no | tempo scaduto |

- **"Build the tower"** / "tutto" / "impila" / "costruisci la torre" esegue `pick1 → pick2 → push`.
- **"All objects"** / "oggetti" esegue `box → santa → lighthouse`.
- **Policy:** quelle in `STAGES` dei due orchestratori. Per provarne un'altra senza toccare il codice:
  `just demo --extra "--stage santa=outputs/pulled/pick_santa_dagger2_act"` (vale anche per `just voice`).

**Quando si arrabbia:** "tempo scaduto" vuol dire che il braccio non è tornato in HOME entro `max_seconds` dello
stage. La pinza non basta per capire se ha preso l'oggetto: nelle registrazioni si chiude quasi uguale con la
scatola o il faro in mano e a vuoto (circa 2,3 contro 2,2). Se il robot sbaglia ma torna comunque in HOME,
segnalalo tu: di' "you missed" / "sbagliato" o premi **Missed!** nella pagina, e il robot si arrabbia lo stesso.

Il controllo con la camera dopo gli stage di stacking è spento di default (`--no-check`): con i cubi tutti verdi
vede sempre "una torre da 1". Si riaccende con `just voice --check`.

## Replicare su un altro PC

Serve Linux (usa `arecord` e `aplay`), con [uv](https://docs.astral.sh/uv/) e [just](https://github.com/casey/just).

1. **Codice:** su questo PC fai commit e push. Sull'altro PC: `git pull`.
2. **Pacchetti di sistema:** `sudo apt install alsa-utils` (dà `arecord` e `aplay`, spesso già presenti).
3. **Pacchetti Python:** in `laptop/`, `uv sync`. Non serve altro: la pagina usa solo la libreria standard, la
   canzone viene decodificata con PyAV, che arriva già con LeRobot.
4. **`.env`:** non è nel repo (contiene la API key). Copialo da questo PC, oppure parti da
   [`.env.example`](.env.example) e compila:
   - `ELEVENLABS_API_KEY` (la stessa key va bene su più PC), `VOICE_MIC`, `VOICE_LANGUAGE`;
   - `FOLLOWER_PORT`, `LEADER_PORT`: cambiano da PC a PC, trovale con `just find-port`;
   - `CAMERAS`: anche le camere cambiano, trovale con `just find-cameras`. Devono chiamarsi `top` e `wrist`, come
     nei modelli.
5. **Calibrazione:** i file di leader e follower stanno in `~/.cache/huggingface/lerobot/calibration/`. Copiali da
   questo PC, oppure ricalibra. (Se liberi spazio, cancella solo `~/.cache/huggingface/datasets/`, mai questa cartella.)
6. **Modelli:** `just pull-model <nome>` per le policy in `STAGES` (vedi [MODELS.md](../MODELS.md)).
7. **Cache delle voci (opzionale):** copia `laptop/outputs/voice_cache/`: frasi e canzone già generate, così l'altro
   PC non spende crediti per rifarle.
8. **ModemManager:** se il PC lo ha, disattivalo (`sudo systemctl disable --now ModemManager`): interferisce con le
   porte `ttyACM` dei bracci.
9. **Verifica:** `just teleop` (i bracci rispondono), poi `just demo --dry-run` e apri http://localhost:8000, poi
   `just demo`.

## Da fare

### 1. Configurazione (una volta per laptop)

- [ ] API key su elevenlabs.io (Profile → API Keys) con accesso a **Text to Speech**, **Speech to Text** e **Music**.
- [ ] `.env`: `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` (opzionale), `VOICE_MIC` (`just voice --mics`),
      `VOICE_LANGUAGE` (`en`, `it`, oppure vuoto = automatico).

### 2. Provare senza robot

- [ ] `just demo --dry-run` e apri http://localhost:8000. Niente si muove: gli stage sono simulati, e circa uno su
      tre "sbaglia" apposta, così vedi e senti il robot arrabbiato (`--dry-miss`: sbagliano tutti).
- [ ] Prova dalla pagina o dal terminale: i task, **Build the tower**, **All objects**, **Missed!**, **STOP**
      (anche `Esc`), **Talk** (anche `T`).
- [ ] Il primo task che canta compone la canzone con ElevenLabs Music (ci mette un po', poi resta in cache). Se
      compare `music generation failed`, controlla il piano o la key: il robot va avanti lo stesso, senza musica.
- [ ] Con l'orchestratore vero ma senza braccio:
      `just demo --extra "--replay pick_santa_00:4 --n-action-steps 25"`, poi **Santa**: nella pagina si vedono le
      camere della registrazione.

### 3. Sul robot vero

- [ ] `just teleop` deve partire senza errori prima di `just demo`.
- [ ] `just demo --extra "--n-action-steps 25"`, poi un comando per volta. Tieni Ctrl-C o l'interruttore del braccio
      come stop di emergenza: lo stop a voce ci mette circa 5 secondi (4 di registrazione + trascrizione).
      **STOP** nella pagina, `Esc` nella pagina, o `stop` scritto nel terminale sono immediati.
- [ ] Controlla che durante una policy le camere nella pagina si muovano: le immagini arrivano dall'orchestratore
      (`--live outputs/live`, circa 5 al secondo), perché la pagina lascia le camere alla policy.

## Personalizzare

- **Parole dei comandi:** `COMMANDS` in [voice.py](voice.py). Vince il comando con più parole riconosciute; a pari
  merito vince quello più in alto nella lista ("push the tower" → push). Evita i numeri ("one", "1").
- **Frasi arrabbiate:** `MISS_LINES` e `GIVE_UP_LINES`. I tag tra parentesi quadre (`[angry]`, `[frustrated]`,
  `[annoyed]`, `[sighs]`, `[groans]`) li interpreta il modello `eleven_v3`: una frase con un tag usa quel modello,
  le altre `eleven_multilingual_v2`. Nella pagina i tag compaiono come etichette rosse.
- **Frasi a inizio stage:** `STAGE_LINES`.
- **Canzone:** il prompt `JINGLE_BELLS`, la durata `SONG_SECONDS` (30 s, va in loop se lo stage dura di più), il
  volume `SONG_VOLUME`. Se cambi il prompt viene composta una canzone nuova. **Non nominare canzoni o artisti nel
  prompt** ("Jingle Bells" compreso, anche se è di pubblico dominio): ElevenLabs Music rifiuta il prompt
  ("violated our Terms of Service"). Il prompt descrive lo stile: sonagli, pianoforte, glockenspiel, allegro.
- **Quali stage cantano:** il dizionario `SONGS` (nome stage → prompt).
- **Pagina:** [demo.html](demo.html) è un solo file HTML; nomi dei task in `LABELS`, facce del robot in `MOODS`.
  I pulsanti vengono da `TASKS` in [demo_web.py](demo_web.py).

## Crediti e cache

Ogni frase e la canzone vengono generate una sola volta e salvate in `outputs/voice_cache/`: ripeterle non costa
crediti. Costano crediti solo le frasi nuove, la prima composizione della canzone e ogni trascrizione di quello che
dici (Speech to Text). L'output degli orchestratori finisce in `outputs/voice_rollout.log`.
