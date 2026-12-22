# Trascrittore chitarra

Programma separato dallo Studio lezioni. Apri **Trascrittore.html** con Google Chrome: contiene già tutto e funziona anche senza internet.

- Audio da file, da una scheda di Chrome (YouTube, Spotify Web) o suonato dal vivo con il click
- Trascrizione in pentagramma e tablatura, anche con più note insieme, con correzione a mano
- Separazione in voce, chitarra e altri strumenti
- Velocità e tonalità indipendenti, loop, segnalibri, equalizzatore, note presenti in ogni punto
- Esporta PDF, MusicXML, MIDI, testo e WAV

## Sviluppo

`npm install && npm run build` ricrea `Trascrittore.html` da `src/`. In `prove/`: `banco.js` misura note e ritmo su parti note, `allena.js` rimette a punto la verifica delle note, `interfaccia.js` e `dalvivo.js` provano il programma in Chrome.

`Trascrittore.html` pesa circa 142 MB, oltre il limite di GitHub: nel progetto ci sono i sorgenti e i modelli (`modello/`), il file si ricrea con la build.

`prove/reali/` contiene i passaggi usati per i modelli addestrati su chitarra vera: conversione, prove su GuitarSet e addestramento della verifica (`src/pesi.js`) tenendo fuori a turno ogni chitarrista. Sono script di lavoro: i percorsi puntano a `/tmp/trascrittore`. `modello/strumenti.onnx` si ricrea con `prove/converti_modello.py`.

## Modelli e dati

- Note, primo ascolto: Basic Pitch di Spotify (Apache 2.0)
- Note, secondo ascolto: `guitar-fl` di xavriley/midi-transcription-models (MIT)
- Battiti: Beat This! small, Institute of Computational Perception, JKU Linz (MIT)
- Addestramento della verifica: GuitarSet, Xi e altri, 2018 (CC BY 4.0), più parti sintetiche
- Separazione: Demucs di Meta (MIT). Velocità e tonalità: Signalsmith Stretch (MIT)
