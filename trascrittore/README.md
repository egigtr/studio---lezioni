# Trascrittore chitarra

Programma separato dallo Studio lezioni. Apri **Trascrittore.html** con Google Chrome: contiene già tutto e funziona anche senza internet.

- Audio da file, da una scheda di Chrome (YouTube, Spotify Web) o suonato dal vivo con il click
- Trascrizione in pentagramma e tablatura, anche con più note insieme, con correzione a mano
- Separazione in voce, chitarra e altri strumenti
- Velocità e tonalità indipendenti, loop, segnalibri, equalizzatore, note presenti in ogni punto
- Esporta PDF, MusicXML, MIDI, testo e WAV

## Sviluppo

`npm install && npm run build` ricrea `Trascrittore.html` da `src/`. In `prove/`: `banco.js` misura note e ritmo su parti note, `allena.js` rimette a punto la verifica delle note, `interfaccia.js` e `dalvivo.js` provano il programma in Chrome.

Prima della build serve `modello/strumenti.onnx`: lo crea `prove/converti_modello.py` dai pesi originali di Demucs (`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th`, salvati come `6s.th`) e dal pacchetto sorgente `demucs` in `src/`. Non è nel progetto perché è già dentro `Trascrittore.html`.

Riconoscimento delle note: modello Basic Pitch di Spotify (Apache 2.0). Separazione: Demucs di Meta (MIT). Velocità e tonalità: Signalsmith Stretch (MIT).
