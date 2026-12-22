# Trascrittore chitarra

Programma separato dallo Studio lezioni. Apri **Trascrittore.html** con Google Chrome: contiene già tutto e funziona anche senza internet.

- Audio da file, da una scheda di Chrome (YouTube, Spotify Web) o suonato dal vivo con il click
- Trascrizione in pentagramma e tablatura, anche con più note insieme, con correzione a mano
- Velocità e tonalità indipendenti, loop, segnalibri, equalizzatore, note presenti in ogni punto
- Esporta PDF, MusicXML, MIDI, testo e WAV

## Sviluppo

`npm install && npm run build` ricrea `Trascrittore.html` da `src/`. In `prove/`: `banco.js` misura note e ritmo su parti note, `allena.js` rimette a punto la verifica delle note, `interfaccia.js` e `dalvivo.js` provano il programma in Chrome.

Riconoscimento delle note: modello Basic Pitch di Spotify (Apache 2.0). Velocità e tonalità: Signalsmith Stretch (MIT).
