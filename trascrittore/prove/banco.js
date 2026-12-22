// Banco di prova: genera parti di chitarra note, le suona con un sintetizzatore, le trascrive e conta gli errori.
// Uso: NODE_PATH=<cartella node_modules con tfjs e basic-pitch> node prove/banco.js   (servono fluidsynth, ffmpeg e un soundfont)
const fs = require('fs'), path = require('path'), { execFileSync } = require('child_process');
const M = require('../src/motore.js'), TMP = process.env.TMP_BANCO || '/tmp/banco', SF = process.env.SF2 || '/usr/share/sounds/sf2/FluidR3_GM.sf2';
fs.mkdirSync(TMP, { recursive: true });
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, gauss = () => (rnd() + rnd() + rnd() + rnd() - 2) * 1.7;
// parti: [tick di inizio (12 per battito), durata, [note midi]]
const seq = (ms, d) => ms.map((m, i) => [i * d, d, [].concat(m)]);
const rip = (l, n) => Array.from({ length: n }, () => l).flat();
const P = {
  'riff in sedicesimi': { bpm: 100, prog: 27, ev: seq(rip([45, 48, 50, 52, 55, 52, 50, 48, 45, 57, 55, 52, 50, 52, 48, 50], 4), 3) },
  'assolo in terzine': { bpm: 120, prog: 29, ev: seq(rip([69, 72, 74, 76, 74, 72, 69, 67, 64, 67, 69, 72], 5), 4) },
  'arpeggio in ottavi': { bpm: 90, prog: 25, ev: seq(rip([48, 52, 55, 60, 64, 60, 55, 52, 45, 52, 57, 60, 64, 60, 57, 52], 3), 6) },
  'accordi aperti': { bpm: 100, prog: 25, ev: rip([[43, 47, 50, 55, 59, 67], [48, 52, 55, 60, 64], [40, 47, 52, 55, 59, 64], [50, 57, 62, 66]], 3).flatMap((c, i) => [[i * 24, 12, c], [i * 24 + 12, 6, c], [i * 24 + 18, 6, c]]) },
  'power chord distorti': { bpm: 130, prog: 30, ev: seq(rip([[40, 47, 52], [40, 47, 52], [43, 50, 55], [45, 52, 57], [40, 47, 52], [46, 53, 58], [45, 52, 57], [43, 50, 55]], 4), 6) },
  'ritmo misto': { bpm: 84, prog: 27, ev: rip([0, 1, 2, 3], 2).flatMap((_, b) => [[0, 9, [52]], [9, 3, [55]], [12, 4, [57]], [16, 4, [59]], [20, 4, [60]], [24, 6, [59]], [30, 6, [57]], [36, 12, [52]]].map(([a, d, c]) => [b * 48 + a, d, c])) },
};
const vlq = n => { const o = [n & 127]; while (n >>= 7) o.unshift((n & 127) | 128); return o; };
function midi(file, bpm, tracks) {
  const ch = (id, d) => Buffer.concat([Buffer.from(id), Buffer.from([d.length >>> 24, d.length >> 16 & 255, d.length >> 8 & 255, d.length & 255]), Buffer.from(d)]);
  const out = [ch('MThd', [0, 1, 0, tracks.length, 3, 192])];
  tracks.forEach(t => { const e = [[0, [0xC0 | t.ch, t.prog]], [0, [0xB0 | t.ch, 7, t.vol || 100]]];
    for (const n of t.notes) { const a = Math.round(n.t0 * 1920), b = Math.round(n.t1 * 1920); e.push([a, [0x90 | t.ch, n.m, n.v || 95]], [b, [0x80 | t.ch, n.m, 0]]); }
    e.sort((a, b) => a[0] - b[0] || (a[1][0] & 0xF0) - (b[1][0] & 0xF0)); let p = 0; const d = [0, 0xFF, 0x51, 3, 0x07, 0xA1, 0x20]; // 120 bpm: 1920 tick al secondo con 960; qui 960/battito
    for (const [t0, m] of e) { d.push(...vlq(t0 - p), ...m); p = t0; } d.push(0, 0xFF, 0x2F, 0); out.push(ch('MTrk', d)); });
  fs.writeFileSync(file, Buffer.concat(out));
}
function genera(nome, p, mix, sf = SF, fx = null) {
  const s = 60 / p.bpm / 12, lead = 0.5, vero = [];
  for (const [k, d, c, vv] of p.ev) { const j = gauss() * 0.007; c.forEach((m, i) => vero.push({ m, k0: k, t0: lead + k * s + j + i * (c.length > 3 ? .006 : .002), t1: lead + (k + d * .92) * s, v: vv || 85 + Math.round(rnd() * 25) })); }
  const tr = [{ ch: 0, prog: p.prog, notes: vero, vol: 100 }], fine = Math.max(...p.ev.map(e => e[0] + e[1]));
  if (mix) { const b = [], d = [], k = [];
    for (let q = 0; q < fine; q += 6) { b.push({ m: 28 + [0, 5, 7, 3][Math.floor(q / 48) % 4], t0: lead + q * s, t1: lead + (q + 5) * s }); d.push({ m: 42, t0: lead + q * s, t1: lead + q * s + .05, v: 80 }); if (q % 24 === 0) d.push({ m: 36, t0: lead + q * s, t1: lead + q * s + .1 }); if (q % 24 === 12) d.push({ m: 38, t0: lead + q * s, t1: lead + q * s + .1 }); if (q % 48 === 0) for (const m of [64, 67, 71]) k.push({ m, t0: lead + q * s, t1: lead + (q + 46) * s, v: 70 }); }
    tr.push({ ch: 1, prog: 33, notes: b, vol: 90 * (mix === true ? 1 : mix) | 0 }, { ch: 9, prog: 0, notes: d, vol: 90 * (mix === true ? 1 : mix) | 0 }, { ch: 2, prog: 4, notes: k, vol: 75 * (mix === true ? 1 : mix) | 0 }); }
  const f = path.join(TMP, nome.replace(/ /g, '_') + (mix ? '_mix' : '')); midi(f + '.mid', 120, tr);
  execFileSync('fluidsynth', ['-ni', '-g', '0.6', '-r', '44100', '-F', f + '.wav', sf, f + '.mid'], { stdio: 'ignore' });
  const raw = execFileSync('ffmpeg', ['-v', 'error', '-i', f + '.wav', ...(fx ? ['-af', fx] : []), '-ac', '1', '-ar', '22050', '-f', 'f32le', '-'], { maxBuffer: 1 << 28 });
  return { x: new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)), vero, lead, f };
}
function confronta(vero, note, tol = .05) { const usate = new Set(); let ok = 0; const dt = [], coppie = [];
  for (const v of vero) { let b = -1; note.forEach((n, i) => { if (!usate.has(i) && n.m === v.m && Math.abs(n.t0 - v.t0) < tol && (b < 0 || Math.abs(n.t0 - v.t0) < Math.abs(note[b].t0 - v.t0))) b = i; }); if (b >= 0) { usate.add(b); ok++; dt.push(note[b].t0 - v.t0); coppie.push([v, note[b]]); } }
  return { ok, mancanti: vero.length - ok, inPiu: note.length - ok, dt: dt.sort((a, b) => a - b)[dt.length >> 1] || 0, coppie }; }
module.exports = { P, genera, confronta, M, TMP };
if (require.main === module) (async () => {
  const tf = require('@tensorflow/tfjs'), dir = path.dirname(require.resolve('@spotify/basic-pitch/package.json')) + '/model', j = JSON.parse(fs.readFileSync(dir + '/model.json')), bin = fs.readFileSync(dir + '/group1-shard1of1.bin');
  const model = await tf.loadGraphModel(tf.io.fromMemory({ modelTopology: j.modelTopology, weightSpecs: j.weightsManifest[0].weights, weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length) }));
  const soglie = (process.env.SOGLIE || '0.5').split(',').map(Number);
  for (const mix of [false, true]) { console.log(mix ? '\n== DENTRO UN MIX (basso, batteria, piano), senza separazione ==' : '== CHITARRA DA SOLA ==');
    for (const [nome, p] of Object.entries(P)) { const g = genera(nome, p, mix), c = g.f + '.json'; let r;
      if (fs.existsSync(c) && !process.env.RIFAI) { const o = JSON.parse(fs.readFileSync(c)); r = { ...o, frames: Float32Array.from(o.frames), onsets: Float32Array.from(o.onsets) }; }
      else { r = await M.inferisci(tf, model, g.x); fs.writeFileSync(c, JSON.stringify({ ...r, frames: [...r.frames].map(v => +v.toFixed(4)), onsets: [...r.onsets].map(v => +v.toFixed(4)), times: [...r.times] })); }
      for (const soglia of soglie) { const n = M.trascrivi(r, g.x, (require('../src/pesi.js'), globalThis.PESI1), { soglia }), s = confronta(g.vero, n);
        // ritmo con il click: griglia nota. Conta le note giuste finite nella casella giusta
        const beats = M.grigliaFissa(p.bpm, g.lead, r.durata), d = M.scarto(n, beats), q = M.quantizza(n.map(z => ({ ...z, t0: z.t0 - d, t1: z.t1 - d })), beats);
        let rit = 0; for (const [v] of s.coppie) if (q.some(z => z.m === v.m && z.k0 === v.k0)) rit++;
        const env = mix ? M.forzaAudio(g.x) : M.forzaAttacchi(n, r.durata), bpm = M.stimaBpm(env), F1 = 2 * s.ok / (g.vero.length + n.length);
        console.log(`${nome.padEnd(22)} soglia ${soglia}  F1 ${(F1 * 100).toFixed(0).padStart(3)}%  giuste ${s.ok}/${g.vero.length}  in più ${s.inPiu}  ritardo ${(s.dt * 1000).toFixed(0)}ms  ritmo col click ${(100 * rit / Math.max(1, s.ok)).toFixed(0)}%  BPM stimati ${bpm.toFixed(1)} (veri ${p.bpm})`); } } }
})();
