// Mette a punto la verifica (src/pesi.js) su parti casuali; la prova usa soundfont e suoni mai visti.
const fs = require('fs'), { execFileSync } = require('child_process'), tf = require('@tensorflow/tfjs'); const wasm = require('@tensorflow/tfjs-backend-wasm'), path = require('path');
const { genera, confronta, M, TMP } = require('./banco.js');
let sd = 12345; const R = () => (sd = (sd * 48271) % 2147483647) / 2147483647, ri = (a, b) => a + Math.floor(R() * (b - a + 1)), pick = a => a[ri(0, a.length - 1)];
const SCALE = [[0, 3, 5, 7, 10], [0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10]], FORME = [[0, 7, 12], [0, 7], [0, 5], [0, 4], [0, 3], [0, 12], [0, 8], [0, 9], [0, 7, 12, 16, 19, 24], [0, 7, 12, 15, 19, 24], [0, 7, 12, 16], [0, 4, 7], [0, 3, 7], [0, 7, 10, 16]];
const APERTI = [[43, 47, 50, 55, 59, 67], [48, 52, 55, 60, 64], [40, 47, 52, 55, 59, 64], [50, 57, 62, 66], [45, 52, 57, 60, 64], [45, 52, 57, 61, 64], [40, 47, 52, 56, 59, 64], [41, 48, 53, 57, 60, 65], [50, 57, 62, 65]];
function brano() { const root = ri(40, 52), sc = pick(SCALE), stile = pick(['mono', 'mono', 'bic', 'bic', 'acc', 'acc', 'pow', 'misto', 'arp']), ev = []; let k = 0, g = ri(0, 14), ult = null;
  const nota = i => root + 12 * Math.floor(i / sc.length) + sc[((i % sc.length) + sc.length) % sc.length];
  while (k < 16 * 12) { const d = pick([3, 3, 6, 6, 6, 12, 4]); g = Math.max(0, Math.min(sc.length * 3, g + ri(-3, 3))); let n = nota(g), c = [n];
    const s = stile === 'misto' ? pick(['mono', 'bic', 'acc']) : stile;
    if (s === 'bic') { const f = pick(FORME.slice(0, 8)); c = f.map(i => n + i); } else if (s === 'acc') { n = ri(40, 55); c = pick(FORME).map(i => n + i); if (R() < .35) c = pick(APERTI); } else if (s === 'pow') { n = ri(38, 52); c = [n, n + 7, n + 12]; }
    if (ult && s !== 'mono' && R() < .4) c = ult; ult = c; // accordi ribattuti
    c = c.filter(m => m <= 86); const lungo = s === 'arp' ? ri(12, 30) : d; if (!(R() < .1)) ev.push([k, lungo, c]); k += d; }
  // la stessa corda non suona due volte insieme: tronco la nota precedente uguale
  const f = ev.map(([a, d, c]) => c.map(m => [a, d, [m]])).flat(); for (const e of f) { const nx = f.find(o => o[0] > e[0] && o[2][0] === e[2][0]); if (nx) e[1] = Math.min(e[1], nx[0] - e[0]); }
  return { bpm: ri(75, 150), prog: 25, ev: f }; }
// 1) node prove/allena.js dati <k> <n>   genera la parte k di n (si possono lanciare insieme)   2) node prove/allena.js rete
// fingerstyle: basso e accompagnamento piano e lasciati risuonare, melodia più forte
function finger() { const sc = pick(SCALE.slice(1)), ton = ri(0, 11), ev = [], nota = (g, base) => base + (ton + 12 - base % 12) % 12 + 12 * Math.floor(g / 7) + sc[((g % 7) + 7) % 7], fm = ri(38, 62), fb = ri(38, 80), fa = ri(28, 62); let g = ri(3, 9);
  for (let b = 0; b < 6; b++) { const gr = ri(0, 6), acc = [0, 2, 4].map(i => nota(gr + i, 48)), L = pick([24, 48]); for (let k = 0; k < 48; k += 24) { ev.push([b * 48 + k, L === 24 ? 24 : 48 - k, [Math.max(40, nota(gr, 36) + (k ? pick([0, 7]) : 0))], fb + ri(-8, 8)]); if (R() < .35) ev.push([b * 48 + k, 24, pick([acc, acc.slice(1), acc.slice(0, 2)]), fa + ri(-6, 6)]); else for (let q = 6; q < 24; q += 6) if (R() < .6) ev.push([b * 48 + k + q, 30 - q, [pick(acc)], fa + ri(-6, 6)]); }
    for (let k = 0; k < 48;) { const d = pick([6, 6, 12, 12, 18, 24, 3]); g = Math.max(0, Math.min(12, g + ri(-2, 2))); if (R() < .85) ev.push([b * 48 + k, d + 3, [nota(g, 60)], Math.min(120, fm + 35 + ri(-10, 12))]); k += d; } }
  const m = new Map(); for (const [a, d, c, v] of ev) for (const n of c) { const k = a + ':' + n; if (n <= 86 && (!m.has(k) || m.get(k)[3] < v)) m.set(k, [a, d, [n], v]); } const f = [...m.values()].sort((a, b) => a[0] - b[0]); for (const e of f) { const nx = f.find(o => o[0] > e[0] && o[2][0] === e[2][0]); if (nx) e[1] = Math.min(e[1], nx[0] - e[0]); } return { bpm: ri(55, 100), prog: 25, ev: f }; }
const [, , fase, K = 0, NN = 1] = process.argv, N = +process.env.N || 260, NP = 40;
const F3 = '/usr/share/sounds/sf2/FluidR3_GM.sf2', TI = '/usr/share/sounds/sf2/TimGM6mb.sf2', MS = '/usr/share/sounds/sf3/MuseScore_General_Lite.sf3';
const FX = [null, null, 'aecho=0.8:0.6:60|110:0.3|0.2', 'volume=6dB,alimiter=limit=0.35:level=0', 'treble=g=6,bass=g=-4', 'bass=g=6,treble=g=-6'];
FX.push('aecho=0.8:0.7:37|61|97|151:0.35|0.3|0.22|0.15', 'acompressor=threshold=0.05:ratio=4:makeup=4,aecho=0.8:0.6:45|83:0.3|0.2');
const casi = []; for (let i = 0; i < N; i++) casi.push({ p: i % 5 < 2 ? { ...finger(), prog: pick([24, 25, 25, 27]) } : { ...brano(), prog: pick([24, 25, 27, 29, 30, 28]) }, sf: i % 3 === 2 ? MS : F3, fx: pick(FX), bleed: R() < .3, tr: true });
for (let i = 0; i < NP; i++) casi.push({ finger: i % 2, p: i % 2 ? { ...finger(), prog: pick([24, 25]) } : { ...brano(), prog: pick([25, 26, 27, 29]) }, sf: TI, fx: pick(FX), bleed: false, tr: false });
const f32 = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64'), d32 = s => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
async function dati() {
  wasm.setWasmPaths(path.dirname(require.resolve('@tensorflow/tfjs-backend-wasm/package.json')) + '/dist/'); await tf.setBackend('wasm'); await tf.ready();
  const dir = path.dirname(require.resolve('@spotify/basic-pitch/package.json')) + '/model', j = JSON.parse(fs.readFileSync(dir + '/model.json')), bin = fs.readFileSync(dir + '/group1-shard1of1.bin');
  const model = await tf.loadGraphModel(tf.io.fromMemory({ modelTopology: j.modelTopology, weightSpecs: j.weightsManifest[0].weights, weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length) }));
  for (let i = +K; i < casi.length; i += +NN) { const c = casi[i], g = genera('t' + i, c.p, c.bleed ? .25 : false, c.sf, c.fx), r = await M.inferisci(tf, model, g.x); fs.writeFileSync(TMP + '/c' + i + '.json', JSON.stringify({ vero: g.vero, x: f32(g.x), T: r.T, durata: r.durata, times: [...r.times], frames: f32(r.frames), onsets: f32(r.onsets) })); }
}
async function rete() {
  const X = [], Y = [], prova = [];
  casi.forEach((c, i) => { const o = JSON.parse(fs.readFileSync(TMP + '/c' + i + '.json')), x = d32(o.x), r = { T: o.T, durata: o.durata, times: o.times, frames: d32(o.frames), onsets: d32(o.onsets) }, g = { x, vero: o.vero }; if (!c.tr) return prova.push({ g, r, finger: c.finger });
    const n = M.estraiNote(r, { soglia: .3, armonici: false }), I = M.indizi(r, x, n), s = new Set(confronta(g.vero, n).coppie.map(z => z[1])); n.forEach((z, k) => { X.push(I[k]); Y.push(s.has(z) ? 1 : 0); }); });
  await tf.setBackend('cpu'); await tf.ready(); console.log('candidate', X.length, 'vere', Y.reduce((a, b) => a + b));
  const net = tf.sequential({ layers: [tf.layers.dense({ units: 32, activation: 'relu', inputShape: [X[0].length], kernelRegularizer: tf.regularizers.l2({ l2: 1e-4 }) }), tf.layers.dense({ units: 16, activation: 'relu' }), tf.layers.dense({ units: 1, activation: 'sigmoid' })] });
  net.compile({ optimizer: tf.train.adam(.004), loss: 'binaryCrossentropy' }); await net.fit(tf.tensor2d(X), tf.tensor2d(Y, [Y.length, 1]), { epochs: 14, batchSize: 256, verbose: 0, shuffle: true });
  const W = []; for (const l of net.layers) { const [w, b] = l.getWeights(); W.push([w.arraySync().map(r => r.map(v => +v.toFixed(4))), b.arraySync().map(v => +v.toFixed(4))]); }
  fs.writeFileSync(path.join(__dirname, '../src/pesi.js'), '// Pesi della verifica delle note, prodotti da prove/allena.js\nglobalThis.PESI=' + JSON.stringify(W) + ';\nif(typeof module==="object")module.exports=globalThis.PESI;\n');
  let gruppo = 0; const punti = f => { let ok = 0, v = 0, n = 0, ab = 0, at = 0; for (const p of prova.filter(p => p.finger === gruppo)) { const q = f(p), s = confronta(p.g.vero, q); ok += s.ok; v += p.g.vero.length; n += q.length; const pres = new Set(s.coppie.map(z => z[0])); const k = new Map(); for (const z of p.g.vero) { if (!k.has(z.k0)) k.set(z.k0, []); k.get(z.k0).push(z); } for (const c of k.values()) if (c.length > 1) { at++; if (c.every(z => pres.has(z))) ab++; } } return `F1 ${(200 * ok / (v + n)).toFixed(1)}%  trovate ${(100 * ok / v).toFixed(1)}%  corrette ${(100 * ok / n).toFixed(1)}%  bicordi/accordi completi ${(100 * ab / at).toFixed(0)}%`; };
  const vecchi = process.env.VECCHI && require(process.env.VECCHI); for (gruppo of [0, 1]) { console.log(gruppo ? 'FINGERSTYLE, SUONI MAI VISTI' : 'RIFF E ACCORDI, SUONI MAI VISTI'); console.log('  solo modello .5', punti(p => M.estraiNote(p.r, { soglia: .5 }))); if (vecchi) console.log('  pesi di prima .5', punti(p => M.trascrivi(p.r, p.g.x, vecchi, { soglia: .5 }))); for (const s of [.3, .4, .5]) console.log('  pesi nuovi', s, punti(p => M.trascrivi(p.r, p.g.x, W, { soglia: s }))); }
}
(fase === 'dati' ? dati() : rete()).catch(e => { console.error(e); process.exit(1); });
