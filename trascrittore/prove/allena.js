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
const [, , fase, K = 0, NN = 1] = process.argv, N = +process.env.N || 260, NP = 40;
const F3 = '/usr/share/sounds/sf2/FluidR3_GM.sf2', TI = '/usr/share/sounds/sf2/TimGM6mb.sf2', MS = '/usr/share/sounds/sf3/MuseScore_General_Lite.sf3';
const FX = [null, null, 'aecho=0.8:0.6:60|110:0.3|0.2', 'volume=6dB,alimiter=limit=0.35:level=0', 'treble=g=6,bass=g=-4', 'bass=g=6,treble=g=-6'];
const casi = []; for (let i = 0; i < N; i++) casi.push({ p: { ...brano(), prog: pick([24, 25, 27, 29, 30, 28]) }, sf: i % 3 === 2 ? MS : F3, fx: pick(FX), bleed: R() < .3, tr: true });
for (let i = 0; i < NP; i++) casi.push({ p: { ...brano(), prog: pick([25, 26, 27, 29]) }, sf: TI, fx: pick(FX), bleed: false, tr: false });
const f32 = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64'), d32 = s => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
async function dati() {
  wasm.setWasmPaths(path.dirname(require.resolve('@tensorflow/tfjs-backend-wasm/package.json')) + '/dist/'); await tf.setBackend('wasm'); await tf.ready();
  const dir = path.dirname(require.resolve('@spotify/basic-pitch/package.json')) + '/model', j = JSON.parse(fs.readFileSync(dir + '/model.json')), bin = fs.readFileSync(dir + '/group1-shard1of1.bin');
  const model = await tf.loadGraphModel(tf.io.fromMemory({ modelTopology: j.modelTopology, weightSpecs: j.weightsManifest[0].weights, weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length) }));
  for (let i = +K; i < casi.length; i += +NN) { const c = casi[i], g = genera('t' + i, c.p, c.bleed ? .25 : false, c.sf, c.fx), r = await M.inferisci(tf, model, g.x); fs.writeFileSync(TMP + '/c' + i + '.json', JSON.stringify({ vero: g.vero, x: f32(g.x), T: r.T, durata: r.durata, times: [...r.times], frames: f32(r.frames), onsets: f32(r.onsets) })); }
}
async function rete() {
  const X = [], Y = [], prova = [];
  casi.forEach((c, i) => { const o = JSON.parse(fs.readFileSync(TMP + '/c' + i + '.json')), x = d32(o.x), r = { T: o.T, durata: o.durata, times: o.times, frames: d32(o.frames), onsets: d32(o.onsets) }, g = { x, vero: o.vero }; if (!c.tr) return prova.push({ g, r });
    const n = M.estraiNote(r, { soglia: .3, armonici: false }), I = M.indizi(r, x, n), s = new Set(confronta(g.vero, n).coppie.map(z => z[1])); n.forEach((z, k) => { X.push(I[k]); Y.push(s.has(z) ? 1 : 0); }); });
  await tf.setBackend('cpu'); await tf.ready(); console.log('candidate', X.length, 'vere', Y.reduce((a, b) => a + b));
  const net = tf.sequential({ layers: [tf.layers.dense({ units: 32, activation: 'relu', inputShape: [X[0].length], kernelRegularizer: tf.regularizers.l2({ l2: 1e-4 }) }), tf.layers.dense({ units: 16, activation: 'relu' }), tf.layers.dense({ units: 1, activation: 'sigmoid' })] });
  net.compile({ optimizer: tf.train.adam(.004), loss: 'binaryCrossentropy' }); await net.fit(tf.tensor2d(X), tf.tensor2d(Y, [Y.length, 1]), { epochs: 14, batchSize: 256, verbose: 0, shuffle: true });
  const W = []; for (const l of net.layers) { const [w, b] = l.getWeights(); W.push([w.arraySync().map(r => r.map(v => +v.toFixed(4))), b.arraySync().map(v => +v.toFixed(4))]); }
  fs.writeFileSync(path.join(__dirname, '../src/pesi.js'), '// Pesi della verifica delle note, prodotti da prove/allena.js\nglobalThis.PESI=' + JSON.stringify(W) + ';\nif(typeof module==="object")module.exports=globalThis.PESI;\n');
  const punti = f => { let ok = 0, v = 0, n = 0, ab = 0, at = 0; for (const p of prova) { const q = f(p), s = confronta(p.g.vero, q); ok += s.ok; v += p.g.vero.length; n += q.length; const pres = new Set(s.coppie.map(z => z[0])); const k = new Map(); for (const z of p.g.vero) { if (!k.has(z.k0)) k.set(z.k0, []); k.get(z.k0).push(z); } for (const c of k.values()) if (c.length > 1) { at++; if (c.every(z => pres.has(z))) ab++; } } return `F1 ${(200 * ok / (v + n)).toFixed(1)}%  trovate ${(100 * ok / v).toFixed(1)}%  corrette ${(100 * ok / n).toFixed(1)}%  bicordi/accordi completi ${(100 * ab / at).toFixed(0)}%`; };
  console.log('SUONI MAI VISTI'); for (const s of [.4, .5, .6]) console.log('  prima, soglia', s, punti(p => M.estraiNote(p.r, { soglia: s })));
  for (const s of [.35, .45, .5, .6]) console.log('  con verifica, soglia', s, punti(p => M.trascrivi(p.r, p.g.x, W, { soglia: s })));
}
(fase === 'dati' ? dati() : rete()).catch(e => { console.error(e); process.exit(1); });
