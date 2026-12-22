// Secondo ascolto: due modelli compresi nel file, eseguiti dal processore.
// - note: rete addestrata su registrazioni vere di chitarra (xavriley/midi-transcription-models, licenza MIT)
// - battiti: Beat This! small (Institute of Computational Perception, JKU Linz, licenza MIT)
const Orecchio = (() => {
  const sess = {};
  async function apri(id) { if (sess[id]) return sess[id]; await Separatore.prepara(); return sess[id] = await ort.InferenceSession.create(await Separatore.dati(id), { executionProviders: ['wasm'] }); }
  function fft(n) { const R = new Uint16Array(n), C = new Float64Array(n / 2), Z = new Float64Array(n / 2), H = new Float64Array(n), b = Math.log2(n), re = new Float64Array(n), im = new Float64Array(n); for (let i = 0; i < n; i++) { let r = 0; for (let k = 0; k < b; k++) r |= (i >> k & 1) << (b - 1 - k); R[i] = r; H[i] = .5 - .5 * Math.cos(2 * Math.PI * i / n); } for (let i = 0; i < n / 2; i++) { C[i] = Math.cos(2 * Math.PI * i / n); Z[i] = -Math.sin(2 * Math.PI * i / n); }
    return (x, da, out, o, pot) => { const N = x.length; im.fill(0); for (let i = 0; i < n; i++) { let j = da + i; if (j < 0) j = -j; else if (j >= N) j = 2 * N - 2 - j; re[R[i]] = (x[j] || 0) * H[i]; } for (let L = 2; L <= n; L <<= 1) { const h = L >> 1, st = n / L; for (let i = 0; i < n; i += L) for (let j = 0; j < h; j++) { const c = C[j * st], s = Z[j * st], a = i + j, q = a + h, tr = re[q] * c - im[q] * s, ti = re[q] * s + im[q] * c; re[q] = re[a] - tr; im[q] = im[a] - ti; re[a] += tr; im[a] += ti; } } for (let i = 0; i <= n / 2; i++) { const p = re[i] * re[i] + im[i] * im[i]; out[o + i] = pot ? p : Math.sqrt(p); } }; }
  const f2048 = fft(2048), f1024 = fft(1024);
  // x a 16000 Hz -> { on, fr, T }, 100 fotogrammi al secondo; finestre di 10 s, di ognuna tengo gli 8 s centrali
  const W = 1001, F = 1025; let operai = null;
  function lavora() { let s; onmessage = async e => { const m = e.data; try { if (m.wasm) { ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error'; ort.env.wasm.wasmBinary = m.wasm; ort.env.wasm.wasmPaths = { mjs: m.mjs }; s = await ort.InferenceSession.create(m.modello, { executionProviders: ['wasm'] }); return postMessage({ pronto: 1 }); } const r = await s.run({ p: new ort.Tensor('float32', m.p, [1, 1, m.W, m.F]) }, ['on', 'fr']); postMessage({ k: m.k, on: r.on.data, fr: r.fr.data }); } catch (x) { postMessage({ errore: String(x?.message || x) }); } }; }
  async function assumi(n) { await Separatore.prepara(); const mod = await Separatore.dati('modChitarra'), src = [...document.scripts].find(z => z.dataset.ort)?.textContent, url = URL.createObjectURL(new Blob([src + ';(' + lavora + ')()'], { type: 'text/javascript' })), out = [];
    await Promise.all(Array.from({ length: n }, () => new Promise((ok, no) => { const w = new Worker(url); out.push(w); w.onerror = x => no(new Error(x.message || 'processo non avviato')); w.onmessage = e => e.data.pronto ? ok() : no(new Error(e.data.errore)); w.postMessage({ wasm: ort.env.wasm.wasmBinary, mjs: ort.env.wasm.wasmPaths.mjs, modello: mod }); }))); return out; }
  async function chitarra(x, progresso) {
    const T = Math.floor(x.length / 160) + 1, on = new Float32Array(T * 88), fr = new Float32Array(T * 88), n = Math.max(1, Math.ceil(x.length / 128000)); let fatti = 0, pros = 0;
    const finestra = k => { const w = new Float32Array(160000), da = k * 128000 - 16000, p = new Float32Array(W * F); for (let i = Math.max(0, -da); i < 160000 && da + i < x.length; i++) w[i] = x[da + i]; for (let t = 0; t < W; t++) f2048(w, t * 160 - 1024, p, t * F, true); return p; };
    const metti = (k, o, f) => { for (const [a, b] of [[o, on], [f, fr]]) for (let t = 0; t < 800 && k * 800 + t < T; t++) b.set(a.subarray((100 + t) * 88, (101 + t) * 88), (k * 800 + t) * 88); };
    await progresso?.(0); try { operai ??= await assumi(Math.max(1, Math.min(3, n, (navigator.hardwareConcurrency || 4) - 1))); } catch (e) { console.warn('processi paralleli non disponibili', e); operai = []; }
    if (operai.length) { try { await Promise.all(operai.map(async w => { while (pros < n) { const k = pros++, p = finestra(k), r = await new Promise((ok, no) => { w.onerror = x => no(new Error(x.message)); w.onmessage = e => e.data.errore ? no(new Error(e.data.errore)) : ok(e.data); w.postMessage({ k, p, W, F }, [p.buffer]); }); metti(k, r.on, r.fr); await progresso?.(++fatti / n); } })); } finally { operai.forEach(w => w.terminate()); operai = null; } return { on, fr, T }; }
    operai = null; const s = await apri('modChitarra'); for (let k = 0; k < n; k++) { await progresso?.(k / n); const r = await s.run({ p: new ort.Tensor('float32', finestra(k), [1, 1, W, F]) }, ['on', 'fr']); metti(k, r.on.data, r.fr.data); }
    return { on, fr, T };
  }
  let mel; function filtri() { if (mel) return mel; const S = f => f < 1000 ? f * 3 / 200 : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27), Z = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp(Math.log(6.4) / 27 * (m - 15)), a = S(30), b = S(11000), P = Array.from({ length: 130 }, (_, i) => Z(a + (b - a) * i / 129)); return mel = Array.from({ length: 128 }, (_, m) => { const o = []; for (let k = 0; k <= 512; k++) { const f = k * 11025 / 512, v = Math.min((f - P[m]) / (P[m + 1] - P[m]), (P[m + 2] - f) / (P[m + 2] - P[m + 1])); if (v > 0) o.push([k, v]); } return o; }); }
  // x a 22050 Hz -> logit di battito e di uno, 50 al secondo
  async function battiti(x, progresso) { let pk = 1e-4; for (const v of x) pk = Math.max(pk, Math.abs(v)); const o = []; for (const g of [.8, .3]) o.push(await ascolta(x.map(v => v * g / pk), p => progresso?.((o.length + p) / 2))); const m = k => o[0][k].map((v, i) => (v + o[1][k][i]) / 2); return { B: m('B'), D: m('D') }; } // media di due volumi: il modello è sensibile al livello
  async function ascolta(x, progresso) {
    const s = await apri('modBattiti'), T = Math.floor(x.length / 441) + 1, me = new Float32Array(T * 128), sp = new Float32Array(513), fi = filtri(), B = new Float32Array(T).fill(-20), D = new Float32Array(T).fill(-20);
    for (let t = 0; t < T; t++) { f1024(x, t * 441 - 512, sp, 0, false); for (let m = 0; m < 128; m++) { let v = 0; for (const [k, w] of fi[m]) v += sp[k] * w; me[t * 128 + m] = Math.log1p(1000 * v / 32); } }
    for (let a = 0; !a || a < T - 12; a += 1488) { await progresso?.(a / T); const w = new Float32Array(1500 * 128), n = Math.min(1500, T - a); w.set(me.subarray(a * 128, (a + n) * 128)); const r = await s.run({ input_spectrogram: new ort.Tensor('float32', w, [1, 1500, 128]) }); for (let i = a ? 6 : 0; i < n; i++) { B[a + i] = r.beat.data[i]; D[a + i] = r.downbeat.data[i]; } }
    return { B, D };
  }
  return { chitarra, battiti };
})();
