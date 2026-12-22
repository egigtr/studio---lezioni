// Motore di trascrizione: funzioni pure, usate sia dal programma sia dalle prove (prove/).
(function (root, make) { if (typeof module === 'object' && module.exports) module.exports = make(); else root.Motore = make(); })(globalThis, function () {
  const SR = 22050, HOP = 256, WIN = SR * 2 - HOP, OVER = 30, PAD = OVER / 2 * HOP, STEP = WIN - OVER * HOP;
  const KEEP = 142, MIDI0 = 21, NP = 88, TPB = 12; // TPB: suddivisioni per battito (12 = sedicesimi e terzine)

  // ---- 1. modello: audio mono a 22050 Hz -> probabilità di nota e di attacco per ogni istante ----
  async function inferisci(tf, model, x, progresso) {
    const nWin = Math.max(1, Math.ceil(x.length / STEP)), T = nWin * KEEP;
    const frames = new Float32Array(T * NP), onsets = new Float32Array(T * NP), times = new Float64Array(T);
    for (let w = 0; w < nWin; w++) {
      const buf = new Float32Array(WIN), from = w * STEP - PAD;
      for (let i = Math.max(0, -from); i < WIN && from + i < x.length; i++) buf[i] = x[from + i];
      const out = tf.tidy(() => model.execute(tf.tensor(buf, [1, WIN, 1]), ['Identity_1', 'Identity_2']));
      const [f, o] = await Promise.all(out.map(t => t.data())); out.forEach(t => t.dispose());
      frames.set(f.subarray(OVER / 2 * NP, (OVER / 2 + KEEP) * NP), w * KEEP * NP);
      onsets.set(o.subarray(OVER / 2 * NP, (OVER / 2 + KEEP) * NP), w * KEEP * NP);
      for (let i = 0; i < KEEP; i++) times[w * KEEP + i] = (w * STEP + i * HOP) / SR;
      if (progresso) await progresso((w + 1) / nWin);
    }
    return { frames, onsets, times, T, durata: x.length / SR };
  }

  // ---- 2. dalle probabilità alle note ----
  // soglia: 0..1, più bassa = più note (anche incerte)
  function estraiNote(r, { soglia = 0.5, min = 40, max = 88, minDur = 0.05, armonici = true } = {}) {
    const { frames: F, onsets: O, times, T } = r, thF = 0.3 * (0.5 + soglia), notes = [];
    const lo = Math.max(0, min - MIDI0), hi = Math.min(NP - 1, max - MIDI0);
    for (let p = lo; p <= hi; p++) {
      const on = []; // picchi di attacco
      for (let t = 0; t < T; t++) {
        const v = O[t * NP + p]; if (v < soglia) continue;
        if ((t > 0 && O[(t - 1) * NP + p] > v) || (t + 1 < T && O[(t + 1) * NP + p] >= v)) continue;
        if (on.length && times[t] - times[on.at(-1)] < 0.05) { if (v > O[on.at(-1) * NP + p]) on[on.length - 1] = t; continue; }
        on.push(t);
      }
      on.forEach((t0, k) => {
        const stop = on[k + 1] ?? T; let t = t0 + 1, gap = 0, sum = F[t0 * NP + p], n = 1, peak = 0;
        while (t < stop && gap < 8) { const v = F[t * NP + p]; if (v < thF) gap++; else gap = 0; sum += v; n++; if (v > peak) peak = v; t++; }
        const end = Math.max(t0 + 1, t - gap);
        if (peak < thF) return;
        // affino l'istante dell'attacco tra un fotogramma e l'altro
        const a = O[(t0 - 1) * NP + p] || 0, b = O[t0 * NP + p], c = O[(t0 + 1) * NP + p] || 0, den = a + c - 2 * b;
        const sh = den < 0 ? Math.max(-.5, Math.min(.5, (a - c) / (2 * den))) : 0;
        const s = times[t0] + sh * HOP / SR, e = times[Math.min(T - 1, end)];
        if (e - s < minDur) return;
        notes.push({ m: p + MIDI0, t0: Math.max(0, s), t1: e, conf: Math.min(1, 0.5 * b + 0.5 * peak), on: b, forza: peak });
      });
    }
    notes.sort((a, b) => a.t0 - b.t0 || a.m - b.m);
    if (!armonici) return notes;
    // un armonico (ottava, dodicesima...) che nasce insieme a una nota più grave ed è molto più debole non è una nota suonata
    return notes.filter(n => !notes.some(q => q.m < n.m && [12, 19, 24, 28, 31].includes(n.m - q.m) &&
      Math.abs(q.t0 - n.t0) < 0.045 && n.conf < q.conf * 0.72));
  }

  // ---- 2b. verifica: ogni nota candidata viene ricontrollata sul suono vero ----
  // Il modello segna spesso come note anche gli armonici e le corde che stanno già risuonando:
  // qui misuro se in quell'istante quella nota è davvero cresciuta e quanto dipende da note più gravi.
  const NF = 4096, REV = new Uint16Array(NF), COS = new Float32Array(NF / 2), SIN = new Float32Array(NF / 2), HANN = new Float32Array(NF);
  for (let i = 0; i < NF; i++) { let r = 0; for (let b = 0; b < 12; b++) r |= (i >> b & 1) << (11 - b); REV[i] = r; HANN[i] = .5 - .5 * Math.cos(2 * Math.PI * i / NF); }
  for (let i = 0; i < NF / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / NF); SIN[i] = -Math.sin(2 * Math.PI * i / NF); }
  function spettro(x, from) {
    const re = new Float32Array(NF), im = new Float32Array(NF), out = new Float32Array(NF / 2);
    for (let i = 0; i < NF; i++) re[REV[i]] = (x[from + i] || 0) * HANN[i];
    for (let L = 2; L <= NF; L <<= 1) { const h = L >> 1, st = NF / L; for (let i = 0; i < NF; i += L) for (let j = 0; j < h; j++) { const c = COS[j * st], s = SIN[j * st], a = i + j, b = a + h, tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c; re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti; } }
    for (let i = 0; i < NF / 2; i++) out[i] = Math.hypot(re[i], im[i]); return out;
  }
  const hz = m => 440 * 2 ** ((m - 69) / 12);
  const livello = (sp, f) => { const k = f * NF / SR, a = Math.max(1, Math.floor(k * .985)), b = Math.min(NF / 2 - 1, Math.ceil(k * 1.015)); let v = 0; for (let i = a; i <= b; i++) if (sp[i] > v) v = sp[i]; return 20 * Math.log10(v + 1e-4); };
  function indizi(r, x, notes) {
    const cache = new Map(), sp = i => { i = Math.round(i / 128) * 128; if (!cache.has(i)) { if (cache.size > 400) cache.clear(); cache.set(i, spettro(x, i)); } return cache.get(i); };
    const F = r.frames, idx = t => Math.max(0, Math.min(r.T - 1, Math.round(t * SR / HOP)));
    const cl = (v, a, b) => Math.max(a, Math.min(b, v));
    // la stessa nota suonata da poco: se ora è più debole di allora, sta risuonando e non è stata ribattuta
    const sopra = (n, near) => near.filter(q => [12, 19, 24].includes(q.m - n.m)).sort((a, b) => b.on - a.on)[0];
    const risuona = (n, e1, f, su, i0) => {
      const v = notes.filter(q => q.m === n.m && q.t0 < n.t0 - .05 && q.t0 > n.t0 - 2).sort((a, b) => b.on - a.on)[0], lv = v ? livello(sp(Math.round(v.t0 * SR)), f) : 0, mezzo = livello(sp(i0 - NF / 2 - 1100), f);
      const forte = Math.max(...notes.filter(q => Math.abs(q.t0 - n.t0) < .05).map(q => q.on * q.forza));
      return [v ? 1 : 0, v ? cl((e1 - lv) / 12, -2, 1) : .3, v ? cl(n.on - v.on, -1, 1) : 0, v ? cl(n.t0 - v.t0, 0, 2) - 1 : 1, cl((e1 - mezzo) / 12, -1, 2), su ? 1 : 0, su ? cl(n.on - su.on, -1, 1) : 0, n.on * n.forza / forte * 2 - 1];
    };
    return notes.map(n => {
      const f = hz(n.m), i0 = Math.round(n.t0 * SR), dopo = sp(i0), prima = sp(i0 - NF - 200), e1 = livello(dopo, f), e2 = livello(dopo, 2 * f), e3 = livello(dopo, 3 * f);
      let mx = -80; for (let m = 36; m <= 96; m++) { const v = livello(dopo, hz(m)); if (v > mx) mx = v; }
      const near = notes.filter(q => q !== n && Math.abs(q.t0 - n.t0) < .05), sotto = notes.filter(q => q.m < n.m && q.t0 < n.t0 + .05 && q.t1 > n.t0 + .03);
      const arm = d => sotto.filter(q => d.includes(n.m - q.m)), ott = arm([12]), alt = arm([19, 24, 28, 31, 34, 36]), rad = [...ott, ...alt].sort((a, b) => b.forza - a.forza)[0];
      // quanto il fondamentale di questa nota sporge rispetto agli armonici vicini della nota più grave
      let sporge = 1, regge = 0; if (rad) { const fr = hz(rad.m), h = Math.round(f / fr); sporge = cl((e1 - (livello(dopo, fr * (h - 1)) + livello(dopo, fr * (h + 1))) / 2) / 20, -2, 2); regge = cl((e2 - livello(dopo, fr * (2 * h - 1))) / 20, -2, 2); }
      const gia = notes.find(q => q !== n && q.m === n.m && q.t0 < n.t0 - .03 && q.t1 > n.t0 - .08), p = n.m - MIDI0, t = idx(n.t0);
      let pre = 0, post = 0; for (let k = 2; k < 6; k++) { pre += F[Math.max(0, t - k) * NP + p] / 4; post += F[Math.min(r.T - 1, t + k) * NP + p] / 4; }
      const onMax = Math.max(n.on, ...near.map(q => q.on)), fMax = Math.max(n.forza, ...near.map(q => q.forza), ...sotto.map(q => q.forza));
      return [n.on * 2 - 1, n.forza * 2 - 1, cl((n.t1 - n.t0) * 3, 0, 2) - 1, n.on / onMax * 2 - 1, n.forza / fMax * 2 - 1, cl((e1 - livello(prima, f)) / 20, -1, 2), cl((e2 - livello(prima, 2 * f)) / 20, -1, 2),
        cl((mx - e1) / 30, 0, 2), cl((e1 - e2) / 20, -2, 2), cl((e2 - e3) / 20, -2, 2), ott.length ? 1 : 0, alt.length ? 1 : 0, rad ? n.forza / rad.forza - 1 : 1, rad ? cl(n.on - rad.on, -1, 1) : 1,
        rad && Math.abs(rad.t0 - n.t0) < .05 ? 1 : 0, sporge, regge, gia ? 1 : 0, pre * 2 - 1, post * 2 - 1, Math.min(near.length, 6) / 3 - 1, (n.m - 60) / 20, Math.min(...sotto.map(q => n.m - q.m), 24) / 12 - 1,
        // forma dell'accordo: quinta e fondamentale sotto (power chord), note più acute attaccate insieme, forza tipica del gruppo
        ...[5, 7, 12].map(d => near.some(q => n.m - q.m === d) ? 1 : 0), near.filter(q => q.m > n.m).length / 3 - .5, near.length ? cl(n.on - near.reduce((a, q) => a + q.on, 0) / near.length, -1, 1) : 0, cl((e3 - e1) / 20, -2, 2),
        ...risuona(n, e1, f, sopra(n, near), i0)];
    });
  }
  // ---- 2c. secondo ascolto: modelli addestrati su registrazioni vere di chitarra ----
  // ognuno è { on, fr, T }: attacco e tenuta per 88 note, 100 fotogrammi al secondo
  const intorno = (a, T, p, t, da, z) => { let v = 0; for (let k = Math.max(0, t + da); k <= Math.min(T - 1, t + z); k++) if (a[k * NP + p] > v) v = a[k * NP + p]; return v; };
  function unisci(r, c, altri, min, max) { // aggiunge le note che il primo modello non ha proposto
    const out = c.slice(), idx = t => Math.max(0, Math.min(r.T - 1, Math.round(t * SR / HOP)));
    for (const g of altri) for (let p = Math.max(0, min - MIDI0); p <= Math.min(NP - 1, max - MIDI0); p++) for (let t = 1; t < g.T - 1; t++) {
      const v = g.on[t * NP + p]; if (v < .12 || v < g.on[(t - 1) * NP + p] || v <= g.on[(t + 1) * NP + p] || v < intorno(g.on, g.T, p, t, -3, 3)) continue;
      const a = g.on[(t - 1) * NP + p], b = g.on[(t + 1) * NP + p], t0 = (t + (a > b ? (b - a) / (v - b + 1e-6) / 2 : (b - a) / (v - a + 1e-6) / 2)) / 100, m = p + MIDI0; if (out.some(q => q.m === m && Math.abs(q.t0 - t0) < .07)) continue;
      let e = t + 3, buco = 0; while (e < g.T && buco < 6) { if (g.fr[e * NP + p] < .15) buco++; else buco = 0; if (e > t + 8 && g.on[e * NP + p] > .3) break; e++; } const i = idx(t0), on = intorno(r.onsets, r.T, p, i, -4, 4), forza = intorno(r.frames, r.T, p, i, 0, 10);
      out.push({ m, t0: Math.max(0, t0), t1: Math.max(t0 + .06, (e - buco) / 100), conf: 0, on, forza, nuova: 1 }); }
    return out.sort((a, b) => a.t0 - b.t0 || a.m - b.m);
  }
  function indiziAltri(c, altri) { const V = altri.map(g => c.map(n => { const p = n.m - MIDI0, t = Math.round(n.t0 * 100); return [intorno(g.on, g.T, p, t, -5, 6), intorno(g.fr, g.T, p, t, 2, 12), intorno(g.fr, g.T, p, t, -9, -5)]; }));
    return c.map((n, i) => [n.nuova ? 1 : 0, ...V.flatMap(v => { let mx = 0, sotto = 0; for (let j = Math.max(0, i - 25); j < Math.min(c.length, i + 26); j++) if (j !== i && Math.abs(c[j].t0 - n.t0) < .05) { mx = Math.max(mx, v[j][0]); if ([12, 19, 24, 28].includes(n.m - c[j].m)) sotto = Math.max(sotto, v[j][0]); } const [o, f, pr] = v[i]; return [o * 2 - 1, f * 2 - 1, pr, o - mx, sotto]; })]); }
  // piccola rete (pesi in pesi.js) che combina gli indizi e dà la probabilità che la nota sia stata suonata davvero
  function rete(W, v) { let a = v; W.forEach(([w, b], l) => { a = b.map((bj, j) => { let s = bj; for (let i = 0; i < a.length; i++) s += a[i] * w[i][j]; return l < W.length - 1 ? Math.max(0, s) : 1 / (1 + Math.exp(-s)); }); }); return a[0]; }
  function candidate(r, x, altri, min, max) { let c = estraiNote(r, { soglia: 0.3, min, max, armonici: false }); if (altri?.length) c = unisci(r, c, altri, min, max); let I = indizi(r, x, c); if (altri?.length) { const J = indiziAltri(c, altri); I = I.map((v, i) => [...v, ...J[i]]); } return { c, I }; }
  function trascrivi(r, x, W, { soglia = 0.5, min = 40, max = 88, altri } = {}) {
    const { c, I } = candidate(r, x, altri, min, max);
    c.forEach((n, i) => n.conf = rete(W, I[i]));
    const ok = c.filter(n => n.conf >= soglia);
    // la nota tolta perché "già in risonanza" allunga quella che stava suonando
    for (const n of c) if (n.conf < soglia) { const p = ok.filter(q => q.m === n.m && q.t0 < n.t0 && q.t1 > n.t0 - .1).at(-1); if (p && n.t1 > p.t1) p.t1 = n.t1; }
    for (const n of ok) { const nx = ok.find(q => q.m === n.m && q.t0 > n.t0); if (nx && n.t1 > nx.t0) n.t1 = nx.t0; }
    return ok;
  }

  // ---- 3. tempo: battiti del brano ----
  function forzaAttacchi(notes, dur, fps = 100) {
    const e = new Float32Array(Math.ceil(dur * fps) + 50);
    for (const n of notes) { const c = n.t0 * fps, w = n.on ?? n.conf ?? 1; for (let k = Math.max(0, Math.floor(c - 5)); k <= c + 5 && k < e.length; k++) e[k] += w * Math.exp(-0.5 * ((k - c) / 1.6) ** 2); }
    return e;
  }
  // inviluppo dagli aumenti di energia dell'audio: sente anche batteria e basso, quindi il tempo del brano intero
  function forzaAudio(x, sr = SR, fps = 100) {
    const h = Math.round(sr / fps), n = Math.floor(x.length / h), out = new Float32Array(n);
    let lp = 0, prev = [0, 0];
    for (let i = 0; i < n; i++) {
      let a = 0, b = 0; for (let j = i * h; j < (i + 1) * h; j++) { lp += 0.03 * (x[j] - lp); a += lp * lp; b += (x[j] - lp) ** 2; }
      const la = Math.log10(1e-6 + a / h), lb = Math.log10(1e-6 + b / h);
      out[i] = i ? Math.max(0, la - prev[0]) + Math.max(0, lb - prev[1]) : 0; prev = [la, lb];
    }
    return out;
  }
  function stimaBpm(env, fps = 100) {
    const n = env.length, mean = env.reduce((a, b) => a + b, 0) / n, x = env.map(v => v - mean);
    const ac = lag => { const l = Math.floor(lag), f = lag - l; let s = 0; for (let i = 0; i + l + 1 < n; i++) s += x[i] * (x[i + l] * (1 - f) + x[i + l + 1] * f); return s / (n - l); };
    let best = { s: -Infinity, bpm: 100 };
    const score = bpm => { const L = 60 * fps / bpm; return (ac(L) + 0.6 * ac(2 * L) + 0.5 * ac(4 * L) + 0.3 * ac(L / 2)) * Math.exp(-0.5 * (Math.log2(bpm / 110) / 0.75) ** 2); };
    for (let b = 50; b <= 210; b += 0.5) { const s = score(b); if (s > best.s) best = { s, bpm: b }; }
    for (let b = best.bpm - 0.5; b <= best.bpm + 0.5; b += 0.05) { const s = score(b); if (s > best.s) best = { s, bpm: b }; }
    return best.bpm;
  }
  // segue i battiti anche se il brano accelera o rallenta (programmazione dinamica)
  function seguiBattiti(env, bpm, fps = 100, rigido = 400) {
    const n = env.length, P = 60 * fps / bpm, mx = Math.max(1e-6, ...env), C = new Float32Array(n), B = new Int32Array(n).fill(-1);
    for (let i = 0; i < n; i++) {
      let best = 0, bj = -1;
      for (let j = Math.max(0, Math.round(i - 1.4 * P)); j <= i - 0.7 * P; j++) { const s = C[j] - rigido / 100 * Math.log((i - j) / P) ** 2 * 10; if (s > best) { best = s; bj = j; } }
      C[i] = env[i] / mx + best; B[i] = bj;
    }
    let i = n - 1; for (let k = Math.max(0, Math.floor(n - P)); k < n; k++) if (C[k] > C[i]) i = k;
    const out = []; while (i >= 0) { out.push(i / fps); i = B[i]; } out.reverse();
    return out;
  }
  // battiti da un modello che li sente nell'audio; il tempo può respirare: conta il rapporto tra un battito e il successivo, non la distanza da un BPM fisso
  // per ogni metro: prima passata libera per capire l'andatura, seconda che non può saltare al doppio o alla metà; poi vince il metro migliore
  function battitiLiberi(B, D, { metri = [4, 3], ...o } = {}) {
    let best = null; for (const m of metri) { let r = passata(B, D, { ...o, metri: [m] });
      if (r.beats.length >= 8) { const d = r.beats.slice(1).map((t, i) => t - r.beats[i]).sort((x, y) => x - y), T = r.beats.at(-1) - r.beats[0]; let cum = 0, med = d[0]; for (const v of d) { cum += v; med = v; if (cum > T / 2) break; } r = passata(B, D, { centro: 60 / med, prior: 2.2, ...o, metri: [m] }); }
      if (!best || r.punti > best.punti) best = r; } return best;
  }
  function passata(B, D, { metri = [4, 3], fps = 50, lam = 25, buco = .55, min = 40, max = 190, vicino = .32, mezzo = .8, centro = 88, prior = .12 } = {}) {
  const T = B.length, sg = v => 1 / (1 + Math.exp(-v)), pb = Float64Array.from(B, sg), pd = Float64Array.from(D, sg), a = Math.round(60 * fps / max), z = Math.round(60 * fps / min), W = z - a + 1;
  // picco locale (tollera ±2 fotogrammi) e somma dei picchi, per penalizzare i battiti saltati
  const pic = p => p.map((v, i) => { let m = v; for (let k = -2; k <= 2; k++) m = Math.max(m, (p[i + k] || 0) * (1 - Math.abs(k) * .12)); return m; }), isP = (p, i) => p[i] > .2 && [-3, -2, -1, 1, 2, 3].every(k => (p[i + k] || 0) <= p[i]), cum = new Float64Array(T + 1); for (let i = 0; i < T; i++) cum[i + 1] = cum[i] + (isP(pb, i) ? pb[i] : 0) + (isP(pd, i) ? 1.5 * pd[i] : 0);
  const b = pic(pb), d = pic(pd), lr = Array.from({ length: W }, (_, i) => Math.log(a + i)), pr = lr.map(l => prior * ((l - Math.log(60 * fps / centro)) / Math.LN2) ** 2 ); let meglio = null;
  for (const M of metri) {
    const S = new Float64Array(T * M * W).fill(-1e9), P = new Int32Array(T * M * W).fill(-1), ix = (t, k, w) => (t * M + k) * W + w;
    for (let t = 0; t < T; t++) for (let k = 0; k < M; k++) {
      const oss = k ? b[t] * 1 - d[t] * .9 - .28 : b[t] * .5 + d[t] * 1.6 - .45, km = (k + M - 1) % M;
      for (let w = 0; w < W; w++) { const p = t - a - w; let v = -1e9, q = -1;
        if (p < 0) { if (t < 2.5 * fps) v = -t / fps * .15 - cum[Math.max(0, t - 2)] * buco; }
        else { const c = (p + t) / 2, h = (t - p) * .11 + 1, dentro = Math.max(0, cum[Math.min(T, Math.round(c + h))] - cum[Math.max(0, Math.round(c - h))]), salto = (Math.max(0, cum[Math.max(0, t - 2)] - cum[Math.min(T, p + 3)]) - dentro * mezzo) * buco + pr[w]; for (let u = Math.max(0, Math.floor((a + w) * (1 - vicino)) - a); u < W && a + u <= (a + w) * (1 + vicino); u++) { const s = S[ix(p, km, u)]; if (s < -1e8) continue; const e = s - lam * (lr[w] - lr[u]) ** 2 - salto; if (e > v) { v = e; q = ix(p, km, u); } } }
        if (v > -1e8) { S[ix(t, k, w)] = v + oss; P[ix(t, k, w)] = q; } }
    }
    let f = -1e18, j = -1; for (let t = Math.max(0, T - z); t < T; t++) for (let k = 0; k < M; k++) for (let w = 0; w < W; w++) { const s = S[ix(t, k, w)] - (cum[T] - cum[Math.min(T, t + 3)]) * buco - (T - t) / fps * .1; if (s > f) { f = s; j = ix(t, k, w); } }
    const out = []; while (j >= 0) { const tk = Math.floor(j / W); out.push([Math.floor(tk / M), tk % M]); j = P[j]; } out.reverse(); f += M === 4 ? Math.abs(f) * .1 : 0; if (!meglio || f > meglio.f) meglio = { f, M, out };
  }
  return { metro: meglio.M, punti: meglio.f, beats: meglio.out.map(o => { const i = o[0]; let k = i; for (let j = Math.max(0, i - 2); j <= Math.min(T - 1, i + 2); j++) if (B[j] > B[k]) k = j; const a = B[k - 1], c = B[k + 1], q = a + c - 2 * B[k]; return (k + (q < 0 && B[k] > -2 ? (a - c) / (2 * q) : 0)) / fps; }), giu: Math.max(0, meglio.out.findIndex(o => o[1] === 0)) };
}
  // la griglia a tempo fisso che cade meglio sui battiti sentiti, e quanto perde rispetto a quella che respira (1 = niente)
  function grigliaCostante(B, beats, fps = 50) {
    const T = B.length, a = Float64Array.from(B, v => 1 / (1 + Math.exp(-v))), pb = a.map((v, i) => Math.max(v, (a[i - 1] || 0) * .92, (a[i + 1] || 0) * .92, (a[i - 2] || 0) * .6, (a[i + 2] || 0) * .6)), n = beats.length, i0 = beats[0] * fps, i1 = beats[n - 1] * fps;
    const d = []; for (let i = 0; i + 4 < n; i++) d.push((beats[i + 4] - beats[i]) / 4 * fps); d.sort((x, y) => x - y); const md = d[d.length >> 1] || (i1 - i0) / (n - 1); let best = { s: -1 };
    const prova = (p, f) => { let s = 0, k = 0; for (let t = f; t <= i1 + 3; t += p) { if (t < i0 - 3) continue; s += pb[Math.round(t)] || 0; k++; } s = s / Math.max(1, k) * Math.min(1.1, Math.max(.9, k / n)); if (s > best.s) best = { s, p, f }; };
    const st = Math.max(1.2 / n, .0005); for (let p = md * .87; p <= md * 1.13; p += st) for (let f = i0 % p; f < i0 % p + p; f += 1.5) prova(p, f); const c = best; for (let p = c.p - st; p <= c.p + st; p += st / 6) for (let f = c.f - 2; f <= c.f + 2; f += .5) prova(p, f);
    let v = 0; for (const t of beats) v += pb[Math.round(t * fps)] || 0; const out = []; for (let t = best.f; t <= i1 + 3; t += best.p) if (t >= i0 - 3) out.push(t / fps); return { beats: out, tiene: best.s / (v / n) };
  }
  // dove cominciano le battute: di norma ogni "metro" battiti, ma dove gli "uno" lo dicono con forza ne ammette una più corta o più lunga
  function trovaUni(beats, D, metro, fps = 50) {
    const v = beats.map(t => { let m = 0; const i = Math.round(t * fps); for (let k = -3; k <= 3; k++) m = Math.max(m, 1 / (1 + Math.exp(-(D[i + k] ?? -20)))); return m; }), n = v.length, me = v.reduce((a, b) => a + b, 0) / Math.max(1, n), C = new Float64Array(n), B = new Int32Array(n).fill(-1);
    const len = [[metro, 0], ...(metro === 4 ? [[2, 2.2], [6, 2.4]] : metro > 1 ? [[metro - 1, 2.8], [metro + 1, 2.8]] : [])];
    for (let i = 0; i < n; i++) { let b = i < metro ? 0 : -1e9, q = -1; for (const [l, c] of len) if (i - l >= 0 && C[i - l] - c * .6 > b) { b = C[i - l] - c * .6; q = i - l; } C[i] = b + v[i] - me; B[i] = q; }
    let i = n - 1; for (let k = Math.max(0, n - metro); k < n; k++) if (C[k] > C[i]) i = k; const punti = C[i], out = []; while (i >= 0) { out.push(i); i = B[i]; } return { uni: out.reverse(), punti };
  }
  // 3/4 solo se gli "uno" ci cadono nettamente meglio che in 4/4
  const trovaMetro = (beats, D) => trovaUni(beats, D, 3).punti > trovaUni(beats, D, 4).punti * 1.25 + .5 ? 3 : 4;
  // tempo libero: ogni battito va a posarsi sull'attacco più forte che gli sta vicino
  function posa(beats, notes, max = .07) {
    const gr = []; for (const n of notes) { const g = gr.at(-1); if (g && n.t0 - g.t < .045) { g.w += n.conf; g.s += n.t0 * n.conf; } else gr.push({ t: n.t0, w: n.conf, s: n.t0 * n.conf }); }
    const out = beats.map((t, i) => { const lim = Math.min(max, .16 * Math.min(t - (beats[i - 1] ?? -9), (beats[i + 1] ?? 1e9) - t)); let b = null, bs = 0; for (const g of gr) { const c = g.s / g.w, d = Math.abs(c - t); if (d <= lim) { const s = Math.sqrt(g.w) * (1 - d / lim * .7); if (s > bs) { bs = s; b = c; } } } return b ?? t; });
    return out;
  }
  const grigliaFissa = (bpm, origine, dur) => { const s = 60 / bpm, out = []; for (let k = 0; origine + (k - 1) * s < dur + s; k++) out.push(origine + k * s); return out; };
  // posizione in battiti (con decimali) di un istante, rispetto all'elenco dei battiti
  function aBattiti(beats, t) {
    const n = beats.length; if (n < 2) return 0;
    let a = 0, b = n - 1; while (b - a > 1) { const m = (a + b) >> 1; if (beats[m] <= t) a = m; else b = m; }
    return a + (t - beats[a]) / (beats[a + 1] - beats[a]);
  }
  function aSecondi(beats, q) { const i = Math.max(0, Math.min(beats.length - 2, Math.floor(q))); return beats[i] + (q - i) * (beats[i + 1] - beats[i]); }
  // scarto costante tra attacchi e griglia (ritardo della scheda audio): cerco lo spostamento che mette
  // le note più vicine a ottavi, terzine e sedicesimi, preferendo quello piccolo e le griglie semplici
  function scarto(notes, beats, max = 0.06) {
    if (notes.length < 4) return 0; const spb = beats[1] - beats[0]; let best = { c: Infinity, d: 0 };
    for (let d = -max; d <= max + 1e-9; d += 0.002) { let c = 0;
      for (const n of notes) { const q = aBattiti(beats, n.t0 - d), e = u => Math.abs(q * u - Math.round(q * u)) / u * spb; c += Math.min(.03, e(2), e(3) + .004, e(4) + .003); }
      c = c / notes.length + Math.abs(d) * .03; if (c < best.c) best = { c, d }; }
    return best.d;
  }

  // ---- 4. ritmo: note -> eventi (note insieme = accordo) su sedicesimi o terzine, scelti battito per battito ----
  // suddivisione: 'auto' | 'ottavi' | 'sedicesimi' | 'terzine'
  function quantizza(notes, beats, { suddivisione = 'auto', libero = false, insieme = Math.min(.07, (beats[1] - beats[0]) / 8) } = {}) {
    const gr = [];
    for (const n of notes) { const g = gr.at(-1); if (g && n.t0 - g.t < insieme && !g.n.some(x => x.m === n.m)) g.n.push(n); else gr.push({ t: n.t0, n: [n] }); }
    // istante dell'accordo: media pesata delle sue note
    for (const g of gr) { const w = g.n.reduce((a, n) => a + n.conf, 0); g.q = aBattiti(beats, w ? g.n.reduce((a, n) => a + n.t0 * n.conf, 0) / w : g.t); }
    const per = new Map();
    for (const g of gr) { const b = Math.floor(g.q + 0.125); if (!per.has(b)) per.set(b, []); per.get(b).push(g); }
    const TAGLI = { ottavi: [[6, 0]], sedicesimi: [[3, 0]], terzine: [[4, 0]], auto: [[12, 0], [6, .0006], [3, .0022], [4, .0032]] }[suddivisione];
    for (const [b, L] of per) {
      let best = null;
      for (const [u, pen] of TAGLI) {
        let err = pen * (libero ? 2.5 : 1), last = -1, ok = true; const pos = [];
        for (const g of L) { let k = Math.max(0, Math.round((g.q - b) * TPB / u) * u); if (k === last) ok = false; last = k; pos.push(k); err += ((g.q - b) - k / TPB) ** 2 / L.length; }
        if (!ok) err += 1; if (!best || err < best.err) best = { err, pos, u };
      }
      L.forEach((g, i) => g.k = Math.max(0, b * TPB + best.pos[i]));
    }
    const ev = [];
    for (const g of gr) { // stessa casella: si uniscono (nessuna nota viene buttata)
      const p = ev.at(-1); if (p && g.k <= p.k) { for (const n of g.n) if (!p.n.some(x => x.m === n.m)) p.n.push(n); continue; }
      ev.push(g);
    }
    const out = [];
    ev.forEach((g, i) => {
      const nx = ev[i + 1]?.k ?? Infinity, fine = Math.max(...g.n.map(n => aBattiti(beats, n.t1))) * TPB, unit = g.k % 4 === 0 && g.k % 3 ? 4 : 3;
      let k1 = Math.max(g.k + unit, Math.round(fine / unit) * unit);
      if (k1 > nx || (nx - k1 < 6) || (nx - g.k <= 12 && fine - g.k > (nx - g.k) * 0.45)) k1 = Math.min(nx, Math.max(k1, nx === Infinity ? k1 : nx));
      if (nx === Infinity) k1 = Math.max(k1, g.k + 3);
      for (const n of g.n) out.push({ m: n.m, k0: g.k, k1, conf: n.conf, t0: n.t0, t1: n.t1 });
    });
    return out;
  }

  // ---- 5. corde e tasti: il percorso più comodo per la mano su tutto il brano ----
  const ACC = { standard: [64, 59, 55, 50, 45, 40], dropD: [64, 59, 55, 50, 45, 38], mib: [63, 58, 54, 49, 44, 39], re: [62, 57, 53, 48, 43, 38], dadgad: [62, 57, 55, 50, 45, 38], solAperto: [62, 59, 55, 50, 43, 38] };
  function diteggia(notes, { corde = ACC.standard, capo = 0, tasti = 22 } = {}) {
    const open = corde.map(o => o + capo), max = tasti - capo, ev = new Map();
    for (const n of notes) { if (!ev.has(n.k0)) ev.set(n.k0, []); ev.get(n.k0).push(n); }
    const steps = [...ev.keys()].sort((a, b) => a - b).map(k => ev.get(k).sort((a, b) => a.m - b.m));
    const shapes = ns => {
      let res = [];
      const rec = (i, used, cur) => {
        if (i === ns.length) { res.push(cur.slice()); return; }
        const n = ns[i]; let any = false;
        for (let s = 5; s >= 0; s--) {
          if (used & (1 << s) || (n.sFissa && n.sFissa !== s + 1)) continue; const f = n.m - open[s]; if (f < 0 || f > max) continue;
          const pr = cur.filter(Boolean).at(-1); if (pr && s >= pr.s && !n.sFissa) continue; // note più acute su corde più acute
          any = true; cur.push({ s, f }); rec(i + 1, used | (1 << s), cur); cur.pop();
        }
        if (!any) { cur.push(null); rec(i + 1, used, cur); cur.pop(); }
      };
      rec(0, 0, []);
      const persi = Math.min(...res.map(r => r.filter(x => !x).length));
      return res.filter(r => r.filter(x => !x).length === persi).map(r => {
        const fr = r.filter(x => x && x.f > 0).map(x => x.f), a = Math.min(...fr), z = Math.max(...fr), span = fr.length ? z - a : 0;
        const ss = r.filter(Boolean).map(x => x.s), buchi = ss.length ? Math.max(...ss) - Math.min(...ss) + 1 - ss.length : 0;
        return { r, a: fr.length ? a : null, z: fr.length ? z : null, c: (span > 3 ? (span - 3) * (a > 9 ? 2 : 4) : span * .15) + buchi * .5 + (fr.length ? a * .035 : 0) };
      }).sort((x, y) => x.c - y.c).slice(0, 24);
    };
    let prev = null; const tr = [];
    steps.forEach((ns, i) => {
      const cur = [];
      for (const sh of shapes(ns)) for (const pos of sh.a === null ? [null] : [sh.a, Math.max(1, sh.a - 1), Math.max(1, sh.a - 2), Math.max(1, sh.a - 3)]) {
        if (pos !== null && sh.z > pos + 3 && sh.z - sh.a <= 3) continue;
        if (!prev) { cur.push({ sh, pos, c: sh.c, from: -1 }); continue; }
        const dt = Math.max(1, ns[0].k0 - steps[i - 1][0].k0);
        let best = null;
        prev.forEach((p, j) => { const P = pos ?? p.pos, d = P === null || p.pos === null ? 0 : Math.abs(P - p.pos);
          const s0 = p.sh.r.find(Boolean)?.s, s1 = sh.r.find(Boolean)?.s, salto = s0 != null && s1 != null ? Math.max(0, Math.abs(s0 - s1) - 1) * .12 : 0;
          const aperta = pos === null && p.pos > 4 ? 1.5 : 0;
          const c = p.c + sh.c + (d ? .7 + d * .35 * (dt <= 3 ? 1.5 : 1) : 0) + salto + aperta; if (!best || c < best.c) best = { sh, pos: P, c, from: j }; });
        cur.push(best);
      }
      tr.push(cur); prev = cur;
    });
    let j = prev ? prev.reduce((b, p, i) => p.c < prev[b].c ? i : b, 0) : 0;
    for (let i = steps.length - 1; i >= 0; i--) { const st = tr[i][j]; steps[i].forEach((n, k) => { const x = st.sh.r[k]; n.s = x ? x.s + 1 : null; n.f = x ? x.f : null; }); j = st.from; }
    return notes;
  }

  return { SR, TPB, ACC, inferisci, estraiNote, indizi, candidate, rete, trascrivi, spettro, livello, hz, forzaAttacchi, forzaAudio, stimaBpm, seguiBattiti, battitiLiberi, trovaUni, trovaMetro, grigliaCostante, posa, grigliaFissa, aBattiti, aSecondi, scarto, quantizza, diteggia };
});
