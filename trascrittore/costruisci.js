// Mette tutto in un solo file: Trascrittore.html
const fs = require('fs'), p = require('path'), nm = f => { for (const d of [p.join(__dirname, 'node_modules'), process.env.NODE_PATH]) if (d && fs.existsSync(p.join(d, f))) return p.join(d, f); throw new Error('manca ' + f + ': esegui npm install'); };
const leggi = f => fs.readFileSync(f, 'utf8'), src = f => p.join(__dirname, 'src', f), js = s => '<script>' + s.replace(/<\/script/gi, '<\\/script').replace(/<!--/g, '<\\!--') + '</script>\n';
const M = '@spotify/basic-pitch/model/', modello = `const MODELLO={json:${leggi(nm(M + 'model.json'))},pesi:"${fs.readFileSync(nm(M + 'group1-shard1of1.bin')).toString('base64')}"};`;
const S = [nm('@tensorflow/tfjs/dist/tf.min.js'), nm('vexflow/build/cjs/vexflow.js'), nm('jspdf/dist/jspdf.umd.min.js'), nm('svg2pdf.js/dist/svg2pdf.umd.min.js'), nm('signalsmith-stretch/SignalsmithStretch.js')].map(leggi).map(s => s.replace("URL.createObjectURL(new Blob([moduleCode], {type: 'text/javascript'}))", "'data:text/javascript;charset=utf-8,' + encodeURIComponent(moduleCode)")) // un file aperto dal disco non può caricare moduli blob
  .concat(modello, ['motore.js', 'pesi.js', ...(fs.existsSync(src('separatore.js')) ? ['separatore.js'] : []), 'app.js'].map(f => leggi(src(f))));
const out = leggi(src('index.html')).replace('/*CSS*/', () => leggi(src('stile.css'))).replace('<!--SCRIPT-->', () => S.map(js).join(''));
fs.writeFileSync(p.join(__dirname, 'Trascrittore.html'), out); console.log('Trascrittore.html', (out.length / 1e6).toFixed(1) + ' MB');
