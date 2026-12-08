// Web Worker: lädt das Modell und generiert Token für Token (siehe docs/08 §1–3).
import { Tokenizer, Model, sample } from './simba.js';

let tok = null, model = null, stopFlag = false;

async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); }

async function load(base) {
  const latest = await getJSON(base + 'models/latest.json');
  let p = latest.path; if (!p.endsWith('/')) p += '/';
  const dir = base + p.replace(/^\//, '');
  const [config, tj] = await Promise.all([getJSON(dir + 'config.json'), getJSON(dir + 'tokenizer.json')]);
  postMessage({ type: 'progress', text: 'Lade Gewichte …' });
  const r = await fetch(dir + 'weights.bin');
  if (!r.ok) throw new Error(`weights.bin: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  tok = new Tokenizer(tj);
  model = new Model(config, buf);
  postMessage({ type: 'ready', config, sizeMB: buf.byteLength / 1048576 });
}

async function generate({ prompt, maxTokens, temperature, topK }) {
  stopFlag = false;
  let ids = tok.encode(prompt);
  const eot = tok.special['<|endoftext|>'];
  if (ids.length === 0) ids = eot !== undefined ? [eot] : [0];
  const T = model.T;
  if (ids.length > T - 1) ids = ids.slice(-(T - 1));
  let logits = model.forward(ids);
  const dec = new TextDecoder('utf-8');
  const t0 = performance.now(); let n = 0;
  for (; n < maxTokens; n++) {
    if (stopFlag) break;
    const next = sample(logits, { temperature, topK });
    if (next === eot) break;
    ids.push(next);
    const text = dec.decode(tok.tokenBytes(next), { stream: true });
    postMessage({ type: 'token', text, tps: (n + 1) / ((performance.now() - t0) / 1000) });
    if (model.pos >= T) { ids = ids.slice(-Math.floor(T / 2)); logits = model.forward(ids); }
    else logits = Float32Array.from(model.step(next));
    if (n % 4 === 3) await new Promise((res) => setTimeout(res, 0)); // Stop-Nachricht durchlassen
  }
  const rest = dec.decode();
  postMessage({ type: 'done', text: rest, tokens: n, stopped: stopFlag });
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') await load(m.base);
    else if (m.type === 'generate') await generate(m);
    else if (m.type === 'stop') stopFlag = true;
  } catch (err) { postMessage({ type: 'error', text: String(err.message || err) }); }
};
