// Chat-Seite: steuert den Web Worker (js/worker.js), der das Modell ausführt.
import { setupTheme, esc } from './common.js';
setupTheme();

const $ = (id) => document.getElementById(id);
const base = new URL('./', location.href).href;
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let busy = false, outText = '';

for (const [id, v] of [['temp', 'tempV'], ['topk', 'topkV'], ['max', 'maxV']]) $(id).addEventListener('input', () => { $(v).textContent = $(id).value; });

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') $('modelInfo').textContent = m.text;
  else if (m.type === 'ready') {
    const c = m.config;
    $('modelInfo').innerHTML = `<b>Modell:</b> ${esc(c.run_id)} · trainiert von <b>${esc(c.user)}</b> · Schritt ${Number(c.step).toLocaleString('de-DE')}
      · val_loss ${c.val_loss != null ? Number(c.val_loss).toFixed(3) : '–'}<br><span class="muted">${c.n_layer} Schichten, d_model ${c.d_model}, Kontext ${c.context} Tokens, ${m.sizeMB.toFixed(1)} MB</span>`;
    $('go').disabled = false;
  } else if (m.type === 'token') {
    outText += m.text; renderOut(true);
    $('speed').textContent = `${m.tps.toFixed(1)} Tokens/s`;
  } else if (m.type === 'done') {
    outText += m.text; finish(m.stopped ? ' (gestoppt)' : '');
  } else if (m.type === 'error') {
    if (busy) finish(' – Fehler'); 
    $('modelInfo').innerHTML = `<b>Noch kein Modell verfügbar.</b> <span class="muted">Sobald jemand ein Training abgeschlossen und exportiert hat, kannst du Simba hier ausprobieren. (${esc(m.text)})</span>`;
  }
};

let promptText = '';
function renderOut(cursor) { $('out').innerHTML = `<span class="p">${esc(promptText)}</span>${esc(outText)}${cursor ? '<span class="cursor">&nbsp;</span>' : ''}`; }
function finish(note) { busy = false; renderOut(false); $('go').disabled = false; $('stop').disabled = true; if (note) $('speed').textContent += note; }

$('go').addEventListener('click', () => {
  if (busy) return;
  busy = true; outText = ''; promptText = $('prompt').value; renderOut(true);
  $('go').disabled = true; $('stop').disabled = false;
  worker.postMessage({ type: 'generate', prompt: promptText, temperature: +$('temp').value, topK: +$('topk').value, maxTokens: +$('max').value });
});
$('stop').addEventListener('click', () => worker.postMessage({ type: 'stop' }));
worker.postMessage({ type: 'load', base });
