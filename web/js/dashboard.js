// Dashboard: liest progress/index.json und progress/runs/<id>.json (docs/08 §4).
import { setupTheme, esc } from './common.js';
setupTheme();

const demo = new URLSearchParams(location.search).get('demo') === '1';
const base = demo ? 'demo/' : '';
const LIVE_MS = 30 * 60 * 1000;
const hidden = new Set();
let runs = [];

const fmt = (n, d = 0) => (n == null || isNaN(n)) ? '–' : Number(n).toLocaleString('de-DE', { maximumFractionDigits: d, minimumFractionDigits: d });
const big = (n) => n == null ? '–' : n >= 1e9 ? fmt(n / 1e9, 2) + ' Mrd.' : n >= 1e6 ? fmt(n / 1e6, 1) + ' Mio.' : n >= 1e3 ? fmt(n / 1e3, 1) + ' Tsd.' : fmt(n);
const when = (iso) => iso ? new Date(iso).toLocaleString('de-DE', { dateStyle: 'short', timeStyle: 'short' }) : '–';
const isLive = (r) => r.status === 'running' && r.updated_at && Date.now() - Date.parse(r.updated_at) < LIVE_MS;
const hours = (r) => r.started_at && r.updated_at ? Math.max(0, Date.parse(r.updated_at) - Date.parse(r.started_at)) / 3.6e6 : 0;
const color = (i) => `var(--s${(i % 5) + 1})`;

async function getJSON(url) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new Error(url + ': ' + r.status);
  return r.json();
}

async function load() {
  let list = [];
  try { list = await getJSON(base + 'progress/index.json'); } catch { list = []; }
  if (!Array.isArray(list)) list = list.runs || [];
  const full = await Promise.all(list.map((h) => getJSON(`${base}progress/runs/${encodeURIComponent(h.run_id)}.json`).catch(() => h)));
  runs = full.sort((a, b) => String(a.started_at).localeCompare(String(b.started_at)));
  render();
}

function render() {
  document.getElementById('demoBanner').hidden = !demo;
  const statsEl = document.getElementById('stats');
  if (!runs.length) {
    statsEl.innerHTML = '';
    const empty = `<div class="card empty">Noch kein Training – siehe Anleitung im <code>README.md</code> des Repos (Abschnitt Training, Ordner <code>trainer/</code>).<br>
      Vorschau mit Beispieldaten: <a href="?demo=1">Demo ansehen</a></div>`;
    document.getElementById('runs').innerHTML = empty;
    document.getElementById('chart').innerHTML = '<p class="empty">Noch keine Messpunkte.</p>';
    document.getElementById('legend').innerHTML = '';
    document.getElementById('samples').innerHTML = '<p class="empty">Noch keine Text-Samples.</p>';
    stamp(); return;
  }
  const live = runs.filter(isLive);
  const vals = runs.map((r) => r.val_loss).filter((v) => typeof v === 'number');
  const best = vals.length ? Math.min(...vals) : null;
  const bestRun = runs.find((r) => r.val_loss === best);
  const users = [...new Set(live.map((r) => r.user))];
  statsEl.innerHTML = [
    ['Trainingsstunden', fmt(runs.reduce((s, r) => s + hours(r), 0), 1) + ' h'],
    ['Gesehene Tokens', big(runs.reduce((s, r) => s + (r.tokens_seen || 0), 0))],
    ['Bester val_loss', best == null ? '–' : fmt(best, 3), bestRun ? esc(bestRun.user) : ''],
    ['Trainiert gerade', users.length ? esc(users.join(', ')) : 'niemand', `${runs.length} Läufe insgesamt`],
  ].map(([k, v, sub]) => `<div class="card stat"><div class="k">${k}</div><div class="v">${v}</div>${sub ? `<div class="muted" style="font-size:.8rem">${sub}</div>` : ''}</div>`).join('');

  document.getElementById('runs').innerHTML = runs.slice().reverse().map((r) => {
    const i = runs.indexOf(r), m = r.model || {};
    const pct = r.max_steps ? Math.min(100, 100 * (r.step || 0) / r.max_steps) : 0;
    const badge = isLive(r) ? '<span class="badge live">läuft</span>' : `<span class="badge">${esc({ running: 'still', finished: 'fertig', stopped: 'gestoppt' }[r.status] || r.status || '?')}</span>`;
    return `<div class="card run"><h3><span class="dot" style="background:${color(i)}"></span>${esc(r.user)}${badge}${demo ? '<span class="badge demo">DEMO</span>' : ''}</h3>
      <div class="meta">${esc(r.run_id)}<br>${esc(r.machine || '')} · ${esc(r.device || '')}</div>
      <dl><dt>Modell</dt><dd>${m.n_layer ?? '?'}×${m.d_model ?? '?'}, ${big(m.params)} Param.</dd>
      <dt>Schritt</dt><dd>${fmt(r.step)} / ${fmt(r.max_steps)}</dd>
      <dt>train_loss</dt><dd>${fmt(r.train_loss, 3)}</dd><dt>val_loss</dt><dd>${fmt(r.val_loss, 3)}</dd>
      <dt>Tokens</dt><dd>${big(r.tokens_seen)}</dd><dt>Dauer</dt><dd>${fmt(hours(r), 1)} h</dd>
      <dt>Zuletzt</dt><dd>${when(r.updated_at)}</dd></dl>
      <div class="bar"><i style="width:${pct}%;background:${color(i)}"></i></div></div>`;
  }).join('');

  drawChart();
  const samples = runs.flatMap((r) => (r.samples || []).map((s) => ({ ...s, user: r.user, run_id: r.run_id, t: r.updated_at })))
    .sort((a, b) => String(b.t).localeCompare(String(a.t)) || b.step - a.step).slice(0, 6);
  document.getElementById('samples').innerHTML = samples.length ? samples.map((s) => `<div class="sample"><div class="who">${esc(s.user)} · Schritt ${fmt(s.step)} · ${esc(s.run_id)}</div>
    <p><b>${esc(s.prompt)}</b>${esc(s.text)}</p></div>`).join('') : '<p class="empty">Noch keine Text-Samples.</p>';
  stamp();
}

function stamp() { document.getElementById('updated').textContent = 'Stand: ' + new Date().toLocaleTimeString('de-DE'); }

function niceTicks(min, max, n = 5) {
  const span = max - min || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => s >= step0);
  const out = []; for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function drawChart() {
  const showT = document.getElementById('showTrain').checked, showV = document.getElementById('showVal').checked;
  const series = [];
  runs.forEach((r, i) => {
    if (hidden.has(r.run_id)) return;
    const h = (r.history || []).filter((p) => typeof p.step === 'number');
    if (showT) series.push({ c: color(i), dash: true, pts: h.filter((p) => p.train_loss != null).map((p) => [p.step, p.train_loss]) });
    if (showV) series.push({ c: color(i), dash: false, pts: h.filter((p) => p.val_loss != null).map((p) => [p.step, p.val_loss]) });
  });
  const all = series.flatMap((s) => s.pts);
  const el = document.getElementById('chart');

  if (!all.length) el.innerHTML = '<p class="empty">Keine Messpunkte für die Auswahl.</p>';
  else {
    const W = Math.max(340, Math.min(1100, el.clientWidth || 900)), H = W < 600 ? 260 : 340, m = { l: 48, r: 28, t: 12, b: 42 };
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
    const x0 = 0, x1 = Math.max(...xs) || 1, ylo = Math.min(...ys), yhi = Math.max(...ys), pad = (yhi - ylo) * 0.05 || 0.5;
    const y0 = Math.max(0, ylo - pad), y1 = yhi + pad;
    const X = (v) => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = (v) => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Loss-Kurven"><g class="grid">`;
    for (const t of niceTicks(y0, y1)) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${fmt(t, 2)}</text>`;
    for (const t of niceTicks(x0, x1, 6)) s += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${H - m.b}" opacity=".5"/><text x="${X(t)}" y="${H - m.b + 16}" text-anchor="middle">${big(t)}</text>`;
    s += `</g><text x="${(W + m.l) / 2}" y="${H - 6}" text-anchor="middle">Schritt (step)</text>
      <text transform="translate(14 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">Loss</text>`;
    for (const se of series) if (se.pts.length) {
      s += `<polyline fill="none" stroke="${se.c}" stroke-width="2" ${se.dash ? 'stroke-dasharray="5 4" opacity=".75"' : ''} stroke-linejoin="round" points="${se.pts.map((p) => X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join(' ')}"/>`;
      if (se.pts.length === 1) s += `<circle cx="${X(se.pts[0][0])}" cy="${Y(se.pts[0][1])}" r="3" fill="${se.c}"/>`;
    }
    el.innerHTML = s + '</svg>';
  }
  document.getElementById('legend').innerHTML = runs.map((r, i) => `<label><input type="checkbox" data-run="${esc(r.run_id)}" ${hidden.has(r.run_id) ? '' : 'checked'}><span class="dot" style="background:${color(i)}"></span>${esc(r.user)} – ${esc(r.run_id)}</label>`).join('');
}

document.getElementById('legend').addEventListener('change', (e) => {
  const id = e.target.dataset.run; if (!id) return;
  e.target.checked ? hidden.delete(id) : hidden.add(id); drawChart();
});
for (const id of ['showTrain', 'showVal']) document.getElementById(id).addEventListener('change', drawChart);

load();
setInterval(load, 60_000);
