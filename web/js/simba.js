// Simba-Kern (Tokenizer + Transformer) – reines ES-Modul, läuft im Browser und unter Node.
// Spezifikation: docs/08_SCHNITTSTELLEN.md §1 (Architektur), §2 (Tokenizer), §3 (Export).

const decoderUtf8 = new TextDecoder('utf-8', { fatal: false });
const encoderUtf8 = new TextEncoder();

/** Byte-Level-BPE nach §2. */
export class Tokenizer {
  constructor(json) {
    if (json.type && json.type !== 'simba-bpe-v1') throw new Error('Unbekannter Tokenizer-Typ: ' + json.type);
    this.vocabSize = json.vocab_size;
    this.merges = json.merges;
    this.special = json.special || {};
    this.specialById = new Map(Object.entries(this.special).map(([s, id]) => [id, s]));
    this.ranks = new Map();
    this.bytes = [];
    for (let i = 0; i < 256; i++) this.bytes.push(Uint8Array.of(i));
    json.merges.forEach(([a, b], i) => {
      this.ranks.set(a * 1048576 + b, i);
      const x = this.bytes[a], y = this.bytes[b];
      const z = new Uint8Array(x.length + y.length); z.set(x); z.set(y, x.length);
      this.bytes.push(z);
    });
  }

  encode(text) {
    let ids = Array.from(encoderUtf8.encode(text));
    while (ids.length >= 2) {
      let best = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.ranks.get(ids[i] * 1048576 + ids[i + 1]);
        if (r !== undefined && r < best) best = r;
      }
      if (best === Infinity) break;
      const [a, b] = this.merges[best], nid = 256 + best, out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(nid); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    return ids;
  }

  /** Bytes eines Tokens (Spezialtokens als ihr Text). */
  tokenBytes(id) {
    if (this.specialById.has(id)) return encoderUtf8.encode(this.specialById.get(id));
    return this.bytes[id] || new Uint8Array(0);
  }

  decodeBytes(ids) {
    const parts = ids.map((id) => this.tokenBytes(id));
    const n = parts.reduce((s, p) => s + p.length, 0);
    const out = new Uint8Array(n); let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  decode(ids) { return decoderUtf8.decode(this.decodeBytes(ids)); }
}

/** Transformer nach §1 mit KV-Cache. */
export class Model {
  constructor(config, buffer) {
    const c = this.config = config;
    this.V = c.vocab_size; this.D = c.d_model; this.L = c.n_layer; this.H = c.n_head;
    this.T = c.context; this.F = c.ffn_hidden || Math.ceil(Math.floor(8 * c.d_model / 3) / 32) * 32;
    this.hd = this.D / this.H;
    const ab = buffer instanceof ArrayBuffer ? buffer : buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
    const all = new Float32Array(ab);
    let off = 0;
    const take = (n) => { const t = all.subarray(off, off + n); off += n; return t; };
    const { V, D, F } = this;
    this.tokEmb = take(V * D);
    this.layers = [];
    for (let i = 0; i < this.L; i++) {
      this.layers.push({
        attnNorm: take(D), wq: take(D * D), wk: take(D * D), wv: take(D * D), wo: take(D * D),
        ffnNorm: take(D), w1: take(F * D), w2: take(D * F), w3: take(F * D),
      });
    }
    this.finalNorm = take(D);
    if (off !== all.length) throw new Error(`weights.bin passt nicht zur Konfiguration (${off} erwartet, ${all.length} gelesen)`);
    // RoPE-Tabellen
    const half = this.hd / 2;
    this.cos = new Float32Array(this.T * half); this.sin = new Float32Array(this.T * half);
    for (let p = 0; p < this.T; p++) for (let j = 0; j < half; j++) {
      const a = p * Math.pow(10000, (-2 * j) / this.hd);
      this.cos[p * half + j] = Math.cos(a); this.sin[p * half + j] = Math.sin(a);
    }
    // Puffer
    this.x = new Float32Array(D); this.h = new Float32Array(D); this.q = new Float32Array(D);
    this.o = new Float32Array(D); this.tmp = new Float32Array(D);
    this.f1 = new Float32Array(F); this.f3 = new Float32Array(F);
    this.att = new Float32Array(this.T);
    this.logits = new Float32Array(V);
    this.reset();
  }

  reset() {
    this.kCache = this.layers.map(() => new Float32Array(this.T * this.D));
    this.vCache = this.layers.map(() => new Float32Array(this.T * this.D));
    this.pos = 0;
  }

  static matvec(out, W, x, rows, cols) {
    for (let r = 0; r < rows; r++) {
      let s = 0; const b = r * cols;
      for (let c = 0; c < cols; c++) s += W[b + c] * x[c];
      out[r] = s;
    }
  }

  static rmsnorm(out, x, w) {
    let ss = 0; for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const inv = 1 / Math.sqrt(ss / x.length + 1e-5);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * inv * w[i];
  }

  rope(vec, pos) {
    const half = this.hd / 2;
    for (let h = 0; h < this.H; h++) {
      const b = h * this.hd;
      for (let j = 0; j < half; j++) {
        const c = this.cos[pos * half + j], s = this.sin[pos * half + j];
        const a = vec[b + j], z = vec[b + j + half];
        vec[b + j] = a * c - z * s; vec[b + j + half] = z * c + a * s;
      }
    }
  }

  /** Ein Token an Position this.pos verarbeiten, gibt Logits (Float32Array, wiederverwendet) zurück. */
  step(token) {
    if (this.pos >= this.T) throw new Error('Kontext voll');
    const { D, F, H, hd } = this, pos = this.pos, x = this.x, h = this.h;
    x.set(this.tokEmb.subarray(token * D, token * D + D));
    const scale = 1 / Math.sqrt(hd);
    for (let l = 0; l < this.L; l++) {
      const L = this.layers[l], K = this.kCache[l], Vc = this.vCache[l];
      Model.rmsnorm(h, x, L.attnNorm);
      Model.matvec(this.q, L.wq, h, D, D);
      const k = K.subarray(pos * D, pos * D + D), v = Vc.subarray(pos * D, pos * D + D);
      Model.matvec(k, L.wk, h, D, D);
      Model.matvec(v, L.wv, h, D, D);
      this.rope(this.q, pos); this.rope(k, pos);
      for (let hh = 0; hh < H; hh++) {
        const b = hh * hd; let mx = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0; const kb = t * D + b;
          for (let j = 0; j < hd; j++) s += this.q[b + j] * K[kb + j];
          s *= scale; this.att[t] = s; if (s > mx) mx = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { this.att[t] = Math.exp(this.att[t] - mx); sum += this.att[t]; }
        for (let j = 0; j < hd; j++) this.tmp[b + j] = 0;
        for (let t = 0; t <= pos; t++) {
          const a = this.att[t] / sum, vb = t * D + b;
          for (let j = 0; j < hd; j++) this.tmp[b + j] += a * Vc[vb + j];
        }
      }
      Model.matvec(this.o, L.wo, this.tmp, D, D);
      for (let i = 0; i < D; i++) x[i] += this.o[i];
      Model.rmsnorm(h, x, L.ffnNorm);
      Model.matvec(this.f1, L.w1, h, F, D);
      Model.matvec(this.f3, L.w3, h, F, D);
      for (let i = 0; i < F; i++) { const a = this.f1[i]; this.f1[i] = (a / (1 + Math.exp(-a))) * this.f3[i]; }
      Model.matvec(this.o, L.w2, this.f1, D, F);
      for (let i = 0; i < D; i++) x[i] += this.o[i];
    }
    Model.rmsnorm(h, x, this.finalNorm);
    Model.matvec(this.logits, this.tokEmb, h, this.V, D);
    this.pos++;
    return this.logits;
  }

  /** Ganze Sequenz ab Leerzustand; liefert Logits der letzten Position (Kopie). */
  forward(ids) {
    this.reset();
    let lg; for (const id of ids) lg = this.step(id);
    return Float32Array.from(lg);
  }
}

/** Sampling mit Temperatur und Top-k. rng: () => [0,1). */
export function sample(logits, { temperature = 0.8, topK = 40, rng = Math.random } = {}) {
  const n = logits.length;
  if (temperature <= 0) { let b = 0; for (let i = 1; i < n; i++) if (logits[i] > logits[b]) b = i; return b; }
  let idx = Array.from({ length: n }, (_, i) => i);
  if (topK > 0 && topK < n) idx = idx.sort((a, b) => logits[b] - logits[a]).slice(0, topK);
  let mx = -Infinity; for (const i of idx) mx = Math.max(mx, logits[i]);
  const p = idx.map((i) => Math.exp((logits[i] - mx) / temperature));
  const s = p.reduce((a, b) => a + b, 0);
  let r = rng() * s;
  for (let k = 0; k < idx.length; k++) { r -= p[k]; if (r <= 0) return idx[k]; }
  return idx[idx.length - 1];
}
