// Golden-Test: JS-Kern (web/js/simba.js) muss wie das Python-Modell rechnen (docs/08 §1–3).
// Fixtures: tests/fixtures/tiny_model/ (erzeugt mit scripts/make_golden.py). Start: node --test web/test/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Tokenizer, Model, sample } from '../js/simba.js';

const dir = fileURLToPath(new URL('../../tests/fixtures/tiny_model/', import.meta.url));
const have = existsSync(dir + 'golden.json');
const json = (f) => JSON.parse(readFileSync(dir + f, 'utf8'));

function cases() {
  const g = json('golden.json');
  return Array.isArray(g) ? g : g.cases ?? [g];
}

test('Golden: encode(text) == ids', { skip: !have && 'Fixtures fehlen' }, () => {
  const tok = new Tokenizer(json('tokenizer.json'));
  for (const c of cases()) {
    assert.deepEqual(tok.encode(c.text), c.ids, `encode(${JSON.stringify(c.text)})`);
    assert.equal(tok.decode(c.ids), c.text);
  }
});

test('Golden: logits_last innerhalb 1e-3', { skip: !have && 'Fixtures fehlen' }, () => {
  const buf = readFileSync(dir + 'weights.bin');
  const model = new Model(json('config.json'), buf);
  for (const c of cases()) {
    const lg = model.forward(c.ids);
    const exp = c.logits_last;
    assert.equal(lg.length, exp.length);
    let maxErr = 0; for (let i = 0; i < lg.length; i++) maxErr = Math.max(maxErr, Math.abs(lg[i] - exp[i]));
    assert.ok(maxErr < 1e-3, `max. Abweichung ${maxErr}`);
  }
});

test('Tokenizer: Roundtrip ohne Fixtures', () => {
  const tok = new Tokenizer({ type: 'simba-bpe-v1', vocab_size: 259, merges: [[97, 98], [256, 99]], special: { '<|endoftext|>': 258 } });
  assert.deepEqual(tok.encode('abcab'), [257, 256]);
  assert.equal(tok.decode([257, 256, 258]), 'abcab<|endoftext|>');
  assert.equal(tok.decode(tok.encode('Größe ✓')), 'Größe ✓');
});

test('Sampling: Temperatur 0 = argmax, Top-k 1 = argmax', () => {
  const l = Float32Array.of(0.1, 3, -1, 2);
  assert.equal(sample(l, { temperature: 0 }), 1);
  assert.equal(sample(l, { temperature: 1, topK: 1 }), 1);
});
