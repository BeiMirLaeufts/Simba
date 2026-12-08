#!/usr/bin/env node
// Erzeugt progress/index.json aus progress/runs/*.json (nur Kopfdaten, ohne history/samples). Siehe docs/08 §4.
// Aufruf: node scripts/build_index.mjs [progress-Ordner]   (Standard: progress)
import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const dir = process.argv[2] || 'progress';
const runsDir = join(dir, 'runs');
const runs = [];
if (existsSync(runsDir)) {
  for (const f of readdirSync(runsDir).filter((f) => f.endsWith('.json')).sort()) {
    try {
      const { history, samples, ...head } = JSON.parse(readFileSync(join(runsDir, f), 'utf8'));
      if (!head.run_id) head.run_id = f.replace(/\.json$/, '');
      runs.push(head);
    } catch (e) { console.warn(`Überspringe ${f}: ${e.message}`); }
  }
}
runs.sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
mkdirSync(dir, { recursive: true });
writeFileSync(join(dir, 'index.json'), JSON.stringify(runs, null, 1) + '\n');
console.log(`${join(dir, 'index.json')}: ${runs.length} Läufe`);
