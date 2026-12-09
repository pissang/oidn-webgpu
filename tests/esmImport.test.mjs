import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';

// Node's native ESM loader resolves only complete relative specifiers.
test('Node imports the built package entries without WebGPU', async () => {
  assert.equal(globalThis.GPUBufferUsage, undefined);
  const advanced = await import('../lib/advanced.js');
  const bytes = readFileSync(new URL('../weights/rt_hdr.tza', import.meta.url));
  const tensors = advanced.parseTZA(Uint8Array.from(bytes).buffer);
  assert.ok(tensors.size > 0);
  const main = await import('../lib/main.js');
  assert.equal(typeof main.loadDenoiser, 'function');
});

test('relative module specifiers in src name their .js output', () => {
  const root = new URL('../src/', import.meta.url);
  const missing = [];
  for (const file of readdirSync(root, { recursive: true }).filter((name) => name.endsWith('.ts'))) {
    const text = readFileSync(new URL(file, root), 'utf8');
    for (const [, specifier] of text.matchAll(/(?:from|import)\s*\(?\s*'(\.{1,2}\/[^']*)'/g)) {
      if (!specifier.endsWith('.js')) missing.push(`${file}: ${specifier}`);
    }
  }
  assert.deepEqual(missing, []);
});
