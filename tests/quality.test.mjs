import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseTZA } from '../lib/tza.js';
import { validateUNetModel } from '../lib/modelSpec.js';
import { fastWinogradTable } from '../lib/quality.js';

test('fast Winograd matches the verified vendor, model signature, tile and strip geometry', () => {
  const weights = Uint8Array.from(readFileSync(new URL('../weights/rt_hdr_alb_nrm_small.tza', import.meta.url)));
  const model = validateUNetModel(parseTZA(weights.buffer));
  const table = fastWinogradTable(model, 'apple');
  assert.ok(table['1920x1088'].includes('enc_conv1'));
  assert.ok(table['1920x1088/256'].includes('enc_conv0'));
  assert.equal(table['1920x1088/256'].includes('dec_conv0'), false);
  assert.equal(table['1920x1088/128'], undefined);
  assert.equal(table['1936x1088/256'], undefined);
  assert.equal(fastWinogradTable(model, 'nvidia'), undefined);
  assert.equal(fastWinogradTable(model, undefined), undefined);
  const customChannels = new Map(model.convChannels);
  customChannels.set('enc_conv0', { inputChannels: 9, outputChannels: 40 });
  assert.equal(fastWinogradTable({...model, convChannels: customChannels}, 'apple'), undefined);
});
