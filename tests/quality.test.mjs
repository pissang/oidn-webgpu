import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseTZA } from '../lib/tza.js';
import { validateUNetModel } from '../lib/modelSpec.js';
import { fastWinogradTable, selectFastWinogradLayers } from '../lib/quality.js';

function loadModel(name) {
  const weights = Uint8Array.from(readFileSync(new URL(`../weights/${name}.tza`, import.meta.url)));
  return validateUNetModel(parseTZA(weights.buffer));
}

test('fast Winograd matches the verified vendor and model and checks tile and strip minima', () => {
  const model = loadModel('rt_hdr_alb_nrm_small');
  const table = fastWinogradTable(model, 'apple');
  assert.deepEqual(selectFastWinogradLayers(table, 640 * 368 - 1), []);
  assert.ok(selectFastWinogradLayers(table, 640 * 368).includes('enc_conv1'));
  assert.ok(selectFastWinogradLayers(table, 1920 * 1088).includes('enc_conv1'));
  assert.ok(selectFastWinogradLayers(table, 2560 * 1440).includes('enc_conv1'));
  assert.deepEqual(selectFastWinogradLayers(table, 2560 * 1440 + 1), []);
  assert.deepEqual(selectFastWinogradLayers(table, 1376 * 768), selectFastWinogradLayers(table, 640 * 368));
  assert.ok(selectFastWinogradLayers(table, 1920 * 1088, 256).includes('enc_conv0'));
  assert.equal(selectFastWinogradLayers(table, 1936 * 1088, 256).includes('dec_conv0'), false);
  assert.deepEqual(selectFastWinogradLayers(table, 1920 * 1088 - 1, 256), []);
  assert.deepEqual(selectFastWinogradLayers(table, 1936 * 1088, 128), []);
  assert.deepEqual(selectFastWinogradLayers(table, 2000 * 1104, 256), selectFastWinogradLayers(table, 1920 * 1088, 256));
  assert.deepEqual(selectFastWinogradLayers(table, 2000 * 1104, 512), selectFastWinogradLayers(table, 1920 * 1088, 256));
  assert.equal(selectFastWinogradLayers(table, 2560 * 1440 - 1, 256).length, 6);
  assert.deepEqual(selectFastWinogradLayers(table, 2560 * 1440, 256), [
    ...selectFastWinogradLayers(table, 2560 * 1440 - 1, 256), 'enc_conv1'
  ]);
  assert.deepEqual(selectFastWinogradLayers(table, 2560 * 1440 + 1, 256), []);
  assert.deepEqual(selectFastWinogradLayers(table, 3840 * 2160, 16), [
    ...selectFastWinogradLayers(table, 2560 * 1440 - 1, 256), 'enc_conv2', 'dec_conv1b'
  ]);
  assert.deepEqual(selectFastWinogradLayers(table, 3840 * 2160, 32), []);
  assert.deepEqual(selectFastWinogradLayers(table, 3840 * 2160 - 1, 16), []);
  assert.deepEqual(selectFastWinogradLayers(table, 3840 * 2160 + 1, 16), []);
  assert.equal(fastWinogradTable(model, 'nvidia'), undefined);
  assert.equal(fastWinogradTable(model, undefined), undefined);
  const customChannels = new Map(model.convChannels);
  customChannels.set('enc_conv0', { inputChannels: 9, outputChannels: 40 });
  assert.equal(fastWinogradTable({...model, convChannels: customChannels}, 'apple'), undefined);
});

test('Standard tile thresholds exclude layers that did not pass at larger measured areas', () => {
  const table = fastWinogradTable(loadModel('rt_ldr_alb_nrm'), 'apple');
  assert.deepEqual(selectFastWinogradLayers(table, 1280 * 720 - 1), []);
  const layers = selectFastWinogradLayers(table, 1376 * 768);
  assert.ok(layers.includes('enc_conv2'));
  assert.equal(layers.includes('enc_conv1'), false);
  assert.deepEqual(selectFastWinogradLayers(table, 2000 * 1104), layers);
  assert.deepEqual(selectFastWinogradLayers(table, 2560 * 1440), layers);
  assert.deepEqual(selectFastWinogradLayers(table, 2560 * 1440 + 1), []);
  assert.deepEqual(selectFastWinogradLayers(table, 2000 * 1104, 256), []);
});

test('Large tile rules stop above the largest measured tile', () => {
  const table = fastWinogradTable(loadModel('rt_hdr_calb_cnrm_large'), 'apple');
  assert.equal(selectFastWinogradLayers(table, 2560 * 1440).length, 15);
  assert.deepEqual(selectFastWinogradLayers(table, 2560 * 1440 + 1), []);
  assert.deepEqual(selectFastWinogradLayers(table, 3840 * 2160, 16), []);
});
