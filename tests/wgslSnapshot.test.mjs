// Hashes every WGSL module the runtimes compile for the built-in weights.
// Regenerate deliberately with UPDATE_WGSL_SNAPSHOT=1; set WGSL_SNAPSHOT_DUMP
// to a directory to write each module's source for diffing.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import { NativeUNetCore } from '../lib/nativeUNetCore.js';
import { NativeUNetExecutor } from '../lib/nativeUNet.js';
import { LAYERED_BANDS } from '../lib/layeredPlan.js';
import { validateUNetModel } from '../lib/modelSpec.js';
import { parseTZA } from '../lib/tza.js';

globalThis.GPUBufferUsage ??= {
  MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
  UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512
};
globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };

const snapshotUrl = new URL('./wgslSnapshot.json', import.meta.url);
const mib = 1024 ** 2;

const WEIGHTS = {
  small: 'rt_hdr_alb_nrm_small.tza',
  standard: 'rt_hdr_alb_nrm.tza',
  'standard-ldr': 'rt_ldr.tza',
  large: 'rt_hdr_calb_cnrm_large.tza'
};

const LIMITS = {
  // Limits loadDenoiser requests on an Apple M-series adapter in Chrome.
  max: {
    maxBufferSize: 4096 * mib,
    maxStorageBufferBindingSize: 4096 * mib - 4,
    maxComputeWorkgroupStorageSize: 32768,
    maxComputeInvocationsPerWorkgroup: 1024,
    maxComputeWorkgroupSizeX: 1024,
    maxComputeWorkgroupSizeY: 1024,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeWorkgroupsPerDimension: 65535,
    minStorageBufferOffsetAlignment: 256,
    minUniformBufferOffsetAlignment: 256
  },
  // WebGPU default limits.
  default: {
    maxBufferSize: 256 * mib,
    maxStorageBufferBindingSize: 128 * mib,
    maxComputeWorkgroupStorageSize: 16384,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeWorkgroupsPerDimension: 65535,
    minStorageBufferOffsetAlignment: 256,
    minUniformBufferOffsetAlignment: 256
  }
};

const MATRIX_CONFIGS = [
  { componentType: 'f16', resultComponentType: 'f32', M: 8, N: 8, K: 8 },
  { componentType: 'f16', resultComponentType: 'f16', M: 8, N: 8, K: 8 },
  { componentType: 'f32', resultComponentType: 'f32', M: 8, N: 8, K: 8 }
];

class FakeBuffer {
  constructor({ size, mappedAtCreation }) {
    this.size = size;
    this.mapState = mappedAtCreation ? 'mapped' : 'unmapped';
  }
  getMappedRange() { return (this._data ??= new ArrayBuffer(this.size)); }
  unmap() { this.mapState = 'unmapped'; this._data = undefined; }
  async mapAsync() { this.mapState = 'mapped'; }
  destroy() {}
}

function fakeDevice({ features, limits, vendor, subgroupSize = 32 }) {
  const modules = new Map();
  const pipeline = () => ({ getBindGroupLayout: () => ({}) });
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
  const device = {
    features: new Set(features),
    limits,
    adapterInfo: {
      vendor, architecture: '', isFallbackAdapter: false,
      subgroupMinSize: subgroupSize, subgroupMaxSize: subgroupSize,
      subgroupMatrixConfigs: MATRIX_CONFIGS
    },
    modules,
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    createBuffer: (descriptor) => new FakeBuffer(descriptor),
    createQuerySet: () => ({ destroy() {} }),
    createShaderModule({ label, code }) {
      const previous = modules.get(label);
      if (previous !== undefined && previous !== code) throw new Error(`Two WGSL sources for ${label}`);
      modules.set(label, code);
      return {};
    },
    createComputePipeline: pipeline,
    createComputePipelineAsync: async () => pipeline(),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => pass,
      copyBufferToBuffer() {},
      resolveQuerySet() {},
      finish: () => ({})
    }),
    pushErrorScope() {},
    popErrorScope: async () => null
  };
  return device;
}

const models = new Map();
function loadModel(name) {
  if (!models.has(name)) {
    const bytes = readFileSync(new URL(`../weights/${WEIGHTS[name]}`, import.meta.url));
    models.set(name, validateUNetModel(parseTZA(Uint8Array.from(bytes).buffer)));
  }
  return models.get(name);
}

let currentVariant = '';
function hashModules(device) {
  const result = {};
  const dump = process.env.WGSL_SNAPSHOT_DUMP;
  for (const label of [...device.modules.keys()].sort()) {
    const code = device.modules.get(label);
    result[label] = createHash('sha256').update(code).digest('hex').slice(0, 16);
    if (dump) {
      const directory = path.join(dump, currentVariant.replace(/[^\w.+-]+/g, '_'));
      mkdirSync(directory, { recursive: true });
      writeFileSync(path.join(directory, `${label.replace(/[^\w.+-]+/g, '_')}.wgsl`), code);
    }
  }
  return result;
}

const stripSizes = (name) => name === 'large'
  ? [[1920, 1080], [1280, 720], [1000, 562]]
  : [[1920, 1080], [2560, 1440], [1280, 720], [1000, 562]];

/** Browser executor: whole-image tiles plus every strip band at several sizes. */
async function browserVariant({ model, precision, quality, subgroups, limits }) {
  const features = ['timestamp-query'];
  if (precision === 'fp16') features.push('shader-f16');
  if (subgroups) features.push('subgroups');
  const device = fakeDevice({ features, limits: LIMITS[limits], vendor: 'apple' });
  const validated = loadModel(model);
  const executor = new NativeUNetExecutor(device, validated, { precision, quality });
  await executor.prepare();
  for (const [width, height] of [[288, 288], [544, 544], [1024, 576], [1920, 1088]]) {
    executor.prewarm([{ width, height }]);
  }
  const wholeImage = hashModules(device);
  device.modules.clear();
  const strips = {};
  for (const [width, height] of stripSizes(model)) {
    for (const band of LAYERED_BANDS) {
      let prepared;
      try {
        prepared = await executor.prepareLayered(width, height, true, 'pu', () => true, [], () => Infinity, band);
      } catch (error) {
        strips[`${width}x${height}/${band}`] = `error: ${error.message.split("/")[0]}`;
        continue;
      }
      if (!prepared) strips[`${width}x${height}/${band}`] = 'unavailable';
    }
  }
  executor.dispose();
  return { wholeImage, strips: hashModules(device), stripStatus: strips };
}

/** Native core (as recorded by scriptc builds): kernel settings and GEMM options. */
function coreVariant({ model, precision, kernel, gemm, subgroupMatrix, features: extra = [], limits = 'max' }) {
  const features = [...extra];
  if (precision === 'fp16') features.push('shader-f16');
  const device = fakeDevice({ features, limits: LIMITS[limits], vendor: 'apple' });
  const core = new NativeUNetCore(device, loadModel(model), { precision, kernel, gemm, subgroupMatrix });
  for (const [width, height] of [[288, 288], [1024, 576]]) {
    core.executePacked(width, height);
  }
  core.dispose();
  return { wholeImage: hashModules(device) };
}

function variants() {
  const list = [];
  for (const model of Object.keys(WEIGHTS)) {
    for (const quality of ['high', 'fast']) {
      for (const precision of ['fp16', 'fp32']) {
        for (const subgroups of [true, false]) {
          for (const limits of ['max', 'default']) {
            if (limits === 'default' && (quality !== 'high' || !subgroups)) continue;
            list.push([`browser/${model}/${quality}/${precision}/${subgroups ? 'subgroups' : 'no-subgroups'}/${limits}`,
              () => browserVariant({ model, precision, quality, subgroups, limits })]);
          }
        }
      }
    }
    for (const precision of ['fp16', 'fp32']) {
      for (const kernel of ['auto', 'direct', 'spatial', 'implicit-gemm', 'subgroup']) {
        list.push([`core/${model}/${precision}/${kernel}`,
          () => coreVariant({ model, precision, kernel, features: kernel === 'subgroup' ? ['subgroups'] : [] })]);
      }
      for (const dialect of ['wgpu-cooperative-matrix', 'chromium-experimental-subgroup-matrix']) {
        for (const subgroupMatrix of [{}, { outputFragments: 1, subPixel: false }, { doubleBuffer: true, accumulation: 'f16' }]) {
          list.push([`core/${model}/${precision}/subgroup-matrix/${dialect}/${JSON.stringify(subgroupMatrix)}`,
            () => coreVariant({ model, precision, kernel: 'subgroup-matrix', subgroupMatrix, features: ['subgroups', dialect] })]);
        }
      }
    }
    for (const gemm of [
      { addressMode: 'analytic', weightLayout: 'output-major', poolLayout: 'spatial', finalLayer: 'direct' },
      { addressMode: 'base-offset', loadMode: 'packed-all', sharedLayout: 'linear', accumulationOrder: 'row-major' },
      { loadMode: 'packed-weights', sharedLayout: 'padded-weights', unrollRows: true, decoderLoad: 'source-first' },
      { workgroupSize: [16, 4], rowsPerThread: 4, finalLayer: 'shared-input', decoderSubPixel: false },
      { workgroupSize: [4, 8], rowsPerThread: 2, sharedLayout: 'padded', finalLayer: 'shared-input-weights' }
    ]) {
      for (const precision of ['fp16', 'fp32']) {
        list.push([`core/${model}/${precision}/gemm/${JSON.stringify(gemm)}`,
          () => coreVariant({ model, precision, kernel: 'implicit-gemm', gemm })]);
      }
    }
  }
  return list;
}

// The snapshot stores each distinct module once, as hash -> label, and each
// variant as hash lists, which keeps the file small but diffs readable.
function compact(variants) {
  const modules = {};
  const result = {};
  for (const [name, sections] of Object.entries(variants)) {
    result[name] = {};
    for (const [section, entries] of Object.entries(sections)) {
      if (section === 'stripStatus') {
        if (Object.keys(entries).length) result[name][section] = entries;
        continue;
      }
      result[name][section] = Object.entries(entries).map(([label, hash]) => {
        if (modules[hash] !== undefined && modules[hash] !== label) throw new Error(`Hash collision for ${label}`);
        modules[hash] = label;
        return hash;
      });
    }
  }
  return { modules: Object.fromEntries(Object.entries(modules).sort(([, a], [, b]) => a.localeCompare(b))), variants: result };
}

function expand({ modules, variants }) {
  const result = {};
  for (const [name, sections] of Object.entries(variants)) {
    result[name] = {};
    for (const [section, entries] of Object.entries(sections)) {
      result[name][section] = section === 'stripStatus'
        ? entries
        : Object.fromEntries(entries.map((hash) => [modules[hash], hash]));
    }
  }
  return result;
}

test('generated WGSL matches the recorded snapshot for every pipeline', async () => {
  const actual = {};
  for (const [name, run] of variants()) {
    currentVariant = name;
    actual[name] = await run();
  }
  const snapshot = compact(actual);
  if (process.env.UPDATE_WGSL_SNAPSHOT) {
    const lines = (object, format) => Object.entries(object).map(([key, value]) => `  ${JSON.stringify(key)}: ${format(value)}`).join(',\n');
    writeFileSync(snapshotUrl, `{\n"modules": {\n${lines(snapshot.modules, JSON.stringify)}\n},\n` +
      `"variants": {\n${lines(snapshot.variants, JSON.stringify)}\n}\n}\n`);
    return;
  }
  const expected = expand(JSON.parse(readFileSync(snapshotUrl, 'utf8')));
  const received = expand(snapshot);
  assert.deepEqual(Object.keys(received).sort(), Object.keys(expected).sort());
  for (const name of Object.keys(expected)) assert.deepEqual(received[name], expected[name], name);
});
