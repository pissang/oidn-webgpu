import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { Denoiser, UNet, initUNetFromBuffer, initUNetFromURL, loadDenoiser } from '../dist/oidn.js';
import { TilingPolicy, normalizeDenoiserOptions } from '../lib/denoiserConfig.js';
import {
  createDenoiser,
  deferred,
  fakeDevice as harnessDevice,
  fakeNativeExecutor,
  lastExecution,
  scopedErrorDevice,
  smallTileOptions
} from './denoiserHarness.mjs';

globalThis.GPUBuffer ??= class GPUBuffer {};
globalThis.GPUTexture ??= class GPUTexture {};
globalThis.GPUBufferUsage ??= {
  MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
  UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512
};
globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };
globalThis.ImageData ??= class ImageData {
  constructor(width, height) {
    this.width = width;
    this.height = height;
    this.data = new Uint8ClampedArray(width * height * 4);
  }
};

function weights(name) {
  const file = readFileSync(new URL(`../weights/${name}`, import.meta.url));
  return file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
}

function fakeDevice(features = ['shader-f16']) {
  return {
    features: new Set(features),
    limits: {
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupStorageSize: 32768,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxBufferSize: 256 * 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 65_535
    },
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createShaderModule: () => ({}),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer(descriptor) {
      const data = new ArrayBuffer(descriptor.size);
      return { size: descriptor.size, getMappedRange: () => data, unmap() {}, destroy() {} };
    },
    createBindGroup: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
      finish: () => ({})
    })
  };
}

// A 32x16 denoiser with 16 px tiles and no overlap, whose tile execution is replaced.
function mockUNet(executeTile = async () => {}, { features, native, weights, options } = {}) {
  return createDenoiser({
    device: harnessDevice({ features }),
    executeTile,
    native,
    weights,
    options: { ...smallTileOptions(), ...options }
  });
}

test('UNet is a deprecated alias of the Denoiser class', () => {
  assert.equal(UNet, Denoiser);
  const unet = Object.create(UNet.prototype);
  assert.ok(unet instanceof Denoiser);
  assert.ok(Object.create(Denoiser.prototype) instanceof UNet);
});

test('loadDenoiser accepts an ArrayBuffer, a Uint8Array view, a string and a URL', async () => {
  const device = fakeDevice();
  const bytes = new Uint8Array(weights('rt_hdr.tza'));
  const padded = new Uint8Array(bytes.byteLength + 8);
  padded.set(bytes, 4);
  const previousFetch = globalThis.fetch;
  const requested = [];
  globalThis.fetch = async (url) => {
    requested.push(String(url));
    return String(url).endsWith('missing.tza')
      ? { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) }
      : { ok: true, status: 200, arrayBuffer: async () => bytes.slice().buffer };
  };
  try {
    // Node's Buffer#slice shares memory, so a Buffer subarray must be copied by its own bytes.
    const prefixed = Buffer.concat([Buffer.alloc(16, 7), Buffer.from(bytes)]);
    for (const source of [bytes.slice().buffer, bytes, padded.subarray(4, 4 + bytes.byteLength),
      prefixed.subarray(16), '/w.tza',
      new URL('https://example.test/w.tza')]) {
      const denoiser = await loadDenoiser(source, { device, hdr: true });
      assert.ok(denoiser instanceof Denoiser);
      assert.equal(denoiser.getDevice(), device);
      assert.equal(denoiser.getRuntimeInfo().model, 'oidn-unet-small-v1');
    }
    assert.deepEqual(requested, ['/w.tza', 'https://example.test/w.tza']);
    await assert.rejects(loadDenoiser('/missing.tza', { device }), /HTTP 404/);
  } finally {
    globalThis.fetch = previousFetch;
  }
});

test('deprecated init functions accept both forms and return a Denoiser', async () => {
  const device = fakeDevice();
  const forms = [
    () => loadDenoiser(weights('rt_hdr.tza'), { device, hdr: true, tiling: 'tiles' }),
    () => initUNetFromBuffer(weights('rt_hdr.tza'), { device, hdr: true, tiling: 'tiles' }),
    () => initUNetFromBuffer(weights('rt_hdr.tza'), { device }, { hdr: true, tiling: 'tiles' })
  ];
  for (const init of forms) {
    const unet = await init();
    assert.ok(unet instanceof Denoiser);
    assert.ok(unet instanceof UNet);
    assert.equal(unet.getDevice(), device);
    const info = unet.getRuntimeInfo();
    assert.equal(info.hdr, true);
    assert.equal(info.tiling, 'tiles');
    unet.dispose();
  }
  const deviceOnly = await initUNetFromBuffer(weights('rt_ldr.tza'), { device });
  assert.equal(deviceOnly.getDevice(), device);
  assert.equal(deviceOnly.getRuntimeInfo().hdr, false);
  assert.equal(deviceOnly.getRuntimeInfo().tiling, 'auto');
});

test('initUNetFromURL accepts both forms', async () => {
  const previousFetch = globalThis.fetch;
  const requested = [];
  globalThis.fetch = async (url) => {
    requested.push(url);
    // The deprecated wrapper does not read the HTTP status, as in 0.6.
    return { ok: false, status: 0, arrayBuffer: async () => weights('rt_ldr.tza') };
  };
  try {
    const device = fakeDevice();
    const current = await initUNetFromURL('/a.tza', { device, quality: 'fast' });
    const legacy = await initUNetFromURL('/b.tza', { device }, { quality: 'fast' });
    assert.deepEqual(requested, ['/a.tza', '/b.tza']);
    for (const unet of [current, legacy]) {
      assert.ok(unet instanceof Denoiser);
      assert.equal(unet.getDevice(), device);
      assert.equal(unet.getRuntimeInfo().quality, 'fast');
    }
  } finally {
    globalThis.fetch = previousFetch;
  }
});

test('aux defaults to what the weights expect and rejects explicit mismatches', async () => {
  const device = fakeDevice();
  const plain = await loadDenoiser(weights('rt_ldr.tza'), { device });
  assert.equal(plain.getRuntimeInfo().aux, false);
  const guided = await loadDenoiser(weights('rt_hdr_alb_nrm_small.tza'), { device, hdr: true });
  assert.equal(guided.getRuntimeInfo().aux, true);
  assert.equal(guided.getRuntimeInfo().inputChannels, 9);
  await assert.rejects(loadDenoiser(weights('rt_ldr.tza'), { device, aux: true }), /expects 3 input channels/);
  await assert.rejects(
    loadDenoiser(weights('rt_hdr_alb_nrm.tza'), { device, hdr: true, aux: false }),
    /expects 9 input channels/
  );
});

test('experimental options take precedence over deprecated top-level fields', async () => {
  const device = fakeDevice();
  const kernel = async (options) =>
    (await loadDenoiser(weights('rt_ldr.tza'), { device, ...options })).getRuntimeInfo().kernel.configured;
  assert.equal(await kernel({ kernel: 'direct' }), 'direct');
  assert.equal(await kernel({ experimental: { kernel: 'direct' } }), 'direct');
  assert.equal(await kernel({ kernel: 'direct', experimental: { kernel: 'auto' } }), 'auto');
  const engine = await loadDenoiser(weights('rt_ldr.tza'), {
    device, engine: 'webnn', experimental: { engine: 'wgsl' }
  });
  assert.equal(engine.getRuntimeInfo().gpuEngine, 'wgsl');
  assert.equal(engine.getRuntimeInfo().configuredEngine, 'wgsl');
});

test('targetSubmitMs replaces dynamicTile.targetTileTimeMs', async () => {
  const device = fakeDevice();
  const target = async (options) => {
    const info = (await loadDenoiser(weights('rt_ldr.tza'), { device, ...options })).getRuntimeInfo();
    assert.equal(info.dynamicTile.targetTileTimeMs, info.targetSubmitMs);
    return info.targetSubmitMs;
  };
  assert.equal(await target({}), 16);
  assert.equal(await target({ dynamicTile: { targetTileTimeMs: 30 } }), 30);
  assert.equal(await target({ targetSubmitMs: 8 }), 8);
  assert.equal(await target({ targetSubmitMs: 8, dynamicTile: { targetTileTimeMs: 30, minTileSize: 128 } }), 8);
  const fixed = await loadDenoiser(weights('rt_ldr.tza'), { device, targetSubmitMs: 8, dynamicTile: false });
  assert.equal(fixed.getRuntimeInfo().dynamicTile.enabled, false);
  await assert.rejects(loadDenoiser(weights('rt_ldr.tza'), { device, tiling: 'whole' }), /Unsupported tiling/);
});

test('denoise resolves with the output and execution statistics', async () => {
  const unet = mockUNet();
  const progress = [];
  const result = await unet.denoise({ color: new ImageData(32, 16) }, {
    progress: (_output, _tileData, tile, index, count) => progress.push([tile.x, index, count])
  });
  assert.ok(result.output instanceof ImageData);
  assert.equal(result.output.width, 32);
  assert.equal(result.stats, lastExecution(unet));
  assert.equal(result.stats.tileCount, 2);
  assert.equal('profile' in result, false);
  assert.deepEqual(progress, [[0, 0, 2], [16, 1, 2]]);
});

test('per-call tiling overrides the default tiling', async () => {
  const unet = mockUNet(undefined, { options: { tiling: 'none' } });
  const color = new ImageData(32, 16);
  assert.equal((await unet.denoise({ color })).stats.tiling, 'none');
  assert.equal((await unet.denoise({ color }, { tiling: { tileSize: 16 } })).stats.tileCount, 2);
  // The deprecated wholeImage alias is still read by tileExecute.
  const legacy = await new Promise((resolve, reject) => {
    unet.tileExecute({ color, wholeImage: false, done: resolve, error: reject });
  });
  assert.ok(legacy instanceof ImageData);
  assert.equal(lastExecution(unet).tileCount, 2);
});

test('denoise returns a profile only when requested and supported', async () => {
  let captured = 0;
  const native = fakeNativeExecutor({
    profileNextExecution() { captured++; return true; },
    getLastExecutionProfile: async () => ({ totalMs: 1, layers: [{ id: 'conv', durationMs: 1 }] })
  });
  const unet = mockUNet(async () => {}, { features: ['timestamp-query'], native });
  const color = new ImageData(32, 16);
  const profiled = await unet.denoise({ color }, { profile: true });
  assert.deepEqual(profiled.profile, { totalMs: 2, layers: [{ id: 'conv', durationMs: 2 }] });
  assert.equal(captured, 2);
  // The deprecated accessor still sees the latest profile.
  assert.deepEqual(await unet.getLastExecutionProfile(), profiled.profile);
  assert.equal('profile' in await unet.denoise({ color }), false);
  assert.equal(captured, 2);
  // profileNextExecution is consumed by the next call, but only profile: true
  // returns the profile in the result.
  assert.equal(unet.profileNextExecution(), true);
  assert.equal('profile' in await unet.denoise({ color }), false);
  assert.equal(captured, 4);

  const unsupported = mockUNet(async () => {}, { native });
  assert.equal('profile' in await unsupported.denoise({ color }, { profile: true }), false);
  assert.equal(captured, 4);
});

test('an already-aborted signal rejects without submitting work', async () => {
  let executed = 0;
  const unet = mockUNet(async () => { executed++; });
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(unet.denoise({ color: new ImageData(32, 16) }, { signal: controller.signal }), {
    name: 'AbortError'
  });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(executed, 0);
  assert.equal(unet.getRuntimeInfo().activeExecutionCount, 0);
});

test('aborting mid-run rejects with AbortError and the next call still works', async () => {
  const inFlight = deferred();
  let calls = 0;
  const unet = mockUNet(() => (++calls === 1 ? inFlight.promise : Promise.resolve()));
  const controller = new AbortController();
  const color = new ImageData(32, 16);
  const pending = unet.denoise({ color }, { signal: controller.signal });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(calls, 1);
  controller.abort(new Error('custom reason'));
  await assert.rejects(pending, (reason) => reason instanceof DOMException && reason.name === 'AbortError');
  assert.equal(unet.getRuntimeInfo().activeExecutionCount, 0);
  inFlight.resolve();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(calls, 1);
  const next = await unet.denoise({ color }, { signal: new AbortController().signal });
  assert.equal(next.stats.tileCount, 2);
  // Aborting after completion has no effect.
  controller.abort();
});

test('denoise rejects validation, execution and progress failures', async () => {
  const unet = mockUNet(undefined, { weights: 'rt_hdr_alb_nrm_small.tza', options: { hdr: true } });
  const missingGuides = unet.denoise({ color: new ImageData(32, 16) });
  assert.ok(missingGuides instanceof Promise);
  await assert.rejects(missingGuides, /Normal map and albedo map are both required/);

  const failure = new Error('tile failed');
  await assert.rejects(mockUNet(async () => { throw failure; }).denoise({ color: new ImageData(32, 16) }), failure);

  const progressFailure = new Error('progress failed');
  await assert.rejects(
    mockUNet().denoise({ color: new ImageData(32, 16) }, { progress: () => { throw progressFailure; } }),
    progressFailure
  );
});

test('tiling options resolve against the deprecated maxTileSize and dynamicTile', async () => {
  const device = fakeDevice();
  const load = (options) => loadDenoiser(weights('rt_hdr_alb_nrm_small.tza'), { device, hdr: true, ...options });
  // Tiling policy of a denoiser whose kernels support automatic routing.
  const policy = (options) => new TilingPolicy(normalizeDenoiserOptions({ hdr: true, ...options }), true);
  const resolve = (tiling, tiles, wholeImage) => tiling.resolve(tiles, wholeImage, () => true);
  const plain = policy({});
  assert.equal(resolve(plain).strips, true);
  assert.equal(resolve(plain).largerTiles, true);
  assert.equal(resolve(plain, 'tiles').controller.maxTileSize, 512);

  for (const legacy of [{ maxTileSize: 256 }, { dynamicTile: false }, { maxTileSize: 256, dynamicTile: false }]) {
    const tiling = policy(legacy);
    const implicit = resolve(tiling);
    // The deprecated options size rectangular tiles and keep row strips.
    assert.equal(implicit.strips, true);
    assert.equal(implicit.largerTiles, false);
    assert.equal(implicit.controller, tiling.defaultController);
    for (const tiles of ['auto', 'tiles']) {
      const explicit = resolve(tiling, tiles);
      assert.equal(explicit.largerTiles, true);
      assert.equal(explicit.controller.maxTileSize, 512);
      assert.equal(explicit.controller.enabled, true);
    }
    assert.equal(resolve(policy({ ...legacy, tiling: 'auto' })).largerTiles, true);
    // wholeImage: false requests the default partitioning, as in 0.6.
    assert.equal(resolve(tiling, undefined, false).mode, 'auto');
    assert.equal(resolve(tiling, undefined, false).strips, true);
    // getRuntimeInfo keeps reporting the deprecated controller.
    const denoiser = await load(legacy);
    assert.equal(denoiser.getRuntimeInfo().dynamicTile.maxTileSize, legacy.maxTileSize ?? 512);
  }

  const fixedOptions = { tiling: { tileSize: 300 }, targetSubmitMs: 10, maxTileSize: 128 };
  const fixed = await load(fixedOptions);
  assert.deepEqual(fixed.getRuntimeInfo().tiling, { tileSize: 300 });
  assert.equal(fixed.getRuntimeInfo().targetSubmitMs, 10);
  const resolved = resolve(policy(fixedOptions));
  assert.equal(resolved.fixedTileSize, 288);
  assert.equal(resolved.strips, false);
  assert.equal(resolve(policy(fixedOptions), 'auto').fixedTileSize, undefined);
  for (const tileSize of [0, 2.5, '64']) {
    await assert.rejects(load({ tiling: { tileSize } }), /Unsupported tiling/);
  }
});

test("tiling 'none' falls back when the whole-image footprint is unknown", async () => {
  const native = fakeNativeExecutor({ tileFootprint: () => undefined });
  const unet = mockUNet(async () => {}, { native, options: { tiling: 'none' } });
  // The 'auto' fallback splits an image wider than one 512 px tile.
  const { stats } = await unet.denoise({ color: new ImageData(1100, 16) });
  assert.equal(stats.tiling, 'tiles');
  const fits = mockUNet(async () => {}, { options: { tiling: 'none' } });
  assert.equal((await fits.denoise({ color: new ImageData(32, 16) })).stats.tiling, 'none');
});

test('GPU validation errors raised while a run submits reject it', async () => {
  const validation = { message: 'Buffer usage lacks STORAGE' };
  for (const errorScope of ['validation', 'out-of-memory']) {
    const device = harnessDevice();
    const scopes = [];
    let failed = false;
    device.pushErrorScope = (filter) => scopes.push(filter);
    device.popErrorScope = async () => {
      const filter = scopes.pop();
      if (filter === errorScope && !failed) {
        failed = true;
        return validation;
      }
      return null;
    };
    let submitted = 0;
    const unet = createDenoiser({
      device,
      executeTile: async () => { submitted++; assert.ok(scopes.includes(errorScope)); },
      options: smallTileOptions()
    });
    await assert.rejects(unet.denoise({ color: new ImageData(32, 16) }), (reason) => reason === validation);
    assert.equal(submitted, 2);
    assert.deepEqual(scopes, []);
    const legacy = await new Promise((resolve) => {
      failed = false;
      unet.tileExecute({ color: new ImageData(32, 16), done: () => resolve('done'), error: resolve });
    });
    assert.equal(legacy, validation);
    // Later runs without GPU errors resolve.
    assert.equal((await unet.denoise({ color: new ImageData(32, 16) })).stats.tileCount, 2);
  }
});

test('a queued CPU run reports the GPU errors of its own deferred submission', async () => {
  const device = scopedErrorDevice();
  const validation = { message: 'binding exceeds maxStorageBufferBindingSize' };
  const readback = deferred();
  let calls = 0;
  // The first run keeps its readback map in flight; the next run submits after it.
  const unet = createDenoiser({
    device,
    executeTile: async (...args) => {
      const control = args[10];
      const scoped = control?.scoped ?? ((submit) => submit());
      if (calls++ === 0) return readback.promise;
      await readback.promise;
      scoped(() => device.raise(validation));
    },
    options: smallTileOptions()
  });
  const controller = new AbortController();
  const first = unet.denoise({ color: new ImageData(16, 16) }, { signal: controller.signal });
  controller.abort();
  await assert.rejects(first, { name: 'AbortError' });
  const second = unet.denoise({ color: new ImageData(16, 16) });
  await new Promise((resolve) => setTimeout(resolve, 0));
  readback.resolve();
  await assert.rejects(second, (reason) => reason === validation);
  assert.deepEqual(device.uncaptured, []);
  assert.equal(device.openScopes(), 0);
});
