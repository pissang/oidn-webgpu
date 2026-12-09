import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { UNet, initUNetFromBuffer, initUNetFromURL } from '../dist/oidn.js';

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

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

// A UNet whose tile execution is replaced, as in tileExecute.test.mjs.
function mockUNet(executeTile = async () => {}, features) {
  const unet = Object.create(UNet.prototype);
  unet._aux = false;
  unet._hdr = false;
  unet._modelSpec = { receptiveField: 0 };
  unet._layeredRoutes = new Map();
  unet._dynamicTileController = { tileSize: 16, observe() {} };
  unet._device = {
    queue: { onSubmittedWorkDone: async () => {} },
    limits: {
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 65_535
    },
    ...(features ? { features: new Set(features) } : {})
  };
  unet._processImageData = () => new Float32Array(32 * 16 * 3);
  unet._executeTile = executeTile;
  return unet;
}

test('both init forms pass the device and options', async () => {
  const device = fakeDevice();
  const forms = [
    () => initUNetFromBuffer(weights('rt_hdr.tza'), { device, hdr: true, tiling: 'tiles' }),
    () => initUNetFromBuffer(weights('rt_hdr.tza'), { device }, { hdr: true, tiling: 'tiles' })
  ];
  for (const init of forms) {
    const unet = await init();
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
    return { arrayBuffer: async () => weights('rt_ldr.tza') };
  };
  try {
    const device = fakeDevice();
    const current = await initUNetFromURL('/a.tza', { device, quality: 'fast' });
    const legacy = await initUNetFromURL('/b.tza', { device }, { quality: 'fast' });
    assert.deepEqual(requested, ['/a.tza', '/b.tza']);
    for (const unet of [current, legacy]) {
      assert.equal(unet.getDevice(), device);
      assert.equal(unet.getRuntimeInfo().quality, 'fast');
    }
  } finally {
    globalThis.fetch = previousFetch;
  }
});

test('aux defaults to what the weights expect and rejects explicit mismatches', async () => {
  const device = fakeDevice();
  const plain = await initUNetFromBuffer(weights('rt_ldr.tza'), { device });
  assert.equal(plain.getRuntimeInfo().aux, false);
  const guided = await initUNetFromBuffer(weights('rt_hdr_alb_nrm_small.tza'), { device, hdr: true });
  assert.equal(guided.getRuntimeInfo().aux, true);
  assert.equal(guided.getRuntimeInfo().inputChannels, 9);
  await assert.rejects(initUNetFromBuffer(weights('rt_ldr.tza'), { device, aux: true }), /expects 3 input channels/);
  await assert.rejects(
    initUNetFromBuffer(weights('rt_hdr_alb_nrm.tza'), { device, hdr: true, aux: false }),
    /expects 9 input channels/
  );
});

test('experimental options take precedence over deprecated top-level fields', async () => {
  const device = fakeDevice();
  const kernel = async (options) =>
    (await initUNetFromBuffer(weights('rt_ldr.tza'), { device, ...options })).getRuntimeInfo().kernel.configured;
  assert.equal(await kernel({ kernel: 'direct' }), 'direct');
  assert.equal(await kernel({ experimental: { kernel: 'direct' } }), 'direct');
  assert.equal(await kernel({ kernel: 'direct', experimental: { kernel: 'auto' } }), 'auto');
  const engine = await initUNetFromBuffer(weights('rt_ldr.tza'), {
    device, engine: 'webnn', experimental: { engine: 'wgsl' }
  });
  assert.equal(engine.getRuntimeInfo().gpuEngine, 'wgsl');
  assert.equal(engine.getRuntimeInfo().configuredEngine, 'wgsl');
});

test('targetSubmitMs replaces dynamicTile.targetTileTimeMs', async () => {
  const device = fakeDevice();
  const target = async (options) => {
    const info = (await initUNetFromBuffer(weights('rt_ldr.tza'), { device, ...options })).getRuntimeInfo();
    assert.equal(info.dynamicTile.targetTileTimeMs, info.targetSubmitMs);
    return info.targetSubmitMs;
  };
  assert.equal(await target({}), 16);
  assert.equal(await target({ dynamicTile: { targetTileTimeMs: 30 } }), 30);
  assert.equal(await target({ targetSubmitMs: 8 }), 8);
  assert.equal(await target({ targetSubmitMs: 8, dynamicTile: { targetTileTimeMs: 30, minTileSize: 128 } }), 8);
  const fixed = await initUNetFromBuffer(weights('rt_ldr.tza'), { device, targetSubmitMs: 8, dynamicTile: false });
  assert.equal(fixed.getRuntimeInfo().dynamicTile.enabled, false);
  await assert.rejects(initUNetFromBuffer(weights('rt_ldr.tza'), { device, tiling: 'whole' }), /Unsupported tiling/);
});

test('denoise resolves with the output and execution statistics', async () => {
  const unet = mockUNet();
  const progress = [];
  const result = await unet.denoise({ color: new ImageData(32, 16) }, {
    progress: (_output, _tileData, tile, index, count) => progress.push([tile.x, index, count])
  });
  assert.ok(result.output instanceof ImageData);
  assert.equal(result.output.width, 32);
  assert.equal(result.stats, unet._lastExecution);
  assert.equal(result.stats.tileCount, 2);
  assert.equal('profile' in result, false);
  assert.deepEqual(progress, [[0, 0, 2], [16, 1, 2]]);
});

test('per-call tiling overrides the default tiling', async () => {
  const unet = mockUNet();
  unet._defaultTiling = 'none';
  const color = new ImageData(32, 16);
  assert.equal((await unet.denoise({ color })).stats.tiling, 'none');
  assert.equal((await unet.denoise({ color }, { tiling: 'tiles' })).stats.tileCount, 2);
  // The deprecated wholeImage alias is still read by tileExecute.
  const legacy = await new Promise((resolve, reject) => {
    unet.tileExecute({ color, wholeImage: false, done: resolve, error: reject });
  });
  assert.ok(legacy instanceof ImageData);
  assert.equal(unet._lastExecution.tileCount, 2);
});

test('denoise returns a profile only when requested and supported', async () => {
  let captured = 0;
  const unet = mockUNet(async () => {}, ['timestamp-query']);
  unet._nativeExecutor = {
    profileNextExecution() { captured++; return true; },
    getLastExecutionProfile: async () => ({ totalMs: 1, layers: [{ id: 'conv', durationMs: 1 }] })
  };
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

  const unsupported = mockUNet(async () => {});
  unsupported._nativeExecutor = unet._nativeExecutor;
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
  assert.equal(unet._activeExecutionFailures?.size ?? 0, 0);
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
  assert.equal(unet._activeExecutionFailures.size, 0);
  inFlight.resolve();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(calls, 1);
  const next = await unet.denoise({ color }, { signal: new AbortController().signal });
  assert.equal(next.stats.tileCount, 2);
  // Aborting after completion has no effect.
  controller.abort();
});

test('denoise rejects validation, execution and progress failures', async () => {
  const unet = mockUNet();
  unet._aux = true;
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
