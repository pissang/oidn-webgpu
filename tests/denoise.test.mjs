import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { Denoiser, UNet, initUNetFromBuffer, initUNetFromURL, loadDenoiser } from '../lib/main.js';
import * as bundle from '../dist/oidn.js';
import { TilingPolicy, normalizePriority } from '../lib/denoiserConfig.js';
import { MIGRATION_GUIDE_URL, deprecationMessage } from '../lib/deprecation.js';
import {
  captureDeprecations,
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
    options: { ...smallTileOptions(), ...options },
    tileSize: 16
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

test('the bundle loads a denoiser through the same API', async () => {
  const denoiser = await bundle.loadDenoiser(weights('rt_ldr.tza'), { device: fakeDevice() });
  assert.ok(denoiser instanceof bundle.Denoiser);
  assert.equal(bundle.UNet, bundle.Denoiser);
  assert.equal(denoiser.getRuntimeInfo().model, 'oidn-unet-small-v1');
});

test('deprecated init functions accept both forms and return a Denoiser', async () => {
  const device = fakeDevice();
  const { warnings, restore } = captureDeprecations();
  try {
    const forms = [
      // A stray 0.7.0 tiling only warns.
      () => loadDenoiser(weights('rt_hdr.tza'), { device, hdr: true, tiling: 'tiles' }),
      () => initUNetFromBuffer(weights('rt_hdr.tza'), { device, hdr: true }),
      () => initUNetFromBuffer(weights('rt_hdr.tza'), { device }, { hdr: true })
    ];
    for (const init of forms) {
      const unet = await init();
      assert.ok(unet instanceof Denoiser);
      assert.ok(unet instanceof UNet);
      assert.equal(unet.getDevice(), device);
      assert.equal(unet.getRuntimeInfo().hdr, true);
      unet.dispose();
    }
    const deviceOnly = await initUNetFromBuffer(weights('rt_ldr.tza'), { device });
    assert.equal(deviceOnly.getDevice(), device);
    assert.equal(deviceOnly.getRuntimeInfo().hdr, false);
    assert.deepEqual(warnings, [deprecationMessage('tiling'), deprecationMessage('initUNetFromBuffer')]);
  } finally {
    restore();
  }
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
    // A stray 0.7.0 quality only warns.
    const current = await initUNetFromURL('/a.tza', { device, quality: 'fast' });
    const legacy = await initUNetFromURL('/b.tza', { device }, { maxTileSize: 256, dynamicTile: false });
    assert.deepEqual(requested, ['/a.tza', '/b.tza']);
    for (const unet of [current, legacy]) {
      assert.ok(unet instanceof Denoiser);
      assert.equal(unet.getDevice(), device);
      assert.equal('quality' in unet.getRuntimeInfo(), false);
    }
  } finally {
    globalThis.fetch = previousFetch;
  }
});

test('deprecation warnings name the replacement, link the guide and fire once per form', async () => {
  const device = fakeDevice();
  const { warnings, restore } = captureDeprecations();
  try {
    const legacy = {
      device, aux: false, maxTileSize: 128, dynamicTile: false, engine: 'wgsl', kernel: 'auto',
      quality: 'fast', tiling: 'none'
    };
    await loadDenoiser(weights('rt_ldr.tza'), legacy);
    await loadDenoiser(weights('rt_ldr.tza'), legacy);
    assert.deepEqual(warnings, ['engine', 'kernel', 'aux', 'maxTileSize', 'dynamicTile', 'tiling', 'quality']
      .map(deprecationMessage));
    for (const warning of warnings) {
      assert.match(warning, /^oidn-webgpu: /);
      assert.ok(warning.endsWith(`See ${MIGRATION_GUIDE_URL}`));
    }
    assert.match(MIGRATION_GUIDE_URL, /^https:\/\/github\.com\/pissang\/oidn-webgpu\/.*docs\/migration-0\.7\.md$/);
  } finally {
    restore();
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

test('targetSubmitMs sets the submission target and the retired tile options have no effect', async () => {
  const device = fakeDevice();
  const info = async (options) => (await loadDenoiser(weights('rt_ldr.tza'), { device, ...options })).getRuntimeInfo();
  const target = async (options) => {
    const runtime = await info(options);
    assert.equal(runtime.debug.tileController.targetTileTimeMs, runtime.targetSubmitMs);
    // The 0.6 path keeps reading the controller.
    assert.deepEqual(runtime.dynamicTile, runtime.debug.tileController);
    return runtime.targetSubmitMs;
  };
  assert.equal(await target({}), 16);
  assert.equal(await target({ targetSubmitMs: 8 }), 8);
  assert.equal(await target({ dynamicTile: { targetTileTimeMs: 30 } }), 16);
  const legacy = await info({ maxTileSize: 128, dynamicTile: false });
  assert.deepEqual(legacy.dynamicTile, (await info({})).dynamicTile);
  assert.equal(legacy.dynamicTile.enabled, true);
  assert.equal(legacy.dynamicTile.maxTileSize, 512);
  // Retired 0.7.0 values never throw.
  for (const options of [{ tiling: 'whole' }, { tiling: { tileSize: 0 } }, { quality: 'ultra' }]) {
    assert.ok(await loadDenoiser(weights('rt_ldr.tza'), { device, ...options }));
  }
});

test('getRuntimeInfo keeps the configuration at the top and diagnostics under debug', async () => {
  const runtime = await (await loadDenoiser(weights('rt_ldr.tza'), { device: fakeDevice() })).getRuntimeInfo();
  for (const field of ['precision', 'aux', 'hdr', 'hdrTransfer', 'model', 'modelFamily', 'inputChannels',
    'targetSubmitMs', 'resources', 'gpuEngine', 'configuredEngine', 'activeExecutionCount', 'debug']) {
    assert.ok(field in runtime, field);
  }
  for (const field of ['quality', 'tiling']) assert.equal(field in runtime, false, field);
  assert.equal(runtime.kernel, runtime.debug.kernel);
  assert.equal(runtime.debug.kernel.configured, 'auto');
});

test('denoise resolves with the output and execution statistics', async () => {
  const unet = mockUNet();
  const progress = [];
  const result = await unet.denoise({ color: new ImageData(32, 16) }, {
    progress: ({ output, region, data, index, count }) => {
      assert.ok(output instanceof ImageData);
      assert.equal(data.width, region.width);
      progress.push([region, index, count]);
    }
  });
  assert.ok(result.output instanceof ImageData);
  assert.equal(result.output.width, 32);
  assert.deepEqual(Object.keys(result.stats).sort(), ['durationMs', 'parts', 'route', 'submitMs']);
  assert.equal(result.stats.route, 'tiles');
  assert.equal(result.stats.parts, 2);
  assert.deepEqual(Object.keys(result.stats.submitMs).sort(), ['max', 'mean', 'median', 'min']);
  const info = lastExecution(unet);
  assert.equal(info.route, 'tiles');
  assert.equal(info.parts, 2);
  // 0.6 fields stay readable.
  assert.equal(info.tileCount, 2);
  assert.equal(info.tileColumns, 2);
  assert.equal(info.tileRows, 1);
  assert.equal(info.tileTimeMs, info.submitMs);
  assert.equal('profile' in result, false);
  assert.deepEqual(progress, [
    [{ x: 0, y: 0, width: 16, height: 16 }, 0, 2],
    [{ x: 16, y: 0, width: 16, height: 16 }, 1, 2]
  ]);
});

test('0.7.0 positional progress callbacks and stats fields keep working with a warning', async () => {
  const { warnings, restore } = captureDeprecations();
  try {
    const unet = mockUNet();
    const calls = [];
    const result = await unet.denoise({ color: new ImageData(32, 16) }, {
      tiling: 'auto', tileOverlap: 32,
      progress: (output, tileData, tile, currentIdx, totalIdx) => {
        assert.ok(output instanceof ImageData);
        assert.equal(output.width, 32);
        assert.equal(tileData.width, tile.width);
        calls.push([tile.x, tile.y, tile.width, tile.height, currentIdx, totalIdx]);
      }
    });
    assert.deepEqual(calls, [[0, 0, 16, 16, 0, 2], [16, 0, 16, 16, 1, 2]]);
    // The 0.7.0 fields read through but do not enumerate.
    assert.deepEqual(Object.keys(result.stats).sort(), ['durationMs', 'parts', 'route', 'submitMs']);
    assert.equal(result.stats.tiling, 'tiles');
    assert.equal(result.stats.tileCount, 2);
    assert.equal(result.stats.tileTimeMs, result.stats.submitMs);
    assert.deepEqual([result.stats.width, result.stats.height, result.stats.tileColumns, result.stats.tileRows],
      [32, 16, 2, 1]);
    assert.deepEqual(warnings, ['positionalProgress', 'tiling', 'tileOverlap', 'legacyStats'].map(deprecationMessage));
    // One declared parameter selects the progress event.
    const events = [];
    await unet.denoise({ color: new ImageData(32, 16) }, { progress: (event) => events.push(event.index) });
    assert.deepEqual(events, [0, 1]);
  } finally {
    restore();
  }
});

test('priority selects the whole image or the responsive route; deprecated aliases map to it', async () => {
  const unet = mockUNet();
  const color = new ImageData(32, 16);
  assert.equal((await unet.denoise({ color })).stats.route, 'tiles');
  assert.equal((await unet.denoise({ color }, { priority: 'responsive' })).stats.parts, 2);
  const whole = await unet.denoise({ color }, { priority: 'throughput' });
  assert.equal(whole.stats.route, 'whole');
  assert.equal(whole.stats.parts, 1);
  // A stray 0.7.0 tiling: 'none' maps to throughput; priority wins over it.
  assert.equal((await unet.denoise({ color }, { tiling: 'none' })).stats.route, 'whole');
  assert.equal((await unet.denoise({ color }, { tiling: 'none', priority: 'responsive' })).stats.route, 'tiles');
  assert.equal((await unet.denoise({ color }, { tiling: { tileSize: 0 } })).stats.route, 'tiles');
  // A 0.7.0 load-time tiling: 'none' becomes the default priority.
  const throughput = mockUNet(undefined, { options: { tiling: 'none' } });
  assert.equal((await throughput.denoise({ color })).stats.route, 'whole');
  assert.equal((await throughput.denoise({ color }, { priority: 'responsive' })).stats.route, 'tiles');
  await assert.rejects(unet.denoise({ color }, { priority: 'fast' }), /Unsupported priority/);
  // 1e-50 rounds to f32 zero, 1e50 to f32 infinity and 1e-39 has an infinite f32 reciprocal.
  for (const inputScale of [0, -1, NaN, Infinity, 1e-50, 1e50, 1e-39]) {
    await assert.rejects(unet.denoise({ color }, { inputScale }), /inputScale must be a positive number/);
  }
  // wholeImage on tileExecute maps to priority.
  for (const [wholeImage, route] of [[true, 'whole'], [false, 'tiles']]) {
    const legacy = await new Promise((resolve, reject) => {
      unet.tileExecute({ color, wholeImage, done: resolve, error: reject });
    });
    assert.ok(legacy instanceof ImageData);
    assert.equal(lastExecution(unet).route, route);
  }
});

test('normalizePriority resolves priority, wholeImage and tiling in that order', () => {
  assert.equal(normalizePriority({}, 'responsive'), 'responsive');
  assert.equal(normalizePriority({}, 'throughput'), 'throughput');
  assert.equal(normalizePriority({ wholeImage: true }, 'responsive'), 'throughput');
  assert.equal(normalizePriority({ wholeImage: false }, 'throughput'), 'responsive');
  assert.equal(normalizePriority({ priority: 'responsive', wholeImage: true }, 'responsive'), 'responsive');
  assert.equal(normalizePriority({ wholeImage: false, tiling: 'none' }, 'responsive'), 'responsive');
  assert.equal(normalizePriority({ tiling: 'tiles' }, 'responsive'), 'responsive');
  assert.throws(() => normalizePriority({ priority: 'whole' }, 'responsive'), /Unsupported priority/);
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
  assert.equal(next.stats.parts, 2);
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

test('the tiling policy routes by priority and the internal fixed tile edge', () => {
  const fits = () => true;
  const automatic = new TilingPolicy(undefined, true);
  assert.equal(automatic.controller.maxTileSize, 512);
  assert.equal(automatic.controller.enabled, true);
  assert.deepEqual(
    [automatic.resolve('responsive', fits).whole, automatic.resolve('responsive', fits).automatic], [false, true]);
  assert.equal(automatic.resolve('throughput', fits).whole, true);
  assert.equal(automatic.resolve('throughput', () => false).whole, false);
  assert.equal(new TilingPolicy(8, true).controller.targetTileTimeMs, 8);
  assert.equal(new TilingPolicy(undefined, undefined).resolve('responsive', fits).automatic, false);
  const fixed = new TilingPolicy(undefined, true, 300);
  assert.equal(fixed.controller.tileSize, 288);
  assert.equal(fixed.controller.enabled, false);
  assert.equal(fixed.resolve('responsive', fits).automatic, false);
  assert.equal(fixed.resolve('throughput', fits).whole, true);
});

test("priority 'throughput' falls back when the whole-image footprint is unknown", async () => {
  const native = fakeNativeExecutor({ tileFootprint: () => undefined });
  const unet = mockUNet(async () => {}, { native });
  const { stats } = await unet.denoise({ color: new ImageData(1100, 16) }, { priority: 'throughput' });
  assert.equal(stats.route, 'tiles');
  assert.equal((await mockUNet().denoise({ color: new ImageData(32, 16) }, { priority: 'throughput' })).stats.route, 'whole');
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
      options: smallTileOptions(),
    tileSize: 16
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
    assert.equal((await unet.denoise({ color: new ImageData(32, 16) })).stats.parts, 2);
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
    options: smallTileOptions(),
    tileSize: 16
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
