import test from 'node:test';
import assert from 'node:assert/strict';

import { NativeUNetExecutor } from '../lib/nativeUNet.js';
import { TileProcessor } from '../lib/tileProcessor.js';
import { avgLogLum, hdrTransferFuncCPU } from '../lib/hdrTransfer.js';
import { planTileGrid } from '../lib/tileScheduler.js';
import { DefaultGPUTilePlanner } from '../lib/defaultGPUTilePlanner.js';
import {
  DEVICE_LIMITS,
  scopedErrorDevice,
  OIDN_UNET_SMALL_SPEC,
  createDenoiser,
  deferred,
  fakeDevice,
  fakeNativeExecutor,
  lastExecution,
  run,
  smallTileOptions
} from './denoiserHarness.mjs';

// A 32x16 denoiser with 16 px tiles and no overlap, whose tile execution is replaced.
function createUNet(executeTile, queueDone = async () => {}, deviceLost) {
  return createDenoiser({
    device: fakeDevice({ queueDone, lost: deviceLost }),
    executeTile,
    options: smallTileOptions(),
    tileSize: 16
  });
}

test('normalizes CPU auxiliary images by their own storage type', () => {
  const tiles = new TileProcessor(fakeDevice(), true, 'pu');
  const image = (data) => ({ data, width: 2, height: 1 });
  const albedo8 = new Uint8ClampedArray([51, 102, 153, 255, 204, 255, 0, 255]);
  const normal8 = new Uint8ClampedArray([0, 128, 255, 255, 255, 64, 0, 255]);
  const normalized = (data) => Float32Array.from(data, (value) => value / 255);
  for (const hdr of [false, true]) {
    const color = image(hdr
      ? new Float32Array([0.5, 2, 4, 1, 8, 0.25, 1, 1])
      : new Uint8ClampedArray([32, 64, 128, 255, 255, 0, 64, 255]));
    const expected = new Float32Array(18);
    for (let pixel = 0; pixel < 2; pixel++) {
      for (let channel = 0; channel < 3; channel++) {
        expected[pixel * 9 + channel] = color.data[pixel * 4 + channel] / (hdr ? 1 : 255);
        expected[pixel * 9 + 3 + channel] = albedo8[pixel * 4 + channel] / 255;
        expected[pixel * 9 + 6 + channel] = normal8[pixel * 4 + channel] / 255;
      }
    }
    for (const albedo of [albedo8, normalized(albedo8)]) {
      for (const normal of [normal8, normalized(normal8)]) {
        assert.deepEqual(tiles.processImageData(color, image(albedo), image(normal), hdr), expected);
      }
    }
  }
});

test('validates sizes of floating-point CPU auxiliary images', () => {
  const tiles = new TileProcessor(fakeDevice(), true, 'pu');
  const image = (width, height) => ({ data: new Float32Array(width * height * 4), width, height });
  assert.throws(() => tiles.processImageData(image(2, 1), image(1, 2), image(1, 2), true), /Image size mismatch/);
  assert.throws(() => tiles.processImageData(image(2, 1), image(2, 1), image(1, 2), true), /Image size mismatch/);
});

test('CPU HDR tiles share whole-image exposure and zero-pad after HDR transfer', async () => {
  for (const [width, height] of [[64, 23], [23, 64], [64, 32]]) {
    const color = { width, height, data: new Float32Array(width * height * 4) };
    const albedo = { width, height, data: new Float32Array(color.data.length).fill(0.375) };
    const normal = { width, height, data: new Float32Array(color.data.length).fill(0.75) };
    for (let pixel = 0; pixel < width * height; pixel++) {
      color.data.set([0.25 + pixel / 128, 0.75, 2, 0.5], pixel * 4);
    }
    const inputScale = avgLogLum({ data: color.data, channels: 4 });
    let wholeOutput;
    for (const wholeImage of [true, false]) {
      const { tiles } = planTileGrid(width, height, wholeImage ? 64 : 32, 16);
      let tileIndex = 0;
      const native = fakeNativeExecutor({
        async executeCPU(tensor, tensorWidth, tensorHeight) {
          const tile = tiles[tileIndex++].input;
          assert.equal(tensorWidth, tile.width);
          assert.equal(tensorHeight, tile.height);
          assert.equal(tensor.length, tile.width * tile.height * 9);
          const validPixels = [];
          for (let y = tile.y; y < Math.min(tile.y + tile.height, height); y++) {
            for (let x = tile.x; x < Math.min(tile.x + tile.width, width); x++) {
              validPixels.push(x + y * width);
            }
          }
          const rgb = Float32Array.from(validPixels.flatMap(
            (pixel) => Array.from(color.data.subarray(pixel * 4, pixel * 4 + 3))
          ));
          const encoded = hdrTransferFuncCPU({
            data: rgb, channels: 3, inputScale
          });
          const expected = new Float32Array(tensor.length);
          validPixels.forEach((pixel, index) => {
            const x = pixel % width - tile.x;
            const y = Math.floor(pixel / width) - tile.y;
            const offset = (y * tensorWidth + x) * 9;
            expected.set(encoded.subarray(index * 3, index * 3 + 3), offset);
            expected.set([0.375, 0.375, 0.375, 0.75, 0.75, 0.75], offset + 3);
          });
          assert.deepEqual(tensor, expected);
          const output = new Float32Array(tensorWidth * tensorHeight * 3);
          for (let pixel = 0; pixel < output.length / 3; pixel++) {
            output.set(tensor.subarray(pixel * 9, pixel * 9 + 3), pixel * 3);
          }
          return output;
        }
      });
      // Real input conversion and tile execution on the 9-channel weights.
      // A 32 px receptive field gives the 16 px overlap; tileOverlap is a no-op.
      const unet = createDenoiser({
        weights: 'rt_hdr_alb_nrm_small.tza',
        native,
        options: { hdr: true, modelSpec: { ...OIDN_UNET_SMALL_SPEC, receptiveField: 32 } },
        tileSize: 32
      });
      const result = await run(unet, { color, albedo, normal, wholeImage, tileOverlap: 48 });
      if (result.type === 'error') throw result.reason;
      assert.equal(tileIndex, tiles.length);
      assert.equal(result.output.width, width);
      assert.equal(result.output.height, height);
      if (wholeImage) wholeOutput = result.output.data;
      else assert.deepEqual(result.output.data, wholeOutput);
      for (let i = 0; i < color.data.length; i++) {
        if (i % 4 === 3) {
          assert.equal(result.output.data[i], 1);
        } else {
          assert.ok(Math.abs(result.output.data[i] - color.data[i]) < 1e-5, `pixel value ${i}`);
        }
      }
    }
  }
});

test('CPU HDR inputScale replaces the automatic exposure', async () => {
  const width = 32;
  const height = 16;
  const color = { width, height, data: new Float32Array(width * height * 4) };
  for (let pixel = 0; pixel < width * height; pixel++) color.data.set([0.25 + pixel / 64, 0.75, 2, 1], pixel * 4);
  const tensors = [];
  const native = fakeNativeExecutor({
    async executeCPU(tensor, tensorWidth, tensorHeight) {
      tensors.push(tensor.slice());
      return tensor.slice(0, tensorWidth * tensorHeight * 3);
    }
  });
  const unet = createDenoiser({ weights: 'rt_hdr.tza', native, options: { hdr: true } });
  const rgb = Float32Array.from({ length: width * height * 3 }, (_, index) => color.data[Math.floor(index / 3) * 4 + index % 3]);
  for (const inputScale of [undefined, 2]) {
    const { output } = await unet.denoise({ color }, { inputScale, priority: 'throughput' });
    const scale = inputScale ?? avgLogLum({ data: color.data, channels: 4 });
    assert.deepEqual(tensors.pop(), hdrTransferFuncCPU({ data: rgb, channels: 3, inputScale: scale }));
    // The output divides the scale back out.
    for (let i = 0; i < color.data.length; i++) {
      if (i % 4 !== 3) assert.ok(Math.abs(output.data[i] - color.data[i]) < 1e-5, `pixel value ${i}`);
    }
  }
});

test('profiles every tile and sums matching network nodes for the complete image', async () => {
  let captured = 0;
  const unet = createDenoiser({
    device: fakeDevice({ features: ['timestamp-query'] }),
    executeTile: async () => {},
    native: fakeNativeExecutor({
      profileNextExecution() { captured++; return true; },
      getLastExecutionProfile: async () => ({ totalMs: captured + 0.5,
        layers: [{ id: 'input-pack', durationMs: 0.5 }, { id: 'conv', durationMs: captured }] })
    }),
    options: smallTileOptions(),
    tileSize: 16
  });
  assert.equal(unet.profileNextExecution(), true);
  assert.equal((await run(unet)).type, 'done');
  assert.equal(captured, 2);
  assert.deepEqual(await unet.getLastExecutionProfile(), {
    totalMs: 4, layers: [{ id: 'input-pack', durationMs: 1 }, { id: 'conv', durationMs: 3 }]
  });
  await run(unet);
  assert.equal(captured, 2);
});

test('reports first and later asynchronous tile failures exactly once', async () => {
  const firstFailure = new Error('first tile failed');
  const first = await run(createUNet(async () => { throw firstFailure; }));
  assert.equal(first.type, 'error');
  assert.equal(first.reason, firstFailure);

  let calls = 0;
  const laterFailure = new Error('later tile failed');
  const later = await run(createUNet(async () => {
    calls++;
    if (calls === 2) throw laterFailure;
  }));
  assert.equal(later.type, 'error');
  assert.equal(later.reason, laterFailure);
  assert.equal(calls, 2);
});

test('uses event-loop scheduling by default even when RAF never delivers', async () => {
  const originalRAF = globalThis.requestAnimationFrame;
  let rafCalls = 0;
  globalThis.requestAnimationFrame = () => {
    rafCalls++;
    return 1;
  };
  try {
    const result = await run(createUNet(async () => {}));
    assert.equal(result.type, 'done');
    assert.equal(rafCalls, 0);
  } finally {
    if (originalRAF === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = originalRAF;
  }
});

async function withRAF(requestAnimationFrame, body) {
  const originalRAF = globalThis.requestAnimationFrame;
  const originalCancelRAF = globalThis.cancelAnimationFrame;
  const cancelled = [];
  globalThis.requestAnimationFrame = requestAnimationFrame;
  globalThis.cancelAnimationFrame = (id) => cancelled.push(id);
  try {
    return await body(cancelled);
  } finally {
    if (originalRAF === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = originalRAF;
    if (originalCancelRAF === undefined) delete globalThis.cancelAnimationFrame;
    else globalThis.cancelAnimationFrame = originalCancelRAF;
  }
}

test('animation-frame scheduling advances tiles on display frames', async () => {
  let rafCalls = 0;
  await withRAF((callback) => {
    rafCalls++;
    queueMicrotask(callback);
    return rafCalls;
  }, async () => {
    const result = await run(createUNet(async () => {}), {
      scheduling: 'animation-frame'
    });
    assert.equal(result.type, 'done');
    assert.equal(rafCalls, 1);
  });
});

test('animation-frame scheduling completes when RAF never delivers', async () => {
  let rafCalls = 0;
  await withRAF(() => ++rafCalls, async (cancelled) => {
    const result = await run(createUNet(async () => {}), {
      scheduling: 'animation-frame'
    });
    assert.equal(result.type, 'done');
    assert.equal(rafCalls, 1);
    assert.deepEqual(cancelled, [1]);
  });
});

test('throughput and its deprecated aliases execute an unaligned image as a single tile', async () => {
  for (const options of [{ wholeImage: true }, { tiling: 'none' }, { tiling: 'none', wholeImage: true }]) {
    const tiles = [];
    const unet = createUNet(async (_input, _tileData, _output, tile) => {
      tiles.push(tile);
    });
    const result = await run(unet, { color: new ImageData(40, 24), ...options });
    assert.equal(result.type, 'done');
    assert.equal(tiles.length, 1);
    assert.deepEqual(tiles[0].output, { x: 0, y: 0, width: 40, height: 24 });
    assert.equal(lastExecution(unet).route, 'whole');
  }
});

test('tileExecute keeps the positional progress callback', async () => {
  const calls = [];
  const result = await run(createUNet(async () => {}), {
    progress(output, tileData, tile, index, count) {
      assert.ok(output instanceof ImageData);
      assert.equal(tileData.width, tile.width);
      calls.push([tile.x, tile.y, tile.width, tile.height, index, count]);
    }
  });
  assert.equal(result.type, 'done');
  assert.deepEqual(calls, [[0, 0, 16, 16, 0, 2], [16, 0, 16, 16, 1, 2]]);
});

/**
 * An HDR Small denoiser on automatic routing (432 px adaptive tiles, 96 px
 * overlap) whose first 1280x720 planner already has warm tile timings.
 */
function createWarmedGPUTileExecution(
  executeTile, native, { warm = true, device = fakeDevice(), options = {}, tileSize } = {}
) {
  const width = 1280;
  const height = 720;
  const fallback = planTileGrid(width, height, 432, 96);
  let planner;
  if (warm) {
    planner = new DefaultGPUTilePlanner(width, height);
    const times = fallback.tiles.map(({ input }) => input.width * input.height * 0.0000115);
    planner.observe(fallback, times);
    planner.observe(fallback, times);
  }
  const unet = createDenoiser({
    device,
    executeTile,
    native,
    createTilePlanner(plannerWidth, plannerHeight) {
      const warmed = planner;
      planner = undefined;
      return warmed && plannerWidth === width && plannerHeight === height
        ? warmed : new DefaultGPUTilePlanner(plannerWidth, plannerHeight);
    },
    options: { hdr: true, modelSpec: OIDN_UNET_SMALL_SPEC, ...options },
    tileSize
  });
  const color = { data: Object.assign(new GPUBuffer(), { size: width * height * 16 }), width, height };
  return { unet, color, fallback };
}

function createLayeredCandidate(settings = {}) {
  const { jobs = [{ kind: 'output' }] } = settings;
  const layeredOutput = new GPUBuffer();
  const attempts = [];
  const executor = fakeNativeExecutor({
    tileWorkspaceVersion: 1,
    subgroupsAvailable: true,
    weightBuffers: [],
    fits: true,
    disposed: 0,
    currentLayered(width, height) {
      if (this.active?.width === width && this.active.height === height) return this.active;
    },
    async retireLayered() { this.active = undefined; },
    admits: true,
    allocations: 0,
    allocate(width, height) {
      this.allocations++;
      return {
        width, height,
        output: layeredOutput,
        plan: {
          jobs: jobs.map((job) => ({ column: 0, ...job })),
          columns: [{ inputX: 0, outputX: 0, outputWidth: width }],
          overlap: 0,
          inputPixelCount: width * height
        },
        nextBatch: () => ({ end: jobs.length }),
        submit: (_inputs, _first, _end, _copyInput, alpha) => {
          this.alphaRuns.push(alpha);
          this.onSubmit?.();
        },
        observeBatch: () => this.observedBatches++,
        setInputScale: (scale) => this.inputScales.push(scale),
        dispose: () => this.disposed++
      };
    },
    observedBatches: 0,
    alphaRuns: [],
    inputScales: [],
    async activateLayered({ workspace, bands }) {
      if (!this.admits) {
        workspace?.dispose();
        return undefined;
      }
      // Compiled bands without a workspace allocate at activation.
      workspace ??= this.allocate(bands[0].width, bands[0].height);
      // Like the executor, activation releases the previous workspace.
      if (this.active && this.active !== workspace) this.active.dispose();
      this.active = workspace;
      return workspace;
    },
    tileFootprint: () => undefined,
    prepareLargerTileShapes() {},
    prewarm() {},
    profileNextExecution() {},
    async getLastExecutionProfile() { return { layers: [] }; },
    prepareLayered(width, height) {
      attempts.push([width, height]);
      if (!this.fits) return undefined;
      const prepared = () => ({ workspace: this.allocate(width, height), bands: [{ width, height }] });
      return this.compilation ? this.compilation.promise.then(prepared) : prepared();
    }
  });
  const { unet, color, fallback } = createWarmedGPUTileExecution(async () => new GPUBuffer(), executor, settings);
  const frame = async (overrides = {}) => {
    const result = await run(unet, { color, ...overrides });
    assert.equal(result.type, 'done');
    return result.output.data === layeredOutput;
  };
  return { unet, color, fallback, executor, attempts, frame };
}

test('uses row strips from the first frame of a multi-tile size', async () => {
  const { color, attempts, frame } = createLayeredCandidate({ warm: false });
  assert.equal(await frame(), true);
  assert.equal(await frame(), true);
  assert.deepEqual(attempts, [[color.width, color.height]]);
  // The deprecated overlap has no effect. Another size takes the strip
  // workspace; returning prepares the original size again.
  assert.equal(await frame({ tileOverlap: 16 }), true);
  assert.equal(await frame({ color: { ...color, width: 320 } }), true);
  assert.equal(await frame(), true);
  assert.deepEqual(attempts, [[color.width, color.height], [320, color.height], [color.width, color.height]]);
});

test('throughput runs one tile when it fits and falls back to strips otherwise', async () => {
  const { unet, color, executor, frame } = createLayeredCandidate();
  const footprint = { bytes: 1, largestStorageBuffer: 1, maxWorkgroups: 1 };
  executor.tileFootprint = () => footprint;
  assert.equal(await frame({ wholeImage: true }), false);
  assert.equal(lastExecution(unet).parts, 1);
  assert.equal(lastExecution(unet).route, 'whole');
  assert.equal((await unet.denoise({ color }, { priority: 'throughput' })).stats.route, 'whole');
  footprint.largestStorageBuffer = DEVICE_LIMITS.maxStorageBufferBindingSize + 1;
  assert.equal(await frame({ wholeImage: true }), true);
  assert.equal(lastExecution(unet).route, 'strips');
  footprint.largestStorageBuffer = 1;
  footprint.maxWorkgroups = DEVICE_LIMITS.maxComputeWorkgroupsPerDimension + 1;
  assert.equal(await frame({ wholeImage: true, color: { ...color, width: 640 } }), true);
});

test('strips pass the HDR input scale; GPU input defaults to 1', async () => {
  const { unet, color, executor } = createLayeredCandidate();
  assert.equal((await unet.denoise({ color })).stats.route, 'strips');
  assert.equal((await unet.denoise({ color }, { inputScale: 0.5 })).stats.route, 'strips');
  assert.deepEqual(executor.inputScales, [1, 0.5]);
});

test('alpha runs use row strips with the alpha conversion', async () => {
  const { executor, attempts, frame } = createLayeredCandidate();
  assert.equal(await frame({ denoiseAlpha: true }), true);
  assert.equal(await frame(), true);
  // RGB and alpha runs of one size share the strip workspace.
  assert.equal(attempts.length, 1);
  assert.deepEqual(executor.alphaRuns, [true, false]);
});

test('wholeImage false takes the automatic route', async () => {
  const { frame } = createLayeredCandidate();
  assert.equal(await frame({ wholeImage: false }), true);
});

test('retired tiling values keep the automatic route', async () => {
  for (const tiling of ['tiles', { tileSize: 256 }, 'auto']) {
    const { unet, frame } = createLayeredCandidate();
    assert.equal(await frame({ tiling }), true);
    assert.equal(lastExecution(unet).route, 'strips');
  }
});

test('a tiles route ignores a resident strip workspace', async () => {
  const { color, executor, attempts, frame } = createLayeredCandidate();
  // No strip layout fits, so the size takes the tiles route.
  executor.fits = false;
  assert.equal(await frame(), false);
  executor.fits = true;
  executor.active = { ...color, output: new GPUBuffer() };
  assert.ok(executor.currentLayered(color.width, color.height));
  assert.equal(await frame(), false);
  assert.equal(attempts.length, 1);
});

test('profiles a first frame on tiles and switches to strips on the next frame', async () => {
  const { unet, color, attempts, frame } = createLayeredCandidate({
    device: fakeDevice({ features: ['timestamp-query'] })
  });
  assert.equal(unet.profileNextExecution(), true);
  assert.equal(await frame(), false);
  assert.deepEqual(attempts, []);
  assert.equal(await frame(), true);
  assert.deepEqual(attempts, [[color.width, color.height]]);
});

test('keeps a size that fits one initial tile on rectangular tiling', async () => {
  const { color, attempts, frame } = createLayeredCandidate();
  const small = { ...color, width: 320, height: 240 };
  assert.equal(await frame({ color: small }), false);
  assert.equal(await frame({ color: small }), false);
  assert.deepEqual(attempts, []);
});

test('waits for strip compilation on the first frame', async () => {
  const { executor, frame } = createLayeredCandidate();
  executor.compilation = deferred();
  let settled = false;
  const pending = frame().then((strips) => { settled = true; return strips; });
  for (let i = 0; i < 5; i++) await Promise.resolve();
  assert.equal(settled, false);
  executor.compilation.resolve();
  assert.equal(await pending, true);
  assert.equal(executor.disposed, 0);
});

test('disposes a prepared strip workspace when its frame is cancelled during compilation', async () => {
  const { unet, color, executor, attempts, frame } = createLayeredCandidate();
  executor.compilation = deferred();
  const abort = unet.tileExecute({ color, done: () => assert.fail('cancelled frame completed'), error: assert.fail });
  for (let i = 0; i < 3; i++) await Promise.resolve();
  abort();
  executor.compilation.resolve();
  for (let i = 0; i < 5; i++) await Promise.resolve();
  assert.equal(executor.disposed, 1);
  executor.compilation = undefined;
  assert.equal(await frame(), true);
  assert.deepEqual(attempts, [[color.width, color.height], [color.width, color.height]]);
});

test('leaves a size on tiles when no strip layout fits', async () => {
  for (const stage of ['prepare', 'activate']) {
    const { color, executor, attempts, frame } = createLayeredCandidate();
    if (stage === 'prepare') executor.fits = false;
    else executor.admits = false;
    for (let i = 0; i < 4; i++) assert.equal(await frame(), false);
    assert.equal(attempts.length, 1);
    executor.fits = true;
    executor.admits = true;
    assert.equal(await frame({ color: { ...color, width: 320 } }), true);
    assert.equal(await frame(), false);
    assert.equal(attempts.length, 2);
  }
});

test('falls back before the first GPU tile is emitted when the larger workspace runs out of memory', async () => {
  let allocationFailed = false;
  const attempts = [];
  const scopes = [];
  const emitted = [];
  const evictions = [];
  const device = fakeDevice();
  const executor = Object.assign(Object.create(NativeUNetExecutor.prototype), {
    precision: 'fp16',
    kernelSetting: 'auto',
    _device: device,
    getResourceInfo: () => ({}),
    _executionCache: new Map(),
    _packedConvs: new Map(),
    _retiredExecutions: new Set(),
    tileFootprint(width, height) {
      return { bytes: width * height * 170, largestStorageBuffer: width * height * 64,
        maxWorkgroups: Math.ceil(width * height / 64) };
    },
    _destroyExecution: ({ key }) => evictions.push(key),
    prewarm(shapes) {
      attempts.push(shapes);
      for (const { width, height } of shapes) {
        const key = `${width}x${height}`;
        this._executionCache.set(key, { key });
      }
    }
  });
  const { unet, color, fallback } = createWarmedGPUTileExecution(async (_input, _tileData, _output, tile) => {
    assert.ok(allocationFailed);
    // Only the run's own submission scopes are open; preparation closed its scope.
    assert.deepEqual(scopes, ['out-of-memory', 'validation']);
    emitted.push(tile);
    return new GPUBuffer();
  }, executor, { device });
  device.pushErrorScope = (scope) => scopes.push(scope);
  device.popErrorScope = async () => {
    if (scopes.pop() === 'out-of-memory' && !allocationFailed) {
      allocationFailed = true;
      return { message: 'OOM' };
    }
    return null;
  };
  const result = await run(unet, { color });
  assert.equal(result.type, 'done');
  assert.deepEqual(attempts[0], [{ width: 1280, height: 720 }]);
  assert.deepEqual(evictions, ['1280x720']);
  assert.equal(attempts.length, 2);
  assert.ok(emitted.length > 1 && emitted.length < fallback.tiles.length);
  assert.equal(lastExecution(unet).parts, emitted.length);
});

test('final GPU progress can queue a consumer before denoising completes', async () => {
  const denoise = deferred();
  const consumer = deferred();
  let queueTail = denoise.promise;
  let complete = false;
  const unet = createUNet(async () => new GPUBuffer(), () => queueTail);
  const result = run(unet, {
    color: { data: new GPUBuffer(), width: 32, height: 16 },
    wholeImage: true,
    progress(output) {
      assert.ok(output.data instanceof GPUBuffer);
      assert.equal(complete, false);
      queueTail = consumer.promise;
      complete = true;
      denoise.resolve();
    }
  });
  assert.equal((await result).type, 'done');
  assert.equal(lastExecution(unet).parts, 1);
});

test('routes queue and callback failures through the error callback', async () => {
  const queueFailure = new Error('queue failed');
  const queue = await run(createUNet(
    async () => {},
    async () => { throw queueFailure; }
  ));
  assert.equal(queue.type, 'error');
  assert.equal(queue.reason, queueFailure);

  const progressFailure = new Error('progress failed');
  const progress = await run(createUNet(async () => {}), {
    progress: async () => { throw progressFailure; }
  });
  assert.equal(progress.type, 'error');
  assert.equal(progress.reason, progressFailure);

  const doneFailure = new Error('done failed');
  const done = await new Promise((resolve) => {
    createUNet(async () => {}).tileExecute({
      color: new ImageData(16, 16),
      done: async () => { throw doneFailure; },
      error: (reason) => resolve(reason)
    });
  });
  assert.equal(done, doneFailure);
});

test('cancel wins an in-flight tile race without done or error callbacks', async () => {
  const inFlight = deferred();
  let doneCalls = 0;
  let errorCalls = 0;
  const unet = createUNet(() => inFlight.promise);
  const abort = unet.tileExecute({
    color: new ImageData(16, 16),
    done: () => { doneCalls++; },
    error: () => { errorCalls++; }
  });
  abort();
  inFlight.resolve();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(doneCalls, 0);
  assert.equal(errorCalls, 0);
});

test('reports device loss once while a tile is in flight', async () => {
  const inFlight = deferred();
  const lost = deferred();
  const resultPromise = run(createUNet(
    () => inFlight.promise,
    async () => {},
    lost.promise
  ));
  lost.resolve({ message: 'adapter reset' });
  const result = await resultPromise;
  assert.equal(result.type, 'error');
  assert.match(String(result.reason), /adapter reset/);
  inFlight.resolve();
});

test('uses one device-loss observer and releases completed execution closures', async () => {
  const lost = deferred();
  let observerCount = 0;
  const observedLost = {
    then(onFulfilled, onRejected) {
      observerCount++;
      return lost.promise.then(onFulfilled, onRejected);
    }
  };
  let executeTile = async () => {};
  const unet = createUNet((...args) => executeTile(...args), async () => {}, observedLost);
  const active = () => unet.getRuntimeInfo().activeExecutionCount;

  for (let execution = 0; execution < 4; execution++) {
    assert.equal((await run(unet)).type, 'done');
    assert.equal(active(), 0);
  }
  assert.equal(observerCount, 1);

  const failure = new Error('later execution failed');
  executeTile = async () => { throw failure; };
  const failed = await run(unet);
  assert.equal(failed.type, 'error');
  assert.equal(failed.reason, failure);
  assert.equal(active(), 0);
  assert.equal(observerCount, 1);

  const inFlight = deferred();
  executeTile = () => inFlight.promise;
  const abort = unet.tileExecute({
    color: new ImageData(16, 16),
    done: () => assert.fail('cancelled execution completed'),
    error: () => assert.fail('cancelled execution failed')
  });
  assert.equal(active(), 1);
  abort();
  assert.equal(active(), 0);
  assert.equal(observerCount, 1);
  inFlight.resolve();
  lost.resolve({ message: 'loss after every execution settled' });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(active(), 0);
});

test('the internal tile edge seam runs fixed rectangular tiles without strips or adaptation', async () => {
  for (const [tileSize, aligned] of [[256, 256], [250, 240], [8, 16]]) {
    const { unet, color, attempts, frame } = createLayeredCandidate({ tileSize });
    assert.equal(unet.getRuntimeInfo().debug.tileController.enabled, false);
    assert.equal(await frame(), false);
    assert.equal(await frame(), false);
    const expected = planTileGrid(color.width, color.height, aligned, 96);
    assert.equal(lastExecution(unet).parts, expected.tiles.length);
    assert.equal(lastExecution(unet).route, 'tiles');
    assert.deepEqual(attempts, []);
    assert.equal(unet.getRuntimeInfo().debug.tileController.currentTileSize, aligned);
  }
  // A size that fits one fixed tile reports 'whole'.
  const { unet, frame, color } = createLayeredCandidate({ tileSize: 2048 });
  assert.equal(await frame({ color: { ...color, width: 640, height: 360 } }), false);
  assert.equal(lastExecution(unet).route, 'whole');
});

test('retired tiling and quality values never throw', async () => {
  const unet = createDenoiser({
    executeTile: async () => {},
    native: fakeNativeExecutor({ prewarm() {} }),
    options: smallTileOptions(),
    tileSize: 16
  });
  for (const tiling of ['whole', { tileSize: 0 }, { tileSize: -16 }, { tileSize: '256' }, {}, null]) {
    assert.equal((await run(unet, { tiling, quality: 'ultra' })).type, 'done');
    assert.equal((await unet.denoise({ color: new ImageData(32, 16) }, { tiling, quality: 'ultra' })).stats.parts, 2);
    await unet.prepareForImage(32, 16, { tiling, quality: 'ultra' });
  }
});

test('the deprecated maxTileSize, dynamicTile and tileOverlap have no effect', async () => {
  const legacy = { maxTileSize: 128, dynamicTile: false };
  const { frame } = createLayeredCandidate({ options: legacy });
  assert.equal(await frame(), true);
  assert.equal(await frame({ wholeImage: false, tileOverlap: 32 }), true);
  // When no strip layout fits, the fallback matches the default tiles.
  const parts = async (options, overrides) => {
    const candidate = createLayeredCandidate({ options });
    candidate.executor.fits = false;
    assert.equal(await candidate.frame(overrides), false);
    return lastExecution(candidate.unet);
  };
  const expected = await parts({});
  for (const [options, overrides] of [[legacy, {}], [{}, { tileOverlap: 32 }], [{ dynamicTile: { minTileSize: 64 } }, {}]]) {
    const info = await parts(options, overrides);
    assert.deepEqual([info.parts, info.tileOverlap], [expected.parts, expected.tileOverlap]);
  }
  assert.equal(expected.tileOverlap, 96);
});

test('an abort from the first strip progress callback stops the run', async () => {
  const jobs = [{ kind: 'output', rows: { start: 0, end: 360 } }, { kind: 'output', rows: { start: 360, end: 720 } }];
  const { unet, color, frame } = createLayeredCandidate({ jobs });
  assert.equal(await frame(), true);
  // With the strip workspace resident, the first progress call runs inside denoise().
  const controller = new AbortController();
  let calls = 0;
  await assert.rejects(unet.denoise({ color }, {
    signal: controller.signal,
    progress: () => { calls++; controller.abort(); }
  }), { name: 'AbortError' });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(calls, 1);
  assert.equal(unet.getRuntimeInfo().activeExecutionCount, 0);
});

test('preparing another size keeps the resident strip workspace until a run of that size', async () => {
  const { unet, color, executor, attempts, frame } = createLayeredCandidate();
  assert.equal(await frame(), true);
  const resident = executor.active;
  const width = color.width + 16;
  const next = { data: Object.assign(new GPUBuffer(), { size: width * color.height * 16 }), width, height: color.height };
  await unet.prepareForImage(width, color.height);
  // The returned output and a run of the resident size keep their workspace.
  assert.equal(executor.active, resident);
  assert.equal(executor.disposed, 0);
  assert.equal(await frame(), true);
  assert.equal(executor.active, resident);
  assert.equal(executor.disposed, 0);
  // A throughput preparation prewarms one tile and leaves the strips alone.
  await unet.prepareForImage(color.width, color.height, { priority: 'throughput' });
  assert.equal(executor.active, resident);
  // The next run of the prepared size takes over the staged workspace.
  assert.equal(await frame({ color: next }), true);
  assert.deepEqual(attempts, [[color.width, color.height], [width, color.height]]);
  assert.notEqual(executor.active, resident);
  assert.equal(executor.disposed, 1);
});

test('concurrent preparation of two sizes allocates their strips one at a time', async () => {
  const { unet, color, executor, frame } = createLayeredCandidate();
  assert.equal(await frame(), true);
  const prepare = executor.prepareLayered;
  let inFlight = 0;
  let peak = 0;
  executor.compilation = deferred();
  executor.prepareLayered = function (...args) {
    inFlight++;
    peak = Math.max(peak, inFlight);
    return Promise.resolve(prepare.apply(this, args)).finally(() => inFlight--);
  };
  const first = unet.prepareForImage(color.width + 16, color.height);
  const second = unet.prepareForImage(color.width + 32, color.height);
  await new Promise((resolve) => setTimeout(resolve, 0));
  executor.compilation.resolve();
  await Promise.all([first, second]);
  assert.equal(peak, 1);
  // Only the latest preparation stays staged; the first was released.
  assert.equal(executor.disposed, 1);
});

test('a run that takes rectangular tiles releases staged strip buffers and keeps their bands', async () => {
  const { unet, color, executor, attempts, frame } = createLayeredCandidate();
  await unet.prepareForImage(color.width, color.height);
  assert.equal(executor.allocations, 1);
  // A texture input of the prepared size takes rectangular tiles.
  const texture = { data: new GPUTexture(), width: color.width, height: color.height };
  assert.equal(await frame({ color: texture }), false);
  assert.equal(executor.disposed, 1);
  // The next buffer input of that size allocates the staged bands without recompiling.
  assert.equal(await frame(), true);
  assert.equal(executor.allocations, 2);
  assert.deepEqual(attempts, [[color.width, color.height]]);
});

test('preparing the next size during a strip run stages its strips', async () => {
  const { unet, color, executor, attempts, frame } = createLayeredCandidate({
    jobs: [{ kind: 'output', rows: { start: 0, end: 16 } }]
  });
  let prewarms = 0;
  executor.prewarm = () => prewarms++;
  const width = color.width + 16;
  let resident;
  const progress = async () => {
    resident = executor.active;
    await unet.prepareForImage(width, color.height);
  };
  assert.equal(await frame({ progress }), true);
  assert.equal(prewarms, 0);
  assert.deepEqual(attempts, [[color.width, color.height], [width, color.height]]);
  // The run in progress kept its workspace; the next size takes the staged one.
  assert.equal(executor.active, resident);
  const next = { data: Object.assign(new GPUBuffer(), { size: width * color.height * 16 }), width, height: color.height };
  assert.equal(await frame({ color: next }), true);
  assert.equal(executor.allocations, 2);
  assert.deepEqual(attempts, [[color.width, color.height], [width, color.height]]);
});

test('failed runs leave the adaptive tile size and the last execution unchanged', async () => {
  const device = scopedErrorDevice();
  const validation = { message: 'Buffer usage lacks STORAGE' };
  let fail = false;
  const unet = createDenoiser({
    device,
    executeTile: async () => { if (fail) device.raise(validation); },
    options: { targetSubmitMs: 1000 }
  });
  const tileSize = () => unet.getRuntimeInfo().dynamicTile.currentTileSize;
  await unet.denoise({ color: new ImageData(1280, 720) });
  const stats = lastExecution(unet);
  const size = tileSize();
  fail = true;
  for (let i = 0; i < 4; i++) {
    await assert.rejects(unet.denoise({ color: new ImageData(640, 360) }),
      (reason) => reason === validation);
  }
  assert.equal(tileSize(), size);
  assert.equal(lastExecution(unet), stats);
});

test('a failed strip batch rejects the run without training strip pacing', async () => {
  const device = scopedErrorDevice();
  const { unet, color, executor, frame } = createLayeredCandidate({ device });
  assert.equal(await frame(), true);
  const stats = lastExecution(unet);
  const observed = executor.observedBatches;
  executor.onSubmit = () => device.raise({ message: 'strip submission failed' });
  const result = await run(unet, { color });
  assert.equal(result.type, 'error');
  assert.equal(executor.observedBatches, observed);
  assert.equal(lastExecution(unet), stats);
});

test('a rectangular run releases strip buffers that are still being staged before it allocates', async () => {
  const { unet, color, executor, frame } = createLayeredCandidate();
  executor.compilation = deferred();
  const preparing = unet.prepareForImage(color.width, color.height);
  // A texture frame of the prepared size starts while its strips are still staging.
  const texture = { data: new GPUTexture(), width: color.width, height: color.height };
  const textureFrame = frame({ color: texture });
  await new Promise((resolve) => setTimeout(resolve, 0));
  executor.compilation.resolve();
  assert.equal(await textureFrame, false);
  await preparing;
  assert.equal(executor.allocations, 1);
  assert.equal(executor.disposed, 1, 'the staged workspace is released, not kept beside the tiles');
});
