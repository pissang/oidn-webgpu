import test from 'node:test';
import assert from 'node:assert/strict';

import { NativeUNetExecutor, UNet } from '../dist/oidn.js';
import { avgLogLum, hdrTransferFuncCPU } from '../lib/hdrTransfer.js';
import { planTileGrid } from '../lib/tileScheduler.js';
import { DefaultGPUTilePlanner } from '../lib/defaultGPUTilePlanner.js';

if (typeof globalThis.GPUBuffer === 'undefined') {
  globalThis.GPUBuffer = class GPUBuffer {};
}
if (typeof globalThis.GPUTexture === 'undefined') {
  globalThis.GPUTexture = class GPUTexture {};
}
if (typeof globalThis.ImageData === 'undefined') {
  globalThis.ImageData = class ImageData {
    constructor(width, height) {
      this.width = width;
      this.height = height;
      this.data = new Uint8ClampedArray(width * height * 4);
    }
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

function createUNet(executeTile, queueDone = async () => {}, deviceLost) {
  const unet = Object.create(UNet.prototype);
  unet._aux = false;
  unet._hdr = false;
  unet._modelSpec = { receptiveField: 0 };
  unet._layeredRoutes = new Map();
  unet._dynamicTileController = { tileSize: 16, observe() {} };
  unet._device = {
    queue: { onSubmittedWorkDone: queueDone },
    limits: {
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 65_535
    },
    ...(deviceLost ? { lost: deviceLost } : {})
  };
  unet._processImageData = () => new Float32Array(32 * 16 * 3);
  unet._executeTile = executeTile;
  return unet;
}

function run(unet, overrides = {}) {
  return new Promise((resolve) => {
    const abort = unet.tileExecute({
      color: new ImageData(32, 16),
      done: (output) => resolve({ type: 'done', output }),
      error: (reason) => resolve({ type: 'error', reason }),
      ...overrides
    });
    if (overrides.captureAbort) overrides.captureAbort(abort);
  });
}

test('normalizes CPU auxiliary images by their own storage type', () => {
  const unet = Object.create(UNet.prototype);
  unet._aux = true;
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
        assert.deepEqual(unet._processImageData(color, image(albedo), image(normal), hdr), expected);
      }
    }
  }
});

test('validates sizes of floating-point CPU auxiliary images', () => {
  const unet = Object.create(UNet.prototype);
  unet._aux = true;
  const image = (width, height) => ({ data: new Float32Array(width * height * 4), width, height });
  assert.throws(() => unet._processImageData(image(2, 1), image(1, 2), image(1, 2), true), /Image size mismatch/);
  assert.throws(() => unet._processImageData(image(2, 1), image(2, 1), image(1, 2), true), /Image size mismatch/);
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
      const unet = createUNet();
      delete unet._executeTile;
      delete unet._processImageData;
      unet._hdr = true;
      unet._aux = true;
      unet._dynamicTileController.tileSize = 32;
      const { tiles } = planTileGrid(width, height, wholeImage ? 64 : 32, 16);
      let tileIndex = 0;
      unet._nativeExecutor = {
        tileFootprint: () => undefined,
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
      };
      const result = await run(unet, { color, albedo, normal, wholeImage, tileOverlap: 16 });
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

test('profiles every tile and sums matching network nodes for the complete image', async () => {
  let captured = 0;
  const unet = createUNet(async () => {});
  unet._device.features = new Set(['timestamp-query']);
  unet._nativeExecutor = {
    profileNextExecution() { captured++; return true; },
    getLastExecutionProfile: async () => ({ totalMs: captured + 0.5,
      layers: [{ id: 'input-pack', durationMs: 0.5 }, { id: 'conv', durationMs: captured }] })
  };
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

test('tiling none and its wholeImage alias execute an unaligned image as a single tile', async () => {
  for (const options of [{ tiling: 'none' }, { wholeImage: true }, { tiling: 'none', wholeImage: false }]) {
    const tiles = [];
    const unet = createUNet(async (_input, _tileData, _output, tile) => {
      tiles.push(tile);
    });
    unet._processImageData = () => new Float32Array(40 * 24 * 3);
    const result = await run(unet, { color: new ImageData(40, 24), ...options });
    assert.equal(result.type, 'done');
    assert.equal(tiles.length, 1);
    assert.deepEqual(tiles[0].output, { x: 0, y: 0, width: 40, height: 24 });
    assert.equal(unet._lastExecution.tiling, 'none');
  }
});

function createWarmedGPUTileExecution(executeTile) {
  const width = 1280;
  const height = 720;
  const fallback = planTileGrid(width, height, 432, 96);
  const planner = new DefaultGPUTilePlanner(width, height);
  const times = fallback.tiles.map(({ input }) => input.width * input.height * 0.0000115);
  planner.observe(fallback, times);
  planner.observe(fallback, times);
  const unet = createUNet(executeTile);
  unet._preferLargerGPUTiles = true;
  unet._defaultGPUTilePlanner = planner;
  unet._hdr = true;
  unet._modelSpec = { receptiveField: 174 };
  unet._dynamicTileController = { tileSize: 432, minTileSize: 256, targetTileTimeMs: 16 };
  unet._device.limits = {
    maxBufferSize: 256 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65_535
  };
  const color = { data: Object.assign(new GPUBuffer(), { size: width * height * 16 }), width, height };
  return { unet, color, fallback };
}

function createLayeredCandidate() {
  const { unet, color, fallback } = createWarmedGPUTileExecution(async () => new GPUBuffer());
  const layeredOutput = new GPUBuffer();
  const attempts = [];
  const executor = unet._nativeExecutor = {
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
    async activateLayered({workspace}) {
      if (!this.admits) {
        workspace.dispose();
        return undefined;
      }
      this.active = workspace;
      return workspace;
    },
    tileFootprint: () => undefined,
    prepareLargerTileShapes() {},
    profileNextExecution() {},
    async getLastExecutionProfile() { return { layers: [] }; },
    prepareLayered(width, height) {
      attempts.push([width, height]);
      const workspace = {
        width, height,
        output: layeredOutput,
        plan: { jobs: [{ kind: 'output' }], inputPixelCount: width * height },
        nextBatch: () => ({ end: 1 }),
        submit() {},
        observeBatch() {},
        dispose: () => this.disposed++
      };
      if (!this.fits) return undefined;
      return this.compilation ? this.compilation.promise.then(() => ({workspace})) : {workspace};
    }
  };
  const frame = async (overrides = {}) => {
    const result = await run(unet, { color, ...overrides });
    assert.equal(result.type, 'done');
    return result.output.data === layeredOutput;
  };
  return { unet, color, fallback, executor, attempts, frame };
}

test('uses row strips from the first frame of a multi-tile size', async () => {
  const { unet, color, attempts, frame } = createLayeredCandidate();
  unet._defaultGPUTilePlanner = undefined;
  assert.equal(await frame(), true);
  assert.equal(await frame(), true);
  assert.deepEqual(attempts, [[color.width, color.height]]);
  // An explicit overlap bypasses automatic routing. Another size takes the
  // strip workspace; returning prepares the original size again.
  assert.equal(await frame({ tileOverlap: 16 }), false);
  assert.equal(await frame({ color: { ...color, width: 320 } }), true);
  assert.equal(await frame(), true);
  assert.deepEqual(attempts, [[color.width, color.height], [320, color.height], [color.width, color.height]]);
});

test('tiling none runs one tile when it fits and falls back to strips otherwise', async () => {
  const { unet, color, executor, frame } = createLayeredCandidate();
  const footprint = { bytes: 1, largestStorageBuffer: 1, maxWorkgroups: 1 };
  executor.tileFootprint = () => footprint;
  assert.equal(await frame({ tiling: 'none' }), false);
  assert.equal(unet._lastExecution.tileCount, 1);
  assert.equal(unet._lastExecution.tiling, 'none');
  footprint.largestStorageBuffer = unet._device.limits.maxStorageBufferBindingSize + 1;
  assert.equal(await frame({ tiling: 'none' }), true);
  assert.equal(unet._lastExecution.tiling, 'strips');
  footprint.largestStorageBuffer = 1;
  footprint.maxWorkgroups = unet._device.limits.maxComputeWorkgroupsPerDimension + 1;
  assert.equal(await frame({ tiling: 'none', color: { ...color, width: 640 } }), true);
});

test('tiling tiles and wholeImage false keep rectangular tiles', async () => {
  for (const options of [{ tiling: 'tiles' }, { wholeImage: false }, { tiling: 'tiles', wholeImage: true }]) {
    const { unet, fallback, frame } = createLayeredCandidate();
    assert.equal(await frame(options), false);
    assert.equal(unet._lastExecution.tileCount, fallback.tiles.length);
    assert.equal(unet._lastExecution.tiling, 'tiles');
  }
});

test('a tiles route ignores a resident strip workspace', async () => {
  const { unet, color, frame } = createLayeredCandidate();
  assert.equal(await frame(), true);
  unet._layeredRoutes.set(`${color.width}x${color.height}`, 'tiles');
  assert.equal(await frame(), false);
});

test('profiles a first frame on tiles and switches to strips on the next frame', async () => {
  const { unet, color, attempts, frame } = createLayeredCandidate();
  unet._profileNextImage = true;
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
  const { unet, color, fallback } = createWarmedGPUTileExecution(async (_input, _tileData, _output, tile) => {
    assert.ok(allocationFailed);
    assert.deepEqual(scopes, []);
    emitted.push(tile);
    return new GPUBuffer();
  });
  const evictions = [];
  unet._nativeExecutor = Object.assign(Object.create(NativeUNetExecutor.prototype), {
    _device: unet._device,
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
  unet._device.pushErrorScope = (scope) => scopes.push(scope);
  unet._device.popErrorScope = async () => {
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
  assert.equal(unet._lastExecution.tileCount, emitted.length);
});

test('explicit wholeImage false bypasses the warmed default GPU tile plan', async () => {
  const emitted = [];
  const { unet, color, fallback } = createWarmedGPUTileExecution(async (_input, _tileData, _output, tile) => {
    emitted.push(tile);
    return new GPUBuffer();
  });
  unet._nativeExecutor = { tileFootprint: () => assert.fail('explicit tiling requested a footprint') };
  assert.equal((await run(unet, { color, wholeImage: false })).type, 'done');
  assert.deepEqual(emitted, fallback.tiles);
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
  assert.equal(unet._lastExecution.tileCount, 1);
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
  const unet = createUNet(async () => {}, async () => {}, observedLost);

  for (let execution = 0; execution < 4; execution++) {
    assert.equal((await run(unet)).type, 'done');
    assert.equal(unet._activeExecutionFailures.size, 0);
  }
  assert.equal(observerCount, 1);

  const failure = new Error('later execution failed');
  unet._executeTile = async () => { throw failure; };
  const failed = await run(unet);
  assert.equal(failed.type, 'error');
  assert.equal(failed.reason, failure);
  assert.equal(unet._activeExecutionFailures.size, 0);
  assert.equal(observerCount, 1);

  const inFlight = deferred();
  unet._executeTile = () => inFlight.promise;
  const abort = unet.tileExecute({
    color: new ImageData(16, 16),
    done: () => assert.fail('cancelled execution completed'),
    error: () => assert.fail('cancelled execution failed')
  });
  assert.equal(unet._activeExecutionFailures.size, 1);
  abort();
  assert.equal(unet._activeExecutionFailures.size, 0);
  assert.equal(observerCount, 1);
  inFlight.resolve();
  lost.resolve({ message: 'loss after every execution settled' });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(unet._activeExecutionFailures.size, 0);
});

test('tiling tileSize runs fixed rectangular tiles without strips or adaptation', async () => {
  const { unet, color, attempts, frame } = createLayeredCandidate();
  let observed = 0;
  unet._dynamicTileController = { tileSize: 432, minTileSize: 256, targetTileTimeMs: 16, enabled: true,
    observe() { observed++; } };
  for (const [tileSize, aligned] of [[256, 256], [250, 240], [8, 16]]) {
    assert.equal(await frame({ tiling: { tileSize } }), false);
    const expected = planTileGrid(color.width, color.height, aligned, 96);
    assert.equal(unet._lastExecution.tileCount, expected.tiles.length);
    assert.equal(unet._lastExecution.tiling, 'tiles');
  }
  assert.deepEqual(attempts, []);
  assert.equal(observed, 0);
  // A size that fits one fixed tile reports 'none'.
  assert.equal(await frame({ tiling: { tileSize: 2048 } }), false);
  assert.equal(unet._lastExecution.tiling, 'none');
  // The default tiling can be fixed too; a per-call value overrides it.
  unet._defaultTiling = { tileSize: 640 };
  unet._defaultTilingExplicit = true;
  assert.equal(await frame(), false);
  assert.equal(unet._lastExecution.tileCount, planTileGrid(color.width, color.height, 640, 96).tiles.length);
  assert.equal(await frame({ tiling: 'auto' }), true);
});

test('invalid tiling values throw from tileExecute and reject from denoise', async () => {
  const unet = createUNet(async () => {});
  for (const tiling of ['whole', { tileSize: 0 }, { tileSize: -16 }, { tileSize: 1.5 }, { tileSize: '256' }, {}, null]) {
    assert.throws(() => unet.tileExecute({ color: new ImageData(32, 16), tiling, done() {} }), /Unsupported tiling/);
    await assert.rejects(unet.denoise({ color: new ImageData(32, 16) }, { tiling }), /Unsupported tiling/);
  }
  await assert.rejects(unet.prepareForImage(32, 16, { tiling: { tileSize: 0 } }), /Unsupported tiling/);
});

test('explicit tiling overrides the deprecated maxTileSize and dynamicTile false', async () => {
  const { unet, color, frame } = createLayeredCandidate();
  // State of a denoiser created with maxTileSize or dynamicTile: false.
  unet._preferLargerGPUTiles = false;
  unet._autoRoutingKernels = true;
  unet._dynamicTileController = { tileSize: 128, minTileSize: 128, targetTileTimeMs: 16, enabled: false, observe() {} };
  unet._tilingTileController = { tileSize: 432, minTileSize: 256, targetTileTimeMs: 16, enabled: true, observe() {} };
  const legacyPlan = planTileGrid(color.width, color.height, 128, 96);
  const adaptivePlan = planTileGrid(color.width, color.height, 432, 96);
  // Without tiling, the deprecated options keep their behavior.
  assert.equal(await frame(), false);
  assert.equal(unet._lastExecution.tileCount, legacyPlan.tiles.length);
  assert.equal(await frame({ wholeImage: false }), false);
  assert.equal(unet._lastExecution.tileCount, legacyPlan.tiles.length);
  // Explicit 'tiles' uses adaptive 512 px tiles and 'auto' routes to strips.
  assert.equal(await frame({ tiling: 'tiles' }), false);
  assert.equal(unet._lastExecution.tileCount, adaptivePlan.tiles.length);
  assert.equal(await frame({ tiling: 'auto' }), true);
  // An explicit default counts as explicit too.
  unet._defaultTilingExplicit = true;
  unet._defaultTiling = 'auto';
  assert.equal(await frame(), true);
});
