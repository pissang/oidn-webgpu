// Builds Denoisers on substitute executors so tests drive the public API.
import { readFileSync } from 'node:fs';

import { createDenoiserWithBackend } from '../lib/UNet.js';
import { setDeprecationSink } from '../lib/deprecation.js';
import { OIDN_UNET_LARGE_SPEC, OIDN_UNET_SMALL_SPEC } from '../lib/modelSpec.js';
import { parseTZA } from '../lib/tza.js';

globalThis.GPUBuffer ??= class GPUBuffer {};
globalThis.GPUTexture ??= class GPUTexture {};
globalThis.ImageData ??= class ImageData {
  constructor(width, height) {
    this.width = width;
    this.height = height;
    this.data = new Uint8ClampedArray(width * height * 4);
  }
};

export { OIDN_UNET_LARGE_SPEC, OIDN_UNET_SMALL_SPEC };

const tensors = new Map();
/** Parsed TZA weights from weights/. */
export function weightTensors(name) {
  if (!tensors.has(name)) {
    const bytes = readFileSync(new URL(`../weights/${name}`, import.meta.url));
    tensors.set(name, parseTZA(Uint8Array.from(bytes).buffer));
  }
  return tensors.get(name);
}

export function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

export const DEVICE_LIMITS = Object.freeze({
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxComputeWorkgroupsPerDimension: 65_535
});

/** A device with the queue and limits the tile scheduler reads. */
export function fakeDevice({ queueDone = async () => {}, lost, features, limits = DEVICE_LIMITS } = {}) {
  return {
    queue: { onSubmittedWorkDone: queueDone },
    limits: { ...limits },
    pushErrorScope() {},
    popErrorScope: async () => null,
    ...(features ? { features: new Set(features) } : {}),
    ...(lost ? { lost } : {})
  };
}

/**
 * A device whose error scopes capture what `raise` reports, like WebGPU:
 * the innermost scope of the error's filter captures it; otherwise it is
 * uncaptured.
 */
export function scopedErrorDevice(options) {
  const device = fakeDevice(options);
  const scopes = [];
  device.uncaptured = [];
  device.pushErrorScope = (filter) => scopes.push({ filter, error: null });
  device.popErrorScope = async () => scopes.pop().error;
  device.raise = (error, filter = 'validation') => {
    const scope = scopes.findLast((candidate) => candidate.filter === filter);
    if (!scope) device.uncaptured.push(error);
    else scope.error ??= error;
  };
  device.openScopes = () => scopes.length;
  return device;
}

/** The native executor fields getRuntimeInfo and automatic routing read. */
export function fakeNativeExecutor(fields = {}) {
  return {
    precision: 'fp16',
    kernelSetting: 'auto',
    getResourceInfo: () => ({}),
    // A whole image fits; tests that route by footprint replace this.
    tileFootprint: () => ({ bytes: 0, largestStorageBuffer: 0, maxWorkgroups: 0 }),
    ...fields
  };
}

/**
 * A Denoiser on the plain 3-channel weights. `executeTile` replaces per-tile
 * conversion and execution; `native` and `createTilePlanner` replace the
 * WGSL executor and the adaptive GPU tile planner. `tileSize` forces fixed
 * rectangular tiles through the internal seam.
 */
export function createDenoiser({
  device = fakeDevice(),
  weights = 'rt_ldr.tza',
  executeTile,
  native = fakeNativeExecutor(),
  createTilePlanner,
  options = {},
  tileSize
} = {}) {
  return createDenoiserWithBackend(
    () => ({ native, executeTile, createTilePlanner }),
    weightTensors(weights),
    device,
    options,
    tileSize === undefined ? {} : { tileSize }
  );
}

/** Model options of the 16 px fixed-tile denoiser most scheduling tests use; pass `tileSize: 16` too. */
export function smallTileOptions(receptiveField = 0) {
  return { modelSpec: { ...OIDN_UNET_SMALL_SPEC, receptiveField } };
}

/** Captures deprecation warnings until `restore` is called. */
export function captureDeprecations() {
  const warnings = [];
  setDeprecationSink((message) => warnings.push(message));
  return { warnings, restore: () => setDeprecationSink(() => {}) };
}

// Tests exercise deprecated forms on purpose; keep the console quiet.
setDeprecationSink(() => {});

/** Runs the deprecated callback API and reports how it settled. */
export function run(denoiser, overrides = {}) {
  return new Promise((resolve) => {
    const abort = denoiser.tileExecute({
      color: new ImageData(32, 16),
      done: (output) => resolve({ type: 'done', output }),
      error: (reason) => resolve({ type: 'error', reason }),
      ...overrides
    });
    if (overrides.captureAbort) overrides.captureAbort(abort);
  });
}

export function lastExecution(denoiser) {
  return denoiser.getRuntimeInfo().lastExecution;
}
