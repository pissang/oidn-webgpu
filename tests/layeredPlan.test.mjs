import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { planModelExecution } from '../lib/graphOptimizer.js';
import { planLayeredImage, splitLayeredDispatches } from '../lib/layeredPlan.js';
import { planColumnWindows, tileOverlap } from '../lib/tileScheduler.js';
import { LayeredPacing } from '../lib/layeredPacing.js';
import { validateUNetModel } from '../lib/modelSpec.js';
import { NativeUNetExecutor } from '../lib/nativeUNet.js';
import { parseTZA } from '../lib/tza.js';

const mib = 1024 ** 2;

function model(large = false, weights = large ? 'rt_hdr_calb_cnrm_large' : 'rt_hdr_alb_nrm_small') {
  const path = new URL(`../weights/${weights}.tza`, import.meta.url);
  return validateUNetModel(parseTZA(Uint8Array.from(readFileSync(path)).buffer));
}

test('activates compiled bands after retiring P1 and retries a narrower band on allocation failure', async () => {
  const order = [];
  const workspace = { dispose: () => assert.fail('the active workspace was disposed') };
  const executor = Object.assign(Object.create(NativeUNetExecutor.prototype), {
    _device: { queue: { async onSubmittedWorkDone() { order.push('fence'); } } },
    _executionCache: new Map(),
    async _allocateLayered({ band }) {
      order.push(band);
      return band === 128 ? workspace : undefined;
    }
  });
  const result = await executor.activateLayered({ bands: [{band: 256}, {band: 128}] },
    () => true, () => order.push('release P1'));
  assert.deepEqual(order, ['fence', 'release P1', 256, 128]);
  assert.equal(result, workspace);
});

test('disposes a staged workspace when the frame is cancelled during activation', async () => {
  const executor = Object.assign(Object.create(NativeUNetExecutor.prototype), {
    _device: { queue: { async onSubmittedWorkDone() {} } }
  });
  let releases = 0;
  const ready = { workspace: { dispose() { releases++; } } };
  assert.equal(await executor.activateLayered(ready, () => false,
    () => assert.fail('cancellation released P1')), undefined);
  assert.equal(releases, 1);
});

function imagePlan(width, height, large = false) {
  return planModelExecution(model(large), Math.ceil(width / 16) * 16, Math.ceil(height / 16) * 16,
    { fuseConvPool: !large });
}

function stripExecutor(bufferMiB, bindingMiB, nodePipelineSpec, weights = 'rt_hdr_calb_cnrm_large') {
  const large = weights.endsWith('_large');
  return Object.assign(Object.create(NativeUNetExecutor.prototype), {
    _model: model(large, weights),
    _packedConvs: new Map([['test', { weights: { size: 8 * mib }, bias: { size: 16 } }]]),
    _device: { limits: {
      maxBufferSize: bufferMiB * mib,
      maxStorageBufferBindingSize: bindingMiB * mib,
      minStorageBufferOffsetAlignment: 256,
      minUniformBufferOffsetAlignment: 256
    } },
    _convPoolOptions: () => ({ fuseConvPool: !large }),
    _nodePipelineSpec: nodePipelineSpec
  });
}

// Even four column windows exceed these limits.
for (const [reason, width, height, bufferMiB, bindingMiB] of [
  ['the 448 MiB library budget', 5120, 2880, 4096, 4096],
  ['the device buffer size', 2560, 1440, 64, 64],
  ['the device storage binding size', 2560, 1440, 1024, 50]
]) {
  test(`leaves execution to the tile path when row strips exceed ${reason}`, async () => {
    const executor = stripExecutor(bufferMiB, bindingMiB,
      () => assert.fail('a layout beyond the limits reached GPU preparation'));
    const conversion = () => assert.fail('rejected strips queried the tile workspace');
    assert.equal(await executor.prepareLayered(width, height, true, 'pu', () => true, [], conversion), undefined);
    assert.equal(executor.prepareLayered(width, height, true, 'pu', () => true, [], conversion), undefined);
  });
}

test('splits strips into column windows when one window exceeds the device limits', async () => {
  // One 2560 px window needs 338 MiB of saved features; two fit 256 MiB buffers.
  const reached = new Error('strip compilation reached');
  const executor = stripExecutor(256, 128, () => { throw reached; });
  await assert.rejects(executor.prepareLayered(2560, 1440, true, 'pu', () => true, [], () => 0), reached);
});

test('a wider window at one column count does not end the column search', async () => {
  // Standard windows for 512 px are 512, 352, 384 and 320 px wide over 1–4 columns.
  assert.deepEqual([1, 2, 3, 4].map((count) => planColumnWindows(512, count, tileOverlap(174)).inputWidth),
    [512, 352, 384, 320]);
  const reached = new Error('strip compilation reached');
  const executor = stripExecutor(4096, 4096, () => { throw reached; }, 'rt_hdr_alb_nrm');
  await assert.rejects(executor.prepareLayered(512, 16384, true, 'pu', () => true, [], () => 0), reached);
});

test('column windows share one aligned width and carry seam context', () => {
  const overlap = tileOverlap(174);
  assert.deepEqual(planColumnWindows(1000, 1, overlap),
    { inputWidth: 1008, overlap: 0, windows: [{ inputX: 0, outputX: 0, outputWidth: 1000 }] });
  for (const [width, count] of [[3840, 2], [3840, 3], [2701, 4]]) {
    const { inputWidth, windows } = planColumnWindows(width, count, overlap);
    const padded = Math.ceil(width / 16) * 16;
    assert.equal(inputWidth % 16, 0);
    assert.equal(windows.reduce((sum, { outputWidth }) => sum + outputWidth, 0), width);
    for (const [index, { inputX, outputX, outputWidth }] of windows.entries()) {
      assert.equal(inputX % 16, 0);
      assert.ok(inputX >= 0 && inputX + inputWidth <= padded);
      if (index > 0) assert.equal(outputX, windows[index - 1].outputX + windows[index - 1].outputWidth);
      // Seams keep the overlap; image edges need none.
      assert.ok(inputX === 0 || inputX <= outputX - overlap);
      assert.ok(inputX + inputWidth === padded || inputX + inputWidth >= outputX + outputWidth + overlap);
    }
  }
});

test('columns replay the window jobs in order within one arena', () => {
  const width = 3840, height = 2160;
  const columns = planColumnWindows(width, 2, tileOverlap(174));
  const window = planModelExecution(model(), columns.inputWidth, height, { fuseConvPool: true });
  const single = planLayeredImage(window, width, height, 64, 256);
  const split = planLayeredImage(window, width, height, 64, 256, columns.windows, columns.overlap);
  assert.equal(split.arenaBytes, single.arenaBytes);
  assert.ok(split.arenaBytes < planLayeredImage(imagePlan(width, height), width, height, 64, 256).arenaBytes * 0.6);
  assert.equal(split.jobs.length, single.jobs.length * 2);
  assert.deepEqual(split.jobs.map(({ column }) => column),
    [...single.jobs.map(() => 0), ...single.jobs.map(() => 1)]);
  assert.equal(split.overlap, columns.overlap);
});

test('Large keeps its half-resolution intermediates in range while splitting the lower graph', () => {
  const width = 1920, height = 1080;
  const plan = planLayeredImage(imagePlan(width, height, true), width, height, 128, 256);
  const split = splitLayeredDispatches(plan, true);
  assert.ok(plan.arenaBytes + plan.outputBytes < 256 * mib);
  for (const job of plan.jobs.filter(({ stage, node }) => stage === 2 && node)) {
    const parts = split.jobs.filter(({ node }) => node === job.node);
    assert.ok(parts.length > 1);
    assert.equal(parts[0].rows.start, job.rows.start);
    assert.equal(parts.at(-1).rows.end, job.rows.end);
    assert.deepEqual(parts.map(({ rows }) => rows.start), [job.rows.start, ...parts.slice(0, -1).map(({ rows }) => rows.end)]);
  }
});

test('pacing learns each stage and keeps headroom before growing a batch', () => {
  const pacing = new LayeredPacing();
  const jobs = Array.from({ length: 12 }, (_, index) => ({ stage: Number(index >= 6), work: 2e9 }));
  const cold = pacing.next(jobs, 0, 16);
  assert.equal(cold.end, 6);
  for (let i = 0; i < 8; i++) pacing.observe(cold, 6);
  assert.equal(pacing.next(jobs, 0, 16).end, 9);
  assert.equal(pacing.next(jobs, 6, 16).end, 12);
});

test('covers padded and odd row windows without overlapping active arena bindings', () => {
  const width = 1281, height = 721, band = 127;
  const plan = planLayeredImage(imagePlan(width, height), width, height, band, 256);
  assert.equal(plan.image.inputShape.height, 736);
  assert.equal(plan.image.inputShape.width, 1296);
  const output = plan.jobs.filter(({ kind }) => kind === 'output');
  assert.ok(output.some(({ rows }) => rows.start % 2 === 1));
  assert.deepEqual(output.map(({ rows }) => rows.start), [0, ...output.slice(0,-1).map(({ rows }) => rows.end)]);
  assert.equal(output.at(-1).rows.end, height);
  for (const { inputs, output } of plan.jobs) {
    if (!output) continue;
    const target = plan.surfaces.get(output.surface);
    assert.equal(target.offset % 256, 0);
    assert.ok(target.offset + target.size <= plan.arenaBytes);
    for (const input of inputs) {
      const read = plan.surfaces.get(input.surface);
      assert.ok(read.offset + read.size <= target.offset || target.offset + target.size <= read.offset,
        `Read ${input.surface} aliases write ${output.surface}`);
    }
  }
  const produced = new Map();
  for (const { node, output, rows } of plan.jobs.filter((job) => job.output?.ring)) {
    const id = node.node.id;
    assert.equal(rows.start, produced.get(id) ?? 0, `Duplicate or skipped rows in ${id}`);
    assert.ok(rows.end - rows.start <= output.ring);
    produced.set(id, rows.end);
  }
  assert.ok(produced.size > 0);
  for (const [id, end] of produced) assert.equal(end, plan.image.valueShapes.get(id).height);

  const split = splitLayeredDispatches(plan, true);
  for (const job of plan.jobs.filter(({ stage, node }) => stage === 2 && node)) {
    const parts = split.jobs.filter(({ node }) => node === job.node);
    assert.ok(parts.length > 1);
    assert.equal(parts[0].rows.start, job.rows.start);
    assert.equal(parts.at(-1).rows.end, job.rows.end);
    assert.deepEqual(parts.map(({ rows }) => rows.start), [job.rows.start, ...parts.slice(0,-1).map(({ rows }) => rows.end)]);
  }
});

// A device that tracks the bytes of live buffers.
function budgetDevice() {
  globalThis.GPUBufferUsage ??= {
    MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
    UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512
  };
  const device = {
    live: 0,
    peak: 0,
    features: new Set(['shader-f16', 'subgroups']),
    limits: {
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupSizeZ: 64,
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeWorkgroupsPerDimension: 65_535,
      maxStorageBufferBindingSize: 1024 * mib,
      maxBufferSize: 4096 * mib,
      minStorageBufferOffsetAlignment: 256,
      minUniformBufferOffsetAlignment: 256
    },
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer({ size, mappedAtCreation }) {
      device.live += size;
      device.peak = Math.max(device.peak, device.live);
      let destroyed = false;
      const data = new ArrayBuffer(mappedAtCreation ? size : 0);
      return {
        size,
        getMappedRange: () => data,
        unmap() {},
        destroy() {
          if (!destroyed) device.live -= size;
          destroyed = true;
        }
      };
    },
    createShaderModule: () => ({}),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
      copyBufferToBuffer() {},
      finish: () => ({})
    })
  };
  return device;
}

test('allocation failure of the long bands falls back to short bands', async () => {
  // One allocation may hold at most 122 MiB: every long-band arena of Standard
  // 1920x1080 exceeds it, and the 32-row arena fits.
  const device = budgetDevice();
  const createBuffer = device.createBuffer;
  let outOfMemory = false;
  device.createBuffer = (descriptor) => {
    if (descriptor.size > 122 * mib) outOfMemory = true;
    return createBuffer(descriptor);
  };
  device.popErrorScope = async () => {
    const error = outOfMemory ? { message: 'out of memory' } : null;
    outOfMemory = false;
    return error;
  };
  const executor = new NativeUNetExecutor(device, model(false, 'rt_hdr_alb_nrm'), { precision: 'fp16' });
  await executor.prepare();
  const prepared = await executor.prepareLayered(1920, 1080, true, 'pu', () => true, [], () => 0);
  assert.ok(prepared && !prepared.workspace);
  const bands = prepared.bands.map(({ plan }) => plan.band);
  assert.ok(bands.includes(32), `compiled bands ${bands}`);
  const workspace = await executor.activateLayered(prepared, () => true, () => {});
  assert.ok(workspace);
  assert.ok(workspace.plan.band < 64, `activated band ${workspace.plan.band}`);
  executor.dispose();
});

test('short bands keep the column count of the long bands that failed to allocate', async () => {
  // Standard 3280x1845 picks two columns for long bands, all above 188 MiB;
  // two columns of 32 rows fit, one column does not at any band.
  const device = budgetDevice();
  const createBuffer = device.createBuffer;
  let outOfMemory = false;
  device.createBuffer = (descriptor) => {
    if (descriptor.size > 188 * mib) outOfMemory = true;
    return createBuffer(descriptor);
  };
  device.popErrorScope = async () => {
    const error = outOfMemory ? { message: 'out of memory' } : null;
    outOfMemory = false;
    return error;
  };
  const executor = new NativeUNetExecutor(device, model(false, 'rt_hdr_alb_nrm'), { precision: 'fp16' });
  await executor.prepare();
  const prepared = await executor.prepareLayered(3280, 1845, true, 'pu', () => true, [], () => 0);
  assert.ok(prepared && !prepared.workspace);
  assert.deepEqual([...new Set(prepared.bands.map(({ plan }) => plan.columns.length))], [2]);
  const workspace = await executor.activateLayered(prepared, () => true, () => {});
  assert.ok(workspace);
  assert.equal(workspace.plan.columns.length, 2);
  assert.ok(workspace.plan.band < 64, `activated band ${workspace.plan.band}`);
  executor.dispose();
});

test('a strip profile that fails during setup releases what it created', async () => {
  const device = budgetDevice();
  device.createQuerySet = ({ count }) => ({ count, destroy() {} });
  const executor = new NativeUNetExecutor(device, model(true), { precision: 'fp16' });
  await executor.prepare();
  const workspace = await executor.activateLayered(
    await executor.prepareLayered(1920, 1080, true, 'pu', () => true, [], () => 0), () => true, () => {});
  const before = executor.getResourceInfo().byKind;
  const createBuffer = device.createBuffer;
  device.createBuffer = () => { throw new Error('resolve buffer failed'); };
  assert.throws(() => workspace.createProfile(), /resolve buffer failed/);
  device.createBuffer = createBuffer;
  const after = executor.getResourceInfo().byKind;
  assert.equal(after['gpu-query-set']?.live ?? 0, before['gpu-query-set']?.live ?? 0);
  assert.ok((after['gpu-query-set']?.created ?? 0) > 0, 'a query set was created before the failure');
  executor.dispose();
});

test('a strip workspace allocated ahead counts the resident workspace toward the budget', async () => {
  const device = budgetDevice();
  const executor = new NativeUNetExecutor(device, model(true), { precision: 'fp16' });
  await executor.prepare();
  const prepare = (height) => executor.prepareLayered(1920, height, true, 'pu', () => true, [], () => 0);
  const first = await prepare(1080);
  assert.ok(first?.workspace);
  assert.ok(await executor.activateLayered(first, () => true, () => {}));
  // Allocating 1920x1088 next to the resident 1920x1080 workspace would exceed 448 MiB.
  const next = await prepare(1088);
  assert.ok(next && !next.workspace && next.bands.length, 'allocation waits for activation');
  assert.ok(device.peak <= 448 * mib, `peak ${(device.peak / mib).toFixed(1)} MiB`);
  // Activation releases the resident workspace before it allocates.
  assert.ok(await executor.activateLayered(next, () => true, () => {}));
  assert.ok(device.peak <= 448 * mib, `peak ${(device.peak / mib).toFixed(1)} MiB`);
  executor.dispose();
});
