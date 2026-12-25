import assert from 'node:assert/strict';
import { Denoiser, loadDenoiser, loadTemporalDenoiser, TemporalDenoiser } from '../lib/main.js';
import test from 'node:test';
import { HostTensor, parseTZA, TensorDesc } from '../lib/tza.js';
import {
  initialViewportHistory, normalizeFrameLayout, viewportFrameConstants, viewportRoles
} from '../lib/viewport/frame.js';
import { validateViewportModel, VIEWPORT_SPATIAL, VIEWPORT_TEMPORAL } from '../lib/viewport/model.js';
import { selectViewportMatrix } from '../lib/viewport/matrix.js';
import { packMatrixPanel } from '../lib/viewport/matrixWeights.js';
import { planViewportFrame, viewportWeights } from '../lib/viewport/plan.js';
import { recordViewportPacket } from '../lib/native/program.js';
import { recordViewportFrame } from '../lib/native/viewport.js';

function archive(entries, version = 3) {
  const bytes = new Uint8Array(4096);
  const view = new DataView(bytes.buffer);
  let at = 0;
  const u8 = v => { view.setUint8(at, v); at += 1; };
  const u16 = v => { view.setUint16(at, v, true); at += 2; };
  const u32 = v => { view.setUint32(at, v, true); at += 4; };
  const u64 = v => { view.setBigUint64(at, BigInt(v), true); at += 8; };
  const str = v => { bytes.set(new TextEncoder().encode(v), at); at += v.length; };
  u16(0x41d7);
  u8(version);
  u8(0);
  u64(32);
  at = 32;
  u32(entries.length);
  for (const { name, type = 'b', compression = 0, offset = 12, size = 1, dims = [1], layout = 'x' } of entries) {
    u16(name.length);
    str(name);
    u8(dims.length);
    dims.forEach(u32);
    str(layout);
    str(type);
    if (version === 3) u8(compression);
    u64(offset);
    if (version === 3) u64(size);
  }
  return bytes.slice(0, at).buffer;
}

test('TZA v3 preserves signed and unsigned bytes and rejects malformed table entries', () => {
  const signed = { name: 'signed' };
  assert.equal(parseTZA(archive([signed])).get('signed').desc.dataType, 'Int8');
  assert.equal(parseTZA(archive([{ name: 'unsigned', type: 'B' }])).get('unsigned').desc.dataType, 'UInt8');
  assert.equal(parseTZA(archive([{ name: 'float', type: 'f' }], 2)).get('float').desc.dataType, 'Float32');
  assert.throws(() => parseTZA(archive([signed], 2)), /data type/);
  assert.throws(() => parseTZA(archive([signed, signed])), /duplicate/);
  for (const [changes, message] of [
    [{ compression: 1 }, /compression/],
    [{ offset: 2n ** 53n }, /safe integer range/],
    [{ offset: 0xffffffff }, /blob range/],
    [{ size: 2 }, /byte size/],
    [{ dims: [0] }, /dimension/],
    [{ dims: [0x40000000, 0x40000000, 3, 3], layout: 'oihw' }, /byte size/],
    [{ layout: 'y' }, /layout/]
  ]) {
    assert.throws(() => parseTZA(archive([{ ...signed, ...changes }])), message);
  }
  assert.throws(() => parseTZA(archive([signed]).slice(0, -1)), /Truncated/);
});

function tensorsFor(spec) {
  const weights = new Map();
  function add(name, dims, dtype, scalar) {
    const desc = new TensorDesc();
    desc.dims = dims;
    desc.paddedDims = [...dims];
    desc.layout = dims.length === 1 ? 'x' : 'oihw';
    desc.dataType = dtype;
    const data = new Uint8Array(desc.getByteSize());
    if (scalar !== undefined) new DataView(data.buffer).setFloat32(0, scalar, true);
    weights.set(name, new HostTensor(desc, data));
  }
  function conv({ name, input, output, kernel, dtype }) {
    add(name + '.weight', [output, input, kernel, kernel], dtype);
    add(name + '.bias', [output], 'Float32');
    if (dtype === 'Int8') add(name + '.scale', [output], 'Float32');
  }
  spec.embed.forEach(conv);
  for (const block of spec.blocks) {
    conv(block.spatial);
    if (block.expand) conv(block.expand);
    if (block.project) {
      conv(block.project);
      add(block.project.name + '.residual_scale', [1], 'Float32', .5);
    }
    if (block.head) conv(block.head.conv);
    if (block.skip) {
      add(block.skip.up, [1], 'Float32', 1);
      add(block.skip.skip, [1], 'Float32', 1);
    }
  }
  if (spec.kind === 'temporal') {
    add('accum_scale', [1], 'Float32', 1);
    add('disocclusion_threshold', [1], 'Float32', .02);
  }
  return weights;
}

// A valid archive with the complete tensor table and independent data ranges.
function modelArchive(tensors) {
  const typeCode = { Float16: 'h', Float32: 'f', Int8: 'b', UInt8: 'B' };
  const entries = [...tensors].map(([name, tensor]) => ({ name: Buffer.from(name), tensor }));
  const tableSize = entries.reduce((total, { name, tensor: { desc } }) => total + 2 + name.length + 1 +
    4 * desc.dims.length + desc.layout.length + 2 + 16, 4);
  const dataSize = entries.reduce((total, { tensor }) => total + tensor.data.byteLength, 0);
  const bytes = Buffer.alloc(12 + tableSize + dataSize);
  bytes.writeUInt16LE(0x41d7, 0);
  bytes.writeUInt8(3, 2);
  bytes.writeBigUInt64LE(12n, 4);
  bytes.writeUInt32LE(entries.length, 12);
  let at = 16;
  let dataOffset = 12 + tableSize;
  for (const { name, tensor: { desc, data } } of entries) {
    bytes.writeUInt16LE(name.length, at); at += 2;
    name.copy(bytes, at); at += name.length;
    bytes.writeUInt8(desc.dims.length, at++);
    for (const dim of desc.dims) { bytes.writeUInt32LE(dim, at); at += 4; }
    at += bytes.write(desc.layout, at);
    at += bytes.write(typeCode[desc.dataType], at);
    at++; // uncompressed
    bytes.writeBigUInt64LE(BigInt(dataOffset), at); at += 8;
    bytes.writeBigUInt64LE(BigInt(data.byteLength), at); at += 8;
    bytes.set(data, dataOffset); dataOffset += data.byteLength;
  }
  return bytes;
}

const limits = {
  maxBufferSize: 512 * 1024 ** 2,
  maxStorageBufferBindingSize: 128 * 1024 ** 2,
  maxStorageBuffersPerShaderStage: 8,
  maxComputeWorkgroupsPerDimension: 65535,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256,
  maxComputeWorkgroupStorageSize: 16384,
  maxComputeWorkgroupSizeY: 256
};

test('public loaders classify complete Viewport archives and reject unknown or wrong models before using a device', async () => {
  const device = { features: new Set(), limits, lost: new Promise(() => {}) };
  const spatial = modelArchive(tensorsFor(VIEWPORT_SPATIAL));
  const temporal = modelArchive(tensorsFor(VIEWPORT_TEMPORAL));
  const denoiser = await loadDenoiser(spatial, { device });
  assert.ok(denoiser instanceof Denoiser);
  assert.equal(denoiser.getRuntimeInfo().modelFamily, 'oidn-3-viewport-spatial');
  denoiser.dispose();
  const net = await loadTemporalDenoiser(temporal, { device });
  assert.ok(net instanceof TemporalDenoiser);
  const instance = net.createInstance();
  net.dispose();
  assert.equal(instance.getDevice(), device);
  instance.dispose();
  assert.throws(() => instance.createInstance(), /disposed/);
  await assert.rejects(loadDenoiser(temporal), /loadTemporalDenoiser/);
  await assert.rejects(loadTemporalDenoiser(spatial), /loadDenoiser/);
  await assert.rejects(loadTemporalDenoiser(archive([{ name: 'other', type: 'f' }], 2)), /Temporal weights/);
  for (const kind of [VIEWPORT_SPATIAL, VIEWPORT_TEMPORAL]) {
    const load = kind === VIEWPORT_SPATIAL ? loadDenoiser : loadTemporalDenoiser;
    const corrupt = tensorsFor(kind);
    corrupt.set('extra.weight', corrupt.get('embed.conv_a.weight'));
    await assert.rejects(load(modelArchive(corrupt)), /Unexpected Viewport tensor/);
    corrupt.delete('extra.weight');
    corrupt.delete('dec0.fe_conv.scale');
    await assert.rejects(load(modelArchive(corrupt)), /dec0.fe_conv.scale/);
    const wrong = tensorsFor(kind);
    const tensor = wrong.get('embed.conv_a.weight');
    tensor.desc.dataType = 'Int8';
    tensor.data = tensor.data.subarray(0, tensor.desc.getByteSize());
    await assert.rejects(load(modelArchive(wrong)), /embed.conv_a.weight/);
  }
});

test('Viewport validates both model topologies and accounts for persistent and reusable storage', () => {
  for (const [spec, count] of [[VIEWPORT_SPATIAL, 109], [VIEWPORT_TEMPORAL, 111]]) {
    const tensors = tensorsFor(spec);
    assert.equal(tensors.size, count);
    const model = validateViewportModel(tensors);
    const output = spec.kind === 'temporal' ? [143, 95] : [65, 45];
    const layout = normalizeFrameLayout(spec.kind, [65, 45], output, new Map());
    const plan = planViewportFrame(model, layout, limits);
    assert.equal(plan.regions, 1);
    assert.equal(plan.memory.total, plan.memory.weights + plan.memory.history + plan.memory.scratch);
    assert.ok(plan.slots.some(slot => slot.values.length > 1));
    assert.equal(plan.jobs.at(-1).label, 'output');
    assert.equal(plan.persistent.filter(item => item.history).length, spec.kind === 'temporal' ? 8 : 0);
    assert.throws(() => planViewportFrame(model, layout, limits, { maxMemoryBytes: 64 }), /need/);
    tensors.delete('dec0.fe_conv.scale');
    assert.throws(() => validateViewportModel(tensors), /dec0.fe_conv.scale/);
  }
});

test('Viewport fits large frames and shares every shader across shapes and regions', () => {
  const model = validateViewportModel(tensorsFor(VIEWPORT_TEMPORAL));
  const plan = (input, output, options) =>
    planViewportFrame(model, normalizeFrameLayout('temporal', input, output, new Map()), limits, options);
  const hd = plan([1280, 720], [1280, 720]);
  const budget = 335 * 1024 ** 2;
  const budgeted = plan([1920, 1080], [1920, 1080], { maxMemoryBytes: budget });
  assert.ok(budgeted.regions > 1 && budgeted.regions <= 4);
  assert.ok(budgeted.memory.total <= budget);
  const codes = plan => [...new Set(plan.jobs.map(job => job.code))].sort();
  assert.deepEqual(codes(budgeted), codes(hd));

  const matrix = { componentType: 'f32', resultType: 'f32', size: 8, subgroupSize: 32, dialect: 'naga' };
  for (const shaderF16 of [false, true]) {
    const odd = plan([101, 73], [151, 109], { matrix, shaderF16 });
    const triple = plan([137, 101], [411, 303], { matrix, shaderF16, tileSize: [128, 128] });
    assert.ok(triple.regions > 1);
    assert.deepEqual(codes(triple), codes(odd));
    const embed = odd.jobs.find(job => job.label === 'embed');
    assert.equal(embed.code.includes('enable f16;'), shaderF16);
    assert.equal(embed.groupX * (shaderF16 ? 16 : 8), 160);
  }

  const uhd = plan([3840, 2160], [3840, 2160]);
  assert.ok(uhd.regions > 1);
  assert.ok(uhd.memory.largestBinding <= limits.maxStorageBufferBindingSize);
});

test('Viewport validates both shape and per-frame inputs at their boundaries', () => {
  const normalize = (kind, input, output) => normalizeFrameLayout(kind, input, output, new Map());
  assert.throws(() => normalize('spatial', [31, 17], [32, 17]), /must match/);
  assert.throws(() => normalize('temporal', [5, 6], [18, 18]), /between/);
  assert.deepEqual(normalize('temporal', [5, 6], [17, 19]).output, [17, 19]);
  assert.equal(viewportRoles('temporal').length, 7);
  const layout = normalizeFrameLayout('spatial', [3, 3], [3, 3], new Map([
    ['color', { channels: 1, format: 'float16' }],
    ['output', { channels: 1, format: 'float16' }]
  ]));
  assert.equal(layout.pixels.output.bytes, 24);
  const start = initialViewportHistory();
  const first = viewportFrameConstants({ jitter: [.25, -.25], frameId: 5 }, start, false);
  assert.equal(first.next.parity, 1);
  assert.deepEqual([...new Float32Array(first.bytes.buffer)].slice(0, 4), [.25, -.25, 0, 0]);
  assert.throws(() => viewportFrameConstants({ previousFrameId: 6 }, first.next, false), /last successful/);
  const next = viewportFrameConstants({
    previousFrameId: 5, motionScale: [2, 3], depth: { mode: 'reverse-z', near: .25, far: Infinity }
  }, first.next, false);
  assert.deepEqual([...new Float32Array(next.bytes.buffer)], [0, 0, 2, 3, .25, -.25, 0, .25, 0, 0, 5, 1]);
  assert.throws(() => viewportFrameConstants({ exposure: 2 }, start, true), /one/);
  assert.throws(() => viewportFrameConstants({ jitter: [.6, 0] }, start, false), /jitter/);
});

test('Viewport recorder returns an error packet for mismatched config and unsupported weights', () => {
  const packet = recordViewportPacket(new Uint8Array(archive([{ name: 'test' }])), new Uint8Array(4));
  const view = new DataView(packet.buffer);
  assert.equal(view.getUint32(0, true), 0x4f525245);
  const message = new TextDecoder().decode(packet.subarray(8, 8 + view.getUint32(4, true)));
  assert.match(message, /Unsupported Viewport config version/);
});

test('Native Viewport selects FP16 panels only for capable devices and budgets', () => {
  const model = modelArchive(tensorsFor(VIEWPORT_SPATIAL));
  const workgroup = [limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX,
    limits.maxComputeWorkgroupSizeY];
  const dispatch = limits.maxComputeWorkgroupsPerDimension;
  const record = ({ version = 4, features = 1, packed = false, budget = 0 } = {}) => {
    const config = [version, 65, 37, 65, 37, limits.maxBufferSize, limits.maxStorageBufferBindingSize,
      limits.maxStorageBuffersPerShaderStage, dispatch, ...workgroup, budget, 0, 0, Number(packed)];
    for (const channels of [3, 3, 3, 3, 1]) config.push(channels, 0, 0);
    if (version === 4) config.push(features, limits.maxComputeWorkgroupStorageSize, ...workgroup, dispatch, 0, 0, 0);
    return recordViewportFrame(model, new Uint8Array(new Uint32Array(config).buffer));
  };
  const hasPanels = ({ device }) => device.buffers.some(buffer => buffer.label.endsWith('/matrix'));
  const standard = record();
  assert.ok(hasPanels(standard));
  assert.ok(standard.device.pipelines.every(pipeline => !pipeline.label.endsWith('.expd_conv')));
  assert.equal(hasPanels(record({ packed: true })), false);
  assert.equal(hasPanels(record({ features: 0 })), false);

  const compact = record({ budget: standard.viewport.totalBytes - 1 });
  assert.ok(hasPanels(compact));
  assert.ok(compact.device.pipelines.every(pipeline => !pipeline.label.endsWith('/patch')));
  const legacy = record({ version: 3 });
  assert.equal(hasPanels(legacy), false);
  const tight = record({ budget: legacy.viewport.totalBytes });
  assert.equal(hasPanels(tight), false);
  assert.ok(tight.viewport.totalBytes <= legacy.viewport.totalBytes);
  assert.throws(() => record({ budget: 1 }), /persistent resources/);
});

test('Native Viewport splits large frames into work-bounded compute passes', () => {
  const model = modelArchive(tensorsFor(VIEWPORT_TEMPORAL));
  const workgroup = [limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX,
    limits.maxComputeWorkgroupSizeY];
  const dispatch = limits.maxComputeWorkgroupsPerDimension;
  const recordSize = (width, height, packed) => {
    const config = [4, width, height, width, height, limits.maxBufferSize, limits.maxStorageBufferBindingSize,
      limits.maxStorageBuffersPerShaderStage, dispatch, ...workgroup, 0, 0, 0, Number(packed)];
    for (const channels of [4, 3, 3, 3, 1, 1, 3, 4, 1]) config.push(channels, 0, 0);
    config.push(1, limits.maxComputeWorkgroupStorageSize, ...workgroup, dispatch, 0, 0, 0);
    return recordViewportFrame(model, new Uint8Array(new Uint32Array(config).buffer));
  };
  const small = recordSize(64, 64, false);
  assert.equal(small.device.operations.length, 1);
  const portrait = recordSize(1080, 1920, false);
  assert.ok(portrait.device.operations.length >= 6);
  assert.ok(portrait.device.operations.every(op => op.kind === 0 && op.commands.length > 0 && op.commands.length <= 256));
  const scalar = recordSize(1080, 1920, true);
  assert.ok(scalar.device.operations.length > portrait.device.operations.length);
});

test('Viewport transformed weight panels reproduce a direct 3x3 convolution for all four pixels', () => {
  const conv = VIEWPORT_TEMPORAL.blocks[0].spatial;
  const raw = new Uint8Array(conv.input * conv.output * 9);
  const sample = (i, p) => (i * 37 + p * 113) % 256 - 128;
  const weight = (o, i, t) => (o * 71 + i * 11 + t * 17) % 43 - 21;
  for (let o = 0; o < conv.output; o++) {
    for (let i = 0; i < conv.input; i++) {
      for (let t = 0; t < 9; t++) raw[(o * conv.input + i) * 9 + t] = weight(o, i, t);
    }
  }
  const config = { componentType: 'f32', resultType: 'f32', size: 8, subgroupSize: 32, dialect: 'tint' };
  const project = ([a, b, c, d]) => [a - c, b + c, c - b, b - d];
  const recover = ([a, b, c, d]) => [a + b + c, b - c - d];
  const transpose = rows => rows[0].map((_, x) => rows.map(row => row[x]));
  const both = (rows, transform) => transpose(transpose(rows.map(transform)).map(transform));
  const indices = [0, 1, 2, 3];
  for (const [subgroupSize, width] of [[32, 32], [64, 16]]) {
    const matrix = selectViewportMatrix({ ...config, subgroupSize }, limits);
    assert.equal(matrix.winograd.outputs, width);
    const packed = packMatrixPanel(raw, conv, matrix);
    assert.equal(packed.winograd, true);
    const panel = new Float32Array(packed.data.buffer);
    for (const o of [0, 7, 8, 15, 16, 31, 32, conv.output - 1]) {
      const sums = indices.map(() => [0, 0, 0, 0]);
      for (let i = 0; i < conv.input; i++) {
        const patch = indices.map(y => indices.map(x => sample(i, y * 4 + x)));
        const transformed = both(patch, project);
        for (const y of indices) for (const x of indices) {
          const plane = Math.floor(o / width) * 16 + y * 4 + x;
          const tile = Math.floor(i / 8) * (width / 8) + Math.floor((o % width) / 8);
          const index = plane * conv.input * width + tile * 64 + (i % 8) * 8 + o % 8;
          sums[y][x] += transformed[y][x] * panel[index];
        }
      }
      const result = both(sums, recover);
      for (let y = 0; y < 2; y++) for (let x = 0; x < 2; x++) {
        let direct = 0;
        for (let i = 0; i < conv.input; i++) for (let t = 0; t < 9; t++) {
          direct += sample(i, (y + Math.floor(t / 3)) * 4 + x + t % 3) * weight(o, i, t);
        }
        assert.equal(result[y][x] / 4, direct);
      }
    }
  }
});

test('Viewport chooses an exact kernel per layer and budgets the selected weights', () => {
  const tensors = tensorsFor(VIEWPORT_TEMPORAL);
  const model = validateViewportModel(tensors);
  const layout = normalizeFrameLayout('temporal', [95, 65], [153, 109], new Map());
  const matrix = { componentType: 'f16', resultType: 'f32', size: 8, subgroupSize: 32, dialect: 'naga' };
  const weight = tensors.get('dec0.spat_conv.weight').data;
  for (const [value, kind] of [[1, 'winograd'], [100, 'direct'], [127, 'packed']]) {
    weight.fill(value);
    const plan = planViewportFrame(model, layout, limits, { matrix });
    const panel = plan.persistent.find(item => item.name === 'dec0.spat_conv/matrix');
    assert.equal(panel !== undefined, kind !== 'packed');
    const patch = plan.jobs.find(job => job.label === 'dec0.spat_conv/patch');
    assert.equal(!!patch, kind === 'winograd');
    assert.equal(plan.jobs.some(job => job.label === 'dec0/skip'), !patch);
    if (patch) assert.ok(patch.bindings.some(binding => binding.name === 'skip'));
    const bytes = plan.persistent.reduce((sum, item) => sum + (item.data?.byteLength ?? 0), 0);
    assert.equal(plan.memory.weights, bytes);
    assert.equal(plan.memory.total, bytes + plan.memory.history + plan.memory.scratch);
  }
});

test('Viewport standard tiles respect limits, explicit modes and matrix precedence', () => {
  const model = validateViewportModel(tensorsFor(VIEWPORT_TEMPORAL));
  const layout = normalizeFrameLayout('temporal', [101, 73], [151, 109], new Map());
  const options = { shaderF16: true };
  const plan = (overrides = {}, caps = {}) =>
    planViewportFrame(model, layout, { ...limits, ...caps }, { ...options, ...overrides });
  const standard = plan();
  assert.equal(standard.dot, 'tiled');
  assert.ok(standard.jobs.every(job => !/subgroup_matrix|subgroupMatrix/.test(job.code)));
  assert.ok(standard.jobs.some(job => job.label === 'dec0.spat_conv/patch' && job.bindings.some(b => b.name === 'skip')));
  assert.ok(standard.jobs.every(job => !job.label.endsWith('/skip')));
  const triple = planViewportFrame(model, normalizeFrameLayout('temporal', [137, 101], [411, 303], new Map()),
    limits, { ...options, tileSize: [128, 128] });
  assert.ok(triple.regions > 1);
  const shaders = p => new Set(p.jobs.map(job => job.code));
  assert.deepEqual(shaders(triple), shaders(standard));
  for (const fallback of [plan({ shaderF16: false }), plan({ dot: 'unpack' }),
    plan({}, { maxComputeWorkgroupStorageSize: 16383 }), plan({}, { maxComputeWorkgroupSizeX: 64 }),
    plan({}, { maxComputeInvocationsPerWorkgroup: 64 })]) {
    assert.equal(fallback.dot, 'unpack');
    assert.ok(fallback.memory.weights < standard.memory.weights);
    assert.ok(fallback.jobs.some(job => job.label === 'dec0/skip'));
  }
  assert.equal(plan({ dot: 'packed' }).dot, 'packed');
  assert.throws(() => plan({ dot: 'matrix' }), /requires subgroup matrices/);
  const matrix = { componentType: 'f32', resultType: 'f32', size: 8, subgroupSize: 32, dialect: 'tint' };
  assert.equal(plan({ matrix }).dot, 'matrix');
});

test('Viewport bounds transformed and direct sums separately before selecting tiled accumulation', () => {
  const tensors = tensorsFor(VIEWPORT_TEMPORAL);
  const model = validateViewportModel(tensors);
  const layout = normalizeFrameLayout('temporal', [95, 65], [153, 109], new Map());
  const options = { shaderF16: true };
  const name = 'dec0.spat_conv';
  for (const [value, pattern] of [[1, /var sum0 = vec4f/], [100, /var sum0 = vec4i/], [127, /fn product/]]) {
    tensors.get(name + '.weight').data.fill(value);
    const plan = planViewportFrame(model, layout, limits, options);
    assert.match(plan.jobs.find(job => job.label === name).code, pattern);
    assert.equal(plan.jobs.some(job => job.label === 'dec0/skip'), value === 127);
    const bytes = plan.persistent.reduce((sum, item) => sum + (item.data?.byteLength ?? 0), 0);
    assert.equal(plan.memory.weights, bytes);
    assert.equal(plan.memory.total, bytes + plan.memory.history + plan.memory.scratch);
  }
});

function tiledPlanner(spec) {
  const model = validateViewportModel(tensorsFor(spec));
  const options = { shaderF16: true };
  const size = [2560, 1440];
  const layout = normalizeFrameLayout(spec.kind, size, size, new Map());
  const prepared = viewportWeights(model, limits, options);
  return maxMemoryBytes => planViewportFrame(model, layout, limits, { ...options, maxMemoryBytes }, prepared, true);
}

function assertSlotLifetimes({ jobs, slots }) {
  const uses = new Map();
  jobs.forEach((job, i) => {
    for (const { value } of job.bindings) {
      if (!uses.has(value)) uses.set(value, { first: i });
      uses.get(value).last = i;
    }
  });
  for (const slot of slots) {
    const spans = slot.values.map(value => uses.get(value)).sort((a, b) => a.first - b.first);
    for (let i = 1; i < spans.length; i++) assert.ok(spans[i - 1].last < spans[i].first);
  }
}

test('Viewport streams features and fuses pointwise layers within the default binding limit', () => {
  for (const spec of [VIEWPORT_SPATIAL, VIEWPORT_TEMPORAL]) {
    const plan = tiledPlanner(spec)();
    assert.equal(plan.regions, 1);
    assert.ok(plan.memory.largestBinding <= limits.maxStorageBufferBindingSize);
    const bands = plan.jobs.filter(job => job.label === 'features');
    assert.ok(bands.length > 1);
    for (const batch of bands) assert.equal(plan.jobs[plan.jobs.indexOf(batch) + 1].label, 'embed');
    assert.ok(plan.jobs.every(job => !job.label.endsWith('.expd_conv') && !job.label.endsWith('/pool')));
    assert.ok(plan.slots.every(slot => slot.values.every(value => !value.endsWith('.expd_conv/out'))));
    for (const block of spec.blocks.filter(block => block.expand)) {
      const consumer = block.project ?? block.head.conv;
      const jobs = plan.jobs.filter(job => job.label === consumer.name);
      assert.ok(jobs.length > 0);
      for (const job of jobs) {
        assert.ok(job.bindings.some(binding => binding.value === block.expand.name + '/matrix'));
        assert.ok(job.bindings.some(binding => binding.value === consumer.name + '/matrix'));
      }
    }
  }
});

test('Viewport tries a smaller workspace before splitting and prewarms only alternate transforms', () => {
  for (const spec of [VIEWPORT_SPATIAL, VIEWPORT_TEMPORAL]) {
    const capped = tiledPlanner(spec);
    const plan = capped();
    const roomy = capped(plan.memory.total);
    assert.deepEqual(roomy.jobs.map(job => job.label), plan.jobs.map(job => job.label));
    assert.equal(plan.prewarm.length, 0);
    const compact = capped(plan.memory.total - 1);
    const layers = spec.blocks.map(block => block.spatial.name);
    assert.deepEqual(roomy.prewarm.map(job => job.label), layers);
    assert.deepEqual(compact.prewarm.map(job => job.label), layers.flatMap(name => [name + '/patch', name]));
    assert.equal(compact.regions, 1);
    assert.ok(compact.memory.total < plan.memory.total);
    assert.equal(compact.memory.weights, plan.memory.weights);
    assert.equal(compact.memory.history, plan.memory.history);
    assert.ok(compact.jobs.every(job => !job.label.endsWith('/patch')));
    assert.ok(compact.slots.every(slot => slot.values.every(value => !value.endsWith('/patches'))));
    assert.ok(compact.jobs.some(job => job.label === 'dec0.spat_conv' && job.bindings.some(b => b.name === 'skip')));
    const budget = compact.memory.total - 1;
    const split = capped(budget);
    assert.ok(split.regions > 1 && split.memory.total <= budget);
    const shaders = p => new Set([...p.jobs, ...p.prewarm].map(job => job.code));
    assert.deepEqual(shaders(compact), shaders(roomy));
    assert.deepEqual(shaders(split), shaders(roomy));
    for (const frame of [plan, compact, split]) assertSlotLifetimes(frame);
  }
});

test('Viewport shortens patch stripes before splitting wide frames across regions', () => {
  const model = validateViewportModel(tensorsFor(VIEWPORT_SPATIAL));
  for (const componentType of [undefined, 'f16', 'f32']) {
    const size = componentType ? [8704, 128] : [7680, 384];
    const matrix = componentType && { componentType, resultType: 'f32', size: 8, subgroupSize: 32, dialect: 'naga' };
    const layout = normalizeFrameLayout('spatial', size, size, new Map());
    const plan = planViewportFrame(model, layout, limits, { shaderF16: true, matrix });
    assert.equal(plan.dot, matrix ? 'matrix' : 'tiled');
    assert.equal(plan.regions, 1);
    assert.ok(plan.memory.largestBinding <= limits.maxStorageBufferBindingSize);
    const stripes = plan.jobs.filter(job => job.label === 'enc0.spat_conv/patch');
    assert.ok(stripes.length > 1);
    assert.equal(stripes.reduce((rows, job) => rows + job.groupY, 0), size[1] / 4);
    assert.ok(stripes.at(-1).groupY < stripes[0].groupY);
    assertSlotLifetimes(plan);
  }
});

test('Spatial streams expansion batches for matrices and for tiles with five storage bindings', () => {
  const model = validateViewportModel(tensorsFor(VIEWPORT_SPATIAL));
  const size = [2560, 1440];
  const layout = normalizeFrameLayout('spatial', size, size, new Map());
  const plan = (maxStorageBuffersPerShaderStage, matrix) => planViewportFrame(model, layout,
    { ...limits, maxStorageBuffersPerShaderStage }, { shaderF16: true, matrix });
  const matrix = { componentType: 'f16', resultType: 'f32', size: 8, subgroupSize: 32, dialect: 'naga' };
  for (const config of [undefined, matrix]) {
    const separate = plan(5, config);
    assert.equal(separate.dot, config ? 'matrix' : 'tiled');
    assertSlotLifetimes(separate);
    assert.ok(separate.jobs.filter(job => job.label === 'features').length > 1);
    assert.equal(separate.regions, 1);
    assert.ok(separate.jobs.some(job => job.label === 'enc0/pool'));
    assert.ok(separate.jobs.every(job => job.bindings.filter(b => b.name !== 'params').length <= 5));
    for (const [producer, consumer] of [['enc0.expd_conv', 'enc0.proj_conv'], ['dec0.expd_conv', 'dec0.fe_conv']]) {
      const batches = separate.jobs.filter(job => job.label === producer);
      assert.ok(batches.length > 1);
      for (const batch of batches) {
        const next = separate.jobs[separate.jobs.indexOf(batch) + 1];
        assert.equal(next.label, consumer);
        assert.equal(batch.groupY, next.groupY);
      }
    }
  }
  assert.equal(plan(4).dot, 'unpack');
});
