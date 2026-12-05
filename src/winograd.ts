import type { HostTensor } from './tza.js';

// Browser-only Winograd F(2×2, 3×3). Intermediate transforms stay in the workgroup.
// The optional mixed variant rounds both operands and four-term sums to FP16.
const G = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]];
const roundChannels = (count: number) => Math.ceil(count / 4) * 4;

function decodeHalf(bits: number) {
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  const sign = bits & 32768 ? -1 : 1;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (1024 + fraction) * 2 ** (exponent - 25);
}

export function transformWinogradWeights(tensor: HostTensor, inputChannels: number, outputChannels: number) {
  const input = roundChannels(inputChannels), output = roundChannels(outputChannels);
  const packed = new Float32Array(16 * input * output);
  const data = new DataView(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength);
  const half = tensor.desc.dataType === 'Float16';
  const read = half ? (index: number) => decodeHalf(data.getUint16(index * 2, true))
    : (index: number) => data.getFloat32(index * 4, true);
  for (let out = 0; out < outputChannels; out++) {
    for (let channel = 0; channel < inputChannels; channel++) {
      const base = (out * inputChannels + channel) * 9;
      const horizontal = G.map((row) => Array.from({ length: 3 }, (_, x) =>
        row[0] * read(base + x) + row[1] * read(base + 3 + x) + row[2] * read(base + 6 + x)));
      for (let y = 0; y < 4; y++) {
        for (let x = 0; x < 4; x++) {
          packed[((y * 4 + x) * input + channel) * output + out] =
            horizontal[y][0] * G[x][0] + horizontal[y][1] * G[x][1] + horizontal[y][2] * G[x][2];
        }
      }
    }
  }
  return packed;
}

function inputTransform() {
  // B^T * d * B, with B^T rows x0-x2, x1+x2, x2-x1, x1-x3.
  const tile = [0, 1, 2, 3];
  const reads = tile.flatMap(y => tile.map(x =>
    `let d${y}${x} = loadInput(origin + vec2i(${x}, ${y}), inputBlock);`));
  const column = tile.flatMap(x => [
    `let t0${x} = d0${x} - d2${x};`, `let t1${x} = d1${x} + d2${x};`,
    `let t2${x} = d2${x} - d1${x};`, `let t3${x} = d1${x} - d3${x};`
  ]);
  const row = tile.flatMap(y => [
    `t${y}0 - t${y}2`, `t${y}1 + t${y}2`, `t${y}2 - t${y}1`, `t${y}1 - t${y}3`
  ]);
  return `${[...reads, ...column].join('\n  ')}
  return array<vec4f, 16>(${row.join(', ')});`;
}

interface WinogradOptions {
  inputChannels: number;
  outputChannels: number;
  outputFP32: boolean;
  relu: boolean;
  pool: boolean;
  tiles: number;
  chunkBlocks: number;
  outputPerGroup: number;
  mixed?: boolean;
  strips?: boolean;
}

export function createWinogradShader({
  inputChannels, outputChannels, outputFP32, relu, pool, tiles, chunkBlocks, outputPerGroup, mixed = false, strips = false
}: WinogradOptions) {
  const input = roundChannels(inputChannels), inBlocks = input / 4, outBlocks = roundChannels(outputChannels) / 4;
  const workgroup = Math.min(outputPerGroup, outBlocks);
  const storage = outputFP32 ? 'vec4f' : 'vec4<f16>';
  const coefficientType = mixed ? 'vec4<f16>' : 'vec4f';
  const round = relu ? 'max(value, vec4f(0))' : 'value';
  const scale = pool ? 2 : 1;
  const outputTileRow = strips ? 'params.firstRow + group.y' + (pool ? '' : ' * 2u') : pool ? 'group.y' : 'group.y * 2u';
  const inputTileRow = pool ? 'outputTileRow * 2u' : 'outputTileRow';
  const ts = Array.from({ length: tiles }, (_, t) => t);
  const sums = ts.map(t => `var sum${t} = vec4f(0);`).join('\n  ');
  const mul = ts.map(t => {
    const value = `transformed[(${t}u * ${chunkBlocks}u + block) * 16u + coeff]`;
    const target = mixed ? 'partial' : `sum${t}`;
    const fmas = ['x', 'y', 'z', 'w'].map((channel, i) =>
      `${target} = fma(w${i}, ${coefficientType}(value.${channel}), ${target});`).join('\n      ');
    return `{
      let value = ${value};
      ${mixed ? 'var partial = vec4<f16>(0.0h);' : ''}
      ${fmas}
      ${mixed ? `sum${t} += vec4f(partial);` : ''}
    }`;
  }).join('\n    ');
  const stores = ts.map(t => `product[(${t}u * 16u + coeff) * ${workgroup}u + outLane] = sum${t};`).join('\n  ');
  const phase = (y: number, x: number) => `product[(t * 16u + ${y * 4 + x}u) * ${workgroup}u + outLane]`;
  const inv = [0, 1, 2, 3].flatMap(x => [
    `let m0${x} = ${phase(0, x)} + ${phase(1, x)} + ${phase(2, x)};`,
    `let m1${x} = ${phase(1, x)} - ${phase(2, x)} - ${phase(3, x)};`
  ]).join('\n  ');
  const pooling = pool ? `
  storeOutput(vec2u(tileX, outputTileRow), outputBlock, max(max(v00, v01), max(v10, v11)));
` : `
  let pixel = vec2u(tileX * 2u, outputTileRow);
  storeOutput(pixel, outputBlock, v00);
  storeOutput(pixel + vec2u(1, 0), outputBlock, v01);
  storeOutput(pixel + vec2u(0, 1), outputBlock, v10);
  storeOutput(pixel + vec2u(1, 1), outputBlock, v11);
`;
  return {
    tiles,
    outputPerGroup: workgroup,
    code: /* wgsl */ `enable f16;
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  ${strips ? `firstRow: u32,
  endRow: u32,
  inputOrigin: u32,
  inputRing: u32,
  outputOrigin: u32,
  outputRing: u32,` : ''}
}
@group(0) @binding(0) var<storage, ${strips ? 'read_write' : 'read'}> data: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> filters: array<${coefficientType}>;
@group(0) @binding(2) var<storage, read> biases: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> output: array<${storage}>;
@group(0) @binding(4) var<uniform> params: Params;
var<workgroup> transformed: array<${coefficientType}, ${tiles * chunkBlocks * 16}>;
var<workgroup> product: array<vec4f, ${tiles * 16 * workgroup}>;

fn loadInput(xy: vec2i, block: u32) -> vec4f {
  if (any(xy < vec2i(0)) || xy.x >= i32(params.inputWidth) || xy.y >= i32(params.inputHeight)) {
    return vec4f(0);
  }
  ${strips ? `// The second output of the last 2x2 tile may be outside this job's range.
  if (xy.y < i32(params.firstRow) * ${scale} - 1 || xy.y > i32(params.endRow) * ${scale}) { return vec4f(0); }
  var row = u32(xy.y) - params.inputOrigin;
  if (params.inputRing != 0u) { row = u32(xy.y) % params.inputRing; }` : 'let row = u32(xy.y);'}
  return vec4f(data[(row * params.inputWidth + u32(xy.x)) * ${inBlocks}u + block]);
}

fn transformInput(origin: vec2i, inputBlock: u32) -> array<vec4f, 16> {
  ${inputTransform()}
}

fn storeOutput(xy: vec2u, block: u32, value: vec4f) {
  if (xy.x < params.outputWidth && xy.y < ${strips ? 'params.endRow' : 'params.outputHeight'}) {
    ${strips ? `var row = xy.y - params.outputOrigin;
    if (params.outputRing != 0u) { row = xy.y % params.outputRing; }` : 'let row = xy.y;'}
    output[(row * params.outputWidth + xy.x) * ${outBlocks}u + block] = ${storage}(${round});
  }
}

@compute @workgroup_size(${workgroup}, 16, 1)
fn main(@builtin(local_invocation_id) local: vec3u, @builtin(workgroup_id) group: vec3u) {
  let outLane = local.x;
  let coeff = local.y;
  let outputBlock = group.z * ${workgroup}u + outLane;
  let tile0 = group.x * ${tiles}u;
  let outputTileRow = ${outputTileRow};
  let linear = coeff * ${workgroup}u + outLane;
  ${sums}
  for (var base = 0u; base < ${inBlocks}u; base += ${chunkBlocks}u) {
    for (var i = linear; i < ${tiles * chunkBlocks}u; i += ${workgroup * 16}u) {
      let tileIndex = i / ${chunkBlocks}u;
      let inputBlock = base + i % ${chunkBlocks}u;
      let origin = vec2i(vec2u((tile0 + tileIndex) * 2u, ${inputTileRow})) - vec2i(1);
      var tile: array<vec4f, 16>;
      if (inputBlock < ${inBlocks}u) { tile = transformInput(origin, inputBlock); }
      for (var coefficient = 0u; coefficient < 16u; coefficient++) {
        transformed[i * 16u + coefficient] = ${coefficientType}(tile[coefficient]);
      }
    }
    workgroupBarrier();
    if (outputBlock < ${outBlocks}u) {
      for (var block = 0u; block < ${chunkBlocks}u && base + block < ${inBlocks}u; block++) {
        let k = (coeff * ${input}u + (base + block) * 4u) * ${outBlocks}u + outputBlock;
        let w0 = filters[k];
        let w1 = filters[k + ${outBlocks}u];
        let w2 = filters[k + ${outBlocks * 2}u];
        let w3 = filters[k + ${outBlocks * 3}u];
        ${mul}
      }
    }
    workgroupBarrier();
  }
  ${stores}
  workgroupBarrier();
  let t = coeff;
  let tileX = tile0 + t;
  if (t >= ${tiles}u || outputBlock >= ${outBlocks}u) { return; }
  ${inv}
  let bias = biases[outputBlock];
  let v00 = (m00 + m01 + m02) + bias;
  let v01 = (m01 - m02 - m03) + bias;
  let v10 = (m10 + m11 + m12) + bias;
  let v11 = (m11 - m12 - m13) + bias;
  ${pooling}
}`
  };
}
