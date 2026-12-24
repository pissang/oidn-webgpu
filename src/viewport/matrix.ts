import { subgroupMatrixChunkLoop, subgroupMatrixDialect } from '../kernels/subgroupMatrix.js';
import type { NativeSubgroupMatrixConfig } from '../nativeUNetCore.js';
import type { ViewportConv } from './model.js';
import { convBindings, convolutionUniform, quantizeWGSL, type ConvOptions, type ConvShape } from './network.js';
import { e3m4WGSL, shader, type ShaderJob } from './shader.js';
import {
  directOutputs, winogradCoefficients, winogradEdge, winogradTile, type ViewportMatrix
} from './matrixWeights.js';

// A single subgroup shares the weight fragments across two rows. Store
// one row at a time so that the result scratch stays at 16 x 32 floats.
const width = 16;
const height = 2;
// Stage one complete pixel per lane. A vec4u read supplies 16 unsigned
// channels, so two 8-wide products share each pair of barriers.
const pointDepth = 16;

// Bound each dispatch for paced execution while keeping enough groups
// in flight to amortize dispatch overhead on pointwise layers.
export const dispatchWork = 4096e6;

export function selectViewportMatrix(config: NativeSubgroupMatrixConfig, limits: {
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupSizeX: number;
  maxStorageBuffersPerShaderStage: number;
}): ViewportMatrix | undefined {
  const transform = config.size === winogradEdge;
  // A wider panel reuses the input fragments twice. Invert it in two
  // batches to keep shared storage equal to the narrow panel's footprint.
  const capacity = Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX);
  const wide = config.subgroupSize * 8 <= capacity;
  const subgroups = wide ? 8 : 4;
  const outputs = wide ? 32 : 16;
  const batch = wide ? winogradCoefficients / 2 : winogradCoefficients;
  const threads = (transform ? subgroups : 1) * config.subgroupSize;
  const componentBytes = config.componentType === 'f16' ? 2 : 4;
  const halo = (width + 2) * (height + 2) * config.size;
  const direct = Math.max(halo, width * height * pointDepth) * componentBytes + width * directOutputs * 4;
  const sums = transform ? batch * winogradTile * outputs * 4 : 0;
  if (config.resultType !== 'f32' || (transform && threads < winogradTile * outputs / 4) ||
      threads > capacity || Math.max(direct, sums) > limits.maxComputeWorkgroupStorageSize ||
      limits.maxStorageBuffersPerShaderStage < 5) return undefined;
  return { ...config, winograd: { subgroups, outputs, batch } };
}

function pointChunks(input: number, config: NativeSubgroupMatrixConfig, multiply: string) {
  const unpack = Array.from({ length: pointDepth / 4 }, (_, i) => /* wgsl */ `
    {
      let v = vec4<${config.componentType}>(unpack4xU8(words[${i}]));
      let base = lane * ${pointDepth}u + ${i * 4}u;
      aTile[base] = v.x;
      aTile[base + 1u] = v.y;
      aTile[base + 2u] = v.z;
      aTile[base + 3u] = v.w;
    }`).join('');
  const products = Array.from({ length: pointDepth / config.size }, (_, i) => /* wgsl */ `
    {
      let chunk = step * ${pointDepth / config.size}u + ${i}u;
      let aTileBase = ${i * config.size}u;
      ${multiply}
    }`).join('');
  // Padded lanes still participate in the matrix operations. Replicate the
  // last valid input on each axis and discard those lanes at the store.
  return /* wgsl */ `
  let sx = min(firstX + lane % ${width}u, tensorWidth - 1u);
  let sy = min(firstY + lane / ${width}u, tensorHeight - 1u);
  let pixelBase = (sy * tensorWidth + sx) * ${input / pointDepth}u;
  for (var step = 0u; step < ${input / pointDepth}u; step++) {
    let words = src[pixelBase + step];
    ${unpack}
    workgroupBarrier();
    ${products}
    workgroupBarrier();
  }`;
}

export function matrixConvJobs(
  conv: ViewportConv, input: string, shape: ConvShape, options: ConvOptions, config: NativeSubgroupMatrixConfig
): ShaderJob[] {
  const { left, right, load, store, multiplyAdd, declare, extensions } = subgroupMatrixDialect(config);
  const edge = config.size;
  const m = width;
  const n = directOutputs;
  const taps = conv.kernel * conv.kernel;
  const haloWidth = m + conv.kernel - 1;
  const fragments = n / edge;
  // Even the largest unsigned partial sum must be exact in f32.
  const point = taps === 1 && config.subgroupSize === m * height && pointDepth % edge === 0 &&
    conv.input % pointDepth === 0 && conv.input * 255 * 128 <= 2 ** 24;
  const depth = point ? pointDepth : edge;
  const kWords = edge / 4;
  const inputWords = conv.input / 4;
  const radius = conv.kernel >> 1;
  const component = config.componentType;
  const threads = config.subgroupSize;
  const pixelTiles = Math.ceil(shape.width / m);
  const panels = Math.ceil(conv.output / n);
  const groups = pixelTiles * panels;
  const head = options.headChannels;
  const groupsOfWords = head === undefined ? n / 4 : n / 16;
  const wordsPerPixel = Math.ceil((head ?? conv.output) / 4);
  const pixelWork = n * conv.input * taps * m * height;
  const tileRows = Math.ceil(shape.height / height);
  const rows = Math.max(1, Math.floor(dispatchWork / (groups * pixelWork)));

  const columns = m / edge;
  const blocks = columns * height;
  const accumulators = Array.from({ length: fragments * blocks }, (_, i) => declare(`sum${i}`)).join('\n  ');
  const aWords = haloWidth * (height + conv.kernel - 1) * depth / 4;
  const aRead = /* wgsl */ `
      let pixel = i / ${kWords}u;
      let tx = i32(firstX) + i32(pixel % ${haloWidth}u) - ${radius};
      let ty = i32(firstY) + i32(pixel / ${haloWidth}u) - ${radius};
      var word = 0u;
      if (tx >= 0 && tx < i32(tensorWidth) && ty >= 0 && ty < i32(tensorHeight)) {
        let index = stageChunk * ${kWords}u + i % ${kWords}u;
        word = src[(u32(ty) * tensorWidth + u32(tx)) * ${inputWords}u + index];
      }
      value = vec4<${component}>(unpack4xI8(word ^ 0x80808080u));
  `;
  const panelSize = panels * n * conv.input * taps;
  const weights = Array.from({ length: fragments }, (_, i) => {
    const base = `(tap * ${conv.input}u + chunk * ${edge}u) * ${n}u + firstChannel * ${taps * conv.input}u`;
    return `let b${i} = ${load(right, 'expanded', `${base} + ${i * edge}u`, `${n}u`)};`;
  }).join('\n      ');
  const products = Array.from({ length: blocks }, (_, j) => {
    const offset = Math.floor(j / columns) * haloWidth + (j % columns) * edge;
    const ops = Array.from({ length: fragments }, (_, i) => {
      const acc = 'sum' + (j * fragments + i);
      return `${acc} = ${multiplyAdd}(a${j}, b${i}, ${acc});`;
    }).join('\n      ');
    return `let a${j} = ${load(left, 'aTile', `aTileBase + (tile + ${offset}u) * ${depth}u`, `${depth}u`)};
      ${ops}`;
  }).join('\n      ');
  const multiply = /* wgsl */ `
      let tile = (tap / ${conv.kernel}u) * ${haloWidth}u + tap % ${conv.kernel}u;
      ${weights}
      ${products}
  `;
  const multiplyTaps = taps === 1 ? `let tap = 0u; ${multiply}`
    : `for (var tap = 0u; tap < ${taps}u; tap++) { ${multiply} }`;
  const chunks = point ? pointChunks(conv.input, config, multiplyTaps)
    : subgroupMatrixChunkLoop(inputWords / kWords, [
      { array: 'aTile', vectors: aWords, read: aRead }
    ], multiplyTaps, threads, `vec4<${component}>`, component, false);
  const emit = head === undefined ? /* wgsl */ `
    let offset = i % ${groupsOfWords}u;
    let word = firstChannel / 4u + offset;
    if (x < tensorWidth && y < tensorHeight && word < ${wordsPerPixel}u) {
      let base = p * ${n}u + offset * 4u;
      let sums = vec4f(cTile[base], cTile[base + 1u], cTile[base + 2u], cTile[base + 3u]);
      let index = (y * tensorWidth + x) * ${wordsPerPixel}u + word;
      dst[index] = quantize4(vec4i(sums), word, index);
    }
  ` : /* wgsl */ `
    let phase = i % 4u;
    let word = (i / 4u) % ${groupsOfWords}u;
    let c = firstChannel + word * 16u + phase;
    if (x < tensorWidth && y < tensorHeight && c < ${conv.output}u) {
      let base = p * ${n}u + word * 16u + phase;
      var codes = vec4u(0);
      for (var component = 0u; component < 4u; component++) {
        let o = c + component * 4u;
        if (o < ${conv.output}u) {
          codes[component] = quantize(i32(cTile[base + component * 4u]), o, x, y, tensorWidth);
        }
      }
      let outX = x * 2u + phase % 2u;
      let outY = y * 2u + phase / 2u;
      dst[(outY * tensorWidth * 2u + outX) * ${wordsPerPixel}u + c / 16u] = packCodes(codes);
    }
  `;
  const outputs = head === undefined ? groupsOfWords : groupsOfWords * 4;
  const storeBatches = Array.from({ length: height }, (_, batch) => {
    const stores = Array.from({ length: columns * fragments }, (_, i) => {
      const offset = Math.floor(i / fragments) * edge * n + (i % fragments) * edge;
      return store('cTile', `${offset}u`, `sum${batch * columns * fragments + i}`, `${n}u`);
    }).join('\n  ');
    return /* wgsl */ `
  ${batch ? 'workgroupBarrier();' : ''}
  ${stores}
  workgroupBarrier();
  for (var i = lane; i < ${m * outputs}u; i += ${threads}u) {
    let p = i / ${outputs}u;
    let x = firstX + p;
    let y = firstY + ${batch}u;
    ${emit}
  }`;
  }).join('\n  ');
  const body = /* wgsl */ `
  let localIndex = lane;
  let tensorWidth = params.tensorWidth;
  let tensorHeight = params.tensorHeight;
  let firstY = py * ${height}u;
  let firstX = (px / ${panels}u) * ${m}u;
  let firstChannel = (px % ${panels}u) * ${n}u;
  ${accumulators}
  ${chunks}
  ${storeBatches}
`;
  const helpers = /* wgsl */ `
var<workgroup> aTile: array<${component}, ${aWords * 4}>;
var<workgroup> cTile: array<f32, ${m * n}>;
` + e3m4WGSL + quantizeWGSL(conv, options, 'panel', point);
  const bindings = convBindings(conv, input, options, 'matrix');
  if (point) bindings[0].type = 'array<vec4u>';
  bindings.push({ name: 'expanded', value: conv.name + '/matrix', type: `array<${component}, ${panelSize}>` });
  const wgslExtensions = (component === 'f16' ? 'enable f16;\n' : '') + extensions;
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < tileRows; start += rows) {
    const dispatch = convolutionUniform(shape, options, start);
    dispatch.groupPerItem = true;
    dispatch.threads = threads;
    dispatch.extensions = wgslExtensions;
    jobs.push(shader(conv.name, bindings, groups, Math.min(rows, tileRows - start),
      conv.kernel === 1 ? 3 : 2, pixelWork, body, helpers,
      dispatch));
  }
  return jobs;
}
