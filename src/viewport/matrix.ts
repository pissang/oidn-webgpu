import { subgroupMatrixChunkLoop, subgroupMatrixDialect, subgroupMatrixTapLoop } from '../kernels/subgroupMatrix.js';
import type { NativeSubgroupMatrixConfig } from '../nativeUNetCore.js';
import type { ViewportConv } from './model.js';
import { convBindings, convolutionUniform, quantizeWGSL, type ConvOptions, type ConvShape } from './network.js';
import { e3m4WGSL, shader, type ShaderJob } from './shader.js';

const subgroups = 4;
const fragments = 4;
const dispatchWork = 384e6;

function matrixTiles(config: NativeSubgroupMatrixConfig, kernel: number) {
  const edge = config.size;
  const m = edge * subgroups;
  const n = edge * fragments;
  const taps = kernel * kernel;
  const haloWidth = m + kernel - 1;
  const reuseWeights = config.componentType === 'f32' && taps * edge >= m;
  return { m, n, taps, haloWidth, reuseWeights, aElements: haloWidth * kernel * edge, bElements: taps * n * edge };
}

export function viewportMatrixFits(config: NativeSubgroupMatrixConfig, limits: {
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupSizeX: number;
}) {
  const threads = subgroups * config.subgroupSize;
  if (config.resultType !== 'f32' || threads > limits.maxComputeInvocationsPerWorkgroup ||
      threads > limits.maxComputeWorkgroupSizeX) return false;
  const componentBytes = config.componentType === 'f16' ? 2 : 4;
  return [1, 3].every(kernel => {
    const { m, n, reuseWeights, aElements, bElements } = matrixTiles(config, kernel);
    const storage = (aElements + bElements) * componentBytes + (reuseWeights ? 0 : m * n * 4);
    return storage <= limits.maxComputeWorkgroupStorageSize;
  });
}

export function matrixConvJobs(
  conv: ViewportConv, input: string, shape: ConvShape, options: ConvOptions, config: NativeSubgroupMatrixConfig
): ShaderJob[] {
  const { left, right, load, store, multiplyAdd, declare, extensions } = subgroupMatrixDialect(config);
  const edge = config.size;
  const { m, n, taps, haloWidth, reuseWeights, aElements, bElements } = matrixTiles(config, conv.kernel);
  const kWords = edge / 4;
  const inputWords = conv.input / 4;
  const radius = conv.kernel >> 1;
  const component = config.componentType;
  const threads = subgroups * config.subgroupSize;
  const pixelTiles = Math.ceil(shape.width / m);
  const groups = pixelTiles * Math.ceil(conv.output / n);
  const head = options.headChannels;
  const groupsOfWords = head === undefined ? n / 4 : n / 16;
  const wordsPerPixel = Math.ceil((head ?? conv.output) / 4);
  const pixelWork = n * conv.input * taps * m;
  const rows = Math.max(1, Math.floor(dispatchWork / (groups * pixelWork)));

  const accumulators = Array.from({ length: fragments }, (_, i) => declare(`sum${i}`)).join('\n  ');
  const resultTile = reuseWeights ? 'bTile' : 'cTile';
  const aWords = aElements / 4;
  const bWords = bElements / 4;
  const aRead = /* wgsl */ `
      let pixel = i / ${kWords}u;
      let tx = i32(firstX) + i32(pixel % ${haloWidth}u) - ${radius};
      let ty = i32(py) + i32(pixel / ${haloWidth}u) - ${radius};
      var word = 0u;
      if (tx >= 0 && tx < i32(tensorWidth) && ty >= 0 && ty < i32(tensorHeight)) {
        let index = stageChunk * ${kWords}u + i % ${kWords}u;
        word = src[(u32(ty) * tensorWidth + u32(tx)) * ${inputWords}u + index];
      }
      value = vec4<${component}>(unpack4xI8(word ^ 0x80808080u));
  `;
  const bRead = /* wgsl */ `
      let row = i / ${kWords}u;
      let tap = row / ${n}u;
      let o = firstChannel + row % ${n}u;
      if (o < ${conv.output}u) {
        let index = tap * ${inputWords}u + stageChunk * ${kWords}u + i % ${kWords}u;
        value = vec4<${component}>(unpack4xI8(weights[index * ${conv.output}u + o]));
      }
  `;
  const products = Array.from({ length: fragments }, (_, i) => /* wgsl */ `
      sum${i} = ${multiplyAdd}(a, ${load(right, 'bTile', `bTileBase + tap * ${n * edge}u + ${i * edge * edge}u`, `${edge}u`, true)}, sum${i});`).join('');
  const multiply = /* wgsl */ `
      let tile = subgroup * ${edge}u + (tap / ${conv.kernel}u) * ${haloWidth}u + tap % ${conv.kernel}u;
      let a = ${load(left, 'aTile', `aTileBase + tile * ${edge}u`, `${edge}u`)};
      ${products}
  `;
  const multiplyTaps = taps === 1 ? `let tap = 0u; ${multiply}` : subgroupMatrixTapLoop(config, multiply);
  const chunks = subgroupMatrixChunkLoop(inputWords / kWords, [
    { array: 'aTile', vectors: aWords, read: aRead },
    { array: 'bTile', vectors: bWords, read: bRead }
  ], multiplyTaps, threads, `vec4<${component}>`, component, false);
  const stores = Array.from({ length: fragments }, (_, i) =>
    store(resultTile, `subgroup * ${edge * n}u + ${i * edge}u`, `sum${i}`, `${n}u`)).join('\n  ');
  const emit = head === undefined ? /* wgsl */ `
    let word = i % ${groupsOfWords}u;
    let c = firstChannel + word * 4u;
    if (x < tensorWidth && c < ${conv.output}u) {
      let base = p * ${n}u + word * 4u;
      let codes = vec4u(
        quantize(i32(${resultTile}[base]), c, x, py, tensorWidth),
        quantize(i32(${resultTile}[base + 1u]), c + 1u, x, py, tensorWidth),
        quantize(i32(${resultTile}[base + 2u]), c + 2u, x, py, tensorWidth),
        quantize(i32(${resultTile}[base + 3u]), c + 3u, x, py, tensorWidth));
      dst[(py * tensorWidth + x) * ${wordsPerPixel}u + c / 4u] = packCodes(codes);
    }
  ` : /* wgsl */ `
    let phase = i % 4u;
    let word = (i / 4u) % ${groupsOfWords}u;
    let c = firstChannel + word * 16u + phase;
    if (x < tensorWidth && c < ${conv.output}u) {
      let base = p * ${n}u + word * 16u + phase;
      var codes = vec4u(0);
      for (var component = 0u; component < 4u; component++) {
        let o = c + component * 4u;
        if (o < ${conv.output}u) {
          codes[component] = quantize(i32(${resultTile}[base + component * 4u]), o, x, py, tensorWidth);
        }
      }
      let outX = x * 2u + phase % 2u;
      let outY = py * 2u + phase / 2u;
      dst[(outY * tensorWidth * 2u + outX) * ${wordsPerPixel}u + c / 16u] = packCodes(codes);
    }
  `;
  const outputs = head === undefined ? groupsOfWords : groupsOfWords * 4;
  const body = /* wgsl */ `
  let localIndex = lane;
  let tensorWidth = params.tensorWidth;
  let tensorHeight = params.tensorHeight;
  let pixelTiles = (tensorWidth + ${m - 1}u) / ${m}u;
  let firstX = (px % pixelTiles) * ${m}u;
  let firstChannel = (px / pixelTiles) * ${n}u;
  ${accumulators}
  ${chunks}
  ${stores}
  workgroupBarrier();
  for (var i = lane; i < ${m * outputs}u; i += ${threads}u) {
    let p = i / ${outputs}u;
    let x = firstX + p;
    ${emit}
  }
`;
  const helpers = /* wgsl */ `
var<workgroup> aTile: array<${component}, ${aWords * 4}>;
var<workgroup> bTile: array<${component}, ${bWords * 4}>;
${reuseWeights ? '' : `var<workgroup> cTile: array<f32, ${m * n}>;`}
` + e3m4WGSL + quantizeWGSL(conv, options, true);
  const bindings = convBindings(conv, input, options);
  const wgslExtensions = (component === 'f16' ? 'enable f16;\n' : '') + extensions;
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < shape.height; start += rows) {
    const dispatch = convolutionUniform(shape, options, start);
    dispatch.groupPerItem = true;
    dispatch.threads = threads;
    dispatch.subgroup = true;
    dispatch.extensions = wgslExtensions;
    jobs.push(shader(conv.name, bindings, groups, Math.min(rows, shape.height - start),
      conv.kernel === 1 ? 3 : 2, pixelWork, body, helpers,
      dispatch));
  }
  return jobs;
}
