import { gemmSharedSizes, gemmTile } from '../kernels/gemm.js';
import { matrixPass } from './matrix.js';
import { directOutputs, winogradCoefficients, winogradEdge, winogradTile, type ViewportMatrix } from './matrixWeights.js';
import type { ViewportConv } from './model.js';
import { convolutionUniform, panelConstants, panelValuesWGSL, quantizeWGSL, type ConvOptions, type ConvShape } from './network.js';
import { dispatchSpan, e3m4WGSL, read, shader, write, type ShaderJob } from './shader.js';

// Each thread accumulates one vec4 per row. A pointwise workgroup shares
// input over output channels. A spatial workgroup instead splits the
// Winograd coefficients across lanes and shares sums for the inverse.
const gemm = { workgroupSize: [directOutputs / 4, 4], rowsPerThread: 8, sharedLayout: 'linear' } as const;
const { rowsPerThread: rows, tileKBlocks: block, tileM, workgroupX, workgroupY } = gemmTile(gemm);
const sharedInputs = gemmSharedSizes(gemm).input;
const threads = workgroupX * workgroupY;
const words = workgroupX;
export const patchWords = winogradEdge / 4;
export const spatialTiles = rows;
export const spatialThreads = words * winogradCoefficients;
export const spatialWords = spatialThreads * rows;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

interface TileLimits {
  maxStorageBuffersPerShaderStage: number;
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupSizeX: number;
}

export function supportsViewportTiles(limits: TileLimits) {
  // Separate projection needs input, weights, constants, residual and output.
  return limits.maxStorageBuffersPerShaderStage >= 5
    && Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX) >= Math.max(threads, spatialThreads)
    && limits.maxComputeWorkgroupStorageSize >= Math.max(sharedInputs * 8, spatialWords * 16);
}

export function tiledPanel(conv: ViewportConv, elements: number) {
  return { ...read('panel', conv.name + '/matrix'), type: `array<vec4h, ${elements / 4}>` };
}

// The operands are small integers even in half storage. Never fold a
// partial sum through f16. Use i32 if the f32 exactness bound fails.
function products(
  input: (i: number) => string, integer: boolean, count: number = rows, panel: 'panel' | 'expandPanel' = 'panel'
) {
  const vec = integer ? 'vec4i' : 'vec4f';
  const loads = range(count).map(i => `let a${i} = ${vec}(${input(i)});`);
  const steps = range(4).map(j => {
    const add = range(count).map(i => integer
      ? `sum${i} += a${i}[${j}] * b${j};`
      : `sum${i} = fma(vec4f(a${i}[${j}]), b${j}, sum${i});`);
    return `let b${j} = ${vec}(${panel}[base + k * ${directOutputs}u + ${j * words}u]);
      ${add.join('\n      ')}`;
  });
  return [...loads, ...steps].join('\n      ');
}

// Each step consumes four input channels. Keep the additions in channel
// order and only advance the loop after the whole group of steps.
function productSteps(steps: number, body: string) {
  return range(steps).map(i => /* wgsl */ `{
      let k = groupIndex * ${steps}u + ${i}u;
      ${body}
    }`).join('\n    ');
}

function accumulators(integer: boolean, count: number = rows) {
  return range(count).map(i => `var sum${i} = ${integer ? 'vec4i' : 'vec4f'}();`).join('\n  ');
}

// The compact path aliases the inverse scratch as pairs of i32 words
// during the forward transform. One lane writes one vec4h per plane.
// Choose a divisor so every stage has the same bounds, including 96-channel inputs.
export function transformDepth(input: number) {
  const blocks = input / 4;
  const capacity = Math.min(spatialThreads, spatialWords * 2 / winogradCoefficients);
  let depth = Math.min(blocks, Math.floor(capacity / spatialTiles));
  while (blocks % depth !== 0) depth--;
  return depth;
}

interface LocalPatch {
  body: string;
  depth: number;
}

function spatialProducts(input: number, integer: boolean, patch?: LocalPatch) {
  if (patch) {
    const { depth, body } = patch;
    const load = (i: number) => `unpackPatch(sums[plane * ${depth * rows}u + ${i * depth}u + k - offset])`;
    return /* wgsl */ `
  for (var offset = 0u; offset < ${input / 4}u; offset += ${depth}u) {
    ${body}
    workgroupBarrier();
    for (var k = offset; k < offset + ${depth}u; k++) {
      ${products(load, integer)}
    }
    workgroupBarrier();
  }`;
  }
  // The stripe already stores two consecutive vec4h values per tile.
  // Reuse each tile index across both products.
  const load = (i: number) => `patches[patchBase + ${i}u][k % ${patchWords}u]`;
  return /* wgsl */ `
  let p = plane * params.height * params.tileWidth + start;
  let begin = p / ${winogradTile}u * ${winogradTile * input / winogradEdge}u + p % ${winogradTile}u;
  for (var groupIndex = 0u; groupIndex < ${input / winogradEdge}u; groupIndex++) {
    let patchBase = begin + groupIndex * ${winogradTile}u;
    ${productSteps(patchWords, products(load, integer))}
  }`;
}

export function tiledTransform(conv: ViewportConv, integer: boolean, patch?: LocalPatch) {
  const stores = range(rows).map(i => {
    const index = i * words;
    return patch ? `sums[dest * 2u + ${index * 2}u] = vec2i(sum${i}.xy);
  sums[dest * 2u + ${index * 2 + 1}u] = vec2i(sum${i}.zw);`
      : `sums[dest + ${index}u] = vec4i(sum${i});`;
  });
  return /* wgsl */ `
  let plane = lane / ${words}u;
  let local = lane % ${words}u;
  let base = (firstChannel * ${winogradCoefficients}u + plane * ${directOutputs}u) * ${conv.input / 4}u + local;
  ${accumulators(integer)}
  ${spatialProducts(conv.input, integer, patch)}
  let dest = plane * ${rows * words}u + local;
  ${stores.join('\n  ')}
  workgroupBarrier();`;
}

function pointwiseProducts(conv: ViewportConv) {
  const input = (i: number) => `sharedInput[(rowBase + ${i}u) * ${block}u + k - offset]`;
  return /* wgsl */ `
  let rowBase = lane / ${words}u * ${rows}u;
  let p = py * ${tileM}u + rowBase;
  let base = px * ${words * conv.input}u + lane % ${words}u;
  ${accumulators(false)}
  for (var offset = 0u; offset < ${conv.input / 4}u; offset += ${block}u) {
    workgroupBarrier();
    for (var t = lane; t < ${sharedInputs}u; t += ${threads}u) {
      let pixel = min(py * ${tileM}u + t / ${block}u, params.tensorWidth * params.tensorHeight - 1u);
      let value = src[(pixel - params.inputBase) * ${conv.input / 4}u + offset + t % ${block}u];
      sharedInput[t] = vec4h(unpack4xI8(value ^ 0x80808080u));
    }
    workgroupBarrier();
    for (var k = offset; k < offset + ${block}u; k++) {
      ${products(input, false)}
    }
  }`;
}

function pointwiseOutput(conv: ViewportConv, head?: number, count: number = rows) {
  const outWords = Math.ceil((head ?? conv.output) / 4);
  const store = range(count).map(i => {
    const pixel = `let pixel = p + ${i}u;
    if (pixel >= params.tensorWidth * params.tensorHeight) { return; }`;
    if (head === undefined) return `{
    ${pixel}
    let index = (pixel - params.outputBase) * ${outWords}u + word;
    dst[index] = quantize4(vec4i(sum${i}), word, index);
  }`;
    const lanes = range(4).map(j => {
      const o = `c + ${j * 4}u`;
      const code = `codes[${j}] = quantize(i32(sum${i}[${j}]), ${o}, x, y, params.tensorWidth);`;
      return head % 4 && j >= head % 4 ? `if (${o} < ${conv.output}u) { ${code} }` : code;
    });
    return `{
    ${pixel}
    let x = pixel % params.tensorWidth;
    let y = pixel / params.tensorWidth;
    var codes = vec4u();
    ${lanes.join('\n    ')}
    let dest = ((y * 2u + phase / 2u) * params.tensorWidth * 2u + x * 2u + phase % 2u) * ${outWords}u + c / 16u;
    dst[dest] = packCodes(codes);
  }`;
  });
  return /* wgsl */ `
  ${head ? 'let phase = word % 4u; let c = word / 4u * 16u + phase;' : 'let c = word * 4u;'}
  if (c >= ${conv.output}u) { return; }
  ${store.join('\n  ')}`;
}

// Each lane expands eight pixels, then projects four. A workgroup covers
// all channels of the same pixels in both steps, including padded head words.
const fusedPixels = rows * 2;
const pointwiseSteps = 4;
const projectRows = 4; // one complete 2x2 pooling footprint

function panelCount(conv: ViewportConv) {
  return Math.ceil(conv.output / directOutputs);
}

export interface Expansion {
  conv: ViewportConv;
  fusedThreads: number;
  pool: boolean;
}

export function planExpansion(
  expand: ViewportConv, consumer: ViewportConv, pool: boolean, limits: TileLimits
): Expansion {
  const lanes = fusedPixels / rows * (expand.output / 4);
  const outputWords = panelCount(consumer) * words;
  const storage = fusedPixels * (expand.input + expand.output) * 2;
  // Input, output, and a panel plus constants per convolution.
  const fits = limits.maxStorageBuffersPerShaderStage >= 6 && storage <= limits.maxComputeWorkgroupStorageSize &&
    lanes <= Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX) &&
    lanes === fusedPixels / projectRows * outputWords && expand.output % directOutputs === 0 &&
    expand.output === consumer.input && (!pool || consumer.output === outputWords * 4);
  return { conv: expand, fusedThreads: fits ? lanes : 0, pool: fits && pool };
}

// For pooled projections, consecutive groups of four local pixels are
// 2x2 blocks. Map both the expansion input and residual to the same block.
const poolMapping = /* wgsl */ `
fn sourcePixel(i: u32) -> u32 {
  let halfWidth = params.tensorWidth / 2u;
  let tile = i / 4u;
  return (tile / halfWidth * 2u + (i / 2u) % 2u) * params.tensorWidth + (tile % halfWidth) * 2u + i % 2u;
}`;

function pooledOutput(outputWords: number) {
  const offsets = ['0u', '1u', 'params.tensorWidth', 'params.tensorWidth + 1u'];
  const values = offsets.map((offset, i) =>
    `let v${i} = panelValue(vec4i(sum${i}), word, (origin + ${offset}) * ${outputWords}u + word);`);
  return /* wgsl */ `
    let dest = p / 4u;
    if (dest >= params.tensorWidth * params.tensorHeight / 4u) { return; }
    let origin = sourcePixel(p);
    ${values.join('\n    ')}
    dst[dest * ${outputWords}u + word] = pack4xU8(vec4u(max(max(v0, v1), max(v2, v3))));`;
}

function fusedStage(conv: ViewportConv, stage: 'expand' | 'project' | 'pool', head?: number) {
  const first = stage === 'expand';
  const count = first ? rows : projectRows;
  const outputWords = panelCount(conv) * words;
  const inputWords = conv.input / 4;
  const steps = inputWords % pointwiseSteps === 0 ? pointwiseSteps : 1;
  const input = first ? 'sharedInput' : 'hidden';
  const load = (i: number) => `${input}[(rowBase + ${i}u) * ${inputWords}u + k]`;
  // Reapply the byte quantization between layers. The centered codes
  // are exact in half storage and need no intermediate packing.
  const store = first ? range(count).map(i =>
    `hidden[(rowBase + ${i}u) * ${outputWords}u + word] = vec4h(expandValue(vec4i(sum${i}), word, 0u)) - vec4h(128);`
  ).join('\n    ') : stage === 'pool' ? pooledOutput(outputWords) : pointwiseOutput(conv, head, count);
  return /* wgsl */ `{
    let word = lane % ${outputWords}u;
    let rowBase = lane / ${outputWords}u * ${count}u;
    let p = py * ${fusedPixels}u + rowBase;
    let base = word / ${words}u * ${words * conv.input}u + word % ${words}u;
    ${accumulators(false, count)}
    for (var groupIndex = 0u; groupIndex < ${inputWords / steps}u; groupIndex++) {
      ${productSteps(steps, products(load, false, count, first ? 'expandPanel' : 'panel'))}
    }
    ${store}
  }`;
}

function fusedPass(conv: ViewportConv, src: string, options: ConvOptions, expansion: Expansion) {
  const { conv: expand, fusedThreads, pool } = expansion;
  const panels = panelCount(conv);
  const source = options.residual ? 'res' : 'src';
  const bindings = [read(source, src),
    { ...tiledPanel(expand, expand.output * expand.input), name: 'expandPanel' },
    { ...panelConstants(expand, { dot: options.dot }), name: 'expandWeights' },
    tiledPanel(conv, panels * directOutputs * conv.input), panelConstants(conv, options), write('dst', conv.name + '/out')];
  const inputWords = expand.input / 4;
  const size = fusedPixels * inputWords;
  const body = /* wgsl */ `
  for (var t = lane; t < ${size}u; t += ${fusedThreads}u) {
    let pixel = min(py * ${fusedPixels}u + t / ${inputWords}u, params.tensorWidth * params.tensorHeight - 1u);
    let index = ${pool ? 'sourcePixel(pixel)' : 'pixel'} * ${inputWords}u + t % ${inputWords}u;
    sharedInput[t] = vec4h(unpack4xI8(${source}[index] ^ 0x80808080u));
  }
  workgroupBarrier();
  ${fusedStage(expand, 'expand')}
  workgroupBarrier();
  ${fusedStage(conv, pool ? 'pool' : 'project', options.headChannels)}`;
  const helpers = /* wgsl */ `
var<workgroup> sharedInput: array<vec4h, ${size}>;
var<workgroup> hidden: array<vec4h, ${fusedPixels * conv.input / 4}>;
${pool ? poolMapping : ''}
${panelValuesWGSL(expand, 'expand')}
${options.headChannels ? e3m4WGSL : ''}
${quantizeWGSL(conv, options, 'panel')}`;
  const work = fusedPixels * (expand.output * expand.input + panels * directOutputs * conv.input);
  return {
    conv, options, bindings, groups: 1, pixelsPerRow: fusedPixels, work, body, helpers,
    threads: fusedThreads, extensions: 'enable f16;'
  };
}

function pointwisePass(conv: ViewportConv, src: string, options: ConvOptions) {
  const panels = panelCount(conv);
  const bindings = [read('src', src), tiledPanel(conv, panels * directOutputs * conv.input),
    panelConstants(conv, options), write('dst', conv.name + '/out')];
  if (options.residual) bindings.push(read('res', options.residual.value));
  const body = /* wgsl */ `
  ${pointwiseProducts(conv)}
  let word = px * ${words}u + lane % ${words}u;
  ${pointwiseOutput(conv, options.headChannels)}`;
  const helpers = `var<workgroup> sharedInput: array<vec4h, ${sharedInputs}>;\n` +
    (options.headChannels ? e3m4WGSL : '') + quantizeWGSL(conv, options, 'panel');
  const work = tileM * directOutputs * conv.input;
  return {
    conv, options, bindings, groups: panels, pixelsPerRow: tileM, work, body, helpers, threads, extensions: 'enable f16;'
  };
}

// If a pair cannot share a workgroup, keep one dispatch of expanded
// codes live. Residual and head indices always address the full region.
export function directJobs(
  conv: ViewportConv, src: string, shape: ConvShape, options: ConvOptions,
  allocate: (name: string, bytes: number) => void, matrix?: ViewportMatrix, expansion?: Expansion
) {
  const fused = expansion && expansion.fusedThreads > 0;
  const expand = fused ? undefined : expansion?.conv;
  const input = expand ? expand.name + '/out' : src;
  const makePass = (layer: ViewportConv, source: string, settings: ConvOptions) => matrix
    ? matrixPass(layer, source, shape, settings, matrix)
    : pointwisePass(layer, source, settings);
  const passes = fused ? [fusedPass(conv, src, options, expansion)] : [makePass(conv, input, options)];
  if (expand) passes.unshift(makePass(expand, src, { dot: options.dot }));
  const pixels = shape.width * shape.height;
  const { pixelsPerRow } = passes[0];
  const count = Math.ceil(pixels / pixelsPerRow);
  const workPerRow = passes.reduce((max, pass) => Math.max(max, pass.work * pass.groups), 0);
  const chunk = dispatchSpan(count, workPerRow);
  if (expand) allocate(input, Math.min(pixels, chunk * pixelsPerRow) * expand.output);
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < count; start += chunk) {
    for (const pass of passes) {
      const dispatch = convolutionUniform(shape, pass.options, start);
      dispatch.words!.inputBase = expand && pass.conv !== expand ? start * pixelsPerRow : 0;
      dispatch.words!.outputBase = pass.conv === expand ? start * pixelsPerRow : 0;
      jobs.push(shader(pass.conv.name, pass.bindings, pass.groups, Math.min(chunk, count - start),
        pass.conv.kernel === 1 ? 3 : 2, pass.work, pass.body, pass.helpers,
        { ...dispatch, groupPerItem: true, threads: pass.threads, extensions: pass.extensions }));
    }
  }
  return jobs;
}
