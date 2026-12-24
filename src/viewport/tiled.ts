import { gemmSharedSizes, gemmTile } from '../kernels/gemm.js';
import { dispatchWork } from './matrix.js';
import { directOutputs, winogradCoefficients, winogradTile } from './matrixWeights.js';
import type { ViewportConv } from './model.js';
import { convolutionUniform, panelConstants, quantizeWGSL, type ConvOptions, type ConvShape } from './network.js';
import { e3m4WGSL, read, shader, write, type ShaderJob } from './shader.js';

// Each thread accumulates one vec4 per row. A pointwise workgroup shares
// input over output channels. A spatial workgroup instead splits the
// Winograd coefficients across lanes and shares sums for the inverse.
const gemm = { workgroupSize: [directOutputs / 4, 4], rowsPerThread: 8, sharedLayout: 'linear' } as const;
const { rowsPerThread: rows, tileKBlocks: block, tileM, workgroupX, workgroupY } = gemmTile(gemm);
const sharedInputs = gemmSharedSizes(gemm).input;
const threads = workgroupX * workgroupY;
const words = workgroupX;
export const spatialTiles = rows;
export const spatialThreads = words * winogradCoefficients;
export const spatialWords = spatialThreads * rows;
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export function supportsViewportTiles(limits: {
  maxComputeInvocationsPerWorkgroup: number; maxComputeWorkgroupSizeX: number; maxComputeWorkgroupStorageSize: number
}) {
  return Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX) >= Math.max(threads, spatialThreads)
    && limits.maxComputeWorkgroupStorageSize >= Math.max(sharedInputs * 8, spatialWords * 16);
}

export function tiledPanel(conv: ViewportConv, elements: number) {
  return { ...read('panel', conv.name + '/matrix'), type: `array<vec4h, ${elements / 4}>` };
}

// The operands are small integers even in half storage. Never fold a
// partial sum through f16. Use i32 if the f32 exactness bound fails.
function products(input: (i: number) => string, integer: boolean) {
  const vec = integer ? 'vec4i' : 'vec4f';
  const loads = range(rows).map(i => `let a${i} = ${vec}(${input(i)});`);
  const steps = range(4).map(j => {
    const add = range(rows).map(i => integer
      ? `sum${i} += a${i}[${j}] * b${j};`
      : `sum${i} = fma(vec4f(a${i}[${j}]), b${j}, sum${i});`);
    return `let b${j} = ${vec}(panel[base + k * ${directOutputs}u + ${j * words}u]);
      ${add.join('\n      ')}`;
  });
  return [...loads, ...steps].join('\n      ');
}

function accumulators(integer: boolean) {
  return range(rows).map(i => `var sum${i} = ${integer ? 'vec4i' : 'vec4f'}();`).join('\n  ');
}

export function tiledTransform(conv: ViewportConv, integer: boolean) {
  const input = (i: number) => `patches[p / ${winogradTile}u * ${winogradTile * conv.input / 4}u +
        k / 2u * ${winogradTile * 2}u + (p % ${winogradTile}u + ${i}u) * 2u + k % 2u]`;
  return /* wgsl */ `
  let plane = lane / ${words}u;
  let p = plane * params.height * params.tileWidth + start;
  let local = lane % ${words}u;
  let base = (firstChannel * ${winogradCoefficients}u + plane * ${directOutputs}u) * ${conv.input / 4}u + local;
  ${accumulators(integer)}
  for (var k = 0u; k < ${conv.input / 4}u; k++) {
      ${products(input, integer)}
  }
  let dest = plane * ${rows * words}u + local;
  ${range(rows).map(i => `sums[dest + ${i * words}u] = vec4i(sum${i});`).join('\n  ')}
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
      let value = src[pixel * ${conv.input / 4}u + offset + t % ${block}u];
      sharedInput[t] = vec4h(unpack4xI8(value ^ 0x80808080u));
    }
    workgroupBarrier();
    for (var k = offset; k < offset + ${block}u; k++) {
      ${products(input, false)}
    }
  }`;
}

function pointwiseOutput(conv: ViewportConv, head?: number) {
  const outWords = Math.ceil((head ?? conv.output) / 4);
  const store = range(rows).map(i => {
    const pixel = `let pixel = p + ${i}u;
    if (pixel >= params.tensorWidth * params.tensorHeight) { return; }`;
    if (head === undefined) return `{
    ${pixel}
    let index = pixel * ${outWords}u + word;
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
  let word = px * ${words}u + lane % ${words}u;
  ${head ? 'let phase = word % 4u; let c = word / 4u * 16u + phase;' : 'let c = word * 4u;'}
  if (c >= ${conv.output}u) { return; }
  ${store.join('\n  ')}`;
}

export function pointwiseJobs(conv: ViewportConv, src: string, shape: ConvShape, options: ConvOptions) {
  const panels = Math.ceil(conv.output / directOutputs);
  const bindings = [read('src', src), tiledPanel(conv, panels * directOutputs * conv.input),
    panelConstants(conv, options), write('dst', conv.name + '/out')];
  if (options.residual) bindings.push(read('res', options.residual.value));
  const body = /* wgsl */ `
  ${pointwiseProducts(conv)}
  ${pointwiseOutput(conv, options.headChannels)}`;
  const helpers = `var<workgroup> sharedInput: array<vec4h, ${sharedInputs}>;\n` +
    e3m4WGSL + quantizeWGSL(conv, options, 'panel');
  const count = Math.ceil(shape.width * shape.height / tileM);
  const work = tileM * directOutputs * conv.input;
  const chunk = Math.max(1, Math.floor(dispatchWork / (work * panels)));
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < count; start += chunk) {
    const dispatch = convolutionUniform(shape, options, start);
    jobs.push(shader(conv.name, bindings, panels, Math.min(chunk, count - start), 3, work, body, helpers,
      { ...dispatch, groupPerItem: true, threads, extensions: 'enable f16;' }));
  }
  return jobs;
}
