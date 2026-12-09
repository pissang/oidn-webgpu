// Browser-only FP16 spatial-quad convolution and decoder generators.
import { SUBPIXEL_MATRICES, TILED_CONV_K_BLOCKS } from './common.js';
import { inputAccess, inputRow, type KernelLayout, outputRow, rowParams } from './layout.js';

export const QUAD_TILE_WIDTH = 16;
export const QUAD_TILE_HEIGHT = 8;
const QUAD_PATCH_WIDTH = QUAD_TILE_WIDTH + 2;
export const QUAD_INPUT_BLOCKS = TILED_CONV_K_BLOCKS;
export const QUAD_OUTPUT_BLOCKS = 8;
export const QUAD_OUTPUT_PAIRS = QUAD_OUTPUT_BLOCKS / 2;

export function quadHaloBytes(inputBlocks: number, tileHeight: number) {
  return QUAD_PATCH_WIDTH * (tileHeight + 2) * (inputBlocks + 1) * 8;
}

/**
 * Four neighboring pixels reuse each output-major weight load. Keep the
 * FP16 dot partials and FP32 folds used by GEMM (eight input blocks per fold).
 */
export function createQuadConvShader(inputBlocks: number, pool: boolean, tileHeight: number, layout?: KernelLayout) {
  const outputBlocks = QUAD_OUTPUT_BLOCKS;
  const outputPairs = QUAD_OUTPUT_PAIRS;
  const workgroupThreads = QUAD_TILE_WIDTH * tileHeight / 4 * outputPairs;
  const patchPixels = QUAD_PATCH_WIDTH * (tileHeight + 2);
  // Padding separates neighboring quads' shared memory accesses.
  const patchStride = inputBlocks + 1;
  const chunks = inputBlocks / QUAD_INPUT_BLOCKS;
  const quads = [0, 1, 2, 3];
  const blocks = [0, 1];
  const lanes = ['x', 'y', 'z', 'w'];
  const accumulators = blocks.flatMap((block) => quads.map((quad) =>
    `var acc${block}${quad} = bias[outputBlock + ${block}u];`
  )).join('\n  ');
  const partials = blocks.flatMap((block) => quads.map((quad) =>
    `var partial${block}${quad} = vec4<f16>(0.0h);`
  )).join('\n      ');
  const inputs = quads.map((quad) =>
    `let v${quad} = halo[patchBase + ${(quad % 2 + Math.floor(quad / 2) * QUAD_PATCH_WIDTH) * patchStride}u];`
  ).join('\n        ');
  const products = blocks.map((block) =>
    `let weightBase${block} = ((outputBlock + ${block}u) * ${9 * inputBlocks}u + tap * ${inputBlocks}u + chunk * ${QUAD_INPUT_BLOCKS}u + b) * 4u;
        ` +
    lanes.map((lane, index) =>
      `let w${block}${index} = weights[weightBase${block} + ${index}u];
        ` +
      quads.map((quad) =>
        `partial${block}${quad} = fma(w${block}${index}, vec4<f16>(v${quad}.${lane}), partial${block}${quad});`
      ).join('\n        ')
    ).join('\n        ')
  ).join('\n        ');
  const folds = blocks.flatMap((block) => quads.map((quad) =>
    `acc${block}${quad} += vec4f(partial${block}${quad});`
  )).join('\n      ');
  const rows = layout?.rows !== undefined;
  const inBounds = (position: string) => rows
    ? `${position}.y >= params.firstRow && ${position}.y < params.endRow`
    : `${position}.y < params.outputHeight`;
  const tileOrigin = rows ? ` + vec2u(0u, ${pool ? 'params.firstRow * 2u' : '(params.firstRow & ~1u)'})` : '';
  const stores = pool
    ? /* wgsl */ `
  let position = origin / 2u;
  if (position.x < params.outputWidth && ${inBounds('position')}) {
    let index = (${outputRow(layout, 'position.y')} * params.outputWidth + position.x) * ${outputBlocks}u + outputBlock;
    let right = origin.x + 1u < params.inputWidth;
    let bottom = origin.y + 1u < params.inputHeight;
    ${blocks.map((b) => `outputData[index + ${b}u] = vec4<f16>(max(max(max(acc${b}0, vec4f(0.0)),
      select(vec4f(0.0), acc${b}1, right)), max(select(vec4f(0.0), acc${b}2, bottom),
      select(vec4f(0.0), acc${b}3, right && bottom))));`).join('\n    ')}
  }`
    : quads.map((quad) => /* wgsl */ `
  let position${quad} = origin + vec2u(${quad % 2}u, ${Math.floor(quad / 2)}u);
  if (position${quad}.x < params.outputWidth && ${inBounds(`position${quad}`)}) {
    let index = (${outputRow(layout, `position${quad}.y`)} * params.outputWidth + position${quad}.x) * ${outputBlocks}u + outputBlock;
    ${blocks.map((b) => `outputData[index + ${b}u] = vec4<f16>(max(acc${b}${quad}, vec4f(0.0)));`).join('\n    ')}
  }`).join('');

  return /* wgsl */ `enable f16;
struct Params {${rowParams(layout)}
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> inputData: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> outputData: array<vec4<f16>>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> halo: array<vec4<f16>, ${patchPixels * patchStride}>;

@compute @workgroup_size(${QUAD_TILE_WIDTH / 2}, ${tileHeight / 2}, ${outputPairs})
fn main(
  @builtin(local_invocation_id) localId: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) groupId: vec3u,
) {
  let tile = groupId.xy * vec2u(${QUAD_TILE_WIDTH}u, ${tileHeight}u)${tileOrigin};
  let localOrigin = localId.xy * 2u;
  let origin = tile + localOrigin;
  let outputBlock = localId.z * 2u;
  ${accumulators}
  for (var i = localIndex; i < ${patchPixels * inputBlocks}u; i += ${workgroupThreads}u) {
    let pixel = i / ${inputBlocks}u;
    let channel = i % ${inputBlocks}u;
    let xy = vec2i(tile + vec2u(pixel % ${QUAD_PATCH_WIDTH}u, pixel / ${QUAD_PATCH_WIDTH}u)) - vec2i(1);
    var value = vec4<f16>(0.0h);
    if (all(xy >= vec2i(0)) && xy.x < i32(params.inputWidth) && xy.y < i32(params.inputHeight)) {
      let offset = (${inputRow(layout, 'u32(xy.y)')} * params.inputWidth + u32(xy.x)) * ${inputBlocks}u;
      value = inputData[offset + channel];
    }
    halo[pixel * ${patchStride}u + channel] = value;
  }
  workgroupBarrier();
  for (var tap = 0u; tap < 9u; tap++) {
    let tapPosition = localOrigin + vec2u(tap % 3u, tap / 3u);
    let patchStart = (tapPosition.y * ${QUAD_PATCH_WIDTH}u + tapPosition.x) * ${patchStride}u;
    for (var chunk = 0u; chunk < ${chunks}u; chunk++) {
      ${partials}
      for (var b = 0u; b < ${QUAD_INPUT_BLOCKS}u; b++) {
        let patchBase = patchStart + chunk * ${QUAD_INPUT_BLOCKS}u + b;
        ${inputs}
        ${products}
      }
      ${folds}
    }
  }
  ${stores}
}
`;
}

/** Stages the quarter-resolution source and the full-resolution skip separately. */
export function createQuadDecoderShader(skipBlocks: number, upBlocks: number, layout?: KernelLayout) {
  const outputBlocks = QUAD_OUTPUT_BLOCKS;
  const upWidth = QUAD_TILE_WIDTH / 2 + 2;
  const upHeight = QUAD_TILE_HEIGHT / 2 + 2;
  const skipWidth = QUAD_PATCH_WIDTH;
  const skipHeight = QUAD_TILE_HEIGHT + 2;
  const threads = QUAD_TILE_WIDTH * QUAD_TILE_HEIGHT / 4 * QUAD_OUTPUT_PAIRS;
  const phases = [0, 1, 2, 3];
  const blocks = [0, 1];
  const lanes = ['x', 'y', 'z', 'w'];
  const skipStride = skipBlocks + 1;
  const upStride = upBlocks + 1;
  const load = (up: boolean) => {
    const width = up ? upWidth : skipWidth;
    const height = up ? upHeight : skipHeight;
    const blocks = up ? upBlocks : skipBlocks;
    const stride = up ? upStride : skipStride;
    const input = up ? 'up' : 'skip';
    const out = up ? 'upHalo' : 'skipHalo';
    return `
      for (var i = localIndex; i < ${width * height * blocks}u; i += ${threads}u) {
        let pixel = i / ${blocks}u;
        let block = i % ${blocks}u;
        let xy = vec2i(tile${up ? ' / 2u' : ''} + vec2u(pixel % ${width}u, pixel / ${width}u)) - vec2i(1);
        var v = vec4<f16>(0.0h);
        if (all(xy >= vec2i(0)) && xy.x < i32(params.${input}Width) && xy.y < i32(params.${input}Height)) {
          v = ${input}Input[(${inputRow(layout, 'u32(xy.y)', up ? 0 : 1)} * params.${input}Width + u32(xy.x)) * ${blocks}u + block];
        }
        ${out}[pixel * ${stride}u + block] = v;
      }`;
  };
  // Keep the original subpixel GEMM's four phase-specific upsampling weights
  // and reduction order. The skip weights are shared across the quad.
  const reduce = (up: boolean) => {
    const inBlocks = up ? upBlocks : skipBlocks;
    const totalK = (up ? 4 : 9) * inBlocks;
    const phaseStride = 4 * upBlocks * outputBlocks * 4;
    const weightOffset = up ? 0 : SUBPIXEL_MATRICES * upBlocks * outputBlocks * 4;
    const offsets = phases.map((p) => {
      const x = p % 2;
      const y = Math.floor(p / 2);
      return up
        ? `let v${p} = upHalo[((localId.y + tap / 2u + ${y}u) * ${upWidth}u + localId.x + tap % 2u + ${x}u) * ${upStride}u + channel];`
        : `let v${p} = skipHalo[((localId.y * 2u + tap / 3u + ${y}u) * ${skipWidth}u + localId.x * 2u + tap % 3u + ${x}u) * ${skipStride}u + channel];`;
    }).join('\n        ');
    const multiply = blocks.map((b) => lanes.map((lane, l) => {
      const base = `weightBase${b}`;
      const statements = phases.map((phase) => {
        const weight = up ? `weights[${base} + ${l + phase * phaseStride}u]` : `w${b}${l}`;
        return `partial${b}${phase} = fma(${weight}, vec4<f16>(v${phase}.${lane}), partial${b}${phase});`;
      }).join('\n        ');
      return up ? statements : `let w${b}${l} = weights[${base} + ${l}u];\n        ${statements}`;
    }).join('\n        ')).join('\n        ');
    return `
      for (var kBase = 0u; kBase < ${totalK}u; kBase += ${TILED_CONV_K_BLOCKS}u) {
        ${blocks.flatMap((b) => phases.map((p) => `var partial${b}${p} = vec4<f16>(0.0h);`)).join('\n        ')}
        for (var k = kBase; k < min(kBase + ${TILED_CONV_K_BLOCKS}u, ${totalK}u); k++) {
          let tap = k / ${inBlocks}u;
          let channel = k % ${inBlocks}u;
          ${offsets}
          let weightBase0 = (k * ${outputBlocks}u + outputBlock) * 4u + ${weightOffset}u;
          let weightBase1 = weightBase0 + 4u;
          ${multiply}
        }
        ${blocks.flatMap((b) => phases.map((p) => `acc${b}${p} += vec4f(partial${b}${p});`)).join('\n        ')}
      }`;
  };
  const rows = layout?.rows !== undefined;
  const stores = phases.map((p) => `
    let p${p} = xy + vec2u(${p % 2}u, ${Math.floor(p / 2)}u);
    if (p${p}.x < params.outputWidth && ${rows ? `p${p}.y >= params.firstRow && p${p}.y < params.endRow` : `p${p}.y < params.outputHeight`}) {
      let dst = (${outputRow(layout, `p${p}.y`)} * params.outputWidth + p${p}.x) * ${outputBlocks}u + outputBlock;
      ${blocks.map((b) => `outData[dst + ${b}u] = vec4<f16>(max(acc${b}${p}, vec4f(0.0)));`).join('\n      ')}
    }`).join('');
  return /* wgsl */ `enable f16;
struct Params {${rowParams(layout)}
  outputWidth: u32, outputHeight: u32, outputBlocks: u32, inputBlocks: u32,
  upWidth: u32, upHeight: u32, skipWidth: u32, skipHeight: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> upInput: array<vec4<f16>>;
@group(0) @binding(1) var<storage, ${inputAccess(layout)}> skipInput: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> outData: array<vec4<f16>>;
@group(0) @binding(5) var<uniform> params: Params;
var<workgroup> upHalo: array<vec4<f16>, ${upWidth * upHeight * upStride}>;
var<workgroup> skipHalo: array<vec4<f16>, ${skipWidth * skipHeight * skipStride}>;
@compute @workgroup_size(${QUAD_TILE_WIDTH / 2}, ${QUAD_TILE_HEIGHT / 2}, ${outputBlocks / 2})
fn main(@builtin(local_invocation_id) localId: vec3u, @builtin(local_invocation_index) localIndex: u32,
        @builtin(workgroup_id) groupId: vec3u) {
  let tile = groupId.xy * vec2u(${QUAD_TILE_WIDTH}u, ${QUAD_TILE_HEIGHT}u)${rows ? ' + vec2u(0u, (params.firstRow & ~1u))' : ''};
  let xy = tile + localId.xy * 2u;
  let outputBlock = 2u * localId.z;
  ${load(true)}
  ${load(false)}
  workgroupBarrier();
  ${blocks.flatMap((b) => phases.map((p) => `var acc${b}${p} = bias[outputBlock + ${b}u];`)).join('\n  ')}
  ${reduce(true)}
  ${reduce(false)}
  ${stores}
}`;
}
