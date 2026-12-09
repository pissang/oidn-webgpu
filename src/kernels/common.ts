// Shared WGSL fragments, workgroup constants and channel-block helpers of the kernel generators.
import type { NativeUNetPrecision } from '../nativeUNetCore.js';
import type { Conv2DNodeSpec } from '../modelSpec.js';

export const WORKGROUP_SIZE = 8;
export const TILED_CONV_K_BLOCKS = 8;
export const SPATIAL_CONV_WORKGROUP = 8;
export const SPATIAL_CONV_PATCH = SPATIAL_CONV_WORKGROUP + 2;

export function roundUp(value: number, alignment: number) {
  return Math.ceil(value / alignment) * alignment;
}

export function blocksForChannels(channels: number) {
  return Math.ceil(channels / 4);
}

export function storageVecType(precision: NativeUNetPrecision) {
  return precision === 'fp16' ? 'vec4<f16>' : 'vec4<f32>';
}

export function shaderPreamble(precision: NativeUNetPrecision) {
  return precision === 'fp16' ? 'enable f16;\n' : '';
}

export function storeExpression(
  expression: string,
  outputPrecision: NativeUNetPrecision
) {
  return outputPrecision === 'fp16'
    ? `vec4<f16>(${expression})`
    : expression;
}

export function activationExpression(
  expression: string,
  activation: Conv2DNodeSpec['activation']
) {
  return activation === 'relu'
    ? `max(${expression}, vec4<f32>(0.0))`
    : expression;
}

export function accumulationCode(
  inputExpression: string,
  weightBase: string,
  precision: NativeUNetPrecision
) {
  if (precision === 'fp32') {
    return /* wgsl */ `
let inputValue = vec4<f32>(${inputExpression});
let weightBase = ${weightBase};
acc = fma(vec4<f32>(weights[weightBase]), vec4<f32>(inputValue.x), acc);
acc = fma(vec4<f32>(weights[weightBase + 1u]), vec4<f32>(inputValue.y), acc);
acc = fma(vec4<f32>(weights[weightBase + 2u]), vec4<f32>(inputValue.z), acc);
acc = fma(vec4<f32>(weights[weightBase + 3u]), vec4<f32>(inputValue.w), acc);
`;
  }
  return /* wgsl */ `
let inputValue = vec4<f16>(${inputExpression});
let weightBase = ${weightBase};
var partial = vec4<f16>(0.0h);
partial = fma(weights[weightBase], vec4<f16>(inputValue.x), partial);
partial = fma(weights[weightBase + 1u], vec4<f16>(inputValue.y), partial);
partial = fma(weights[weightBase + 2u], vec4<f16>(inputValue.z), partial);
partial = fma(weights[weightBase + 3u], vec4<f16>(inputValue.w), partial);
acc += vec4<f32>(partial);
`;
}

export function subgroupAccumulationCode(
  inputExpression: string,
  weightBase: string,
  precision: NativeUNetPrecision
) {
  const inputType = precision === 'fp16' ? 'vec4<f16>' : 'vec4<f32>';
  const accumulator = precision === 'fp16'
    ? `var partial = vec4<f16>(0.0h);
partial = fma(subgroupBroadcast(weights[weightBase], 0u), ${inputType}(inputValue.x), partial);
partial = fma(subgroupBroadcast(weights[weightBase + 1u], 0u), ${inputType}(inputValue.y), partial);
partial = fma(subgroupBroadcast(weights[weightBase + 2u], 0u), ${inputType}(inputValue.z), partial);
partial = fma(subgroupBroadcast(weights[weightBase + 3u], 0u), ${inputType}(inputValue.w), partial);
acc += vec4<f32>(partial);`
    : `acc = fma(subgroupBroadcast(weights[weightBase], 0u), vec4<f32>(inputValue.x), acc);
acc = fma(subgroupBroadcast(weights[weightBase + 1u], 0u), vec4<f32>(inputValue.y), acc);
acc = fma(subgroupBroadcast(weights[weightBase + 2u], 0u), vec4<f32>(inputValue.z), acc);
acc = fma(subgroupBroadcast(weights[weightBase + 3u], 0u), vec4<f32>(inputValue.w), acc);`;
  return /* wgsl */ `
let inputValue = ${inputType}(${inputExpression});
let weightBase = ${weightBase};
${accumulator}
`;
}

// Sub-pixel decomposition of a 3x3 convolution of a 2x nearest-upsampled
// source: along each axis, output phase p reads two source pixels at offsets
// SUBPIXEL_OFFSETS[p] with the 3x3 weight rows SUBPIXEL_TAPS[p][d] summed.
export const SUBPIXEL_OFFSETS: readonly (readonly number[])[] = [[-1, 0], [0, 1]];
export const SUBPIXEL_TAPS: readonly (readonly (readonly number[])[])[] = [[[0], [1, 2]], [[0, 1], [2]]];

/** Upsampled-source weight matrices per chunk: 4 phases x 2x2 taps. */
export const SUBPIXEL_MATRICES = 16;
