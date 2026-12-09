// WGSL generators for direct, subgroup and spatial convolutions and for max pooling.
import type { NativeUNetPrecision } from '../nativeUNetCore.js';
import type { Conv2DNodeSpec } from '../modelSpec.js';
import { inputAccess, inputRow, type KernelLayout, outputRow, rowParams } from './layout.js';
import {
  accumulationCode,
  activationExpression,
  shaderPreamble,
  SPATIAL_CONV_PATCH,
  SPATIAL_CONV_WORKGROUP,
  storageVecType,
  storeExpression,
  subgroupAccumulationCode,
  WORKGROUP_SIZE
} from './common.js';

export function createConvShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  inputBlocks: number,
  outputBlocks: number,
  layout?: KernelLayout
) {
  const inputType = storageVecType(precision);
  const weightType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const stored = storeExpression(
    activationExpression('acc', activation),
    outputPrecision
  );

  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}

@group(0) @binding(0) var<storage, ${inputAccess(layout)}> inputData: array<${inputType}>;
@group(0) @binding(1) var<storage, read> weights: array<${weightType}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.outputWidth || gid.y >= params.outputHeight || gid.z >= ${outputBlocks}u) {
    return;
  }
  var acc = bias[gid.z];
  for (var ky = 0u; ky < 3u; ky++) {
    let inputY = i32(gid.y) + i32(ky) - 1;
    if (inputY < 0 || inputY >= i32(params.inputHeight)) { continue; }
    for (var kx = 0u; kx < 3u; kx++) {
      let inputX = i32(gid.x) + i32(kx) - 1;
      if (inputX < 0 || inputX >= i32(params.inputWidth)) { continue; }
      let pixelBase = (u32(inputY) * params.inputWidth + u32(inputX)) * ${inputBlocks}u;
      for (var inputBlock = 0u; inputBlock < ${inputBlocks}u; inputBlock++) {
        ${accumulationCode(
          'inputData[pixelBase + inputBlock]',
          `((((gid.z * 3u + ky) * 3u + kx) * ${inputBlocks}u + inputBlock) * 4u)`,
          precision
        )}
      }
    }
  }
  let outputIndex = (gid.y * params.outputWidth + gid.x) * ${outputBlocks}u + gid.z;
  outputData[outputIndex] = ${stored};
}
`;
}

/** Direct convolution with subgroup-wide weight broadcast. */
export function createSubgroupConvShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  inputBlocks: number,
  outputBlocks: number,
  layout?: KernelLayout
) {
  const inputType = storageVecType(precision);
  const weightType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const stored = storeExpression(
    activationExpression('acc', activation),
    outputPrecision
  );
  return /* wgsl */ `${shaderPreamble(precision)}
enable subgroups;
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> inputData: array<${inputType}>;
@group(0) @binding(1) var<storage, read> weights: array<${weightType}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let outputInBounds =
    gid.x < params.outputWidth && gid.y < params.outputHeight;
  var acc = bias[gid.z];
  for (var ky = 0u; ky < 3u; ky++) {
    let inputY = i32(gid.y) + i32(ky) - 1;
    let clampedY = u32(clamp(inputY, 0, i32(params.inputHeight) - 1));
    for (var kx = 0u; kx < 3u; kx++) {
      let inputX = i32(gid.x) + i32(kx) - 1;
      let clampedX = u32(clamp(inputX, 0, i32(params.inputWidth) - 1));
      let inputInBounds =
        outputInBounds && inputX >= 0 && inputY >= 0 &&
        inputX < i32(params.inputWidth) && inputY < i32(params.inputHeight);
      let pixelBase =
        (clampedY * params.inputWidth + clampedX) * ${inputBlocks}u;
      for (var inputBlock = 0u; inputBlock < ${inputBlocks}u; inputBlock++) {
        ${subgroupAccumulationCode(
          `select(${inputType}(0.0), inputData[pixelBase + inputBlock], inputInBounds)`,
          `((((gid.z * 3u + ky) * 3u + kx) * ${inputBlocks}u + inputBlock) * 4u)`,
          precision
        )}
      }
    }
  }
  if (outputInBounds) {
    let outputIndex =
      (gid.y * params.outputWidth + gid.x) * ${outputBlocks}u + gid.z;
    outputData[outputIndex] = ${stored};
  }
}
`;
}

/**
 * A 2D convolution tile which loads the complete 3x3 halo into workgroup
 * memory once. Kernel choice only depends on the operation shape, precision,
 * and device limits; it is deliberately independent of OIDN model names.
 */
export function createSpatialConvShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  inputBlocks: number,
  outputBlocks: number,
  layout?: KernelLayout
) {
  const inputType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const stored = storeExpression(
    activationExpression('acc', activation),
    outputPrecision
  );
  const patchValues =
    SPATIAL_CONV_PATCH * SPATIAL_CONV_PATCH * inputBlocks;
  const workgroupThreads =
    SPATIAL_CONV_WORKGROUP * SPATIAL_CONV_WORKGROUP;

  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> inputData: array<${inputType}>;
@group(0) @binding(1) var<storage, read> weights: array<${inputType}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> inputPatch: array<${inputType}, ${patchValues}>;

@compute @workgroup_size(${SPATIAL_CONV_WORKGROUP}, ${SPATIAL_CONV_WORKGROUP}, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let localLinear =
    localId.y * ${SPATIAL_CONV_WORKGROUP}u + localId.x;
  for (
    var loadIndex = localLinear;
    loadIndex < ${patchValues}u;
    loadIndex += ${workgroupThreads}u
  ) {
    let patchPixel = loadIndex / ${inputBlocks}u;
    let inputBlock = loadIndex % ${inputBlocks}u;
    let patchX = patchPixel % ${SPATIAL_CONV_PATCH}u;
    let patchY = patchPixel / ${SPATIAL_CONV_PATCH}u;
    let inputX =
      i32(workgroupId.x * ${SPATIAL_CONV_WORKGROUP}u + patchX) - 1;
    let inputY =
      i32(workgroupId.y * ${SPATIAL_CONV_WORKGROUP}u + patchY) - 1;
    var value = ${inputType}(0.0);
    if (
      inputX >= 0 && inputX < i32(params.inputWidth) &&
      inputY >= 0 && inputY < i32(params.inputHeight)
    ) {
      let inputIndex =
        (u32(inputY) * params.inputWidth + u32(inputX)) *
        ${inputBlocks}u + inputBlock;
      value = inputData[inputIndex];
    }
    inputPatch[loadIndex] = value;
  }
  workgroupBarrier();

  let outputX =
    workgroupId.x * ${SPATIAL_CONV_WORKGROUP}u + localId.x;
  let outputY =
    workgroupId.y * ${SPATIAL_CONV_WORKGROUP}u + localId.y;
  let outputBlock = workgroupId.z;
  if (
    outputX >= params.outputWidth || outputY >= params.outputHeight ||
    outputBlock >= ${outputBlocks}u
  ) {
    return;
  }

  var acc = bias[outputBlock];
  for (var ky = 0u; ky < 3u; ky++) {
    for (var kx = 0u; kx < 3u; kx++) {
      let patchBase =
        ((localId.y + ky) * ${SPATIAL_CONV_PATCH}u + localId.x + kx) *
        ${inputBlocks}u;
      for (var inputBlock = 0u; inputBlock < ${inputBlocks}u; inputBlock++) {
        ${accumulationCode(
          'inputPatch[patchBase + inputBlock]',
          `((((outputBlock * 3u + ky) * 3u + kx) * ${inputBlocks}u + inputBlock) * 4u)`,
          precision
        )}
      }
    }
  }
  let outputIndex =
    (outputY * params.outputWidth + outputX) * ${outputBlocks}u + outputBlock;
  outputData[outputIndex] = ${stored};
}
`;
}

export function createFusedConvPoolShader(
  precision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  inputBlocks: number,
  outputBlocks: number,
  layout?: KernelLayout
) {
  const valueType = storageVecType(precision);
  const activated = activationExpression('acc', activation);
  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> inputData: array<${valueType}>;
@group(0) @binding(1) var<storage, read> weights: array<${valueType}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${valueType}>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.outputWidth || gid.y >= params.outputHeight || gid.z >= ${outputBlocks}u) {
    return;
  }
  var pooled = vec4<f32>(-3.402823466e+38);
  for (var py = 0u; py < 2u; py++) {
    let centerY = gid.y * 2u + py;
    if (centerY >= params.inputHeight) { continue; }
    for (var px = 0u; px < 2u; px++) {
      let centerX = gid.x * 2u + px;
      if (centerX >= params.inputWidth) { continue; }
      var acc = bias[gid.z];
      for (var ky = 0u; ky < 3u; ky++) {
        let inputY = i32(centerY) + i32(ky) - 1;
        if (inputY < 0 || inputY >= i32(params.inputHeight)) { continue; }
        for (var kx = 0u; kx < 3u; kx++) {
          let inputX = i32(centerX) + i32(kx) - 1;
          if (inputX < 0 || inputX >= i32(params.inputWidth)) { continue; }
          let pixelBase = (u32(inputY) * params.inputWidth + u32(inputX)) * ${inputBlocks}u;
          for (var inputBlock = 0u; inputBlock < ${inputBlocks}u; inputBlock++) {
            ${accumulationCode(
              'inputData[pixelBase + inputBlock]',
              `((((gid.z * 3u + ky) * 3u + kx) * ${inputBlocks}u + inputBlock) * 4u)`,
              precision
            )}
          }
        }
      }
      pooled = max(pooled, ${activated});
    }
  }
  let outputIndex = (gid.y * params.outputWidth + gid.x) * ${outputBlocks}u + gid.z;
  outputData[outputIndex] = ${storeExpression('pooled', precision)};
}
`;
}

export function createMaxPoolShader(
  precision: NativeUNetPrecision,
  outputBlocks: number,
  coalesced: boolean,
  layout?: KernelLayout
) {
  const valueType = storageVecType(precision);
  const rows = layout?.rows !== undefined;
  const gidY = rows ? '(gid.y + params.firstRow)' : 'gid.y';
  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {${rowParams(layout)}
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> inputData: array<${valueType}>;
@group(0) @binding(1) var<storage, read_write> outputData: array<${valueType}>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>${coalesced ? ',\n  @builtin(num_workgroups) groupCount: vec3<u32>' : ''}
) {
  ${coalesced ? `let linearX = gid.x + gid.z * groupCount.x * ${WORKGROUP_SIZE}u;
  let outputBlock = linearX % ${outputBlocks}u;
  let outputX = linearX / ${outputBlocks}u;` : `let outputBlock = gid.z;
  let outputX = gid.x;`}
  if (
    outputX >= params.outputWidth ||
    ${gidY} >= params.${rows ? 'endRow' : 'outputHeight'} ||
    outputBlock >= ${outputBlocks}u
  ) {
    return;
  }
  var pooled = vec4<f32>(-3.402823466e+38);
  for (var py = 0u; py < 2u; py++) {
    let inputY = ${gidY} * 2u + py;
    if (inputY >= params.inputHeight) { continue; }
    for (var px = 0u; px < 2u; px++) {
      let inputX = outputX * 2u + px;
      if (inputX >= params.inputWidth) { continue; }
      let inputIndex =
        (${inputRow(layout, 'inputY')} * params.inputWidth + inputX) * ${outputBlocks}u + outputBlock;
      pooled = max(pooled, vec4<f32>(inputData[inputIndex]));
    }
  }
  let outputIndex =
    (${outputRow(layout, gidY)} * params.outputWidth + outputX) * ${outputBlocks}u + outputBlock;
  outputData[outputIndex] = ${storeExpression('pooled', precision)};
}
`;
}
