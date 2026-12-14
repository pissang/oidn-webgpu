// WGSL generators for fused upsample/concat decoder convolutions.
import type { NativeUNetGemmOptions, NativeUNetPrecision } from '../nativeUNetCore.js';
import type { Conv2DNodeSpec } from '../modelSpec.js';
import { inputAccess, inputRow, type KernelLayout, outputRow, rowParams } from './layout.js';
import {
  gemmLoadExpression,
  gemmPackedLoad,
  gemmSharedInputIndex,
  gemmSharedSizes,
  gemmSharedWeightIndex,
  gemmTile,
  tiledAccumulationCode,
  tiledAddressAdvanceCode,
  tiledAddressCacheCode,
  tiledIncrementalInputCode
} from './gemm.js';
import {
  accumulationCode,
  activationExpression,
  shaderPreamble,
  SPATIAL_CONV_PATCH,
  SPATIAL_CONV_WORKGROUP,
  storageVecType,
  storeExpression,
  SUBPIXEL_MATRICES,
  WORKGROUP_SIZE
} from './common.js';

export function createTiledDecoderShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  sourceBlocks: readonly number[],
  upsampledSource: 0 | 1,
  outputBlocks: number,
  gemm: Readonly<Required<NativeUNetGemmOptions>>,
  layout?: KernelLayout
) {
  const { workgroupX, workgroupY, rowsPerThread, tileM, tileNBlocks, tileKBlocks } = gemmTile(gemm);
  const { addressMode, weightLayout } = gemm;
  const valueType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const packedInput = gemmPackedLoad(precision, gemm, false);
  const packedWeights = gemmPackedLoad(precision, gemm, true);
  const inputStorageType = packedInput ? 'vec2<u32>' : valueType;
  const weightStorageType = packedWeights ? 'vec2<u32>' : valueType;
  const inputBlocks = sourceBlocks[0] + sourceBlocks[1];
  const stored = storeExpression(
    activationExpression('acc[row]', activation),
    outputPrecision
  );
  const workgroupThreads =
    workgroupX * workgroupY;
  const inputTileValues = tileM * tileKBlocks;
  const weightTileValues =
    tileKBlocks * tileNBlocks * 4;
  const sourceRead = (source: 0 | 1, blockExpression: string) => {
    const sourceX =
      source === upsampledSource
        ? 'u32(inputX) / 2u'
        : 'u32(inputX)';
    const sourceY =
      source === upsampledSource
        ? 'u32(inputY) / 2u'
        : 'u32(inputY)';
    return /* wgsl */ `
          {
            let sourceBlock = ${blockExpression};
            ${addressMode === 'base-offset' ? `let dx = ${source === upsampledSource ? '(i32((cachedMask[load] >> 9u) & 1u) + i32(kernelX) - 1) >> 1u' : 'i32(kernelX) - 1'};
            let dy = ${source === upsampledSource ? '(i32((cachedMask[load] >> 10u) & 1u) + i32(kernelY) - 1) >> 1u' : 'i32(kernelY) - 1'};
            let offset = (dy * i32(params.source${source}Width) + dx) * ${sourceBlocks[source]};
            let sourceIndex = cachedBase${source}[load] + u32(offset) + sourceBlock;` : `let sourceX = ${sourceX};
            let sourceY = ${sourceY};
            let sourceIndex =
              (sourceY * params.source${source}Width + sourceX) *
              ${sourceBlocks[source]}u + sourceBlock;` }
            value = ${gemmLoadExpression(`input${source}[sourceIndex]`, packedInput)};
          }`;
  };
  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
  inputBlocks: u32,
  source0Width: u32,
  source0Height: u32,
  source1Width: u32,
  source1Height: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> input0: array<${inputStorageType}>;
@group(0) @binding(1) var<storage, ${inputAccess(layout)}> input1: array<${inputStorageType}>;
@group(0) @binding(2) var<storage, read> weights: array<${weightStorageType}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> inputTile: array<${valueType}, ${gemmSharedSizes(gemm).input}>;
var<workgroup> weightTile: array<${valueType}, ${gemmSharedSizes(gemm).weights}>;

@compute @workgroup_size(${workgroupX}, ${workgroupY}, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let spatialBase =
    workgroupId.x * ${tileM}u +
    localId.y * ${rowsPerThread}u;
  let outputBlock =
    workgroupId.y * ${tileNBlocks}u + localId.x;
  let spatialCount = params.outputWidth * params.outputHeight;
  var acc: array<vec4<f32>, ${rowsPerThread}>;
  if (outputBlock < ${outputBlocks}u) {
    for (var row = 0u; row < ${rowsPerThread}u; row++) {
      acc[row] = bias[outputBlock];
    }
  }

  let localLinear =
    localId.y * ${workgroupX}u + localId.x;
  ${addressMode !== 'analytic' ? tiledAddressCacheCode(inputBlocks, true, gemm, { blocks: sourceBlocks, upsampled: upsampledSource }) : ''}
  let totalK = ${inputBlocks * 9}u;
  for (var kBase = 0u; kBase < totalK; kBase += ${tileKBlocks}u) {
    ${addressMode !== 'analytic' ? (gemm.decoderLoad === 'source-first' ? `
    if (channelBlock < ${sourceBlocks[0]}u) {
      ${tiledIncrementalInputCode(valueType, sourceRead(0, 'inputBlock'), gemm)}
    } else {
      ${tiledIncrementalInputCode(valueType, sourceRead(1, `inputBlock - ${sourceBlocks[0]}u`), gemm)}
    }
    ` : tiledIncrementalInputCode(valueType, `
        if (inputBlock < ${sourceBlocks[0]}u) {
          ${sourceRead(0, 'inputBlock')}
        } else {
          ${sourceRead(1, `inputBlock - ${sourceBlocks[0]}u`)}
        }
    `, gemm)) : /* wgsl */ `
    for (
      var loadIndex = localLinear;
      loadIndex < ${inputTileValues}u;
      loadIndex += ${workgroupThreads}u
    ) {
      let tileSpatial = loadIndex / ${tileKBlocks}u;
      let tileK = loadIndex % ${tileKBlocks}u;
      let outputSpatialIndex =
        workgroupId.x * ${tileM}u + tileSpatial;
      let kIndex = kBase + tileK;
      var value = ${valueType}(0.0);
      if (outputSpatialIndex < spatialCount && kIndex < totalK) {
        let outputY = outputSpatialIndex / params.outputWidth;
        let outputX = outputSpatialIndex % params.outputWidth;
        let inputBlock = kIndex % ${inputBlocks}u;
        let kernelIndex = kIndex / ${inputBlocks}u;
        let kernelY = kernelIndex / 3u;
        let kernelX = kernelIndex % 3u;
        let inputY = i32(outputY) + i32(kernelY) - 1;
        let inputX = i32(outputX) + i32(kernelX) - 1;
        if (
          inputY >= 0 && inputY < i32(params.outputHeight) &&
          inputX >= 0 && inputX < i32(params.outputWidth)
        ) {
          if (inputBlock < ${sourceBlocks[0]}u) {
            ${sourceRead(0, 'inputBlock')}
          } else {
            ${sourceRead(1, `inputBlock - ${sourceBlocks[0]}u`)}
          }
        }
      }
      inputTile[${gemmSharedInputIndex('loadIndex', gemm)}] = value;
    }
    `}

    for (
      var loadIndex = localLinear;
      loadIndex < ${weightTileValues}u;
      loadIndex += ${workgroupThreads}u
    ) {
      let tileK = loadIndex / ${tileNBlocks * 4}u;
      let outputRemainder = loadIndex % ${tileNBlocks * 4}u;
      let tileOutputBlock = outputRemainder / 4u;
      let outputLane = outputRemainder % 4u;
      let loadedOutputBlock =
        workgroupId.y * ${tileNBlocks}u + tileOutputBlock;
      let kIndex = kBase + tileK;
      var value = ${valueType}(0.0);
      if (loadedOutputBlock < ${outputBlocks}u && kIndex < totalK) {
        ${weightLayout === 'k-major' ? /* wgsl */ `
        let weightIndex = (kIndex * ${outputBlocks}u + loadedOutputBlock) * 4u + outputLane;
        ` : addressMode !== 'analytic' ? /* wgsl */ `
        let weightIndex = (loadedOutputBlock * ${inputBlocks * 9}u + kIndex) * 4u + outputLane;
        ` : /* wgsl */ `
        let inputBlock = kIndex % ${inputBlocks}u;
        let kernelIndex = kIndex / ${inputBlocks}u;
        let kernelY = kernelIndex / 3u;
        let kernelX = kernelIndex % 3u;
        let weightIndex =
          ((((loadedOutputBlock * 3u + kernelY) * 3u + kernelX) *
            ${inputBlocks}u + inputBlock) * 4u + outputLane);
        `}
        value = ${gemmLoadExpression('weights[weightIndex]', packedWeights)};
      }
      weightTile[${gemmSharedWeightIndex('loadIndex', gemm)}] = value;
    }

    workgroupBarrier();
    ${tiledAccumulationCode(precision, gemm)}
    workgroupBarrier();
    ${addressMode !== 'analytic' ? tiledAddressAdvanceCode(inputBlocks, gemm) : ''}
  }

  if (outputBlock < ${outputBlocks}u) {
    for (var row = 0u; row < ${rowsPerThread}u; row++) {
      let spatialIndex = spatialBase + row;
      if (spatialIndex < spatialCount) {
        let outputIndex = spatialIndex * ${outputBlocks}u + outputBlock;
        outputData[outputIndex] = ${stored};
      }
    }
  }
}
`;
}

/**
 * One workgroup owns one output phase, so its GEMM rows share the same four
 * combined upsampling taps. Skip inputs retain their original nine taps.
 * The shared tiles and short FP16 reduction groups match the regular GEMM;
 * only the decoder's mathematical decomposition and reduction order change.
 */
export function createTiledSubpixelDecoderShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  sourceBlocks: readonly number[],
  upsampledSource: 0 | 1,
  outputBlocks: number,
  gemm: Readonly<Required<NativeUNetGemmOptions>>,
  layout?: KernelLayout
) {
  const tile = gemmTile(gemm);
  const { workgroupX, workgroupY, rowsPerThread, tileM, tileNBlocks, tileKBlocks } = tile;
  const threads = workgroupX * workgroupY;
  const loads = tileM * tileKBlocks / threads;
  const valueType = storageVecType(precision);
  const packedInput = gemmPackedLoad(precision, gemm, false);
  const packedWeights = gemmPackedLoad(precision, gemm, true);
  const upBlocks = sourceBlocks[upsampledSource];
  const skipSource = (1 - upsampledSource) as 0 | 1;
  const skipBlocks = sourceBlocks[skipSource];
  const rows = layout?.rows;
  // Row kernels start at the phase row of the first output row.
  const firstSpatial = rows ? ' (params.firstRow / 2u) * phaseWidth +' : '';
  // Windowed and ring inputs remap the flattened source pixel to its storage row.
  const remapped = (source: 0 | 1) => rows !== undefined && rows.inputs[source] !== 'image';
  let inputPixel = '';
  for (const source of [0, 1] as const) {
    if (!remapped(source)) continue;
    inputPixel += `
fn inputPixel${source}(globalPixel: u32) -> u32 {
  let w = params.source${source}Width;
  return ${inputRow(layout, 'globalPixel / w', source)} * w + globalPixel % w;
}
`;
  }
  const reduction = (source: 0 | 1, upsampled: boolean) => {
    const blocks = sourceBlocks[source];
    const taps = upsampled ? 4 : 9;
    const weightOffset = upsampled
      ? `phase * ${4 * upBlocks * outputBlocks * 4}u`
      : `${SUBPIXEL_MATRICES * upBlocks * outputBlocks * 4}u`;
    const offset = upsampled
      ? `(i32(tap / 2u) + i32(phaseY) - 1) * i32(params.source${source}Width) + i32(tap % 2u) + i32(phaseX) - 1`
      : `(i32(tap / 3u) - 1) * i32(params.source${source}Width) + i32(tap % 3u) - 1`;
    return /* wgsl */ `
  for (var kBase = 0u; kBase < ${taps * blocks}u; kBase += ${tileKBlocks}u) {
    let inputK = kBase + localLinear % ${tileKBlocks}u;
    let tap = inputK / ${blocks}u;
    let channel = inputK % ${blocks}u;
    for (var load = 0u; load < ${loads}u; load++) {
      let i = localLinear + load * ${threads}u;
      var value = ${valueType}(0.0);
      if (tap < ${taps}u && (mask${source}[load] & (1u << tap)) != 0u) {
        let offset = ${offset};
        let index = ${remapped(source) ? `inputPixel${source}(u32(base${source}[load] + offset))` : `u32(base${source}[load] + offset)`} * ${blocks}u + channel;
        value = ${gemmLoadExpression(`input${source}[index]`, packedInput)};
      }
      inputTile[${gemmSharedInputIndex('i', gemm)}] = value;
    }
    for (var i = localLinear; i < ${tileKBlocks * tileNBlocks * 4}u; i += ${threads}u) {
      let k = kBase + i / ${tileNBlocks * 4}u;
      let outputBlock = workgroupId.y * ${tileNBlocks}u + (i % ${tileNBlocks * 4}u) / 4u;
      var value = ${valueType}(0.0);
      if (k < ${taps * blocks}u && outputBlock < ${outputBlocks}u) {
        let index = ${weightOffset} + (k * ${outputBlocks}u + outputBlock) * 4u + i % 4u;
        value = ${gemmLoadExpression('weights[index]', packedWeights)};
      }
      weightTile[${gemmSharedWeightIndex('i', gemm)}] = value;
    }
    workgroupBarrier();
    ${tiledAccumulationCode(precision, gemm)}
    workgroupBarrier();
  }`;
  };
  const cache = (source: 0 | 1, upsampled: boolean) => {
    const taps = upsampled ? 4 : 9;
    const side = upsampled ? 2 : 3;
    const x = upsampled ? 'x' : 'x * 2u + phaseX';
    const y = upsampled ? 'y' : 'y * 2u + phaseY';
    return /* wgsl */ `
    let x${source} = i32(${x});
    let y${source} = i32(${y});
    base${source}[load] = y${source} * i32(params.source${source}Width) + x${source};
    var bits${source} = 0u;
    for (var tap = 0u; tap < ${taps}u; tap++) {
      let sx = x${source} + i32(tap % ${side}u) ${upsampled ? '+ i32(phaseX)' : ''} - 1;
      let sy = y${source} + i32(tap / ${side}u) ${upsampled ? '+ i32(phaseY)' : ''} - 1;
      if (valid && sx >= 0 && sy >= 0 && sx < i32(params.source${source}Width) && sy < i32(params.source${source}Height)) {
        bits${source} |= 1u << tap;
      }
    }
    mask${source}[load] = bits${source};`;
  };
  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {${rowParams(layout)}
  outputWidth: u32, outputHeight: u32, outputBlocks: u32, inputBlocks: u32,
  source0Width: u32, source0Height: u32, source1Width: u32, source1Height: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> input0: array<${packedInput ? 'vec2<u32>' : valueType}>;
@group(0) @binding(1) var<storage, ${inputAccess(layout)}> input1: array<${packedInput ? 'vec2<u32>' : valueType}>;
@group(0) @binding(2) var<storage, read> weights: array<${packedWeights ? 'vec2<u32>' : valueType}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outputData: array<${storageVecType(outputPrecision)}>;
@group(0) @binding(5) var<uniform> params: Params;
var<workgroup> inputTile: array<${valueType}, ${gemmSharedSizes(gemm).input}>;
var<workgroup> weightTile: array<${valueType}, ${gemmSharedSizes(gemm).weights}>;

@compute @workgroup_size(${workgroupX}, ${workgroupY}, 1)
fn main(@builtin(local_invocation_id) localId: vec3<u32>, @builtin(workgroup_id) workgroupId: vec3<u32>) {
  let phase = workgroupId.z;
  let phaseX = phase & 1u;
  let phaseY = phase >> 1u;
  let phaseWidth = (params.outputWidth + 1u) / 2u;
  let localLinear = localId.y * ${workgroupX}u + localId.x;
  let outputBlock = workgroupId.y * ${tileNBlocks}u + localId.x;
  var acc: array<vec4<f32>, ${rowsPerThread}>;
  if (outputBlock < ${outputBlocks}u) {
    for (var row = 0u; row < ${rowsPerThread}u; row++) { acc[row] = bias[outputBlock]; }
  }
  var base0: array<i32, ${loads}>;
  var base1: array<i32, ${loads}>;
  var mask0: array<u32, ${loads}>;
  var mask1: array<u32, ${loads}>;
  for (var load = 0u; load < ${loads}u; load++) {
    let spatial = workgroupId.x * ${tileM}u +${firstSpatial} (localLinear + load * ${threads}u) / ${tileKBlocks}u;
    let x = spatial % phaseWidth;
    let y = spatial / phaseWidth;
    let valid = x * 2u + phaseX < params.outputWidth && ${rows ? 'y * 2u + phaseY >= params.firstRow && ' : ''}y * 2u + phaseY < params.${rows ? 'endRow' : 'outputHeight'};
    ${cache(upsampledSource, true)}
    ${cache(skipSource, false)}
  }
  ${reduction(upsampledSource, true)}
  ${reduction(skipSource, false)}
  if (outputBlock < ${outputBlocks}u) {
    for (var row = 0u; row < ${rowsPerThread}u; row++) {
      let spatial = workgroupId.x * ${tileM}u +${firstSpatial} localId.y * ${rowsPerThread}u + row;
      let x = (spatial % phaseWidth) * 2u + phaseX;
      let y = (spatial / phaseWidth) * 2u + phaseY;
      if (x < params.outputWidth && ${rows ? 'y >= params.firstRow && y < params.endRow' : 'y < params.outputHeight'}) {
        outputData[(${outputRow(layout, 'y')} * params.outputWidth + x) * ${outputBlocks}u + outputBlock] = ${storeExpression(activationExpression('acc[row]', activation), outputPrecision)};
      }
    }
  }
}
${inputPixel}`;
}

export function createFusedDecoderShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  sourceBlocks: readonly number[],
  upsampledSource: 0 | 1,
  outputBlocks: number,
  layout?: KernelLayout
) {
  const valueType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const inputBlocks = sourceBlocks[0] + sourceBlocks[1];
  const sourceCode = (source: 0 | 1, blockOffset: number) => {
    const isUpsampled = source === upsampledSource;
    return /* wgsl */ `
      {
        let sourceX = ${isUpsampled ? 'u32(inputX) / 2u' : 'u32(inputX)'};
        let sourceY = ${isUpsampled ? 'u32(inputY) / 2u' : 'u32(inputY)'};
        let sourcePixelBase = (sourceY * params.source${source}Width + sourceX) * ${sourceBlocks[source]}u;
        for (var sourceBlock = 0u; sourceBlock < ${sourceBlocks[source]}u; sourceBlock++) {
          let inputBlock = ${blockOffset}u + sourceBlock;
          ${accumulationCode(
            `input${source}[sourcePixelBase + sourceBlock]`,
            `((((gid.z * 3u + ky) * 3u + kx) * ${inputBlocks}u + inputBlock) * 4u)`,
            precision
          )}
        }
      }
`;
  };
  const stored = storeExpression(
    activationExpression('acc', activation),
    outputPrecision
  );
  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
  inputBlocks: u32,
  source0Width: u32,
  source0Height: u32,
  source1Width: u32,
  source1Height: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> input0: array<${valueType}>;
@group(0) @binding(1) var<storage, ${inputAccess(layout)}> input1: array<${valueType}>;
@group(0) @binding(2) var<storage, read> weights: array<${valueType}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(5) var<uniform> params: Params;

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.outputWidth || gid.y >= params.outputHeight || gid.z >= ${outputBlocks}u) {
    return;
  }
  var acc = bias[gid.z];
  for (var ky = 0u; ky < 3u; ky++) {
    let inputY = i32(gid.y) + i32(ky) - 1;
    if (inputY < 0 || inputY >= i32(params.outputHeight)) { continue; }
    for (var kx = 0u; kx < 3u; kx++) {
      let inputX = i32(gid.x) + i32(kx) - 1;
      if (inputX < 0 || inputX >= i32(params.outputWidth)) { continue; }
      ${sourceCode(0, 0)}
      ${sourceCode(1, sourceBlocks[0])}
    }
  }
  let outputIndex = (gid.y * params.outputWidth + gid.x) * ${outputBlocks}u + gid.z;
  outputData[outputIndex] = ${stored};
}
`;
}

export function createSpatialDecoderShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  sourceBlocks: readonly number[],
  upsampledSource: 0 | 1,
  outputBlocks: number,
  layout?: KernelLayout
) {
  const valueType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const inputBlocks = sourceBlocks[0] + sourceBlocks[1];
  const patchValues =
    SPATIAL_CONV_PATCH * SPATIAL_CONV_PATCH * inputBlocks;
  const workgroupThreads =
    SPATIAL_CONV_WORKGROUP * SPATIAL_CONV_WORKGROUP;
  const stored = storeExpression(
    activationExpression('acc', activation),
    outputPrecision
  );
  const sourceRead = (source: 0 | 1, blockExpression: string) => {
    const sourceX =
      source === upsampledSource ? 'u32(inputX) / 2u' : 'u32(inputX)';
    const sourceY =
      source === upsampledSource ? 'u32(inputY) / 2u' : 'u32(inputY)';
    return /* wgsl */ `
      let sourceBlock = ${blockExpression};
      let sourceIndex =
        (${sourceY} * params.source${source}Width + ${sourceX}) *
        ${sourceBlocks[source]}u + sourceBlock;
      value = input${source}[sourceIndex];`;
  };

  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {
  outputWidth: u32,
  outputHeight: u32,
  outputBlocks: u32,
  inputBlocks: u32,
  source0Width: u32,
  source0Height: u32,
  source1Width: u32,
  source1Height: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> input0: array<${valueType}>;
@group(0) @binding(1) var<storage, ${inputAccess(layout)}> input1: array<${valueType}>;
@group(0) @binding(2) var<storage, read> weights: array<${valueType}>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> inputPatch: array<${valueType}, ${patchValues}>;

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
    var value = ${valueType}(0.0);
    if (
      inputX >= 0 && inputX < i32(params.outputWidth) &&
      inputY >= 0 && inputY < i32(params.outputHeight)
    ) {
      if (inputBlock < ${sourceBlocks[0]}u) {
        ${sourceRead(0, 'inputBlock')}
      } else {
        ${sourceRead(1, `inputBlock - ${sourceBlocks[0]}u`)}
      }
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
