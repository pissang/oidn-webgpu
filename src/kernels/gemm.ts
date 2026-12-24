// Implicit-GEMM convolution generator and its tile, shared-memory and addressing helpers.
import type { NativeUNetGemmOptions, NativeUNetPrecision } from '../nativeUNetCore.js';
import {
  activationExpression,
  shaderPreamble,
  storageVecType,
  storeExpression,
  TILED_CONV_K_BLOCKS
} from './common.js';
import type { Conv2DNodeSpec } from '../modelSpec.js';
import { inputAccess, inputRow, type KernelLayout, outputRow, rowParams } from './layout.js';

interface GemmShape {
  workgroupSize: readonly [number, number];
  rowsPerThread: number;
}

export function gemmTile(options: Readonly<GemmShape>) {
  const [workgroupX, workgroupY] = options.workgroupSize;
  return {
    workgroupX,
    workgroupY,
    rowsPerThread: options.rowsPerThread,
    tileM: workgroupY * options.rowsPerThread,
    tileNBlocks: workgroupX,
    // Keep the half partial accumulation grouping independent of tile tuning.
    tileKBlocks: TILED_CONV_K_BLOCKS
  };
}

// Holes change only workgroup addresses. Cooperative loads still visit the
// original dense logical tiles and never read the unused padding elements.
export function gemmSharedSizes(options: Readonly<GemmShape & Pick<Required<NativeUNetGemmOptions>, 'sharedLayout'>>) {
  const tile = gemmTile(options);
  const paddedInput = options.sharedLayout === 'padded' || options.sharedLayout === 'padded-input';
  const paddedWeights = options.sharedLayout === 'padded' || options.sharedLayout === 'padded-weights';
  return {
    input: tile.tileM * tile.tileKBlocks + (paddedInput ? tile.workgroupY : 0),
    weights: tile.tileKBlocks * tile.tileNBlocks * (paddedWeights ? 5 : 4)
  };
}

export function gemmSharedInputIndex(index: string, options: Readonly<Required<NativeUNetGemmOptions>>) {
  return options.sharedLayout === 'padded' || options.sharedLayout === 'padded-input'
    ? `(${index}) + (${index}) / ${options.rowsPerThread * TILED_CONV_K_BLOCKS}u`
    : index;
}

export function gemmSharedWeightIndex(index: string, options: Readonly<Required<NativeUNetGemmOptions>>) {
  return options.sharedLayout === 'padded' || options.sharedLayout === 'padded-weights'
    ? `(${index}) + (${index}) / 4u`
    : index;
}

export function gemmPackedLoad(
  precision: NativeUNetPrecision,
  gemm: Readonly<Required<NativeUNetGemmOptions>>,
  weights: boolean
) {
  return precision === 'fp16' &&
    (gemm.loadMode === 'packed-all' ||
      (weights && gemm.loadMode === 'packed-weights'));
}

// vec2<u32> reinterprets exactly the same eight bytes as vec4<f16>.
export function gemmLoadExpression(expression: string, packed: boolean) {
  return packed ? `bitcast<vec4<f16>>(${expression})` : expression;
}

export function tiledAccumulationCode(precision: NativeUNetPrecision, gemm: Readonly<Required<NativeUNetGemmOptions>>) {
  const { rowsPerThread, tileNBlocks, tileKBlocks } = gemmTile(gemm);
  if (!gemm.unrollRows || gemm.accumulationOrder === 'row-major') {
    return rolledAccumulationCode(precision, gemm);
  }
  const weightBase = `(tileK * ${tileNBlocks}u + localId.x) * ${gemm.sharedLayout === 'padded' || gemm.sharedLayout === 'padded-weights' ? 5 : 4}u`;
  // Constant register-tile indices avoid robust dynamic private-array
  // accesses in Naga. Leave the K loop rolled to limit shader/register size;
  // every row keeps the same four FMAs and the same FP16 fold boundaries.
  const rows = Array.from({ length: rowsPerThread }, (_, row) => row);
  const type = storageVecType(precision);
  return /* wgsl */ `
    ${precision === 'fp16' ? rows.map((row) => `var partial${row} = vec4<f16>(0.0h);`).join('\n    ') : ''}
    for (var tileK = 0u; tileK < ${tileKBlocks}u; tileK++) {
      let weightBase = ${weightBase};
      let w0 = weightTile[weightBase];
      let w1 = weightTile[weightBase + 1u];
      let w2 = weightTile[weightBase + 2u];
      let w3 = weightTile[weightBase + 3u];
      ${rows.map((row) => {
        const index = gemmSharedInputIndex(`(localId.y * ${rowsPerThread}u + ${row}u) * ${tileKBlocks}u + tileK`, gemm);
        const target = precision === 'fp16' ? `partial${row}` : `acc[${row}]`;
        return `let v${row} = inputTile[${index}];\n      ` +
          ['x', 'y', 'z', 'w'].map((lane, k) => `${target} = fma(w${k}, ${type}(v${row}.${lane}), ${target});`).join('\n      ');
      }).join('\n      ')}
    }
    ${precision === 'fp16' ? rows.map((row) => `acc[${row}] += vec4<f32>(partial${row});`).join('\n    ') : ''}
`;
}

function rolledAccumulationCode(precision: NativeUNetPrecision, gemm: Readonly<Required<NativeUNetGemmOptions>>) {
  const { rowsPerThread, tileNBlocks, tileKBlocks } = gemmTile(gemm);
  const inputIndex = gemmSharedInputIndex(`tileSpatial * ${tileKBlocks}u + tileK`, gemm);
  const weightBase = `(tileK * ${tileNBlocks}u + localId.x) * ${gemm.sharedLayout === 'padded' || gemm.sharedLayout === 'padded-weights' ? 5 : 4}u`;
  if (gemm.accumulationOrder === 'row-major') {
    const valueType = storageVecType(precision);
    const target = precision === 'fp16' ? 'partial' : 'acc[row]';
    return /* wgsl */ `
    for (var row = 0u; row < ${rowsPerThread}u; row++) {
      ${precision === 'fp16' ? 'var partial = vec4<f16>(0.0h);' : ''}
      let tileSpatial = localId.y * ${rowsPerThread}u + row;
      for (var tileK = 0u; tileK < ${tileKBlocks}u; tileK++) {
        let weightBase = ${weightBase};
        let inputValue = inputTile[${inputIndex}];
        ${target} = fma(weightTile[weightBase], ${valueType}(inputValue.x), ${target});
        ${target} = fma(weightTile[weightBase + 1u], ${valueType}(inputValue.y), ${target});
        ${target} = fma(weightTile[weightBase + 2u], ${valueType}(inputValue.z), ${target});
        ${target} = fma(weightTile[weightBase + 3u], ${valueType}(inputValue.w), ${target});
      }
      ${precision === 'fp16' ? 'acc[row] += vec4<f32>(partial);' : ''}
    }
`;
  }
  if (precision === 'fp16') {
    return /* wgsl */ `
    var partial: array<vec4<f16>, ${rowsPerThread}>;
    for (var row = 0u; row < ${rowsPerThread}u; row++) {
      partial[row] = vec4<f16>(0.0h);
    }
    for (var tileK = 0u; tileK < ${tileKBlocks}u; tileK++) {
      let weightBase =
        ${weightBase};
      for (var row = 0u; row < ${rowsPerThread}u; row++) {
        let tileSpatial =
          localId.y * ${rowsPerThread}u + row;
        let inputValue =
          inputTile[${inputIndex}];
        partial[row] = fma(
          weightTile[weightBase],
          vec4<f16>(inputValue.x),
          partial[row]
        );
        partial[row] = fma(
          weightTile[weightBase + 1u],
          vec4<f16>(inputValue.y),
          partial[row]
        );
        partial[row] = fma(
          weightTile[weightBase + 2u],
          vec4<f16>(inputValue.z),
          partial[row]
        );
        partial[row] = fma(
          weightTile[weightBase + 3u],
          vec4<f16>(inputValue.w),
          partial[row]
        );
      }
    }
    for (var row = 0u; row < ${rowsPerThread}u; row++) {
      acc[row] += vec4<f32>(partial[row]);
    }
`;
  }
  return /* wgsl */ `
    for (var tileK = 0u; tileK < ${tileKBlocks}u; tileK++) {
      let weightBase =
        ${weightBase};
      for (var row = 0u; row < ${rowsPerThread}u; row++) {
        let tileSpatial =
          localId.y * ${rowsPerThread}u + row;
        let inputValue =
          inputTile[${inputIndex}];
        acc[row] = fma(
          weightTile[weightBase],
          vec4<f32>(inputValue.x),
          acc[row]
        );
        acc[row] = fma(
          weightTile[weightBase + 1u],
          vec4<f32>(inputValue.y),
          acc[row]
        );
        acc[row] = fma(
          weightTile[weightBase + 2u],
          vec4<f32>(inputValue.z),
          acc[row]
        );
        acc[row] = fma(
          weightTile[weightBase + 3u],
          vec4<f32>(inputValue.w),
          acc[row]
        );
      }
    }
`;
}

/** Precompute spatial predicates once, then advance the original flattened K order. */
export function tiledAddressCacheCode(inputBlocks: number, decoder: boolean, gemm: Readonly<Required<NativeUNetGemmOptions>>, sources?: { blocks: readonly number[]; upsampled: 0 | 1 }, firstSpatial = '') {
  const { workgroupX, workgroupY, tileM, tileKBlocks } = gemmTile(gemm);
  const width = decoder ? 'params.outputWidth' : 'params.inputWidth';
  const height = decoder ? 'params.outputHeight' : 'params.inputHeight';
  const baseOffset = gemm.addressMode === 'base-offset';
  // Decoder parity travels in the high mask bits, avoiding extra cached arrays.
  const baseAssignments = sources
    ? sources.blocks.map((blocks, source) =>
        `cachedBase${source}[load] = (${source === sources.upsampled ? 'y / 2u' : 'y'} * params.source${source}Width + ${source === sources.upsampled ? 'x / 2u' : 'x'}) * ${blocks}u;`
      ).join('\n    ')
    : `cachedBase0[load] = (y * params.inputWidth + x) * ${inputBlocks}u;`;
  const loads = tileM * tileKBlocks /
    (workgroupX * workgroupY);
  return /* wgsl */ `
  ${baseOffset ? `var cachedBase0: array<u32, ${loads}>;
  ${sources ? `var cachedBase1: array<u32, ${loads}>;` : ''}` : `var cachedX: array<u32, ${loads}>;
  var cachedY: array<u32, ${loads}>;`}
  var cachedMask: array<u32, ${loads}>;
  for (var load = 0u; load < ${loads}u; load++) {
    let loadIndex = localLinear + load * ${workgroupX * workgroupY}u;
    let spatial = workgroupId.x * ${tileM}u + ${firstSpatial}loadIndex / ${tileKBlocks}u;
    let x = spatial % params.outputWidth;
    let y = spatial / params.outputWidth;
    ${baseOffset ? baseAssignments : `cachedX[load] = x;
    cachedY[load] = y;`}
    let columns =
      select(0u, 0x049u, x > 0u && x - 1u < ${width}) |
      select(0u, 0x092u, x < ${width}) |
      select(0u, 0x124u, x + 1u < ${width});
    let rows =
      select(0u, 0x007u, y > 0u && y - 1u < ${height}) |
      select(0u, 0x038u, y < ${height}) |
      select(0u, 0x1c0u, y + 1u < ${height});
    cachedMask[load] = select(0u, columns & rows, spatial < spatialCount)${baseOffset && sources ? ' | ((x & 1u) << 9u) | ((y & 1u) << 10u)' : ''};
  }
  var channelBlock = (localLinear % ${tileKBlocks}u) % ${inputBlocks}u;
  var filterPosition = (localLinear % ${tileKBlocks}u) / ${inputBlocks}u;
`;
}

export function tiledAddressAdvanceCode(inputBlocks: number, gemm: Readonly<Required<NativeUNetGemmOptions>>) {
  const { tileKBlocks } = gemmTile(gemm);
  // The remainder is less than inputBlocks, so at most one carry is needed.
  return /* wgsl */ `
    channelBlock += ${tileKBlocks % inputBlocks}u;
    let carry = channelBlock >= ${inputBlocks}u;
    channelBlock -= select(0u, ${inputBlocks}u, carry);
    filterPosition += ${Math.floor(tileKBlocks / inputBlocks)}u + select(0u, 1u, carry);
`;
}

export function tiledIncrementalInputCode(valueType: string, readValue: string, gemm: Readonly<Required<NativeUNetGemmOptions>>) {
  const { workgroupX, workgroupY, tileM, tileKBlocks } = gemmTile(gemm);
  const loads = tileM * tileKBlocks /
    (workgroupX * workgroupY);
  return /* wgsl */ `
    let inputBlock = channelBlock;
    let kernelY = filterPosition / 3u;
    let kernelX = filterPosition % 3u;
    for (var load = 0u; load < ${loads}u; load++) {
      let loadIndex = localLinear + load * ${workgroupX * workgroupY}u;
      var value = ${valueType}(0.0);
      if (filterPosition < 9u && (cachedMask[load] & (1u << filterPosition)) != 0u) {
        ${gemm.addressMode === 'base-offset' ? '' : `let inputX = i32(cachedX[load]) + i32(kernelX) - 1;
        let inputY = i32(cachedY[load]) + i32(kernelY) - 1;`}
        ${readValue}
      }
      inputTile[${gemmSharedInputIndex('loadIndex', gemm)}] = value;
    }
`;
}

/**
 * Implicit-GEMM convolution for FP16/FP32. This follows the packed WebGPU
 * shape: configurable spatial rows and vec4 output blocks per workgroup.
 * The eight-vec4 K tile stays fixed to preserve FP16 rounding across variants.
 */
export function createTiledConvShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  inputBlocks: number,
  outputBlocks: number,
  gemm: Readonly<Required<NativeUNetGemmOptions>>,
  layout?: KernelLayout
) {
  const { workgroupX, workgroupY, rowsPerThread, tileM, tileNBlocks, tileKBlocks } = gemmTile(gemm);
  const { addressMode, weightLayout } = gemm;
  const inputType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const packedInput = gemmPackedLoad(precision, gemm, false);
  const packedWeights = gemmPackedLoad(precision, gemm, true);
  const inputStorageType = packedInput ? 'vec2<u32>' : inputType;
  const weightStorageType = packedWeights ? 'vec2<u32>' : inputType;
  const stored = storeExpression(
    activationExpression('acc[row]', activation),
    outputPrecision
  );
  const workgroupThreads =
    workgroupX * workgroupY;
  const inputTileValues = tileM * tileKBlocks;
  const weightTileValues =
    tileKBlocks * tileNBlocks * 4;
  const rows = layout?.rows;
  if (rows && addressMode !== 'incremental') {
    throw new Error(`Row kernels need incremental GEMM addressing, got ${addressMode}`);
  }
  // Row kernels offset the flattened spatial index to the first row.
  const firstSpatial = rows ? 'params.firstRow * params.outputWidth + ' : '';
  const outputIndex = rows && rows.output !== 'image'
    ? `(${outputRow(layout, 'spatialIndex / params.outputWidth')} * params.outputWidth + spatialIndex % params.outputWidth)`
    : 'spatialIndex';
  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {${rowParams(layout)}
  inputWidth: u32,
  inputHeight: u32,
  outputWidth: u32,
  outputHeight: u32,
  inputBlocks: u32,
  outputBlocks: u32,
}
@group(0) @binding(0) var<storage, ${inputAccess(layout)}> inputData: array<${inputStorageType}>;
@group(0) @binding(1) var<storage, read> weights: array<${weightStorageType}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> inputTile: array<${inputType}, ${gemmSharedSizes(gemm).input}>;
var<workgroup> weightTile: array<${inputType}, ${gemmSharedSizes(gemm).weights}>;

@compute @workgroup_size(${workgroupX}, ${workgroupY}, 1)
fn main(
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let spatialBase =
    workgroupId.x * ${tileM}u +${rows ? ' params.firstRow * params.outputWidth +' : ''}
    localId.y * ${rowsPerThread}u;
  let outputBlock =
    workgroupId.y * ${tileNBlocks}u + localId.x;
  let spatialCount = params.outputWidth * params.${rows ? 'endRow' : 'outputHeight'};
  var acc: array<vec4<f32>, ${rowsPerThread}>;
  if (outputBlock < ${outputBlocks}u) {
    for (var row = 0u; row < ${rowsPerThread}u; row++) {
      acc[row] = bias[outputBlock];
    }
  }

  let localLinear =
    localId.y * ${workgroupX}u + localId.x;
  ${addressMode !== 'analytic' ? tiledAddressCacheCode(inputBlocks, false, gemm, undefined, firstSpatial) : ''}
  let totalK = ${inputBlocks * 9}u;
  for (var kBase = 0u; kBase < totalK; kBase += ${tileKBlocks}u) {
    ${addressMode !== 'analytic' ? tiledIncrementalInputCode(inputType, `
        ${addressMode === 'base-offset' ? `let offset = (i32(kernelY) - 1) * i32(params.inputWidth) + i32(kernelX) - 1;
        let inputIndex = cachedBase0[load] + u32(offset * ${inputBlocks}) + inputBlock;` : `let inputIndex = (${inputRow(layout, 'u32(inputY)')} * params.inputWidth + u32(inputX)) *
          ${inputBlocks}u + inputBlock;`}
        value = ${gemmLoadExpression('inputData[inputIndex]', packedInput)};
    `, gemm) : /* wgsl */ `
    for (
      var loadIndex = localLinear;
      loadIndex < ${inputTileValues}u;
      loadIndex += ${workgroupThreads}u
    ) {
      let tileSpatial = loadIndex / ${tileKBlocks}u;
      let tileK = loadIndex % ${tileKBlocks}u;
      let inputSpatialIndex =
        workgroupId.x * ${tileM}u + tileSpatial;
      let kIndex = kBase + tileK;
      var value = ${inputType}(0.0);
      if (inputSpatialIndex < spatialCount && kIndex < totalK) {
        let outputY = inputSpatialIndex / params.outputWidth;
        let outputX = inputSpatialIndex % params.outputWidth;
        let inputBlock = kIndex % ${inputBlocks}u;
        let kernelIndex = kIndex / ${inputBlocks}u;
        let kernelY = kernelIndex / 3u;
        let kernelX = kernelIndex % 3u;
        let inputY = i32(outputY) + i32(kernelY) - 1;
        let inputX = i32(outputX) + i32(kernelX) - 1;
        if (
          inputY >= 0 && inputY < i32(params.inputHeight) &&
          inputX >= 0 && inputX < i32(params.inputWidth)
        ) {
          let inputIndex =
            (u32(inputY) * params.inputWidth + u32(inputX)) *
            ${inputBlocks}u + inputBlock;
          value = ${gemmLoadExpression('inputData[inputIndex]', packedInput)};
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
      var value = ${inputType}(0.0);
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
        let outputIndex = ${outputIndex} * ${outputBlocks}u + outputBlock;
        outputData[outputIndex] = ${stored};
      }
    }
  }
}
`;
}
