// Subgroup-matrix (cooperative matrix) configuration and convolution generators.
import type { OIDNGPUAdapterInfo, OIDNGPUDevice } from '../gpuTypes.js';
import type {
  NativeSubgroupMatrixConfig,
  NativeSubgroupMatrixOptions,
  NativeUNetPrecision
} from '../nativeUNetCore.js';
import type { Conv2DNodeSpec } from '../modelSpec.js';
import { inputAccess, inputRow, outputRow, rowParams, type KernelLayout } from './layout.js';
import {
  activationExpression,
  storageVecType,
  storeExpression,
  SUBPIXEL_MATRICES,
  SUBPIXEL_OFFSETS
} from './common.js';

const SUBGROUP_MATRIX_FEATURE = 'chromium-experimental-subgroup-matrix';
/** wgpu's feature name; native hosts report it through their device. */
const COOPERATIVE_MATRIX_FEATURE = 'wgpu-cooperative-matrix';
export const SUBGROUP_MATRIX_TILE_WIDTH = 32;
// Four subgroups own two output rows each, matching the 2x2 pooling windows.
export const SUBGROUP_MATRIX_TILE_HEIGHT = 8;
export const SUBGROUP_MATRIX_SUBGROUPS = 4;
// Below this many workgroups a layer uses one output fragment per workgroup.
export const SUBGROUP_MATRIX_MIN_WORKGROUPS = 1024;

interface AdapterSubgroupMatrixInfo {
  subgroupMinSize?: number;
  subgroupMaxSize?: number;
  subgroupMatrixConfigs?: readonly {
    componentType: string;
    resultComponentType: string;
    M: number;
    N: number;
    K: number;
  }[];
}

/**
 * Picks a square configuration, preferring f32 accumulation: mixed f16
 * inputs first, then f32 inputs (whose f16-exact values give the same
 * products), and f16 accumulation last.
 */
export function selectSubgroupMatrixConfig(
  device: OIDNGPUDevice,
  accumulation: 'f32' | 'f16' = 'f32'
): NativeSubgroupMatrixConfig | undefined {
  const dialect = device.features.has(SUBGROUP_MATRIX_FEATURE)
    ? 'tint'
    : device.features.has(COOPERATIVE_MATRIX_FEATURE)
      ? 'naga'
      : undefined;
  if (!dialect || !device.features.has('subgroups')) return undefined;
  const info = (device as OIDNGPUDevice & { adapterInfo?: OIDNGPUAdapterInfo }).adapterInfo;
  const subgroupSize = info?.subgroupMaxSize ?? 0;
  if (!info || !subgroupSize || info.subgroupMinSize !== subgroupSize) return undefined;
  const preferences: readonly [string, string][] = accumulation === 'f16'
    ? [['f16', 'f16'], ['f16', 'f32'], ['f32', 'f32']]
    : [['f16', 'f32'], ['f32', 'f32'], ['f16', 'f16']];
  const shader16 = device.features.has('shader-f16');
  for (const [componentType, resultType] of preferences) {
    if (!shader16 && (componentType === 'f16' || resultType === 'f16')) continue;
    for (const size of [8, 16] as const) {
      const match = info.subgroupMatrixConfigs?.find((config) =>
        config.componentType === componentType &&
        config.resultComponentType === resultType &&
        config.M === size && config.N === size && config.K === size);
      if (match) {
        return {
          componentType: componentType as 'f16' | 'f32',
          resultType: resultType as 'f16' | 'f32',
          size,
          subgroupSize,
          dialect
        };
      }
    }
  }
  return undefined;
}

export function subgroupMatrixFragments(
  config: NativeSubgroupMatrixConfig,
  options: NativeSubgroupMatrixOptions
) {
  return options.outputFragments ?? 2;
}

export function subgroupMatrixSharedBytes(
  config: NativeSubgroupMatrixConfig,
  outputFragments: number,
  subPixel: boolean,
  doubleBuffer: boolean
) {
  const component = config.componentType === 'f16' ? 2 : 4;
  const result = config.resultType === 'f16' ? 2 : 4;
  const size = config.size;
  const halo = (SUBGROUP_MATRIX_TILE_HEIGHT + 2) * (SUBGROUP_MATRIX_TILE_WIDTH + 2) * size;
  const matrices = subPixel ? 16 : 9;
  return component * (doubleBuffer ? 2 : 1) * (halo + matrices * size * size * outputFragments) +
    result * SUBGROUP_MATRIX_SUBGROUPS * SUBGROUP_MATRIX_TILE_WIDTH * size;
}

/** WGSL spelling of the subgroup-matrix operations for one configuration. */
export function subgroupMatrixDialect(config: NativeSubgroupMatrixConfig) {
  const size = config.size;
  const naga = config.dialect === 'naga';
  const matrixType = (scalar: string, tint: string, role: string) => naga
    ? `coop_mat${size}x${size}<${scalar}, ${role}>`
    : `subgroup_matrix_${tint}<${scalar}, ${size}, ${size}>`;
  const result = matrixType(config.resultType, 'result', 'C');
  return {
    left: matrixType(config.componentType, 'left', 'A'),
    right: matrixType(config.componentType, 'right', 'B'),
    result,
    load: (type: string, array: string, offset: string, stride: string, columnMajor = false) => naga
      ? `${columnMajor ? 'coopLoad' : 'coopLoadT'}<${type}>(&${array}[${offset}], ${stride})`
      : `subgroupMatrixLoad<${type}, ${columnMajor ? 'col_major' : 'row_major'}>(&${array}, ${offset}, ${stride})`,
    store: (array: string, offset: string, value: string, stride: string) => naga
      ? `coopStoreT(${value}, &${array}[${offset}], ${stride});`
      : `subgroupMatrixStore<row_major>(&${array}, ${offset}, ${value}, ${stride});`,
    multiplyAdd: naga ? 'coopMultiplyAdd' : 'subgroupMatrixMultiplyAccumulate',
    declare: (name: string) => naga ? `var ${name}: ${result};` : `var ${name} = ${result}();`,
    // Naga provides subgroups without (and rejects) `enable subgroups`.
    extensions: naga
      ? 'enable wgpu_cooperative_matrix;'
      : `enable subgroups;
enable chromium_experimental_subgroup_matrix;
diagnostic(off, chromium_experimental.subgroup_matrix_uniformity);`
  };
}

/** One workgroup-memory array filled per input-channel chunk. */
interface SubgroupMatrixStage {
  array: string;
  /** vec4 values staged per chunk. */
  vectors: number;
  /** vec4 capacity of one buffer half (default `vectors`). */
  stride?: number;
  /** WGSL that may assign `value` from `i` (vec4 index) and `stageChunk`. */
  read: string;
}

/**
 * Loop over input-channel chunks that stages `stages` and runs `body` on
 * them. The body addresses each array at `<array>Base`. Double buffering
 * prefetches the next chunk into registers while the body runs, then stores
 * it into the other half of each array: one barrier per chunk instead of two.
 */
export function subgroupMatrixChunkLoop(
  chunks: number,
  stages: readonly SubgroupMatrixStage[],
  body: string,
  threads: number,
  valueType: string,
  component: string,
  doubleBuffer: boolean
) {
  const storeValue = (stage: SubgroupMatrixStage, value: string, base: string) => `{
        let staged = vec4<${component}>(${value});
        let base = ${base} + i * 4u;
        ${stage.array}[base] = staged.x;
        ${stage.array}[base + 1u] = staged.y;
        ${stage.array}[base + 2u] = staged.z;
        ${stage.array}[base + 3u] = staged.w;
      }`;
  // Keep staging loops' trip counts uniform before the matrix operations.
  // A localIndex-dependent trip count produces nondeterministic results on
  // NVIDIA Vulkan with runtime checks disabled, despite the following barrier.
  const direct = (base: (stage: SubgroupMatrixStage) => string) => stages.map((stage) => `
    for (var batch = 0u; batch < ${Math.ceil(stage.vectors / threads)}u; batch++) {
      let i = localIndex + batch * ${threads}u;
      if (i < ${stage.vectors}u) {
        var value = ${valueType}(0.0);
        ${stage.read}
        ${storeValue(stage, 'value', base(stage))}
      }
    }`).join('');
  const bases = (buffer: string) => stages
    .map((stage) => `let ${stage.array}Base = ${buffer} * ${(stage.stride ?? stage.vectors) * 4}u;`)
    .join('\n    ');
  if (!doubleBuffer || chunks < 2) {
    return /* wgsl */ `
  for (var chunk = 0u; chunk < ${chunks}u; chunk++) {
    let stageChunk = chunk;
    ${bases('0u')}
    ${direct((stage) => `${stage.array}Base`)}
    workgroupBarrier();
    ${body}
    workgroupBarrier();
  }`;
  }
  const registers = stages.map((stage) => Math.ceil(stage.vectors / threads));
  const prefetch = stages.map((stage, index) =>
    Array.from({ length: registers[index] }, (_, slot) => `
      {
        let i = localIndex + ${slot * threads}u;
        var value = ${valueType}(0.0);
        if (i < ${stage.vectors}u) {
          ${stage.read}
        }
        prefetch${index}_${slot} = value;
      }`).join('')).join('');
  const declarations = stages.map((stage, index) =>
    Array.from({ length: registers[index] }, (_, slot) =>
      `var prefetch${index}_${slot} = ${valueType}(0.0);`).join('\n    ')).join('\n    ');
  const storePrefetched = stages.map((stage, index) =>
    Array.from({ length: registers[index] }, (_, slot) => `
      {
        let i = localIndex + ${slot * threads}u;
        if (i < ${stage.vectors}u) ${storeValue(stage, `prefetch${index}_${slot}`, `next * ${(stage.stride ?? stage.vectors) * 4}u`)}
      }`).join('')).join('');
  return /* wgsl */ `
  {
    let stageChunk = 0u;
    ${direct(() => '0u')}
  }
  workgroupBarrier();
  for (var chunk = 0u; chunk < ${chunks}u; chunk++) {
    let buffer = chunk & 1u;
    let next = 1u - buffer;
    ${bases('buffer')}
    ${declarations}
    if (chunk + 1u < ${chunks}u) {
      let stageChunk = chunk + 1u;
      ${prefetch}
    }
    ${body}
    if (chunk + 1u < ${chunks}u) {
      ${storePrefetched}
    }
    workgroupBarrier();
  }`;
}

/** Fixed native tap offsets preserve the chunk/tap reduction order. */
export function subgroupMatrixTapLoop(config: NativeSubgroupMatrixConfig, body: string) {
  // Explicit taps reduce native matrix latency on M4 Max. Keep the browser
  // shader's loop form and both paths' original accumulation order.
  return config.dialect === 'naga'
    ? Array.from({ length: 9 }, (_, tap) => `{ let tap = ${tap}u; ${body} }`).join('\n')
    : `for (var tap = 0u; tap < 9u; tap++) { ${body} }`;
}

// Keep decoder phases aligned to even image rows. In a partial workgroup
// the halo loaders must also stay inside the resident input window.
function matrixRows(layout: KernelLayout | undefined, pool = false) {
  if (!layout?.rows) return { origin: '', valid: 'outputY < params.outputHeight', halo: '', upHalo: '' };
  const end = pool ? 'params.endRow * 2u' : 'params.endRow';
  const first = pool ? 'params.firstRow * 2u' : 'params.firstRow';
  return {
    origin: pool ? 'params.firstRow * 2u + ' : '(params.firstRow & ~1u) + ',
    valid: 'outputY >= params.firstRow && outputY < params.endRow',
    halo: `inputY >= i32(${first}) - 1 && inputY <= i32(${end}) && `,
    upHalo: 'inputY >= (i32(params.firstRow) - 1) / 2 && inputY <= i32(params.endRow / 2u) && '
  };
}

/**
 * 3x3 convolution as an implicit GEMM on subgroup matrices. Each workgroup
 * computes 8 rows x 32 pixels x (fragments x S) output channels. For every
 * chunk of S input channels it stages a zero-padded halo tile and the chunk's
 * weights in workgroup memory, so each A fragment is a contiguous run of S
 * pixels for one tap. A decoder reads its concatenated sources (one of them
 * nearest-upsampled) while staging, like the other fused decoder kernels.
 */
export function createSubgroupMatrixConvShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  inputBlocks: number,
  outputBlocks: number,
  config: NativeSubgroupMatrixConfig,
  outputFragments: number,
  doubleBuffer: boolean,
  decoder?: { sourceBlocks: readonly number[]; upsampledSource: 0 | 1 },
  pool = false,
  layout?: KernelLayout
) {
  const range = matrixRows(layout, pool);
  const size = config.size;
  const component = config.componentType;
  const result = config.resultType;
  const tileWidth = SUBGROUP_MATRIX_TILE_WIDTH;
  const haloWidth = tileWidth + 2;
  const haloRows = SUBGROUP_MATRIX_TILE_HEIGHT + 2;
  const buffers = doubleBuffer ? 2 : 1;
  const chunkBlocks = size / 4;
  const chunks = Math.ceil(inputBlocks / chunkBlocks);
  const outputChannels = outputFragments * size;
  const pixelFragments = tileWidth / size;
  const threads = SUBGROUP_MATRIX_SUBGROUPS * config.subgroupSize;
  const valueType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const { left, right, load, store, multiplyAdd, declare, extensions } = subgroupMatrixDialect(config);
  const accumulators: string[] = [];
  for (let row = 0; row < 2; row++) {
    for (let pixel = 0; pixel < pixelFragments; pixel++) {
      for (let fragment = 0; fragment < outputFragments; fragment++) {
        accumulators.push(`acc${row}_${pixel}_${fragment}`);
      }
    }
  }
  const declarations = accumulators.map(declare).join('\n  ');
  const rightLoads = Array.from({ length: outputFragments }, (_, fragment) =>
    `let b${fragment} = ${load(right, 'weightTile', `weightTileBase + tap * ${size * outputChannels}u + ${fragment * size}u`, `${outputChannels}u`)};`
  ).join('\n      ');
  const multiplies: string[] = [];
  for (let row = 0; row < 2; row++) {
    for (let pixel = 0; pixel < pixelFragments; pixel++) {
      multiplies.push(
        `{
        let a = ${load(left, 'inputTile', `inputTileBase + ((rowBase + ${row}u + ky) * ${haloWidth}u + ${pixel * size}u + kx) * ${size}u`, `${size}u`)};
        ${Array.from({ length: outputFragments }, (_, fragment) =>
          `acc${row}_${pixel}_${fragment} = ${multiplyAdd}(a, b${fragment}, acc${row}_${pixel}_${fragment});`
        ).join('\n        ')}
      }`
      );
    }
  }
  const tapBody = `let ky = tap / 3u;
      let kx = tap % 3u;
      ${rightLoads}
      ${multiplies.join('\n      ')}`;
  const taps = subgroupMatrixTapLoop(config, tapBody);
  const epilogues: string[] = [];
  if (pool) {
    // Bias, ReLU and FP16 conversion are monotone, so pooling before them
    // preserves the separate conv -> FP16 -> max-pool result for finite values.
    for (let fragment = 0; fragment < outputFragments; fragment++) {
      epilogues.push(`{
    var pooled = vec4<f32>(-3.402823e38);
    let pixel = lane / ${chunkBlocks}u;
    let outputBlock = blockBase + ${fragment * chunkBlocks}u + lane % ${chunkBlocks}u;
    ${Array.from({ length: 2 }, (_, row) => `
    ${Array.from({ length: pixelFragments }, (_, pixel) =>
      store('resultTile', `resultBase + ${pixel * size * size}u`, `acc${row}_${pixel}_${fragment}`, `${size}u`)
    ).join('\n    ')}
    workgroupBarrier();
    {
      let base = resultBase + pixel * ${size * 2}u + (lane % ${chunkBlocks}u) * 4u;
      let first = vec4<f32>(resultTile[base], resultTile[base + 1u], resultTile[base + 2u], resultTile[base + 3u]);
      let second = vec4<f32>(resultTile[base + ${size}u], resultTile[base + ${size + 1}u], resultTile[base + ${size + 2}u], resultTile[base + ${size + 3}u]);
      if (tileY + rowBase + ${row}u < params.inputHeight) {
        pooled = max(pooled, first);
        if (tileX + pixel * 2u + 1u < params.inputWidth) { pooled = max(pooled, second); }
      }
    }
    workgroupBarrier();`).join('\n    ')}
    let outputX = tileX / 2u + pixel;
    let outputY = (tileY + rowBase) / 2u;
    if (outputX < params.outputWidth && ${range.valid} && outputBlock < ${outputBlocks}u) {
      let acc = pooled + bias[outputBlock];
      outputData[(${outputRow(layout, 'outputY')} * params.outputWidth + outputX) * ${outputBlocks}u + outputBlock] = ${storeExpression(activationExpression('acc', activation), outputPrecision)};
    }
  }`);
    }
  } else {
    for (let row = 0; row < 2; row++) {
      for (let fragment = 0; fragment < outputFragments; fragment++) {
        epilogues.push(`{
    ${Array.from({ length: pixelFragments }, (_, pixel) =>
      store('resultTile', `resultBase + ${pixel * size * size}u`, `acc${row}_${pixel}_${fragment}`, `${size}u`)
    ).join('\n    ')}
    workgroupBarrier();
    let outputY = tileY + rowBase + ${row}u;
    for (var e = lane; e < ${tileWidth * chunkBlocks}u; e += ${config.subgroupSize}u) {
      let pixel = e / ${chunkBlocks}u;
      let outputX = tileX + pixel;
      let outputBlock = blockBase + ${fragment * chunkBlocks}u + e % ${chunkBlocks}u;
      if (outputX < params.outputWidth && ${range.valid} && outputBlock < ${outputBlocks}u) {
        let base = resultBase + pixel * ${size}u + (e % ${chunkBlocks}u) * 4u;
        let acc = vec4<f32>(f32(resultTile[base]), f32(resultTile[base + 1u]),
          f32(resultTile[base + 2u]), f32(resultTile[base + 3u])) + bias[outputBlock];
        outputData[(${outputRow(layout, 'outputY')} * params.outputWidth + outputX) * ${outputBlocks}u + outputBlock] = ${storeExpression(activationExpression('acc', activation), outputPrecision)};
      }
    }
    workgroupBarrier();
  }`);
      }
    }
  }
  const sourceRead = decoder
    ? (() => {
        const [blocks0, blocks1] = decoder.sourceBlocks;
        const coordinates = (source: 0 | 1) => source === decoder.upsampledSource
          ? `${inputRow(layout, `min(u32(inputY) / 2u, params.source${source}Height - 1u)`, source)} * params.source${source}Width + min(u32(inputX) / 2u, params.source${source}Width - 1u)`
          : `${inputRow(layout, 'u32(inputY)', source)} * params.source${source}Width + u32(inputX)`;
        return /* wgsl */ `if (block < ${blocks0}u) {
          value = input0[(${coordinates(0)}) * ${blocks0}u + block];
        } else {
          value = input1[(${coordinates(1)}) * ${blocks1}u + block - ${blocks0}u];
        }`;
      })()
    : `value = inputData[(${inputRow(layout, 'u32(inputY)')} * params.inputWidth + u32(inputX)) * ${inputBlocks}u + block];`;
  const params = decoder
    ? `struct Params {${rowParams(layout)}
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
@group(0) @binding(5) var<uniform> params: Params;`
    : `struct Params {${rowParams(layout)}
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
@group(0) @binding(3) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(4) var<uniform> params: Params;`;
  const imageWidth = decoder ? 'params.outputWidth' : 'params.inputWidth';
  const imageHeight = decoder ? 'params.outputHeight' : 'params.inputHeight';
  const needsF16 = precision === 'fp16' || outputPrecision === 'fp16' ||
    component === 'f16' || result === 'f16';
  return /* wgsl */ `${needsF16 ? 'enable f16;\n' : ''}${extensions}
${params}

var<workgroup> inputTile: array<${component}, ${buffers * haloRows * haloWidth * size}>;
var<workgroup> weightTile: array<${component}, ${buffers * 9 * size * outputChannels}>;
var<workgroup> resultTile: array<${result}, ${SUBGROUP_MATRIX_SUBGROUPS * tileWidth * size}>;

@compute @workgroup_size(${threads})
fn main(
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(subgroup_id) subgroup: u32,
  @builtin(subgroup_invocation_id) lane: u32
) {
  let tileX = workgroupId.x * ${tileWidth}u;
  let tileY = ${range.origin}workgroupId.y * ${SUBGROUP_MATRIX_TILE_HEIGHT}u;
  let blockBase = workgroupId.z * ${outputChannels / 4}u;
  let rowBase = subgroup * 2u;
  let resultBase = subgroup * ${tileWidth * size}u;
  ${declarations}

  ${subgroupMatrixChunkLoop(chunks, [
    {
      array: 'inputTile',
      vectors: haloRows * haloWidth * chunkBlocks,
      read: /* wgsl */ `let pixel = i / ${chunkBlocks}u;
      let block = stageChunk * ${chunkBlocks}u + i % ${chunkBlocks}u;
      let inputX = i32(tileX + pixel % ${haloWidth}u) - 1;
      let inputY = i32(tileY + pixel / ${haloWidth}u) - 1;
      if (block < ${inputBlocks}u && inputX >= 0 && inputY >= 0 &&
          ${range.halo}inputX < i32(${imageWidth}) && inputY < i32(${imageHeight})) {
        ${sourceRead}
      }`
    },
    {
      array: 'weightTile',
      vectors: 9 * size * outputChannels / 4,
      read: /* wgsl */ `let quad = i % ${outputChannels / 4}u;
      let row = i / ${outputChannels / 4}u;
      let tap = row / ${size}u;
      let inputChannel = stageChunk * ${size}u + row % ${size}u;
      let outputBlock = blockBase + quad;
      if (inputChannel < ${inputBlocks * 4}u && outputBlock < ${outputBlocks}u) {
        value = weights[((tap * ${inputBlocks}u + inputChannel / 4u) * ${outputBlocks}u + outputBlock) * 4u + inputChannel % 4u];
      }`
    }
  ], taps, threads, valueType, component, doubleBuffer)}

  ${epilogues.join('\n  ')}
}
`;
}

/**
 * Fused upsample/concat decoder convolution with the sub-pixel decomposition
 * (weights from `packSubpixelDecoderTensors`). Subgroup s computes output
 * phase (py, px) = (s >> 1, s & 1): rows py, py + 2, ... of the 8-row tile and
 * every other pixel from px, so each fragment holds S same-phase pixels and
 * each combined weight tile feeds all of the subgroup's fragments. The
 * upsampled source is staged at half resolution, where a fragment is S
 * contiguous source pixels; the other source keeps its 3x3 taps and loads
 * its fragments from the full-resolution halo with a two-pixel stride.
 */
export function createSubgroupMatrixSubpixelShader(
  precision: NativeUNetPrecision,
  outputPrecision: NativeUNetPrecision,
  activation: Conv2DNodeSpec['activation'],
  outputBlocks: number,
  config: NativeSubgroupMatrixConfig,
  outputFragments: number,
  sourceBlocks: readonly number[],
  upsampledSource: 0 | 1,
  doubleBuffer: boolean,
  layout?: KernelLayout
) {
  const size = config.size;
  const buffers = doubleBuffer ? 2 : 1;
  const component = config.componentType;
  const result = config.resultType;
  const tileWidth = SUBGROUP_MATRIX_TILE_WIDTH;
  const range = matrixRows(layout);
  const tileHeight = SUBGROUP_MATRIX_TILE_HEIGHT;
  const haloWidth = tileWidth + 2;
  const haloRows = tileHeight + 2;
  const upWidth = tileWidth / 2 + 2;
  const upRows = tileHeight / 2 + 2;
  const chunkBlocks = size / 4;
  const upBlocks = sourceBlocks[upsampledSource];
  const skipBlocks = sourceBlocks[1 - upsampledSource];
  const upChunks = Math.ceil(upBlocks / chunkBlocks);
  const skipChunks = Math.ceil(skipBlocks / chunkBlocks);
  const outputChannels = outputFragments * size;
  const rows = tileHeight / 2;
  const segments = tileWidth / 2 / size;
  const threads = SUBGROUP_MATRIX_SUBGROUPS * config.subgroupSize;
  const valueType = storageVecType(precision);
  const outputType = storageVecType(outputPrecision);
  const { left, right, load, store, multiplyAdd, declare, extensions } = subgroupMatrixDialect(config);
  const accumulator = (row: number, segment: number, fragment: number) =>
    `acc${row}_${segment}_${fragment}`;
  const declarations: string[] = [];
  for (let row = 0; row < rows; row++) {
    for (let segment = 0; segment < segments; segment++) {
      for (let fragment = 0; fragment < outputFragments; fragment++) {
        declarations.push(declare(accumulator(row, segment, fragment)));
      }
    }
  }
  const multiplyRows = (aOffset: (row: number, segment: number) => string, stride: string) => {
    const lines: string[] = [];
    for (let row = 0; row < rows; row++) {
      for (let segment = 0; segment < segments; segment++) {
        lines.push(`{
        let a = ${load(left, 'inputTile', `inputTileBase + ${aOffset(row, segment)}`, stride)};
        ${Array.from({ length: outputFragments }, (_, fragment) =>
          `${accumulator(row, segment, fragment)} = ${multiplyAdd}(a, b${fragment}, ${accumulator(row, segment, fragment)});`
        ).join('\n        ')}
      }`);
      }
    }
    return lines.join('\n      ');
  };
  const rightLoads = (matrix: string) => Array.from({ length: outputFragments }, (_, fragment) =>
    `let b${fragment} = ${load(right, 'weightTile', `weightTileBase + ${matrix} * ${size * outputChannels}u + ${fragment * size}u`, `${outputChannels}u`)};`
  ).join('\n      ');
  const sourceIndex = (source: 0 | 1, x: string, y: string) =>
    `(${inputRow(layout, y, source)} * params.source${source}Width + ${x}) * ${sourceBlocks[source]}u`;
  // Each half of a double-buffered array must fit the larger of the two loops.
  const inputVectors = Math.max(haloRows * haloWidth, upRows * upWidth) * chunkBlocks;
  const weightVectors = SUBPIXEL_MATRICES * size * outputChannels / 4;
  const weightStage = (matrices: number, blocks: number, base: number): SubgroupMatrixStage => ({
    array: 'weightTile',
    vectors: matrices * size * outputChannels / 4,
    stride: weightVectors,
    read: /* wgsl */ `let quad = i % ${outputChannels / 4}u;
      let row = i / ${outputChannels / 4}u;
      let matrix = row / ${size}u;
      let inputChannel = stageChunk * ${size}u + row % ${size}u;
      let outputBlock = blockBase + quad;
      if (inputChannel < ${blocks * 4}u && outputBlock < ${outputBlocks}u) {
        value = weights[${base}u + ((matrix * ${blocks}u + inputChannel / 4u) * ${outputBlocks}u + outputBlock) * 4u + inputChannel % 4u];
      }`
  });
  const inputStage = (rowsStaged: number, width: number, read: string): SubgroupMatrixStage => ({
    array: 'inputTile',
    vectors: rowsStaged * width * chunkBlocks,
    stride: inputVectors,
    read: /* wgsl */ `let pixel = i / ${chunkBlocks}u;
      let block = stageChunk * ${chunkBlocks}u + i % ${chunkBlocks}u;
      ${read}`
  });
  const upRead = /* wgsl */ `let inputX = i32(tileX / 2u + pixel % ${upWidth}u) - 1;
      let inputY = i32(tileY / 2u + pixel / ${upWidth}u) - 1;
      if (block < ${upBlocks}u && inputX >= 0 && inputY >= 0 &&
          ${range.upHalo}inputX < i32(params.source${upsampledSource}Width) && inputY < i32(params.source${upsampledSource}Height)) {
        value = input${upsampledSource}[${sourceIndex(upsampledSource, 'u32(inputX)', 'u32(inputY)')} + block];
      }`;
  const skipSource = (1 - upsampledSource) as 0 | 1;
  const skipRead = /* wgsl */ `let inputX = i32(tileX + pixel % ${haloWidth}u) - 1;
      let inputY = i32(tileY + pixel / ${haloWidth}u) - 1;
      if (block < ${skipBlocks}u && inputX >= 0 && inputY >= 0 &&
          ${range.halo}inputX < i32(params.outputWidth) && inputY < i32(params.outputHeight)) {
        value = input${skipSource}[${sourceIndex(skipSource, 'u32(inputX)', 'u32(inputY)')} + block];
      }`;
  const upMultiplies: string[] = [];
  for (let tapY = 0; tapY < 2; tapY++) {
    for (let tapX = 0; tapX < 2; tapX++) {
      // Source offsets of this tap for the subgroup's phase, plus the halo.
      upMultiplies.push(`{
      let matrix = phase * 4u + ${tapY * 2 + tapX}u;
      let offsetY = select(${SUBPIXEL_OFFSETS[0][tapY] + 1}u, ${SUBPIXEL_OFFSETS[1][tapY] + 1}u, phaseY == 1u);
      let offsetX = select(${SUBPIXEL_OFFSETS[0][tapX] + 1}u, ${SUBPIXEL_OFFSETS[1][tapX] + 1}u, phaseX == 1u);
      ${rightLoads('matrix')}
      ${multiplyRows((row, segment) => `((${row}u + offsetY) * ${upWidth}u + ${segment * size}u + offsetX) * ${size}u`, `${size}u`)}
    }`);
    }
  }
  const skipTapBody = `let ky = tap / 3u;
      let kx = tap % 3u;
      ${rightLoads('tap')}
      ${multiplyRows((row, segment) => `((phaseY + ${row * 2}u + ky) * ${haloWidth}u + phaseX + kx + ${segment * size * 2}u) * ${size}u`, `${size * 2}u`)}`;
  const skipTaps = subgroupMatrixTapLoop(config, skipTapBody);
  const epilogues: string[] = [];
  for (let row = 0; row < rows; row++) {
    for (let fragment = 0; fragment < outputFragments; fragment++) {
      epilogues.push(`{
    ${Array.from({ length: segments }, (_, segment) =>
      store('resultTile', `resultBase + ${segment * size * size}u`, accumulator(row, segment, fragment), `${size}u`)
    ).join('\n    ')}
    workgroupBarrier();
    let outputY = tileY + phaseY + ${row * 2}u;
    for (var e = lane; e < ${(tileWidth / 2) * chunkBlocks}u; e += ${config.subgroupSize}u) {
      let pixel = e / ${chunkBlocks}u;
      let outputX = tileX + phaseX + pixel * 2u;
      let outputBlock = blockBase + ${fragment * chunkBlocks}u + e % ${chunkBlocks}u;
      if (outputX < params.outputWidth && ${range.valid} && outputBlock < ${outputBlocks}u) {
        let base = resultBase + pixel * ${size}u + (e % ${chunkBlocks}u) * 4u;
        let acc = vec4<f32>(f32(resultTile[base]), f32(resultTile[base + 1u]),
          f32(resultTile[base + 2u]), f32(resultTile[base + 3u])) + bias[outputBlock];
        outputData[(${outputRow(layout, 'outputY')} * params.outputWidth + outputX) * ${outputBlocks}u + outputBlock] = ${storeExpression(activationExpression('acc', activation), outputPrecision)};
      }
    }
    workgroupBarrier();
  }`);
    }
  }
  const needsF16 = precision === 'fp16' || outputPrecision === 'fp16' ||
    component === 'f16' || result === 'f16';
  return /* wgsl */ `${needsF16 ? 'enable f16;\n' : ''}${extensions}
struct Params {${rowParams(layout)}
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

var<workgroup> inputTile: array<${component}, ${buffers * inputVectors * 4}>;
var<workgroup> weightTile: array<${component}, ${buffers * weightVectors * 4}>;
var<workgroup> resultTile: array<${result}, ${SUBGROUP_MATRIX_SUBGROUPS * (tileWidth / 2) * size}>;

@compute @workgroup_size(${threads})
fn main(
  @builtin(local_invocation_index) localIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(subgroup_id) subgroup: u32,
  @builtin(subgroup_invocation_id) lane: u32
) {
  let tileX = workgroupId.x * ${tileWidth}u;
  let tileY = ${range.origin}workgroupId.y * ${tileHeight}u;
  let blockBase = workgroupId.z * ${outputChannels / 4}u;
  let phase = subgroup;
  let phaseY = subgroup >> 1u;
  let phaseX = subgroup & 1u;
  let resultBase = subgroup * ${(tileWidth / 2) * size}u;
  ${declarations.join('\n  ')}

  ${subgroupMatrixChunkLoop(upChunks, [inputStage(upRows, upWidth, upRead), weightStage(SUBPIXEL_MATRICES, upBlocks, 0)],
    upMultiplies.join('\n    '), threads, valueType, component, doubleBuffer)}

  ${subgroupMatrixChunkLoop(skipChunks, [
    inputStage(haloRows, haloWidth, skipRead),
    weightStage(9, skipBlocks, SUBPIXEL_MATRICES * upBlocks * outputBlocks * 4)
  ], skipTaps, threads, valueType, component, doubleBuffer)}

  ${epilogues.join('\n  ')}
}
`;
}
