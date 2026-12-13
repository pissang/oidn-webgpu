import type { OIDNGPUDevice } from './gpuTypes.js';
import { createFinalRgbShader, sharedMemoryBytes as finalRgbSharedMemoryBytes } from './finalRgbShader.js';
import {
  optimizeModelGraph,
  type ExecutableModelNode,
  type FusedUpsampleConcatConvNodeSpec,
  type GraphOptimizationOptions,
  type ModelValueShape
} from './graphOptimizer.js';
import type { Conv2DNodeSpec, UNetModelGraph, ValidatedUNetModel } from './modelSpec.js';
import type {
  NativePipelineSpec,
  NativeSubgroupMatrixConfig,
  NativeUNetGemmOptions,
  NativeUNetGemmWorkgroup,
  NativeUNetKernel,
  NativeUNetKernelSetting,
  NativeUNetOptions,
  NativeUNetPrecision,
  NativeUNetPrecisionSetting
} from './nativeUNetCore.js';
import { blocksForChannels, SPATIAL_CONV_PATCH, SPATIAL_CONV_WORKGROUP, WORKGROUP_SIZE } from './kernels/common.js';
import {
  createConvShader,
  createFusedConvPoolShader,
  createMaxPoolShader,
  createSpatialConvShader,
  createSubgroupConvShader
} from './kernels/conv.js';
import {
  createFusedDecoderShader,
  createSpatialDecoderShader,
  createTiledDecoderShader,
  createTiledSubpixelDecoderShader
} from './kernels/decoder.js';
import { createTiledConvShader, gemmSharedSizes, gemmTile } from './kernels/gemm.js';
import { layoutKey, type KernelLayout } from './kernels/layout.js';
import {
  createQuadConvShader,
  createQuadDecoderShader,
  QUAD_INPUT_BLOCKS,
  QUAD_OUTPUT_BLOCKS,
  QUAD_OUTPUT_PAIRS,
  QUAD_TILE_HEIGHT,
  QUAD_TILE_WIDTH,
  quadHaloBytes
} from './kernels/quad.js';
import {
  createSubgroupMatrixConvShader,
  createSubgroupMatrixSubpixelShader,
  selectSubgroupMatrixConfig,
  SUBGROUP_MATRIX_MIN_WORKGROUPS,
  SUBGROUP_MATRIX_SUBGROUPS,
  SUBGROUP_MATRIX_TILE_HEIGHT,
  SUBGROUP_MATRIX_TILE_WIDTH,
  subgroupMatrixFragments,
  subgroupMatrixSharedBytes
} from './kernels/subgroupMatrix.js';

export function resolveNativeUNetPrecision(
  device: OIDNGPUDevice,
  requested: NativeUNetPrecisionSetting = 'auto'
): NativeUNetPrecision {
  const hasShaderF16 = device.features.has('shader-f16');
  if (requested === 'fp16' && !hasShaderF16) {
    throw new Error(
      'OIDN FP16 was requested but the OIDNGPUDevice does not have shader-f16 enabled'
    );
  }
  if (requested === 'auto') return hasShaderF16 ? 'fp16' : 'fp32';
  return requested;
}

/** Sources of a decoder that runs with the sub-pixel decomposition. */
export interface SubPixelDecoder {
  sourceBlocks: number[];
  upsampledSource: 0 | 1;
}

/**
 * Kernel choice for each model node: resolves precision, GEMM and
 * subgroup-matrix options against the device, and builds pipeline specs and
 * dispatch sizes. Shape-independent except for subgroup-matrix fragments.
 */
export class KernelSelection {
  readonly precision: NativeUNetPrecision;
  readonly kernelSetting: NativeUNetKernelSetting;
  readonly gemm: Readonly<Required<NativeUNetGemmOptions>>;
  readonly maxSpatialInputBlocks: number;
  readonly subgroupsAvailable: boolean;
  /** Selected configuration when the `subgroup-matrix` kernel can run. */
  readonly subgroupMatrix?: NativeSubgroupMatrixConfig;
  readonly subgroupMatrixOutputFragments: number;
  readonly subgroupMatrixSubPixel: boolean;
  readonly subgroupMatrixDoubleBuffer: boolean;
  /** Copy of the validated model graph without tensors. */
  readonly model: UNetModelGraph;
  /** Decoders whose weights are packed for the sub-pixel decomposition, by convolution id. */
  readonly subPixelDecoders = new Map<string, SubPixelDecoder>();
  private _subgroupMatrixFixedFragments: boolean;
  private _quadConvEnabled: boolean;
  private _quadConvLayers = new Set<string>();
  private _gemmByOutputBlocks = new Map<number, Readonly<Required<NativeUNetGemmOptions>>>();

  constructor(
    private _device: OIDNGPUDevice,
    model: ValidatedUNetModel,
    options: NativeUNetOptions,
    enableQuadConv: boolean
  ) {
    this.precision = resolveNativeUNetPrecision(
      _device,
      options.precision ?? 'auto'
    );
    this.kernelSetting = options.kernel ?? 'auto';
    const workgroupSize = options.gemm?.workgroupSize ?? [8, 8];
    this.gemm = Object.freeze({
      tilePolicy: options.gemm?.tilePolicy ?? (options.gemm?.workgroupSize ? 'fixed' : 'output-aligned'),
      decoderLoad: options.gemm?.decoderLoad ?? 'per-load',
      decoderSubPixel: options.gemm?.decoderSubPixel ?? (this.precision === 'fp16'),
      unrollRows: options.gemm?.unrollRows ?? false,
      poolLayout: options.gemm?.poolLayout ?? 'channels',
      sharedLayout: options.gemm?.sharedLayout ?? (this.precision === 'fp16' ? 'padded-input' : 'padded'),
      accumulationOrder: options.gemm?.accumulationOrder ?? 'k-major',
      finalLayer: options.gemm?.finalLayer ?? 'shared-auto',
      loadMode: options.gemm?.loadMode ?? 'native',
      addressMode: options.gemm?.addressMode ?? 'incremental',
      weightLayout: options.gemm?.weightLayout ?? 'k-major',
      rowsPerThread: options.gemm?.rowsPerThread ?? 8,
      workgroupSize: Object.freeze([workgroupSize[0], workgroupSize[1]]) as NativeUNetGemmWorkgroup
    });
    if (!['fixed', 'output-aligned'].includes(this.gemm.tilePolicy)) {
      throw new Error(`Unsupported GEMM tile policy: ${this.gemm.tilePolicy}`);
    }
    if (!['per-load', 'source-first'].includes(this.gemm.decoderLoad)) {
      throw new Error(`Unsupported GEMM decoder load: ${this.gemm.decoderLoad}`);
    }
    if (!['spatial', 'channels'].includes(this.gemm.poolLayout)) {
      throw new Error(`Unsupported GEMM pool layout: ${this.gemm.poolLayout}`);
    }
    if (!['linear', 'padded', 'padded-input', 'padded-weights'].includes(this.gemm.sharedLayout)) {
      throw new Error(`Unsupported GEMM shared layout: ${this.gemm.sharedLayout}`);
    }
    if (!['k-major', 'row-major'].includes(this.gemm.accumulationOrder)) {
      throw new Error(`Unsupported GEMM accumulation order: ${this.gemm.accumulationOrder}`);
    }
    if (!['direct', 'shared-input', 'shared-input-weights', 'shared-auto'].includes(this.gemm.finalLayer)) {
      throw new Error(`Unsupported GEMM final layer: ${this.gemm.finalLayer}`);
    }
    if (!['native', 'packed-weights', 'packed-all'].includes(this.gemm.loadMode)) {
      throw new Error(`Unsupported GEMM load mode: ${this.gemm.loadMode}`);
    }
    if (!['analytic', 'incremental', 'base-offset'].includes(this.gemm.addressMode)) {
      throw new Error(`Unsupported GEMM address mode: ${this.gemm.addressMode}`);
    }
    if (!['output-major', 'k-major'].includes(this.gemm.weightLayout)) {
      throw new Error(`Unsupported GEMM weight layout: ${this.gemm.weightLayout}`);
    }
    const tile = gemmTile(this.gemm);
    const tileStorageBytes =
      (gemmSharedSizes(this.gemm).input + gemmSharedSizes(this.gemm).weights) *
      4 * (this.precision === 'fp16' ? 2 : 4);
    if (
      ![2, 4, 8].includes(tile.rowsPerThread) ||
      ![4, 8, 16].includes(tile.workgroupX) ||
      ![4, 8].includes(tile.workgroupY) ||
      workgroupSize.length !== 2 ||
      tile.workgroupX > _device.limits.maxComputeWorkgroupSizeX ||
      tile.workgroupY > _device.limits.maxComputeWorkgroupSizeY ||
      tile.workgroupX * tile.workgroupY > _device.limits.maxComputeInvocationsPerWorkgroup ||
      tileStorageBytes > _device.limits.maxComputeWorkgroupStorageSize
    ) {
      throw new Error('Unsupported GEMM tile configuration for this OIDNGPUDevice');
    }
    this.subgroupsAvailable = _device.features.has(
      'subgroups'
    );
    const limits = _device.limits;
    this._quadConvEnabled =
      enableQuadConv && this.kernelSetting === 'auto' && !options.gemm &&
      this.precision === 'fp16' && this.subgroupsAvailable &&
      model.spec.family === 'oidn-unet-small' &&
      limits.maxComputeWorkgroupSizeX >= QUAD_TILE_WIDTH / 2 &&
      limits.maxComputeWorkgroupSizeY >= QUAD_TILE_HEIGHT / 2 &&
      limits.maxComputeInvocationsPerWorkgroup >= QUAD_TILE_WIDTH * QUAD_TILE_HEIGHT / 4 * QUAD_OUTPUT_PAIRS &&
      limits.maxComputeWorkgroupStorageSize >= quadHaloBytes(QUAD_INPUT_BLOCKS, QUAD_TILE_HEIGHT);
    const matrixOptions = options.subgroupMatrix ?? {};
    const matrixConfig = this.kernelSetting === 'subgroup-matrix'
      ? selectSubgroupMatrixConfig(_device, matrixOptions.accumulation)
      : undefined;
    this.subgroupMatrixOutputFragments = matrixConfig
      ? subgroupMatrixFragments(matrixConfig, matrixOptions)
      : 0;
    this.subgroupMatrixSubPixel = matrixOptions.subPixel ?? true;
    this._subgroupMatrixFixedFragments = matrixOptions.outputFragments !== undefined;
    const fitsSharedMemory = (doubleBuffer: boolean) => matrixConfig !== undefined &&
      subgroupMatrixSharedBytes(
        matrixConfig, this.subgroupMatrixOutputFragments, this.subgroupMatrixSubPixel, doubleBuffer
      ) <= _device.limits.maxComputeWorkgroupStorageSize;
    // A 16x16 matrix with two fragments can exceed a browser's 32 KiB limit.
    // Keep hardware matrices available with one fragment before using GEMM.
    if (matrixConfig && matrixOptions.outputFragments === undefined && !fitsSharedMemory(false)) {
      this.subgroupMatrixOutputFragments = 1;
    }
    this.subgroupMatrixDoubleBuffer = (matrixOptions.doubleBuffer ?? false) && fitsSharedMemory(true);
    if (
      matrixConfig &&
      SUBGROUP_MATRIX_SUBGROUPS * matrixConfig.subgroupSize <= _device.limits.maxComputeInvocationsPerWorkgroup &&
      SUBGROUP_MATRIX_SUBGROUPS * matrixConfig.subgroupSize <= _device.limits.maxComputeWorkgroupSizeX &&
      fitsSharedMemory(this.subgroupMatrixDoubleBuffer)
    ) {
      this.subgroupMatrix = matrixConfig;
    }
    this.maxSpatialInputBlocks =
      this.precision === 'fp16' &&
      _device.limits.maxComputeInvocationsPerWorkgroup >=
        SPATIAL_CONV_WORKGROUP * SPATIAL_CONV_WORKGROUP &&
      _device.limits.maxComputeWorkgroupSizeX >= SPATIAL_CONV_WORKGROUP &&
      _device.limits.maxComputeWorkgroupSizeY >= SPATIAL_CONV_WORKGROUP
        ? Math.floor(
            _device.limits.maxComputeWorkgroupStorageSize /
              (SPATIAL_CONV_PATCH * SPATIAL_CONV_PATCH * 4 * 2)
          )
        : 0;

    if (
      model.inputChannels % 3 !== 0 ||
      model.inputChannels < 3 ||
      model.inputChannels > 9
    ) {
      throw new Error(
        `Native OIDN expects 3, 6, or 9 input channels, got ${model.inputChannels}`
      );
    }
    this.model = {
      spec: model.spec,
      inputChannels: model.inputChannels,
      outputChannels: model.outputChannels,
      channelsByValue: new Map(model.channelsByValue),
      convChannels: new Map(model.convChannels)
    };
    const graph = optimizeModelGraph(this.model, { fuseConvPool: false });
    if (this._quadConvEnabled) {
      // These are the measured narrow convolutions in the Small and Base
      // models, which share a graph descriptor.
      for (const node of graph.nodes) {
        if (node.op !== 'conv2d' || node.activation !== 'relu' || node.id === this.model.spec.output) continue;
        const { inputChannels, outputChannels } = this.model.convChannels.get(node.id)!;
        if (outputChannels !== QUAD_OUTPUT_BLOCKS * 4 ||
            limits.maxComputeWorkgroupStorageSize < quadHaloBytes(blocksForChannels(inputChannels), QUAD_TILE_HEIGHT / 2)) continue;
        const encoder = node.id === 'enc_conv1' || node.id === 'enc_conv2' ||
          node.id === 'enc_conv3' || node.id === 'enc_conv4';
        if ((encoder && inputChannels === 32) ||
            (node.id === 'dec_conv1b' && (inputChannels === 32 || inputChannels === 64)) ||
            (node.id === 'dec_conv2b' && inputChannels === 64)) {
          this._quadConvLayers.add(node.id);
        }
      }
    }
    for (const node of graph.nodes) {
      if (node.op === 'fusedUpsampleConcatConv2d') {
        const decoder = this.subPixelDecoder(node);
        if (decoder) this.subPixelDecoders.set(node.conv.id, decoder);
      }
      if (
        node.op !== 'conv2d' &&
        node.op !== 'maxPool2d' &&
        node.op !== 'fusedUpsampleConcatConv2d'
      ) {
        throw new Error(
          `Native OIDN descriptor ${model.spec.id} leaves unsupported ` +
            `${node.op} node ${node.id} after graph optimization`
        );
      }
    }
  }

  /** The convolution runs on the browser-only quad kernel. */
  isQuadLayer(id: string) {
    return this._quadConvLayers.has(id);
  }

  /**
   * The kernel of a node. A layout selects arena bindings or row-strip
   * addressing; kernels without row support throw for a row layout.
   */
  pipelineSpec(
    node: ExecutableModelNode,
    isFinal: boolean,
    fragments = this.subgroupMatrixOutputFragments,
    layout?: KernelLayout
  ): NativePipelineSpec {
    const spec = this._kernelSpec(node, isFinal, fragments, layout);
    if (layout?.rows && !spec.rowTile) throw new Error(`Unsupported layered kernel ${spec.key}`);
    return layout ? { ...spec, key: layoutKey(layout) + spec.key } : spec;
  }

  private _kernelSpec(
    node: ExecutableModelNode,
    isFinal: boolean,
    fragments: number,
    layout: KernelLayout | undefined
  ): NativePipelineSpec {
    const rows = layout?.rows !== undefined;
    if (node.op === 'conv2d') {
      const outputPrecision = isFinal ? 'fp32' : this.precision;
      const inputBlocks = blocksForChannels(
        this.model.convChannels.get(node.id)!.inputChannels
      );
      const outputBlocks = blocksForChannels(
        this.model.convChannels.get(node.id)!.outputChannels
      );
      const gemm = this._gemmForOutput(outputBlocks);
      const kernel = this.selectConvKernel(inputBlocks, isFinal, node.id);
      const cacheFinalWeights = gemm.finalLayer === 'shared-input-weights' ||
        (gemm.finalLayer === 'shared-auto' &&
          finalRgbSharedMemoryBytes(this.precision, inputBlocks, true) <=
            this._device.limits.maxComputeWorkgroupStorageSize);
      if (
        kernel !== 'subgroup-matrix' &&
        isFinal && this.model.convChannels.get(node.id)!.outputChannels === 3 &&
        (this.kernelSetting === 'auto' || this.kernelSetting === 'implicit-gemm' ||
          this.kernelSetting === 'subgroup-matrix') &&
        gemm.finalLayer !== 'direct' &&
        this._device.limits.maxComputeWorkgroupSizeX >= 8 &&
        this._device.limits.maxComputeWorkgroupSizeY >= 8 &&
        this._device.limits.maxComputeInvocationsPerWorkgroup >= 64 &&
        finalRgbSharedMemoryBytes(this.precision, inputBlocks, cacheFinalWeights) <=
          this._device.limits.maxComputeWorkgroupStorageSize
      ) {
        return {
          key: `conv-final-rgb/${this.precision}/${node.activation}/in${inputBlocks}/weights-${cacheFinalWeights ? 'shared' : 'storage'}`,
          kernel: 'direct',
          code: createFinalRgbShader(this.precision, node.activation, inputBlocks, cacheFinalWeights, layout),
          rowTile: rows ? { kind: 'rgb', width: 8, height: 8 } : undefined
        };
      }
      if (this._quadConvLayers.has(node.id)) return this._quadPipelineSpec(inputBlocks, false, layout);
      if (kernel === 'subgroup-matrix') {
        return this._subgroupMatrixSpec(
          `conv/${node.activation}/in${inputBlocks}/out${outputBlocks}`,
          outputPrecision,
          node.activation,
          inputBlocks,
          outputBlocks,
          fragments,
          undefined,
          false,
          layout
        );
      }
      const key =
        `conv-${kernel}/${this.precision}/` +
        `${outputPrecision}/${node.activation}/` +
        `in${inputBlocks}/out${outputBlocks}` +
        (kernel === 'implicit-gemm'
          ? `/address-${gemm.addressMode}/weights-${gemm.weightLayout}-v1` +
            `/tile-${gemm.workgroupSize.join('x')}-r${gemm.rowsPerThread}/loads-${gemm.loadMode}/shared-${gemm.sharedLayout}/acc-${gemm.accumulationOrder}/unroll-${Number(gemm.unrollRows)}`
          : '');
      return {
        key,
        kernel,
        code: kernel === 'implicit-gemm'
          ? createTiledConvShader(
              this.precision,
              outputPrecision,
              node.activation,
              inputBlocks,
              outputBlocks,
              gemm,
              layout
            )
          : kernel === 'spatial'
            ? createSpatialConvShader(
                this.precision,
                outputPrecision,
                node.activation,
                inputBlocks,
                outputBlocks,
                layout
              )
            : kernel === 'subgroup'
              ? createSubgroupConvShader(
                  this.precision,
                  outputPrecision,
                  node.activation,
                  inputBlocks,
                  outputBlocks,
                  layout
                )
              : createConvShader(
                  this.precision,
                  outputPrecision,
                  node.activation,
                  inputBlocks,
                  outputBlocks,
                  layout
                ),
        rowTile: rows && kernel === 'implicit-gemm'
          ? { kind: 'gemm', width: gemmTile(gemm).tileM, height: 1 }
          : undefined
      };
    }
    if (node.op === 'maxPool2d') {
      const outputBlocks = blocksForChannels(
        this.model.channelsByValue.get(node.id)!
      );
      const coalesced = this._coalescedPool();
      const key = `max-pool/${this.precision}/out${outputBlocks}/${coalesced ? 'channels' : 'spatial'}`;
      return {
        key,
        kernel: 'direct',
        code: createMaxPoolShader(this.precision, outputBlocks, coalesced, layout),
        rowTile: rows ? { kind: 'pool', width: 8, height: 8 } : undefined
      };
    }
    if (node.op === 'fusedConvReluMaxPool2d') {
      const inputBlocks = blocksForChannels(
        this.model.convChannels.get(node.conv.id)!.inputChannels
      );
      const outputBlocks = blocksForChannels(
        this.model.convChannels.get(node.conv.id)!.outputChannels
      );
      if (this._quadConvLayers.has(node.conv.id)) return this._quadPipelineSpec(inputBlocks, true, layout);
      if (this._matrixPool()) {
        return this._subgroupMatrixSpec(
          `conv-pool/${node.conv.activation}/in${inputBlocks}/out${outputBlocks}`,
          this.precision, node.conv.activation, inputBlocks, outputBlocks, fragments, undefined, true, layout
        );
      }
      const key =
        `conv-pool/${this.precision}/${node.conv.activation}/` +
        `in${inputBlocks}/out${outputBlocks}`;
      return {
        key,
        kernel: 'direct',
        code: createFusedConvPoolShader(
          this.precision,
          node.conv.activation,
          inputBlocks,
          outputBlocks,
          layout
        )
      };
    }
    if (node.op === 'fusedUpsampleConcatConv2d') {
      if (node.inputs.length !== 2) {
        throw new Error(`Native fused decoder ${node.id} requires two inputs`);
      }
      const sourceBlocks = node.inputs.map((input) =>
        blocksForChannels(this.model.channelsByValue.get(input.value)!)
      );
      const upsampledSource = node.inputs.findIndex((input) => input.upsample);
      if (upsampledSource !== 0 && upsampledSource !== 1) {
        throw new Error(`Native fused decoder ${node.id} has no upsample input`);
      }
      const inputBlocks = sourceBlocks[0] + sourceBlocks[1];
      const outputPrecision = isFinal ? 'fp32' : this.precision;
      const selectedKernel = this.selectConvKernel(inputBlocks, isFinal);
      // The subgroup broadcast path currently targets the common standalone
      // convolution layout; fused decoder reads use the direct kernel.
      const kernel = selectedKernel === 'subgroup'
        ? 'direct'
        : selectedKernel;
      const outputBlocks = blocksForChannels(
        this.model.convChannels.get(node.conv.id)!.outputChannels
      );
      // The final upsampling stage of Small has eight low-resolution blocks
      // and only the raw RGB features on the skip. Reuse the subpixel weights.
      if (this._quadConvEnabled && node.id === 'dec_conv1a' && node.conv.activation === 'relu' &&
          upsampledSource === 0 && sourceBlocks[0] === 8 && sourceBlocks[1] <= 3 &&
          outputBlocks === QUAD_OUTPUT_BLOCKS && this.subPixelDecoder(node)) {
        return {
          key: `decoder-spatial-quad/in${sourceBlocks.join('+')}`,
          kernel: 'spatial',
          quad: true,
          code: createQuadDecoderShader(sourceBlocks[1], sourceBlocks[0], layout),
          rowTile: rows ? { kind: 'quad-decoder', width: QUAD_TILE_WIDTH, height: QUAD_TILE_HEIGHT } : undefined
        };
      }
      if (kernel === 'subgroup-matrix' && this.subPixelDecoder(node)) {
        const config = this.subgroupMatrix!;
        return {
          key: `subgroup-matrix-subpixel/${this.precision}/${outputPrecision}/` +
            `${config.dialect}/${config.componentType}-${config.resultType}-${config.size}-sg${config.subgroupSize}/` +
            `n${fragments}${this.subgroupMatrixDoubleBuffer ? '-db' : ''}/${node.conv.activation}/${sourceBlocks.join('+')}/out${outputBlocks}/up${upsampledSource}`,
          kernel: 'subgroup-matrix',
          rowTile: rows ? { kind: 'matrix', width: SUBGROUP_MATRIX_TILE_WIDTH, height: SUBGROUP_MATRIX_TILE_HEIGHT } : undefined,
          code: createSubgroupMatrixSubpixelShader(
            this.precision,
            outputPrecision,
            node.conv.activation,
            outputBlocks,
            config,
            fragments,
            sourceBlocks,
            upsampledSource,
            this.subgroupMatrixDoubleBuffer,
            layout
          )
        };
      }
      if (kernel === 'subgroup-matrix') {
        return this._subgroupMatrixSpec(
          `decoder/${node.conv.activation}/${sourceBlocks.join('+')}/out${outputBlocks}/up${upsampledSource}`,
          outputPrecision,
          node.conv.activation,
          inputBlocks,
          outputBlocks,
          fragments,
          { sourceBlocks, upsampledSource },
          false,
          layout
        );
      }
      const gemm = this._gemmForOutput(outputBlocks);
      const subPixel = kernel === 'implicit-gemm' && this.subPixelDecoder(node) !== undefined;
      const key =
        `decoder-${kernel}${subPixel ? '-subpixel' : ''}/${this.precision}/${outputPrecision}/` +
        `${node.conv.activation}/` +
        `${sourceBlocks.join('+')}/out${outputBlocks}/up${upsampledSource}` +
        (kernel === 'implicit-gemm'
          ? `/address-${gemm.addressMode}/weights-${gemm.weightLayout}-v1` +
            `/tile-${gemm.workgroupSize.join('x')}-r${gemm.rowsPerThread}/loads-${gemm.loadMode}/shared-${gemm.sharedLayout}/acc-${gemm.accumulationOrder}/unroll-${Number(gemm.unrollRows)}/decoder-${gemm.decoderLoad}`
          : '');
      return {
        key,
        kernel,
        code: kernel === 'implicit-gemm'
          ? (subPixel ? createTiledSubpixelDecoderShader : createTiledDecoderShader)(
              this.precision,
              outputPrecision,
              node.conv.activation,
              sourceBlocks,
              upsampledSource,
              outputBlocks,
              gemm,
              layout
            )
          : kernel === 'spatial'
            ? createSpatialDecoderShader(
                this.precision,
                outputPrecision,
                node.conv.activation,
                sourceBlocks,
                upsampledSource,
                outputBlocks,
                layout
              )
            : createFusedDecoderShader(
              this.precision,
              outputPrecision,
              node.conv.activation,
              sourceBlocks,
              upsampledSource,
              outputBlocks,
              layout
            ),
        rowTile: rows && subPixel ? { kind: 'subpixel', width: gemmTile(gemm).tileM, height: 1 } : undefined
      };
    }
    throw new Error(
      `Native OIDN does not implement unfused ${node.op} node ${node.id}`
    );
  }

  /** The decoder's sources when it runs with the sub-pixel decomposition. */
  subPixelDecoder(node: FusedUpsampleConcatConvNodeSpec) {
    if (node.id === this.model.spec.output || node.inputs.length !== 2) {
      return undefined;
    }
    const kernel = this.selectConvKernel(
      blocksForChannels(this.model.convChannels.get(node.conv.id)!.inputChannels), false
    );
    if (!(kernel === 'subgroup-matrix' && this.subgroupMatrixSubPixel) &&
        !(kernel === 'implicit-gemm' && this.gemm.decoderSubPixel && this.gemm.weightLayout === 'k-major')) {
      return undefined;
    }
    const upsampledSource = node.inputs[0].upsample ? 0 : node.inputs[1].upsample ? 1 : -1;
    if (upsampledSource === -1) return undefined;
    return {
      sourceBlocks: node.inputs.map((input) =>
        blocksForChannels(this.model.channelsByValue.get(input.value)!)
      ),
      upsampledSource: upsampledSource as 0 | 1
    };
  }

  private _subgroupMatrixSpec(
    key: string,
    outputPrecision: NativeUNetPrecision,
    activation: Conv2DNodeSpec['activation'],
    inputBlocks: number,
    outputBlocks: number,
    fragments: number,
    decoder?: { sourceBlocks: readonly number[]; upsampledSource: 0 | 1 },
    pool = false,
    layout?: KernelLayout
  ): NativePipelineSpec {
    const config = this.subgroupMatrix!;
    return {
      key: `subgroup-matrix/${this.precision}/${outputPrecision}/` +
        `${config.dialect}/${config.componentType}-${config.resultType}-${config.size}-sg${config.subgroupSize}/` +
        `n${fragments}${this.subgroupMatrixDoubleBuffer ? '-db' : ''}/${key}`,
      kernel: 'subgroup-matrix',
      rowTile: layout?.rows ? {
        kind: pool ? 'matrix-pool' : 'matrix', width: SUBGROUP_MATRIX_TILE_WIDTH, height: SUBGROUP_MATRIX_TILE_HEIGHT
      } : undefined,
      code: createSubgroupMatrixConvShader(
        this.precision,
        outputPrecision,
        activation,
        inputBlocks,
        outputBlocks,
        config,
        fragments,
        this.subgroupMatrixDoubleBuffer,
        decoder,
        pool,
        layout
      )
    };
  }

  /**
   * Output fragments per workgroup for a subgroup-matrix layer: the default
   * unless that leaves fewer than SUBGROUP_MATRIX_MIN_WORKGROUPS workgroups,
   * where one fragment keeps more of the GPU busy (low-resolution layers).
   * Never more fragments than the output channels fill (the final RGB layer).
   */
  fragmentsFor(shape: ModelValueShape) {
    const fragments = Math.min(
      this.subgroupMatrixOutputFragments,
      Math.ceil(blocksForChannels(shape.channels) * 4 / this.subgroupMatrix!.size)
    );
    if (this._subgroupMatrixFixedFragments || fragments === 1) return fragments;
    const workgroups = Math.ceil(shape.width / SUBGROUP_MATRIX_TILE_WIDTH) *
      Math.ceil(shape.height / SUBGROUP_MATRIX_TILE_HEIGHT) *
      Math.ceil(blocksForChannels(shape.channels) * 4 / (fragments * this.subgroupMatrix!.size));
    return workgroups < SUBGROUP_MATRIX_MIN_WORKGROUPS ? 1 : fragments;
  }

  // Wider output tiles reuse each input load across twice as many channels.
  // Require full output blocks and keep the validated base tile as fallback.
  private _gemmForOutput(outputBlocks: number): Readonly<Required<NativeUNetGemmOptions>> {
    if (this.gemm.tilePolicy !== 'output-aligned' ||
        this.gemm.workgroupSize[0] !== 8 || outputBlocks <= 0 || outputBlocks % 16 !== 0) {
      return this.gemm;
    }
    const cached = this._gemmByOutputBlocks.get(outputBlocks);
    if (cached) return cached;
    const candidate = Object.freeze({
      ...this.gemm,
      workgroupSize: Object.freeze([16, this.gemm.workgroupSize[1]]) as NativeUNetGemmWorkgroup
    });
    const tile = gemmTile(candidate);
    const sizes = gemmSharedSizes(candidate);
    const limits = this._device.limits;
    const fits = tile.workgroupX <= limits.maxComputeWorkgroupSizeX &&
      tile.workgroupY <= limits.maxComputeWorkgroupSizeY &&
      tile.workgroupX * tile.workgroupY <= limits.maxComputeInvocationsPerWorkgroup &&
      (sizes.input + sizes.weights) * 4 * (this.precision === 'fp16' ? 2 : 4) <= limits.maxComputeWorkgroupStorageSize;
    const selected = fits ? candidate : this.gemm;
    this._gemmByOutputBlocks.set(outputBlocks, selected);
    return selected;
  }

  // Keep fusion on the Large native 8x8 mixed-precision configuration measured
  // on Metal. Other matrix shapes retain separate pooling.
  private _matrixPool() {
    const config = this.subgroupMatrix;
    return this.model.spec.family === 'oidn-unet-large' && this.precision === 'fp16' &&
      config?.dialect === 'naga' && config.size === 8 && config.subgroupSize === 32 &&
      config.componentType === 'f16' && config.resultType === 'f32';
  }

  convPoolOptions(): GraphOptimizationOptions {
    return this._matrixPool()
      ? { fuseConvPool: true }
      : { fuseConvPool: this._quadConvLayers.size > 0, fuseConvPoolLayers: this._quadConvLayers };
  }

  private _quadTileHeight(inputBlocks: number) {
    return this._device.limits.maxComputeWorkgroupStorageSize >= quadHaloBytes(inputBlocks, QUAD_TILE_HEIGHT)
      ? QUAD_TILE_HEIGHT
      : QUAD_TILE_HEIGHT / 2;
  }

  private _quadPipelineSpec(inputBlocks: number, pool: boolean, layout?: KernelLayout): NativePipelineSpec {
    const tileHeight = this._quadTileHeight(inputBlocks);
    return {
      key: `conv-spatial-quad/in${inputBlocks}/${pool ? 'pool' : 'relu'}/h${tileHeight}`,
      kernel: 'spatial',
      quad: true,
      code: createQuadConvShader(inputBlocks, pool, tileHeight, layout),
      rowTile: layout?.rows
        ? { kind: pool ? 'quad-pool' : 'quad', width: QUAD_TILE_WIDTH, height: tileHeight }
        : undefined
    };
  }

  private _coalescedPool() {
    return this.gemm.poolLayout === 'channels' &&
      (this.kernelSetting === 'auto' || this.kernelSetting === 'implicit-gemm' ||
        this.kernelSetting === 'subgroup-matrix');
  }

  selectConvKernel(
    inputBlocks: number,
    isFinal: boolean,
    id?: string
  ): NativeUNetKernel {
    const spatialFits =
      this.precision === 'fp16' &&
      inputBlocks <= this.maxSpatialInputBlocks;
    if (this.kernelSetting === 'direct') return 'direct';
    if (this.kernelSetting === 'spatial') {
      return spatialFits ? 'spatial' : 'direct';
    }
    if (this.kernelSetting === 'implicit-gemm') {
      return isFinal ? 'direct' : 'implicit-gemm';
    }
    if (this.kernelSetting === 'subgroup') {
      return this.subgroupsAvailable ? 'subgroup' : 'direct';
    }
    if (this.kernelSetting === 'subgroup-matrix') {
      // The 64-thread final RGB kernel is far below matrix throughput on
      // native M4 Max; Chrome keeps it until measured there.
      if (isFinal) return this.subgroupMatrix?.dialect === 'naga' ? 'subgroup-matrix' : 'direct';
      return this.subgroupMatrix ? 'subgroup-matrix' : 'implicit-gemm';
    }
    if (!isFinal) return id && this._quadConvLayers.has(id) ? 'spatial' : 'implicit-gemm';
    return 'direct';
  }


  dispatchGroups(
    node: ExecutableModelNode,
    outputShape: ModelValueShape,
    kernel: NativeUNetKernel,
    quad: boolean,
    fragments: number
  ): [number, number, number] {
    const outputBlocks = blocksForChannels(outputShape.channels);
    if (node.op === 'maxPool2d' && this._coalescedPool()) {
      const groupsX = Math.ceil(outputShape.width * outputBlocks / WORKGROUP_SIZE);
      const maxGroups = this._device.limits.maxComputeWorkgroupsPerDimension;
      // Wide channel rows continue in Z instead of exceeding the X limit.
      return [Math.min(groupsX, maxGroups), Math.ceil(outputShape.height / WORKGROUP_SIZE),
        Math.ceil(groupsX / maxGroups)];
    }
    if (kernel === 'subgroup-matrix') {
      const scale = node.op === 'fusedConvReluMaxPool2d' ? 2 : 1;
      return [Math.ceil(outputShape.width * scale / SUBGROUP_MATRIX_TILE_WIDTH),
        Math.ceil(outputShape.height * scale / SUBGROUP_MATRIX_TILE_HEIGHT),
        Math.ceil(outputBlocks / (fragments * this.subgroupMatrix!.size / 4))];
    }
    if (quad) {
      const pool = node.op === 'fusedConvReluMaxPool2d';
      const convId = pool ? node.conv.id : node.id;
      const inputBlocks = blocksForChannels(this.model.convChannels.get(convId)!.inputChannels);
      const scale = pool ? 2 : 1;
      const tileHeight = node.op === 'fusedUpsampleConcatConv2d'
        ? QUAD_TILE_HEIGHT
        : this._quadTileHeight(inputBlocks);
      return [Math.ceil(outputShape.width * scale / QUAD_TILE_WIDTH),
        Math.ceil(outputShape.height * scale / tileHeight), 1];
    }
    if (kernel === 'implicit-gemm') {
      const tile = gemmTile(this._gemmForOutput(outputBlocks));
      const subPixel = node.op === 'fusedUpsampleConcatConv2d' && this.subPixelDecoder(node) !== undefined;
      const pixels = subPixel ? Math.ceil(outputShape.width / 2) * Math.ceil(outputShape.height / 2)
        : outputShape.width * outputShape.height;
      return [Math.ceil(pixels / tile.tileM), Math.ceil(outputBlocks / tile.tileNBlocks), subPixel ? 4 : 1];
    }
    return [Math.ceil(outputShape.width / WORKGROUP_SIZE), Math.ceil(outputShape.height / WORKGROUP_SIZE), outputBlocks];
  }
}
