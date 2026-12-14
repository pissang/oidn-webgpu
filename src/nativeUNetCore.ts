import {
  BufferUsage,
  type OIDNGPUBindGroup,
  type OIDNGPUBindGroupEntry,
  type OIDNGPUBuffer,
  type OIDNGPUCommandEncoder,
  type OIDNGPUComputePipeline,
  type OIDNGPUDevice,
  type OIDNGPUQuerySet
} from './gpuTypes.js';
import {
  planModelExecution,
  type ExecutableModelNode,
  type GraphOptimizationOptions,
  type ModelExecutionPlan,
  type ModelValueShape
} from './graphOptimizer.js';
import type { UNetModelGraph, ValidatedUNetModel } from './modelSpec.js';
import { OIDNResourceTracker, type OIDNResourceSnapshot } from './resourceTracker.js';
import { KernelSelection, resolveNativeUNetPrecision } from './kernelSelection.js';
import { layeredNetwork } from './layeredNetwork.js';
import type { LayeredPlan } from './layeredPlan.js';
import { tileFootprint, type TileKernels } from './tileFootprint.js';
import { planActivationSlots } from './activationPlan.js';
import { blocksForChannels, roundUp, WORKGROUP_SIZE } from './kernels/common.js';
import { createInputPackShader } from './kernels/inputPack.js';
import type { KernelLayout, RowTile } from './kernels/layout.js';
import { selectSubgroupMatrixConfig } from './kernels/subgroupMatrix.js';
import {
  createUniformBuffer,
  packConvTensors,
  packSubpixelDecoderTensors,
  type PackedConvBuffers
} from './kernels/weights.js';

export { createInputPackShader, selectSubgroupMatrixConfig, resolveNativeUNetPrecision };

export type NativeUNetPrecision = 'fp32' | 'fp16';
export type NativeUNetPrecisionSetting = NativeUNetPrecision | 'auto';
export type NativeUNetKernel =
  | 'direct'
  | 'implicit-gemm'
  | 'spatial'
  | 'subgroup'
  | 'subgroup-matrix';
export type NativeUNetKernelSetting = NativeUNetKernel | 'auto';
export type NativeUNetGemmWorkgroup = readonly [4 | 8 | 16, 4 | 8];

export interface NativeUNetGemmOptions {
  /** Internal per-layer tile selection; explicit workgroup sizes remain fixed by default. */
  tilePolicy?: 'fixed' | 'output-aligned';
  /** Internal decoder source-branch scheduling experiment. */
  decoderLoad?: 'per-load' | 'source-first';
  /** Sub-pixel GEMM decoder experiment; defaults to FP16 with K-major weights. */
  decoderSubPixel?: boolean;
  /** Expand register-tile rows for native shader robustness; off by default in browsers. */
  unrollRows?: boolean;
  /** Internal pooling dispatch experiment for the GEMM execution path. */
  poolLayout?: 'spatial' | 'channels';
  /** Internal shared-memory padding experiment; does not change storage ABI. */
  sharedLayout?: 'linear' | 'padded' | 'padded-input' | 'padded-weights';
  /** Internal loop scheduling experiment; each output keeps the same K order. */
  accumulationOrder?: 'k-major' | 'row-major';
  /** Internal final-convolution experiments; retains the original FP16 partial order. */
  finalLayer?: 'direct' | 'shared-input' | 'shared-input-weights' | 'shared-auto';
  /** Internal load-layout experiments; packed loads preserve the FP16 storage bits. */
  loadMode?: 'native' | 'packed-weights' | 'packed-all';
  /** Incremental addressing (default), or the original analytic path for A/B comparisons. */
  addressMode?: 'analytic' | 'incremental' | 'base-offset';
  /** K-major (default) coalesces neighboring output-block loads; output-major preserves the old ABI. */
  weightLayout?: 'output-major' | 'k-major';
  /** Register tile height (default 8). The K reduction grouping stays fixed. */
  rowsPerThread?: 2 | 4 | 8;
  /** Workgroup width/height (default [8, 8]); width also selects output channel blocks. */
  workgroupSize?: NativeUNetGemmWorkgroup;
}

/** Square multiply-add shape selected from `chromium-experimental-subgroup-matrix`. */
export interface NativeSubgroupMatrixConfig {
  componentType: 'f16' | 'f32';
  resultType: 'f16' | 'f32';
  /** M = N = K. */
  size: 8 | 16;
  subgroupSize: number;
  /**
   * WGSL spelling: Chrome's `chromium_experimental_subgroup_matrix`, or
   * wgpu/Naga's `wgpu_cooperative_matrix` for native hosts.
   */
  dialect: 'tint' | 'naga';
}

/** Experimental subgroup-matrix tile tuning; not covered by semver. */
export interface NativeSubgroupMatrixOptions {
  /** Output channel fragments per workgroup (default 2). */
  outputFragments?: 1 | 2 | 4;
  /** Preferred accumulation type when the adapter offers several. */
  accumulation?: 'f32' | 'f16';
  /** Sub-pixel decomposition of the upsampling decoder layers (default true). */
  subPixel?: boolean;
  /**
   * Double-buffered staging with register prefetch when the workgroup memory
   * limit allows it (default false: 6-10% slower on an Apple M4 Max).
   */
  doubleBuffer?: boolean;
}

export interface NativeUNetOptions {
  precision?: NativeUNetPrecisionSetting;
  /** Experimental `subgroup-matrix` kernel tuning. */
  subgroupMatrix?: NativeSubgroupMatrixOptions;
  /**
   * Convolution kernel selection. `auto` selects kernels per layer.
   */
  kernel?: NativeUNetKernelSetting;
  /** Optional implicit-GEMM tuning; other convolution kernels ignore it. */
  gemm?: NativeUNetGemmOptions;
  /** Maximum number of shape-dependent activation plans retained. */
  shapeCacheSize?: number;
}

export interface NativeUNetLayerTiming {
  id: string;
  durationMs: number;
}

export interface NativeUNetExecutionProfile {
  totalMs: number;
  layers: NativeUNetLayerTiming[];
}

export interface NativePipelineSpec {
  key: string;
  code: string;
  kernel?: NativeUNetKernel;
  /** Quad workgroup geometry for the spatial kernel variants that use it. */
  quad?: boolean;
  /** Dispatch geometry of a row kernel, set when the spec has a row layout. */
  rowTile?: RowTile;
}

interface ActivationSlot {
  buffer: OIDNGPUBuffer;
  capacity: number;
}

export interface CachedExecution {
  plan: ModelExecutionPlan;
  valueBuffers: Map<string, OIDNGPUBuffer>;
  slots: ActivationSlot[];
  nodeBindings: OIDNGPUBindGroup[];
  nodePipelines: OIDNGPUComputePipeline[];
  nodeKernels: NativeUNetKernel[];
  nodeQuads?: boolean[];
  /** Subgroup-matrix output fragments per node (0 for other kernels). */
  nodeFragments: number[];
  nodeDispatches: [number, number, number][];
  inputPipeline: OIDNGPUComputePipeline;
  inputUniform: OIDNGPUBuffer;
  ownedBuffers: OIDNGPUBuffer[];
  cpuInputBuffers?: OIDNGPUBuffer[];
  cpuReadbackBuffer?: OIDNGPUBuffer;
  lastUsed: number;
}

const pipelineCachesByDevice = new WeakMap<OIDNGPUDevice, Map<string, OIDNGPUComputePipeline>>();

function sharedPipelineCache(device: OIDNGPUDevice) {
  let cache = pipelineCachesByDevice.get(device);
  if (!cache) {
    cache = new Map();
    pipelineCachesByDevice.set(device, cache);
  }
  return cache;
}

/**
 * Native, model-driven OIDN U-Net executor without asynchronous operations, so
 * that scriptc can compile it for native hosts. `NativeUNetExecutor` adds the
 * browser's asynchronous preparation, CPU readback and profiling.
 */
export class NativeUNetCore {
  readonly usedKernels = new Set<NativeUNetKernel>();

  /** Immutable packed weights and biases, for native resource sharing. */
  get weightBuffers(): OIDNGPUBuffer[] {
    return [...this._packedConvs.values()].flatMap(packed => [packed.weights, packed.bias]);
  }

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

  protected _model: UNetModelGraph;
  /** Kernel choice for each node. */
  protected _kernels: KernelSelection;
  protected _packedConvs = new Map<string, PackedConvBuffers>();
  protected _pipelineCache: Map<string, OIDNGPUComputePipeline>;
  protected _executionCache = new Map<string, CachedExecution>();
  protected _retiredExecutions = new Set<CachedExecution>();
  private _clock = 0;
  private _shapeCacheSize: number;
  private _profileNextExecution = false;
  protected _profileOperations = 0;
  protected _resources = new OIDNResourceTracker();
  protected _disposed = false;

  constructor(
    protected _device: OIDNGPUDevice,
    model: ValidatedUNetModel,
    options: NativeUNetOptions = {},
    enableQuadConv = false
  ) {
    this._pipelineCache = sharedPipelineCache(_device);
    const kernels = new KernelSelection(_device, model, options, enableQuadConv);
    this._kernels = kernels;
    this.precision = kernels.precision;
    this.kernelSetting = kernels.kernelSetting;
    this.gemm = kernels.gemm;
    this.maxSpatialInputBlocks = kernels.maxSpatialInputBlocks;
    this.subgroupsAvailable = kernels.subgroupsAvailable;
    this.subgroupMatrix = kernels.subgroupMatrix;
    this.subgroupMatrixOutputFragments = kernels.subgroupMatrixOutputFragments;
    this.subgroupMatrixSubPixel = kernels.subgroupMatrixSubPixel;
    this.subgroupMatrixDoubleBuffer = kernels.subgroupMatrixDoubleBuffer;
    this._model = kernels.model;
    this._shapeCacheSize = Math.max(1, options.shapeCacheSize ?? 2);
    try {
      for (const [id, tensors] of model.convTensors) {
        // Kernel selection is shape-independent. Pack only the active layout
        // for this executor, keeping direct/spatial/subgroup and final weights
        // in their original ABI without duplicating GPU allocations.
        const kernel = this._kernels.selectConvKernel(
          blocksForChannels(tensors.inputChannels), id === model.spec.output, id
        );
        const weightLayout = kernel === 'implicit-gemm'
          ? this.gemm.weightLayout
          : kernel === 'subgroup-matrix'
            ? 'k-major'
            : 'output-major';
        const decoder = kernels.subPixelDecoders.get(id);
        const packed = decoder
          ? packSubpixelDecoderTensors(
              _device, id, tensors, this.precision, decoder.sourceBlocks, decoder.upsampledSource
            )
          : packConvTensors(
              _device, id, tensors, this.precision, weightLayout
            );
        this._resources.track('gpu-buffer', packed.weights);
        this._resources.track('gpu-buffer', packed.bias);
        this._packedConvs.set(id, packed);
      }
    } catch (error) {
      for (const packed of this._packedConvs.values()) {
        this._releaseBuffer(packed.weights);
        this._releaseBuffer(packed.bias);
      }
      this._packedConvs.clear();
      throw error;
    }
  }

  protected _pipeline(key: string, code: string) {
    let pipeline = this._pipelineCache.get(key);
    if (!pipeline) {
      pipeline = this._device.createComputePipeline({
        label: `oidn/${key}`,
        layout: 'auto',
        compute: {
          module: this._device.createShaderModule({
            label: `oidn/${key}`,
            code
          }),
          entryPoint: 'main'
        }
      });
      this._pipelineCache.set(key, pipeline);
    }
    return pipeline;
  }

  /** A layout selects arena bindings or row-strip addressing. */
  protected _nodePipelineSpec(
    node: ExecutableModelNode,
    isFinal: boolean,
    fragments?: number,
    layout?: KernelLayout
  ): NativePipelineSpec {
    return this._kernels.pipelineSpec(node, isFinal, fragments, layout);
  }

  protected _convPoolOptions(): GraphOptimizationOptions {
    return this._kernels.convPoolOptions();
  }

  protected _layeredNetwork(plan: LayeredPlan) {
    const output = plan.image.spec.output;
    return layeredNetwork(plan, (node, shape) => {
      const fragments = this.subgroupMatrix ? this._kernels.fragmentsFor(shape) : 0;
      const spec = this._nodePipelineSpec(node, node.id === output, fragments);
      const convId = node.op === 'fusedConvReluMaxPool2d' || node.op === 'fusedUpsampleConcatConv2d'
        ? node.conv.id : node.id;
      const packed = this._packedConvs.get(convId);
      return {
        spec, fragments, dispatch: this._nodeDispatchGroups(node, shape, spec.kernel ?? 'direct', spec.quad ?? false, fragments),
        weights: packed?.weights, bias: packed?.bias
      };
    }, (node, layout, fragments) => this._nodePipelineSpec(node, node.id === output, fragments, layout));
  }

  protected _tileFootprint(width: number, height: number, kernels: TileKernels) {
    const plan = planModelExecution(this._model, width, height, this._convPoolOptions());
    return tileFootprint(plan, this._planActivationSlots(plan), kernels, (node, shape, kernel, quad) =>
      this._nodeDispatchGroups(node, shape, kernel, quad, kernel === 'subgroup-matrix' ? this._kernels.fragmentsFor(shape) : 0));
  }

  protected _planActivationSlots(plan: ModelExecutionPlan) {
    return planActivationSlots(plan, this.precision);
  }

  private _createExecution(width: number, height: number): CachedExecution {
    const plan = planModelExecution(this._model, width, height, this._convPoolOptions());
    const valueBuffers = new Map<string, OIDNGPUBuffer>();
    const slots: ActivationSlot[] = [];
    const plannedSlots = this._planActivationSlots(plan);
    const createdBuffers: OIDNGPUBuffer[] = [];
    const own = (buffer: OIDNGPUBuffer) => {
      createdBuffers.push(buffer);
      return this._resources.track('gpu-buffer', buffer);
    };

    try {
      plannedSlots.forEach((slot, index) => {
        const buffer = own(this._device.createBuffer({
          label: `oidn/activation/${width}x${height}/${index}`,
          size: roundUp(slot.capacity, 4),
          usage: BufferUsage.STORAGE | BufferUsage.COPY_SRC | BufferUsage.COPY_DST
        }));
        slots.push({ buffer, capacity: slot.capacity });
        for (const value of slot.values) valueBuffers.set(value, buffer);
      });

    const inputSourceCount = this._model.inputChannels / 3;
    const inputKey = `pack/${this.precision}/${inputSourceCount}`;
    const inputPipeline = this._pipeline(
      inputKey,
      createInputPackShader(this.precision, inputSourceCount)
    );
    const nodePipelines: OIDNGPUComputePipeline[] = [];
    const nodeKernels: NativeUNetKernel[] = [];
    const nodeQuads: boolean[] = [];
    const nodeFragments: number[] = [];
    const nodeDispatches: [number, number, number][] = [];
    const nodeBindings: OIDNGPUBindGroup[] = [];
    const ownedBuffers: OIDNGPUBuffer[] = [];

    plan.plannedNodes.forEach(({ node, outputShape }, index) => {
      const isFinal = node.id === plan.spec.output;
      const fragments = this.subgroupMatrix ? this._kernels.fragmentsFor(outputShape) : 0;
      const pipelineSpec = this._nodePipelineSpec(node, isFinal, fragments);
      if (pipelineSpec.kernel) this.usedKernels.add(pipelineSpec.kernel);
      const pipeline = this._pipeline(pipelineSpec.key, pipelineSpec.code);
      nodePipelines.push(pipeline);
      nodeKernels.push(pipelineSpec.kernel ?? 'direct');
      nodeQuads.push(pipelineSpec.quad ?? false);
      nodeFragments.push(pipelineSpec.kernel === 'subgroup-matrix' ? fragments : 0);
      nodeDispatches.push(this._nodeDispatchGroups(
        node, outputShape, nodeKernels[index], nodeQuads[index], nodeFragments[index]
      ));
      const output = valueBuffers.get(node.id)!;
      let entries: OIDNGPUBindGroupEntry[];
      let uniformValues: number[];
      let convId: string;

      if (node.op === 'conv2d') {
        const inputShape = plan.valueShapes.get(node.input)!;
        convId = node.id;
        uniformValues = [
          inputShape.width,
          inputShape.height,
          outputShape.width,
          outputShape.height,
          blocksForChannels(inputShape.channels),
          blocksForChannels(outputShape.channels)
        ];
        const packed = this._packedConvs.get(convId)!;
        entries = [
          { binding: 0, resource: { buffer: valueBuffers.get(node.input)! } },
          { binding: 1, resource: { buffer: packed.weights } },
          { binding: 2, resource: { buffer: packed.bias } },
          { binding: 3, resource: { buffer: output } }
        ];
      } else if (node.op === 'maxPool2d') {
        const inputShape = plan.valueShapes.get(node.input)!;
        uniformValues = [
          inputShape.width,
          inputShape.height,
          outputShape.width,
          outputShape.height,
          blocksForChannels(outputShape.channels)
        ];
        entries = [
          { binding: 0, resource: { buffer: valueBuffers.get(node.input)! } },
          { binding: 1, resource: { buffer: output } }
        ];
      } else if (node.op === 'fusedConvReluMaxPool2d') {
        const inputShape = plan.valueShapes.get(node.input)!;
        convId = node.conv.id;
        uniformValues = [
          inputShape.width,
          inputShape.height,
          outputShape.width,
          outputShape.height,
          blocksForChannels(inputShape.channels),
          blocksForChannels(outputShape.channels)
        ];
        const packed = this._packedConvs.get(convId)!;
        entries = [
          { binding: 0, resource: { buffer: valueBuffers.get(node.input)! } },
          { binding: 1, resource: { buffer: packed.weights } },
          { binding: 2, resource: { buffer: packed.bias } },
          { binding: 3, resource: { buffer: output } }
        ];
      } else if (node.op === 'fusedUpsampleConcatConv2d') {
        convId = node.conv.id;
        const firstShape = plan.valueShapes.get(node.inputs[0].value)!;
        const secondShape = plan.valueShapes.get(node.inputs[1].value)!;
        uniformValues = [
          outputShape.width,
          outputShape.height,
          blocksForChannels(outputShape.channels),
          blocksForChannels(this._model.convChannels.get(convId)!.inputChannels),
          firstShape.width,
          firstShape.height,
          secondShape.width,
          secondShape.height
        ];
        const packed = this._packedConvs.get(convId)!;
        entries = [
          {
            binding: 0,
            resource: { buffer: valueBuffers.get(node.inputs[0].value)! }
          },
          {
            binding: 1,
            resource: { buffer: valueBuffers.get(node.inputs[1].value)! }
          },
          { binding: 2, resource: { buffer: packed.weights } },
          { binding: 3, resource: { buffer: packed.bias } },
          { binding: 4, resource: { buffer: output } }
        ];
      } else {
        throw new Error(`Unexpected native node ${node.op}`);
      }

      const uniform = own(
        createUniformBuffer(
          this._device,
          `oidn/${node.id}/params/${width}x${height}`,
          uniformValues
        )
      );
      ownedBuffers.push(uniform);
      entries.push({ binding: entries.length, resource: { buffer: uniform } });
      nodeBindings.push(
        this._device.createBindGroup({
          label: `oidn/${node.id}/bindings`,
          layout: pipeline.getBindGroupLayout(0),
          entries
        })
      );
    });

    const inputUniform = own(
      createUniformBuffer(
        this._device,
        `oidn/input/params/${width}x${height}`,
        [
          width,
          height,
          blocksForChannels(this._model.inputChannels),
          this._model.inputChannels
        ]
      )
    );
    ownedBuffers.push(inputUniform);

      return {
        plan,
        valueBuffers,
        slots,
        nodeBindings,
        nodePipelines,
        nodeKernels,
        nodeQuads,
        nodeFragments,
        nodeDispatches,
        inputPipeline,
        inputUniform,
        ownedBuffers,
        lastUsed: ++this._clock
      };
    } catch (error) {
      for (const buffer of createdBuffers) this._releaseBuffer(buffer);
      throw error;
    }
  }

  protected _execution(width: number, height: number) {
    if (this._disposed) throw new Error('Native OIDN executor is disposed');
    const key = `${width}x${height}`;
    let execution = this._executionCache.get(key);
    if (!execution) {
      execution = this._createExecution(width, height);
      this._executionCache.set(key, execution);
      if (this._executionCache.size > this._shapeCacheSize) {
        const oldest = [...this._executionCache.entries()]
          .filter(([candidateKey]) => candidateKey !== key)
          .sort((a, b) => a[1].lastUsed - b[1].lastUsed)[0];
        if (oldest) {
          this._executionCache.delete(oldest[0]);
          this._retireExecution(oldest[1]);
        }
      }
    }
    execution.lastUsed = ++this._clock;
    return execution;
  }

  /**
   * Releases an evicted plan. The synchronous core destroys it at once; the
   * browser executor waits for the queue first.
   */
  protected _retireExecution(execution: CachedExecution) {
    this._destroyExecution(execution);
  }

  /** Allocates shape-dependent execution resources before interactive use. */
  prewarm(shapes: readonly { width: number; height: number }[]) {
    for (const shape of shapes) {
      this._execution(shape.width, shape.height);
    }
  }

  /** Captures per-pass GPU timestamps for the next execute call when supported. */
  profileNextExecution() {
    if (!this._device.features.has('timestamp-query')) return false;
    this._profileNextExecution = true;
    return true;
  }

  /** Shape-owned packed input; external preprocessing must write all lanes. */
  packedInputBuffer(width: number, height: number) {
    const execution = this._execution(width, height);
    return execution.valueBuffers.get(execution.plan.spec.input)!;
  }

  /** Executes after a preprocessing pass has filled packedInputBuffer. */
  executePacked(width: number, height: number) {
    return this._execute([], width, height, true);
  }

  execute(inputBuffers: readonly OIDNGPUBuffer[], width: number, height: number) {
    return this._execute(inputBuffers, width, height, false);
  }

  protected _nodeDispatchGroups(
    node: ExecutableModelNode,
    outputShape: ModelValueShape,
    kernel: NativeUNetKernel,
    quad: boolean,
    fragments: number
  ): [number, number, number] {
    return this._kernels.dispatchGroups(node, outputShape, kernel, quad, fragments);
  }

  protected _execute(
    inputBuffers: readonly OIDNGPUBuffer[],
    width: number,
    height: number,
    packedInput: boolean,
    tileEncoder?: OIDNGPUCommandEncoder,
    encodeOutput?: (buffer: OIDNGPUBuffer) => OIDNGPUBuffer
  ) {
    const sourceCount = this._model.inputChannels / 3;
    if (!packedInput && inputBuffers.length !== sourceCount) {
      throw new Error(
        `Native OIDN expected ${sourceCount} input buffers, got ${inputBuffers.length}`
      );
    }
    const execution = this._execution(width, height);
    const output = execution.valueBuffers.get(execution.plan.spec.output)!;
    const profileLabels = [
      ...(packedInput ? [] : ['input-pack']),
      ...execution.plan.nodes.map((node) =>
        node.op === 'fusedConvReluMaxPool2d' && this._kernels.isQuadLayer(node.conv.id)
          ? `${node.conv.id}+${node.id}`
          : node.id
      )
    ];
    const shouldProfile =
      this._profileNextExecution &&
      this._device.features.has('timestamp-query');
    this._profileNextExecution = false;
    const queryCount = profileLabels.length * 2;
    const querySet = shouldProfile
      ? this._resources.track(
          'gpu-query-set',
          this._device.createQuerySet({ type: 'timestamp', count: queryCount })
        )
      : undefined;
    const queryBufferSize = queryCount * 8;
    let queryResolveBuffer: OIDNGPUBuffer | undefined;
    let queryReadbackBuffer: OIDNGPUBuffer | undefined;
    try {
      queryResolveBuffer = shouldProfile
        ? this._resources.track(
            'gpu-buffer',
            this._device.createBuffer({
              label: `oidn/profile/resolve/${width}x${height}`,
              size: queryBufferSize,
              usage: BufferUsage.QUERY_RESOLVE | BufferUsage.COPY_SRC
            })
          )
        : undefined;
      queryReadbackBuffer = shouldProfile
        ? this._resources.track(
            'gpu-buffer',
            this._device.createBuffer({
              label: `oidn/profile/readback/${width}x${height}`,
              size: queryBufferSize,
              usage: BufferUsage.COPY_DST | BufferUsage.MAP_READ
            })
          )
        : undefined;
    } catch (error) {
      this._releaseBuffer(queryReadbackBuffer);
      this._releaseBuffer(queryResolveBuffer);
      this._releaseQuerySet(querySet);
      throw error;
    }
    const passDescriptor = (label: string, index: number) => ({
      label,
      ...(querySet
        ? {
            timestampWrites: {
              querySet,
              beginningOfPassWriteIndex: index * 2,
              endOfPassWriteIndex: index * 2 + 1
            }
          }
        : {})
    });
    let result = output;
    try {
      const encoder = tileEncoder ?? this._device.createCommandEncoder({
        label: `oidn/native/${width}x${height}`
      });

    if (!packedInput) {
      const inputEntries: OIDNGPUBindGroupEntry[] = inputBuffers.map(
        (buffer, binding) => ({ binding, resource: { buffer } })
      );
      inputEntries.push({
        binding: sourceCount,
        resource: { buffer: execution.valueBuffers.get(execution.plan.spec.input)! }
      });
      inputEntries.push({
        binding: sourceCount + 1,
        resource: { buffer: execution.inputUniform }
      });
      const inputBindings = this._device.createBindGroup({
        label: 'oidn/input/bindings',
        layout: execution.inputPipeline.getBindGroupLayout(0),
        entries: inputEntries
      });
      const pass = encoder.beginComputePass(
        passDescriptor('oidn/input-pack', 0)
      );
      pass.setPipeline(execution.inputPipeline);
      pass.setBindGroup(0, inputBindings);
      pass.dispatchWorkgroups(
        Math.ceil(width / WORKGROUP_SIZE),
        Math.ceil(height / WORKGROUP_SIZE),
        blocksForChannels(this._model.inputChannels)
      );
      pass.end();
    }

    execution.plan.plannedNodes.forEach(({ node }, index) => {
      const pass = encoder.beginComputePass(
        passDescriptor(`oidn/${node.id}`, index + (packedInput ? 0 : 1))
      );
      pass.setPipeline(execution.nodePipelines[index]);
      pass.setBindGroup(0, execution.nodeBindings[index]);
      const groups = execution.nodeDispatches[index];
      pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
      pass.end();
    });

    if (querySet) {
      encoder.resolveQuerySet(
        querySet,
        0,
        queryCount,
        queryResolveBuffer!,
        0
      );
      encoder.copyBufferToBuffer(
        queryResolveBuffer!,
        0,
        queryReadbackBuffer!,
        0,
        queryBufferSize
      );
    }

      if (encodeOutput) result = encodeOutput(output);
      this._device.queue.submit([encoder.finish()]);
    } catch (error) {
      this._releaseBuffer(queryReadbackBuffer);
      this._releaseBuffer(queryResolveBuffer);
      this._releaseQuerySet(querySet);
      throw error;
    }
    if (querySet) {
      this._profileOperations++;
      this._readProfile(querySet, queryResolveBuffer!, queryReadbackBuffer!, profileLabels);
    }
    return result;
  }

  /**
   * Receives the timestamp queries of a profiled execution. The synchronous
   * core cannot read them back, so it releases them.
   */
  protected _readProfile(
    querySet: OIDNGPUQuerySet,
    resolveBuffer: OIDNGPUBuffer,
    readbackBuffer: OIDNGPUBuffer,
    labels: string[]
  ) {
    void labels;
    this._releaseQuerySet(querySet);
    this._releaseBuffer(resolveBuffer);
    this._releaseBuffer(readbackBuffer);
    this._profileOperations--;
  }

  protected _releaseBuffer(buffer: OIDNGPUBuffer | undefined) {
    this._resources.release('gpu-buffer', buffer, () => buffer!.destroy());
  }

  protected _releaseQuerySet(querySet: OIDNGPUQuerySet | undefined) {
    this._resources.release(
      'gpu-query-set',
      querySet,
      () => querySet!.destroy()
    );
  }

  protected _destroyExecution(execution: CachedExecution) {
    execution.slots.forEach((slot) => this._releaseBuffer(slot.buffer));
    execution.ownedBuffers.forEach((buffer) => this._releaseBuffer(buffer));
  }

  getResourceInfo(): OIDNResourceSnapshot {
    return this._resources.snapshot(
      this._retiredExecutions.size + this._profileOperations
    );
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    for (const packed of this._packedConvs.values()) {
      this._releaseBuffer(packed.weights);
      this._releaseBuffer(packed.bias);
    }
    this._packedConvs.clear();
    for (const execution of this._executionCache.values()) {
      this._destroyExecution(execution);
    }
    this._executionCache.clear();
    for (const execution of this._retiredExecutions) {
      this._destroyExecution(execution);
    }
    this._retiredExecutions.clear();
  }
}
