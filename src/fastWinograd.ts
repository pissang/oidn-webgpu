import { Float16Array } from '@petamoriken/float16';
import type { ExecutableModelNode, ModelValueShape } from './graphOptimizer.js';
import { BufferUsage, type OIDNGPUBuffer, type OIDNGPUComputePipeline } from './gpuTypes.js';
import type { ValidatedUNetModel } from './modelSpec.js';
import { fastWinogradTable } from './quality.js';
import type { OIDNResourceTracker } from './resourceTracker.js';
import { createWinogradShader, transformWinogradWeights } from './winograd.js';

const settings = { tiles: 8, chunkBlocks: 4, outputPerGroup: 8, mixed: true } as const;
// Transformed inputs are FP16 and the workgroup's product is FP32.
const workgroupBytes = settings.tiles * 16 * (settings.chunkBlocks * 8 + settings.outputPerGroup * 16);

interface CompiledShader {
  key: string;
  code: string;
  pipeline: OIDNGPUComputePipeline;
  outputPerGroup: number;
}

export interface WinogradConvolution {
  input: string;
  outputChannels: number;
  pool: boolean;
  weight: OIDNGPUBuffer;
  shader: CompiledShader;
}

export function winogradGroups(conv: WinogradConvolution, inputWidth: number, rows: number): [number, number, number] {
  return [
    Math.ceil(inputWidth / (2 * settings.tiles)),
    conv.pool ? rows : Math.ceil(rows / 2),
    Math.ceil(conv.outputChannels / (4 * conv.shader.outputPerGroup))
  ];
}

export function winogradDimensions(input: ModelValueShape, output: ModelValueShape) {
  return [input.width, input.height, output.width, output.height];
}

export class FastWinograd {
  private readonly _weights = new Map<string, OIDNGPUBuffer>();
  private readonly _tiles = new Map<string, CompiledShader>();
  private readonly _strips = new Map<string, CompiledShader>();
  private _preparing?: Promise<void>;
  private _ready = false;
  private _disposed = false;

  static create(device: GPUDevice, model: ValidatedUNetModel, resources: OIDNResourceTracker) {
    const table = fastWinogradTable(model, device.adapterInfo?.vendor);
    const limits = device.limits;
    if (!table || device.adapterInfo?.isFallbackAdapter ||
        limits.maxComputeWorkgroupStorageSize < workgroupBytes ||
        limits.maxComputeWorkgroupSizeX < settings.outputPerGroup ||
        limits.maxComputeWorkgroupSizeY < 16 ||
        limits.maxComputeInvocationsPerWorkgroup < settings.outputPerGroup * 16) return;
    return new FastWinograd(device, model, resources, table);
  }

  private constructor(
    private readonly _device: GPUDevice,
    private readonly _model: ValidatedUNetModel,
    private readonly _resources: OIDNResourceTracker,
    private readonly _table: NonNullable<ReturnType<typeof fastWinogradTable>>
  ) {}

  get weightBuffers() {
    return [...this._weights.values()];
  }

  get ready() {
    return this._ready;
  }

  prepare(nodes: readonly ExecutableModelNode[], compile: (key: string, code: string) => Promise<OIDNGPUComputePipeline>) {
    return this._preparing ??= this._prepare(nodes, compile);
  }

  private async _prepare(nodes: readonly ExecutableModelNode[], compile: (key: string, code: string) => Promise<OIDNGPUComputePipeline>) {
    const tileIds = new Set(Object.entries(this._table).filter(([key]) => !key.includes('/')).flatMap(([, ids]) => ids));
    const stripIds = new Set(Object.entries(this._table).filter(([key]) => key.includes('/')).flatMap(([, ids]) => ids));
    const eligible = await Promise.all(nodes.map(async (node) => {
      if (node.op !== 'conv2d' && node.op !== 'fusedConvReluMaxPool2d') return;
      const pool = node.op === 'fusedConvReluMaxPool2d';
      const conv = pool ? node.conv : node;
      if (!tileIds.has(conv.id) && !stripIds.has(conv.id)) return;
      const tensor = this._model.convTensors.get(conv.id)!;
      const { inputChannels, outputChannels, kernelHeight, kernelWidth } = tensor;
      if (kernelHeight !== 3 || kernelWidth !== 3) return;
      const outputFP32 = node.id === this._model.spec.output;
      const makeShader = async (strips: boolean) => {
        const key = `winograd/f23/mixed/${inputChannels}:${outputChannels}/${pool}/${conv.activation}/${outputFP32}/${strips}`;
        const { code, outputPerGroup } = createWinogradShader({
          ...settings, inputChannels, outputChannels, outputFP32,
          relu: conv.activation === 'relu', pool, strips
        });
        return { key, code, outputPerGroup, pipeline: await compile(key, code) };
      };
      try {
        const [tile, strips] = await Promise.all([
          tileIds.has(conv.id) ? makeShader(false) : undefined,
          stripIds.has(conv.id) ? makeShader(true) : undefined
        ]);
        return {nodeId: node.id, tensor, tile, strips};
      } catch {
        // An unavailable experimental pipeline leaves this convolution on its auto kernel.
        return;
      }
    }));
    if (this._disposed) return;
    const device = this._device;
    for (const entry of eligible) {
      if (!entry || this._disposed) continue;
      const { nodeId, tile, strips, tensor: {weight, inputChannels, outputChannels} } = entry;
      const coeffs = new Float16Array(transformWinogradWeights(weight, inputChannels, outputChannels));
      const bytes = new Uint8Array(coeffs.buffer, coeffs.byteOffset, coeffs.byteLength);
      if (bytes.byteLength > Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)) continue;
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      let buffer: GPUBuffer | undefined;
      try {
        buffer = device.createBuffer({ label: `oidn/winograd/${nodeId}/weights`, size: bytes.byteLength,
          usage: BufferUsage.STORAGE, mappedAtCreation: true });
        new Uint8Array(buffer.getMappedRange()).set(bytes);
        buffer.unmap();
      } catch {
        buffer?.destroy();
        buffer = undefined;
      }
      const [oom, invalid] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
      if (!buffer || oom || invalid || this._disposed) {
        buffer?.destroy();
        continue;
      }
      this._weights.set(nodeId, this._resources.track('gpu-buffer', buffer));
      if (tile) this._tiles.set(nodeId, tile);
      if (strips) this._strips.set(nodeId, strips);
    }
    this._ready = !this._disposed && this._weights.size > 0;
  }

  select(width: number, height: number, band?: number) {
    return this._table[`${width}x${height}${band === undefined ? '' : `/${band}`}`] ?? [];
  }

  convolution(node: ExecutableModelNode, layers: readonly string[], strips: boolean): WinogradConvolution | undefined {
    if (node.op !== 'conv2d' && node.op !== 'fusedConvReluMaxPool2d') return;
    const pool = node.op === 'fusedConvReluMaxPool2d';
    const conv = pool ? node.conv : node;
    if (!layers.includes(conv.id)) return;
    const shader = (strips ? this._strips : this._tiles).get(node.id);
    const weight = this._weights.get(node.id);
    if (!shader || !weight) return;
    return { input: node.input, pool, outputChannels: this._model.convChannels.get(conv.id)!.outputChannels, weight, shader };
  }

  dispose() {
    this._disposed = true;
    this._ready = false;
    for (const weight of this._weights.values()) this._resources.release('gpu-buffer', weight, () => weight.destroy());
    this._weights.clear();
  }
}
