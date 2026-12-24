import type { OIDNGPUDevice } from '../gpuTypes.js';
import { createUniformBuffer } from '../kernels/weights.js';
import type { FrameLayout, PixelLayout, ViewportSize } from './frame.js';
import { viewportUniform, workgroupX, workgroupY } from './shader.js';

export interface ViewportTextureImage {
  texture: GPUTexture;
  mipLevel?: number;
  layer?: number;
}

interface TextureCopy {
  pipeline: GPUComputePipeline;
  bindings: GPUBindGroup;
  groups: readonly [number, number];
}

export interface ViewportTextureStaging {
  buffer: GPUBuffer;
  params: GPUBuffer;
  groups: readonly [number, number];
}

function textureCopyKey(depth: boolean, layout: PixelLayout) {
  return `${depth}/${layout.format}/${layout.channels}`;
}

function textureCopyUniform(size: ViewportSize, layout: PixelLayout) {
  const [width, height] = size;
  const samples = width * layout.channels;
  const words = Math.ceil(samples / (layout.format === 'float16' ? 2 : 1));
  return { words, height, description: viewportUniform(2, { words, height, samples, rowWords: layout.rowWords }) };
}

export function allocateViewportTextureStaging(
  device: GPUDevice, role: string, layout: PixelLayout, size: ViewportSize
): ViewportTextureStaging {
  const { words, height, description } = textureCopyUniform(size, layout);
  const buffer = device.createBuffer({ label: 'viewport/texture/' + role, size: layout.bytes, usage: GPUBufferUsage.STORAGE });
  try {
    const params = createUniformBuffer(device as unknown as OIDNGPUDevice,
      'viewport/texture/params/' + role, description.uniform.values) as unknown as GPUBuffer;
    return { buffer, params, groups: [Math.ceil(words / workgroupX), Math.ceil(height / workgroupY)] };
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}

export function releaseViewportTextureStaging(staging: ViewportTextureStaging) {
  staging.buffer.destroy();
  staging.params.destroy();
}

export class ViewportTextureCopies {
  private pipelines = new Map<string, GPUComputePipeline>();

  constructor(private device: GPUDevice) {}

  async prepare(frame: FrameLayout) {
    const variants = new Map<string, { depth: boolean; layout: PixelLayout }>();
    for (const role of frame.roles) {
      if (role === 'output') continue;
      const layout = frame.pixels[role];
      variants.set(textureCopyKey(false, layout), { depth: false, layout });
      if (layout.channels === 1) variants.set(textureCopyKey(true, layout), { depth: true, layout });
    }
    const output = frame.pixels.output;
    const writes = (['rgba32float', 'rgba16float'] as const).map(format => {
      const key = this.outputKey(format, output);
      return this.pipelines.has(key) ? undefined : this.compileOutput(format, output, frame.output).then(pipeline => [key, pipeline] as const);
    }).filter(item => item !== undefined);
    return Promise.all([...writes, ...[...variants].filter(([key]) => !this.pipelines.has(key))
      .map(async ([key, { depth, layout }]) => [key, await this.compile(depth, layout, frame.input)] as const)]);
  }

  remember(built: readonly (readonly [string, GPUComputePipeline])[]) {
    for (const [key, pipeline] of built) this.pipelines.set(key, pipeline);
  }

  private compile(depth: boolean, layout: PixelLayout, size: ViewportSize) {
    const half = layout.format === 'float16';
    const { declaration } = textureCopyUniform(size, layout).description;
    const module = this.device.createShaderModule({
      label: 'viewport/texture',
      code: /* wgsl */ `
@group(0) @binding(0) var src: ${depth ? 'texture_depth_2d' : 'texture_2d<f32>'};
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
${declaration}
fn sample(s: u32, y: u32) -> f32 {
  let p = vec2i(i32(s / ${layout.channels}u), i32(y));
  let v = textureLoad(src, p, 0);
  return ${depth ? 'v' : `v[s % ${layout.channels}u]`};
}
@compute @workgroup_size(${workgroupX}, ${workgroupY})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.words || id.y >= params.height) { return; }
  let i = id.y * params.rowWords + id.x;
  ${half ? `
    let first = id.x * 2u;
    var second = 0.0;
    if (first + 1u < params.samples) { second = sample(first + 1u, id.y); }
    dst[i] = pack2x16float(vec2f(sample(first, id.y), second));
  ` : 'dst[i] = bitcast<u32>(sample(id.x, id.y));'}
}`
    });
    const bindings = this.device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE,
        texture: { sampleType: depth ? 'depth' : 'unfilterable-float' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }
    ] });
    return this.device.createComputePipelineAsync({
      label: 'viewport/texture', layout: this.device.createPipelineLayout({ bindGroupLayouts: [bindings] }),
      compute: { module }
    });
  }

  bind(
    { texture, mipLevel = 0, layer = 0 }: ViewportTextureImage,
    staging: ViewportTextureStaging,
    layout: PixelLayout,
    size: ViewportSize
  ): TextureCopy {
    const [width, height] = size;
    if (texture.dimension !== '2d' || texture.sampleCount !== 1 ||
        !(texture.usage & GPUTextureUsage.TEXTURE_BINDING) ||
        !Number.isInteger(mipLevel) || mipLevel < 0 || mipLevel >= texture.mipLevelCount ||
        !Number.isInteger(layer) || layer < 0 || layer >= texture.depthOrArrayLayers ||
        Math.max(1, Math.floor(texture.width / 2 ** mipLevel)) !== width ||
        Math.max(1, Math.floor(texture.height / 2 ** mipLevel)) !== height) {
      throw new Error('Viewport texture views require the input dimensions, one sample and TEXTURE_BINDING usage');
    }
    const depth = texture.format.startsWith('depth');
    if (texture.format.endsWith('uint') || texture.format.endsWith('sint') ||
        (depth && layout.channels !== 1)) {
      throw new Error('Viewport texture inputs require float samples or a one-channel depth view');
    }
    const pipeline = this.pipelines.get(textureCopyKey(depth, layout))!;
    const view = texture.createView({
      dimension: '2d', baseMipLevel: mipLevel, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1,
      aspect: depth ? 'depth-only' : 'all'
    });
    const bindings = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: view },
      { binding: 1, resource: { buffer: staging.buffer } },
      { binding: 2, resource: { buffer: staging.params } }
    ] });
    return { pipeline, bindings, groups: staging.groups };
  }

  private outputKey(format: GPUTextureFormat, layout: PixelLayout) {
    return `output/${format}/${layout.format}/${layout.channels}`;
  }

  private compileOutput(format: 'rgba32float' | 'rgba16float', layout: PixelLayout, size: ViewportSize) {
    const { declaration } = textureCopyUniform(size, layout).description;
    const half = layout.format === 'float16';
    const module = this.device.createShaderModule({ label: 'viewport/output-texture', code: /* wgsl */ `
@group(0) @binding(0) var dst: texture_storage_2d<${format}, write>;
@group(0) @binding(1) var<storage, read> src: array<u32>;
${declaration}
@compute @workgroup_size(${workgroupX}, ${workgroupY})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.samples / ${layout.channels}u || id.y >= params.height) { return; }
  let value = vec4f(sample(id.xy, 0u), sample(id.xy, 1u), sample(id.xy, 2u), ${layout.channels === 4 ? 'sample(id.xy, 3u)' : '1.0'});
  textureStore(dst, vec2i(id.xy), value);
}
fn sample(p: vec2u, c: u32) -> f32 {
  let s = p.x * ${layout.channels}u + min(c, ${layout.channels - 1}u);
  let row = p.y * params.rowWords;
  return ${half ? 'unpack2x16float(src[row + s / 2u])[s % 2u]' : 'bitcast<f32>(src[row + s])'};
}` });
    return this.device.createComputePipelineAsync({ label: 'viewport/output-texture', layout: 'auto', compute: { module } });
  }

  bindOutput(texture: GPUTexture, staging: ViewportTextureStaging, layout: PixelLayout, size: ViewportSize): TextureCopy {
    if (texture.dimension !== '2d' || texture.depthOrArrayLayers !== 1 || texture.sampleCount !== 1 ||
        texture.width !== size[0] || texture.height !== size[1] || !(texture.usage & GPUTextureUsage.STORAGE_BINDING) ||
        (texture.format !== 'rgba32float' && texture.format !== 'rgba16float')) {
      throw new Error('Viewport output texture requires matching dimensions, rgba32float or rgba16float and STORAGE_BINDING usage');
    }
    const pipeline = this.pipelines.get(this.outputKey(texture.format, layout))!;
    const bindings = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: texture.createView({ dimension: '2d', mipLevelCount: 1 }) },
      { binding: 1, resource: { buffer: staging.buffer } },
      { binding: 2, resource: { buffer: staging.params } }
    ] });
    return { pipeline, bindings, groups: [Math.ceil(size[0] / workgroupX), Math.ceil(size[1] / workgroupY)] };
  }

  get size() { return this.pipelines.size; }

  clear() { this.pipelines.clear(); }
}

export function encodeViewportTextureCopies(encoder: GPUCommandEncoder, copies: TextureCopy[]) {
  if (!copies.length) return;
  const pass = encoder.beginComputePass({ label: 'viewport/input-textures' });
  for (const { pipeline, bindings, groups } of copies) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(...groups);
  }
  pass.end();
}
