import type { PixelLayout, ViewportSize } from './frame.js';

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

export class ViewportTextureCopies {
  private pipelines = new Map<string, GPUComputePipeline>();

  constructor(private device: GPUDevice) {}

  bind(
    { texture, mipLevel = 0, layer = 0 }: ViewportTextureImage,
    buffer: GPUBuffer,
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
    const half = layout.format === 'float16';
    const samples = width * layout.channels;
    const words = Math.ceil(samples / (half ? 2 : 1));
    const key = [depth, half, width, height, layout.channels, layout.rowWords].join('/');
    let pipeline = this.pipelines.get(key);
    if (!pipeline) {
      const module = this.device.createShaderModule({
        label: 'viewport/texture',
        code: /* wgsl */ `
@group(0) @binding(0) var src: ${depth ? 'texture_depth_2d' : 'texture_2d<f32>'};
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
fn sample(s: u32, y: u32) -> f32 {
  let p = vec2i(i32(s / ${layout.channels}u), i32(y));
  let v = textureLoad(src, p, 0);
  return ${depth ? 'v' : `v[s % ${layout.channels}u]`};
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${words}u || id.y >= ${height}u) { return; }
  let i = id.y * ${layout.rowWords}u + id.x;
  ${half ? `
    let first = id.x * 2u;
    var second = 0.0;
    if (first + 1u < ${samples}u) { second = sample(first + 1u, id.y); }
    dst[i] = pack2x16float(vec2f(sample(first, id.y), second));
  ` : 'dst[i] = bitcast<u32>(sample(id.x, id.y));'}
}`
      });
      const bindings = this.device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: depth ? 'depth' : 'unfilterable-float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
      ] });
      pipeline = this.device.createComputePipeline({
        label: 'viewport/texture', layout: this.device.createPipelineLayout({ bindGroupLayouts: [bindings] }),
        compute: { module }
      });
      this.pipelines.set(key, pipeline);
    }
    const view = texture.createView({
      dimension: '2d', baseMipLevel: mipLevel, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1,
      aspect: depth ? 'depth-only' : 'all'
    });
    const bindings = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: view },
      { binding: 1, resource: { buffer } }
    ] });
    return { pipeline, bindings, groups: [Math.ceil(words / 8), Math.ceil(height / 8)] };
  }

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
