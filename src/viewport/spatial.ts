import type { DenoiseImage, DenoiseInputs, DenoiseOptions, DenoiseOutput, DenoiseProgress, DenoiseResult, DenoiserOptions, DenoiserRuntimeInfo, TileControllerInfo } from '../UNet.js';
import type { TemporalPrepareOptions, ViewportDenoiseOptions, ViewportDenoiseResult, ViewportInstance } from './api.js';
import { isBuffer, isTexture, type FloatImage, type SpatialDenoiseInputs, type ViewportImageSource } from './images.js';

function byteImage(image: DenoiseImage | ViewportImageSource): image is ImageData {
  return typeof ImageData !== 'undefined' && image instanceof ImageData;
}

function convertInput(image: DenoiseImage | ViewportImageSource, role: 'color' | 'albedo' | 'normal'): ViewportImageSource {
  if (isTexture(image)) return image;
  if (byteImage(image)) {
    const { width, height, data } = image;
    const values = Float32Array.from(data, (value, index) => role === 'normal' && index % 4 !== 3 ? value / 127.5 - 1 : value / 255);
    return { data: values, width, height, channels: 4 };
  }
  const descriptor: FloatImage = image;
  if (descriptor.channels !== undefined) return descriptor;
  if (isTexture(descriptor.data)) return { ...descriptor, format: descriptor.format ?? 'float32' };
  // The original Denoiser image type uses packed RGBA, including its guides.
  const count = descriptor.width * descriptor.height;
  const bytes = isBuffer(descriptor.data) ? descriptor.data.size : descriptor.data.byteLength;
  const scalarBytes = descriptor.format === 'float16' || descriptor.data instanceof Uint16Array ? 2 : 4;
  return { ...descriptor, channels: role === 'color' || bytes >= count * 4 * scalarBytes ? 4 : 3 };
}

export class SpatialRuntime {
  private readonly maxTileWidth: number;

  constructor(private viewport: ViewportInstance, options: DenoiserOptions) {
    this.maxTileWidth = options.tileSize?.[0] ?? 0;
  }
  prepareForImage(width: number, height: number, options: TemporalPrepareOptions = {}) {
    return this.viewport.prepareForImage(width, height, options);
  }
  dispose() { this.viewport.dispose(); }

  getRuntimeInfo(): DenoiserRuntimeInfo {
    const runtime = this.viewport.getRuntimeInfo();
    const controller: TileControllerInfo = { enabled: false, currentTileSize: runtime.grid?.tileWidth ?? this.maxTileWidth,
      minTileSize: 0, maxTileSize: this.maxTileWidth, targetTileTimeMs: runtime.targetSubmitMs };
    return { configuredEngine: 'wgsl', gpuEngine: 'wgsl', precision: 'fp16', aux: true, hdr: true,
      hdrTransfer: 'pu', model: runtime.model, modelFamily: 'oidn-3-viewport-spatial', inputChannels: 9,
      targetSubmitMs: runtime.targetSubmitMs, resources: runtime.resources, lastExecution: runtime.lastExecution,
      activeExecutionCount: runtime.activeExecutionCount, debug: { tileController: controller }, dynamicTile: controller };
  }

  async denoise<T extends DenoiseImage>(inputs: DenoiseInputs<T> | SpatialDenoiseInputs,
    options: DenoiseOptions<T> & ViewportDenoiseOptions): Promise<DenoiseResult<T> | ViewportDenoiseResult<ViewportImageSource>> {
    const { color, albedo, normal } = inputs;
    if (!albedo || !normal) throw new Error('Spatial requires color, albedo and normal');
    if (options.denoiseAlpha) throw new Error('Spatial filters color and alpha together');
    const result = await this.viewport.denoise({ color: convertInput(color, 'color'), albedo: convertInput(albedo, 'albedo'),
      normal: convertInput(normal, 'normal') }, { ...options, exposure: options.exposure ?? options.inputScale });
    let output: ViewportImageSource | ImageData = result.output;
    if (byteImage(color) && !options.output) {
      const { width, height } = color;
      const floats = (result.output as FloatImage<Float32Array>).data;
      output = new ImageData(Uint8ClampedArray.from(floats, v => v * 255), width, height);
    }
    const { width, height } = color;
    if (options.progress) await options.progress({ output: output as DenoiseOutput<T>, region: { x: 0, y: 0, width, height },
      data: (isTexture(output) || (!byteImage(output) && isBuffer(output.data)) ? undefined : output) as DenoiseProgress<T>['data'], index: 0, count: 1 });
    return { ...result, output: output as DenoiseOutput<T> };
  }
}
