import { normalizeFrameLayout, viewportRoles, type FrameLayout, type ViewportFormat, type ViewportPixelLayout, type ViewportRole, type ViewportSize } from './frame.js';
import type { ViewportImage, ViewportInputImage } from './browser.js';
import type { ViewportModelKind } from './model.js';

export interface FloatImage<T = Float32Array | Uint16Array | GPUBuffer | GPUTexture> {
  data: T;
  width: number;
  height: number;
  channels?: number;
  format?: ViewportFormat;
  /** Bytes between the starts of consecutive rows. */
  rowStride?: number;
  /** Byte offset into the supplied array or buffer. */
  offset?: number;
}

export type ViewportImageSource = FloatImage | GPUTexture;
export type Upscale = number | { width: number; height: number };

export interface TemporalDenoiseInputs {
  color: ViewportImageSource;
  diffuseAlbedo: ViewportImageSource;
  specularAlbedo: ViewportImageSource;
  normal: ViewportImageSource;
  roughness: ViewportImageSource;
  depth: ViewportImageSource;
  motion: ViewportImageSource;
}

export interface SpatialDenoiseInputs {
  color: ViewportImageSource;
  albedo: ViewportImageSource;
  normal: ViewportImageSource;
}

export function isTexture(data: unknown): data is GPUTexture {
  return typeof GPUTexture !== 'undefined' && data instanceof GPUTexture;
}

export function isBuffer(data: unknown): data is GPUBuffer {
  return typeof GPUBuffer !== 'undefined' && data instanceof GPUBuffer;
}

export function resolveSize(input: ViewportImageSource): ViewportSize {
  return [input.width, input.height];
}

function sameSize(a: ViewportSize, b: ViewportSize) {
  return a[0] === b[0] && a[1] === b[1];
}

export function outputSize(input: ViewportSize, upscale?: Upscale, output?: ViewportImageSource): ViewportSize {
  let explicit: ViewportSize | undefined;
  if (typeof upscale === 'number') {
    if (!Number.isFinite(upscale) || upscale < 1 || upscale > 3) throw new Error('upscale must be between 1 and 3');
    explicit = [Math.round(input[0] * upscale), Math.round(input[1] * upscale)];
  } else if (upscale !== undefined) {
    explicit = [upscale.width, upscale.height];
  }
  const destination = output && resolveSize(output);
  if (destination && explicit && !sameSize(destination, explicit)) throw new Error('upscale conflicts with output dimensions');
  return destination ?? explicit ?? input;
}

function textureChannels(texture: GPUTexture) {
  if (texture.format.startsWith('rgba') || texture.format.startsWith('bgra') || texture.format.startsWith('rgb10a2')) return 4;
  if (texture.format === 'rg11b10ufloat' || texture.format === 'rgb9e5ufloat') return 3;
  if (texture.format.startsWith('rg')) return 2;
  if (texture.format.startsWith('r') || texture.format.startsWith('depth')) return 1;
  return 4;
}

function defaultChannels(role: ViewportRole) {
  return role === 'color' || role === 'output' ? 4 : role === 'depth' || role === 'roughness' || role === 'exposure' ? 1 : 3;
}

function describe(source: ViewportImageSource, role: ViewportRole, expected: ViewportSize, fallbackChannels?: number): FloatImage {
  if (!sameSize(resolveSize(source), expected)) throw new Error(`Invalid ${role} dimensions`);
  const descriptor = isTexture(source) ? { data: source, width: source.width, height: source.height } : source;
  const { data, offset = 0, rowStride } = descriptor;
  if (!Number.isSafeInteger(offset) || offset < 0 || offset % 4 !== 0) throw new Error(`Invalid ${role} byte offset`);
  const channels = descriptor.channels ?? fallbackChannels ?? (isTexture(data) ? (role === 'color'
    ? textureChannels(data) : Math.min(textureChannels(data), defaultChannels(role))) : defaultChannels(role));
  const format = descriptor.format ?? (data instanceof Uint16Array || (isTexture(data) && data.format.endsWith('16float')) ? 'float16' : 'float32');
  if (isTexture(data) && channels > textureChannels(data)) throw new Error(`Invalid ${role} texture channels`);
  if (isTexture(data) && (offset || rowStride !== undefined || !sameSize([data.width, data.height], expected))) {
    throw new Error(`Invalid ${role} texture descriptor`);
  }
  if (!isTexture(data) && !isBuffer(data) && !(data instanceof Float32Array) && !(data instanceof Uint16Array)) {
    throw new Error(`Invalid ${role} data`);
  }
  return { ...descriptor, channels, format, offset };
}

function binding(image: FloatImage, role: ViewportRole, layout: FrameLayout): ViewportInputImage {
  const { data, offset = 0 } = image;
  if (isTexture(data)) return { texture: data };
  if (isBuffer(data)) return { buffer: data, offset };
  const bytes = layout.pixels[role].bytes;
  if (data.byteLength < offset + bytes || (data instanceof Float32Array) !== (image.format === 'float32')) {
    throw new Error(`Invalid ${role} host array`);
  }
  return data.subarray(offset / data.BYTES_PER_ELEMENT, (offset + bytes) / data.BYTES_PER_ELEMENT);
}

export function describeLayout(kind: ViewportModelKind, size: ViewportSize, output: ViewportSize, pixels: Partial<Record<ViewportRole, ViewportPixelLayout>> = {}) {
  const color = pixels.color ?? { channels: 4 };
  const destination = pixels.output ?? { channels: color.channels, format: color.format };
  const normalized = normalizeFrameLayout(kind, size, output, new Map(Object.entries({ ...pixels, color, output: destination })), kind === 'spatial');
  return { normalized, key: JSON.stringify(normalized) };
}

export function describeFrame(kind: ViewportModelKind, inputs: SpatialDenoiseInputs | TemporalDenoiseInputs,
  output?: ViewportImageSource, upscale?: Upscale, exposureView?: ViewportImageSource) {
  const size = resolveSize(inputs.color);
  const destination = outputSize(size, upscale, output);
  const descriptors: Partial<Record<ViewportRole, FloatImage>> = {};
  for (const role of viewportRoles(kind)) {
    const source = (inputs as Partial<Record<ViewportRole, ViewportImageSource>>)[role];
    if (!source) throw new Error(`Missing ${role} input`);
    descriptors[role] = describe(source, role, size);
  }
  if (output) descriptors.output = describe(output, 'output', destination, descriptors.color!.channels);

  if (exposureView) descriptors.exposure = describe(exposureView, 'exposure', [1, 1]);
  const pixels = Object.fromEntries(Object.entries(descriptors).map(([role, { channels, format, rowStride }]) => [role, { channels, format, rowStride }]));
  if (!output) pixels.output = { channels: descriptors.color!.channels, format: descriptors.color!.format, rowStride: undefined };
  const layout = describeLayout(kind, size, destination, pixels);
  const images = Object.fromEntries(viewportRoles(kind).map(role => [role, binding(descriptors[role]!, role, layout.normalized)]));
  return { ...layout, descriptors, images, output: output ? binding(descriptors.output!, 'output', layout.normalized) : undefined,
    exposureView: descriptors.exposure && binding(descriptors.exposure, 'exposure', layout.normalized),
    gpu: isBuffer(descriptors.color!.data) || isTexture(descriptors.color!.data) };
}

export function allocatedOutput(data: ViewportImage, layout: FrameLayout): FloatImage {
  const { channels, format, rowWords } = layout.pixels.output;
  return { data: ArrayBuffer.isView(data) ? data : data.buffer, width: layout.output[0], height: layout.output[1],
    channels, format, rowStride: rowWords * 4 };
}
