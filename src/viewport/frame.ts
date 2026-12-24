import type { ViewportModelKind } from './model.js';

export type ViewportFormat = 'float32' | 'float16';
export type ViewportSize = readonly [width: number, height: number];
export type ViewportAOV = 'color' | 'albedo' | 'normal' | 'diffuseAlbedo' | 'specularAlbedo' | 'roughness' | 'depth' | 'motion';
export type ViewportRole = ViewportAOV | 'output' | 'exposure';
export type ViewportDepth =
  | { mode: 'linear' }
  | { mode: 'forward-z' | 'reverse-z'; near: number; far: number };

export interface ViewportPixelLayout {
  channels: number;
  format?: ViewportFormat;
  rowStride?: number;
}

export interface ViewportFrameLayout {
  inputSize: ViewportSize;
  outputSize?: ViewportSize;
  pixels?: Partial<Record<ViewportRole, ViewportPixelLayout>>;
}

export interface ViewportFrameParams {
  exposure?: number;
  jitter?: readonly [number, number];
  motionScale?: readonly [number, number];
  depth?: ViewportDepth;
  reset?: boolean;
  frameId?: number;
  previousFrameId?: number;
}

export interface PixelLayout {
  channels: number;
  format: ViewportFormat;
  rowWords: number;
  bytes: number;
}

export interface FrameLayout {
  kind: ViewportModelKind;
  input: ViewportSize;
  output: ViewportSize;
  roles: ViewportRole[];
  pixels: Record<string, PixelLayout>;
}

const spatialRoles: ViewportAOV[] = ['color', 'albedo', 'normal'];
const temporalRoles: ViewportAOV[] = ['color', 'diffuseAlbedo', 'specularAlbedo', 'normal', 'roughness', 'depth', 'motion'];

export function viewportRoles(kind: ViewportModelKind): ViewportAOV[] {
  return kind === 'temporal' ? temporalRoles : spatialRoles;
}

function checkedSize([w, h]: ViewportSize): ViewportSize {
  if (!Number.isSafeInteger(w) || !Number.isSafeInteger(h) || w < 1 || h < 1 ||
      w > 0x7fffffff || h > 0x7fffffff) {
    throw new Error('Viewport image sizes must be positive integers');
  }
  return [w, h];
}

export function normalizeFrameLayout(
  kind: ViewportModelKind, inputSize: ViewportSize, outputSize: ViewportSize, layouts: ReadonlyMap<string, ViewportPixelLayout>, rgbaGuides = false
): FrameLayout {
  const input = checkedSize(inputSize);
  const output = checkedSize(outputSize);
  if (kind === 'spatial' && (output[0] !== input[0] || output[1] !== input[1])) {
    throw new Error('Spatial output must match the input size');
  }
  if (output[0] < input[0] || output[1] < input[1] ||
      Math.floor(output[0] / 3) > input[0] || Math.floor(output[1] / 3) > input[1]) {
    throw new Error('Temporal output must be between 1× and 3× per axis, allowing input rounding down');
  }
  const roles: ViewportRole[] = [...viewportRoles(kind), 'output', 'exposure'];
  const pixels: Record<string, PixelLayout> = {};
  for (const role of roles) {
    const lay = layouts.get(role);
    const color = role === 'color' || role === 'output';
    const albedo = role === 'albedo' || role === 'diffuseAlbedo' || role === 'specularAlbedo';
    const variable = color || albedo;
    const defaultChannels = role === 'depth' || role === 'roughness' || role === 'exposure' ? 1 : 3;
    const channels = lay?.channels ?? (role === 'output' ? pixels.color.channels : defaultChannels);
    const format = lay?.format ?? 'float32';
    if (!Number.isInteger(channels) || channels < 1 ||
        (variable ? channels > (color || rgbaGuides ? 4 : 3) :
          channels !== defaultChannels && !(rgbaGuides && role === 'normal' && channels === 4))) {
      throw new Error(`Invalid Viewport channel count for ${role}`);
    }
    if (role === 'output' && channels !== pixels.color.channels) {
      throw new Error('Viewport output must match the color channel count');
    }
    if (format !== 'float32' && format !== 'float16') throw new Error(`Invalid Viewport format for ${role}`);
    const size = role === 'output' ? output : input;
    const width = role === 'exposure' ? 1 : size[0];
    const height = role === 'exposure' ? 1 : size[1];
    const rowBytes = width * channels * (format === 'float16' ? 2 : 4);
    const rowStride = lay?.rowStride ?? Math.ceil(rowBytes / 4) * 4;
    const bytes = height * rowStride;
    if (!Number.isSafeInteger(bytes) || rowStride < rowBytes || rowStride % 4 !== 0 || bytes > 0xffffffff) {
      throw new Error(`Invalid Viewport row stride or buffer size for ${role}`);
    }
    pixels[role] = { channels, format, rowWords: rowStride / 4, bytes };
  }
  return { kind, input, output, roles, pixels };
}

export const viewportFrameBytes = 48;

export interface ViewportHistoryState {
  parity: number;
  jitter: readonly [number, number];
  valid: boolean;
  frameId?: number;
  autoExposure: boolean;
}

export function initialViewportHistory(): ViewportHistoryState {
  return { parity: 0, jitter: [0, 0], valid: false, autoExposure: false };
}

export function viewportFrameConstants(
  params: ViewportFrameParams,
  history: ViewportHistoryState,
  gpuExposure: boolean
): { bytes: Uint8Array; next: ViewportHistoryState } {
  const jitter = params.jitter ?? [0, 0];
  const motion = params.motionScale ?? [1, 1];
  const exposure = params.exposure ?? 0;
  const depth = params.depth;
  if (jitter.some((v) => !Number.isFinite(v) || Math.abs(v) > 0.5)) throw new Error('Viewport jitter must be in [-0.5, 0.5]');
  if (motion.some((v) => !Number.isFinite(Math.fround(v)))) throw new Error('Viewport motion scale must be finite');
  if (params.exposure !== undefined && (!(Math.fround(exposure) > 0) || !Number.isFinite(Math.fround(exposure)))) {
    throw new Error('Viewport exposure must be positive and finite');
  }
  if (gpuExposure && params.exposure !== undefined) throw new Error('Specify one Viewport exposure source');
  for (const id of [params.frameId, params.previousFrameId]) {
    if (id !== undefined && (!Number.isSafeInteger(id) || id < 0)) throw new Error('Invalid Viewport frame ID');
  }
  const valid = history.valid && !params.reset;
  if (valid && params.previousFrameId !== undefined && params.previousFrameId !== history.frameId) {
    throw new Error('Viewport motion must point to the last successful frame. Reset the sequence after a gap.');
  }
  let mode = 0;
  let m22 = 0;
  let m32 = 0;
  if (depth && depth.mode !== 'linear') {
    const { near, far } = depth;
    if (depth.mode !== 'forward-z' && depth.mode !== 'reverse-z') throw new Error('Invalid Viewport depth mode');
    if (!(Math.fround(near) > 0) || !Number.isFinite(Math.fround(near)) ||
        !(far > near) || (far !== Infinity && !Number.isFinite(Math.fround(far)))) {
      throw new Error('Viewport hardware depth requires 0 < near < far');
    }
    mode = depth.mode === 'reverse-z' ? 1 : 2;
    m22 = far === Infinity ? 0 : near / (near - far);
    m32 = far === Infinity ? near : near / (1 - near / far);
    if (mode === 2) {
      m22 = 1 - m22;
      m32 = -m32;
    }
    if (!Number.isFinite(Math.fround(m22)) || !Number.isFinite(Math.fround(m32))) {
      throw new Error('Viewport hardware depth coefficients exceed float32 range');
    }
  }
  const autoExposure = !gpuExposure && !exposure;
  const words = Float32Array.of(jitter[0], jitter[1], valid ? motion[0] : 0, valid ? motion[1] : 0,
    history.jitter[0], history.jitter[1], m22, m32, exposure, gpuExposure ? 1 : 0,
    valid ? mode + 4 : mode, valid && history.autoExposure ? 1 : 0);
  return {
    bytes: new Uint8Array(words.buffer),
    next: { parity: 1 - history.parity, jitter: [jitter[0], jitter[1]], valid: true, frameId: params.frameId, autoExposure }
  };
}
