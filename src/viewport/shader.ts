import type { PixelLayout } from './frame.js';

export interface ShaderBinding {
  name: string;
  value: string;
  write?: boolean;
  type?: string;
}

export interface ShaderJob {
  label: string;
  code: string;
  bindings: readonly ShaderBinding[];
  groupX: number;
  groupY: number;
  stage: number;
  work: number;
  uniform: DispatchUniform;
}

export const workgroupX = 8;
export const workgroupY = 8;

// Bound each dispatch for paced execution while keeping enough groups
// in flight to amortize dispatch overhead on pointwise layers.
const dispatchWork = 4096e6;

export function dispatchLimit(workPerItem: number) {
  return Math.max(1, Math.floor(dispatchWork / workPerItem));
}

// Minimize peak scratch for paired passes without adding dispatches.
export function dispatchSpan(items: number, workPerItem: number) {
  const limit = dispatchLimit(workPerItem);
  return Math.ceil(items / Math.ceil(items / limit));
}

export function read(name: string, value = name): ShaderBinding {
  return { name, value };
}

export function write(name: string, value = name): ShaderBinding {
  return { name, value, write: true };
}

export interface DispatchUniform {
  name: string;
  values: number[];
}

export function viewportUniform(binding: number, words: Record<string, number>, floats: Record<string, number> = {}) {
  const entries = (values: Record<string, number>) => Object.entries(values)
    .sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  const integers = entries(words);
  const scalars = entries(floats);
  const fields = [...integers.map(([name]) => name + ': u32'), ...scalars.map(([name]) => name + ': f32')];
  const floatBits = new Uint32Array(new Float32Array(scalars.map(([, value]) => value)).buffer);
  const values = [...integers.map(([, value]) => value), ...floatBits];
  return {
    uniform: { name: 'params/' + values.join('/'), values },
    declaration: /* wgsl */ `
struct ViewportParams { ${fields.join(', ')} }
@group(0) @binding(${binding}) var<uniform> params: ViewportParams;
`
  };
}

export interface ViewportShaderOptions {
  words?: Record<string, number>;
  floats?: Record<string, number>;
  firstRow?: number;
  groupPerItem?: boolean;
  threads?: number;
  subgroup?: boolean;
  extensions?: string;
}

export function shader(
  label: string, bindings: readonly ShaderBinding[], width: number, height: number,
  stage: number, workPerItem: number, source: string, helpers = '',
  options?: ViewportShaderOptions
): ShaderJob {
  const firstRow = options?.firstRow;
  const groupPerItem = options?.groupPerItem;
  const words: Record<string, number> = { width, height };
  if (firstRow !== undefined) words.firstRow = firstRow;
  const custom = options?.words;
  if (custom !== undefined) {
    for (const [name, value] of Object.entries(custom)) words[name] = value;
  }
  const { uniform, declaration } = viewportUniform(bindings.length, words, options?.floats);
  const storage = bindings.map(({ name, write, type }, i) =>
    `@group(0) @binding(${i}) var<storage, ${write ? 'read_write' : 'read'}> ${name}: ${type ?? 'array<u32>'};`
  ).join('\n');
  const code = /* wgsl */ `
${options?.extensions ?? ''}
${storage}
${declaration}
${helpers}
@compute @workgroup_size(${options?.threads ?? workgroupX}, ${options?.threads === undefined ? workgroupY : 1})
fn main(@builtin(${groupPerItem ? 'workgroup_id' : 'global_invocation_id'}) id: vec3u,
        @builtin(local_invocation_index) lane: u32${options?.subgroup ? ', @builtin(subgroup_id) subgroup: u32' : ''}) {
  ${groupPerItem ? '' : 'if (id.x >= params.width || id.y >= params.height) { return; }'}
  let px = id.x;
  let py = id.y${firstRow === undefined ? '' : ' + params.firstRow'};
  ${source}
}`;
  return { label, code, bindings: [...bindings, read('params', uniform.name)], uniform,
    groupX: groupPerItem ? width : Math.ceil(width / workgroupX), groupY: groupPerItem ? height : Math.ceil(height / workgroupY),
    stage, work: width * height * workPerItem };
}

export const shaderMath = /* wgsl */ `
const maxF32 = 3.4028234663852886e+38;
const maxHalf = 65504.0;
fn notNan(v: f32) -> f32 {
  return select(v, 0.0, (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u);
}
fn colorValue(v: f32) -> f32 { return clamp(notNan(v), 0.0, maxHalf); }
fn halfRound(v: f32) -> f32 { return quantizeToF16(v); }
fn sigmoid(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }
fn unpackRecord(a: u32, b: u32) -> vec4f {
  return vec4f(unpack2x16float(a), unpack2x16float(b));
}
fn clampCoord(p: vec2i, size: vec2i) -> vec2i { return clamp(p, vec2i(0), size - 1); }
fn inside(p: vec2i, size: vec2i) -> bool { return all(p >= vec2i(0)) && all(p < size); }
fn pixelIndex(p: vec2i, width: u32) -> u32 { return u32(p.y) * width + u32(p.x); }
`;

export const frameParams = /* wgsl */ `
fn param(i: u32) -> f32 { return bitcast<f32>(frame[i]); }
fn jitter() -> vec2f { return vec2f(param(0u), param(1u)); }
fn motionScale() -> vec2f { return vec2f(param(2u), param(3u)); }
fn previousJitter() -> vec2f { return vec2f(param(4u), param(5u)); }
fn historyValid() -> bool { return param(10u) >= 4.0; }
fn depthMode() -> u32 { return u32(param(10u)) & 3u; }
`;

export const e3m4WGSL = /* wgsl */ `
fn e3m4Encode(units: f32) -> u32 {
  let magnitude = clamp(abs(units), 0.0, 1984.0);
  let sign = (bitcast<u32>(units) >> 24u) & 128u;
  // Values below 32 have unit spacing. Above that, each binade
  // doubles the step while retaining four mantissa bits.
  let shift = max(131u, bitcast<u32>(magnitude) >> 23u) - 131u;
  let inverseStep = bitcast<f32>((127u - shift) << 23u);
  return sign | min(127u, shift * 16u + u32(round(magnitude * inverseStep)));
}
fn e3m4Decode(code: u32) -> f32 {
  let exponent = (code >> 4u) & 7u;
  let mantissa = code & 15u;
  let units = (mantissa + select(0u, 16u, exponent != 0u)) << (max(1u, exponent) - 1u);
  return f32(units) * select(0.03125, -0.03125, (code & 128u) != 0u);
}
fn codeAt(word: u32, lane: u32) -> u32 { return (word >> (lane * 8u)) & 255u; }
fn packCodes(c: vec4u) -> u32 { return c.x | (c.y << 8u) | (c.z << 16u) | (c.w << 24u); }
`;

export function pixelReader(name: string, layout: PixelLayout) {
  const load = layout.format === 'float32' ? `bitcast<f32>(${name}[u32(p.y) * params.${name}Stride + s])`
    : `unpack2x16float(${name}[u32(p.y) * params.${name}Stride + s / 2u])[s % 2u]`;
  return /* wgsl */ `
fn ${name}Channel(p: vec2i, c: u32) -> f32 {
  let s = u32(p.x) * ${layout.channels}u + min(c, ${layout.channels - 1}u);
  return ${load};
}
fn ${name}RGB(p: vec2i) -> vec3f {
  return vec3f(${name}Channel(p, 0u), ${name}Channel(p, 1u), ${name}Channel(p, 2u));
}
fn ${name}RGBA(p: vec2i) -> vec4f {
  return vec4f(${name}RGB(p), ${name}Channel(p, 3u));
}`;
}

export function recordReader(name: string) {
  return `fn ${name}At(index: u32) -> vec4f { return unpackRecord(${name}[index * 2u], ${name}[index * 2u + 1u]); }`;
}

export function recordStore(name: string, index: string, value: string) {
  return `${name}[(${index}) * 2u] = pack2x16float(${value}.xy);
  ${name}[(${index}) * 2u + 1u] = pack2x16float(${value}.zw);`;
}

export function featureReader(channels: number) {
  return `fn logit(pixel: u32, c: u32) -> f32 {
    return e3m4Decode(codeAt(features[pixel * ${Math.ceil(channels / 4)}u + c / 4u], c % 4u));
  }`;
}

export function softmax(name: string, count: number) {
  return /* wgsl */ `
fn ${name}(pixel: u32, base: u32) -> array<f32, ${count}> {
  var weights: array<f32, ${count}>;
  var top = -64.0;
  for (var i = 0u; i < ${count}u; i++) {
    weights[i] = logit(pixel, base + i);
    top = max(top, weights[i]);
  }
  var sum = 0.0;
  for (var i = 0u; i < ${count}u; i++) {
    weights[i] = exp(weights[i] - top);
    sum += weights[i];
  }
  for (var i = 0u; i < ${count}u; i++) { weights[i] /= sum; }
  return weights;
}`;
}
