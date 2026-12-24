import type { PixelLayout, ViewportSize } from './frame.js';

export interface ShaderBinding {
  name: string;
  value: string;
  write?: boolean;
}

export interface ShaderJob {
  label: string;
  code: string;
  bindings: readonly ShaderBinding[];
  groupX: number;
  groupY: number;
  stage: number;
  work: number;
  band?: { name: string; first: number; rows: number };
}

export const workgroupX = 8;
export const workgroupY = 8;

export function read(name: string, value = name): ShaderBinding {
  return { name, value };
}

export function write(name: string, value = name): ShaderBinding {
  return { name, value, write: true };
}

export function shader(
  label: string, bindings: readonly ShaderBinding[], width: number, height: number,
  stage: number, workPerItem: number, source: string, helpers = '',
  options?: { firstRow?: number; groupPerItem?: boolean }
): ShaderJob {
  const first = options?.firstRow;
  const groupPerItem = options?.groupPerItem;
  const band = first === undefined ? undefined : { name: `band/${first}/${height}`, first, rows: height };
  const entries = band ? [...bindings, read('dispatchBand', band.name)] : bindings;
  const storage = entries.map(({ name, write }, i) =>
    `@group(0) @binding(${i}) var<storage, ${write ? 'read_write' : 'read'}> ${name}: array<u32>;`
  ).join('\n');
  const code = /* wgsl */ `
${storage}
${helpers}
@compute @workgroup_size(${workgroupX}, ${workgroupY})
fn main(@builtin(${groupPerItem ? 'workgroup_id' : 'global_invocation_id'}) id: vec3u,
        @builtin(local_invocation_index) lane: u32) {
  if (id.x >= ${width}u || id.y >= ${band ? 'dispatchBand[1]' : height + 'u'}) { return; }
  let px = id.x;
  let py = id.y${band ? ' + dispatchBand[0]' : ''};
  ${source}
}`;
  return { label, code, bindings: entries, band, groupX: groupPerItem ? width : Math.ceil(width / workgroupX), groupY: groupPerItem ? height : Math.ceil(height / workgroupY),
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
  if (magnitude < 32.0) { return sign | u32(round(magnitude)); }
  let power = (bitcast<u32>(magnitude) >> 23u) - 127u;
  let step = f32(1u << (power - 4u));
  return sign | min(127u, (power - 4u) * 16u + u32(round(magnitude / step)));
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
  const load = layout.format === 'float32' ? `bitcast<f32>(${name}[u32(p.y) * ${layout.rowWords}u + s])`
    : `unpack2x16float(${name}[u32(p.y) * ${layout.rowWords}u + s / 2u])[s % 2u]`;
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

export function sizeWGSL(size: ViewportSize) {
  return `vec2i(${size[0]}, ${size[1]})`;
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
