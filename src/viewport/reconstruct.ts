import type { FrameLayout } from './frame.js';
import { regionUniform, regionWGSL, type ViewportRegion } from './input.js';
import type { ViewportModel } from './model.js';
import {
  e3m4WGSL, featureReader, frameParams, pixelReader, read, recordReader,
  recordStore, shader, shaderMath, softmax, write
} from './shader.js';

export function firstPyramidJob(model: ViewportModel, layout: FrameLayout, region: ViewportRegion, head: string) {
  const temporal = layout.kind === 'temporal';
  const bindings = [read('color'), write('dst', 'pyramid0')];
  const rec = model.spec.kernel ** 2 + 5;
  if (temporal) bindings.push(read('frame'), read('features', head), read('warped'), write('newHidden', 'nextHidden'));
  return shader('pyramid0', bindings, region.width, region.height, 5, temporal ? 32 : 4, /* wgsl */ `
  let p = vec2i(i32(px), i32(py)) + regionOrigin();
  let q = clampCoord(p, fullOutput());
  let i = py * params.width + px;
  ${temporal ? /* wgsl */ `
  let at = pixelIndex(q - regionOrigin(), params.width);
  let j = at * 6u;
  let previous = unpackRecord(warped[j], warped[j + 1u]);
  let hidden = unpackRecord(warped[j + 2u], warped[j + 3u]);
  let gate = sigmoid(logit(at, ${rec + 5}u)) * select(0.0, ${model.accumScale}, historyValid());
  let base = vec2i(floor(sourcePosition(q, jitter())));
  let taps = resampleWeights(at, ${rec + 6}u);
  var value = vec4f(0.0);
  for (var tap = 0u; tap < 9u; tap++) {
    let t = clampCoord(base + vec2i(i32(tap % 3u) - 1, i32(tap / 3u) - 1), fullInput());
    value += cleanColor(t) * taps[tap];
  }
  value += (previous - value) * (sigmoid(logit(at, ${rec + 15}u)) * gate);
  if (inCore(p)) {
    let newIndex = pixelIndex(p, params.outputWidth);
    let current = vec4f(sigmoid(logit(at, ${rec}u)), sigmoid(logit(at, ${rec + 1}u)),
      sigmoid(logit(at, ${rec + 2}u)), sigmoid(logit(at, ${rec + 3}u)));
    let state = current + (hidden - current) * (sigmoid(logit(at, ${rec + 4}u)) * gate);
    ${recordStore('newHidden', 'newIndex', 'state')}
  }
  ` : 'let value = cleanColor(q);'}
  ${recordStore('dst', 'i', 'value')}
`, shaderMath + regionWGSL + pixelReader('color', layout.pixels.color) +
    (temporal ? frameParams + e3m4WGSL + featureReader(rec + 16) + softmax('resampleWeights', 9) : '') + /* wgsl */ `
fn cleanColor(p: vec2i) -> vec4f {
  let v = colorRGBA(p);
  return vec4f(colorValue(v.x), colorValue(v.y), colorValue(v.z), colorValue(v.w));
}`, regionUniform(layout, region, { colorStride: layout.pixels.color.rowWords }));
}

export function downsampleJob(level: number, width: number, height: number) {
  const source = 'pyramid' + (level - 1);
  const dest = 'pyramid' + level;
  return shader(dest, [read('src', source), write('dst', dest)], width, height, 5, 16, /* wgsl */ `
  let i = py * params.width + px;
  let s = (py * (params.width * 2u) + px) * 2u;
  let value = (srcAt(s) + srcAt(s + 1u) + srcAt(s + (params.width * 2u)) + srcAt(s + (params.width * 2u + 1u))) * 0.25;
  ${recordStore('dst', 'i', 'value')}
`, shaderMath + recordReader('src'));
}

export function filterJob(model: ViewportModel, layout: FrameLayout, region: ViewportRegion, level: number,
  channels: number, head: string) {
  const k = model.spec.kernel;
  const taps = k * k;
  const w = region.width >> level;
  const h = region.height >> level;
  const coarse = level !== 4;
  const finest = level === 0;
  const dest = finest ? 'nextColor' : 'filtered' + level;
  const bindings = [read('features', head), read('fine', 'pyramid' + level), write('dst', dest)];
  if (coarse) bindings.push(read('lower', 'filtered' + (level + 1)));
  return shader('filter' + level, bindings, w, h, 6, (taps + (coarse ? 4 : 0)) * 8, /* wgsl */ `
  let p = vec2i(i32(px), i32(py));
  let imagePixel = p + regionOrigin();
  ${finest ? 'if (!inCore(imagePixel)) { return; }' : ''}
  let i = py * params.width + px;
  let t = filterWeights(i, 0u);
  let size = vec2i(i32(params.width), i32(params.height));
  var value = vec4f(0.0);
  for (var tap = 0u; tap < ${taps}u; tap++) {
    let q = clampCoord(p + vec2i(i32(tap % ${k}u) - ${k >> 1}, i32(tap / ${k}u) - ${k >> 1}), size);
    value += fineAt(pixelIndex(q, params.width)) * t[tap];
  }
  ${coarse ? /* wgsl */ `
  let up = upWeights(i, ${taps}u);
  let phase = (p - 1) >> vec2u(1u);
  var v = vec4f(0.0);
  for (var tap = 0u; tap < 4u; tap++) {
    let q = clampCoord(phase + vec2i(i32(tap % 2u), i32(tap / 2u)), size / 2);
    v += lowerAt(pixelIndex(q, (params.width / 2u))) * up[tap];
  }
  value += (v - value) * sigmoid(logit(i, ${taps + 4}u));
  ` : ''}
  let destination = ${finest ? 'pixelIndex(imagePixel, params.outputWidth)' : 'i'};
  ${recordStore('dst', 'destination', 'value')}
`, shaderMath + e3m4WGSL + regionWGSL + recordReader('fine') + featureReader(channels) +
    softmax('filterWeights', taps) + (coarse ? recordReader('lower') + softmax('upWeights', 4) : ''), regionUniform(layout, region));
}

export function outputJob(layout: FrameLayout) {
  const [w, h] = layout.output;
  const { channels, format, rowWords } = layout.pixels.output;
  const half = format === 'float16';
  const samples = w * channels;
  const words = Math.ceil(samples / (half ? 2 : 1));
  return shader('output', [read('src', 'nextColor'), write('dst', 'output')], words, h, 7, 4, /* wgsl */ `
  let i = py * params.rowWords + px;
  ${half ? /* wgsl */ `
    let channel = px * 2u;
    let a = valueAt(channel, py);
    var b = 0.0;
    if (channel + 1u < params.samples) { b = valueAt(channel + 1u, py); }
    dst[i] = pack2x16float(vec2f(a, b));
  ` : 'dst[i] = bitcast<u32>(valueAt(px, py));'}
`, shaderMath + recordReader('src') + /* wgsl */ `
fn valueAt(s: u32, y: u32) -> f32 {
  return max(0.0, srcAt(y * params.outputWidth + s / ${channels}u)[s % ${channels}u]);
}`, { words: { outputWidth: w, rowWords, samples } });
}
