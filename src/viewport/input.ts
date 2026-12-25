import { hdrForwardWGSL } from '../hdrTransfer.js';
import type { FrameLayout } from './frame.js';
import type { ViewportModel } from './model.js';
import { floatEmbedWGSL } from './network.js';
import {
  dispatchSpan, frameParams, pixelReader, read, recordReader, shader, shaderMath, write, type ShaderJob, type ViewportShaderOptions
} from './shader.js';

export interface ViewportRegion {
  x: number;
  y: number;
  width: number;
  height: number;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export function materialWords(temporal: boolean) {
  // Split the temporal AOVs so both planes fit a default storage binding at UHD.
  return { base: temporal ? 2 : 3, temporal: temporal ? 3 : 0 };
}

export function materialJob(layout: FrameLayout) {
  const temporal = layout.kind === 'temporal';
  const albedo = temporal ? 'diffuseAlbedo' : 'albedo';
  const roles = temporal ? [albedo, 'normal', 'specularAlbedo', 'roughness'] : [albedo, 'normal'];
  const helpers = roles.map((role) => pixelReader(role, layout.pixels[role])).join('\n');
  const strides: Record<string, number> = {};
  for (const role of roles) strides[role + 'Stride'] = layout.pixels[role].rowWords;
  const words = materialWords(temporal);
  const bindings = [...roles.map(role => read(role)), write('dst', 'material')];
  if (temporal) bindings.push(write('extra', 'materialExtra'));
  return shader('material', bindings,
    layout.input[0], layout.input[1], 0, 12, /* wgsl */ `
  let p = vec2i(i32(px), i32(py));
  let i = py * params.width + px;
  let aov = ${albedo}RGB(p);
  let nr = normalRGB(p);
  let a = vec4f(albedoValue(aov.x), albedoValue(aov.y), albedoValue(aov.z), normalValue(nr.x));
  let b = vec2f(normalValue(nr.y), normalValue(nr.z));
  let mat = i * ${words.base}u;
  dst[mat] = pack2x16float(a.xy);
  dst[mat + 1u] = pack2x16float(a.zw);
  ${temporal ? `
  let sp = specularAlbedoRGB(p);
  let c = vec4f(albedoValue(sp.x), albedoValue(sp.y), albedoValue(sp.z), albedoValue(roughnessChannel(p, 0u)));
  let second = i * ${words.temporal}u;
  extra[second] = pack2x16float(b);
  extra[second + 1u] = pack2x16float(c.xy);
  extra[second + 2u] = pack2x16float(c.zw);
  ` : 'dst[mat + 2u] = pack2x16float(b);'}
`, helpers + shaderMath + /* wgsl */ `
fn albedoValue(v: f32) -> f32 { return clamp(notNan(v), 0.0, 1.0); }
fn normalValue(v: f32) -> f32 { return clamp(notNan(v), -1.0, 1.0) * 0.5 + 0.5; }
`, { words: strides });
}

export const exposureBinEdge = 16;

export function exposureJobs(layout: FrameLayout) {
  const [w, h] = layout.input;
  const nx = Math.ceil(w / exposureBinEdge);
  const ny = Math.ceil(h / exposureBinEdge);
  const bins = shader('exposure/bins', [read('color'), read('frame'), write('dst', 'exposureBins')], nx, ny, 0, 256, /* wgsl */ `
  if (param(8u) > 0.0 || param(9u) != 0.0) { return; }
  let x0 = px * params.inputWidth / params.width;
  let y0 = py * params.inputHeight / params.height;
  let x1 = (px + 1u) * params.inputWidth / params.width;
  let y1 = (py + 1u) * params.inputHeight / params.height;
  var sum = 0.0;
  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) {
      let v = colorRGB(vec2i(i32(x), i32(y)));
      let rgb = clamp(vec3f(notNan(v.x), notNan(v.y), notNan(v.z)), vec3f(0.0), vec3f(maxF32));
      sum += dot(rgb, vec3f(0.212671, 0.71516, 0.072169));
    }
  }
  dst[py * params.width + px] = bitcast<u32>(sum / f32((x1 - x0) * (y1 - y0)));
`, pixelReader('color', layout.pixels.color) + shaderMath + frameParams,
    { words: { inputWidth: w, inputHeight: h, colorStride: layout.pixels.color.rowWords } });
  const temporal = layout.kind === 'temporal';
  const bindings = [read('frame'), read('userExposure', 'exposure'), read('bins', 'exposureBins'),
    write('dst', 'nextExposure')];
  if (temporal) bindings.push(read('previous', 'previousExposure'));
  const reduce = shader('exposure/reduce', bindings, 1, 1, 0, nx * ny, /* wgsl */ `
  var value = param(8u);
  if (param(9u) != 0.0) {
    value = userExposureChannel(vec2i(0), 0u);
    if (!(value > 0.0 && value <= maxF32)) { value = 1.0; }
  } else if (value <= 0.0) {
    var sum = 0.0;
    var count = 0u;
    for (var i = 0u; i < params.bins; i++) {
      let y = bitcast<f32>(bins[i]);
      if (y > 1e-8) { sum += log2(y); count += 1u; }
    }
    var prev = 1.0;
    ${temporal ? 'if (param(11u) != 0.0) { prev = bitcast<f32>(previous[0]); }' : ''}
    value = prev;
    if (count > 0u) {
      let estimate = 0.18 / exp2(sum / f32(count));
      if (estimate > 0.0 && estimate <= maxF32) {
        value = estimate;
        ${temporal ? 'if (param(11u) != 0.0) { value = 1.0 / (0.05 / estimate + 0.95 / prev); }' : ''}
      }
    }
  }
  dst[0] = bitcast<u32>(value);
`, shaderMath + frameParams + pixelReader('userExposure', layout.pixels.exposure),
    { words: { bins: nx * ny, userExposureStride: layout.pixels.exposure.rowWords } });
  return [bins, reduce];
}

export function geometryJob(model: ViewportModel, layout: FrameLayout) {
  const [w, h] = layout.input;
  return shader('geometry', [read('depth'), read('motion'), read('frame'), read('oldDepth', 'previousDepth'),
    write('newDepth', 'nextDepth'), write('geometry')], w, h, 0, 24, /* wgsl */ `
  let p = vec2i(i32(px), i32(py));
  let image = vec2i(i32(params.width), i32(params.height));
  let raw = linearDepth(p);
  var nearest = raw;
  var delta = motionRGB(p);
  var projected = raw + depthDelta(delta.z);
  var mv = delta.xy;

  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      if (x == 0 && y == 0) { continue; }
      let q = clampCoord(p + vec2i(x, y), image);
      let d = linearDepth(q);
      delta = motionRGB(q);
      if (d < nearest) {
        nearest = d;
        mv = delta.xy;
      }
      projected = min(projected, d + depthDelta(delta.z));
    }
  }
  projected = min(projected, maxF32);
  let i = py * params.width + px;
  newDepth[i] = bitcast<u32>(nearest);
  var visibility = 0.0;
  mv = vec2f(0.0) + mv * motionScale();
  mv = vec2f(motionValue(mv.x), motionValue(mv.y));
  if (historyValid()) {
    let past = vec2f(p) + mv + previousJitter() - jitter();
    let base = vec2i(floor(past));
    let t = fract(past);
    for (var y = 0; y < 2; y++) {
      for (var x = 0; x < 2; x++) {
        let q = base + vec2i(x, y);
        if (inside(q, image)) {
          let old = bitcast<f32>(oldDepth[pixelIndex(q, params.width)]);
          let ratio = abs((projected - old) / max(old, 1e-7));
          if (ratio < ${model.disocclusionThreshold}) {
            visibility += select(1.0 - t.x, t.x, x != 0) * select(1.0 - t.y, t.y, y != 0);
          }
        }
      }
    }
  }
  let slope = (raw - nearest) / max(raw, 1.1754943508222875e-38);
  geometry[i * 2u] = pack2x16float(mv);
  geometry[i * 2u + 1u] = pack2x16float(vec2f(visibility, slope));
`, shaderMath + frameParams + pixelReader('depth', layout.pixels.depth) +
    pixelReader('motion', layout.pixels.motion) + /* wgsl */ `
fn linearDepth(p: vec2i) -> f32 {
  let raw = depthChannel(p, 0u);
  var value = raw;
  if (depthMode() != 0u) {
    value = param(7u) / (clamp(raw, 0.0, 1.0) - param(6u));
  }
  if ((bitcast<u32>(raw) & 0x7fffffffu) > 0x7f800000u || !(value > 0.0 && value < maxF32)) {
    return maxF32;
  }
  return value;
}
fn depthDelta(v: f32) -> f32 { return clamp(notNan(v), -maxF32, maxF32); }
fn motionValue(v: f32) -> f32 { return clamp(notNan(v), -maxHalf, maxHalf); }
`, { words: { depthStride: layout.pixels.depth.rowWords, motionStride: layout.pixels.motion.rowWords } });
}

export function regionUniform(layout: FrameLayout, region: ViewportRegion, strides: Record<string, number> = {}): ViewportShaderOptions {
  const [inputWidth, inputHeight] = layout.input;
  const [outputWidth, outputHeight] = layout.output;
  const words: Record<string, number> = {
    inputWidth, inputHeight, outputWidth, outputHeight,
    originX: region.x, originY: region.y, left: region.left, top: region.top, right: region.right, bottom: region.bottom
  };
  for (const [name, value] of Object.entries(strides)) words[name] = value;
  const floats: Record<string, number> = {
    inputScaleX: inputWidth / outputWidth, inputScaleY: inputHeight / outputHeight,
    outputScaleX: outputWidth / inputWidth, outputScaleY: outputHeight / inputHeight
  };
  return { words, floats };
}

export const regionWGSL = /* wgsl */ `
fn regionOrigin() -> vec2i { return vec2i(i32(params.originX), i32(params.originY)); }
fn fullInput() -> vec2i { return vec2i(i32(params.inputWidth), i32(params.inputHeight)); }
fn fullOutput() -> vec2i { return vec2i(i32(params.outputWidth), i32(params.outputHeight)); }
fn outputScale() -> vec2f { return vec2f(params.outputScaleX, params.outputScaleY); }
fn sourcePosition(p: vec2i, offset: vec2f) -> vec2f {
  return (vec2f(p) + 0.5) * vec2f(params.inputScaleX, params.inputScaleY) + offset;
}
fn inCore(p: vec2i) -> bool {
  return all(p >= vec2i(i32(params.left), i32(params.top))) && all(p < vec2i(i32(params.right), i32(params.bottom)));
}
`;

export function warpJob(layout: FrameLayout, region: ViewportRegion) {
  return shader('warp', [read('geometry'), read('frame'), read('oldColor', 'previousColor'),
    read('oldHidden', 'previousHidden'), read('exposureValue', 'nextExposure'), write('warped')], region.width, region.height, 1, 64, /* wgsl */ `
  let p0 = vec2i(i32(px), i32(py)) + regionOrigin();
  let p = clampCoord(p0, fullOutput());
  let i = (py * params.width + px) * 6u;
  var outCol = vec4f(0.0);
  var outHid = vec4f(0.0);
  if (historyValid()) {
    let q = clampCoord(vec2i(floor(sourcePosition(p, jitter()))), fullInput());
    let j = pixelIndex(q, params.inputWidth);
    let mv = unpack2x16float(geometry[j * 2u]);
    let past = vec2f(p) + mv * outputScale();
    let base = vec2i(floor(past));
    let t = fract(past);
    let wx = catmull(t.x);
    let wy = catmull(t.y);
    var lowC = vec4f(maxHalf);
    var highC = vec4f(-maxHalf);
    var lowH = vec4f(maxHalf);
    var highH = vec4f(-maxHalf);
    for (var y = 0u; y < 4u; y++) {
      for (var x = 0u; x < 4u; x++) {
        let tap = base + vec2i(i32(x) - 1, i32(y) - 1);
        var c = vec4f(0.0);
        var h = vec4f(0.0);
        if (inside(tap, fullOutput())) {
          let k = pixelIndex(tap, params.outputWidth);
          c = oldColorAt(k);
          h = oldHiddenAt(k);
        }
        let weight = wx[x] * wy[y];
        outCol += weight * c;
        outHid += weight * h;
        if (x >= 1u && x <= 2u && y >= 1u && y <= 2u) {
          lowC = min(lowC, c);
          highC = max(highC, c);
          lowH = min(lowH, h);
          highH = max(highH, h);
        }
      }
    }
    outCol = clamp(outCol, lowC, highC);
    outHid = clamp(outHid, lowH, highH);
  }
  warped[i] = pack2x16float(outCol.xy);
  warped[i + 1u] = pack2x16float(outCol.zw);
  warped[i + 2u] = pack2x16float(outHid.xy);
  warped[i + 3u] = pack2x16float(outHid.zw);
  let exposure = bitcast<f32>(exposureValue[0]);
  let rgb = vec3f(outCol.x, outCol[${Math.min(layout.pixels.color.channels - 1, 1)}u],
    outCol[${Math.min(layout.pixels.color.channels - 1, 2)}u]) * exposure;
  warped[i + 4u] = pack2x16float(vec2f(encode(rgb.x), encode(rgb.y)));
  warped[i + 5u] = pack2x16float(vec2f(encode(rgb.z), 0.0));
`, shaderMath + frameParams + regionWGSL + recordReader('oldColor') + recordReader('oldHidden') + hdrForwardWGSL('pu') + encodeWGSL + /* wgsl */ `
fn catmull(t: f32) -> vec4f {
  let t2 = t * t;
  return vec4f(t * (-0.5 + t * (1.0 - 0.5 * t)), 1.0 + t2 * (-2.5 + 1.5 * t),
    t * (0.5 + t * (2.0 - 1.5 * t)), t2 * (-0.5 + 0.5 * t));
}`, regionUniform(layout, region));
}

function featureWords(temporal: boolean) {
  return temporal ? 10 : 5;
}

function featureJob(layout: FrameLayout, region: ViewportRegion, height: number, firstRow?: number) {
  const temporal = layout.kind === 'temporal';
  const bindings = [read('color'), read('material'), read('exposureValue', 'nextExposure'), write('features')];
  if (temporal) bindings.push(read('frame'), read('geometry'), read('motion'), read('materialExtra'));
  const words = materialWords(temporal);
  const strides: Record<string, number> = { colorStride: layout.pixels.color.rowWords };
  if (temporal) strides.motionStride = layout.pixels.motion.rowWords;
  return shader('features', bindings, region.width, height, 1, 32, /* wgsl */ `
  let p = vec2i(i32(px), i32(py)) + regionOrigin();
  let dest = (id.y * params.width + px) * ${featureWords(temporal)}u;
  let valid = inside(p, fullOutput());
  if (!valid) {
    for (var i = 0u; i < ${featureWords(temporal)}u; i++) { features[dest + i] = 0u; }
    return;
  }
  ${temporal ? 'let pos = sourcePosition(p, jitter());' : 'let pos = vec2f(p);'}
  let q = clampCoord(vec2i(floor(pos)), fullInput());
  let i = pixelIndex(q, params.inputWidth);
  let exposed = colorRGB(q) * bitcast<f32>(exposureValue[0]);
  let col = vec3f(encode(exposed.x), encode(exposed.y), encode(exposed.z));
  let mat = i * ${words.base}u;
  let a = unpackRecord(material[mat], material[mat + 1u]);
  ${temporal ? `let second = i * ${words.temporal}u;` : ''}
  let n = unpack2x16float(${temporal ? 'materialExtra[second]' : 'material[mat + 2u]'});
  features[dest] = pack2x16float(col.xy);
  features[dest + 1u] = pack2x16float(vec2f(col.z, a.x));
  features[dest + 2u] = pack2x16float(a.yz);
  ${temporal ? /* wgsl */ `
  let spec = unpackRecord(materialExtra[second + 1u], materialExtra[second + 2u]);
  let g = unpack2x16float(geometry[i * 2u + 1u]);
  var raw = motionRGB(q).xy * motionScale();
  raw = clamp(vec2f(notNan(raw.x), notNan(raw.y)), vec2f(-maxHalf), vec2f(maxHalf));
  let speed = length(raw * outputScale());
  let f = fract(pos);
  features[dest + 3u] = pack2x16float(spec.xy);
  features[dest + 4u] = pack2x16float(vec2f(spec.z, a.w));
  features[dest + 5u] = pack2x16float(n);
  features[dest + 6u] = pack2x16float(vec2f(spec.w, g.x));
  features[dest + 7u] = pack2x16float(vec2f(g.y, f.x));
  features[dest + 8u] = pack2x16float(vec2f(f.y, min(speed, 1.0)));
  features[dest + 9u] = pack2x16float(vec2f(min(speed / 64.0, 1.0), 0.0));
  ` : /* wgsl */ `
  features[dest + 3u] = pack2x16float(vec2f(a.w, n.x));
  features[dest + 4u] = pack2x16float(vec2f(n.y, 0.0));
  `}
`, shaderMath + (temporal ? frameParams : '') + regionWGSL +
    pixelReader('color', layout.pixels.color) + (temporal ? pixelReader('motion', layout.pixels.motion) : '') +
    hdrForwardWGSL('pu') + encodeWGSL, { ...regionUniform(layout, region, strides), firstRow });
}

const encodeWGSL = /* wgsl */ `
fn encode(v: f32) -> f32 { return HDRForward(clamp(notNan(v), 0.0, maxF32)); }
`;

export function embeddingJobs(
  model: ViewportModel, layout: FrameLayout, region: ViewportRegion, shaderF16: boolean,
  banded: boolean, allocate: (name: string, bytes: number) => void
) {
  const { width, height } = region;
  const [first, second] = model.spec.embed;
  const work = first.input * first.output + second.input * second.output;
  // Each embedded pixel consumes a 2x2 block. Only the feature buffer is
  // local to the band, so history reads and embedded writes stay aligned.
  const rows = banded ? 2 * dispatchSpan(height / 2, 2 * width * work) : height;
  allocate('features', width * rows * featureWords(layout.kind === 'temporal') * 4);
  allocate('embedded', width * height * second.output);
  const jobs: ShaderJob[] = [];
  for (let y = 0; y < height; y += rows) {
    const count = Math.min(rows, height - y);
    jobs.push(featureJob(layout, region, count, banded ? y : undefined),
      embedJob(model, layout, region, shaderF16, work, count / 2, banded ? y / 2 : undefined));
  }
  return jobs;
}

function embedJob(
  model: ViewportModel, layout: FrameLayout, region: ViewportRegion, shaderF16: boolean,
  work: number, height: number, firstRow?: number
) {
  const temporal = layout.kind === 'temporal';
  const [first, second] = model.spec.embed;
  const pairs = Math.ceil(first.input / 2);
  const featureStride = featureWords(temporal);
  const bindings = [read('features'), read('wa', first.name), read('wb', second.name), write('dst', 'embedded')];
  if (temporal) bindings.push(read('warped'));
  const width = region.width / 2;
  const dispatch = regionUniform(layout, region);
  dispatch.firstRow = firstRow;
  dispatch.groupPerItem = true;
  // Features arrive as binary16 and the hidden layer already rounds to
  // binary16. Keeping both in that format doubles patch reuse at the
  // same shared memory cost. Dot products and accumulation stay in f32.
  if (shaderF16) dispatch.extensions = 'enable f16;';
  const groups = shaderF16 ? 8 : 4;
  const scalar = shaderF16 ? 'f16' : 'f32';
  const roundHidden = shaderF16 ? 'vec4h' : 'quantizeToF16';
  const unroll = (size: number, body: (i: number) => string) =>
    Array.from({ length: size }, (_, i) => body(i)).join('\n  ');
  return shader('embed', bindings, width / groups, height, 1, 4 * groups * work, /* wgsl */ `
  for (var item = lane; item < ${pairs * 4 * groups}u; item += 64u) {
    let phase = item / ${pairs}u;
    let k = item % ${pairs}u;
    let x = (px * ${groups}u + phase / 4u) * 2u + phase % 2u;
    let dy = (phase / 2u) % 2u;
    let stride = params.width * ${2 * groups}u;
    let pixel = (id.y * 2u + dy) * stride + x;
    var value = vec2f(0.0);
    ${temporal ? /* wgsl */ `
    if (k < ${featureStride}u) { value = unpack2x16float(features[pixel * ${featureStride}u + k]); }
    let y = py * 2u + dy;
    let p = vec2i(i32(x), i32(y)) + regionOrigin();
    if (k >= 9u && inside(p, fullOutput())) {
      let j = (y * stride + x) * 6u;
      let rg = unpack2x16float(warped[j + 4u]);
      let b = unpack2x16float(warped[j + 5u]).x;
      switch k {
        case 9u: { value.y = rg.x; }
        case 10u: { value = vec2f(rg.y, b); }
        default: { value = unpack2x16float(warped[j + k - 9u]); }
      }
    }
    ` : 'value = unpack2x16float(features[pixel * '+featureStride+'u + k]);'}
    featurePairs[item] = vec2<${scalar}>(value);
  }
  workgroupBarrier();
  ${unroll(groups, i => `var firstSum${i} = vec4f(firstBias(lane));`)}
  for (var k = 0u; k < ${pairs}u; k++) {
    let w = firstWeight(lane, k);
    ${unroll(groups, i => `firstSum${i} += vec4f(${Array.from({ length: 4 }, (_, phase) =>
      `dot(vec2f(featurePairs[${(i * 4 + phase) * pairs}u + k]), w)`).join(', ')});`)}
  }
  ${unroll(groups, i => `inner[${i * 64}u + lane] = ${roundHidden}(max(firstSum${i}, vec4f(0.0)));`)}
  workgroupBarrier();
  let o = lane % 32u;
  let row = lane / 32u;
  ${unroll(groups / 2, i => `var secondSum${i} = vec4f(secondBias(o));`)}
  for (var k = 0u; k < 32u; k++) {
    let w = secondWeight(o, k);
    let index = row * 64u + k * 2u;
    ${unroll(groups / 2, i => `{
      let a = vec4f(inner[index + ${i * 128}u]);
      let b = vec4f(inner[index + ${i * 128 + 1}u]);
      secondSum${i} += vec4f(${Array.from({ length: 4 }, (_, phase) =>
        `dot(vec2f(a[${phase}], b[${phase}]), w)`).join(', ')});
    }`)}
  }
  ${unroll(groups / 2, i => `{
    let codes = vec4u(round(clamp(secondSum${i}, vec4f(0.0), vec4f(255.0))));
    dst[((py * params.width + px) * ${groups}u + row + ${i * 2}u) * 32u + o] = pack4xU8(codes);
  }`)}
`, shaderMath + (temporal ? regionWGSL : '') +
    floatEmbedWGSL(first, 'wa', 'first') + floatEmbedWGSL(second, 'wb', 'second') + /* wgsl */ `
var<workgroup> featurePairs: array<vec2<${scalar}>, ${pairs * 4 * groups}>;
var<workgroup> inner: array<vec4<${scalar}>, ${groups * 64}>;
`, dispatch);
}
