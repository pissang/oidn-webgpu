import { hdrForwardWGSL } from '../hdrTransfer.js';
import type { FrameLayout } from './frame.js';
import type { ViewportModel } from './model.js';
import { floatEmbedWGSL } from './network.js';
import {
  frameParams, pixelReader, read, recordReader, recordStore, shader, shaderMath, sizeWGSL, write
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

export function materialJob(layout: FrameLayout) {
  const temporal = layout.kind === 'temporal';
  const albedo = temporal ? 'diffuseAlbedo' : 'albedo';
  const roles = temporal ? [albedo, 'normal', 'specularAlbedo', 'roughness'] : [albedo, 'normal'];
  const helpers = roles.map((role) => pixelReader(role, layout.pixels[role])).join('\n');
  return shader('material', [...roles.map(role => read(role)), write('dst', 'material')],
    layout.input[0], layout.input[1], 0, 12, /* wgsl */ `
  let p = vec2i(i32(px), i32(py));
  let i = py * ${layout.input[0]}u + px;
  let aov = ${albedo}RGB(p);
  let nr = normalRGB(p);
  let a = vec4f(albedoValue(aov.x), albedoValue(aov.y), albedoValue(aov.z), normalValue(nr.x));
  let b = vec4f(normalValue(nr.y), normalValue(nr.z), 0.0, 0.0);
  ${temporal ? `
  let sp = specularAlbedoRGB(p);
  let c = vec4f(albedoValue(sp.x), albedoValue(sp.y), albedoValue(sp.z), albedoValue(roughnessChannel(p, 0u)));
  dst[i * 6u + 4u] = pack2x16float(c.xy);
  dst[i * 6u + 5u] = pack2x16float(c.zw);
  ` : ''}
  dst[i * ${temporal ? 6 : 4}u] = pack2x16float(a.xy);
  dst[i * ${temporal ? 6 : 4}u + 1u] = pack2x16float(a.zw);
  dst[i * ${temporal ? 6 : 4}u + 2u] = pack2x16float(b.xy);
  dst[i * ${temporal ? 6 : 4}u + 3u] = pack2x16float(b.zw);
`, helpers + shaderMath + /* wgsl */ `
fn albedoValue(v: f32) -> f32 { return clamp(notNan(v), 0.0, 1.0); }
fn normalValue(v: f32) -> f32 { return clamp(notNan(v), -1.0, 1.0) * 0.5 + 0.5; }
`);
}

export const exposureBinEdge = 16;

export function exposureJobs(layout: FrameLayout) {
  const [w, h] = layout.input;
  const nx = Math.ceil(w / exposureBinEdge);
  const ny = Math.ceil(h / exposureBinEdge);
  const bins = shader('exposure/bins', [read('color'), read('frame'), write('dst', 'exposureBins')], nx, ny, 0, 256, /* wgsl */ `
  if (param(8u) > 0.0 || param(9u) != 0.0) { return; }
  let x0 = px * ${w}u / ${nx}u;
  let y0 = py * ${h}u / ${ny}u;
  let x1 = (px + 1u) * ${w}u / ${nx}u;
  let y1 = (py + 1u) * ${h}u / ${ny}u;
  var sum = 0.0;
  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) {
      let v = colorRGB(vec2i(i32(x), i32(y)));
      let rgb = clamp(vec3f(notNan(v.x), notNan(v.y), notNan(v.z)), vec3f(0.0), vec3f(maxF32));
      sum += dot(rgb, vec3f(0.212671, 0.71516, 0.072169));
    }
  }
  dst[py * ${nx}u + px] = bitcast<u32>(sum / f32((x1 - x0) * (y1 - y0)));
`, pixelReader('color', layout.pixels.color) + shaderMath + frameParams);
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
    for (var i = 0u; i < ${nx * ny}u; i++) {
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
`, shaderMath + frameParams + pixelReader('userExposure', layout.pixels.exposure));
  return [bins, reduce];
}

export function geometryJob(model: ViewportModel, layout: FrameLayout) {
  const [w, h] = layout.input;
  return shader('geometry', [read('depth'), read('motion'), read('frame'), read('oldDepth', 'previousDepth'),
    write('newDepth', 'nextDepth'), write('geometry')], w, h, 0, 24, /* wgsl */ `
  let p = vec2i(i32(px), i32(py));
  let image = ${sizeWGSL(layout.input)};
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
  let i = py * ${w}u + px;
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
          let old = bitcast<f32>(oldDepth[pixelIndex(q, ${w}u)]);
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
`);
}

export function regionWGSL(layout: FrameLayout, region: ViewportRegion) {
  return /* wgsl */ `
const origin = vec2i(${region.x}, ${region.y});
const fullInput = ${sizeWGSL(layout.input)};
const fullOutput = ${sizeWGSL(layout.output)};
const regionSize = vec2i(${region.width}, ${region.height});
fn sourcePosition(p: vec2i, offset: vec2f) -> vec2f {
  return (vec2f(p) + 0.5) * (vec2f(fullInput) / vec2f(fullOutput)) + offset;
}
fn inCore(p: vec2i) -> bool {
  return all(p >= vec2i(${region.left}, ${region.top})) && all(p < vec2i(${region.right}, ${region.bottom}));
}
`;
}

export function warpJob(layout: FrameLayout, region: ViewportRegion) {
  const [w] = layout.input;
  return shader('warp', [read('geometry'), read('frame'), read('oldColor', 'previousColor'),
    read('oldHidden', 'previousHidden'), read('exposureValue', 'nextExposure'), write('warped')], region.width, region.height, 1, 64, /* wgsl */ `
  let p0 = vec2i(i32(px), i32(py)) + origin;
  let p = clampCoord(p0, fullOutput);
  let i = (py * ${region.width}u + px) * 6u;
  var outCol = vec4f(0.0);
  var outHid = vec4f(0.0);
  if (historyValid()) {
    let q = clampCoord(vec2i(floor(sourcePosition(p, jitter()))), fullInput);
    let j = pixelIndex(q, ${w}u);
    let mv = unpack2x16float(geometry[j * 2u]);
    let past = vec2f(p) + mv * (vec2f(fullOutput) / vec2f(fullInput));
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
        if (inside(tap, fullOutput)) {
          let k = pixelIndex(tap, u32(fullOutput.x));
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
`, shaderMath + frameParams + regionWGSL(layout, region) + recordReader('oldColor') + recordReader('oldHidden') + hdrForwardWGSL('pu') + encodeWGSL + /* wgsl */ `
fn catmull(t: f32) -> vec4f {
  let t2 = t * t;
  return vec4f(t * (-0.5 + t * (1.0 - 0.5 * t)), 1.0 + t2 * (-2.5 + 1.5 * t),
    t * (0.5 + t * (2.0 - 1.5 * t)), t2 * (-0.5 + 0.5 * t));
}`);
}

export function featureJob(layout: FrameLayout, region: ViewportRegion) {
  const temporal = layout.kind === 'temporal';
  const [w] = layout.input;
  const bindings = [read('color'), read('material'), read('exposureValue', 'nextExposure'), write('features')];
  if (temporal) bindings.push(read('frame'), read('geometry'), read('motion'));
  return shader('features', bindings, region.width, region.height, 1, 32, /* wgsl */ `
  let p = vec2i(i32(px), i32(py)) + origin;
  let dest = (py * ${region.width}u + px) * ${temporal ? 10 : 5}u;
  let valid = inside(p, fullOutput);
  if (!valid) {
    for (var i = 0u; i < ${temporal ? 10 : 5}u; i++) { features[dest + i] = 0u; }
    return;
  }
  ${temporal ? 'let pos = sourcePosition(p, jitter());' : 'let pos = vec2f(p);'}
  let q = clampCoord(vec2i(floor(pos)), fullInput);
  let i = pixelIndex(q, ${w}u);
  let exposed = colorRGB(q) * bitcast<f32>(exposureValue[0]);
  let col = vec3f(encode(exposed.x), encode(exposed.y), encode(exposed.z));
  let mat = i * ${temporal ? 6 : 4}u;
  let a = unpackRecord(material[mat], material[mat + 1u]);
  let n = unpack2x16float(material[mat + 2u]);
  features[dest] = pack2x16float(col.xy);
  features[dest + 1u] = pack2x16float(vec2f(col.z, a.x));
  features[dest + 2u] = pack2x16float(a.yz);
  ${temporal ? /* wgsl */ `
  let spec = unpackRecord(material[mat + 4u], material[mat + 5u]);
  let g = unpack2x16float(geometry[i * 2u + 1u]);
  var raw = motionRGB(q).xy * motionScale();
  raw = clamp(vec2f(notNan(raw.x), notNan(raw.y)), vec2f(-maxHalf), vec2f(maxHalf));
  let speed = length(raw * (vec2f(fullOutput) / vec2f(fullInput)));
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
`, shaderMath + (temporal ? frameParams : '') + regionWGSL(layout, region) +
    pixelReader('color', layout.pixels.color) + (temporal ? pixelReader('motion', layout.pixels.motion) : '') +
    hdrForwardWGSL('pu') + encodeWGSL);
}

const encodeWGSL = /* wgsl */ `
fn encode(v: f32) -> f32 { return HDRForward(clamp(notNan(v), 0.0, maxF32)); }
`;

export function embedJob(model: ViewportModel, layout: FrameLayout, region: ViewportRegion) {
  const temporal = layout.kind === 'temporal';
  const [first, second] = model.spec.embed;
  const pairs = Math.ceil(first.input / 2);
  const bindings = [read('features'), read('wa', first.name), read('wb', second.name), write('dst', 'embedded')];
  if (temporal) bindings.push(read('warped'));
  const width = region.width / 2;
  const height = region.height / 2;
  return shader('embed', bindings, width, height, 1, 4 * (first.input * first.output + second.input * second.output), /* wgsl */ `
  if (lane < ${pairs * 4}u) {
    let phase = lane / ${pairs}u;
    let k = lane % ${pairs}u;
    let x = px * 2u + phase % 2u;
    let y = py * 2u + phase / 2u;
    let pixel = y * ${region.width}u + x;
    var value = vec2f(0.0);
    ${temporal ? /* wgsl */ `
    if (k < 10u) { value = unpack2x16float(features[pixel * 10u + k]); }
    let p = vec2i(i32(x), i32(y)) + origin;
    if (k >= 9u && inside(p, fullOutput)) {
      let j = pixel * 6u;
      let rg = unpack2x16float(warped[j + 4u]);
      let b = unpack2x16float(warped[j + 5u]).x;
      switch k {
        case 9u: { value.y = rg.x; }
        case 10u: { value = vec2f(rg.y, b); }
        default: { value = unpack2x16float(warped[j + k - 9u]); }
      }
    }
    ` : 'value = unpack2x16float(features[pixel * '+pairs+'u + k]);'}
    featurePairs[lane] = value;
  }
  workgroupBarrier();
  for (var phase = 0u; phase < 4u; phase++) {
    var value = firstBias(lane);
    for (var k = 0u; k < ${pairs}u; k++) {
      value += dot(featurePairs[phase * ${pairs}u + k], firstWeight(lane, k));
    }
    inner[phase * 64u + lane] = halfRound(max(value, 0.0));
  }
  workgroupBarrier();
  if (lane < 32u) {
    var codes = vec4u(0);
    for (var phase = 0u; phase < 4u; phase++) {
      var value = secondBias(lane);
      for (var k = 0u; k < 32u; k++) {
        let i = phase * 64u + k * 2u;
        value += dot(vec2f(inner[i], inner[i + 1u]), secondWeight(lane, k));
      }
      codes[phase] = u32(round(clamp(value, 0.0, 255.0)));
    }
    dst[(py * ${width}u + px) * 32u + lane] = pack4xU8(codes);
  }
`, shaderMath + (temporal ? regionWGSL(layout, region) : '') +
    floatEmbedWGSL(first, 'wa', 'first') + floatEmbedWGSL(second, 'wb', 'second') + /* wgsl */ `
var<workgroup> featurePairs: array<vec2f, ${pairs * 4}>;
var<workgroup> inner: array<f32, 256>;
`, { groupPerItem: true });
}
