import type { ViewportConv, ViewportModel } from './model.js';
import { e3m4WGSL, read, shader, write, workgroupY, type ShaderJob } from './shader.js';

export type ViewportDot = 'unpack' | 'packed';

export function packViewportConv(model: ViewportModel, conv: ViewportConv): Uint8Array {
  const raw = model.tensors.get(conv.name + '.weight')!.data;
  const bias = model.tensors.get(conv.name + '.bias')!.data;
  if (conv.dtype === 'Float16') {
    const halfRowBytes = Math.ceil(conv.input / 2) * 4;
    const result = new Uint8Array(conv.output * halfRowBytes + bias.length);
    for (let o = 0; o < conv.output; ++o) {
      result.set(raw.subarray(o * conv.input * 2, (o + 1) * conv.input * 2), o * halfRowBytes);
    }
    result.set(bias, conv.output * halfRowBytes);
    return result;
  }

  // Each input word's weights for consecutive outputs are adjacent.
  const weights = new Uint8Array(raw.length + conv.output * 12);
  const taps = conv.kernel * conv.kernel;
  for (let o = 0; o < conv.output; ++o) {
    let sum = 0;
    for (let tap = 0; tap < taps; ++tap) {
      for (let i = 0; i < conv.input; ++i) {
        const byte = raw[(o * conv.input + i) * taps + tap];
        const offset = ((tap * (conv.input / 4) + (i >> 2)) * conv.output + o) * 4 + (i & 3);
        weights[offset] = byte;
        sum += (byte << 24) >> 24;
      }
    }
    new DataView(weights.buffer).setInt32(raw.length + conv.output * 8 + o * 4, sum * 128, true);
  }
  weights.set(model.tensors.get(conv.name + '.scale')!.data, raw.length);
  weights.set(bias, raw.length + conv.output * 4);
  return weights;
}

export function floatEmbedWGSL(conv: ViewportConv, weights: string, fn: string) {
  const row = Math.ceil(conv.input / 2);
  return /* wgsl */ `
fn ${fn}Weight(out: u32, pair: u32) -> vec2f { return unpack2x16float(${weights}[out * ${row}u + pair]); }
fn ${fn}Bias(out: u32) -> f32 { return bitcast<f32>(${weights}[${row * conv.output}u + out]); }
`;
}

interface Shape { width: number; height: number }
interface ConvOptions {
  residual?: { value: string; scale: number };
  headChannels?: number;
  dot: ViewportDot;
}

function dotProduct(mode: ViewportDot) {
  return mode === 'packed' ? /* wgsl */ `
fn product(a: u32, w: u32) -> i32 { return dot4I8Packed(a ^ 0x80808080u, w); }
` : /* wgsl */ `
fn product(a: u32, w: u32) -> i32 {
  let v = vec4i(unpack4xU8(a)) * unpack4xI8(w);
  return v.x + v.y + v.z + v.w;
}`;
}

export function quantConvJobs(conv: ViewportConv, input: string, shape: Shape, options: ConvOptions): ShaderJob[] {
  const head = options.headChannels;
  const outWords = Math.ceil((head ?? conv.output) / 4);
  const outWidth = head === undefined ? shape.width : shape.width * 2;
  const outHeight = head === undefined ? shape.height : shape.height * 2;
  const inWords = conv.input / 4;
  const kernel = conv.kernel;
  const radius = kernel >> 1;
  const weightsWords = conv.input * conv.output * kernel * kernel / 4;
  const bindings = [read('src', input), read('weights', conv.name), write('dst', conv.name + '/out')];
  if (options.residual) bindings.push(read('res', options.residual.value));
  const samples = kernel === 1 ? `let si = (sy * ${shape.width}u + sx) * ${inWords}u;` : `
    let tx = i32(sx) + i32(tap % ${kernel}u) - ${radius};
    let ty = i32(sy) + i32(tap / ${kernel}u) - ${radius};
    let valid = tx >= 0 && tx < ${shape.width} && ty >= 0 && ty < ${shape.height};
    let si = (u32(ty) * ${shape.width}u + u32(tx)) * ${inWords}u;`;
  // The centered packed path includes zero-padding as centered -128 so the
  // same precomputed correction applies to every pixel.
  const inputWord = kernel === 1 ? 'src[si + i]' : 'select(0u, src[si + i], valid)';
  const oc = head === undefined ? 'word * 4u + lane' : '(word * 4u + lane) * 4u + phase';
  const finish = head !== undefined ? 'e3m4Encode(value)' : 'u32(round(clamp(value, 0.0, 255.0)))';
  const residual = options.residual
    ? `value += f32(codeAt(res[(sy * ${shape.width}u + sx) * ${outWords}u + word], lane)) * ${options.residual.scale};`
    : '';
  const body = /* wgsl */ `
  let x = px / ${outWords}u;
  let word = px % ${outWords}u;
  let sx = ${head === undefined ? 'x' : 'x / 2u'};
  let sy = ${head === undefined ? 'py' : 'py / 2u'};
  let phase = 2u * (py % 2u) + x % 2u;
  var accum = vec4i(0);
  for (var tap = 0u; tap < ${kernel * kernel}u; tap++) {
    ${samples}
    for (var i = 0u; i < ${inWords}u; i++) {
      let a = ${inputWord};
      let base = (tap * ${inWords}u + i) * ${conv.output}u;
      for (var lane = 0u; lane < 4u; lane++) {
        let o = ${oc};
        if (o < ${conv.output}u) { accum[lane] += product(a, weights[base + o]); }
      }
    }
  }
  var codes = vec4u(0);
  for (var lane = 0u; lane < 4u; lane++) {
    let o = ${oc};
    if (o < ${conv.output}u) {
      let total = accum[lane] ${options.dot === 'packed' ? `+ bitcast<i32>(weights[${weightsWords + conv.output * 2}u + o])` : ''};
      var value = f32(total) * bitcast<f32>(weights[${weightsWords}u + o]) + bitcast<f32>(weights[${weightsWords + conv.output}u + o]);
      ${residual}
      codes[lane] = ${finish};
    }
  }
  dst[(py * ${outWidth}u + x) * ${outWords}u + word] = packCodes(codes); `;
  const work = 4 * conv.input * kernel * kernel;
  // Bound expensive dispatches while keeping row starts workgroup-aligned.
  const rows = Math.max(workgroupY, Math.floor(32e6 / (outWidth * outWords * work) / workgroupY) * workgroupY);
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < outHeight; start += rows) {
    jobs.push(shader(conv.name, bindings, outWidth * outWords, Math.min(rows, outHeight - start),
      kernel === 1 ? 3 : 2, work, body, e3m4WGSL + dotProduct(options.dot), { firstRow: start }));
  }
  return jobs;
}

export function poolingJob(source: string, dest: string, width: number, height: number, channels: number) {
  const words = channels / 4;
  return shader(dest, [read('src', source), write('dst', dest)], width * words, height, 4, 16, /* wgsl */ `
  let word = px % ${words}u;
  let x = px / ${words}u;
  let i = ((py * ${width * 2}u + x) * 2u) * ${words}u + word;
  let upper = max(unpack4xU8(src[i]), unpack4xU8(src[i + ${words}u]));
  let lower = max(unpack4xU8(src[i + ${width * 2 * words}u]), unpack4xU8(src[i + ${(width * 2 + 1) * words}u]));
  dst[py * ${width * words}u + px] = pack4xU8(max(upper, lower));
`);
}

export function skipJob(up: string, skip: string, dest: string, width: number, height: number, channels: number) {
  const words = channels / 4;
  return shader(dest, [read('up', up), read('skip', skip), write('dst', dest)], width * words, height, 4, 4, /* wgsl */ `
  let word = px % ${words}u;
  let x = px / ${words}u;
  let i = py * ${width * words}u + px;
  let j = ((py / 2u) * ${width / 2}u + x / 2u) * ${words}u + word;
  dst[i] = pack4xU8(min(unpack4xU8(up[j]) + unpack4xU8(skip[i]), vec4u(255u)));
`);
}
