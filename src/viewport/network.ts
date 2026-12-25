import { packMatrixPanel, type ViewportMatrix } from './matrixWeights.js';
import type { ViewportConv, ViewportModel } from './model.js';
import { e3m4WGSL, read, shader, write, workgroupY, type ShaderJob, type ViewportShaderOptions } from './shader.js';

export type ViewportDot = 'unpack' | 'packed' | 'matrix';
export type ViewportScalarDot = Exclude<ViewportDot, 'matrix'>;

// Per-channel scale, bias and integer zero-point correction.
const constantWords = 3;

export function panelConstants(conv: ViewportConv, options: ConvOptions) {
  const words = conv.output * constantWords;
  const type = options.headChannels === undefined ? `array<vec4u, ${words / 4}>` : `array<u32, ${words}>`;
  return { ...read('weights', conv.name), type };
}

export function packViewportConv(
  model: ViewportModel, conv: ViewportConv, layout?: ViewportMatrix | 'tiled', head = false
): { data: Uint8Array; panel?: ReturnType<typeof packMatrixPanel> } {
  const raw = model.tensors.get(conv.name + '.weight')!.data;
  const bias = model.tensors.get(conv.name + '.bias')!.data;
  if (conv.dtype === 'Float16') {
    const halfRowBytes = Math.ceil(conv.input / 2) * 4;
    const result = new Uint8Array(conv.output * halfRowBytes + bias.length);
    for (let o = 0; o < conv.output; ++o) {
      result.set(raw.subarray(o * conv.input * 2, (o + 1) * conv.input * 2), o * halfRowBytes);
    }
    result.set(bias, conv.output * halfRowBytes);
    return { data: result };
  }

  const taps = conv.kernel * conv.kernel;
  const constants = new Uint8Array(conv.output * constantWords * 4);
  const sums = new DataView(constants.buffer);
  let maxAbsoluteSum = 0;
  for (let o = 0; o < conv.output; ++o) {
    let sum = 0;
    let absoluteSum = 0;
    const end = (o + 1) * conv.input * taps;
    for (let j = o * conv.input * taps; j < end; j++) {
      const signed = (raw[j] << 24) >> 24;
      sum += signed;
      absoluteSum += Math.abs(signed);
    }
    sums.setInt32(conv.output * 8 + o * 4, sum * 128, true);
    maxAbsoluteSum = Math.max(maxAbsoluteSum, absoluteSum);
  }
  constants.set(model.tensors.get(conv.name + '.scale')!.data);
  constants.set(bias, conv.output * 4);
  // Centered activations have magnitude at most 128. This bound covers
  // every partial sum, independent of how a matrix unit groups its terms.
  if (layout && maxAbsoluteSum * 128 <= 2 ** 24) {
    return { data: constants, panel: packMatrixPanel(raw, conv, layout, head) };
  }

  // Each input word's weights for consecutive outputs are adjacent.
  const weights = new Uint8Array(raw.length + constants.length);
  for (let o = 0; o < conv.output; ++o) {
    for (let tap = 0; tap < taps; ++tap) {
      for (let i = 0; i < conv.input; ++i) {
        const offset = ((tap * (conv.input / 4) + (i >> 2)) * conv.output + o) * 4 + (i & 3);
        weights[offset] = raw[(o * conv.input + i) * taps + tap];
      }
    }
  }
  weights.set(constants, raw.length);
  return { data: weights };
}

export function floatEmbedWGSL(conv: ViewportConv, weights: string, fn: string) {
  const row = Math.ceil(conv.input / 2);
  return /* wgsl */ `
fn ${fn}Weight(out: u32, pair: u32) -> vec2f { return unpack2x16float(${weights}[out * ${row}u + pair]); }
fn ${fn}Bias(out: u32) -> f32 { return bitcast<f32>(${weights}[${row * conv.output}u + out]); }
`;
}

export interface ConvShape { width: number; height: number }
export interface ConvOptions {
  residual?: { value: string; scale: number };
  headChannels?: number;
  dot: ViewportScalarDot;
}

function dotProduct(mode: ViewportScalarDot) {
  return mode === 'packed' ? /* wgsl */ `
fn product(a: u32, w: u32) -> i32 { return dot4I8Packed(a ^ 0x80808080u, w); }
` : /* wgsl */ `
fn product(a: u32, w: u32) -> i32 {
  let v = vec4i(unpack4xU8(a)) * unpack4xI8(w);
  return v.x + v.y + v.z + v.w;
}`;
}

export function convBindings(conv: ViewportConv, input: string, options: ConvOptions, dot: ViewportDot) {
  const weights = dot === 'matrix' ? panelConstants(conv, options) : read('weights', conv.name);
  const bindings = [read('src', input), weights, write('dst', conv.name + '/out')];
  if (options.residual) bindings.push(read('res', options.residual.value));
  return bindings;
}

// Intermediate panel outputs are four adjacent channels of one pixel.
// The correction, scale, bias and optional residual all share that grouping.
export function panelValuesWGSL(
  conv: ViewportConv, stage: 'expand' | 'output', residual = false, unsignedInput = false
) {
  const words = conv.output / 4;
  const weights = stage === 'expand' ? 'expandWeights' : 'weights';
  const correction = unsignedInput ? '' : ` + bitcast<vec4i>(${weights}[${words * 2}u + word])`;
  const add = residual
    ? 'value = fma(vec4f(unpack4xU8(res[index])), vec4f(params.residualScale), value);'
    : '';
  return /* wgsl */ `
fn ${stage === 'expand' ? 'expandValue' : 'panelValue'}(accum: vec4i, word: u32, index: u32) -> vec4f {
  let total = accum${correction};
  let scale = bitcast<vec4f>(${weights}[word]);
  let bias = bitcast<vec4f>(${weights}[${words}u + word]);
  var value = fma(vec4f(total), scale, bias);
  ${add}
  return round(clamp(value, vec4f(0.0), vec4f(255.0)));
}`;
}

export function quantizeWGSL(
  conv: ViewportConv, options: ConvOptions, dot: ViewportScalarDot | 'panel', unsignedInput = dot === 'unpack'
) {
  if (dot === 'panel' && options.headChannels === undefined) {
    return panelValuesWGSL(conv, 'output', !!options.residual, unsignedInput) + /* wgsl */ `
fn quantize4(accum: vec4i, word: u32, index: u32) -> u32 {
  return pack4xU8(vec4u(panelValue(accum, word, index)));
}`;
  }
  const weightsWords = dot === 'panel' ? 0 : conv.input * conv.output * conv.kernel * conv.kernel / 4;
  const residual = options.residual
    ? `value = fma(f32(codeAt(res[(sy * tensorWidth + sx) * ${conv.output / 4}u + o / 4u], o % 4u)), params.residualScale, value);`
    : '';
  return /* wgsl */ `
fn quantize(accum: i32, o: u32, sx: u32, sy: u32, tensorWidth: u32) -> u32 {
  let total = accum ${!unsignedInput ? `+ bitcast<i32>(weights[${weightsWords + conv.output * 2}u + o])` : ''};
  var value = fma(f32(total), bitcast<f32>(weights[${weightsWords}u + o]), bitcast<f32>(weights[${weightsWords + conv.output}u + o]));
  ${residual}
  return ${options.headChannels !== undefined ? 'e3m4Encode(value)' : 'u32(round(clamp(value, 0.0, 255.0)))'};
}`;
}

export function quantConvJobs(conv: ViewportConv, input: string, shape: ConvShape, options: ConvOptions): ShaderJob[] {
  const head = options.headChannels;
  const outWords = Math.ceil((head ?? conv.output) / 4);
  const outWidth = head === undefined ? shape.width : shape.width * 2;
  const outHeight = head === undefined ? shape.height : shape.height * 2;
  const inWords = conv.input / 4;
  const kernel = conv.kernel;
  const radius = kernel >> 1;
  const bindings = convBindings(conv, input, options, options.dot);
  const samples = kernel === 1 ? `let si = (sy * tensorWidth + sx) * ${inWords}u;` : `
    let tx = i32(sx) + i32(tap % ${kernel}u) - ${radius};
    let ty = i32(sy) + i32(tap / ${kernel}u) - ${radius};
    let valid = tx >= 0 && tx < i32(tensorWidth) && ty >= 0 && ty < i32(tensorHeight);
    let si = (u32(max(ty, 0)) * tensorWidth + u32(max(tx, 0))) * ${inWords}u;`;
  // The centered packed path includes zero-padding as centered -128 so the
  // same precomputed correction applies to every pixel.
  const inputWord = kernel === 1 ? 'let a = src[si + i];' : 'var a = 0u; if (valid) { a = src[si + i]; }';
  const stride = head === undefined ? 1 : 4;
  const firstOutput = head === undefined ? 'word * 4u' : 'word * 16u + phase';
  const validOutput = (lane: number) => head !== undefined && head % 4 !== 0 && lane >= head % 4;
  const products = Array.from({ length: 4 }, (_, lane) => {
    const output = `o + ${lane * stride}u`;
    const add = `accum${lane} += product(a, weights[base + ${output}]);`;
    return validOutput(lane) ? `if (${output} < ${conv.output}u) { ${add} }` : add;
  }).join('\n      ');
  const codes = Array.from({ length: 4 }, (_, lane) => {
    const output = `o + ${lane * stride}u`;
    const store = `codes[${lane}u] = quantize(accum${lane}, ${output}, sx, sy, tensorWidth);`;
    return validOutput(lane) ? `if (${output} < ${conv.output}u) { ${store} }` : store;
  }).join('\n  ');
  const body = /* wgsl */ `
  let tensorWidth = params.tensorWidth;
  let tensorHeight = params.tensorHeight;
  let x = px / ${outWords}u;
  let word = px % ${outWords}u;
  let sx = ${head === undefined ? 'x' : 'x / 2u'};
  let sy = ${head === undefined ? 'py' : 'py / 2u'};
  let phase = 2u * (py % 2u) + x % 2u;
  let o = ${firstOutput};
  var accum0 = 0i;
  var accum1 = 0i;
  var accum2 = 0i;
  var accum3 = 0i;
  for (var tap = 0u; tap < ${kernel * kernel}u; tap++) {
    ${samples}
    for (var i = 0u; i < ${inWords}u; i++) {
      ${inputWord}
      let base = (tap * ${inWords}u + i) * ${conv.output}u;
      ${products}
    }
  }
  var codes = vec4u(0);
  ${codes}
  dst[(py * ${head === undefined ? 'tensorWidth' : '(tensorWidth * 2u)'} + x) * ${outWords}u + word] = packCodes(codes); `;
  const work = 4 * conv.input * kernel * kernel;
  // Bound expensive dispatches while keeping row starts workgroup-aligned.
  const rows = Math.max(workgroupY, Math.floor(32e6 / (outWidth * outWords * work) / workgroupY) * workgroupY);
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < outHeight; start += rows) {
    jobs.push(shader(conv.name, bindings, outWidth * outWords, Math.min(rows, outHeight - start),
      kernel === 1 ? 3 : 2, work, body, e3m4WGSL + dotProduct(options.dot) + quantizeWGSL(conv, options, options.dot),
      convolutionUniform(shape, options, start)));
  }
  return jobs;
}

export function convolutionUniform(shape: ConvShape, options: ConvOptions, firstRow: number): ViewportShaderOptions {
  const dispatch: ViewportShaderOptions = { firstRow, words: { tensorWidth: shape.width, tensorHeight: shape.height } };
  if (options.residual !== undefined) dispatch.floats = { residualScale: options.residual.scale };
  return dispatch;
}

export function poolingJob(source: string, dest: string, width: number, height: number, channels: number) {
  const words = channels / 4;
  return shader(dest, [read('src', source), write('dst', dest)], width * words, height, 4, 16, /* wgsl */ `
  let word = px % ${words}u;
  let x = px / ${words}u;
  let i = ((py * (params.tensorWidth * 2u) + x) * 2u) * ${words}u + word;
  let upper = max(unpack4xU8(src[i]), unpack4xU8(src[i + ${words}u]));
  let lower = max(unpack4xU8(src[i + (params.tensorWidth * ${2 * words}u)]), unpack4xU8(src[i + (params.tensorWidth * ${2 * words}u + ${words}u)]));
  dst[py * (params.tensorWidth * ${words}u) + px] = pack4xU8(max(upper, lower));
`, '', { words: { tensorWidth: width } });
}

export function skipJob(up: string, skip: string, dest: string, width: number, height: number, channels: number) {
  const words = channels / 4;
  return shader(dest, [read('up', up), read('skip', skip), write('dst', dest)], width * words, height, 4, 4, /* wgsl */ `
  let word = px % ${words}u;
  let x = px / ${words}u;
  let i = py * (params.tensorWidth * ${words}u) + px;
  let j = ((py / 2u) * (params.tensorWidth / 2u) + x / 2u) * ${words}u + word;
  dst[i] = pack4xU8(min(unpack4xU8(up[j]) + unpack4xU8(skip[i]), vec4u(255u)));
`, '', { words: { tensorWidth: width } });
}
