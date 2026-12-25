import { subgroupMatrixDialect } from '../kernels/subgroupMatrix.js';
import type { ViewportConv } from './model.js';
import {
  directOutputs, winogradCoefficients as coefficients, winogradEdge as edge, winogradTile as tiles, type ViewportMatrix
} from './matrixWeights.js';
import { convolutionUniform, panelConstants, quantizeWGSL, type ConvOptions, type ConvShape } from './network.js';
import { dispatchSpan, read, write, shader, type ShaderJob } from './shader.js';
import {
  patchWords, spatialThreads, spatialTiles, spatialWords, tiledPanel, tiledTransform, transformDepth
} from './tiled.js';

// Each matrix stripe stores 16 half or 8 float rows per column, channel and coefficient.
const matrixStripeBytes = 32;
const tiledStripeRows = 24;
const patchThreads = 64;
const range = (count: number) => Array.from({ length: count }, (_, i) => i);

function transform(x: string[]) {
  return [`${x[0]} - ${x[2]}`, `${x[1]} + ${x[2]}`, `${x[2]} - ${x[1]}`, `${x[1]} - ${x[3]}`];
}

function inverse(x: string[]) {
  return [`${x[0]} + ${x[1]} + ${x[2]}`, `${x[1]} - ${x[2]} - ${x[3]}`];
}

// Pack half pairs explicitly because Naga cannot bitcast vec4h to vec2i.
const patchPacking = /* wgsl */ `
fn packPatch(v: vec4h) -> vec2i {
  return bitcast<vec2i>(vec2u(pack2x16float(vec2f(v.xy)), pack2x16float(vec2f(v.zw))));
}
fn unpackPatch(v: vec2i) -> vec4f {
  let bits = bitcast<vec2u>(v);
  return vec4f(unpack2x16float(bits.x), unpack2x16float(bits.y));
}
`;

function patchSource(input: number, component: string, shaderF16: boolean, skip: boolean, depth: number) {
  // Each transformed value is an integer in [-512, 512], even when
  // the matrix API only accepts f32 operands.
  const vector = shaderF16 ? 'vec4h' : 'vec4f';
  // The skip add saturates before centering. The largest possible sum
  // is 510, so half arithmetic preserves every code including padding.
  const sample = skip ? /* wgsl */ `
  let a = skip[(q.y * params.tensorWidth + q.x) * ${input / 4}u + k];
  let b = src[(q.y / 2u * (params.tensorWidth / 2u) + q.x / 2u) * ${input / 4}u + k];
  let value = min(${vector}(unpack4xU8(a)) + ${vector}(unpack4xU8(b)), ${vector}(255));
  return select(${vector}(0), value, all(vec2i(q) == p)) - ${vector}(128);` : /* wgsl */ `
  let sample = src[(q.y * params.tensorWidth + q.x) * ${input / 4}u + k];
  let word = select(0u, sample, all(vec2i(q) == p));
  return ${vector}(unpack4xI8(word ^ 0x80808080u));`;
  const helpers = /* wgsl */ `
${depth ? patchPacking : ''}
fn sampleValue(p: vec2i, k: u32) -> ${vector} {
  let size = vec2i(i32(params.tensorWidth), i32(params.tensorHeight));
  let q = vec2u(clamp(p, vec2i(0), size - vec2i(1)));${sample}
}
`;
  const horizontal = range(4).map(y => {
    const loads = range(4).map(x => `let l${x} = sampleValue(pos + vec2i(${x}, ${y}), k);`);
    const values = transform(range(4).map(x => 'l' + x)).map((v, x) => `h${y}_${x} = ${v};`);
    return `{ ${[...loads, ...values].join('\n    ')} }`;
  });
  const vertical = range(4).map(x => {
    const column = range(4).map(y => `h${y}_${x}`);
    return transform(column).map((v, y) => {
      if (depth) return `sums[${(y * 4 + x) * spatialTiles * depth}u + lane] = packPatch(${v});`;
      const offset = (y * 4 + x) * input / 4;
      return `patches[base + params.tileWidth * params.height * ${offset}u] = vec4<${component}>(${v});`;
    }).join('\n  ');
  });
  // A local transform covers one input block per lane. The separate pass
  // groups eight input channels of each left matrix contiguously.
  const coordinates = depth ? /* wgsl */ `
  let k = offset + lane % ${depth}u;
  let tx = start % params.tileWidth + lane / ${depth}u;` : /* wgsl */ `
  let item = px * ${patchThreads}u + lane;
  let k = item % 8u + (item / 32u) % ${input / 32}u * 8u;
  let tx = item / ${input}u * 4u + item / 8u % 4u;
  let tile = id.y * params.tileWidth + tx;
  let base = tile / ${tiles}u * ${tiles * input / 4}u + k / ${patchWords}u * ${tiles * patchWords}u
    + tile % ${tiles}u * ${patchWords}u + k % ${patchWords}u;`;
  const transformTile = /* wgsl */ `
  ${coordinates}
  let pos = vec2i(i32(tx * 2u), i32(py * 2u)) - vec2i(1);
  ${range(coefficients).map(i => `var h${i >> 2}_${i % 4}: ${vector};`).join('\n  ')}
  ${horizontal.join('\n  ')}
  ${vertical.join('\n  ')}
`;
  const body = depth ? `if (lane < ${depth * spatialTiles}u) { ${transformTile} }` : transformTile;
  return { body, helpers, depth };
}

function matrixProducts(input: number, config: ViewportMatrix) {
  const { left, right, load, store, multiplyAdd, declare } = subgroupMatrixDialect(config);
  const { subgroups, outputs, batch } = config.winograd;
  const panelSize = tiles * outputs;
  const m = tiles / edge;
  const n = outputs / edge;
  const planes = coefficients / subgroups;
  const sums = range(planes * m * n);
  const accumulators = sums.map(i => declare('c' + i)).join('\n  ');
  // Subgroups divide the 16 transform coefficients evenly.
  const products = range(planes).map(i => {
    const plane = `(subgroup + ${i * subgroups}u)`;
    const aBase = `(${plane} * params.height * params.tileWidth + start) * ${input}u + k * ${tiles}u`;
    const bBase = `(${plane} * ${outputs}u + firstChannel * ${coefficients}u) * ${input}u + k * ${outputs}u`;
    const a = range(m).map(j =>
      `let a${j} = ${load(left, 'patches', `${aBase} + ${j * edge * edge}u`, `${edge}u`)};`);
    const b = range(n).map(j =>
      `let b${j} = ${load(right, 'expanded', `${bBase} + ${j * edge * edge}u`, `${edge}u`)};`);
    const ops = range(m * n).map(j => {
      const c = 'c' + (i * m * n + j);
      return `${c} = ${multiplyAdd}(a${Math.floor(j / n)}, b${j % n}, ${c});`;
    });
    return `{ ${[...a, ...b, ...ops].join('\n      ')} }`;
  }).join('\n    ');
  const batches = range(coefficients / batch).map(index => {
    const first = index * batch;
    const stores = range(batch / subgroups * m * n).map(i => {
      const plane = Math.floor(i / (m * n)) * subgroups;
      const offset = plane * panelSize + Math.floor(i / n) % m * edge * outputs + (i % n) * edge;
      const sum = first / subgroups * m * n + i;
      return store('sums', `subgroup * ${panelSize}u + ${offset}u`, `c${sum}`, `${outputs}u`);
    });
    const horizontal = range(batch / 4).map(y => {
      const row = range(4).map(x => {
        const offset = (y * 4 + x) * panelSize;
        const values = range(4).map(j => `sums[lane * 4u + ${offset + j}u]`);
        return `vec4i(vec4f(${values.join(', ')}))`;
      });
      return inverse(row).map((v, x) => `h${first / 4 + y}_${x} = ${v};`).join('\n    ');
    });
    // Each batch contains complete rows of coefficients. Keep their
    // horizontal inverse in registers before reusing the shared array.
    return /* wgsl */ `
  ${index ? 'workgroupBarrier();' : ''}
  ${stores.join('\n  ')}
  workgroupBarrier();
  if (lane < ${panelSize / 4}u) {
    ${horizontal.join('\n    ')}
  }`;
  });
  return /* wgsl */ `
  ${accumulators}
  for (var k = 0u; k < ${input}u; k += ${edge}u) {
    ${products}
  }
  ${range(8).map(i => `var h${i >> 1}_${i % 2}: vec4i;`).join('\n  ')}
  ${batches.join('\n  ')}`;
}

function horizontalInverse(compact: boolean) {
  const horizontal = range(4).map(y => {
    const row = range(4).map(x => {
      const index = (y * 4 + x) * spatialWords / coefficients;
      return compact ? `vec4i(sums[lane * 2u + ${index * 2}u], sums[lane * 2u + ${index * 2 + 1}u])`
        : `sums[lane + ${index}u]`;
    });
    return inverse(row).map((v, x) => `let h${y}_${x} = ${v};`).join('\n    ');
  });
  return horizontal.join('\n    ');
}

function inverseSource(output: number, outputs: number, tiled: boolean, compact: boolean) {
  // Convert the partial sums to i32 before the inverse. The intermediate
  // sums of up to nine coefficients can exceed the exact range of f32.
  const stores = range(2).map(x => {
    const column = range(4).map(y => `h${y}_${x}`);
    return inverse(column).map((v, y) => /* wgsl */ `
    if (x + ${x}u < params.tensorWidth && y + ${y}u < params.tensorHeight) {
      let index = ((y + ${y}u) * params.tensorWidth + x + ${x}u) * ${output / 4}u + word;
      dst[index] = quantize4((${v}) >> vec4u(2u), word, index);
    }`).join('');
  });
  return /* wgsl */ `
  if (lane < ${(tiled ? spatialTiles : tiles) * outputs / 4}u) {${tiled ? `\n    ${horizontalInverse(compact)}` : ''}
    let p = lane / ${outputs / 4}u;
    let x = ((start % params.tileWidth) + p) * 2u;
    let y = py * 2u;
    let word = firstChannel / 4u + lane % ${outputs / 4}u;
    ${stores.join('')}
  }`;
}

interface TransformOptions extends ConvOptions {
  matrix?: ViewportMatrix;
  shaderF16: boolean;
  integer: boolean;
  skip?: string;
  compact: boolean;
  patchLimit: number;
}

function planStripes(conv: ViewportConv, shape: ConvShape, options: TransformOptions) {
  const alignment = options.compact ? spatialTiles : tiles;
  const tileWidth = Math.ceil(shape.width / (2 * alignment)) * alignment;
  const tileRows = Math.ceil(shape.height / 2);
  if (options.compact) {
    const rows = dispatchSpan(tileRows, tileWidth * conv.input * conv.output * coefficients);
    return { tileWidth, tileRows, rows, bytes: 0 };
  }
  // Reuse a stripe across output panels, shortening it for wide frames.
  const componentBytes = options.matrix?.componentType === 'f32' ? 4 : 2;
  const rowBytes = tileWidth * conv.input * coefficients * componentBytes;
  const target = options.matrix ? matrixStripeBytes / componentBytes : tiledStripeRows;
  const rows = Math.min(tileRows, target, Math.max(1, Math.floor(options.patchLimit / rowBytes)));
  return { tileWidth, tileRows, rows, bytes: rows * rowBytes };
}

// Without an allocator, emit only the first stripe for pipeline preparation.
export function winogradJobs(
  conv: ViewportConv, input: string, shape: ConvShape, options: TransformOptions,
  allocate?: (name: string, bytes: number) => void
) {
  const { matrix: config, shaderF16, integer, skip, compact } = options;
  const outputs = config ? config.winograd.outputs : directOutputs;
  const positions = config ? tiles : spatialTiles;
  const panelSize = positions * outputs;
  const component = config ? config.componentType : 'f16';
  const half = component === 'f16' ? 'enable f16;\n' : '';
  const work = conv.name + '/patches';
  const { tileWidth, tileRows, rows, bytes } = planStripes(conv, shape, options);
  if (bytes && allocate) allocate(work, bytes);
  const patchHalf = shaderF16 || component === 'f16';
  const patch = patchSource(conv.input, component, patchHalf, skip !== undefined,
    compact ? transformDepth(conv.input) : 0);
  const sources = [read('src', input)];
  if (skip) sources.push(read('skip', skip));
  const patchBindings = [...sources, { ...write('patches', work), type: `array<vec4<${component}>>` }];
  const size = coefficients * conv.input * conv.output;
  const patches = { ...read('patches', work), type: config ? `array<${component}>` : `array<array<vec4h, ${patchWords}>>` };
  const bindings = [
    ...(compact ? sources : [patches]),
    config ? { ...read('expanded', conv.name + '/matrix'), type: `array<${component}, ${size}>` } : tiledPanel(conv, size),
    panelConstants(conv, options), write('dst', conv.name + '/out')
  ];
  const body = /* wgsl */ `
  let start = id.y * params.tileWidth + (px / ${conv.output / outputs}u) * ${positions}u;
  let firstChannel = (px % ${conv.output / outputs}u) * ${outputs}u;
  ${config ? matrixProducts(conv.input, config) : tiledTransform(conv, integer, compact ? patch : undefined)}
  ${inverseSource(conv.output, outputs, !config, compact)}
`;
  const sums = config ? `array<f32, ${config.winograd.batch * panelSize}>`
    : compact ? `array<vec2i, ${spatialWords * 2}>` : `array<vec4i, ${spatialWords}>`;
  const helpers = `var<workgroup> sums: ${sums};\n` + quantizeWGSL(conv, options, 'panel') + (compact ? patch.helpers : '');
  const extensions = half + (config ? subgroupMatrixDialect(config).extensions : '');
  const threads = config ? config.winograd.subgroups * config.subgroupSize : spatialThreads;
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < tileRows; start += rows) {
    const count = Math.min(rows, tileRows - start);
    const dispatch = convolutionUniform(shape, options, start);
    dispatch.words!.tileWidth = tileWidth;
    dispatch.groupPerItem = true;
    if (!compact) jobs.push(shader(conv.name + '/patch', patchBindings, tileWidth * conv.input / 4 / patchThreads, count,
      2, patchThreads * 64, patch.body, patch.helpers, { ...dispatch, threads: patchThreads, extensions: patchHalf ? 'enable f16;' : '' }));
    jobs.push(shader(conv.name, bindings, tileWidth / positions * conv.output / outputs, count,
      2, panelSize * conv.input * coefficients, body, helpers,
      { ...dispatch, subgroup: !!config, threads, extensions }));
    if (!allocate) break;
  }
  return jobs;
}
