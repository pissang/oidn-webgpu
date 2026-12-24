import { subgroupMatrixDialect } from '../kernels/subgroupMatrix.js';
import type { ViewportConv } from './model.js';
import {
  winogradCoefficients as coefficients, winogradEdge as edge, winogradTile as tiles, type ViewportMatrix
} from './matrixWeights.js';
import { convolutionUniform, matrixConstants, quantizeWGSL, type ConvOptions, type ConvShape } from './network.js';
import { read, write, shader, type ShaderJob } from './shader.js';

// Process a stripe of 2x2 output tiles at a time. Reuse its transformed
// activations across all output panels without allocating a full image.
const stripeRows = 8;
const patchThreads = 64;
const range = (count: number) => Array.from({ length: count }, (_, i) => i);

function transform(x: string[]) {
  return [`${x[0]} - ${x[2]}`, `${x[1]} + ${x[2]}`, `${x[2]} - ${x[1]}`, `${x[1]} - ${x[3]}`];
}

function inverse(x: string[]) {
  return [`${x[0]} + ${x[1]} + ${x[2]}`, `${x[1]} - ${x[2]} - ${x[3]}`];
}

function patchSource(input: number, component: string, shaderF16: boolean) {
  // Each transformed value is an integer in [-512, 512], even when
  // the matrix API only accepts f32 operands.
  const vector = shaderF16 ? 'vec4h' : 'vec4f';
  const helpers = /* wgsl */ `
fn sampleValue(p: vec2i, k: u32) -> ${vector} {
  let size = vec2i(i32(params.tensorWidth), i32(params.tensorHeight));
  let q = vec2u(clamp(p, vec2i(0), size - vec2i(1)));
  let sample = src[(q.y * params.tensorWidth + q.x) * ${input / 4}u + k];
  let word = select(0u, sample, all(vec2i(q) == p));
  return ${vector}(unpack4xI8(word ^ 0x80808080u));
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
      const offset = (y * 4 + x) * stripeRows * input / 4;
      return `patches[base + params.tileWidth * ${offset}u] = vec4<${component}>(${v});`;
    }).join('\n  ');
  });
  // Eight words per tile across four adjacent tiles. The destination
  // groups the eight input channels of each left matrix contiguously.
  const body = /* wgsl */ `
  let item = px * ${patchThreads}u + lane;
  let k = item % 8u + (item / 32u) % ${input / 32}u * 8u;
  let tx = item / ${input}u * 4u + item / 8u % 4u;
  let pos = vec2i(i32(tx * 2u), i32(py * 2u)) - vec2i(1);
  let tile = id.y * params.tileWidth + tx;
  let base = tile / ${tiles}u * ${tiles * input / 4}u + k / 2u * ${tiles * 2}u + tile % ${tiles}u * 2u + k % 2u;
  ${range(coefficients).map(i => `var h${i >> 2}_${i % 4}: ${vector};`).join('\n  ')}
  ${horizontal.join('\n  ')}
  ${vertical.join('\n  ')}
`;
  return { body, helpers };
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
    const aBase = `(${plane} * ${stripeRows}u * params.tileWidth + start) * ${input}u + k * ${tiles}u`;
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
      const row = range(4).map(x => `i32(sums[index + ${(y * 4 + x) * panelSize}u])`);
      return inverse(row).map((v, x) => `h${first / 4 + y}_${x}[j] = ${v};`).join('\n      ');
    });
    // Each batch contains complete rows of coefficients. Keep their
    // horizontal inverse in registers before reusing the shared array.
    return /* wgsl */ `
  ${index ? 'workgroupBarrier();' : ''}
  ${stores.join('\n  ')}
  workgroupBarrier();
  if (lane < ${panelSize / 4}u) {
    for (var j = 0u; j < 4u; j++) {
      let index = lane * 4u + j;
      ${horizontal.join('\n      ')}
    }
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

function inverseSource(output: number, outputs: number) {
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
  if (lane < ${tiles * outputs / 4}u) {
    let p = lane / ${outputs / 4}u;
    let x = ((start % params.tileWidth) + p) * 2u;
    let y = py * 2u;
    let word = firstChannel / 4u + lane % ${outputs / 4}u;
    ${stores.join('')}
  }`;
}

export function winogradJobs(
  conv: ViewportConv, input: string, shape: ConvShape, options: ConvOptions,
  config: ViewportMatrix, shaderF16: boolean, allocate: (name: string, bytes: number) => void
) {
  const { subgroups, outputs, batch } = config.winograd;
  const panelSize = tiles * outputs;
  const component = config.componentType;
  const half = component === 'f16' ? 'enable f16;\n' : '';
  const work = conv.name + '/patches';
  const tileWidth = Math.ceil(shape.width / (2 * tiles)) * tiles;
  const tileRows = Math.ceil(shape.height / 2);
  const elements = tileWidth * stripeRows * conv.input * coefficients;
  allocate(work, elements * (component === 'f16' ? 2 : 4));
  const patchHalf = shaderF16 || component === 'f16';
  const patch = patchSource(conv.input, component, patchHalf);
  const patchBindings = [read('src', input), { ...write('patches', work), type: `array<vec4<${component}>>` }];
  const bindings = [
    { ...read('patches', work), type: `array<${component}>` },
    { ...read('expanded', conv.name + '/matrix'), type: `array<${component}, ${coefficients * conv.input * conv.output}>` },
    matrixConstants(conv, options), write('dst', conv.name + '/out')
  ];
  const body = /* wgsl */ `
  let start = id.y * params.tileWidth + (px / ${conv.output / outputs}u) * ${tiles}u;
  let firstChannel = (px % ${conv.output / outputs}u) * ${outputs}u;
  ${matrixProducts(conv.input, config)}
  ${inverseSource(conv.output, outputs)}
`;
  const helpers = `var<workgroup> sums: array<f32, ${batch * panelSize}>;\n` + quantizeWGSL(conv, options, 'matrix');
  const extensions = half + subgroupMatrixDialect(config).extensions;
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < tileRows; start += stripeRows) {
    const count = Math.min(stripeRows, tileRows - start);
    const dispatch = convolutionUniform(shape, options, start);
    dispatch.words!.tileWidth = tileWidth;
    dispatch.groupPerItem = true;
    jobs.push(shader(conv.name + '/patch', patchBindings, tileWidth * conv.input / 4 / patchThreads, count,
      2, patchThreads * 64, patch.body, patch.helpers, { ...dispatch, threads: patchThreads, extensions: patchHalf ? 'enable f16;' : '' }));
    jobs.push(shader(conv.name, bindings, tileWidth / tiles * conv.output / outputs, count,
      2, panelSize * conv.input * coefficients, body, helpers,
      { ...dispatch, subgroup: true, threads: subgroups * config.subgroupSize, extensions }));
  }
  return jobs;
}
