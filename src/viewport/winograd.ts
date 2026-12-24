import { subgroupMatrixDialect } from '../kernels/subgroupMatrix.js';
import type { NativeSubgroupMatrixConfig } from '../nativeUNetCore.js';
import type { ViewportConv } from './model.js';
import {
  winogradCoefficients as coefficients, winogradEdge as edge, winogradOutputs as outputs,
  winogradSubgroups as subgroups, winogradTile as tiles
} from './matrixWeights.js';
import { convolutionUniform, quantizeWGSL, type ConvOptions, type ConvShape } from './network.js';
import { read, write, shader, type ShaderJob } from './shader.js';

// Process a stripe of 2x2 output tiles at a time. Reuse its transformed
// activations across all output panels without allocating a full image.
const stripeRows = 8;
const patchThreads = 64;
const panelSize = tiles * outputs;
const range = (count: number) => Array.from({ length: count }, (_, i) => i);

function transform(x: string[]) {
  return [`${x[0]} - ${x[2]}`, `${x[1]} + ${x[2]}`, `${x[2]} - ${x[1]}`, `${x[1]} - ${x[3]}`];
}

function inverse(x: string[]) {
  return [`${x[0]} + ${x[1]} + ${x[2]}`, `${x[1]} - ${x[2]} - ${x[3]}`];
}

function patchSource(input: number, component: string) {
  const helpers = /* wgsl */ `
fn sampleValue(p: vec2i, k: u32) -> vec4f {
  var word = 0u;
  if (all(p >= vec2i(0)) && p.x < i32(params.tensorWidth) && p.y < i32(params.tensorHeight)) {
    word = src[(u32(p.y) * params.tensorWidth + u32(p.x)) * ${input / 4}u + k];
  }
  return vec4f(unpack4xI8(word ^ 0x80808080u));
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
  // Four words per tile across eight adjacent tiles. The destination
  // groups the eight input channels of each left matrix contiguously.
  const body = /* wgsl */ `
  let item = px * ${patchThreads}u + lane;
  let k = item % 4u + (item / 32u) % ${input / 16}u * 4u;
  let tx = item / ${input * 2}u * 8u + item / 4u % 8u;
  let pos = vec2i(i32(tx * 2u), i32(py * 2u)) - vec2i(1);
  let tile = id.y * params.tileWidth + tx;
  let base = tile / ${tiles}u * ${tiles * input / 4}u + k / 2u * ${tiles * 2}u + tile % ${tiles}u * 2u + k % 2u;
  ${range(coefficients).map(i => `var h${i >> 2}_${i % 4}: vec4f;`).join('\n  ')}
  ${horizontal.join('\n  ')}
  ${vertical.join('\n  ')}
`;
  return { body, helpers };
}

function matrixProducts(input: number, config: NativeSubgroupMatrixConfig) {
  const { left, right, load, store, multiplyAdd, declare } = subgroupMatrixDialect(config);
  const m = tiles / edge;
  const n = outputs / edge;
  const planes = coefficients / subgroups;
  const sums = range(planes * m * n);
  const accumulators = sums.map(i => declare('c' + i)).join('\n  ');
  // Each subgroup owns one coefficient in each row of the 4x4 transform.
  const products = range(planes).map(i => {
    const plane = `(subgroup + ${i * subgroups}u)`;
    const aBase = `(${plane} * ${stripeRows}u * params.tileWidth + start) * ${input}u + k * ${tiles}u`;
    const bBase = `(${plane} * ${outputs}u + firstChannel * ${coefficients}u) * ${input}u + k * ${outputs}u`;
    const a = range(m).map(j =>
      `let a${j} = ${load(left, 'patches', `${aBase} + ${j * edge * edge}u`, `${edge}u`)};`);
    const b = range(n).map(j =>
      `let b${j} = ${load(right, 'expanded', `${bBase} + ${j * edge}u`, `${outputs}u`)};`);
    const ops = range(m * n).map(j => {
      const c = 'c' + (i * m * n + j);
      return `${c} = ${multiplyAdd}(a${Math.floor(j / n)}, b${j % n}, ${c});`;
    });
    return `{ ${[...a, ...b, ...ops].join('\n      ')} }`;
  }).join('\n    ');
  const stores = sums.map(i => {
    const plane = Math.floor(i / (m * n)) * subgroups;
    const offset = plane * panelSize + Math.floor(i / n) % m * edge * outputs + (i % n) * edge;
    return store('sums', `subgroup * ${panelSize}u + ${offset}u`, `c${i}`, `${outputs}u`);
  }).join('\n  ');
  return /* wgsl */ `
  ${accumulators}
  for (var k = 0u; k < ${input}u; k += ${edge}u) {
    ${products}
  }
  ${stores}
  workgroupBarrier();`;
}

function inverseSource(output: number) {
  // At most nine exact partial sums contribute to each result. Converting
  // before the inverse keeps their sum exact even if it exceeds 2^24.
  const horizontal = range(4).map(y => {
    const row = range(4).map(x => `i32(sums[index + ${(y * 4 + x) * panelSize}u])`);
    return inverse(row).map((v, x) => `let h${y}_${x} = ${v};`).join('\n      ');
  });
  const vertical = range(2).map(x => {
    const column = range(4).map(y => `h${y}_${x}`);
    return inverse(column).map((v, y) =>
      `codes${2 * y + x}[j] = quantize((${v}) / 4, c + j, x, y, params.tensorWidth);`).join('\n      ');
  });
  const stores = range(4).map(i => {
    const x = `x + ${i % 2}u`;
    const y = `y + ${i >> 1}u`;
    return `if (${x} < params.tensorWidth && ${y} < params.tensorHeight) {
      dst[((${y}) * params.tensorWidth + ${x}) * ${output / 4}u + c / 4u] = pack4xU8(codes${i});
    }`;
  });
  return /* wgsl */ `
  if (lane < ${panelSize / 4}u) {
    let p = lane / ${outputs / 4}u;
    let x = ((start % params.tileWidth) + p) * 2u;
    let y = py * 2u;
    let c = firstChannel + lane % ${outputs / 4}u * 4u;
    var codes0: vec4u; var codes1: vec4u; var codes2: vec4u; var codes3: vec4u;
    for (var j = 0u; j < 4u; j++) {
      let index = lane * 4u + j;
      ${horizontal.join('\n      ')}
      ${vertical.join('\n      ')}
    }
    ${stores.join('\n    ')}
  }`;
}

export function winogradJobs(
  conv: ViewportConv, input: string, shape: ConvShape, options: ConvOptions,
  config: NativeSubgroupMatrixConfig, allocate: (name: string, bytes: number) => void
) {
  const component = config.componentType;
  const half = component === 'f16' ? 'enable f16;\n' : '';
  const work = conv.name + '/patches';
  const tileWidth = Math.ceil(shape.width / (2 * tiles)) * tiles;
  const tileRows = Math.ceil(shape.height / 2);
  const elements = tileWidth * stripeRows * conv.input * coefficients;
  allocate(work, elements * (component === 'f16' ? 2 : 4));
  const patch = patchSource(conv.input, component);
  const patchBindings = [read('src', input), { ...write('patches', work), type: `array<vec4<${component}>>` }];
  const bindings = [
    { ...read('patches', work), type: `array<${component}>` },
    { ...read('expanded', conv.name + '/matrix'), type: `array<${component}, ${coefficients * conv.input * conv.output}>` },
    read('weights', conv.name), write('dst', conv.name + '/out')
  ];
  const body = /* wgsl */ `
  let start = id.y * params.tileWidth + (px / ${conv.output / outputs}u) * ${tiles}u;
  let firstChannel = (px % ${conv.output / outputs}u) * ${outputs}u;
  ${matrixProducts(conv.input, config)}
  ${inverseSource(conv.output)}
`;
  const helpers = `var<workgroup> sums: array<f32, ${coefficients * panelSize}>;\n` + quantizeWGSL(conv, options, 'matrix');
  const extensions = half + subgroupMatrixDialect(config).extensions;
  const jobs: ShaderJob[] = [];
  for (let start = 0; start < tileRows; start += stripeRows) {
    const count = Math.min(stripeRows, tileRows - start);
    const dispatch = convolutionUniform(shape, options, start);
    dispatch.words!.tileWidth = tileWidth;
    dispatch.groupPerItem = true;
    jobs.push(shader(conv.name + '/patch', patchBindings, tileWidth * conv.input / 4 / patchThreads, count,
      2, patchThreads * 64, patch.body, patch.helpers, { ...dispatch, threads: patchThreads, extensions: half }));
    jobs.push(shader(conv.name, bindings, tileWidth / tiles * conv.output / outputs, count,
      2, panelSize * conv.input * coefficients, body, helpers,
      { ...dispatch, subgroup: true, threads: subgroups * config.subgroupSize, extensions }));
  }
  return jobs;
}
