import type { ExecutableModelNode } from './graphOptimizer.js';
import type { NativePipelineSpec } from './nativeUNetCore.js';

type RowAddress = 'image' | 'window' | 'ring';

/** WebGPU requires consistent usage for all slices of the arena in a pass. */
export function arenaKernel(spec: NativePipelineSpec): NativePipelineSpec {
  const code = spec.code.replace(
    /var<storage, read> (inputData|input0|input1|upInput|skipInput):/g, 'var<storage, read_write> $1:'
  );
  if (code === spec.code) throw new Error(`Missing layered activation binding in ${spec.key}`);
  return { ...spec, key: `arena/${spec.key}`, code };
}

export interface RowKernel {
  spec: NativePipelineSpec;
  kind: 'gemm' | 'subpixel' | 'quad' | 'quad-pool' | 'quad-decoder' | 'pool' | 'rgb';
  width: number;
  height: number;
}

function edit(code: string, search: RegExp, replace: string, count = 1) {
  let matches = 0;
  const result = code.replace(search, (...args: unknown[]) => {
    matches++;
    return replace.replace(/\$([1-9])/g, (_, group: string) => String(args[Number(group)]));
  });
  if (matches !== count) throw new Error(`Unexpected layered shader geometry (${search}, ${matches})`);
  return result;
}

function rowAddress(row: string, mode: RowAddress, origin: string, ring: string) {
  switch (mode) {
    case 'image': return row;
    case 'window': return `(${row} - params.${origin})`;
    case 'ring': return `(${row} % params.${ring})`;
  }
}

/** Specializes the address expressions of the selected whole-image shader.
 * Its workgroup loads, weights, and accumulation expressions stay identical.
 */
export function createRowKernel(
  node: ExecutableModelNode,
  spec: NativePipelineSpec,
  addresses: readonly RowAddress[],
  result: RowAddress
): RowKernel {
  const input = (row: string, index = 0) =>
    rowAddress(row, addresses[index], `inputOrigin${index}`, `inputRing${index}`);
  const output = (row: string) => rowAddress(row, result, 'outputOrigin', 'outputRing');
  let code = edit(spec.code, /struct Params \{/, `struct Params {
  firstRow: u32, endRow: u32, inputOrigin0: u32, inputOrigin1: u32,
  outputOrigin: u32, inputRing0: u32, inputRing1: u32, outputRing: u32,`);
  let kind: RowKernel['kind'];
  let width = 8;
  let height = 8;

  if (spec.quad) {
    const pool = node.op === 'fusedConvReluMaxPool2d';
    const decoder = node.op === 'fusedUpsampleConcatConv2d';
    kind = pool ? 'quad-pool' : decoder ? 'quad-decoder' : 'quad';
    const tile = /let tile = groupId.xy \* vec2u\((\d+)u, (\d+)u\);/;
    const geometry = tile.exec(code)!;
    width = Number(geometry[1]);
    height = Number(geometry[2]);
    const first = pool ? 'params.firstRow * 2u' : '(params.firstRow & ~1u)';
    code = edit(code, tile, `let tile = groupId.xy * vec2u($1u, $2u) + vec2u(0u, ${first});`);
    if (decoder) {
      for (const [index, source] of ['up', 'skip'].entries()) {
        code = edit(code, new RegExp(`\\(u32\\(xy.y\\) \\* params.${source}Width`),
          `(${input('u32(xy.y)', index)} * params.${source}Width`);
      }
      code = edit(code, /(p\d).y < params.outputHeight/g,
        '$1.y >= params.firstRow && $1.y < params.endRow', 4);
      code = edit(code, /(p\d).y \* params.outputWidth/g, `${output('$1.y')} * params.outputWidth`, 4);
    } else {
      code = edit(code, /u32\(xy.y\) \* params.inputWidth/, `${input('u32(xy.y)')} * params.inputWidth`);
      code = edit(code, /(position\d?).y < params.outputHeight/g,
        '$1.y >= params.firstRow && $1.y < params.endRow', pool ? 1 : 4);
      code = edit(code, /(position\d?).y \* params.outputWidth/g,
        `${output('$1.y')} * params.outputWidth`, pool ? 1 : 4);
    }
  } else if (spec.key.startsWith('decoder-implicit-gemm-subpixel/')) {
    kind = 'subpixel';
    const spatial = /workgroupId.x \* (\d+)u \+/g;
    width = Number(spatial.exec(code)![1]);
    height = 1;
    code = edit(code, spatial, 'workgroupId.x * $1u + (params.firstRow / 2u) * phaseWidth +', 2);
    code = edit(code, /y \* 2u \+ phaseY < params.outputHeight/, 'y * 2u + phaseY < params.endRow');
    code = edit(code, /y < params.outputHeight\)/, 'y >= params.firstRow && y < params.endRow)');
    for (const index of [0, 1]) {
      if (addresses[index] === 'image') continue;
      code = edit(code, new RegExp(`u32\\(base${index}\\[load\\] \\+ offset\\)`),
        `inputPixel${index}(u32(base${index}[load] + offset))`);
      code += `
fn inputPixel${index}(globalPixel: u32) -> u32 {
  let w = params.source${index}Width;
  return ${input('globalPixel / w', index)} * w + globalPixel % w;
}
`;
    }
    code = edit(code, /\(y \* params.outputWidth \+ x\)/, `(${output('y')} * params.outputWidth + x)`);
  } else if (spec.key.startsWith('conv-implicit-gemm/')) {
    kind = 'gemm';
    const spatial = /workgroupId.x \* (\d+)u \+/g;
    width = Number(spatial.exec(code)![1]);
    height = 1;
    code = edit(code, spatial, 'workgroupId.x * $1u + params.firstRow * params.outputWidth +', 2);
    code = edit(code, /let spatialCount = params.outputWidth \* params.outputHeight;/,
      'let spatialCount = params.outputWidth * params.endRow;');
    code = edit(code, /u32\(inputY\) \* params.inputWidth/, `${input('u32(inputY)')} * params.inputWidth`);
    if (result !== 'image') code = edit(code, /let outputIndex = spatialIndex \*/,
      `let outputIndex = (${output('spatialIndex / params.outputWidth')} * params.outputWidth + spatialIndex % params.outputWidth) *`);
  } else if (node.op === 'maxPool2d') {
    kind = 'pool';
    code = edit(code, /gid.y/g, '(gid.y + params.firstRow)', 3);
    code = edit(code, /\(gid.y \+ params.firstRow\) >= params.outputHeight/,
      '(gid.y + params.firstRow) >= params.endRow');
    code = edit(code, /inputY \* params.inputWidth/, `${input('inputY')} * params.inputWidth`);
    code = edit(code, /\(gid.y \+ params.firstRow\) \* params.outputWidth/,
      `${output('(gid.y + params.firstRow)')} * params.outputWidth`);
  } else if (spec.key.startsWith('conv-final-rgb/')) {
    kind = 'rgb';
    code = edit(code, /gid.y/g, '(gid.y + params.firstRow)', 3);
    code = edit(code, /\(gid.y \+ params.firstRow\) < params.outputHeight/,
      '(gid.y + params.firstRow) < params.endRow');
    code = edit(code, /workgroupId.y \* 8u \+ tileY/, 'workgroupId.y * 8u + tileY + params.firstRow');
    code = edit(code, /u32\(inputY\) \* params.inputWidth/, `${input('u32(inputY)')} * params.inputWidth`);
    code = edit(code, /\(gid.y \+ params.firstRow\) \* params.outputWidth/,
      `${output('(gid.y + params.firstRow)')} * params.outputWidth`);
  } else {
    throw new Error(`Unsupported layered kernel ${spec.key}`);
  }

  return {
    kind, width, height,
    spec: { ...spec, key: `rows/${addresses.join('+')}/${result}/${spec.key}`, code }
  };
}
