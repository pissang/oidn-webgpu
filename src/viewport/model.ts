import type { DataType, HostTensor } from '../tza.js';

export type ViewportModelKind = 'spatial' | 'temporal';

export const viewportAlignment = 32;
export const viewportMinWidth = 64;
export const viewportLevels = 5;

export interface ViewportConv {
  name: string;
  input: number;
  output: number;
  kernel: number;
  dtype: 'Float16' | 'Int8';
}

interface ViewportBlock {
  name: string;
  spatial: ViewportConv;
  expand?: ViewportConv;
  project?: ViewportConv;
  pool: boolean;
  skip?: { up: string; skip: string };
  head?: { conv: ViewportConv; level: number; channels: number };
}

export interface ViewportModelSpec {
  kind: ViewportModelKind;
  kernel: number;
  inputChannels: number;
  embed: readonly [ViewportConv, ViewportConv];
  blocks: readonly ViewportBlock[];
}

export interface ViewportModel {
  spec: ViewportModelSpec;
  tensors: ReadonlyMap<string, HostTensor>;
  accumScale: number;
  disocclusionThreshold: number;
}

function modelSpec(kind: ViewportModelKind): ViewportModelSpec {
  const temporal = kind === 'temporal';
  const kernel = temporal ? 3 : 5;
  const inputChannels = temporal ? 26 : 9;
  const embed: ViewportModelSpec['embed'] = [
    { name: 'embed.conv_a', input: inputChannels, output: 64, kernel: 1, dtype: 'Float16' },
    { name: 'embed.conv_b', input: 64, output: 32, kernel: 1, dtype: 'Float16' }
  ];
  const blocks: ViewportBlock[] = [];
  let input = embed[1].output * 4;
  for (const [name, output, expand, project, pool, level] of [
    ['enc0', 96, true, true, true, -1],
    ['enc1', 96, true, true, true, -1],
    ['enc2', 128, true, true, true, -1],
    ['enc3', 128, true, true, true, -1],
    ['enc4a', 192, false, false, false, -1],
    ['enc4b', 128, false, false, false, 4],
    ['dec3', 96, true, true, false, 3],
    ['dec2', 96, true, true, false, 2],
    ['dec1', 128, true, true, false, 1],
    ['dec0', 128, true, false, false, 0]
  ] as const) {
    const conv = (suffix: string, cin: number, cout: number, k = 1): ViewportConv =>
      ({ name: name + '.' + suffix, input: cin, output: cout, kernel: k, dtype: 'Int8' });
    const block: ViewportBlock = { name, spatial: conv('spat_conv', input, output, 3), pool };
    if (expand) block.expand = conv('expd_conv', output, output * 2);
    if (project) block.project = conv('proj_conv', output * 2, output);
    if (name.startsWith('dec')) block.skip = { up: `dec_add${level}.up_scale`, skip: `dec_add${level}.skip_scale` };
    if (level >= 0) {
      const channels = kernel * kernel + (level === 4 ? 0 : 5) + (level === 0 && temporal ? 16 : 0);
      block.head = { level, channels, conv: conv('fe_conv', expand && !project ? output * 2 : output, channels * 4) };
    }
    blocks.push(block);
    input = output;
  }
  return { kind, kernel, inputChannels, embed, blocks };
}

export const VIEWPORT_SPATIAL = modelSpec('spatial');
export const VIEWPORT_TEMPORAL = modelSpec('temporal');

export function viewportScalar(tensor: HostTensor): number {
  return new DataView(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength).getFloat32(0, true);
}

export function validateViewportModel(tensors: ReadonlyMap<string, HostTensor>): ViewportModel {
  const channels = tensors.get('embed.conv_a.weight')?.desc.dims[1];
  const spec = channels === VIEWPORT_SPATIAL.inputChannels ? VIEWPORT_SPATIAL
    : channels === VIEWPORT_TEMPORAL.inputChannels ? VIEWPORT_TEMPORAL : undefined;
  if (!spec) throw new Error('Unsupported OIDN 3 Viewport model');
  const expected = new Set<string>();
  const expect = (name: string, dtype: DataType, dims: number[]) => {
    expected.add(name);
    const tensor = tensors.get(name);
    if (!tensor || tensor.desc.dataType !== dtype || tensor.desc.layout !== (dims.length === 1 ? 'x' : 'oihw') ||
        tensor.desc.dims.length !== dims.length || dims.some((dim, i) => tensor.desc.dims[i] !== dim) ||
        tensor.data.byteLength !== tensor.desc.getByteSize()) {
      throw new Error(`Invalid Viewport tensor ${name}: expected ${dtype} [${dims.join(', ')}]`);
    }
    return tensor;
  };
  const scalar = (name: string) => {
    const value = viewportScalar(expect(name, 'Float32', [1]));
    if (!Number.isFinite(value) || value < 0) throw new Error(`Invalid Viewport scalar ${name}`);
    return value;
  };
  const convolution = ({ name, input, output, kernel, dtype }: ViewportConv) => {
    expect(name + '.weight', dtype, [output, input, kernel, kernel]);
    expect(name + '.bias', 'Float32', [output]);
    if (dtype === 'Int8') expect(name + '.scale', 'Float32', [output]);
  };
  for (const conv of spec.embed) convolution(conv);
  for (const block of spec.blocks) {
    convolution(block.spatial);
    if (block.expand) convolution(block.expand);
    if (block.project) {
      convolution(block.project);
      scalar(block.project.name + '.residual_scale');
    }
    if (block.head) convolution(block.head.conv);
    if (block.skip) {
      for (const name of [block.skip.up, block.skip.skip]) {
        if (scalar(name) !== 1) throw new Error(`Viewport skip scale ${name} must be 1`);
      }
    }
  }
  const temporal = spec.kind === 'temporal';
  const accumScale = temporal ? scalar('accum_scale') : 0;
  const disocclusionThreshold = temporal ? scalar('disocclusion_threshold') : 0;
  if (accumScale > 1) throw new Error('Viewport accum_scale must be at most 1');
  for (const name of tensors.keys()) {
    if (!expected.has(name)) throw new Error(`Unexpected Viewport tensor ${name}`);
  }
  return { spec, tensors, accumScale, disocclusionThreshold };
}
