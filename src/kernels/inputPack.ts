// WGSL generator that packs color, albedo and normal inputs into the first activation.
import type { NativeUNetPrecision } from '../nativeUNetCore.js';
import { shaderPreamble, storageVecType, storeExpression, WORKGROUP_SIZE } from './common.js';

export function createInputPackShader(
  precision: NativeUNetPrecision,
  sourceCount: number
) {
  const outputType = storageVecType(precision);
  const inputBindings = Array.from(
    { length: sourceCount },
    (_, index) =>
      `@group(0) @binding(${index}) var<storage, read> input${index}: array<vec4<f32>>;`
  ).join('\n');
  const readBranches = Array.from({ length: sourceCount }, (_, index) => {
    const firstChannel = index * 3;
    return `if (channel < ${firstChannel + 3}u) { return input${index}[pixel][channel - ${firstChannel}u]; }`;
  }).join('\n  ');
  const outputBinding = sourceCount;
  const paramsBinding = sourceCount + 1;
  return /* wgsl */ `${shaderPreamble(precision)}
struct Params {
  width: u32,
  height: u32,
  outputBlocks: u32,
  inputChannels: u32,
}
${inputBindings}
@group(0) @binding(${outputBinding}) var<storage, read_write> outputData: array<${outputType}>;
@group(0) @binding(${paramsBinding}) var<uniform> params: Params;

fn readChannel(pixel: u32, channel: u32) -> f32 {
  ${readBranches}
  return 0.0;
}

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height || gid.z >= params.outputBlocks) {
    return;
  }
  let pixel = gid.y * params.width + gid.x;
  let firstChannel = gid.z * 4u;
  let value = vec4<f32>(
    readChannel(pixel, firstChannel),
    readChannel(pixel, firstChannel + 1u),
    readChannel(pixel, firstChannel + 2u),
    readChannel(pixel, firstChannel + 3u)
  );
  outputData[pixel * params.outputBlocks + gid.z] = ${storeExpression('value', precision)};
}
`;
}
