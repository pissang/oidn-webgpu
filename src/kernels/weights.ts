// Weight conversion and packing of convolution tensors into GPU buffers.
import { BufferUsage, type OIDNGPUBuffer, type OIDNGPUDevice } from '../gpuTypes.js';
import type { NativeUNetGemmOptions, NativeUNetPrecision } from '../nativeUNetCore.js';
import { HostTensor } from '../tza.js';
import { blocksForChannels, roundUp, SUBPIXEL_MATRICES, SUBPIXEL_TAPS } from './common.js';
import type { ValidatedConvTensor } from '../modelSpec.js';

export interface PackedConvBuffers {
  weights: OIDNGPUBuffer;
  bias: OIDNGPUBuffer;
  weightLayout: NonNullable<NativeUNetGemmOptions['weightLayout']>;
}

let float16ToFloat32Lookup: Float32Array | undefined;

function halfBitsToNumber(bits: number) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) {
    return sign * fraction * 2 ** -24;
  }
  if (exponent === 0x1f) {
    return fraction === 0 ? sign * Infinity : NaN;
  }
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

const halfConversionView = new DataView(new ArrayBuffer(4));

/** IEEE binary16 bits of a number, rounding to nearest even like Float16Array. */
export function numberToHalfBits(value: number) {
  halfConversionView.setFloat32(0, value);
  const bits = halfConversionView.getUint32(0);
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  const mantissa = bits & 0x7fffff;
  if (exponent === 0xff) {
    return sign | 0x7c00 | (mantissa ? 0x200 : 0);
  }
  // Rounds through float32 first; this matches direct rounding except for rare
  // double-rounding ties. Official OIDN weights are already binary16.
  const halfExponent = exponent - 127 + 15;
  if (halfExponent >= 0x1f) return sign | 0x7c00;
  if (halfExponent <= 0) {
    if (halfExponent < -10) return sign;
    const full = mantissa | 0x800000;
    const shift = 14 - halfExponent;
    const half = full >>> shift;
    const remainder = full & ((1 << shift) - 1);
    const midpoint = 1 << (shift - 1);
    const rounded = remainder > midpoint || (remainder === midpoint && (half & 1)) ? half + 1 : half;
    return sign | rounded;
  }
  const half = (halfExponent << 10) | (mantissa >>> 13);
  const remainder = mantissa & 0x1fff;
  // A carry out of the mantissa correctly increments the exponent.
  return sign | (remainder > 0x1000 || (remainder === 0x1000 && (half & 1)) ? half + 1 : half);
}

function halfLookup() {
  if (!float16ToFloat32Lookup) {
    float16ToFloat32Lookup = new Float32Array(1 << 16);
    for (let bits = 0; bits < float16ToFloat32Lookup.length; bits++) {
      float16ToFloat32Lookup[bits] = halfBitsToNumber(bits);
    }
  }
  return float16ToFloat32Lookup;
}

function tensorFloat32Values(tensor: HostTensor): Float32Array {
  if (tensor.desc.dataType === 'Float32') {
    return new Float32Array(
      tensor.data.buffer,
      tensor.data.byteOffset,
      tensor.data.byteLength / 4
    );
  }
  const bits = new Uint16Array(
    tensor.data.buffer,
    tensor.data.byteOffset,
    tensor.data.byteLength / 2
  );
  const values = new Float32Array(bits.length);
  if (bits.length < 4096) {
    for (let index = 0; index < bits.length; index++) {
      values[index] = halfBitsToNumber(bits[index]);
    }
  } else {
    const lookup = halfLookup();
    for (let index = 0; index < bits.length; index++) {
      values[index] = lookup[bits[index]];
    }
  }
  return values;
}

export function createMappedBuffer(
  device: OIDNGPUDevice,
  label: string,
  data: Uint8Array,
  usage: number
) {
  const size = roundUp(data.byteLength, 4);
  const buffer = device.createBuffer({
    label,
    size,
    usage,
    mappedAtCreation: true
  });
  new Uint8Array(buffer.getMappedRange()).set(data);
  buffer.unmap();
  return buffer;
}

export function uniformBufferBytes(wordCount: number) {
  return roundUp(wordCount, 4) * 4;
}

export function createUniformBuffer(
  device: OIDNGPUDevice,
  label: string,
  values: readonly number[]
) {
  const data = new Uint32Array(uniformBufferBytes(values.length) / 4);
  data.set(values);
  return createMappedBuffer(
    device,
    label,
    new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    BufferUsage.UNIFORM
  );
}

export function packConvTensors(
  device: OIDNGPUDevice,
  id: string,
  tensors: ValidatedConvTensor,
  precision: NativeUNetPrecision,
  weightLayout: NonNullable<NativeUNetGemmOptions['weightLayout']>
): PackedConvBuffers {
  const inputBlocks = blocksForChannels(tensors.inputChannels);
  const outputBlocks = blocksForChannels(tensors.outputChannels);
  const packedWeightCount =
    outputBlocks *
    tensors.kernelHeight *
    tensors.kernelWidth *
    inputBlocks *
    4 *
    4;
  const canCopyHalfBits =
    precision === 'fp16' && tensors.weight.desc.dataType === 'Float16';
  const halfWeights = precision === 'fp16'
    ? new Uint16Array(packedWeightCount)
    : undefined;
  const floatWeights = halfWeights
    ? undefined
    : new Float32Array(packedWeightCount);
  const sourceHalfBits = canCopyHalfBits
    ? new Uint16Array(
        tensors.weight.data.buffer,
        tensors.weight.data.byteOffset,
        tensors.weight.data.byteLength / 2
      )
    : undefined;
  const sourceValues = sourceHalfBits
    ? undefined
    : tensorFloat32Values(tensors.weight);

  for (let outputBlock = 0; outputBlock < outputBlocks; outputBlock++) {
    for (let y = 0; y < tensors.kernelHeight; y++) {
      for (let x = 0; x < tensors.kernelWidth; x++) {
        for (let inputBlock = 0; inputBlock < inputBlocks; inputBlock++) {
          for (let outputLane = 0; outputLane < 4; outputLane++) {
            const outputChannel = outputBlock * 4 + outputLane;
            for (let inputLane = 0; inputLane < 4; inputLane++) {
              const inputChannel = inputBlock * 4 + inputLane;
              const packedBlock = weightLayout === 'k-major'
                ? ((((y * tensors.kernelWidth + x) * inputBlocks + inputBlock) *
                    outputBlocks + outputBlock) * 16)
                : ((((outputBlock * tensors.kernelHeight + y) *
                  tensors.kernelWidth +
                  x) *
                  inputBlocks +
                  inputBlock) *
                  16);
              // One vec4 contains the four output lanes for an input lane.
              // Both layouts preserve the vec4's output lanes and the
              // convolution's reduction order; only the vec4 address changes.
              const packedIndex =
                packedBlock + inputLane * 4 + outputLane;
              if (
                outputChannel < tensors.outputChannels &&
                inputChannel < tensors.inputChannels
              ) {
                const sourceIndex =
                  ((outputChannel * tensors.inputChannels + inputChannel) *
                    tensors.kernelHeight +
                    y) *
                    tensors.kernelWidth +
                  x;
                if (halfWeights) {
                  halfWeights[packedIndex] = sourceHalfBits
                    ? sourceHalfBits[sourceIndex]
                    : numberToHalfBits(sourceValues![sourceIndex]);
                } else {
                  floatWeights![packedIndex] = sourceValues![sourceIndex];
                }
              }
            }
          }
        }
      }
    }
  }

  // Bias stays f32 even for half activations because convolution accumulates
  // in f32. Padded lanes are zero and never escape the final three channels.
  const packedBias = new Float32Array(outputBlocks * 4);
  packedBias.set(tensorFloat32Values(tensors.bias));

  const weights = createMappedBuffer(
    device,
    `oidn/${id}/weights/${precision}/${weightLayout}`,
    halfWeights
      ? new Uint8Array(halfWeights.buffer)
      : new Uint8Array(floatWeights!.buffer),
    BufferUsage.STORAGE
  );
  try {
    return {
      weights,
      weightLayout,
      bias: createMappedBuffer(
        device,
        `oidn/${id}/bias`,
        new Uint8Array(packedBias.buffer),
        BufferUsage.STORAGE
      )
    };
  } catch (error) {
    weights.destroy();
    throw error;
  }
}

/**
 * Packs a fused upsample/concat decoder for `createSubgroupMatrixSubpixelShader`:
 * first the upsampled source's combined weights, vec4 index
 * (((phase * 4 + tap) * upBlocks + block) * outputBlocks + outputBlock) * 4 + lane
 * with phase = py * 2 + px and tap = dy * 2 + dx, then the other source's
 * 3x3 weights in the k-major layout. Combined weights are summed in f32 and
 * rounded once to the storage precision.
 */
export function packSubpixelDecoderTensors(
  device: OIDNGPUDevice,
  id: string,
  tensors: ValidatedConvTensor,
  precision: NativeUNetPrecision,
  sourceBlocks: readonly number[],
  upsampledSource: 0 | 1
): PackedConvBuffers {
  const outputBlocks = blocksForChannels(tensors.outputChannels);
  const upBlocks = sourceBlocks[upsampledSource];
  const skipBlocks = sourceBlocks[1 - upsampledSource];
  const upBase = upsampledSource === 0 ? 0 : sourceBlocks[0] * 4;
  const skipBase = upsampledSource === 0 ? sourceBlocks[0] * 4 : 0;
  const upValues = SUBPIXEL_MATRICES * upBlocks * outputBlocks * 16;
  const values = new Float32Array(upValues + 9 * skipBlocks * outputBlocks * 16);
  const source = tensorFloat32Values(tensors.weight);
  const weight = (outputChannel: number, inputChannel: number, y: number, x: number) =>
    outputChannel < tensors.outputChannels && inputChannel < tensors.inputChannels
      ? source[((outputChannel * tensors.inputChannels + inputChannel) * 3 + y) * 3 + x]
      : 0;
  for (let outputChannel = 0; outputChannel < outputBlocks * 4; outputChannel++) {
    const outputBlock = outputChannel >> 2;
    const outputLane = outputChannel & 3;
    for (let channel = 0; channel < upBlocks * 4; channel++) {
      for (let phase = 0; phase < 4; phase++) {
        for (let tap = 0; tap < 4; tap++) {
          let sum = 0;
          for (const y of SUBPIXEL_TAPS[phase >> 1][tap >> 1]) {
            for (const x of SUBPIXEL_TAPS[phase & 1][tap & 1]) {
              sum += weight(outputChannel, upBase + channel, y, x);
            }
          }
          const vector = ((phase * 4 + tap) * upBlocks + (channel >> 2)) * outputBlocks + outputBlock;
          values[vector * 16 + (channel & 3) * 4 + outputLane] = sum;
        }
      }
    }
    for (let channel = 0; channel < skipBlocks * 4; channel++) {
      for (let tap = 0; tap < 9; tap++) {
        const vector = (tap * skipBlocks + (channel >> 2)) * outputBlocks + outputBlock;
        values[upValues + vector * 16 + (channel & 3) * 4 + outputLane] =
          weight(outputChannel, skipBase + channel, (tap / 3) | 0, tap % 3);
      }
    }
  }
  let bytes: Uint8Array;
  if (precision === 'fp16') {
    const half = new Uint16Array(values.length);
    for (let index = 0; index < values.length; index++) half[index] = numberToHalfBits(values[index]);
    bytes = new Uint8Array(half.buffer);
  } else {
    bytes = new Uint8Array(values.buffer);
  }
  const packedBias = new Float32Array(outputBlocks * 4);
  packedBias.set(tensorFloat32Values(tensors.bias));
  const weights = createMappedBuffer(device, `oidn/${id}/weights/${precision}/subpixel`, bytes, BufferUsage.STORAGE);
  try {
    return {
      weights,
      weightLayout: 'k-major',
      bias: createMappedBuffer(device, `oidn/${id}/bias`, new Uint8Array(packedBias.buffer), BufferUsage.STORAGE)
    };
  } catch (error) {
    weights.destroy();
    throw error;
  }
}
