import { numberToHalfBits } from '../kernels/weights.js';
import type { NativeSubgroupMatrixConfig } from '../nativeUNetCore.js';
import type { ViewportConv } from './model.js';

// Direct convolutions pack one 32-channel panel per group. Winograd
// multiplies 16 independent panels, one for each transform coefficient.
export const directOutputs = 32;
export const winogradCoefficients = 16;
export const winogradTile = 16;
export const winogradEdge = 8;

export interface ViewportMatrix extends NativeSubgroupMatrixConfig {
  winograd: { subgroups: number; outputs: number; batch: number };
}

function directPanel(raw: Uint8Array, conv: ViewportConv) {
  const { input, output, kernel } = conv;
  const taps = kernel * kernel;
  const stride = directOutputs;
  const panel = new Float32Array(Math.ceil(output / stride) * stride * input * taps);
  for (let o = 0; o < output; o++) {
    const first = Math.floor(o / stride) * stride * input * taps + o % stride;
    for (let i = 0; i < input; i++) {
      for (let t = 0; t < taps; t++) {
        panel[first + (t * input + i) * stride] = (raw[(o * input + i) * taps + t] << 24) >> 24;
      }
    }
  }
  return panel;
}

// Integer F(2,3) weight transform. Doubling G along both axes keeps
// G g G^T integral. The inverse divides the resulting sums by four.
function transformWeights(a: number, b: number, c: number, dst: Float32Array, index: number, stride: number) {
  dst[index] = a * 2;
  dst[index + stride] = a + b + c;
  dst[index + stride * 2] = a - b + c;
  dst[index + stride * 3] = c * 2;
}

function winogradPanel(raw: Uint8Array, conv: ViewportConv, stride: number) {
  const { input, output } = conv;
  const edge = winogradEdge;
  const panel = new Float32Array(input * output * winogradCoefficients);
  const rows = new Float32Array(12);
  const block = new Float32Array(winogradCoefficients);
  const bound = new Float32Array(winogradCoefficients);
  for (let o = 0; o < output; o++) {
    bound.fill(0);
    // Pack each 8x8 right matrix contiguously within the output panel.
    const fragment = Math.floor((o % stride) / edge);
    const first = Math.floor(o / stride) * stride * input * winogradCoefficients + fragment * edge * edge + o % edge;
    for (let i = 0; i < input; i++) {
      const offset = first + Math.floor(i / edge) * edge * stride + (i % edge) * edge;
      const base = (o * input + i) * 9;
      for (let y = 0; y < 3; y++) {
        const j = base + y * 3;
        transformWeights((raw[j] << 24) >> 24, (raw[j + 1] << 24) >> 24,
          (raw[j + 2] << 24) >> 24, rows, y * 4, 1);
      }
      for (let x = 0; x < 4; x++) transformWeights(rows[x], rows[x + 4], rows[x + 8], block, x, 4);
      for (let t = 0; t < winogradCoefficients; t++) {
        // Each input coefficient sums four centered bytes. All transformed
        // operands fit exactly in f16 (magnitudes <= 512 and <= 1152).
        // Bound every f32 partial sum, then perform the inverse in i32.
        bound[t] += Math.abs(block[t]);
        if (bound[t] * 512 > 2 ** 24) return undefined;
        panel[offset + t * input * stride] = block[t];
      }
    }
  }
  return panel;
}

// Both direct and transformed weights are small integers. Avoid a
// floating-point format conversion per coefficient during native recording.
const maxCoefficient = 9 * 128;
let halfTable: Uint16Array | undefined;
function coefficientTable() {
  if (!halfTable) {
    halfTable = new Uint16Array(2 * maxCoefficient + 1);
    for (let i = 0; i < halfTable.length; i++) halfTable[i] = numberToHalfBits(i - maxCoefficient);
  }
  return halfTable;
}

export function packMatrixPanel(raw: Uint8Array, conv: ViewportConv, config: ViewportMatrix) {
  const transformed = conv.kernel === 3 && config.size === winogradEdge
    ? winogradPanel(raw, conv, config.winograd.outputs) : undefined;
  const values = transformed ?? directPanel(raw, conv);
  const winograd = transformed !== undefined;
  if (config.componentType === 'f32') return { winograd, data: new Uint8Array(values.buffer) };
  const bits = coefficientTable();
  const half = new Uint16Array(values.length);
  for (let i = 0; i < half.length; i++) half[i] = bits[values[i] + maxCoefficient];
  return { winograd, data: new Uint8Array(half.buffer) };
}
