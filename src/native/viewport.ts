import { BufferUsage, type OIDNGPUBuffer } from '../gpuTypes.js';
import { OIDNResourceTracker } from '../resourceTracker.js';
import { parseTZA, tzaVersion } from '../tza.js';
import { encodeViewportRange, ViewportWorkspace, type ViewportBinding } from '../viewport/execution.js';
import { normalizeFrameLayout, viewportRoles, type ViewportPixelLayout } from '../viewport/frame.js';
import { validateViewportModel } from '../viewport/model.js';
import { planViewportFrame, viewportCapabilities } from '../viewport/plan.js';
import { readRecordingCapabilities, RecordingDevice, type RecordedBuffer } from './recordingDevice.js';

// Bound each native compute pass by GPU work so Metal emits multiple short
// command buffers instead of one monolithic pass on large frames.
const NATIVE_VIEWPORT_PASS_WORK = 16e9;
const NATIVE_VIEWPORT_SCALAR_PASS_WORK = 4e9;

export interface ViewportProgramMeta {
  kind: number;
  inputWidth: number;
  inputHeight: number;
  pairs: readonly number[];
  totalBytes: number;
  largestBinding: number;
}

// Config v3: version, input W/H, output W/H, buffer and binding limits,
// storage slots, dispatch limit, workgroup invocations/X/Y, budget bytes,
// tile width/height, packed dot flag. Then (channels, format, row stride)
// per input, followed by output and exposure. Format 0 = f32, 1 = f16.
// Config v4 appends the capability block used by the V2 U-Net config.
export function recordViewportFrame(tza: Uint8Array, config: Uint8Array) {
  const words = new Uint32Array(config.buffer, config.byteOffset, config.byteLength / 4);
  const version = words[0];
  if (version !== 3 && version !== 4) throw new Error('Unsupported Viewport config version');
  const buffer = tza.buffer.slice(tza.byteOffset, tza.byteOffset + tza.byteLength) as ArrayBuffer;
  if (tzaVersion(buffer) !== 3) throw new Error('Viewport requires OIDN 3 TZA weights');
  const model = validateViewportModel(parseTZA(buffer));
  const roles = [...viewportRoles(model.spec.kind), 'output', 'exposure'];
  const capabilitiesAt = 16 + roles.length * 3;
  const expected = version === 3 ? capabilitiesAt : capabilitiesAt + 9 + words[capabilitiesAt + 8] * 5;
  if (words.length !== expected || words[15] > 1 || (!words[13] !== !words[14])) {
    throw new Error('Invalid Viewport config layout');
  }
  const pixels = new Map<string, ViewportPixelLayout>();
  roles.forEach((role, index) => {
    const start = 16 + index * 3;
    if (words[start + 1] > 1) throw new Error('Invalid Viewport pixel format');
    pixels.set(role, {
      channels: words[start], format: words[start + 1] === 0 ? 'float32' : 'float16',
      rowStride: words[start + 2] || undefined
    });
  });
  const layout = normalizeFrameLayout(model.spec.kind, [words[1], words[2]], [words[3], words[4]], pixels);
  const capabilities = version === 4 ? readRecordingCapabilities(words, capabilitiesAt) : undefined;
  const limits = {
    maxBufferSize: words[5], maxStorageBufferBindingSize: words[6], maxStorageBuffersPerShaderStage: words[7],
    maxComputeWorkgroupsPerDimension: words[8], maxComputeInvocationsPerWorkgroup: words[9],
    maxComputeWorkgroupSizeX: words[10], maxComputeWorkgroupSizeY: words[11],
    maxComputeWorkgroupStorageSize: capabilities?.limits.maxComputeWorkgroupStorageSize ?? 0
  };
  const device = new RecordingDevice({
    limits, features: capabilities?.features ?? [], adapterInfo: capabilities?.adapterInfo ?? {},
    preserveSubmitBoundaries: true
  });
  const plan = planViewportFrame(model, layout, limits, {
    maxMemoryBytes: words[12] || undefined,
    tileSize: words[13] ? [words[13], words[14]] : undefined,
    dot: words[15] ? 'packed' : undefined,
    ...viewportCapabilities(device)
  });
  const weights = new Map<string, ViewportBinding>();
  const workspace = new ViewportWorkspace(device, plan, new OIDNResourceTracker(), weights);
  const external = new Map<string, ViewportBinding>();
  for (const role of roles) {
    const externalUsage = role === 'output' ? BufferUsage.COPY_SRC : BufferUsage.COPY_DST;
    const size = layout.pixels[role].bytes;
    const buffer = device.createBuffer({ label: 'viewport/external/' + role, size, usage: BufferUsage.STORAGE | externalUsage });
    external.set(role, { buffer, size });
  }
  const dispatches = workspace.bind(external, 0);
  const passWork = plan.dot === 'matrix' || plan.dot === 'tiled'
    ? NATIVE_VIEWPORT_PASS_WORK
    : NATIVE_VIEWPORT_SCALAR_PASS_WORK;
  for (let first = 0; first < dispatches.length;) {
    let work = 0;
    let end = first;
    while (end < dispatches.length) {
      const next = plan.jobs[end].work;
      if (end > first && work + next > passWork) break;
      work += next;
      end++;
    }
    const encoder = device.createCommandEncoder();
    encodeViewportRange(encoder, dispatches, first, end);
    device.queue.submit([encoder.finish()]);
    first = end;
  }
  const pairs: number[] = [];
  for (const item of plan.persistent) {
    if (item.history && item.name.startsWith('previous')) {
      pairs.push(bufferID(workspace.buffers, item.name), bufferID(workspace.buffers, 'next' + item.history));
    }
  }
  const viewport: ViewportProgramMeta = {
    kind: model.spec.kind === 'temporal' ? 2 : 1, inputWidth: words[1], inputHeight: words[2],
    pairs, totalBytes: plan.memory.total, largestBinding: plan.memory.largestBinding
  };
  return {
    device, viewport,
    inputs: roles.filter(role => role !== 'output').map(role => external.get(role)!.buffer as RecordedBuffer),
    output: external.get('output')!.buffer as RecordedBuffer,
    frame: workspace.buffers.get('frame')!.buffer as RecordedBuffer,
    width: layout.output[0], height: layout.output[1], channels: layout.pixels.output.channels,
    weightBuffers: [...weights.values()].map(binding => binding.buffer) as OIDNGPUBuffer[],
    regions: plan.regions
  };
}

function bufferID(bindings: ReadonlyMap<string, ViewportBinding>, name: string) {
  return (bindings.get(name)!.buffer as RecordedBuffer).id;
}
