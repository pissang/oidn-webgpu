import type { OIDNGPUAsyncDevice, OIDNGPUComputePipeline } from './gpuTypes.js';

const pendingByDevice = new WeakMap<OIDNGPUAsyncDevice, Map<string, Promise<OIDNGPUComputePipeline>>>();

/** Coalesces concurrent compilation of the same WGSL on a shared device. */
export function compileBrowserPipeline(device: OIDNGPUAsyncDevice, label: string, code: string) {
  let pending = pendingByDevice.get(device);
  if (!pending) {
    pending = new Map();
    pendingByDevice.set(device, pending);
  }
  const existing = pending.get(code);
  if (existing) return existing;
  const promise = device.createComputePipelineAsync({
    label, layout: 'auto',
    compute: { module: device.createShaderModule({ label, code }), entryPoint: 'main' }
  });
  pending.set(code, promise);
  const forget = () => { pending.delete(code); };
  void promise.then(forget, forget);
  return promise;
}
