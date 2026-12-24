/** Opens and pops both scopes synchronously on a device shared with the caller. */
export function scopedGPUWork<T>(device: GPUDevice, errors: Promise<GPUError | null>[], work: () => T): T {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  try {
    return work();
  } finally {
    errors.push(device.popErrorScope(), device.popErrorScope());
  }
}
