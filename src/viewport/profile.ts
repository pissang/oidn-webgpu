const pairBytes = 2 * BigUint64Array.BYTES_PER_ELEMENT;

/** Reuses one pair of timestamp queries across sequential submissions. */
export class ViewportProfile {
  private readonly query: GPUQuerySet;
  private readonly resolve: GPUBuffer;
  private readonly readback: GPUBuffer;

  constructor(device: GPUDevice, maxSubmissions: number) {
    this.query = device.createQuerySet({ type: 'timestamp', count: 2 });
    let resolve: GPUBuffer | undefined;
    try {
      resolve = device.createBuffer({ size: pairBytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.resolve = resolve;
      this.readback = device.createBuffer({ size: maxSubmissions * pairBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    } catch (error) {
      resolve?.destroy();
      this.query.destroy();
      throw error;
    }
  }

  writes(): GPUComputePassTimestampWrites {
    return { querySet: this.query, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
  }

  encode(encoder: GPUCommandEncoder, submission: number) {
    encoder.resolveQuerySet(this.query, 0, 2, this.resolve, 0);
    encoder.copyBufferToBuffer(this.resolve, 0, this.readback, submission * pairBytes, pairBytes);
  }

  async milliseconds(submissions: number) {
    const size = submissions * pairBytes;
    await this.readback.mapAsync(GPUMapMode.READ, 0, size);
    const timestamps = new BigUint64Array(this.readback.getMappedRange(0, size));
    const times: number[] = [];
    for (let i = 0; i < timestamps.length; i += 2) {
      const start = timestamps[i], end = timestamps[i + 1];
      if (start === 0n || end < start) return undefined;
      times.push(Number(end - start) / 1e6);
    }
    return times;
  }

  dispose() {
    if (this.readback.mapState === 'mapped') this.readback.unmap();
    this.readback.destroy();
    this.resolve.destroy();
    this.query.destroy();
  }
}
