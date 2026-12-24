// GPU-resident latency in ordinary headless Chrome. See docs/development.md.
import { withViewportChrome } from '../scripts/viewportChrome.mjs';

const baseline = process.env.OIDN_VIEWPORT_BASELINE;
const runs = Number(process.env.OIDN_VIEWPORT_RUNS ?? 32);
if (!Number.isSafeInteger(runs) || runs < 1) throw new Error('OIDN_VIEWPORT_RUNS must be a positive integer');

await withViewportChrome(async (page, chrome) => {
  const report = await page.evaluate(async ({ runs, baseline }) => {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter || adapter.info.isFallbackAdapter) throw new Error('Hardware WebGPU required');
    const matrix = 'chromium-experimental-subgroup-matrix';
    if (adapter.features.has(matrix)) throw new Error('Expected standard WebGPU without experimental matrices');
    const device = await adapter.requestDevice({
      requiredFeatures: ['subgroups', 'shader-f16', 'timestamp-query'].filter(f => adapter.features.has(f)),
      requiredLimits: Object.fromEntries(['maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize', 'maxBufferSize']
        .map(k => [k, adapter.limits[k]]))
    });
    if (device.features.has(matrix)) throw new Error('Unexpected experimental matrix feature');
    const shaders = [];
    const shader = device.createShaderModule.bind(device);
    device.createShaderModule = desc => {
      if (/subgroup_matrix|subgroupMatrix/.test(desc.code)) throw new Error('Unexpected matrix shader');
      const tiled = desc.code.includes('var<workgroup> sharedInput:') || desc.code.includes('var<workgroup> sums: array<vec4i');
      const path = tiled ? 'tiled' : desc.code.includes('dot4I8Packed') ? 'packed'
        : desc.code.includes('fn product(') ? 'unpack' : undefined;
      shaders.push({ label: desc.label, path });
      return shader(desc);
    };
    const api = await import('/dist/oidn.js');
    const reference = baseline ? await import('/baseline.js') : api;
    const width = 1280, height = 720, n = width * height;
    const size = [width, height];
    const warmup = 6;
    const priority = 'throughput';
    const exposure = .375;
    const put = data => {
      const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data);
      return { buffer };
    };
    const rgb = new Float32Array(n * 3);
    const normal = new Float32Array(n * 3);
    const motion = new Float32Array(n * 3);
    const depth = new Float32Array(n);
    const albedo = new Float32Array(n * 3).fill(.3);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) rgb[i * 3 + c] = .2 + 1.4 * ((i * 7 + c * 11) % 53) / 52;
      normal[i * 3 + 2] = 1;
      const far = i % width >= width * .46875;
      motion[i * 3] = far ? -3 : 1;
      depth[i] = far ? 4 : 2;
    }
    const rgba = (data, encodeNormal = false) => Float32Array.from({ length: n * 4 }, (_, i) => {
      const c = i % 4;
      if (c === 3) return 1;
      const v = data[(i >> 2) * 3 + c];
      return encodeNormal ? .5 + .5 * v : v;
    });
    const color = rgba(rgb);
    const texture = device.createTexture({ size, format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture }, color, { bytesPerRow: width * 16 }, size);
    const inputs = { color: put(rgb), normal: put(normal), albedo: put(albedo), specularAlbedo: put(new Float32Array(n * 3).fill(.07)),
      motion: put(motion), depth: put(depth), roughness: put(new Float32Array(n).fill(.2)) };
    inputs.diffuseAlbedo = inputs.albedo;
    const image = data => ({ data: put(data).buffer, width, height });
    const legacy = { color: image(color), albedo: image(rgba(albedo)), normal: image(rgba(normal, true)) };
    const output = device.createBuffer({ size: rgb.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: output.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const read = async () => {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(output, 0, readback, 0, output.size);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const result = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      return result;
    };
    const cases = [];
    const add = async (kind, source, original = false) => {
      const v2 = source === 'rgba-buffer';
      const name = [kind, source, original ? baseline ? 'baseline' : 'unpack' : 'auto'].join('/');
      const info = { name, peakBufferBytes: 0, shaders: [], samplesMs: [] };
      const buffer = device.createBuffer.bind(device);
      const firstShader = shaders.length;
      let live = 0;
      // Count library-created buffers only, including any texture staging.
      device.createBuffer = desc => {
        const b = buffer(desc);
        live += b.size;
        info.peakBufferBytes = Math.max(live, info.peakBufferBytes);
        const destroy = b.destroy.bind(b);
        b.destroy = () => { live -= b.size; delete b.destroy; destroy(); };
        return b;
      };
      try {
        let run, dispose;
        if (v2) {
          const net = await api.loadDenoiser('/' + kind, { device, hdr: true });
          run = async () => {
            await net.denoise(legacy, { priority, inputScale: exposure });
            await device.queue.onSubmittedWorkDone();
          };
          dispose = () => net.dispose();
          await run();
          const { model, precision, gpuEngine, kernel, lastExecution } = net.getRuntimeInfo();
          Object.assign(info, { model, precision, gpuEngine, kernel, route: lastExecution.route });
        } else {
          const provider = original ? reference : api;
          const options = { device, dot: original && !baseline ? 'unpack' : undefined };
          if (provider.loadTemporalDenoiser) {
            const net = kind === 'temporal' ? await provider.loadTemporalDenoiser('/' + kind, { ...options, priority })
              : await provider.loadDenoiser('/' + kind, options);
            const descriptor = ({ buffer }) => ({ data: buffer, width, height, channels: 3 });
            const images = Object.fromEntries(Object.entries(inputs).map(([role, value]) => [role,
              { ...descriptor(value), channels: ['depth', 'roughness'].includes(role) ? 1 : 3 }]));
            if (source === 'texture') images.color = { data: texture, width, height, channels: 3 };
            await net.prepareForImage(width, height, { priority, pixels: { color: { channels: 3 } } });
            run = async (i, reset = false) => {
              const result = await net.denoise(images, { priority, reset, exposure, jitter: [i % 2 ? -.25 : .25, 0], output: descriptor({ buffer: output }) });
              return { ...result, regions: result.stats.parts };
            };
            dispose = () => net.dispose();
          } else {
            // Compare with bundles built before the public API was introduced.
            const net = await provider.loadViewportDenoiser('/' + kind, { ...options, priority });
            const layout = { inputSize: size, outputSize: size };
            const work = kind === 'temporal' ? await net.createSequence(layout) : await net.prepare(layout);
            const images = { ...inputs, color: source === 'texture' ? { texture } : inputs.color, output: { buffer: output } };
            run = (i, reset = false) => work.run({ images, reset, exposure, jitter: [i % 2 ? -.25 : .25, 0] });
            dispose = () => net.dispose();
          }
          const { regions, submits, memory } = await run(0);
          Object.assign(info, { regions, submits, memory });
        }
        info.shaders = shaders.slice(firstShader);
        info.paths = [...new Set(info.shaders.map(s => s.path).filter(Boolean))];
        if (!v2 && !original && device.features.has('shader-f16') && !info.paths.includes('tiled')) {
          throw new Error('Expected standard tiled shaders for ' + name);
        }
        cases.push({ info, run, dispose, kind });
      } finally {
        delete device.createBuffer;
      }
    };
    for (const kind of ['small', 'base']) await add(kind, 'rgba-buffer');
    for (const kind of ['temporal', 'spatial']) {
      for (const source of ['texture', 'buffer']) {
        await add(kind, source, true);
        await add(kind, source);
      }
    }
    // Re-run the first frame and its successor outside timing, including all color channels.
    for (const kind of ['temporal', 'spatial']) {
      for (let i = 0; i < 2; i++) {
        let expected;
        for (const item of cases.filter(c => c.kind === kind)) {
          await item.run(i, i === 0);
          const values = await read();
          expected ??= values;
          for (let j = 0; j < values.length; j++) {
            if (!Number.isFinite(values[j]) || values[j] !== expected[j]) {
              throw new Error(item.info.name + ' differs at ' + [i, j]);
            }
          }
        }
      }
    }
    const preparedShaders = shaders.length;
    for (let i = 0; i < warmup + runs; i++) {
      const order = cases.slice(i % cases.length).concat(cases.slice(0, i % cases.length));
      if (i % 2) order.reverse();
      for (const item of order) {
        const start = performance.now();
        await item.run(i);
        const ms = performance.now() - start;
        if (i >= warmup) item.info.samplesMs.push(ms);
      }
    }
    if (shaders.length !== preparedShaders) throw new Error('Unexpected shader compilation during measurement');
    for (const { dispose, info } of cases) {
      dispose();
      const sorted = [...info.samplesMs].sort((a, b) => a - b);
      const percentile = p => Number(sorted[Math.ceil(p * runs) - 1].toFixed(3));
      Object.assign(info, { p50: percentile(.5), p95: percentile(.95) });
    }
    const { vendor, architecture, subgroupMinSize, subgroupMaxSize } = adapter.info;
    return { vendor, architecture, subgroupMinSize, subgroupMaxSize, adapterFeatures: [...adapter.features],
      deviceFeatures: [...device.features], matrixShaders: 0, matchingFrames: [0, 1], priority, exposure, inputSize: size, outputSize: size,
      warmup, runs, results: cases.map(c => c.info) };
  }, { runs, baseline: !!baseline });
  console.log(JSON.stringify({ chrome, ...report }, null, 2));
}, { baseline });
