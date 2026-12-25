// npm run build && OIDN_VIEWPORT_SPATIAL=/path/0.tza OIDN_VIEWPORT_TEMPORAL=/path/1.tza node scripts/viewportGpuCheck.mjs
import { writeFileSync } from 'node:fs';
import { withViewportChrome } from './viewportChrome.mjs';

const experimental = process.argv.includes('--experimental-matrix');
await withViewportChrome(async (page, chrome) => {
  const results = await page.evaluate(async ({ large, experimental }) => {
    const { loadDenoiser, loadTemporalDenoiser } = await import('/dist/oidn.js');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter || adapter.info.isFallbackAdapter) throw new Error('Hardware WebGPU required');
    if (adapter.features.has('chromium-experimental-subgroup-matrix') !== experimental) {
      throw new Error('Unexpected subgroup matrix availability for this Chrome mode');
    }
    const device = await adapter.requestDevice({
      requiredFeatures: ['timestamp-query', 'shader-f16', 'subgroups', 'chromium-experimental-subgroup-matrix'].filter(feature => adapter.features.has(feature)),
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
        maxBufferSize: adapter.limits.maxBufferSize
      }
    });
    const check = (ok, name) => { if (!ok) throw new Error(name); };
    const compare = (a, b) => {
      check(a.length === b.length, 'Output shapes differ');
      let different = 0;
      let maxError = 0;
      for (let i = 0; i < a.length; ++i) {
        different += Number(a[i] !== b[i]);
        maxError = Math.max(maxError, Math.abs(a[i] - b[i]));
      }
      return { different, maxError };
    };
    const fixture = ([w, h], channels = 3, shift = 0) => {
      const rgb = fn => Float32Array.from({ length: w * h * 3 }, (_, i) => fn(i, i % 3));
      const one = value => new Float32Array(w * h).fill(value);
      return {
        color: Float32Array.from({ length: w * h * channels }, (_, i) => .2 + 1.4 * ((i * 7 + shift) % 19) / 18),
        albedo: rgb(() => .3),
        diffuseAlbedo: rgb(() => .3), specularAlbedo: rgb(() => .07),
        normal: rgb((_, c) => c === 2 ? 1 : 0), roughness: one(.2),
        depth: one(2), motion: rgb((_, c) => c === 0 ? 1 : 0)
      };
    };
    const load = (name, options) => name === 'temporal'
      ? loadTemporalDenoiser('/' + name, { device, priority: 'throughput', ...options })
      : loadDenoiser('/' + name, { device, ...options });
    const prepare = async (denoiser, temporal, description) => {
      const { inputSize, outputSize = inputSize, pixels = {} } = description;
      const [width, height] = inputSize;
      const upscale = { width: outputSize[0], height: outputSize[1] };
      const channels = role => pixels[role]?.channels ?? (role === 'output' ? channels('color') :
        ['roughness', 'depth', 'exposure'].includes(role) ? 1 : 3);
      const pixel = role => ({ channels: channels(role), ...pixels[role] });
      const opts = { priority: 'throughput', upscale, pixels: { color: pixel('color'), output: pixel('output'), ...pixels } };
      await denoiser.prepareForImage(width, height, opts);
      const descriptor = (role, image, size = inputSize) => ({
        data: image?.buffer instanceof GPUBuffer ? image.buffer : image?.texture ?? image,
        width: size[0], height: size[1], ...pixel(role), offset: image?.offset
      });
      return {
        reset: () => denoiser.reset(),
        get memory() { return denoiser.getRuntimeInfo().memory; },
        async run({ images, exposureView, ...frame }) {
          const roles = temporal ? ['color', 'diffuseAlbedo', 'specularAlbedo', 'normal', 'roughness', 'depth', 'motion'] : ['color', 'albedo', 'normal'];
          const inputs = Object.fromEntries(roles.map(role => [role, descriptor(role, images[role])]));
          const outputPixel = pixel('output');
          const half = outputPixel.format === 'float16';
          const rowStride = outputPixel.rowStride ?? Math.ceil(outputSize[0] * outputPixel.channels * (half ? 2 : 4) / 4) * 4;
          const host = half ? new Uint16Array(rowStride * outputSize[1] / 2) : new Float32Array(rowStride * outputSize[1] / 4);
          const output = descriptor('output', images.output ?? host, outputSize);
          const result = await denoiser.denoise(inputs, { priority: 'throughput', ...frame, output,
            ...(temporal ? { upscale } : {}), exposureView: exposureView && descriptor('exposure', exposureView, [1, 1]) });
          return { ...result, output: result.output.data, regions: result.stats.parts, durationMs: result.stats.durationMs,
            longestSubmitMs: result.stats.submitMs.max };
        }
      };
    };
    const open = async (name, options, description) => {
      const weights = await load(name, options);
      const started = performance.now();
      const workspace = await prepare(weights, name === 'temporal', description);
      return { weights, workspace, prepareMs: performance.now() - started };
    };
    const diagnostics = {};
    const samples = {};
    for (const name of ['spatial', 'temporal']) {
      const temporal = name === 'temporal';
      const inputSize = [9, 7];
      const outputSize = temporal ? [19, 15] : inputSize;
      const layout = { inputSize, outputSize };
      const { weights, workspace, prepareMs } = await open(name, { targetSubmitMs: 1e-6 }, layout);
      const packed = await open(name, { dot: 'packed' }, layout);
      const frame = { images: fixture(inputSize), jitter: [-.25, .25], frameId: 20 };
      const first = await workspace.run({ ...frame, profile: true });
      const samePacked = await packed.workspace.run(frame);
      const packComparison = compare(first.output, samePacked.output);
      check(packComparison.different === 0, name + ' packed and automatic output differ');
      packed.weights.dispose();
      const next = { images: frame.images, previousFrameId: 20, frameId: 21 };
      const second = temporal ? await workspace.run(next) : first;
      if (temporal) {
        check(compare(first.output, second.output).different > 0, 'Temporal history has no effect');
        const compile = device.createComputePipelineAsync.bind(device);
        Object.defineProperty(device, 'createComputePipelineAsync', { configurable: true, value: description => {
          device.createBuffer({ size: 4, usage: 0 }).destroy();
          return compile(description);
        } });
        try {
          const failed = await weights.prepareForImage(33, 7, { pixels: { color: { channels: 3, format: 'float16' } } }).then(() => false, () => true);
          check(failed, 'A validation failure did not reject Viewport preparation');
        } finally {
          delete device.createComputePipelineAsync;
        }
        workspace.reset();
      }
      const abort = new AbortController();
      const cancelled = workspace.run({ ...frame, signal: abort.signal, priority: 'responsive' });
      const busy = workspace.run(frame).then(() => false, error => /busy/.test(error.message));
      abort.abort();
      check(await busy, 'Concurrent frame did not return busy');
      check(await cancelled.then(() => false, error => error.name === 'AbortError'), 'Cancellation failed');
      const third = await workspace.run({ ...frame, priority: 'responsive' });
      check(compare(first.output, third.output).different === 0, name + ' responsive/reset differs');
      if (temporal) {
        const interrupted = new AbortController();
        let submitted = 0;
        const submit = device.queue.submit.bind(device.queue);
        Object.defineProperty(device.queue, 'submit', { configurable: true, value: commands => {
          submit(commands);
          if (++submitted === 2) interrupted.abort();
        } });
        try {
          const frame = { ...next, images: fixture(inputSize, 3, 2), priority: 'responsive',
            signal: interrupted.signal };
          const aborted = await workspace.run(frame).then(() => false, error => error.name === 'AbortError');
          check(aborted && submitted === 2, `Temporal mid-frame abort failed after ${submitted} submissions`);
        } finally {
          delete device.queue.submit;
        }
        const resumed = await workspace.run(next);
        check(compare(second.output, resumed.output).different === 0, 'Cancelled writes changed committed history');
      }

      check(second.output.every(value => Number.isFinite(value) && value >= 0), name + ' has invalid output');
      samples[name] = { first: Array.from(first.output), second: Array.from(second.output) };
      diagnostics[name] = { prepareMs, memory: first.memory, autoMs: first.durationMs, packedMs: samePacked.durationMs,
        responsiveSubmits: third.submits, packed: packComparison, gpuSubmitMs: first.gpuSubmitMs };
      weights.dispose();
    }

    // Odd-width binary16 RGBA, with host and storage-buffer views of the same layout.
    {
      const size = [9, 7];
      const layout = { inputSize: size, pixels: {
        color: { channels: 4, format: 'float16' },
        output: { channels: 4, format: 'float16' },
        albedo: { channels: 1, format: 'float16' }
      } };
      const { weights, workspace } = await open('spatial', {}, layout);
      const images = fixture(size, 4);
      const exposureView = new Float32Array([.375]);
      images.color = new Uint16Array(9 * 7 * 4).fill(0x3c00);
      images.albedo = new Uint16Array(10 * 7).fill(0x3800);
      const result = await workspace.run({ images, exposureView });
      const storage = device.createBuffer({ size: 256 + images.color.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(storage, 256, images.color);
      await workspace.run({ images: { ...images, color: { buffer: storage, offset: 256 }, output: { buffer: storage, offset: 256 } },
        exposure: exposureView[0] });
      const rb = device.createBuffer({ size: images.color.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(storage, 256, rb, 0, rb.size);
      device.queue.submit([encoder.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      check(compare(result.output, new Uint16Array(rb.getMappedRange())).different === 0, 'FP16 GPU alias output differs from host output');
      check(result.output.every(x => x === 0x3c00), 'Constant white should survive reconstruction');
      const texture = device.createTexture({ size: [9, 7], format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      device.queue.writeTexture({ texture }, images.color, { bytesPerRow: 9 * 8 }, [9, 7]);
      const textured = await workspace.run({ images: { ...images, color: { texture } }, exposure: exposureView[0] });
      check(compare(result.output, textured.output).different === 0, 'FP16 texture input differs from host input');
      texture.destroy();

      rb.destroy();
      storage.destroy();
      weights.dispose();
      diagnostics.formats = 'Binary16 RGBA texture and buffer, monochrome albedo, GPU scalar, 256-byte offset and input/output alias';
    }
    {
      const inputSize = [9, 7], outputSize = [27, 21];
      const { weights, workspace } = await open('temporal', {}, { inputSize, outputSize,
        pixels: { color: { channels: 2 }, diffuseAlbedo: { channels: 2 }, specularAlbedo: { channels: 1 } }
      });
      const images = fixture(inputSize, 2);
      images.diffuseAlbedo = new Float32Array(9 * 7 * 2).fill(.3);
      images.specularAlbedo = new Float32Array(9 * 7).fill(.07);
      const r = await workspace.run({ images, depth: { mode: 'forward-z', near: .1, far: 100 },
        exposure: .75, jitter: [.5, -.5] });
      check(r.output.length === 27 * 21 * 2 && r.output.every(x => Number.isFinite(x) && x >= 0), '3× two-channel frame failed');
      weights.dispose();
    }
    // Exercise the public renderer integration without a workspace adapter.
    {
      const net = await loadTemporalDenoiser('/temporal', { device, priority: 'throughput' });
      const instance = net.createInstance();
      let compilations = 0;
      const compile = device.createComputePipelineAsync.bind(device);
      device.createComputePipelineAsync = description => { ++compilations; return compile(description); };
      const owned = [];
      const makeFrame = (w, h, ow, oh, shift = 0, storage = true) => {
        const source = fixture([w, h], 4, shift);
        const color = device.createTexture({ size: [w, h], format: 'rgba32float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        owned.push(color);
        device.queue.writeTexture({ texture: color }, source.color, { bytesPerRow: w * 16 }, [w, h]);
        const inputs = { color };
        for (const role of ['diffuseAlbedo', 'specularAlbedo', 'normal', 'roughness', 'depth', 'motion']) {
          const data = source[role];
          const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          owned.push(buffer);
          device.queue.writeBuffer(buffer, 0, data);
          inputs[role] = { data: buffer, width: w, height: h, channels: ['roughness', 'depth'].includes(role) ? 1 : 3 };
        }
        const output = device.createTexture({ size: [ow, oh], format: 'rgba32float', usage: GPUTextureUsage.COPY_SRC |
          (storage ? GPUTextureUsage.STORAGE_BINDING : GPUTextureUsage.COPY_DST) });
        owned.push(output);
        return { inputs, output };
      };
      const readTexture = async texture => {
        const { width, height } = texture;
        const bytesPerRow = Math.ceil(width * 16 / 256) * 256;
        const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await buffer.mapAsync(GPUMapMode.READ);
        const view = new Float32Array(buffer.getMappedRange());
        const pixels = new Float32Array(width * height * 4);
        for (let y = 0; y < height; ++y) pixels.set(view.subarray(y * bytesPerRow / 4, y * bytesPerRow / 4 + width * 4), y * width * 4);
        buffer.destroy();
        return pixels;
      };
      try {
        const first = makeFrame(11, 9, 17, 13);
        await net.prepareForImage(11, 9, { upscale: { width: 17, height: 13 } });
        const warm = compilations;
        const opts = { exposure: .375, jitter: [.25, -.25], frameId: 1 };
        const a = await net.denoise(first.inputs, { ...opts, output: first.output });
        check(a.output === first.output, 'Caller texture was not returned');
        const pixels = await readTexture(first.output);
        check(pixels.every(Number.isFinite), 'Non-finite texture output');
        const host = { data: new Float32Array(17 * 13 * 4), width: 17, height: 13, channels: 4 };
        await instance.denoise(first.inputs, { ...opts, output: host });
        check(compare(pixels, host.data).different === 0, 'Texture output differs from CPU output');
        check(compilations === warm, 'First frame or second instance compiled additional pipelines');
        const next = makeFrame(11, 9, 17, 13, 2, false);
        const second = { ...opts, frameId: 2, previousFrameId: 1, output: next.output };
        await net.denoise(next.inputs, second);
        const history = await readTexture(next.output);
        check(compare(history, pixels).different > 0, 'History did not advance');
        check(await net.denoise(next.inputs, { ...second, previousFrameId: 11 }).then(() => false, error => /last successful/.test(error.message)), 'Wrong previousFrameId accepted');
        net.reset();
        await net.denoise(first.inputs, { ...opts, output: first.output });
        check(compare(pixels, await readTexture(first.output)).different === 0, 'Camera cut did not reset history');
        await Promise.all([net.denoise(first.inputs, { ...opts, output: first.output, reset: true }),
          instance.denoise(first.inputs, { ...opts, output: host, reset: true })]);
        check(compare(await readTexture(first.output), host.data).different === 0, 'Independent concurrent histories differ');
        instance.dispose();
        const changes = [[13, 7, 13, 7], [15, 11, 30, 22], [9, 7, 27, 21], [11, 9, 17, 13]];
        for (const [w, h, ow, oh] of changes) {
          const { inputs, output } = makeFrame(w, h, ow, oh);
          await net.denoise(inputs, { ...opts, output, previousFrameId: 99 });
          check(compilations === warm, 'Texture output resize compiled pipelines');
        }
        const implicit = await net.denoise(first.inputs, { ...opts, upscale: { width: 17, height: 13 } });
        check(implicit.output.data instanceof GPUBuffer && implicit.output.width === 17 && implicit.output.height === 13, 'GPU default output left device');
        check(await net.denoise(first.inputs, { output: first.output, upscale: 2 }).then(() => false, error => /conflict/.test(error.message)), 'Conflicting upscale accepted');
        check(await net.denoise(first.inputs, { upscale: 3.1 }).then(() => false, error => /between/.test(error.message)), 'Invalid scale accepted');
        check(await loadDenoiser('/temporal', { device }).then(() => false, error => /loadTemporalDenoiser/.test(error.message)), 'Temporal wrong loader accepted');
        check(await loadTemporalDenoiser('/spatial', { device }).then(() => false, error => /loadDenoiser/.test(error.message)), 'Spatial wrong loader accepted');
        check(await loadTemporalDenoiser('/small', { device }).then(() => false, error => /Temporal/.test(error.message)), 'OIDN 2 wrong loader accepted');
        const survivor = net.createInstance();
        net.dispose();
        try {
          await survivor.denoise(first.inputs, { ...opts, output: host });
          check(compare(pixels, host.data).different === 0 && compilations === warm, 'Disposing parent invalidated the instance');
        } finally {
          survivor.dispose();
        }
        const resizePipelines = compilations - warm;
        const spatial = await loadDenoiser('/spatial', { device });
        try {
          const { inputs } = first;
          const guides = { color: inputs.color, albedo: inputs.diffuseAlbedo, normal: inputs.normal };
          await spatial.prepareForImage(11, 9);
          const target = device.createTexture({ size: [11, 9], format: 'rgba32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
          owned.push(target);
          const result = await spatial.denoise(guides, { ...opts, priority: 'throughput', output: target });
          const hostOutput = { data: new Float32Array(11 * 9 * 4), width: 11, height: 9, channels: 4 };
          await spatial.denoise(guides, { ...opts, priority: 'throughput', output: hostOutput });
          check(result.output === target && compare(await readTexture(target), hostOutput.data).different === 0, 'Spatial GPU texture output differs');
          const rgb = { ...guides, color: { data: inputs.color, width: 11, height: 9, channels: 3 } };
          const packedRGB = { data: new Float32Array(11 * 9 * 3), width: 11, height: 9, channels: 3 };
          await spatial.denoise(rgb, { ...opts, output: target });
          await spatial.denoise(rgb, { ...opts, output: packedRGB });
          const pixels = await readTexture(target);
          check(pixels.every((v, i) => i % 4 === 3 ? v === 1 : v === packedRGB.data[(i >> 2) * 3 + i % 4]), 'RGB texture output differs');
          check(spatial.getRuntimeInfo().lastExecution.width === 11, 'Spatial runtime info missing');
        } finally {
          spatial.dispose();
        }
        diagnostics.publicAPI = { textureOutput: 'bit-identical to CPU output', resizePipelines, sharedInstance: true,
          cameraCut: true, historyValidation: true, gpuDefault: true, wrongLoaders: true };
      } finally {
        net.dispose();
        instance.dispose();
        for (const resource of owned) resource.destroy();
        delete device.createComputePipelineAsync;
      }
    }
    diagnostics.resizePipelines = {};
    for (const name of ['spatial', 'temporal']) {
      const temporal = name === 'temporal';
      const requests = temporal
        ? [[[65, 37], [65, 37]], [[101, 63], [151, 94]], [[77, 51], [154, 102]], [[43, 39], [129, 117]], [[65, 37], [65, 37]]]
        : [[[65, 37], [65, 37]], [[157, 115], [157, 115]], [[97, 53], [97, 53]], [[65, 37], [65, 37]]];
      const methods = ['createComputePipeline', 'createComputePipelineAsync'];
      const counts = [0, 0];
      for (const [i, method] of methods.entries()) {
        const compile = device[method].bind(device);
        Object.defineProperty(device, method, { configurable: true, value: description => {
          counts[i]++;
          return compile(description);
        } });
      }
      const denoiser = await load(name, { tileSize: [96, 96] });
      try {
        const records = [];
        for (const [index, [inputSize, outputSize]] of requests.entries()) {
          const before = [...counts];
          const layout = { inputSize, outputSize };
          const workspace = await prepare(denoiser, temporal, layout);
          const prepared = counts.map((count, i) => count - before[i]);
          const source = fixture(inputSize);
          const color = device.createTexture({
            size: inputSize, format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
          });
          const rgba = Float32Array.from({ length: inputSize[0] * inputSize[1] * 4 },
            (_, i) => i % 4 === 3 ? 1 : source.color[(i >> 2) * 3 + i % 4]);
          device.queue.writeTexture({ texture: color }, rgba, { bytesPerRow: inputSize[0] * 16 }, inputSize);
          const resident = Object.fromEntries(Object.entries(source).map(([role, data]) => {
            const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            device.queue.writeBuffer(buffer, 0, data);
            return [role, { buffer }];
          }));
          try {
            const frame = { images: resident, exposure: .375, jitter: [.25, -.25] };
            const fromBuffer = await workspace.run(frame);
            const fromTexture = await workspace.run({ ...frame, reset: true, images: { ...resident, color: { texture: color } } });
            check(compare(fromBuffer.output, fromTexture.output).different === 0, 'Resized texture output differs from buffer input');
            const firstFrames = counts.map((count, i) => count - before[i] - prepared[i]);
            check(!index || [...prepared, ...firstFrames].every(count => count === 0),
              name + ' created pipelines on resize: ' + JSON.stringify({ layout, prepared, firstFrames }));
            const reference = await open(name, { dot: 'unpack' }, layout);
            try {
              const first = await reference.workspace.run(frame);
              const agreement = [compare(fromTexture.output, first.output)];
              if (temporal) {
                const next = { ...frame, jitter: [-.25, .25] };
                const actual = await workspace.run(next);
                const expected = await reference.workspace.run(next);
                agreement.push(compare(actual.output, expected.output));
              }
              check(agreement.every(pair => pair.different === 0), name + ' resized output differs from unpack');
              records.push({ inputSize, outputSize, regions: fromBuffer.regions, prepared, firstFrames, agreement });
            } finally {
              reference.weights.dispose();
            }
          } finally {
            color.destroy();
            for (const { buffer } of Object.values(resident)) buffer.destroy();
          }
        }
        diagnostics.resizePipelines[name] = records;
      } finally {
        denoiser.dispose();
        for (const method of methods) delete device[method];
      }
    }
    if (large) {
      const inputSize = [385, 363], outputSize = [577, 545];
      const layout = { inputSize, outputSize };
      const whole = await open('temporal', { dot: 'packed' }, layout);
      const tiled = await open('temporal', { tileSize: [320, 288] }, layout);
      const frames = [
        { images: fixture(inputSize), jitter: [-.25, .25] },
        { images: fixture(inputSize, 3, 3), jitter: [.25, -.125], depth: { mode: 'reverse-z', near: .1, far: Infinity } }
      ];
      for (let i = 0; i < frames[1].images.motion.length; i += 3) {
        frames[1].images.motion[i] = -105;
        frames[1].images.depth[i / 3] = .05;
      }
      const records = [];
      for (const frame of frames) {
        const a = await whole.workspace.run(frame);
        const b = await tiled.workspace.run(frame);
        const agreement = compare(a.output, b.output);
        check(a.regions === 1 && b.regions === 4 && agreement.different === 0, 'Tiled temporal output differs: ' + JSON.stringify(agreement));
        records.push({ whole: a.durationMs, tiled: b.durationMs, wholeMemory: a.memory, tiledMemory: b.memory, agreement });
      }
      diagnostics.tiling = records;
      whole.weights.dispose();
      tiled.weights.dispose();

      const size = [1280, 720];
      const image = fixture(size);
      const gpu = data => {
        const buffer = device.createBuffer({ size: data.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        device.queue.writeBuffer(buffer, 0, data);
        return buffer;
      };
      const rgba = (rgb, normal = false) => Float32Array.from({ length: rgb.length / 3 * 4 }, (_, i) => {
        const c = i % 4;
        if (c === 3) return 1;
        const sample = rgb[(i >> 2) * 3 + c];
        return normal ? .5 + .5 * sample : sample;
      });
      const rgbaInputs = Object.fromEntries(['color', 'albedo', 'normal'].map(name =>
        [name, { data: gpu(rgba(image[name], name === 'normal')), width: size[0], height: size[1] }]));
      const gpuImages = Object.fromEntries(Object.entries(image).map(([role, data]) => [role, { buffer: gpu(data) }]));
      gpuImages.output = { buffer: device.createBuffer({ size: image.color.byteLength, usage: GPUBufferUsage.STORAGE }) };
      const compareTimings = {};
      for (const name of ['small', 'base', 'spatial', 'temporal']) {
        const samples = [];
        if (name === 'small' || name === 'base') {
          const runner = await loadDenoiser('/' + name, { device, hdr: true });
          for (let i = 0; i < 5; ++i) {
            const start = performance.now();
            await runner.denoise(rgbaInputs, { priority: 'throughput', inputScale: .375 });
            await device.queue.onSubmittedWorkDone();
            samples.push(performance.now() - start);
          }
          runner.dispose();
        } else {
          const runner = await open(name, {}, { inputSize: size });
          for (let i = 0; i < 5; ++i) {
            const start = performance.now();
            await runner.workspace.run({ images: gpuImages, exposure: .375 });
            samples.push(performance.now() - start);
          }
          runner.weights.dispose();
        }
        compareTimings[name] = samples;
      }
      diagnostics.gpuResident720pMs = compareTimings;
      for (const { data } of Object.values(rgbaInputs)) data.destroy();
      for (const { buffer } of Object.values(gpuImages)) buffer.destroy();

      for (const [inputSize, outputSize] of [[[1280, 720], [1280, 720]], [[1280, 720], [1920, 1080]]]) {
        const bench = await open('temporal', { dot: 'packed' }, { inputSize, outputSize });
        const auto = await open('temporal', {}, { inputSize, outputSize });
        const compact = !experimental && device.features.has('shader-f16')
          ? await open('temporal', { maxMemoryBytes: auto.workspace.memory.total - 1 }, { inputSize, outputSize })
          : undefined;
        const images = fixture(inputSize);
        const frame = { images, exposure: .375 };
        const times = [];
        const agreement = [];
        const candidates = compact ? [auto, compact] : [auto];
        if (compact) check(compact.workspace.memory.total < auto.workspace.memory.total,
          'Budgeted temporal workspace did not shrink');
        for (let i = 0; i < 4; i++) {
          const run = await bench.workspace.run(frame);
          check(run.output.every(value => Number.isFinite(value)), 'Non-finite large output');
          times.push(run.durationMs);
          if (i >= 2) continue;
          for (const candidate of candidates) {
            const actual = await candidate.workspace.run(frame);
            if (candidate === compact) check(actual.regions === 1, 'Budgeted temporal frame was split');
            const comparison = compare(actual.output, run.output);
            check(comparison.different === 0, 'Large temporal output differs from packed');
            agreement.push(comparison);
          }
        }
        auto.weights.dispose();
        if (compact) {
          const before = compact.weights.getRuntimeInfo().pipelines;
          await prepare(compact.weights, true, { inputSize: [97, 53] });
          check(compact.weights.getRuntimeInfo().pipelines === before, 'Budgeted resize compiled more pipelines');
          compact.weights.dispose();
        }
        (diagnostics.sizes ??= []).push({ inputSize, outputSize, prepareMs: bench.prepareMs,
          durationMs: times, agreement, memory: bench.weights.getRuntimeInfo().memory });
        bench.weights.dispose();
      }
    }
    return { diagnostics, samples, device: adapter.info.architecture,
      matrixTypes: [...new Set(adapter.info.subgroupMatrixConfigs?.map(config => config.componentType) ?? [])] };
  }, { experimental, large: process.argv.includes('--large') });
  if (process.env.OIDN_VIEWPORT_GPU_SAMPLES) writeFileSync(process.env.OIDN_VIEWPORT_GPU_SAMPLES, JSON.stringify(results.samples));
  console.log(JSON.stringify({ chrome, experimental, device: results.device, matrixTypes: results.matrixTypes, ...results.diagnostics }, null, 2));
}, { experimental });
