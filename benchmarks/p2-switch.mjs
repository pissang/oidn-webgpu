// Compare forced paths and record public automatic routing on the same input.
// npm run build && node benchmarks/p2-switch.mjs --cases rt_hdr_calb_cnrm_large:960x540,rt_hdr_alb_nrm:960x540
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';
import { defaultChrome, startServer, summarize } from './compare.mjs';

const { values } = parseArgs({ options: {
  cases: { type: 'string', default: 'rt_hdr_calb_cnrm_large:960x540,rt_hdr_alb_nrm:960x540,rt_hdr_alb_nrm_small:640x360' },
  quality: { type: 'string', default: 'high' },
  limits: { type: 'string', default: 'max' },
  bundle: { type: 'string', default: 'dist/oidn.js' },
  output: { type: 'string', default: 'benchmarks/results/p2-switch.json' }
} });
const cases = values.cases.split(',').map((entry) => {
  const match = /^(rt_\w+):(\d+)x(\d+)$/.exec(entry);
  if (!match) throw new Error(`Invalid case ${entry}. Use MODEL:WIDTHxHEIGHT.`);
  return { model: match[1], width: Number(match[2]), height: Number(match[3]) };
});
if (!['high', 'fast'].includes(values.quality) || !['default', 'max'].includes(values.limits)) {
  throw new Error('Expected --quality high|fast and --limits default|max');
}
const server = await startServer(new Map([
  ['/oidn.js', values.bundle],
  ...cases.map(({model}) => [`/${model}.tza`, `weights/${model}.tza`])
]));
const report = { quality: values.quality, limits: values.limits, bundle: values.bundle, cases: [] };
await mkdir(dirname(values.output), {recursive: true});
let browser;
try {
  browser = await chromium.launch({ executablePath: defaultChrome(), args: ['--disable-dawn-features=timestamp_quantization'] });
  report.chrome = browser.version();
  for (const entry of cases) {
    const page = await browser.newPage();
    try {
      await page.goto(server.origin);
      const result = await page.evaluate(async ({model, width, height, quality, limits}) => {
        const {initUNetFromBuffer} = await import('/oidn.js');
        const adapter = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'});
        if (!adapter || adapter.info.isFallbackAdapter) throw new Error('Expected a hardware WebGPU adapter');
        const keys = ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize'];
        const device = await adapter.requestDevice({
          requiredFeatures: ['shader-f16', 'subgroups', 'timestamp-query'],
          requiredLimits: limits === 'max' ? Object.fromEntries(keys.map((key) => [key, adapter.limits[key]])) : {}
        });
        device.addEventListener('uncapturederror', ({error}) => errors.push(error.message));
        const errors = [];
        const hdr = model.startsWith('rt_hdr'), aux = model.includes('alb_');
        const weights = await fetch(`/${model}.tza`).then((response) => response.arrayBuffer());
        let seed = 73939133;
        const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2**32;
        const pixels = width * height;
        const inputs = Array.from({length: aux ? 3 : 1}, (_, kind) => {
          const values = new Float32Array(pixels * 4);
          for (let i = 0; i < pixels; i++) {
            const x = i % width / width, y = Math.floor(i / width) / height;
            for (let c = 0; c < 3; c++) values[i * 4 + c] = kind === 0
              ? (0.15 + 0.85 * random()) * (hdr ? Math.exp(7 * (x + y - 1)) : 1)
              : kind === 1 ? 0.15 + 0.85 * random() : 0.5 + 0.5 * Math.sin(20 * x + 12 * y * (c + 1));
            values[i * 4 + 3] = random();
          }
          const data = device.createBuffer({size: values.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
          device.queue.writeBuffer(data, 0, values);
          return {data, width, height};
        });
        const run = (net, wholeImage) => new Promise((done, error) => net.tileExecute({
          color: inputs[0], albedo: inputs[1], normal: inputs[2], wholeImage, done, error
        }));
        const make = async (precision = 'fp16', warm = true) => {
          const net = await initUNetFromBuffer(weights, {device}, {hdr, precision});
          if (warm) await net.prepareForImage(width, height);
          return net;
        };
        const mapped = device.createBuffer({size: pixels * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
        const snapshot = async ({data}) => {
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(data, 0, mapped, 0, mapped.size);
          device.queue.submit([encoder.finish()]);
          await mapped.mapAsync(GPUMapMode.READ);
          const output = new Float32Array(mapped.getMappedRange().slice(0));
          mapped.unmap();
          return output;
        };
        const compare = (actual, expected) => {
          const a = new Uint32Array(actual.buffer), b = new Uint32Array(expected.buffer);
          let changed = 0, alpha = 0, nonFinite = 0, total = 0, max = 0;
          for (let i = 0; i < expected.length; i++) {
            if (a[i] !== b[i]) changed++;
            if (i % 4 === 3) { if (a[i] !== b[i]) alpha++; continue; }
            const d = Math.abs(actual[i] - expected[i]);
            if (!Number.isFinite(d)) { nonFinite++; continue; }
            total += d / (Math.abs(actual[i]) + Math.abs(expected[i]) + .01);
            max = Math.max(max, d);
          }
          return { changed, alpha, nonFinite, avgerror: total / (pixels * 3), max };
        };
        const sizeKey = `${width}x${height}`;
        const sample = async (net) => {
          const start = performance.now();
          const output = await run(net);
          const ms = performance.now() - start;
          const {route, tileColumns, tileRows, tileTimeMs} = net.getRuntimeInfo().lastExecution;
          const band = route === 'strips' ? net._session.native._layered?.plan.band : undefined;
          return {output, record: {ms, grid: [tileColumns, tileRows], band, longestFenceMs: tileTimeMs.max}};
        };
        const reference = await make(quality === 'fast' ? 'fp32' : 'fp16', false);
        const aligned = (value) => Math.ceil(value / 16) * 16;
        const footprint = reference._session.native.tileFootprint(aligned(width), aligned(height));
        const bindingLimit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
        const wholeFits = footprint && Math.max(footprint.largestStorageBuffer, mapped.size) <= bindingLimit &&
          footprint.maxWorkgroups <= device.limits.maxComputeWorkgroupsPerDimension;
        let expected = wholeFits ? await snapshot(await run(reference, true)) : undefined;
        reference.dispose();
        if (!expected) {
          const fallback = await make();
          fallback._session.layeredRoutes.set(sizeKey, 'tiles');
          for (let i = 0; i < 8; i++) await run(fallback);
          expected = await snapshot(await run(fallback));
          fallback.dispose();
        }
        // No prepareForImage: the trace includes the first frame's own preparation.
        const automatic = await make('fp16', false);
        const prepare = automatic._session.native.prepareLayered.bind(automatic._session.native);
        let preparationMs;
        let activationMs;
        let currentFrame;
        const preparations = [];
        automatic._session.native.prepareLayered = (...args) => {
          const start = performance.now();
          const result = prepare(...args);
          const startedFrame = currentFrame;
          return result instanceof Promise ? result.then((workspace) => {
            preparationMs = performance.now() - start;
            preparations.push({ startedFrame, readyFrame: currentFrame, ms: preparationMs,
              staged: !!workspace?.workspace });
            return workspace;
          }) : result;
        };
        if (automatic._session.native.activateLayered) {
          const activate = automatic._session.native.activateLayered.bind(automatic._session.native);
          automatic._session.native.activateLayered = async (...args) => {
            const start = performance.now();
            const workspace = await activate(...args);
            activationMs = performance.now() - start;
            return workspace;
          };
        }
        const trace = [];
        const traceDeadline = performance.now() + 30_000;
        for (let frame = 1; frame <= 12; frame++) {
          if (performance.now() >= traceDeadline) throw new Error('Automatic strip preparation timed out');
          currentFrame = frame;
          preparationMs = undefined;
          activationMs = undefined;
          const {output, record} = await sample(automatic);
          trace.push({frame, ...record, preparationMs, activationMs,
            error: await snapshot(output).then((value) => compare(value, expected))});
        }
        automatic.dispose();
        const tiles = await make(), strips = await make();
        tiles._session.layeredRoutes.set(sizeKey, 'tiles');
        strips._session.layeredRoutes.set(sizeKey, 'strips');
        const nets = {tiles, strips};
        for (let i = 0; i < 8; i++) for (const net of Object.values(nets)) await run(net);
        const accuracy = {};
        for (const [name, net] of Object.entries(nets)) accuracy[name] = compare(await snapshot(await run(net)), expected);
        const blocks = [];
        const orders = [['tiles', 'strips', 'strips', 'tiles'], ['strips', 'tiles', 'tiles', 'strips']];
        for (const order of orders) for (const name of order) {
          for (let i = 0; i < 4; i++) await run(nets[name]);
          const samples = [];
          for (let i = 0; i < 21; i++) samples.push((await sample(nets[name])).record);
          blocks.push({name, samples});
        }
        // Measure command spans separately so profiling overhead stays out of wall time.
        const count = 4096;
        const queries = device.createQuerySet({type: 'timestamp', count});
        const resolved = device.createBuffer({size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
        const readback = device.createBuffer({size: count * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const create = device.createCommandEncoder.bind(device);
        async function gpuSpans(net) {
          let used = 0;
          const commands = [];
          device.createCommandEncoder = (...args) => {
            const encoder = create(...args);
            const begin = encoder.beginComputePass.bind(encoder);
            const command = {};
            commands.push(command);
            // Two queries per command: the first pass writes its start, and every
            // pass overwrites the end, so long strip layouts fit the query set.
            encoder.beginComputePass = (descriptor) => {
              const firstPass = command.first === undefined;
              if (firstPass) {
                command.first = used++;
                command.last = used++;
                if (used > count) throw new Error('Timestamp capacity exceeded');
              }
              return begin({...descriptor, timestampWrites: {
                querySet: queries, endOfPassWriteIndex: command.last,
                ...(firstPass ? {beginningOfPassWriteIndex: command.first} : {})
              }});
            };
            return encoder;
          };
          try {
            await run(net);
          } finally {
            device.createCommandEncoder = create;
          }
          const encoder = create();
          encoder.resolveQuerySet(queries, 0, used, resolved, 0);
          encoder.copyBufferToBuffer(resolved, 0, readback, 0, used * 8);
          device.queue.submit([encoder.finish()]);
          await readback.mapAsync(GPUMapMode.READ);
          const ticks = new BigUint64Array(readback.getMappedRange());
          const spans = commands.filter(({first}) => first !== undefined)
            .map(({first, last}) => Number(ticks[last] - ticks[first]) / 1e6);
          readback.unmap();
          return Math.max(...spans);
        }
        const longestGpuMs = {tiles: [], strips: []};
        for (const net of Object.values(nets)) {
          net._session.tiling.controller.observe = () => false;
          net._session.defaultGPUTilePlanner.observe = () => {};
        }
        for (const order of orders) for (const name of order) {
          for (let i = 0; i < 6; i++) longestGpuMs[name].push(await gpuSpans(nets[name]));
        }
        for (const net of Object.values(nets)) net.dispose();
        device.destroy();
        if (errors.length) throw new Error(errors.join('\n'));
        return {vendor: adapter.info.vendor, architecture: adapter.info.architecture,
          reference: wholeFits ? (quality === 'fast' ? 'fp32 whole image' : 'fp16 whole image') : 'forced P1',
          footprint, bindingLimit, preparations, trace, accuracy, blocks, longestGpuMs};
      }, {...entry, quality: values.quality, limits: values.limits});
      const stats = (values) => ({...summarize(values), maxMs: Math.max(...values)});
      const summary = Object.fromEntries(['tiles', 'strips'].map((name) => {
        const samples = result.blocks.filter((block) => block.name === name).flatMap((block) => block.samples);
        const layouts = [...new Set(samples.map(({grid, band}) => band ? `P2:${band}` : `P1:${grid.join('x')}`))];
        return [name, {layouts, wall: stats(samples.map(({ms}) => ms)), longestGpu: stats(result.longestGpuMs[name])}];
      }));
      report.cases.push({...entry, ...result, summary});
      await writeFile(values.output, JSON.stringify(report, null, 2) + '\n');
      console.log(entry, summary);
    } finally {
      await page.close();
    }
  }
} finally {
  await browser?.close();
  await server.close();
}
