// npm run build && node scripts/tileGpuCheck.mjs  (CHROME_PATH selects Chrome)
import { chromium } from 'playwright-core';
import { defaultChrome, startServer } from '../benchmarks/compare.mjs';

const cases = [
  { model: 'rt_hdr_alb_nrm_small', width: 49, height: 45, edge: 16, kinds: ['buffer'] },
  { model: 'rt_hdr_alb_nrm_small', width: 317, height: 283, edge: 64, kinds: ['buffer', 'texture', 'cpu'] },
  { model: 'rt_hdr', width: 960, height: 540, edge: 512, kinds: ['buffer'] },
  { model: 'rt_hdr_alb_nrm', width: 960, height: 540, edge: 512, kinds: ['buffer'] },
  { model: 'rt_hdr_calb_cnrm', width: 960, height: 540, edge: 512, kinds: ['buffer'] },
  { model: 'rt_hdr_calb_cnrm_large', width: 960, height: 540, edge: 320, kinds: ['buffer'] },
  { model: 'rt_hdr_calb_cnrm_large', width: 960, height: 540, edge: 256, kinds: ['buffer'] },
  { model: 'rt_ldr', width: 317, height: 283, edge: 64, kinds: ['buffer', 'cpu'] },
  { model: 'rt_ldr_alb_nrm', width: 317, height: 283, edge: 128, kinds: ['buffer'] },
  { model: 'rt_hdr_alb_nrm', width: 1367, height: 769, kinds: ['buffer'] },
  { model: 'rt_hdr_calb_cnrm_large', width: 1281, height: 721, kinds: ['buffer'] },
  { model: 'rt_hdr_alb_nrm_small', width: 1921, height: 1081, kinds: ['buffer'] },
  // Wide enough that strips split into column windows. One tile does not fit,
  // so 512 px rectangular tiles, which match one tile above, are the reference.
  { model: 'rt_hdr_alb_nrm', width: 3840, height: 2160, kinds: ['buffer'], reference: 512 },
  { model: 'rt_hdr_calb_cnrm_large', width: 3843, height: 2161, kinds: ['buffer'], reference: 512 }
];
const models = new Set(cases.map(({ model }) => model));
const server = await startServer(new Map([
  ['/oidn.js', 'dist/oidn.js'],
  ...[...models].map((model) => [`/${model}.tza`, `weights/${model}.tza`])
]));
let browser;
try {
  browser = await chromium.launch({ executablePath: defaultChrome() });
  const page = await browser.newPage();
  await page.goto(server.origin);
  for (const entry of cases) {
    const result = await page.evaluate(async ({ model, width, height, edge, kinds, reference }) => {
      const { Denoiser, parseTZA } = await import('/oidn.js');
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter || adapter.info.isFallbackAdapter) throw new Error('Expected a hardware WebGPU adapter');
      const requiredFeatures = ['shader-f16', 'subgroups'].filter((feature) => adapter.features.has(feature));
      const limits = ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize'];
      const device = await adapter.requestDevice({
        requiredFeatures,
        requiredLimits: Object.fromEntries(limits.map((limit) => [limit, adapter.limits[limit]]))
      });
      device.pushErrorScope('validation');
      const hdr = model.startsWith('rt_hdr');
      const aux = model.includes('alb_');
      const tza = await fetch(`/${model}.tza`).then((response) => response.arrayBuffer());
      const rgba = Array.from({length: aux ? 3 : 1}, (_, kind) => {
        const data = new Float32Array(width * height * 4);
        for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
          const r = (x % 97) / 97, g = (y % 73) / 73, b = ((x * 7 + y * 19) % 83) / 83;
          const scale = hdr && kind === 0 ? Math.exp(7 * (x / width + y / height - 1)) : 1;
          data.set([scale * r, scale * g, scale * b, ((x + 7 * y) % 89) / 89], (y * width + x) * 4);
        }
        return data;
      });
      const inputImage = (data, kind) => {
        if (kind === 'cpu') return hdr
          ? { data, width, height }
          : new ImageData(Uint8ClampedArray.from(data, (value) => value * 255), width, height);
        if (kind === 'texture') {
          const texture = device.createTexture({
            size: [width, height], format: 'rgba32float',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
          });
          device.queue.writeTexture({texture}, data, {bytesPerRow: width * 16}, [width, height]);
          return {data: texture, width, height};
        }
        const buffer = device.createBuffer({
          size: data.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
        });
        device.queue.writeBuffer(buffer, 0, data);
        return {data: buffer, width, height};
      };
      async function run(unet, [color, albedo, normal], priority) {
        const {output: {data}} = await unet.denoise({color, albedo, normal}, {priority});
        if (!(data instanceof GPUBuffer)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        const mapped = device.createBuffer({size: data.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(data, 0, mapped, 0, mapped.size);
        device.queue.submit([encoder.finish()]);
        await mapped.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8Array(mapped.getMappedRange().slice(0));
        mapped.destroy();
        return bytes;
      }
      const checks = [];
      for (const kind of kinds) {
        const inputs = rgba.map((data) => inputImage(data, kind));
        const precisions = requiredFeatures.includes('shader-f16') ? ['fp16', 'fp32'] : ['fp32'];
        for (const precision of precisions) {
          if (edge === undefined && (precision === 'fp32' ||
              (!model.endsWith('_large') && !requiredFeatures.includes('subgroups')))) continue;
          // The fourth constructor argument is the internal seam that forces a fixed tile edge.
          const unet = new Denoiser(parseTZA(tza), device, {precision, hdr},
            edge === undefined ? {} : {tileSize: edge});
          await unet.prepare();
          let expected;
          if (reference) {
            const tiled = new Denoiser(parseTZA(tza), device, {precision, hdr}, {tileSize: reference});
            await tiled.prepare();
            expected = await run(tiled, inputs, 'responsive');
            if (tiled.getRuntimeInfo().lastExecution.route !== 'tiles') throw new Error(`${model}: reference is not tiled`);
            tiled.dispose();
          } else {
            expected = await run(unet, inputs, 'throughput');
            if (unet.getRuntimeInfo().lastExecution.route !== 'whole') throw new Error(`${model}: reference is not one tile`);
          }
          let actual = await run(unet, inputs, 'responsive');
          if (edge === undefined) {
            // Give automatic routing time to switch to row strips.
            const deadline = performance.now() + 30_000;
            for (let frame = 1; frame < 8 && unet.getRuntimeInfo().lastExecution.route !== 'strips' &&
                performance.now() < deadline; frame++) {
              actual = await run(unet, inputs, 'responsive');
            }
          }
          const {route, parts, tileColumns, tileRows} = unet.getRuntimeInfo().lastExecution;
          const layout = edge === undefined ? `${tileColumns}×${tileRows} row strips` : `${tileColumns}×${tileRows}`;
          const label = `${model} ${width}×${height} ${kind} ${precision} ${layout}`;
          if (parts <= 1 || route !== (edge === undefined ? 'strips' : 'tiles')) {
            throw new Error(`${label}: unexpected layout, route ${route}, ${parts} parts`);
          }
          const mismatch = actual.findIndex((value, index) => value !== expected[index]);
          if (actual.length !== expected.length || mismatch >= 0) {
            throw new Error(`${label}: first differing byte ${mismatch} (${actual[mismatch]} vs ${expected[mismatch]})`);
          }
          checks.push(`${label}: ${actual.length} bytes match`);
          unet.dispose();
        }
        for (const {data} of inputs) if (data instanceof GPUBuffer || data instanceof GPUTexture) data.destroy();
      }
      const error = await device.popErrorScope();
      device.destroy();
      if (error) throw error;
      return {vendor: adapter.info.vendor, checks};
    }, entry);
    result.checks.forEach((message) => console.log(`${result.vendor}: ${message}`));
  }
} finally {
  await browser?.close();
  await server.close();
}
