// Cold per-frame latency of a new denoiser with default options, one browser per run.
// npm run build && node benchmarks/first-frame.mjs --bundle current=dist/oidn.js --bundle v062=../oidn-webgpu-062/dist/oidn.js
import { writeFile, mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';
import { defaultChrome, startServer } from './compare.mjs';

const { values } = parseArgs({ options: {
  bundle: { type: 'string', multiple: true, default: ['current=dist/oidn.js'] },
  cases: { type: 'string', default: [
    'rt_hdr_alb_nrm_small:960x540', 'rt_hdr_alb_nrm_small:1920x1080', 'rt_hdr_alb_nrm:1280x720',
    'rt_hdr_alb_nrm:1920x1080', 'rt_hdr_calb_cnrm_large:960x540', 'rt_hdr_calb_cnrm_large:1920x1080'
  ].join(',') },
  limits: { type: 'string', default: 'max' },
  frames: { type: 'string', default: '8' },
  output: { type: 'string', default: 'benchmarks/results/first-frame.json' }
} });
if (!['default', 'max'].includes(values.limits)) throw new Error('Expected --limits default|max');
const bundles = values.bundle.map((entry) => {
  const split = entry.indexOf('=');
  if (split < 1) throw new Error(`Invalid --bundle ${entry}. Use NAME=PATH.`);
  return [entry.slice(0, split), entry.slice(split + 1)];
});
const cases = values.cases.split(',').map((entry) => {
  const match = /^(rt_\w+):(\d+)x(\d+)$/.exec(entry);
  if (!match) throw new Error(`Invalid case ${entry}. Use MODEL:WIDTHxHEIGHT.`);
  return { model: match[1], width: Number(match[2]), height: Number(match[3]) };
});
const frames = Number(values.frames);
const server = await startServer(new Map([
  ...bundles.map(([name, path]) => [`/${name}.js`, path]),
  ...cases.map(({ model }) => [`/${model}.tza`, `weights/${model}.tza`])
]));
const report = { limits: values.limits, frames, bundles: Object.fromEntries(bundles), cases: [] };
await mkdir(dirname(values.output), { recursive: true });
try {
  for (const { model, width, height } of cases) {
    for (const [name] of bundles) {
      // A fresh browser without the GPU shader disk cache starts pipeline compilation cold.
      const browser = await chromium.launch({ executablePath: defaultChrome(), headless: true,
        args: ['--disable-gpu-shader-disk-cache', '--disable-dawn-features=timestamp_quantization'] });
      try {
        const page = await browser.newPage();
        await page.goto(server.origin + '/');
        const result = await page.evaluate(async ({ model, width, height, name, frames, limits }) => {
          const weights = await (await fetch(`/${model}.tza`)).arrayBuffer();
          const hdr = model.startsWith('rt_hdr');
          const aux = model.includes('alb_');
          const { initUNetFromBuffer } = await import(`/${name}.js`);
          const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
          const device = limits === 'default'
            ? await adapter.requestDevice({ requiredFeatures: ['shader-f16', 'subgroups'].filter((f) => adapter.features.has(f)) })
            : undefined;
          const net = await initUNetFromBuffer(weights, device ? { device } : undefined, { hdr, aux, precision: 'fp16' });
          const gpu = net._device;
          const errors = [];
          gpu.addEventListener('uncapturederror', ({ error }) => errors.push(error.message));
          const input = Object.fromEntries(['color', ...(aux ? ['albedo', 'normal'] : [])].map((key) => {
            const values = new Float32Array(width * height * 4).map((_, i) => 0.2 + 0.6 * ((i * 2654435761) % 1000) / 1000);
            // 0.6.2 copies GPUBuffer inputs, so they also need COPY_SRC.
            const data = gpu.createBuffer({ size: values.byteLength,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
            gpu.queue.writeBuffer(data, 0, values);
            return [key, { data, width, height }];
          }));
          await gpu.queue.onSubmittedWorkDone();
          const times = [];
          const layouts = [];
          for (let i = 0; i < frames; i++) {
            const start = performance.now();
            const output = await new Promise((done, error) => net.tileExecute({ ...input, done, error }));
            await gpu.queue.onSubmittedWorkDone();
            times.push(performance.now() - start);
            const info = net.getRuntimeInfo().lastExecution;
            layouts.push(net._nativeExecutor?._layered?.output === output.data ? 'P2' : `P1:${info.tileColumns}x${info.tileRows}`);
          }
          net.dispose();
          if (errors.length) throw new Error(errors.join('\n'));
          const { vendor, architecture } = gpu.adapterInfo ?? {};
          return { vendor, architecture, times, layouts };
        }, { model, width, height, name, frames, limits: values.limits });
        report.cases.push({ model, width, height, bundle: name, ...result });
        console.log(model, `${width}x${height}`, name, result.times.map((t) => t.toFixed(1)).join(' '), '|', result.layouts.join(' '));
        await writeFile(values.output, JSON.stringify(report, null, 2) + '\n');
      } finally {
        await browser.close();
      }
    }
  }
} finally {
  await server.close();
}
