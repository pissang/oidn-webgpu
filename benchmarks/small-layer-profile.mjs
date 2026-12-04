#!/usr/bin/env node
// Profiles the default Small FP16 kernels on GPU-resident HDR inputs. See --help.
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';
import { benchmarkVariant, defaultChrome, startServer, summarize } from './compare.mjs';

const { values: options } = parseArgs({
  options: {
    chrome: { type: 'string' },
    sizes: { type: 'string', default: '360p,720p,1080p' },
    warmup: { type: 'string', default: '5' },
    runs: { type: 'string', default: '21' },
    output: { type: 'string', default: 'benchmarks/results/small-layer-profile.json' },
    help: { type: 'boolean' }
  }
});
if (options.help) {
  console.log(`Usage: node benchmarks/small-layer-profile.mjs [--chrome PATH]
  [--sizes 360p,720p,1080p] [--warmup 5] [--runs 21] [--output PATH]

Run npm run build first. Chrome must expose shader-f16, subgroups and
timestamp-query. Sizes are 360p, 540p, 720p and 1080p. Each size runs one
whole-image tile on GPU-resident HDR color, albedo and normal buffers.
After warmup, the script measures --runs end-to-end samples and then
--runs separate GPU profiles with Dawn timestamp quantization disabled.
JSON includes raw samples and conv FLOP
(2 per MAC) for the padded tile, using the TZA's unpadded channel counts.
CHROME_PATH can supply the Chrome executable.`);
  process.exit(0);
}

const warmup = Number(options.warmup);
const runs = Number(options.runs);
if (!Number.isInteger(warmup) || warmup < 0 || !Number.isInteger(runs) || runs < 1) {
  throw new Error('--warmup must be non-negative and --runs must be positive integers');
}
const sizes = new Map([['360p', [640, 360]], ['540p', [960, 540]], ['720p', [1280, 720]], ['1080p', [1920, 1080]]]);
const selected = [...new Set(options.sizes.split(','))];
if (selected.some((name) => !sizes.has(name))) throw new Error('Unknown size in --sizes');
const executablePath = options.chrome ?? defaultChrome();
if (!executablePath) throw new Error('Chrome/Chromium not found; pass --chrome or CHROME_PATH');

const bundleURL = new URL('../dist/oidn.js', import.meta.url);
const weightsURL = new URL('../weights/rt_hdr_alb_nrm_small.tza', import.meta.url);
const oidn = await import(bundleURL);
const weights = await readFile(weightsURL);
const model = oidn.validateUNetModel(
  oidn.parseTZA(weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength)),
  oidn.OIDN_UNET_SMALL_SPEC
);
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const launchArgs = ['--disable-dawn-features=timestamp_quantization'];
const report = {
  date: new Date().toISOString(), warmup, runs, launchArgs,
  bundleSha256: sha256(await readFile(bundleURL)), weightsSha256: sha256(weights), cases: []
};

function summarizeLayers(profiles, width, height) {
  const unfused = oidn.planModelExecution(model, width, height, {
    fuseConvPool: false, fuseUpsampleConcatConv: false
  });
  const flopsByLayer = new Map([...model.convTensors].map(([id, tensor]) => {
    const shape = unfused.valueShapes.get(id);
    return [id, 2 * shape.width * shape.height * tensor.inputChannels * tensor.outputChannels *
      tensor.kernelWidth * tensor.kernelHeight];
  }));
  const ids = profiles[0]?.layers.map(({ id }) => id) ?? [];
  if (profiles.length !== runs || profiles.some((profile) =>
    !profile || !(profile.totalMs > 0) || !Number.isFinite(profile.totalMs) ||
    profile.layers.length !== ids.length || profile.layers.some(({ id, durationMs }, index) =>
      id !== ids[index] || !Number.isFinite(durationMs) || durationMs < 0))) {
    throw new Error('Missing or invalid per-layer GPU timestamp samples');
  }
  const layers = ids.map((id, index) => {
    const timing = summarize(profiles.map(({ layers }) => layers[index].durationMs));
    const flop = flopsByLayer.get(id.split('+', 1)[0]);
    return { id, ...timing, flop, tflops: flop && timing.medianMs > 0 ? flop / timing.medianMs / 1e9 : null };
  });
  const measured = new Set(layers.map(({ id }) => id.split('+', 1)[0]));
  const missing = [...flopsByLayer.keys()].filter((id) => !measured.has(id));
  if (missing.length) throw new Error(`Missing convolution timings: ${missing.join(', ')}`);
  return layers;
}

const server = await startServer(new Map([
  ['/current/oidn.js', fileURLToPath(bundleURL)],
  ['/weights/model.tza', fileURLToPath(weightsURL)]
]));
let browser;
try {
  browser = await chromium.launch({ executablePath, headless: true, args: launchArgs });
  report.chrome = browser.version();
  for (const size of selected) {
    const [width, height] = sizes.get(size);
    const tileSize = Math.max(width, height);
    const { skipped, enabledFeatures, executionProfiles, runtimeInfo, deviceLimits, adapter,
      outputSamples, timesMs, summary, messages } = await benchmarkVariant(browser, server.origin,
      { width, height, tileSize, warmup, runs, profileRuns: runs },
      { bundle: 'current', precision: 'auto', kernel: 'auto' });
    if (skipped) throw new Error(skipped);
    if (!['shader-f16', 'subgroups', 'timestamp-query'].every((feature) => enabledFeatures.includes(feature)) ||
        runtimeInfo.precision !== 'fp16' || runtimeInfo.kernel.configured !== 'auto') {
      throw new Error('Profiling requires the default FP16 kernel path with subgroups and timestamp-query');
    }
    if (runtimeInfo.lastExecution.tileCount !== 1 || outputSamples.some((value) => !Number.isFinite(value))) {
      throw new Error('Expected one tile and finite output samples');
    }
    const { input } = oidn.planTileGrid(width, height, tileSize, 0).tiles[0];
    const layers = summarizeLayers(executionProfiles, input.width, input.height);
    const profile = summarize(executionProfiles.map(({ totalMs }) => totalMs));
    report.cases.push({ size, width, height, tileWidth: input.width, tileHeight: input.height,
      adapter, enabledFeatures, deviceLimits, runtimeInfo, timesMs, summary, profile, layers, executionProfiles, messages });
    console.log(`${size} (${input.width}x${input.height} tile): ${summary.medianMs.toFixed(3)} ms end to end, ` +
      `${profile.medianMs.toFixed(3)} ms across profiled GPU passes`);
    console.table(layers.map(({ id, medianMs, flop, tflops }) => ({
      layer: id, ms: medianMs.toFixed(3), GFLOP: flop === undefined ? null : (flop / 1e9).toFixed(3),
      TFLOPS: tflops?.toFixed(2) ?? null
    })));
  }
  const output = path.resolve(options.output);
  await mkdir(path.dirname(output), { recursive: true });
  await writeFile(output, JSON.stringify(report, null, 2) + '\n');
  console.log(`Saved ${output}`);
} finally {
  await browser?.close();
  await server.close();
}
