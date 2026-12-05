import { readFile, writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { summarize } from './compare.mjs';

const { values: options, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    output: { type: 'string' },
    check: { type: 'boolean', default: false },
    'per-layer': { type: 'boolean', default: false },
    help: { type: 'boolean', default: false }
  }
});
if (options.help) {
  console.log(`Usage: node benchmarks/winograd-screen.mjs M4.json NVIDIA.json --output layers.json
       node benchmarks/winograd-screen.mjs --check [--per-layer] SELECTED.json`);
  process.exit(0);
}
if (options.check ? positionals.length !== 1 || options.output : positionals.length < 2 || !options.output) {
  throw new Error('Use --help for layer selection and comparison commands');
}

function samples(blocks, name, getSamples) {
  return blocks.filter((b) => b.name === name).flatMap(getSamples);
}

function median(values) {
  if (!values.length || values.some((value) => !Number.isFinite(value) || value <= 0)) {
    throw new Error('Missing or invalid timing samples');
  }
  return summarize(values).medianMs;
}

function validateBlocks({blocks}, runs) {
  const orders = ['before,after,after,before', 'after,before,before,after'];
  if (blocks.length !== 8 || orders.some((order, round) => blocks.filter((b) => b.round === round)
    .map((b) => b.name).join(',') !== order) ||
    blocks.some((b) => b.samples.length !== runs || b.profiles.length !== runs)) {
    throw new Error('Expected complete ABBA and BAAB timing and profile blocks');
  }
}

function faster({blocks}, layer) {
  const layerTimes = (b) => b.profiles.map((p) => p[layer.profileId]);
  const before = median(samples(blocks, 'before', layerTimes));
  const after = median(samples(blocks, 'after', layerTimes));
  const baselineBlocks = blocks.filter((b) => b.name === 'before').map((b) => median(layerTimes(b)));
  const noise = Math.max(...baselineBlocks) - Math.min(...baselineBlocks);
  return before - after >= Math.max(before * 0.05, noise) && [0, 1].every((round) => {
    const roundBlocks = blocks.filter((b) => b.round === round);
    return median(samples(roundBlocks, 'after', layerTimes)) < median(samples(roundBlocks, 'before', layerTimes));
  });
}

function layouts(blocks, name, field) {
  return [...new Set(samples(blocks, name, (b) => b[field] ?? []).map((entry) =>
    entry.path === 'strips' ? `strips:${entry.band}` : `tiles:${entry.tileColumns}x${entry.tileRows}`))].sort();
}

const reports = await Promise.all(positionals.map(async (file) => {
  const report = JSON.parse(await readFile(file, 'utf8'));
  if (report.runs < 21 || !report.cases.length) throw new Error('Expected at least 21 samples per block');
  for (const entry of report.cases) validateBlocks(entry, report.runs);
  return report;
}));

if (options.check) {
  const {cases, layout} = reports[0];
  const rows = cases.map(({model, size, blocks, accuracy, layers}) => {
    const [before, after] = ['before', 'after'].map((name) => summarize(samples(blocks, name, (b) => b.samples)));
    const ms = (pair, key) => pair.map((s) => s[key].toFixed(2)).join(' -> ');
    const roundMedians = [0, 1].map((round) => {
      const roundBlocks = blocks.filter((b) => b.round === round);
      return ms(['before', 'after'].map((name) => summarize(samples(roundBlocks, name, (b) => b.samples))), 'medianMs');
    });
    return {
      model, size, layers: layers.filter((l) => l.changed).length,
      'P50 ms': ms([before, after], 'medianMs'), 'P95 ms': ms([before, after], 'p95Ms'),
      'ABBA P50 ms': roundMedians[0], 'BAAB P50 ms': roundMedians[1],
      layout: `${layouts(blocks, 'before', 'layouts').join(', ')} -> ${layouts(blocks, 'after', 'layouts').join(', ')}`,
      avgerror: `${accuracy.before.avgerror.toExponential(3)} -> ${accuracy.after.avgerror.toExponential(3)}`,
      max: `${accuracy.before.max.toPrecision(4)} -> ${accuracy.after.max.toPrecision(4)}`
    };
  });
  console.table(rows);
  if (options['per-layer']) {
    for (const entry of cases) {
      const {blocks, model, size, layers} = entry;
      const control = layouts(blocks, 'before', 'profileLayouts');
      const candidate = layouts(blocks, 'after', 'profileLayouts');
      const matched = (control.length === 1 && candidate.length === 1 && control[0] === candidate[0]) ||
        (control.length === 0 && candidate.length === 0 && (layout ?? 'whole') === 'whole');
      console.log(model, size);
      console.table(layers.filter(({changed}) => changed).map((layer) => {
        const times = (b) => b.profiles.map((p) => p[layer.profileId]);
        const before = median(samples(blocks, 'before', times));
        const after = median(samples(blocks, 'after', times));
        return {
          layer: layer.profileId, 'P50 before ms': before.toFixed(3), 'P50 after ms': after.toFixed(3),
          speedup: (before / after).toFixed(3), 'clears noise': matched ? faster(entry, layer) : 'layout differs'
        };
      }));
    }
  }
} else {
  const comparable = ({settings, layout}) =>
    [settings.tiles, settings.chunkBlocks, settings.outputPerGroup, settings.mixed, layout ?? 'whole'].join('/');
  const [first] = reports;
  if (first.settings.mixed || (first.layout ?? 'whole') !== 'whole' ||
      reports.some((report) => comparable(report) !== comparable(first))) {
    throw new Error('Layer screening requires matching FP32-coefficient configurations with one whole-image tile');
  }
  const key = ({model, size}) => `${model}:${size}`;
  const byCase = reports.map((report) => new Map(report.cases.map((entry) => [key(entry), entry])));
  const plan = Object.fromEntries(first.cases.map((entry) => {
    const name = key(entry);
    const matches = byCase.map((cases) => cases.get(name));
    if (matches.some((match) => !match || match.width !== entry.width || match.height !== entry.height)) {
      throw new Error(`Missing matching case ${name}`);
    }
    const chosen = entry.layers.filter(({changed, id, inputChannels, outputChannels}) =>
      changed && id !== 'dec_conv0' && !(outputChannels === 32 && (inputChannels === 32 || inputChannels === 64)) &&
      matches.every((result) => {
        const current = result.layers.find((layer) => layer.id === id);
        return current?.changed && faster(result, current);
      })).map(({id}) => id);
    console.log(name, chosen.join(', '));
    return [name, chosen];
  }));
  if (byCase.some((cases) => cases.size !== Object.keys(plan).length)) throw new Error('Case sets differ between reports');
  await writeFile(options.output, JSON.stringify(plan, null, 2) + '\n');
}
