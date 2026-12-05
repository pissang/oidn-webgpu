import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { execFileSync } from 'node:child_process';
import { chromium } from 'playwright-core';
import { defaultChrome, startServer, summarize } from './compare.mjs';

const standard = ['rt_hdr', 'rt_ldr', 'rt_hdr_alb_nrm', 'rt_ldr_alb_nrm', 'rt_hdr_calb_cnrm'];
const small = 'rt_hdr_alb_nrm_small';
const large = 'rt_hdr_calb_cnrm_large';
const sizes = { '360p': [640, 360], '540p': [960, 540], '720p': [1280, 720], '1080p': [1920, 1080], '1440p': [2560, 1440], '4k': [3840, 2160], odd: [643, 363] };
const { values: options } = parseArgs({ options: {
  models: { type: 'string', default: [...standard, large].join(',') },
  sizes: { type: 'string', default: '360p,540p,720p,1080p' },
  runs: { type: 'string', default: '21' },
  layout: { type: 'string', default: 'whole' },
  output: { type: 'string', default: 'benchmarks/results/winograd-f23.json' },
  'reference-tile': { type: 'string' },
  tiles: { type: 'string', default: '4' },
  chunks: { type: 'string', default: '4' },
  'output-blocks': { type: 'string', default: '8' },
  mixed: { type: 'boolean', default: false },
  'layer-plan': { type: 'string' },
  'require-vendor': { type: 'string' },
  headed: { type: 'boolean', default: false },
  'verify-only': { type: 'boolean', default: false },
  chrome: { type: 'string' },
  help: { type: 'boolean' }
} });
if (options.help) {
  console.log(`Usage: node benchmarks/winograd-probe.mjs [--models MODEL,MODEL] [--sizes 360p,540p,720p,1080p,1440p,4k,odd]
  [--layout whole|default] [--output FILE] [--runs 21] [--tiles 4] [--chunks 4] [--output-blocks 8] [--mixed]
  [--layer-plan FILE] [--require-vendor nvidia] [--verify-only] [--headed] [--chrome PATH] [--reference-tile PIXELS]
  Layer plans map MODEL:SIZE to arrays of convolution IDs. An empty array keeps the baseline kernels.`);
  process.exit(0);
}
const selectedModels = options.models.split(',');
const selectedSizes = options.sizes.split(',');
const settings = {
  tiles: Number(options.tiles), chunkBlocks: Number(options.chunks), outputPerGroup: Number(options['output-blocks']), mixed: options.mixed
};
const runs = Number(options.runs);
const referenceTile = options['reference-tile'] === undefined ? undefined : Number(options['reference-tile']);
if (selectedModels.some((model) => ![...standard, small, large].includes(model)) ||
    selectedSizes.some((size) => !(size in sizes)) || !['whole', 'default'].includes(options.layout) || !Number.isInteger(runs) || runs < 1 ||
    ![1, 2, 4, 6, 8].includes(settings.tiles) || ![1, 2, 4, 8].includes(settings.chunkBlocks) ||
    ![2, 4, 8].includes(settings.outputPerGroup) ||
    (referenceTile !== undefined && (!Number.isInteger(referenceTile) || referenceTile < 16))) {
  throw new Error('Invalid model, resolution, or Winograd configuration');
}
const layerPlan = options['layer-plan'] ? JSON.parse(await readFile(options['layer-plan'], 'utf8')) : undefined;
if (layerPlan !== undefined) {
  for (const size of selectedSizes) for (const model of selectedModels) {
    const key = `${model}:${size}`;
    const selected = layerPlan?.[key];
    if (!Array.isArray(selected) || selected.some((id) => typeof id !== 'string') || new Set(selected).size !== selected.length) {
      throw new Error(`Expected an array of unique convolution IDs for ${key}`);
    }
  }
}

const lease = process.env.OIDN_BENCH_LOCK_PID;
async function assertLease() {
  if (!lease) return;
  process.kill(Number(lease), 0);
  const lock = process.env.OIDN_BENCH_LOCK_PATH ?? join(homedir(), '.codex', 'experiments', 'gpu.lock');
  const actual = await readFile(join(lock, 'pid'), 'utf8');
  if (actual.trim() !== lease) throw new Error('GPU lock ownership changed during the run');
}
await assertLease();
await mkdir(dirname(options.output), { recursive: true });

const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
const bundle = process.env.OIDN_WINOGRAD_BUNDLE ?? 'dist/oidn.js';
const source = new URL('../lib/winograd.js', import.meta.url);
const weights = new Map(selectedModels.map((model) => [model, `weights/${model}.tza`]));
const server = await startServer(new Map([
  ['/oidn.js', bundle],
  ['/winograd.js', fileURLToPath(source)],
  ...[...weights].map(([name, path]) => [`/weights/${name}.tza`, path])
]));
const report = {
  revision: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
  bundleSha256: hash(await readFile(bundle)), prototypeSha256: hash(await readFile(source)),
  settings, layout: options.layout, runs, warmup: 8, blockWarmup: 4, layerPlan,
  requiredVendor: options['require-vendor'], headed: options.headed, cases: []
};
const executablePath = options.chrome ?? defaultChrome();
if (!executablePath) throw new Error('Chrome/Chromium not found; pass --chrome or CHROME_PATH');

let browser;
try {
  browser = await chromium.launch({ executablePath, headless: !options.headed, args: ['--disable-dawn-features=timestamp_quantization'] });
  report.chrome = browser.version();
  for (const size of selectedSizes) for (const model of selectedModels) {
    await assertLease();
    const [width, height] = sizes[size];
    const page = await browser.newPage();
    try {
      await page.goto(server.origin);
      const result = await page.evaluate(async ({model, width, height, runs, warmup, blockWarmup, settings, verifyOnly, requiredVendor, selectedLayers, layout, referenceTile}) => {
        const { initUNetFromBuffer, parseTZA, validateUNetModel } = await import('/oidn.js');
        const { createWinogradShader, transformWinogradWeights } = await import('/winograd.js');
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) throw new Error('No WebGPU adapter');
        const {vendor, architecture, description, device: deviceID, isFallbackAdapter} = adapter.info;
        const actualVendor = vendor.toLowerCase().replace(/^0x/, '');
        const expectedVendor = requiredVendor?.toLowerCase();
        if (isFallbackAdapter || (expectedVendor && actualVendor !== expectedVendor &&
            !(expectedVendor === 'nvidia' && actualVendor === '10de'))) {
          throw new Error(`Unexpected WebGPU adapter: ${JSON.stringify({vendor, architecture, description, deviceID, isFallbackAdapter})}`);
        }
        const requested = ['maxStorageBufferBindingSize','maxBufferSize','maxComputeWorkgroupStorageSize',
          'maxComputeInvocationsPerWorkgroup','maxComputeWorkgroupsPerDimension'];
        const device = await adapter.requestDevice({
          requiredFeatures: ['shader-f16','subgroups','timestamp-query'],
          requiredLimits: Object.fromEntries(requested.map((key) => [key, adapter.limits[key]]))
        });
        const errors = [];
        device.addEventListener('uncapturederror', ({error}) => errors.push(error.message));
        const limits = Object.fromEntries(requested.map((key) => [key, device.limits[key]]));
        const pixels = width * height;
        const hdr = model.startsWith('rt_hdr'), aux = model.includes('alb_');
        const tza = await fetch(`/weights/${model}.tza`).then((response) => response.arrayBuffer());
        const tensors = validateUNetModel(parseTZA(tza)).convTensors;
        const wholeImage = layout === 'whole' ? true : undefined;
        const makeNet = (precision, extra = {}) => initUNetFromBuffer(tza, {device}, {precision, hdr, aux, ...extra});
        const before = await makeNet('fp16');
        const reference = await makeNet('fp32', referenceTile === undefined ? {} : {maxTileSize: referenceTile, dynamicTile: false});
        const checkWhole = (net) => {
          const shape = (n) => Math.ceil(n / 16) * 16;
          return net._nativeExecutor.tileFootprint(shape(width), shape(height));
        };
        const coverage = {fp16: checkWhole(before), fp32: checkWhole(reference)};
        const fits = (footprint) => footprint.largestStorageBuffer <= Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) &&
          footprint.maxWorkgroups <= limits.maxComputeWorkgroupsPerDimension;
        if ((wholeImage && !fits(coverage.fp16)) || (referenceTile === undefined && !fits(coverage.fp32))) {
          before.dispose(); reference.dispose(); device.destroy();
          return {width, height, adapter:{vendor,architecture,description,deviceID,isFallbackAdapter}, limits, coverage,
            skipped: wholeImage && !fits(coverage.fp16) ? 'FP16 whole-image layout exceeds device limits' : 'FP32 whole-image reference exceeds device limits'};
        }
        let seed = 73939133;
        const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2**32;
        const inputs = Array.from({length: aux ? 3 : 1}, (_, kind) => {
          const values = new Float32Array(pixels * 4);
          for (let i = 0; i < pixels; i++) {
            const x = i % width / width, y = Math.floor(i / width) / height;
            for (let c = 0; c < 3; c++) {
              values[4*i+c] = kind === 0 ? (0.15 + 0.85 * random()) * (hdr ? Math.exp(7*(x+y-1)) : 1)
                : kind === 1 ? 0.15 + 0.85 * random() : 0.5 + 0.5 * Math.sin(20*x+12*y*(c+1));
            }
            values[4*i+3] = random();
          }
          const data = device.createBuffer({size: values.byteLength,usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST});
          device.queue.writeBuffer(data,0,values);
          return {data, width, height};
        });
        const after = await makeNet('fp16');
        await before.prepareForImage(width, height, {wholeImage});
        await after.prepareForImage(width, height, {wholeImage});
        const execute = (net, whole = wholeImage) => new Promise((done, error) => net.tileExecute({
          color: inputs[0], albedo: inputs[1], normal: inputs[2], wholeImage: whole, done, error
        }));
        const executor = after._nativeExecutor;
        const baselineExecutor = before._nativeExecutor;
        const {plan} = executor._executionCache.values().next().value;
        const weights = [];
        const variants = new Map();
        const candidates = new Map();
        const layers = await Promise.all(plan.plannedNodes.map(async ({node}) => {
          // Keep the existing upsample/concat convolution. Only same-padded
          // 3x3 convolutions with a single input have a Winograd candidate.
          if (node.op !== 'conv2d' && node.op !== 'fusedConvReluMaxPool2d') {
            return {id: node.id, op: node.op, changed: false};
          }
          const pool = node.op === 'fusedConvReluMaxPool2d';
          const conv = pool ? node.conv : node;
          const {inputChannels, outputChannels, weight, kernelHeight, kernelWidth} = tensors.get(conv.id);
          const isFinal = node.id === plan.spec.output;
          const baseline = baselineExecutor._nodePipelineSpec(node, isFinal);
          const profileId = pool ? `${conv.id}+${node.id}` : conv.id;
          const layer = {id: conv.id, profileId, inputChannels, outputChannels, pool, op: node.op, baselineKernel: baseline.key};
          if (kernelHeight !== 3 || kernelWidth !== 3 || (selectedLayers && !selectedLayers.includes(conv.id))) {
            return {...layer, changed: false};
          }
          const compile = async (strips) => {
            const shader = createWinogradShader({
              inputChannels, outputChannels, outputFP32: isFinal, relu: conv.activation === 'relu', pool, strips, ...settings
            });
            let pending = variants.get(shader.code);
            if (!pending) {
              const module = device.createShaderModule({label: `oidn/winograd/${conv.id}`, code: shader.code});
              pending = (async () => {
                const { messages } = await module.getCompilationInfo();
                const failures = messages.filter(({type}) => type === 'error');
                if (failures.length) throw new Error(failures.map(m => `WGSL ${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
                return device.createComputePipelineAsync({layout: 'auto', compute: {module, entryPoint:'main'}});
              })();
              variants.set(shader.code, pending);
            }
            return {...shader, pipeline: await pending};
          };
          const tile = await compile(false);
          const strips = layout === 'default' ? await compile(true) : undefined;
          const coeffs = transformWinogradWeights(weight, inputChannels, outputChannels);
          const transformed = settings.mixed ? new Float16Array(coeffs) : coeffs;
          const weightBuffer = device.createBuffer({size: transformed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
          weights.push(weightBuffer);
          device.queue.writeBuffer(weightBuffer, 0, transformed);
          candidates.set(node.id, {tile, strips, weights: weightBuffer, bias: executor._packedConvs.get(conv.id).bias, pool, outputChannels});
          return {...layer, changed: true};
        }));
        if (selectedLayers ? layers.filter(({changed}) => changed).length !== selectedLayers.length : !layers.some(({changed}) => changed)) {
          throw new Error('Layer selection contains a convolution that is unavailable in this execution');
        }
        if (model === 'rt_hdr_alb_nrm_small' && !layers.some(({baselineKernel}) => baselineKernel?.startsWith('conv-spatial-quad/'))) {
          throw new Error('Expected the Small spatial-quad baseline');
        }

        const makeUniform = (words) => {
          const data = new Uint32Array(Math.ceil(words.length / 4) * 4);
          data.set(words);
          const buffer = device.createBuffer({size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
          device.queue.writeBuffer(buffer, 0, data);
          return buffer;
        };
        const bindings = (pipeline, resources) => device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: resources.map((resource, binding) => ({binding, resource}))
        });
        const dimensions = ({width, height}, {width: outWidth, height: outHeight}) => [width, height, outWidth, outHeight];
        const dispatch = (shader, candidate, width, rows) => [
          Math.ceil(width / (2 * shader.tiles)), candidate.pool ? rows : Math.ceil(rows / 2),
          Math.ceil(candidate.outputChannels / (4 * shader.outputPerGroup))
        ];
        const patchedTiles = new WeakSet();
        const originalExecution = executor._execution.bind(executor);
        executor._execution = (width, height) => {
          const ex = originalExecution(width, height);
          if (patchedTiles.has(ex)) return ex;
          for (const [index, {node, outputShape}] of ex.plan.plannedNodes.entries()) {
            const candidate = candidates.get(node.id);
            if (!candidate) continue;
            const inputShape = ex.plan.valueShapes.get(node.input);
            const uniform = makeUniform(dimensions(inputShape, outputShape));
            ex.ownedBuffers.push(executor._resources.track('gpu-buffer', uniform));
            ex.nodePipelines[index] = candidate.tile.pipeline;
            ex.nodeBindings[index] = bindings(candidate.tile.pipeline, [
              ex.valueBuffers.get(node.input), candidate.weights, candidate.bias, ex.valueBuffers.get(node.id), uniform
            ].map((buffer) => ({buffer})));
            ex.nodeDispatches[index] = dispatch(candidate.tile, candidate, inputShape.width, outputShape.height);
          }
          patchedTiles.add(ex);
          return ex;
        };
        if (layout === 'default') {
          const originalPrepare = executor.prepareLayered.bind(executor);
          const patchedStrips = new WeakSet();
          const patch = (layered) => {
            if (!layered || patchedStrips.has(layered)) return layered;
            const uniforms = [];
            const originalDispose = layered.dispose.bind(layered);
            layered.dispose = () => {
              originalDispose();
              for (const uniform of uniforms) uniform.destroy();
            };
            for (const task of layered._jobs) {
              const {job} = task.spec;
              const candidate = candidates.get(job.node?.node.id);
              if (!candidate) continue;
              const {node, outputShape} = job.node;
              const inputShape = layered.plan.image.valueShapes.get(node.input);
              const {start, end} = job.rows;
              const [input] = job.inputs;
              const uniform = makeUniform([
                ...dimensions(inputShape, outputShape), start, end, input.origin, input.ring, job.output.origin, job.output.ring
              ]);
              uniforms.push(uniform);
              task.pipeline = candidate.strips.pipeline;
              task.group = bindings(task.pipeline, [
                task.inputs[0].resource, {buffer: candidate.weights}, {buffer: candidate.bias},
                task.inputs[3].resource, {buffer: uniform}
              ]);
              task.spec.groups = dispatch(candidate.strips, candidate, inputShape.width, end - start);
            }
            patchedStrips.add(layered);
            return layered;
          };
          executor.prepareLayered = (...args) => {
            const workspace = originalPrepare(...args);
            return workspace instanceof Promise ? workspace.then(patch) : patch(workspace);
          };
        }
        const mapped = device.createBuffer({size:pixels*16,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
        const read = async (net, whole) => {
          const {data} = await execute(net, whole);
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(data,0,mapped,0,pixels*16);
          device.queue.submit([encoder.finish()]);
          await mapped.mapAsync(GPUMapMode.READ);
          const result = new Float32Array(mapped.getMappedRange().slice(0));
          mapped.unmap();
          return result;
        };
        const nets={before,after};
        const executionLayout = (net) => {
          const {tileColumns, tileRows, tileCount} = net.getRuntimeInfo().lastExecution;
          const band = net._nativeExecutor._layered?.plan.band;
          return {path: band ? 'strips' : 'tiles', tileColumns, tileRows, tileCount, band};
        };
        for(let i=0;i<warmup && !verifyOnly;i++) for(const net of Object.values(nets)) await execute(net);
        const beforeOutput = await read(before), afterOutput = await read(after);
        const accuracyLayouts = {before: executionLayout(before), after: executionLayout(after)};
        const stripJobs = after._nativeExecutor._layered?.plan.jobs;
        const stripGeometry = stripJobs && Object.fromEntries(layers.filter(({changed}) => changed).map((layer) => [
          layer.id, stripJobs.filter(({node}) => (node?.node.conv?.id ?? node?.node.id) === layer.id).map(({rows, node}) => ({
            start: rows.start, end: rows.end, width: node.outputShape.width, height: node.outputShape.height
          }))
        ]));
        const referenceWhole = referenceTile === undefined;
        await reference.prepareForImage(width, height, {wholeImage: referenceWhole});
        const referenceOutput = await read(reference, referenceWhole);
        reference.dispose();
        mapped.destroy();
        if (errors.length) throw new Error(errors.join('\n'));
        const compare = (actual) => {
          let sum=0, max=0, maxRelative=0, nonFinite=0, alphaMismatches=0;
          for (let i=0;i<referenceOutput.length;i++) {
            const expected=referenceOutput[i], value=actual[i];
            if(i%4===3) {if(expected!==value) alphaMismatches++; continue;}
            const delta=Math.abs(value-expected);
            if(!Number.isFinite(delta)){nonFinite++;continue;}
            const relative=delta/(Math.abs(expected)+Math.abs(value)+0.01);
            sum+=relative;max=Math.max(max,delta);maxRelative=Math.max(maxRelative,relative);
          }
          return {avgerror:sum/(pixels*3),max,maxRelative,nonFinite,alphaMismatches};
        };
        const accuracy={before:compare(beforeOutput),after:compare(afterOutput)};
        if(Object.values(accuracy).some(({nonFinite, alphaMismatches})=>nonFinite||alphaMismatches)) {
          throw new Error(JSON.stringify(accuracy));
        }
        const blocks=[];
        if(!verifyOnly) for(const [round,order] of [['before','after','after','before'],['after','before','before','after']].entries()){
          for(const name of order){
            const net=nets[name];
            for(let i=0;i<blockWarmup;i++)await execute(net);
            const samples=[], layouts=[];
            for(let i=0;i<runs;i++){
              const start=performance.now();
              await execute(net);
              samples.push(performance.now()-start);
              layouts.push(executionLayout(net));
            }
            blocks.push({round,name,samples,layouts,profiles:[],profileLayouts:[]});
          }
        }
        // Run separate timestamp samples in the same balanced order, after wall time has been collected.
        for(const block of blocks) for(let i=0;i<runs;i++){
          const net=nets[block.name];
          if(!net.profileNextExecution())throw new Error('Expected GPU timestamp support');
          await execute(net);
          const profile=await net.getLastExecutionProfile();
          if(!profile || profile.layers.length !== plan.plannedNodes.length || profile.layers.some(({durationMs})=>!Number.isFinite(durationMs)||durationMs<0)) throw new Error('Invalid timestamps');
          block.profiles.push(Object.fromEntries(profile.layers.map(({id,durationMs})=>[id,durationMs])));
          block.profileLayouts.push(executionLayout(net));
        }
        for(const net of Object.values(nets)) net.dispose();
        inputs.forEach(({data})=>data.destroy());
        weights.forEach((buffer)=>buffer.destroy());
        device.destroy();
        if(errors.length)throw new Error(errors.join('\n'));
        return {width,height,adapter:{vendor,architecture,description,deviceID,isFallbackAdapter},limits,coverage,referenceTile,hdr,aux,layers,blocks,accuracy,accuracyLayouts,stripGeometry,
          transformedWeightsBytes:weights.reduce((sum,buffer)=>sum+buffer.size,0)};
      },{model,width,height,runs,warmup:report.warmup,blockWarmup:report.blockWarmup,settings,verifyOnly:options['verify-only'],
        requiredVendor:options['require-vendor'],layout:options.layout,referenceTile,selectedLayers:layerPlan?.[`${model}:${size}`]});
      await assertLease();
      report.cases.push({model,size,...result});
      await writeFile(options.output,JSON.stringify(report,null,2)+'\n');
      if (result.skipped) {
        console.log(model,size,result.skipped,JSON.stringify(result.coverage));
        continue;
      }
      const wall = Object.fromEntries(['before','after'].map((name)=>[name,result.blocks.length ?
        summarize(result.blocks.filter((block)=>block.name===name).flatMap(({samples})=>samples)).medianMs : null]));
      console.log(model,size,JSON.stringify({wall,accuracy:result.accuracy,eligible:result.layers.filter(({changed})=>changed).length}));
    } finally {
      await page.close();
    }
  }
} finally {
  await browser?.close();
  await server.close();
}
