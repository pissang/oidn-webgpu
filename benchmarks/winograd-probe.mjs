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
const large = 'rt_hdr_calb_cnrm_large';
const sizes = { '360p': [640, 360], '540p': [960, 540], '720p': [1280, 720], '1080p': [1920, 1080], odd: [643, 363] };
const { values: options } = parseArgs({ options: {
  models: { type: 'string', default: [...standard, large].join(',') },
  sizes: { type: 'string', default: '360p,540p,720p,1080p' },
  runs: { type: 'string', default: '21' },
  output: { type: 'string', default: 'benchmarks/results/winograd-f23.json' },
  tiles: { type: 'string', default: '4' },
  chunks: { type: 'string', default: '4' },
  'output-blocks': { type: 'string', default: '8' },
  mixed: { type: 'boolean', default: false },
  'verify-only': { type: 'boolean', default: false },
  chrome: { type: 'string' },
  help: { type: 'boolean' }
} });
if (options.help) {
  console.log(`Usage: node benchmarks/winograd-probe.mjs [--models MODEL,MODEL] [--sizes 360p,540p,720p,1080p,odd]
  [--output FILE] [--runs 21] [--tiles 4] [--chunks 4] [--output-blocks 8] [--mixed] [--verify-only] [--chrome PATH]`);
  process.exit(0);
}
const selectedModels = options.models.split(',');
const selectedSizes = options.sizes.split(',');
const settings = {
  tiles: Number(options.tiles), chunkBlocks: Number(options.chunks), outputPerGroup: Number(options['output-blocks']), mixed: options.mixed
};
const runs = Number(options.runs);
if (selectedModels.some((model) => ![...standard, large].includes(model)) ||
    selectedSizes.some((size) => !(size in sizes)) || !Number.isInteger(runs) || runs < 1 ||
    ![1, 2, 4, 6, 8].includes(settings.tiles) || ![1, 2, 4, 8].includes(settings.chunkBlocks) ||
    ![2, 4, 8].includes(settings.outputPerGroup)) {
  throw new Error('Invalid model, resolution, or Winograd configuration');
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
const source = new URL('winograd-f23.js', import.meta.url);
const weights = new Map(selectedModels.map((model) => [model, `weights/${model}.tza`]));
const server = await startServer(new Map([
  ['/oidn.js', bundle],
  ['/winograd.js', fileURLToPath(source)],
  ...[...weights].map(([name, path]) => [`/weights/${name}.tza`, path])
]));
const report = {
  revision: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
  bundleSha256: hash(await readFile(bundle)), prototypeSha256: hash(await readFile(source)),
  settings, runs, warmup: 8, blockWarmup: 4, cases: []
};
const executablePath = options.chrome ?? defaultChrome();
if (!executablePath) throw new Error('Chrome/Chromium not found; pass --chrome or CHROME_PATH');

let browser;
try {
  browser = await chromium.launch({ executablePath, headless: true, args: ['--disable-dawn-features=timestamp_quantization'] });
  report.chrome = browser.version();
  for (const size of selectedSizes) for (const model of selectedModels) {
    await assertLease();
    const [width, height] = sizes[size];
    const page = await browser.newPage();
    try {
      await page.goto(server.origin);
      const result = await page.evaluate(async ({model, width, height, runs, warmup, blockWarmup, settings, verifyOnly}) => {
        const { initUNetFromBuffer, parseTZA, validateUNetModel } = await import('/oidn.js');
        const { createWinogradShader, transformWinogradWeights } = await import('/winograd.js');
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        const requested = ['maxStorageBufferBindingSize','maxBufferSize','maxComputeWorkgroupStorageSize',
          'maxComputeInvocationsPerWorkgroup','maxComputeWorkgroupsPerDimension'];
        const device = await adapter.requestDevice({
          requiredFeatures: ['shader-f16','subgroups','timestamp-query'],
          requiredLimits: Object.fromEntries(requested.map((key) => [key, adapter.limits[key]]))
        });
        const errors = [];
        device.addEventListener('uncapturederror', ({error}) => errors.push(error.message));
        const {vendor,architecture,description} = adapter.info;
        const pixels = width * height;
        const hdr = model.startsWith('rt_hdr'), aux = model.includes('alb_');
        const tza = await fetch(`/weights/${model}.tza`).then((response) => response.arrayBuffer());
        const tensors = validateUNetModel(parseTZA(tza)).convTensors;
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
          const data = device.createBuffer({size: values.byteLength,usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
          device.queue.writeBuffer(data,0,values);
          return {data, width, height};
        });
        const makeNet = async (precision) => {
          const net = await initUNetFromBuffer(tza, {device}, {precision, hdr, aux});
          await net.prepareForImage(width, height, {wholeImage: true});
          return net;
        };
        const before = await makeNet('fp16');
        const after = await makeNet('fp16');
        const execute = (net) => new Promise((done, error) => net.tileExecute({
          color: inputs[0], albedo: inputs[1], normal: inputs[2], wholeImage: true, done, error
        }));
        const [paddedWidth, paddedHeight] = [width, height].map((value) => Math.ceil(value / 16) * 16);
        const executor = after._nativeExecutor;
        // Use the usual browser tile path with one prepared activation layout.
        // Only this benchmark instance gets alternate convolution pipelines.
        const ex = executor._execution(paddedWidth, paddedHeight);
        const weights = [];
        const uniforms = [];
        const variants = new Map();
        const baselineExecutor = before._nativeExecutor;
        const layers = await Promise.all(ex.plan.plannedNodes.map(async ({node, outputShape}, index) => {
          // In particular, keep the existing upsample/concat convolution.
          if (node.op !== 'conv2d' && node.op !== 'fusedConvReluMaxPool2d') {
            return {id: node.id, op: node.op, changed: false};
          }
          const pool = node.op === 'fusedConvReluMaxPool2d';
          const conv = pool ? node.conv : node;
          const {inputChannels, outputChannels, weight, kernelHeight, kernelWidth} = tensors.get(conv.id);
          if (kernelHeight !== 3 || kernelWidth !== 3) return {id: conv.id, op: node.op, changed: false};
          const inputShape = ex.plan.valueShapes.get(node.input);
          const isFinal = node.id === ex.plan.spec.output;
          const baseline = baselineExecutor._nodePipelineSpec(node, isFinal);
          const shader = createWinogradShader({
            inputChannels, outputChannels, outputFP32: isFinal,
            relu: conv.activation === 'relu', pool, ...settings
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
          const pipeline = await pending;
          const coeffs = transformWinogradWeights(weight,inputChannels,outputChannels);
          const transformed = settings.mixed ? new Float16Array(coeffs) : coeffs;
          const weightBuffer = device.createBuffer({size: transformed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
          weights.push(weightBuffer);
          device.queue.writeBuffer(weightBuffer,0,transformed);
          const uniform = device.createBuffer({size:16,usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
          uniforms.push(uniform);
          device.queue.writeBuffer(uniform,0,new Uint32Array([inputShape.width,inputShape.height,outputShape.width,outputShape.height]));
          ex.nodePipelines[index] = pipeline;
          ex.nodeBindings[index] = device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
            entries:[ex.valueBuffers.get(node.input),weightBuffer,executor._packedConvs.get(conv.id).bias,ex.valueBuffers.get(node.id),uniform]
              .map((buffer,binding)=>({binding,resource:{buffer}}))});
          ex.nodeDispatches[index] = [Math.ceil(inputShape.width / (2 * shader.tiles)), Math.ceil(inputShape.height / 2),
            Math.ceil(outputChannels / (4 * shader.outputPerGroup))];
          return {
            id: conv.id, profileId: pool ? `${conv.id}+${node.id}` : conv.id,
            inputChannels, outputChannels, pool, op: node.op, changed: true, baselineKernel: baseline.key
          };
        }));
        if (!layers.some(({changed})=>changed)) throw new Error('No eligible convolution in the model');
        const mapped = device.createBuffer({size:pixels*16,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
        const read = async (net) => {
          const {data} = await execute(net);
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(data,0,mapped,0,pixels*16);
          device.queue.submit([encoder.finish()]);
          await mapped.mapAsync(GPUMapMode.READ);
          const result = new Float32Array(mapped.getMappedRange().slice(0));
          mapped.unmap();
          return result;
        };
        const beforeOutput = await read(before), afterOutput = await read(after);
        const fp32 = await makeNet('fp32');
        const reference = await read(fp32);
        fp32.dispose();
        mapped.destroy();
        const compare = (actual) => {
          let sum=0, max=0, maxRelative=0, nonFinite=0, alphaMismatches=0;
          for (let i=0;i<reference.length;i++) {
            const expected=reference[i], value=actual[i];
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
        const nets={before,after};
        for(let i=0;i<warmup && !verifyOnly;i++) for(const net of Object.values(nets)) await execute(net);
        if(!verifyOnly) for(const [round,order] of [['before','after','after','before'],['after','before','before','after']].entries()){
          for(const name of order){
            const net=nets[name];
            for(let i=0;i<blockWarmup;i++)await execute(net);
            const samples=[];
            for(let i=0;i<runs;i++){
              const start=performance.now();
              await execute(net);
              samples.push(performance.now()-start);
            }
            blocks.push({round,name,samples,profiles:[]});
          }
        }
        // Run separate timestamp samples in the same balanced order, after wall time has been collected.
        for(const block of blocks) for(let i=0;i<runs;i++){
          const net=nets[block.name];
          if(!net.profileNextExecution())throw new Error('Expected GPU timestamp support');
          await execute(net);
          const profile=await net.getLastExecutionProfile();
          if(!profile || profile.layers.length !== ex.plan.plannedNodes.length || profile.layers.some(({durationMs})=>!Number.isFinite(durationMs)||durationMs<0)) throw new Error('Invalid timestamps');
          block.profiles.push(Object.fromEntries(profile.layers.map(({id,durationMs})=>[id,durationMs])));
        }
        for(const net of Object.values(nets)) net.dispose();
        inputs.forEach(({data})=>data.destroy());
        [...weights,...uniforms].forEach((buffer)=>buffer.destroy());
        device.destroy();
        if(errors.length)throw new Error(errors.join('\n'));
        return {width,height,adapter:{vendor,architecture,description},hdr,aux,layers,blocks,accuracy,
          transformedWeightsBytes:weights.reduce((sum,buffer)=>sum+buffer.size,0)};
      },{model,width,height,runs,warmup:report.warmup,blockWarmup:report.blockWarmup,settings,verifyOnly:options['verify-only']});
      await assertLease();
      report.cases.push({model,size,...result});
      await writeFile(options.output,JSON.stringify(report,null,2)+'\n');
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
