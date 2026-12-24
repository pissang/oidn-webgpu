import {
  loadDenoiser, loadTemporalDenoiser, type Denoiser, type TemporalDenoiser
} from '../src/main.js';

const modelType = document.querySelector<HTMLSelectElement>('#model-type')!;
const file = document.querySelector<HTMLInputElement>('#weights')!;
const scale = document.querySelector<HTMLSelectElement>('#scale')!;
const next = document.querySelector<HTMLButtonElement>('#next')!;
const reset = document.querySelector<HTMLButtonElement>('#reset')!;
const status = document.querySelector<HTMLParagraphElement>('#status')!;
const input = document.querySelector<HTMLCanvasElement>('#input')!;
const output = document.querySelector<HTMLCanvasElement>('#output')!;
const width = 160;
const height = 100;

let denoiser: Denoiser | TemporalDenoiser | undefined;
let temporal = false;
let index = 0;

function lock(busy: boolean) {
  file.disabled = busy;
  modelType.disabled = busy;
  next.disabled = busy || !denoiser;
  scale.disabled = busy || !temporal;
  reset.disabled = busy || !temporal || !denoiser;
}

async function operation(work: () => Promise<void>) {
  lock(true);
  try {
    await work();
  } catch (error) {
    status.textContent = error instanceof Error ? error.message : String(error);
  } finally {
    lock(false);
  }
}

function display(canvas: HTMLCanvasElement, rgb: Float32Array) {
  const context = canvas.getContext('2d')!;
  const pixels = context.createImageData(canvas.width, canvas.height);
  for (let i = 0; i < rgb.length / 3; ++i) {
    for (let c = 0; c < 3; ++c) {
      const v = rgb[i * 3 + c];
      pixels.data[i * 4 + c] = 255 * Math.pow(v / (1 + v), 1 / 2.2);
    }
    pixels.data[i * 4 + 3] = 255;
  }
  context.putImageData(pixels, 0, 0);
}

function frameImages(frame: number, jitter: readonly [number, number]) {
  const count = width * height;
  const color = new Float32Array(count * 3);
  const albedo = new Float32Array(count * 3);
  const specularAlbedo = new Float32Array(count * 3);
  const normal = new Float32Array(count * 3);
  const roughness = new Float32Array(count);
  const depth = new Float32Array(count);
  const motion = new Float32Array(count * 3);
  let seed = 9 + frame;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const center = 48 + 22 * Math.sin(frame * .08);
  const previous = 48 + 22 * Math.sin((frame - 1) * .08);
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      const i = y * width + x;
      const nx = (x - jitter[0] - center) / 25;
      const ny = (y - jitter[1] - 44) / 25;
      const inside = nx * nx + ny * ny < 1;
      const nz = inside ? Math.sqrt(1 - nx * nx - ny * ny) : 1;
      const floor = .09 + .15 * ((Math.floor(x / 12) + Math.floor(y / 12)) % 2);
      const base = inside ? [.85, .24, .11] : [floor * .57, floor * .76, floor];
      const light = inside ? .3 + 1.9 * Math.max(0, nz * .7 - nx * .6 - ny * .5) : .85;
      depth[i] = inside ? 2 - .2 * nz : 6;
      roughness[i] = inside ? .3 : .85;
      normal.set([inside ? nx : 0, inside ? ny : 0, nz], i * 3);
      motion[i * 3] = inside ? previous - center : 0;
      for (let c = 0; c < 3; ++c) {
        specularAlbedo[i * 3 + c] = inside ? .08 : .02;
        albedo[i * 3 + c] = base[c];
        color[i * 3 + c] = base[c] * light * (.3 + 1.4 * random());
      }
    }
  }
  return { color, albedo, diffuseAlbedo: albedo, specularAlbedo, normal, roughness, depth, motion };
}

async function render() {
  if (!denoiser) return;
  const jitter: [number, number] = temporal ? [index % 2 ? -.25 : .25, index % 3 / 3 - .33] : [0, 0];
  const images = frameImages(index, jitter);
  display(input, images.color);
  const describe = (data: Float32Array, channels = 3) => ({ data, width, height, channels });
  const views = { color: describe(images.color), albedo: describe(images.albedo), normal: describe(images.normal) };
  const destination = { data: new Float32Array(output.width * output.height * 3), width: output.width, height: output.height, channels: 3 };
  const options = { priority: 'throughput' as const, output: destination, exposure: 1 };
  const result = 'reset' in denoiser
    ? await denoiser.denoise({ ...views, diffuseAlbedo: describe(images.diffuseAlbedo), specularAlbedo: describe(images.specularAlbedo),
      roughness: describe(images.roughness, 1), depth: describe(images.depth, 1), motion: describe(images.motion) },
      { ...options, jitter, frameId: index, previousFrameId: index ? index - 1 : undefined })
    : await denoiser.denoise(views, options);
  display(output, destination.data);
  status.textContent = `${output.width} × ${output.height} · ${result.stats.durationMs.toFixed(1)} ms · frame ${index + 1}`;
  ++index;
}

async function prepare() {
  if (!denoiser) return;
  const factor = temporal ? Number(scale.value) : 1;
  output.width = Math.round(width * factor);
  output.height = Math.round(height * factor);
  const pixels = { color: { channels: 3 } };
  status.textContent = 'Preparing denoiser…';
  if ('reset' in denoiser) {
    denoiser.reset();
    await denoiser.prepareForImage(width, height, { upscale: { width: output.width, height: output.height }, pixels });
  } else await denoiser.prepareForImage(width, height, { priority: 'throughput', pixels });
  index = 0;
  await render();
}

const load = () => void operation(async () => {
  const model = file.files?.[0];
  if (!model) return;
  denoiser?.dispose();
  denoiser = undefined;
  temporal = modelType.value === 'temporal';
  const bytes = await model.arrayBuffer();
  denoiser = temporal ? await loadTemporalDenoiser(bytes, { priority: 'throughput' }) : await loadDenoiser(bytes);
  await prepare();
});
file.onchange = load;
modelType.onchange = load;
scale.onchange = () => void operation(prepare);
next.onclick = () => void operation(render);
reset.onclick = () => void operation(async () => {
  if (denoiser && 'reset' in denoiser) denoiser.reset();
  index = 0;
  await render();
});
window.addEventListener('pagehide', () => denoiser?.dispose());
