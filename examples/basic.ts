import { Denoiser, loadDenoiser } from '../src/main';

const rawCtx = (document.getElementById('raw') as HTMLCanvasElement).getContext(
  '2d'
)!;
const denoisedCtx = (
  document.getElementById('denoised') as HTMLCanvasElement
).getContext('2d')!;

let denoising: AbortController | undefined;

function denoise(rawImage: HTMLImageElement, denoiser: Denoiser) {
  denoising?.abort();
  denoising = new AbortController();

  const width = +(document.getElementById('width') as HTMLInputElement).value;
  const height = +(document.getElementById('height') as HTMLInputElement).value;

  rawCtx.canvas.width = width;
  rawCtx.canvas.height = height;
  denoisedCtx.canvas.width = width;
  denoisedCtx.canvas.height = height;

  const pattern = rawCtx.createPattern(rawImage, 'repeat');
  rawCtx.fillStyle = pattern;
  rawCtx.fillRect(0, 0, width, height);

  const rawData = rawCtx.getImageData(0, 0, width, height);
  console.time('denoising');

  denoiser
    .denoise(
      { color: rawData },
      {
        signal: denoising.signal,
        progress(_, tileData, tile) {
          denoisedCtx.putImageData(tileData!, tile.x, tile.y);
        }
      }
    )
    .then(() => console.timeEnd('denoising'))
    .catch((error) => {
      if (error.name !== 'AbortError') console.error(error);
    });
}

loadDenoiser('../weights/rt_ldr.tza').then((denoiser) => {
  const rawImage = new Image();
  rawImage.src = './test/noisy.png';
  rawImage.onload = () => {
    denoise(rawImage, denoiser);
  };

  document.getElementById('resize')!.addEventListener('click', () => {
    denoise(rawImage, denoiser);
  });
});
