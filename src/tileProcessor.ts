import {
  GPUDataProcess,
  Tile,
  hdrTransferFuncCPU,
  hdrTransferFuncInverseCPU,
  type HDRTransfer
} from './process.js';
import type { PlannedTile } from './tileScheduler.js';
import type { CPURunControl, NativeUNetExecutor } from './nativeUNet.js';
import type { WebNNUNetExecutor } from './webnnUNet.js';
import type { HDRImageData } from './UNet.js';

/** GPU inputs of one run: RGBA f32 buffers or float textures. */
export interface GPUTileInputs {
  color: GPUBuffer | GPUTexture;
  albedo?: GPUBuffer | GPUTexture;
  normal?: GPUBuffer | GPUTexture;
}

/**
 * Converts and denoises one planned tile. GPU inputs return the output
 * buffer of the whole image; CPU inputs write into the output images.
 */
export type TileExecutor = (
  inputData: Float32Array | GPUTileInputs,
  outputTileData: ImageData | HDRImageData | undefined,
  outputImageData: ImageData | HDRImageData | undefined,
  tile: PlannedTile,
  copyInput: boolean,
  width: number,
  height: number,
  isHDR: boolean,
  denoiseAlpha: boolean | undefined,
  inputScale: number,
  control?: CPURunControl
) => Promise<GPUBuffer | undefined>;

/** Input conversion, per-tile execution and output conversion for one denoiser. */
export class TileProcessor {
  private _conversion?: GPUDataProcess;

  constructor(
    private readonly _device: GPUDevice,
    private readonly _aux: boolean,
    private readonly _hdrTransfer: HDRTransfer,
    private readonly _native?: NativeUNetExecutor,
    private readonly _webnn?: WebNNUNetExecutor
  ) {}

  /** GPU input and output conversion passes, created by the first GPU tile. */
  get conversion() {
    return this._conversion;
  }

  releaseConversion() {
    this._conversion?.dispose();
    this._conversion = undefined;
  }

  /** Interleaves CPU color and auxiliary images into network channels. */
  processImageData(
    color: ImageData | HDRImageData,
    albedo: ImageData | HDRImageData | undefined,
    normal: ImageData | HDRImageData | undefined,
    isHDR: boolean
  ) {
    const rawData = color.data;
    const pixelsCount = rawData.length / 4;
    const channels = this._aux ? 9 : 3;
    const tensorData = new Float32Array(pixelsCount * channels);

    if ((albedo && !normal) || (normal && !albedo)) {
      throw new Error('Normal map and albedo map are both required');
    }
    if (albedo && normal) {
      if (
        albedo.width !== normal.width ||
        albedo.height !== normal.height ||
        color.width !== albedo.width ||
        color.height !== albedo.height
      ) {
        throw new Error('Image size mismatch');
      }
    }

    const albedoData = albedo?.data;
    const normalData = normal?.data;
    // Each guide can be an 8-bit image or normalized float RGBA,
    // independently of the color image's HDR setting and the other guide.
    const albedoDivisor = albedoData instanceof Float32Array ? 1 : 255;
    const normalDivisor = normalData instanceof Float32Array ? 1 : 255;
    for (let i = 0; i < rawData.length; i += 4) {
      const i2 = (i / 4) * channels;

      for (let c = 0; c < 3; c++) {
        if (isHDR) {
          tensorData[i2 + c] = rawData[i + c];
        } else {
          tensorData[i2 + c] = rawData[i + c] / 255;
        }
        if (albedoData) {
          tensorData[i2 + c + 3] = albedoData[i + c] / albedoDivisor;
        }
        if (normalData) {
          tensorData[i2 + c + 6] = normalData[i + c] / normalDivisor;
        }
      }
    }

    return tensorData;
  }

  private _processCPUTile(
    data: Float32Array,
    channels: number,
    srcTile: Tile,
    width: number,
    height: number,
    isHDR: boolean,
    inputScale: number
  ) {
    // The planner keeps the tile origin in the image and pads on the right or bottom.
    const validWidth = Math.min(srcTile.width, width - srcTile.x);
    const validHeight = Math.min(srcTile.height, height - srcTile.y);
    const rowLength = validWidth * channels;
    let tileData = new Float32Array(rowLength * validHeight);
    for (let y = 0; y < validHeight; y++) {
      const start = ((y + srcTile.y) * width + srcTile.x) * channels;
      tileData.set(data.subarray(start, start + rowLength), y * rowLength);
    }

    if (isHDR) {
      tileData = hdrTransferFuncCPU({
        data: tileData,
        channels,
        inputScale,
        transfer: this._hdrTransfer
      });
    }

    if (validWidth !== srcTile.width || validHeight !== srcTile.height) {
      const stride = srcTile.width * channels;
      const padded = new Float32Array(stride * srcTile.height);
      for (let y = 0; y < validHeight; y++) {
        const start = y * rowLength;
        padded.set(tileData.subarray(start, start + rowLength), y * stride);
      }
      tileData = padded;
    }
    return tileData;
  }

  private _writeTile(
    imageData: ImageData | HDRImageData,
    srcTile: Tile,
    dstTile: Tile,
    srcTileData: Float32Array,
    srcWidth: number,
    isHDR: boolean
  ) {
    const { data: outImageData, width } = imageData;
    const dx = dstTile.x - srcTile.x;
    const dy = dstTile.y - srcTile.y;
    for (let y = 0; y < dstTile.height; y++) {
      for (let x = 0; x < dstTile.width; x++) {
        const i1 = ((y + dy) * srcWidth + x + dx) * 3;
        const i2 = ((y + dstTile.y) * width + (x + dstTile.x)) * 4;

        for (let c = 0; c < 3; c++) {
          if (isHDR) {
            outImageData[i2 + c] = srcTileData[i1 + c];
          } else {
            outImageData[i2 + c] = Math.min(
              Math.max(srcTileData[i1 + c] * 255, 0),
              255
            );
          }
        }
        imageData.data[i2 + 3] = isHDR ? 1 : 255;
      }
    }
  }

  readonly executeTile: TileExecutor = async (
    inputData,
    outputTileData,
    outputImageData,
    tile,
    copyInput,
    width,
    height,
    isHDR,
    denoiseAlpha,
    inputScale,
    control
  ) => {
    const channels = this._aux ? 9 : 3;
    const srcTile = new Tile(
      tile.input.x,
      tile.input.y,
      tile.input.width,
      tile.input.height
    );
    const dstTile = new Tile(
      tile.output.x,
      tile.output.y,
      tile.output.width,
      tile.output.height
    );
    const srcTileWidth = srcTile.width;
    const srcTileHeight = srcTile.height;

    const device = this._device;

    if (!(inputData instanceof Float32Array)) {
      const dataProcessGPU = this._conversion ??= new GPUDataProcess(
        device,
        isHDR,
        this._hdrTransfer
      );
      const nativeExecutor = this._native;
      const encoder = nativeExecutor ? device.createCommandEncoder({ label: 'oidn/tile' }) : undefined;
      const { color, albedo, normal } = inputData;
      dataProcessGPU.setImageSize(width, height);
      dataProcessGPU.setInputScale(isHDR ? inputScale : 1);
      dataProcessGPU.setInputTile(srcTile);
      if (copyInput) {
        // Initialize the areas that later tiles will replace.
        dataProcessGPU.copyInputDataToOutput(color, encoder);
      }

      let inputBuffers: GPUBuffer[] | undefined;
      if (nativeExecutor && encoder && color instanceof GPUBuffer &&
          (!this._aux || (albedo instanceof GPUBuffer && normal instanceof GPUBuffer))) {
        dataProcessGPU.forwardPacked(
          encoder,
          this._aux ? [color, albedo as GPUBuffer, normal as GPUBuffer] : [color],
          nativeExecutor.packedInputBuffer(srcTileWidth, srcTileHeight) as unknown as GPUBuffer,
          nativeExecutor.precision,
          width,
          height,
          srcTile,
          denoiseAlpha
        );
      } else {
        const processed = dataProcessGPU.forward(
          width, height, srcTile, color,
          this._aux ? albedo : undefined,
          this._aux ? normal : undefined,
          denoiseAlpha,
          encoder
        );
        inputBuffers = this._aux
          ? [processed.color, processed.albedo!, processed.normal!]
          : [processed.color];
      }

      if (nativeExecutor && encoder) {
        dataProcessGPU.setOutputTile(dstTile, srcTile);
        return nativeExecutor.executeTile(
          encoder, inputBuffers, srcTileWidth, srcTileHeight,
          (networkOutput) => dataProcessGPU.inverse(networkOutput, color, encoder)
        );
      }

      const networkOutput = await this._webnn!.execute(inputBuffers!, srcTileWidth, srcTileHeight);
      dataProcessGPU.setOutputTile(dstTile, srcTile);
      return dataProcessGPU.inverse(networkOutput, color);
    }

    const tileData = this._processCPUTile(inputData, channels, srcTile, width, height, isHDR, inputScale);
    let denoisedData = await (this._webnn
      ? this._webnn.executeCPU(tileData, srcTileWidth, srcTileHeight)
      : this._native!.executeCPU(tileData, srcTileWidth, srcTileHeight, control));
    if (isHDR) {
      denoisedData = hdrTransferFuncInverseCPU({
        data: denoisedData,
        channels: 3,
        inputScale,
        transfer: this._hdrTransfer
      });
    }

    this._writeTile(
      outputImageData!,
      srcTile,
      dstTile,
      denoisedData,
      srcTile.width,
      isHDR
    );

    for (let y = 0; y < dstTile.height; y++) {
      for (let x = 0; x < dstTile.width; x++) {
        const i1 = (y * dstTile.width + x) * 4;
        const i2 = ((y + dstTile.y) * width + (x + dstTile.x)) * 4;
        for (let c = 0; c < 4; c++) {
          outputTileData!.data[i1 + c] = outputImageData!.data[i2 + c];
        }
      }
    }
    return undefined;
  };

  dispose() {
    this.releaseConversion();
  }
}
