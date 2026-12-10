import { WORKGROUP_SIZE, WGPUComputePass } from './WGPUComputePass.js';
import {
  hdrForwardWGSL,
  hdrInverseWGSL,
  hdrTransferFuncCPU,
  hdrTransferFuncInverseCPU,
  type HDRTransfer
} from './hdrTransfer.js';
import { sanitizeWGSL } from './sanitize.js';
import type { NativeUNetPrecision } from './nativeUNet.js';
export { avgLogLum, hdrTransferFuncCPU, hdrTransferFuncInverseCPU } from './hdrTransfer.js';
export type { HDRTransfer } from './hdrTransfer.js';

export class Tile {
  constructor(
    public x: number,
    public y: number,
    public width: number,
    public height: number
  ) {}
}

function colorInputCode(isHDR: boolean, denoiseAlpha: boolean, inputScale: string) {
  if (denoiseAlpha) {
    // Invert alpha before denoising to avoid darkening antialiased edges.
    return 'let color = sanitize(vec3f(1.0 - col.a), 0.0, 1.0);';
  }
  if (isHDR) {
    return `let scaled = sanitize(col.rgb * ${inputScale}, 0.0, FLT_MAX);
let color = vec3f(HDRForward(scaled.r), HDRForward(scaled.g), HDRForward(scaled.b));`;
  }
  return 'let color = sanitize(col.rgb, 0.0, 1.0);';
}


function colorOutputCode(isHDR: boolean, denoiseAlpha: boolean) {
  return /* wgsl */ `
// The network output may contain negative values or NaNs.
let denoised = sanitize(col.rgb, 0.0, ${isHDR && !denoiseAlpha ? 'FLT_MAX' : '1.0'});
if (${denoiseAlpha}) {
  out_color[outIdx] = vec4f(raw.rgb, 1.0 - denoised.r);
}
else if (${isHDR}) {
  out_color[outIdx] = vec4f(
    vec3f(HDRInverse(denoised.r), HDRInverse(denoised.g), HDRInverse(denoised.b)) / inputScale,
    // Pick the alpha
    raw.a
  );
}
else {
  out_color[outIdx] = vec4f(denoised, raw.a);
}
`;
}

export function createLayeredOutputShader(isHDR: boolean, transfer: HDRTransfer, denoiseAlpha = false) {
  return /* wgsl */ `
${hdrInverseWGSL(transfer)}
${sanitizeWGSL}
struct Params {
  width: u32, networkWidth: u32, firstRow: u32, rows: u32, sourceRow: u32, inputScale: f32,
  outputX: u32, sourceX: u32, outputWidth: u32,
}
@group(0) @binding(0) var<storage, read> in_color: array<vec4f>;
@group(0) @binding(1) var<storage, read> in_raw: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> out_color: array<vec4f>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.outputWidth || gid.y >= params.rows) { return; }
  let row = gid.y + params.firstRow;
  let x = gid.x + params.outputX;
  let inIdx = (row - params.sourceRow) * params.networkWidth + x - params.sourceX;
  let outIdx = row * params.width + x;
  let col = in_color[inIdx];
  let raw = in_raw[outIdx];
  let inputScale = params.inputScale;
  ${colorOutputCode(isHDR, denoiseAlpha)}
}
`;
}

export function createPackedInputShader(
  precision: NativeUNetPrecision,
  sourceCount: number,
  isHDR: boolean,
  transfer: HDRTransfer,
  denoiseAlpha = false
) {
  const names = ['color', 'albedo', 'normal'].slice(0, sourceCount);
  const channels = names.flatMap((name) => ['r', 'g', 'b'].map((channel) => `${name}.${channel}`));
  const blocks = Math.ceil(channels.length / 4);
  const type = precision === 'fp16' ? 'vec4<f16>' : 'vec4f';
  return /* wgsl */ `
${precision === 'fp16' ? 'enable f16;' : ''}
${hdrForwardWGSL(transfer)}
${sanitizeWGSL}
struct Params {
  imageSize: vec2i,
  tileSize: vec2i,
  tileOffset: vec2i,
  inputScale: f32,
}
${names.map((name, binding) =>
  `@group(0) @binding(${binding}) var<storage, read> in_${name}: array<vec4f>;`
).join('\n')}
@group(0) @binding(${names.length}) var<storage, read_write> outData: array<${type}>;
@group(0) @binding(${names.length + 1}) var<uniform> params: Params;

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let xy = vec2i(gid.xy);
  if (any(xy >= params.tileSize)) { return; }
  let outIdx = (xy.y * params.tileSize.x + xy.x) * ${blocks};
  let position = xy + params.tileOffset;
  if (any(position < vec2i(0)) || any(position >= params.imageSize)) {
${Array.from({ length: blocks }, (_, block) => `outData[outIdx + ${block}] = ${type}(0.0);`).join('\n    ')}
return;
  }
  let inIdx = position.y * params.imageSize.x + position.x;
  let col = in_color[inIdx];
  ${colorInputCode(isHDR, denoiseAlpha, 'params.inputScale')}
  ${names.slice(1).map((name) => `let ${name} = sanitize(in_${name}[inIdx].rgb, 0.0, 1.0);`).join('\n  ')}
  ${Array.from({ length: blocks }, (_, block) => {
const lanes = [0, 1, 2, 3].map((lane) => channels[block * 4 + lane] ?? '0.0');
return `outData[outIdx + ${block}] = ${type}(vec4f(${lanes.join(', ')}));`;
  }).join('\n  ')}
}`;
}

/** Size of the packed input shader's `Params`: three vec2i and an f32, padded to 8 bytes. */
const PACKED_INPUT_PARAMS_BYTES = 32;

export class GPUDataProcess {
  private _inputPassAux;
  private _inputPassColor;
  private _outputPass;
  private _copyPass;
  private _packedInputPipelines = new Map<string, GPUComputePipeline>();
  private _packedInputUniform?: GPUBuffer;
  private _inputScale = 1;

  private _isInputTexture?: boolean;
  private _denoiseAlpha?: boolean;

  constructor(
    private _device: GPUDevice,
    private _isHDR: boolean,
    private _hdrTransfer: HDRTransfer = 'pu'
  ) {
    const commonUniforms = [
      {
        label: 'inputScale',
        type: 'f32',
        data: new Float32Array([1])
      },
      {
        label: 'inputSize',
        type: 'vec2i',
        data: new Int32Array(2)
      },
      {
        label: 'outputSize',
        type: 'vec2i',
        data: new Int32Array(2)
      },
      {
        label: 'inputOffset',
        type: 'vec2i',
        data: new Int32Array(2)
      }
    ];
    this._inputPassAux = new WGPUComputePass('inputPassAux', this._device, {
      inputs: ['color', 'albedo', 'normal'],
      outputs: ['color', 'albedo', 'normal'],
      uniforms: commonUniforms,
      csDefine: '',
      csMain: ``
    });
    this._inputPassColor = new WGPUComputePass('inputPassColor', this._device, {
      inputs: ['color'],
      outputs: ['color'],
      uniforms: commonUniforms,
      csDefine: '',
      csMain: ``
    });
    this._outputPass = new WGPUComputePass('outputPass', this._device, {
      inputs: ['color', 'raw'],
      outputs: ['color'],
      uniforms: [
        {
          label: 'inputScale',
          type: 'f32',
          data: new Float32Array([1])
        },
        {
          label: 'inputSize',
          type: 'vec2i',
          data: new Int32Array(2)
        },
        {
          label: 'outputSize',
          type: 'vec2i',
          data: new Int32Array(2)
        },
        {
          label: 'imageSize',
          type: 'vec2i',
          data: new Int32Array(2)
        },
        {
          label: 'inputOffset',
          type: 'vec2i',
          data: new Int32Array(2)
        },
        {
          label: 'outputOffset',
          type: 'vec2i',
          data: new Int32Array(2)
        }
      ],
      csDefine: '',
      csMain: ``
    });
    this._copyPass = new WGPUComputePass('copyPass', this._device, {
      inputs: ['color'],
      outputs: ['color'],
      autoUpdateOutputBuffer: false,
      uniforms: [
        {
          label: 'size',
          type: 'vec2i',
          data: new Int32Array(2)
        }
      ],
      csMain: /*wgsl*/ `
if (any(globalId.xy >= vec2u(size))) {
  return;
}
let outIdx = i32(globalId.x + globalId.y * u32(size.x));
out_color[outIdx] = textureLoad(in_color, globalId.xy, 0);
`
    });
    this._inputPassAux.setOutputParams({
      color: { channels: 3 },
      albedo: { channels: 3 },
      normal: { channels: 3 }
    });
    this._inputPassColor.setOutputParams({
      color: { channels: 3 }
    });
    this._outputPass.setOutputParams({
      color: { channels: 4 }
    });
  }

  private _updatePasses(isInputTexture: boolean, denoiseAlpha = false) {
    if (
      this._isInputTexture === isInputTexture &&
      this._denoiseAlpha === denoiseAlpha
    ) {
      return;
    }

    this._isInputTexture = isInputTexture;
    this._denoiseAlpha = denoiseAlpha;
    const isHDR = this._isHDR;
    const commonCSDefine = hdrForwardWGSL(this._hdrTransfer) + sanitizeWGSL;
    function readInputCode(inputName: string) {
      return isInputTexture
        ? `textureLoad(in_${inputName}, vec2u(inputPosition), 0)`
        : `in_${inputName}[inIdx]`;
    }
    function inputBoundsCode(outputNames: string[]) {
      const zeroStores = outputNames.map((name) => `out_${name}[outIdx] = vec3f(0.0);`).join('\n  ');
      return /* wgsl */ `
let x = i32(globalId.x);
let y = i32(globalId.y);
if (x >= outputSize.x || y >= outputSize.y) {
  return;
}
let outIdx = y * outputSize.x + x;
let inputPosition = vec2i(x, y) + inputOffset;
// Padding is zero in network space, including when denoising inverted alpha.
if (any(inputPosition < vec2i(0)) || any(inputPosition >= inputSize)) {
  ${zeroStores}
  return;
}
`;
    }
    const commonCSMain = /* wgsl */ `
let inIdx = inputPosition.y * inputSize.x + inputPosition.x;
let col = ${readInputCode('color')};

${colorInputCode(isHDR, denoiseAlpha, 'inputScale')}
out_color[outIdx] = color;
`;
    this._inputPassAux.setCSCode({
      csDefine: commonCSDefine,
      csMain: /* wgsl */ `
${inputBoundsCode(['color', 'albedo', 'normal'])}
${commonCSMain}
let alb = ${readInputCode('albedo')};
let nor = ${readInputCode('normal')};
// Normals arrive [0, 1]-encoded, so OIDN's [-1, 1] clamp becomes [0, 1].
out_normal[outIdx] = sanitize(nor.rgb, 0.0, 1.0);
out_albedo[outIdx] = sanitize(alb.rgb, 0.0, 1.0);
  `
    });

    this._inputPassColor.setCSCode({
      csDefine: commonCSDefine,
      csMain: /* wgsl */ `
${inputBoundsCode(['color'])}
${commonCSMain}
`
    });
    this._outputPass.setCSCode({
      csDefine: hdrInverseWGSL(this._hdrTransfer) + sanitizeWGSL,
      csMain: /* wgsl */ `
let x = i32(globalId.x);
let y = i32(globalId.y);
if (x >= outputSize.x || y >= outputSize.y) {
  return;
}
let inIdx = (y + inputOffset.y) * inputSize.x + x + inputOffset.x;
let outIdx = (y + outputOffset.y) * imageSize.x + x + outputOffset.x;
let col = in_color[inIdx];
let raw = ${
        isInputTexture
          ? 'textureLoad(in_raw, globalId.xy + vec2u(outputOffset), 0)'
          : 'in_raw[outIdx]'
      };

${colorOutputCode(isHDR, denoiseAlpha)}
`
    });
  }

  /** HDR color scale applied before the transfer function and undone on output. */
  setInputScale(scale: number) {
    if (scale === this._inputScale) return;
    this._inputScale = scale;
    const data = new Float32Array([scale]);
    this._inputPassAux.setUniform('inputScale', data);
    this._inputPassColor.setUniform('inputScale', data);
    this._outputPass.setUniform('inputScale', data);
  }

  setImageSize(w: number, h: number) {
    this._outputPass.setUniform('imageSize', new Int32Array([w, h]));
    this._outputPass.setSize(w, h);
    this._copyPass.setSize(w, h);
    this._copyPass.setUniform('size', new Int32Array([w, h]));
  }

  setInputTile(tile: Tile) {
    const size = new Int32Array([tile.width, tile.height]);
    this._outputPass.setUniform('inputSize', size);
  }

  setOutputTile(dstTile: Tile, srcTile: Tile) {
    const outputPass = this._outputPass;
    const size = new Int32Array([dstTile.width, dstTile.height]);
    const dx = dstTile.x - srcTile.x;
    const dy = dstTile.y - srcTile.y;
    outputPass.setUniform('outputSize', size);
    outputPass.setUniform('inputOffset', new Int32Array([dx, dy]));
    outputPass.setUniform(
      'outputOffset',
      new Int32Array([dstTile.x, dstTile.y])
    );
    outputPass.setExecuteSize(size[0], size[1]);
  }

  forward(
    imageWidth: number,
    imageHeight: number,
    tile: Tile,
    colorBuffer: GPUBuffer | GPUTexture,
    // TODO optional albedo and normal.
    albedoBuffer: GPUBuffer | GPUTexture | undefined,
    normalBuffer: GPUBuffer | GPUTexture | undefined,

    denoiseAlpha: boolean | undefined,
    encoder?: GPUCommandEncoder
  ) {
    const isInputTexture = colorBuffer instanceof GPUTexture;
    this._updatePasses(isInputTexture, denoiseAlpha);

    const inputPass = albedoBuffer && normalBuffer ? this._inputPassAux : this._inputPassColor;
    inputPass.setUniform('inputSize', new Int32Array([imageWidth, imageHeight]));
    inputPass.setUniform('inputOffset', new Int32Array([tile.x, tile.y]));
    inputPass.setUniform('outputSize', new Int32Array([tile.width, tile.height]));
    inputPass.setSize(tile.width, tile.height);
    const commandEncoder = encoder ?? this._device.createCommandEncoder();

    function createInput(bufferOrTex: GPUBuffer | GPUTexture) {
      return bufferOrTex instanceof GPUTexture
        ? {
            texture: bufferOrTex,
            channels: 4
          }
        : {
            buffer: bufferOrTex,
            channels: 4
          };
    }
    if (albedoBuffer && normalBuffer) {
      this._inputPassAux.createPass(commandEncoder, {
        color: createInput(colorBuffer),
        albedo: createInput(albedoBuffer),
        normal: createInput(normalBuffer)
      });
    } else {
      this._inputPassColor.createPass(commandEncoder, {
        color: createInput(colorBuffer)
      });
    }
    if (!encoder) this._device.queue.submit([commandEncoder.finish()]);

    return albedoBuffer && normalBuffer
      ? {
          color: this._inputPassAux.getOutput('color'),
          albedo: this._inputPassAux.getOutput('albedo'),
          normal: this._inputPassAux.getOutput('normal')
        }
      : {
          color: this._inputPassColor.getOutput('color')
        };
  }

  forwardPacked(
    encoder: GPUCommandEncoder,
    inputBuffers: readonly GPUBuffer[],
    packed: GPUBuffer,
    precision: NativeUNetPrecision,
    imageWidth: number,
    imageHeight: number,
    tile: Tile,
    denoiseAlpha = false
  ) {
    const device = this._device;
    this._updatePasses(false, denoiseAlpha);
    const key = `${precision}/${inputBuffers.length}/${denoiseAlpha}`;
    let pipeline = this._packedInputPipelines.get(key);
    if (!pipeline) {
      const code = createPackedInputShader(
        precision, inputBuffers.length, this._isHDR, this._hdrTransfer, denoiseAlpha
      );
      pipeline = device.createComputePipeline({
        label: 'oidn/forward-packed',
        layout: 'auto',
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' }
      });
      this._packedInputPipelines.set(key, pipeline);
    }
    const params = this._packedInputUniform ??= device.createBuffer({
      label: 'oidn/forward-packed/params',
      size: PACKED_INPUT_PARAMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    const data = new ArrayBuffer(PACKED_INPUT_PARAMS_BYTES);
    new Int32Array(data, 0, 6).set([imageWidth, imageHeight, tile.width, tile.height, tile.x, tile.y]);
    new Float32Array(data, 24, 1)[0] = this._inputScale;
    device.queue.writeBuffer(params, 0, data);
    const bindings = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [...inputBuffers, packed, params].map((buffer, binding) => ({
        binding, resource: { buffer }
      }))
    });
    const pass = encoder.beginComputePass({ label: 'oidn/forward-packed' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(
      Math.ceil(tile.width / WORKGROUP_SIZE),
      Math.ceil(tile.height / WORKGROUP_SIZE)
    );
    pass.end();
  }

  inverse(buffer: GPUBuffer, raw: GPUBuffer | GPUTexture, encoder?: GPUCommandEncoder) {
    const device = this._device;

    const commandEncoder = encoder ?? device.createCommandEncoder();
    const outputGPUPass = this._outputPass;

    outputGPUPass.createPass(commandEncoder, {
      color: { buffer: buffer, channels: 4 },
      raw:
        raw instanceof GPUBuffer
          ? { buffer: raw, channels: 4 }
          : { texture: raw, channels: 4 }
    });
    if (!encoder) this._device.queue.submit([commandEncoder.finish()]);

    return outputGPUPass.getOutput('color');
  }

  copyInputDataToOutput(inputColorBuffer: GPUBuffer | GPUTexture, commandEncoder?: GPUCommandEncoder) {
    const encoder = commandEncoder ?? this._device.createCommandEncoder();
    const outputGPUPass = this._outputPass;
    const colorBuffer = outputGPUPass.getOutput('color');
    const copyPass = this._copyPass;

    if (inputColorBuffer instanceof GPUTexture) {
      copyPass.setOutputBuffers({
        color: colorBuffer
      });
      copyPass.createPass(encoder, {
        color: { texture: inputColorBuffer, channels: 4 }
      });
    } else {
      encoder.copyBufferToBuffer(
        inputColorBuffer,
        0,
        colorBuffer,
        0,
        colorBuffer.size
      );
    }

    if (!commandEncoder) this._device.queue.submit([encoder.finish()]);
  }

  bufferBytes() {
    return this._inputPassAux.bufferBytes() + this._inputPassColor.bufferBytes() +
      this._outputPass.bufferBytes() + this._copyPass.bufferBytes(false) + (this._packedInputUniform?.size ?? 0);
  }

  dispose() {
    this._packedInputUniform?.destroy();
    this._packedInputPipelines.clear();
    this._outputPass.dispose();
    this._inputPassAux.dispose();
    this._inputPassColor.dispose();
    // copyPass borrows outputPass's target and must not destroy it again.
    this._copyPass.dispose(false);
  }
}
