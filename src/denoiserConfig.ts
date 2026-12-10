import { DynamicTileController } from './tileScheduler.js';
import { warnDeprecated } from './deprecation.js';
import type { HDRTransfer } from './process.js';
import type { UNetModelSpec } from './modelSpec.js';
import type {
  NativeSubgroupMatrixOptions,
  NativeUNetGemmOptions,
  NativeUNetKernelSetting,
  NativeUNetPrecisionSetting
} from './nativeUNet.js';
import type { DenoiserOptions, EngineSetting, Priority } from './UNet.js';

/** Default output edge of rectangular tiles, in pixels. */
const MAX_TILE_SIZE = 512;

/** DenoiserOptions with defaults applied and deprecated aliases resolved. */
export interface DenoiserConfig {
  /** Undefined infers aux from the weights. */
  aux?: boolean;
  hdr: boolean;
  hdrTransfer: HDRTransfer;
  precision?: NativeUNetPrecisionSetting;
  modelSpec?: UNetModelSpec;
  engine: EngineSetting;
  kernel?: NativeUNetKernelSetting;
  gemm?: NativeUNetGemmOptions;
  subgroupMatrix?: NativeSubgroupMatrixOptions;
  /** GPU time to aim for per submission, in milliseconds; undefined uses the default. */
  targetSubmitMs?: number;
  /** Priority of calls that pass none; a 0.7.0 `tiling: 'none'` selects `'throughput'`. */
  defaultPriority: Priority;
}

/** Options of 0.6 and 0.7.0 that the public types no longer declare. */
interface RetiredOptions {
  tiling?: unknown;
  quality?: unknown;
}

/** Per-call options that select the priority, including deprecated aliases. */
export interface PriorityOptions extends RetiredOptions {
  priority?: Priority;
  wholeImage?: boolean;
  tileOverlap?: number;
}

/** Per-call options after normalization. */
export interface RunOptions {
  priority: Priority;
  /** Undefined selects the automatic scale. */
  inputScale?: number;
}

function warnRetired(options: RetiredOptions) {
  if (options.tiling !== undefined) warnDeprecated('tiling');
  if (options.quality !== undefined) warnDeprecated('quality');
}

function validatePriority(priority: unknown): asserts priority is Priority | undefined {
  if (priority !== undefined && priority !== 'responsive' && priority !== 'throughput') {
    throw new Error(`Unsupported priority: ${JSON.stringify(priority)}`);
  }
}

/**
 * Resolves defaults and deprecated aliases: top-level experimental fields
 * yield to `experimental`. Retired tile options only warn.
 */
export function normalizeDenoiserOptions(opts: DenoiserOptions & RetiredOptions): DenoiserConfig {
  const experimental = opts.experimental ?? {};
  for (const field of ['engine', 'kernel', 'gemm', 'subgroupMatrix', 'aux', 'maxTileSize', 'dynamicTile'] as const) {
    if (opts[field] !== undefined) warnDeprecated(field);
  }
  warnRetired(opts);
  return {
    aux: opts.aux,
    hdr: opts.hdr || false,
    hdrTransfer: opts.hdrTransfer ?? 'pu',
    precision: opts.precision,
    modelSpec: opts.modelSpec,
    engine: experimental.engine ?? opts.engine ?? 'auto',
    kernel: experimental.kernel ?? opts.kernel,
    gemm: experimental.gemm ?? opts.gemm,
    subgroupMatrix: experimental.subgroupMatrix ?? opts.subgroupMatrix,
    targetSubmitMs: opts.targetSubmitMs,
    defaultPriority: opts.tiling === 'none' ? 'throughput' : 'responsive'
  };
}

/**
 * Resolves the priority of one call. `priority` wins over the deprecated
 * `wholeImage`, which wins over a stray 0.7.0 `tiling: 'none'`.
 */
export function normalizePriority(options: PriorityOptions, defaultPriority: Priority): Priority {
  validatePriority(options.priority);
  warnRetired(options);
  if (options.wholeImage !== undefined) warnDeprecated('wholeImage');
  if (options.tileOverlap !== undefined) warnDeprecated('tileOverlap');
  if (options.priority) return options.priority;
  if (options.wholeImage !== undefined) return options.wholeImage ? 'throughput' : 'responsive';
  return options.tiling === 'none' ? 'throughput' : defaultPriority;
}

/** Resolves the options of one `denoise` or `tileExecute` call. */
export function normalizeRunOptions(
  options: PriorityOptions & { inputScale?: number },
  defaultPriority: Priority
): RunOptions {
  return { priority: normalizePriority(options, defaultPriority), inputScale: normalizeInputScale(options.inputScale) };
}

/**
 * Explicit input scales: the range of f32 denominators for which WGSL
 * guarantees division accuracy. The GPU applies the scale and divides by it.
 */
const INPUT_SCALE_MIN = 2 ** -126;
const INPUT_SCALE_MAX = 2 ** 126;

/** Every route reads the f32-rounded scale. */
function normalizeInputScale(inputScale: number | undefined) {
  if (inputScale === undefined) return undefined;
  const scale = Math.fround(inputScale);
  if (!(scale >= INPUT_SCALE_MIN && scale <= INPUT_SCALE_MAX)) {
    throw new Error(`inputScale must be between 2^-126 and 2^126, got ${inputScale}`);
  }
  return scale;
}

export interface ResolvedRoute {
  /** The whole image runs as one tile. */
  whole: boolean;
  controller: DynamicTileController;
  /** Multi-tile runs may use row strips and grow rectangular tiles. */
  automatic: boolean;
}

/** Tile sizing state and the partitioning of each run. */
export class TilingPolicy {
  readonly controller: DynamicTileController;

  /**
   * @param automaticKernels The kernels support row strips and larger
   * tiles; undefined without the WGSL engine.
   * @param fixedTileSize Internal: forces rectangular tiles of this output
   * edge on responsive runs.
   */
  constructor(
    targetSubmitMs: number | undefined,
    readonly automaticKernels?: boolean,
    readonly fixedTileSize?: number
  ) {
    this.controller = fixedTileSize === undefined
      ? new DynamicTileController(MAX_TILE_SIZE, targetSubmitMs === undefined ? {} : { targetTileTimeMs: targetSubmitMs })
      : new DynamicTileController(fixedTileSize, false);
  }

  /** `'throughput'` runs one tile when the whole image fits the device limits. */
  resolve(priority: Priority, wholeImageFits: () => boolean): ResolvedRoute {
    return {
      whole: priority === 'throughput' && wholeImageFits(),
      controller: this.controller,
      automatic: (this.automaticKernels ?? false) && this.fixedTileSize === undefined
    };
  }
}
