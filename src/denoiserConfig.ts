import { DynamicTileController, OIDN_TILE_ALIGNMENT, type DynamicTileOptions } from './tileScheduler.js';
import type { HDRTransfer } from './process.js';
import type { UNetModelSpec } from './modelSpec.js';
import type {
  NativeSubgroupMatrixOptions,
  NativeUNetGemmOptions,
  NativeUNetKernelSetting,
  NativeUNetPrecisionSetting
} from './nativeUNet.js';
import type { Quality } from './quality.js';
import type { DenoiserOptions, EngineSetting, Tiling } from './UNet.js';

/** DenoiserOptions with defaults applied and deprecated aliases resolved. */
export interface DenoiserConfig {
  /** Undefined infers aux from the weights. */
  aux?: boolean;
  hdr: boolean;
  hdrTransfer: HDRTransfer;
  precision?: NativeUNetPrecisionSetting;
  quality: Quality;
  modelSpec?: UNetModelSpec;
  engine: EngineSetting;
  kernel?: NativeUNetKernelSetting;
  gemm?: NativeUNetGemmOptions;
  subgroupMatrix?: NativeSubgroupMatrixOptions;
  /** Default partitioning of each run. */
  tiling: Tiling;
  /** `tiling` was given, so the deprecated tile options do not apply to it. */
  tilingExplicit: boolean;
  /** Deprecated `maxTileSize`. */
  maxTileSize?: number;
  /** Deprecated `dynamicTile: false`. */
  fixedTiles: boolean;
  /** Adaptive tile tuning: the `dynamicTile` object fields and `targetSubmitMs`. */
  adaptiveTile: DynamicTileOptions;
}

export function validateTiling(tiling: unknown): asserts tiling is Tiling {
  if (tiling === 'auto' || tiling === 'none' || tiling === 'tiles') return;
  if (typeof tiling === 'object' && tiling !== null) {
    const { tileSize } = tiling as { tileSize?: unknown };
    if (typeof tileSize === 'number' && Number.isInteger(tileSize) && tileSize > 0) return;
  }
  throw new Error(`Unsupported tiling: ${JSON.stringify(tiling)}`);
}

/**
 * Resolves defaults and deprecated aliases: top-level experimental fields
 * yield to `experimental`, and `targetSubmitMs` overrides
 * `dynamicTile.targetTileTimeMs`.
 */
export function normalizeDenoiserOptions(opts: DenoiserOptions): DenoiserConfig {
  const experimental = opts.experimental ?? {};
  const quality = opts.quality ?? 'high';
  const tiling = opts.tiling ?? 'auto';
  if (quality !== 'high' && quality !== 'balanced' && quality !== 'fast') {
    throw new Error(`Unsupported quality: ${quality}`);
  }
  validateTiling(tiling);
  return {
    aux: opts.aux,
    hdr: opts.hdr || false,
    hdrTransfer: opts.hdrTransfer ?? 'pu',
    precision: opts.precision,
    quality,
    modelSpec: opts.modelSpec,
    engine: experimental.engine ?? opts.engine ?? 'auto',
    kernel: experimental.kernel ?? opts.kernel,
    gemm: experimental.gemm ?? opts.gemm,
    subgroupMatrix: experimental.subgroupMatrix ?? opts.subgroupMatrix,
    tiling,
    tilingExplicit: opts.tiling !== undefined,
    maxTileSize: opts.maxTileSize,
    fixedTiles: opts.dynamicTile === false,
    adaptiveTile: {
      ...(typeof opts.dynamicTile === 'object' ? opts.dynamicTile : {}),
      ...(opts.targetSubmitMs !== undefined ? { targetTileTimeMs: opts.targetSubmitMs } : {})
    }
  };
}

export interface ResolvedTiling {
  mode: 'auto' | 'none' | 'tiles';
  /** Set for `{ tileSize }`: aligned fixed output tile edge. */
  fixedTileSize?: number;
  controller: DynamicTileController;
  /** Multi-tile `auto` runs may use row strips. */
  strips: boolean;
  /** Rectangular `auto` runs may grow tiles beyond the controller's edge. */
  largerTiles: boolean;
}

/** Tile sizing state and the partitioning of each run. */
export class TilingPolicy {
  /** Tile sizing for runs without an explicit `tiling`; honors the deprecated options. */
  readonly defaultController: DynamicTileController;
  /** Adaptive 512 px tiling for explicit `tiling` when deprecated options changed the default. */
  readonly explicitController?: DynamicTileController;
  /** Rectangular tiles keep the deprecated `maxTileSize` and `dynamicTile: false` sizes. */
  readonly legacyTileSize: boolean;

  /**
   * @param autoRoutingKernels The kernels support row strips and larger
   * tiles; undefined without the WGSL engine. The deprecated tile options
   * size rectangular tiles only and do not disable row strips.
   */
  constructor(readonly config: DenoiserConfig, readonly autoRoutingKernels?: boolean) {
    this.legacyTileSize = config.maxTileSize !== undefined || config.fixedTiles;
    this.defaultController = new DynamicTileController(
      config.maxTileSize ?? 512,
      config.fixedTiles ? false : config.adaptiveTile
    );
    if (this.legacyTileSize) this.explicitController = new DynamicTileController(512, config.adaptiveTile);
  }

  /** Controller whose target applies to tiles and strips. */
  get targetController() {
    return this.explicitController ?? this.defaultController;
  }

  /**
   * Resolves the partitioning of one run. An explicit `tiling` (per call or
   * as the default) ignores the deprecated `maxTileSize` and
   * `dynamicTile: false`; the deprecated `wholeImage` alias does not.
   * `wholeImage: false` requests the default partitioning, as in 0.6.
   */
  resolve(
    tiling: Tiling | undefined,
    wholeImage: boolean | undefined,
    wholeImageFits: () => boolean
  ): ResolvedTiling {
    if (tiling !== undefined) validateTiling(tiling);
    const explicit = tiling !== undefined || (wholeImage === undefined && this.config.tilingExplicit);
    const requested = tiling ??
      (wholeImage === undefined ? this.config.tiling : wholeImage ? 'none' : 'auto');
    const controller = explicit
      ? this.explicitController ?? this.defaultController
      : this.defaultController;
    if (typeof requested === 'object') {
      const fixedTileSize = Math.max(OIDN_TILE_ALIGNMENT,
        Math.floor(requested.tileSize / OIDN_TILE_ALIGNMENT) * OIDN_TILE_ALIGNMENT);
      return { mode: 'tiles', fixedTileSize, controller, strips: false, largerTiles: false };
    }
    const strips = this.autoRoutingKernels ?? false;
    const largerTiles = strips && (explicit || !this.legacyTileSize);
    const mode = requested !== 'none' || wholeImageFits() ? requested : 'auto';
    return { mode, controller, strips, largerTiles };
  }
}
