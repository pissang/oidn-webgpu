/** Migration guide linked from every deprecation warning. */
export const MIGRATION_GUIDE_URL = 'https://github.com/pissang/oidn-webgpu/blob/main/docs/migration-0.7.md';

/** Replacement advice of each deprecated form. */
const DEPRECATIONS = {
  maxTileSize: '`maxTileSize` is deprecated and has no effect. Remove it.',
  dynamicTile: '`dynamicTile` is deprecated and has no effect. Remove it; `targetSubmitMs` sets the GPU time per submission.',
  tileOverlap: '`tileOverlap` is deprecated and has no effect; tiles always use the default overlap. Remove it.',
  tiling: "`tiling` was removed and has no effect, except that `'none'` still selects `priority: 'throughput'`. " +
    "Pass `priority: 'throughput'` to `denoise` instead of `tiling: 'none'`, and remove other values.",
  quality: '`quality` was removed and has no effect. Remove it.',
  wholeImage: "`wholeImage` is deprecated. Pass `priority: 'throughput'` instead of `wholeImage: true`, " +
    "and remove `wholeImage: false` (`priority: 'responsive'` is the default).",
  tileExecute: '`tileExecute` is deprecated. Use `denoise`, which returns a promise and takes an AbortSignal.',
  initUNetFromURL: '`initUNetFromURL` is deprecated. Use `loadDenoiser(url, { device, ...options })`.',
  initUNetFromBuffer: '`initUNetFromBuffer` is deprecated. Use `loadDenoiser(buffer, { device, ...options })`.',
  engine: 'The top-level `engine` option is deprecated. Use `experimental.engine`.',
  kernel: 'The top-level `kernel` option is deprecated. Use `experimental.kernel`.',
  gemm: 'The top-level `gemm` option is deprecated. Use `experimental.gemm`.',
  subgroupMatrix: 'The top-level `subgroupMatrix` option is deprecated. Use `experimental.subgroupMatrix`.',
  aux: '`aux` is deprecated; it is inferred from the weights. Remove it.',
  positionalProgress: 'A `progress` callback that declares two or more parameters receives the 0.7.0 positional ' +
    'arguments, which are deprecated. Declare one parameter to receive `{ output, region, data, index, count }`.',
  legacyStats: 'The 0.7.0 `stats` fields `tiling`, `tileCount`, `tileTimeMs` and the grid fields are deprecated. ' +
    'Read `route`, `parts` and `submitMs`, and the grid from `getRuntimeInfo().lastExecution`.',
  profileNextExecution: '`profileNextExecution` is deprecated. Pass `profile: true` to `denoise`; the profile is in its result.',
  getLastExecutionProfile: '`getLastExecutionProfile` is deprecated. Pass `profile: true` to `denoise`; the profile is in its result.'
} as const;

export type DeprecatedForm = keyof typeof DEPRECATIONS;

/** Receives each deprecation warning. */
export type DeprecationSink = (message: string) => void;

const defaultSink: DeprecationSink = (message) => console.warn(message);
let sink = defaultSink;
const warned = new Set<DeprecatedForm>();

/** Full warning text of a deprecated form. */
export function deprecationMessage(form: DeprecatedForm) {
  return `oidn-webgpu: ${DEPRECATIONS[form]} See ${MIGRATION_GUIDE_URL}`;
}

/** Warns once per page about a deprecated form. */
export function warnDeprecated(form: DeprecatedForm) {
  if (warned.has(form)) return;
  warned.add(form);
  sink(deprecationMessage(form));
}

/**
 * @internal Routes warnings to `next` (the console when omitted) and forgets
 * which forms already warned. The library's tests use it to capture warnings.
 */
export function setDeprecationSink(next?: DeprecationSink) {
  sink = next ?? defaultSink;
  warned.clear();
}
