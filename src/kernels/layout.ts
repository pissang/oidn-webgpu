/**
 * How a kernel addresses activation rows. `image` uses image rows, `window`
 * subtracts the origin of a resident row window, and `ring` wraps rows in a
 * ring buffer of the given height.
 */
export type RowAddress = 'image' | 'window' | 'ring';

/** Row-strip execution of a layer: one dispatch covers rows [firstRow, endRow). */
export interface RowLayout {
  /** Row addressing of each activation input, in binding order. */
  inputs: readonly RowAddress[];
  /** Row addressing of the output. */
  output: RowAddress;
}

/** Memory layout options of a generated kernel. Omitted fields keep whole-image execution. */
export interface KernelLayout {
  /**
   * Activations are slices of one arena buffer. WebGPU requires the same
   * usage for all slices of a buffer in a pass, so inputs bind `read_write`.
   */
  arena?: boolean;
  rows?: RowLayout;
}

/** Dispatch geometry the row-strip planner needs for a row kernel. */
export interface RowTile {
  kind: 'matrix' | 'matrix-pool' | 'gemm' | 'subpixel' | 'quad' | 'quad-pool' | 'quad-decoder' | 'pool' | 'rgb';
  width: number;
  height: number;
}

/** Storage access of activation inputs. */
export function inputAccess(layout: KernelLayout | undefined) {
  return layout?.arena ? 'read_write' : 'read';
}

/** Fields prepended to Params for row kernels, in uniform order. */
export function rowParams(layout: KernelLayout | undefined) {
  return layout?.rows ? `
  firstRow: u32, endRow: u32, inputOrigin0: u32, inputOrigin1: u32,
  outputOrigin: u32, inputRing0: u32, inputRing1: u32, outputRing: u32,` : '';
}

function rowAddress(row: string, mode: RowAddress, origin: string, ring: string) {
  switch (mode) {
    case 'image': return row;
    case 'window': return `(${row} - params.${origin})`;
    case 'ring': return `(${row} % params.${ring})`;
  }
}

/** Storage row of image row `row` in activation input `index`. */
export function inputRow(layout: KernelLayout | undefined, row: string, index = 0) {
  const rows = layout?.rows;
  return rows ? rowAddress(row, rows.inputs[index], `inputOrigin${index}`, `inputRing${index}`) : row;
}

/** Storage row of image row `row` in the output. */
export function outputRow(layout: KernelLayout | undefined, row: string) {
  const rows = layout?.rows;
  return rows ? rowAddress(row, rows.output, 'outputOrigin', 'outputRing') : row;
}

/** Pipeline cache key prefix that keeps layouts of one kernel apart. */
export function layoutKey(layout: KernelLayout | undefined) {
  const rows = layout?.rows;
  return (layout?.arena ? 'arena/' : '') + (rows ? `rows/${rows.inputs.join('+')}/${rows.output}/` : '');
}
