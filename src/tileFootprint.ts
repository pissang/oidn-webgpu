import type { ExecutableModelNode, ModelExecutionPlan, ModelValueShape, OptimizedModelGraph } from './graphOptimizer.js';
import type { NativePipelineSpec, NativeUNetKernel } from './nativeUNetCore.js';

export type TileKernels = ReadonlyMap<string, { kernel: NativeUNetKernel; quad: boolean }>;

type Dispatch = [number, number, number];

/** Kernel and quad choice of every node of the graph that tile executions run. */
export function tileKernels(
  graph: OptimizedModelGraph,
  spec: (node: ExecutableModelNode, isFinal: boolean) => NativePipelineSpec
): TileKernels {
  return new Map(graph.nodes.map((node) => {
    const { kernel, quad } = spec(node, node.id === graph.spec.output);
    return [node.id, { kernel: kernel ?? 'direct', quad: quad ?? false }];
  }));
}

/**
 * Buffers and largest dispatch of one tile-shaped execution: activation
 * slots, a four-word input uniform and one eight-word uniform per node.
 */
export function tileFootprint(
  plan: ModelExecutionPlan,
  slots: readonly { capacity: number }[],
  kernels: TileKernels,
  dispatch: (node: ExecutableModelNode, shape: ModelValueShape, kernel: NativeUNetKernel, quad: boolean) => Dispatch
) {
  let bytes = 16 + 32 * plan.plannedNodes.length;
  let largestStorageBuffer = 0;
  let maxWorkgroups = 0;
  for (const { capacity } of slots) {
    bytes += capacity;
    largestStorageBuffer = Math.max(largestStorageBuffer, capacity);
  }
  for (const { node, outputShape } of plan.plannedNodes) {
    const selected = kernels.get(node.id);
    if (!selected) return undefined;
    const [x, y, z] = dispatch(node, outputShape, selected.kernel, selected.quad);
    maxWorkgroups = Math.max(maxWorkgroups, x, y, z);
  }
  return { bytes, largestStorageBuffer, maxWorkgroups };
}

export type TileFootprint = NonNullable<ReturnType<typeof tileFootprint>>;
