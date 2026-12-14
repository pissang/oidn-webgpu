import type { ExecutableModelNode, ModelValueShape } from './graphOptimizer.js';
import type { OIDNGPUBuffer } from './gpuTypes.js';
import { layoutKey, type KernelLayout } from './kernels/layout.js';
import { layerInputs, type LayeredJob, type LayeredPlan } from './layeredPlan.js';
import { ARENA_LAYOUT, rowGroups, rowLayout, spansEntireLayer } from './layeredShaders.js';
import type { NativePipelineSpec } from './nativeUNetCore.js';

type Dispatch = [number, number, number];

export interface NodePipeline {
  fragments: number;
  spec: NativePipelineSpec;
  dispatch: Dispatch;
  weights?: OIDNGPUBuffer;
  bias?: OIDNGPUBuffer;
}

const blocks = (shape: ModelValueShape) => Math.ceil(shape.channels / 4);

/** Resolve each layer and addressing variant once per strip plan. */
export function layeredNetwork(
  plan: LayeredPlan,
  kernel: (node: ExecutableModelNode, shape: ModelValueShape) => NodePipeline,
  layoutKernel: (node: ExecutableModelNode, layout: KernelLayout, fragments: number) => NativePipelineSpec
) {
  const nodeCache = new Map<string, NodePipeline>();
  const layoutCache = new Map<string, NativePipelineSpec>();
  const layoutSpec = (node: ExecutableModelNode, base: NodePipeline, layout: KernelLayout) => {
    const key = `${layoutKey(layout)}${base.spec.key}`;
    let spec = layoutCache.get(key);
    if (!spec) {
      spec = layoutKernel(node, layout, base.fragments);
      layoutCache.set(key, spec);
    }
    return spec;
  };
  return (job: LayeredJob) => {
    const { start, end } = job.rows;
    const { node, outputShape } = job.node!;
    let base = nodeCache.get(node.id);
    if (!base) {
      base = kernel(node, outputShape);
      nodeCache.set(node.id, base);
    }
    const [first, second] = layerInputs(node).map((id) => plan.image.valueShapes.get(id)!);
    let baseParams: number[];
    if (second) {
      baseParams = [outputShape.width, outputShape.height, blocks(outputShape), blocks(first) + blocks(second),
        first.width, first.height, second.width, second.height];
    } else {
      baseParams = [first.width, first.height, outputShape.width, outputShape.height];
      if (node.op !== 'maxPool2d' && !base.spec.quad) baseParams.push(blocks(first));
      if (!base.spec.quad) baseParams.push(blocks(outputShape));
    }
    if (spansEntireLayer(job, outputShape.height)) {
      return { job, pipeline: layoutSpec(node, base, ARENA_LAYOUT), groups: base.dispatch, params: baseParams, node: base };
    }
    const rows = layoutSpec(node, base, rowLayout(job));
    if (!rows.rowTile) return { unsupported: base.spec.key };
    return { job, pipeline: rows, groups: rowGroups(rows.rowTile, base.dispatch, job, outputShape),
      params: [start, end, job.inputs[0].origin, job.inputs[1]?.origin ?? 0, job.output!.origin,
        job.inputs[0].ring, job.inputs[1]?.ring ?? 0, job.output!.ring, ...baseParams], node: base };
  };
}

export type LayeredNetwork = ReturnType<typeof layeredNetwork>;
export type LayeredDispatch = Exclude<ReturnType<LayeredNetwork>, { unsupported: string }>;
