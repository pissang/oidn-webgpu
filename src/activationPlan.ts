// Activation buffer sizes and slot reuse for one execution plan.
import type { ExecutableModelNode, ModelExecutionPlan, ModelValueShape } from './graphOptimizer.js';
import { blocksForChannels } from './kernels/common.js';
import type { NativeUNetPrecision } from './nativeUNetCore.js';

export function activationByteSize(
  shape: ModelValueShape,
  bytesPerScalar: number
) {
  return (
    shape.width *
    shape.height *
    blocksForChannels(shape.channels) *
    4 *
    bytesPerScalar
  );
}

export function executableInputs(node: ExecutableModelNode): readonly string[] {
  if (node.op === 'concat') return node.inputs;
  if (node.op === 'fusedUpsampleConcatConv2d') {
    return node.inputs.map((input) => input.value);
  }
  return [node.input];
}

/**
 * Assigns every activation of a plan to a reusable buffer slot: a value
 * takes the smallest free slot that fits and keeps it until its last use.
 */
export function planActivationSlots(plan: ModelExecutionPlan, precision: NativeUNetPrecision) {
  const hasFusedPool = plan.nodes.some((node) => node.op === 'fusedConvReluMaxPool2d');
  const slots: { capacity: number; lastUse: number; values: string[] }[] = [];
  const lastUses = new Map<string, number>();
  plan.nodes.forEach((node, index) => {
    for (const input of executableInputs(node)) lastUses.set(input, index);
  });
  lastUses.set(plan.spec.output, plan.nodes.length);

  const allocate = (value: string, shape: ModelValueShape, bytesPerScalar: number, index: number) => {
    const requiredSize = activationByteSize(shape, bytesPerScalar);
    const free = slots.filter((slot) => slot.lastUse < index);
    let slot = free
      .filter((candidate) => candidate.capacity >= requiredSize)
      .sort((a, b) => a.capacity - b.capacity)[0];
    // A retired small slot can grow for the decoder after encoder pool
    // fusion. Other paths keep their previous slot selection.
    if (!slot && hasFusedPool) slot = free.sort((a, b) => b.capacity - a.capacity)[0];
    if (!slot) {
      slot = { capacity: 0, lastUse: -2, values: [] };
      slots.push(slot);
    }
    slot.capacity = Math.max(slot.capacity, requiredSize);
    slot.lastUse = lastUses.get(value) ?? -1;
    slot.values.push(value);
  };

  const bytesPerScalar = precision === 'fp16' ? 2 : 4;
  allocate(plan.spec.input, plan.inputShape, bytesPerScalar, -1);
  plan.plannedNodes.forEach(({ node, outputShape }, index) => {
    allocate(node.id, outputShape, node.id === plan.spec.output ? 4 : bytesPerScalar, index);
  });
  return slots;
}
