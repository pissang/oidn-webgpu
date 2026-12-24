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

export interface ActivationInterval {
  value: string;
  bytes: number;
  firstWrite: number;
  lastRead: number;
}

export function allocateActivationSlots(intervals: readonly ActivationInterval[], growRetired: boolean) {
  const slots: { capacity: number; lastUse: number; values: string[] }[] = [];
  for (const { value, bytes, firstWrite, lastRead } of intervals) {
    const free = slots.filter((slot) => slot.lastUse < firstWrite);
    let slot = free.filter((candidate) => candidate.capacity >= bytes)
      .sort((a, b) => a.capacity - b.capacity)[0];
    if (!slot && growRetired) slot = free.sort((a, b) => b.capacity - a.capacity)[0];
    if (!slot) {
      slot = { capacity: 0, lastUse: -2, values: [] };
      slots.push(slot);
    }
    slot.capacity = Math.max(slot.capacity, bytes);
    slot.lastUse = lastRead;
    slot.values.push(value);
  }
  return slots;
}

/** Assigns each activation a reusable slot until its last use. */
export function planActivationSlots(plan: ModelExecutionPlan, precision: NativeUNetPrecision) {
  const hasFusedPool = plan.nodes.some((node) => node.op === 'fusedConvReluMaxPool2d');
  const lastUses = new Map<string, number>();
  plan.nodes.forEach((node, index) => {
    for (const input of executableInputs(node)) lastUses.set(input, index);
  });
  lastUses.set(plan.spec.output, plan.nodes.length);
  const bytesPerScalar = precision === 'fp16' ? 2 : 4;
  const interval = (value: string, shape: ModelValueShape, bytes: number, index: number): ActivationInterval =>
    ({ value, bytes: activationByteSize(shape, bytes), firstWrite: index, lastRead: lastUses.get(value) ?? -1 });
  return allocateActivationSlots([
    interval(plan.spec.input, plan.inputShape, bytesPerScalar, -1),
    ...plan.plannedNodes.map(({ node, outputShape }, index) =>
      interval(node.id, outputShape, node.id === plan.spec.output ? 4 : bytesPerScalar, index))
  ], hasFusedPool);
}
