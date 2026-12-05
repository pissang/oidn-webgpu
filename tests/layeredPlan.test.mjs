import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { planModelExecution } from '../lib/graphOptimizer.js';
import { layeredBudget, planLayeredImage, splitLayeredDispatches } from '../lib/layeredPlan.js';
import { LayeredPacing } from '../lib/layeredPacing.js';
import { validateUNetModel } from '../lib/modelSpec.js';
import { parseTZA } from '../lib/tza.js';

const mib = 1024 ** 2;

function imagePlan(width, height, large = false) {
  const path = new URL(large ? '../weights/rt_hdr_calb_cnrm_large.tza' : '../weights/rt_hdr_alb_nrm_small.tza', import.meta.url);
  const model = validateUNetModel(parseTZA(Uint8Array.from(readFileSync(path)).buffer));
  return planModelExecution(model, Math.ceil(width / 16) * 16, Math.ceil(height / 16) * 16,
    { fuseConvPool: !large });
}

test('uses the larger of the fixed and relative workspace budgets', () => {
  assert.equal(layeredBudget(142 * mib), 256 * mib);
  assert.equal(layeredBudget(224 * mib), 280 * mib);
});

test('Large keeps its half-resolution intermediates in range while splitting the lower graph', () => {
  const width = 1920, height = 1080;
  const plan = planLayeredImage(imagePlan(width, height, true), width, height, 128, 256);
  const split = splitLayeredDispatches(plan, true);
  assert.ok(plan.arenaBytes + plan.outputBytes < 256 * mib);
  for (const job of plan.jobs.filter(({ stage, node }) => stage === 2 && node)) {
    const parts = split.jobs.filter(({ node }) => node === job.node);
    assert.ok(parts.length > 1);
    assert.equal(parts[0].rows.start, job.rows.start);
    assert.equal(parts.at(-1).rows.end, job.rows.end);
    assert.deepEqual(parts.map(({ rows }) => rows.start), [job.rows.start, ...parts.slice(0, -1).map(({ rows }) => rows.end)]);
  }
});

test('pacing learns each stage and keeps headroom before growing a batch', () => {
  const pacing = new LayeredPacing();
  const jobs = Array.from({ length: 12 }, (_, index) => ({ stage: Number(index >= 6), work: 2e9 }));
  const cold = pacing.next(jobs, 0, 16);
  assert.equal(cold.end, 6);
  for (let i = 0; i < 8; i++) pacing.observe(cold, 6);
  assert.equal(pacing.next(jobs, 0, 16).end, 9);
  assert.equal(pacing.next(jobs, 6, 16).end, 12);
});

test('covers padded and odd row windows without overlapping active arena bindings', () => {
  const width = 1281, height = 721, band = 127;
  const plan = planLayeredImage(imagePlan(width, height), width, height, band, 256);
  assert.equal(plan.image.inputShape.height, 736);
  assert.equal(plan.image.inputShape.width, 1296);
  const output = plan.jobs.filter(({ kind }) => kind === 'output');
  assert.ok(output.some(({ rows }) => rows.start % 2 === 1));
  assert.deepEqual(output.map(({ rows }) => rows.start), [0, ...output.slice(0,-1).map(({ rows }) => rows.end)]);
  assert.equal(output.at(-1).rows.end, height);
  for (const { inputs, output } of plan.jobs) {
    if (!output) continue;
    const target = plan.surfaces.get(output.surface);
    assert.equal(target.offset % 256, 0);
    assert.ok(target.offset + target.size <= plan.arenaBytes);
    for (const input of inputs) {
      const read = plan.surfaces.get(input.surface);
      assert.ok(read.offset + read.size <= target.offset || target.offset + target.size <= read.offset,
        `Read ${input.surface} aliases write ${output.surface}`);
    }
  }
  const produced = new Map();
  for (const { node, output, rows } of plan.jobs.filter((job) => job.output?.ring)) {
    const id = node.node.id;
    assert.equal(rows.start, produced.get(id) ?? 0, `Duplicate or skipped rows in ${id}`);
    assert.ok(rows.end - rows.start <= output.ring);
    produced.set(id, rows.end);
  }
  assert.ok(produced.size > 0);
  for (const [id, end] of produced) assert.equal(end, plan.image.valueShapes.get(id).height);

  const split = splitLayeredDispatches(plan, true);
  for (const job of plan.jobs.filter(({ stage, node }) => stage === 2 && node)) {
    const parts = split.jobs.filter(({ node }) => node === job.node);
    assert.ok(parts.length > 1);
    assert.equal(parts[0].rows.start, job.rows.start);
    assert.equal(parts.at(-1).rows.end, job.rows.end);
    assert.deepEqual(parts.map(({ rows }) => rows.start), [job.rows.start, ...parts.slice(0,-1).map(({ rows }) => rows.end)]);
  }
});
