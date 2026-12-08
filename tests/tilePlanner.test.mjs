import test from 'node:test';
import assert from 'node:assert/strict';

import { planTileGrid } from '../lib/tileScheduler.js';
import { DefaultGPUTilePlanner } from '../lib/defaultGPUTilePlanner.js';

const gpuLimits = {
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxComputeWorkgroupsPerDimension: 65_535
};
const estimateTile = (width, height) => ({
  bytes: 170.25 * width * height + 528,
  largestStorageBuffer: 64 * width * height,
  maxWorkgroups: Math.ceil(width * height / 64)
});

test('enlarges the default grid after two executions within the tile time and buffer budgets', () => {
  for (const [width, height, count] of [[1280, 720, 1], [1920, 1080, 2], [2560, 1440, 4]]) {
    const planner = new DefaultGPUTilePlanner(width, height);
    const fallback = planTileGrid(width, height, 432, 96);
    const times = fallback.tiles.map(({ input }) => input.width * input.height * 0.0000115);
    const select = () => planner.select(fallback, 256, 16, gpuLimits, 803_088, estimateTile);
    assert.equal(select(), undefined);
    planner.observe(fallback, times);
    assert.equal(select(), undefined);
    planner.observe(fallback, times);
    const upgraded = select();
    assert.equal(upgraded.tiles.length, count);
    assert.ok(upgraded.inputPixelCount < fallback.inputPixelCount);
    assertExactCoverage(upgraded, width, height);
  }
});

test('rejects oversized storage bindings and dispatches even when the whole tile is fast enough', () => {
  const fallback = planTileGrid(1280, 720, 432, 96);
  for (const limits of [
    { ...gpuLimits, maxComputeWorkgroupsPerDimension: 12_000 },
    { ...gpuLimits, maxStorageBufferBindingSize: 48 * 1024 * 1024 }
  ]) {
    const planner = new DefaultGPUTilePlanner(1280, 720);
    planner.observe(fallback, fallback.tiles.map(() => 0.2));
    planner.observe(fallback, fallback.tiles.map(() => 0.2));
    const upgraded = planner.select(fallback, 256, 16, limits, 803_088, estimateTile);
    assert.ok(upgraded.tiles.length > 1);
    assert.ok(upgraded.tiles.length < fallback.tiles.length);
  }
});

test('keeps the expanded layout through timing jitter and shrinks on sustained overruns', () => {
  const width = 1280;
  const height = 720;
  const planner = new DefaultGPUTilePlanner(width, height);
  const fallback = planTileGrid(width, height, 432, 96);
  const select = () => planner.select(fallback, 256, 16, gpuLimits, 803_088, estimateTile);
  const observe = (plan, wholeImageMs) => planner.observe(plan, plan.tiles.map(({ input }) =>
    wholeImageMs * (input.width * input.height) / (width * height)
  ));
  observe(fallback, 12);
  observe(fallback, 12);
  const whole = select();
  assert.equal(whole.tiles.length, 1);

  for (const time of [14, 13, 15, 12, 15.5, 16.5, 15.5, 16.5, 15.5]) {
    observe(whole, time);
    assert.equal(select(), whole);
  }
  for (const time of [20, 20]) {
    observe(whole, time);
    assert.equal(select(), whole);
  }
  observe(whole, 20);
  const smaller = select();
  assert.ok(smaller.tiles.length > whole.tiles.length);
  for (const time of [15, 12, 15, 12, 15, 12]) {
    observe(smaller, time);
    assert.equal(select(), smaller);
  }
  observe(smaller, 12);
  assert.equal(select(), whole);
});

test('ignores the workspace cold frame and waits for two usable observations', () => {
  const width = 1280;
  const height = 720;
  const planner = new DefaultGPUTilePlanner(width, height);
  const fallback = planTileGrid(width, height, 432, 96);
  const select = () => planner.select(fallback, 256, 16, gpuLimits, 803_088, estimateTile);
  const times = fallback.tiles.map(({ input }) => input.width * input.height * 0.0000115);
  planner.observe(fallback, times.map(() => 500), true);
  planner.observe(fallback, times);
  planner.observe(fallback, times.map(() => NaN));
  assert.equal(planner.hasWarmTimings, false);
  assert.equal(select(), undefined);
  planner.observe(fallback, times);
  assert.equal(planner.hasWarmTimings, true);
  const whole = select();
  assert.equal(whole.tiles.length, 1);
  planner.observe(whole, [500], true);
  assert.equal(select(), whole);
  assert.equal(planner.hasWarmTimings, false);
  planner.observe(whole, [12]);
  planner.observe(whole, [12]);
  assert.equal(select(), whole);
  assert.equal(planner.hasWarmTimings, true);
});

test('checks a plausible whole tile before switching to strips, even inside the growth margin', () => {
  const width = 960;
  const height = 540;
  const planner = new DefaultGPUTilePlanner(width, height);
  const fallback = planTileGrid(width, height, 432, 96);
  const cost = 14.5 / (width * 544);
  const timesFor = (plan) => plan.tiles.map(({ input }) => input.width * input.height * cost);
  const select = (confirmWhole) => planner.select(fallback, 256, 16, gpuLimits, 803_088, estimateTile, confirmWhole);
  planner.observe(fallback, timesFor(fallback));
  planner.observe(fallback, timesFor(fallback));
  assert.ok((select(false) ?? fallback).tiles.length > 1);
  const whole = select(true);
  assert.equal(whole.tiles.length, 1);
  planner.observe(whole, [20], true);
  for (let i = 0; i < 3; i++) planner.observe(whole, [20]);
  const smaller = select(true) ?? fallback;
  assert.ok(smaller.tiles.length > 1);
  planner.observe(smaller, [], true);
  planner.observe(smaller, timesFor(smaller));
  planner.observe(smaller, timesFor(smaller));
  assert.ok((select(true) ?? fallback).tiles.length > 1);
});

function assertExactCoverage(plan, width, height) {
  const coverage = new Uint8Array(width * height);
  for (const tile of plan.tiles) {
    const { input, output } = tile;
    assert.ok(input.x >= 0 && input.y >= 0);
    assert.ok(output.x >= input.x && output.y >= input.y);
    assert.ok(output.x + output.width <= input.x + input.width);
    assert.ok(output.y + output.height <= input.y + input.height);
    for (let y = output.y; y < output.y + output.height; y++) {
      for (let x = output.x; x < output.x + output.width; x++) {
        coverage[y * width + x]++;
      }
    }
  }
  assert.ok(coverage.every((count) => count === 1));
}

test('plans a balanced boundary-aware 3 by 2 grid for 720p', () => {
  const plan = planTileGrid(1280, 720, 432, 96);

  assert.equal(plan.columns, 3);
  assert.equal(plan.rows, 2);
  assert.equal(plan.tiles.length, 6);
  assert.equal(plan.overlap, 96);
  assert.equal(plan.inputShapeCount, 2);
  assert.equal(plan.inputPixelCount, 1_573_888);
  assert.deepEqual(
    plan.tiles.map((tile) => tile.output),
    [
      { x: 0, y: 0, width: 427, height: 360 },
      { x: 427, y: 0, width: 426, height: 360 },
      { x: 853, y: 0, width: 427, height: 360 },
      { x: 0, y: 360, width: 427, height: 360 },
      { x: 427, y: 360, width: 426, height: 360 },
      { x: 853, y: 360, width: 427, height: 360 }
    ]
  );
  assert.deepEqual(
    plan.tiles.map((tile) => tile.input),
    [
      { x: 0, y: 0, width: 528, height: 464 },
      { x: 320, y: 0, width: 640, height: 464 },
      { x: 752, y: 0, width: 528, height: 464 },
      { x: 0, y: 256, width: 528, height: 464 },
      { x: 320, y: 256, width: 640, height: 464 },
      { x: 752, y: 256, width: 528, height: 464 }
    ]
  );
  assertExactCoverage(plan, 1280, 720);
});

test('uses overlap only on sides shared with another tile', () => {
  const plan = planTileGrid(1280, 720, 432, 80);
  const [topLeft, topMiddle, topRight] = plan.tiles;

  assert.equal(topLeft.input.x, 0);
  assert.equal(topLeft.input.y, 0);
  assert.ok(topLeft.input.width >= topLeft.output.width + 80);
  assert.ok(topMiddle.output.x - topMiddle.input.x >= 80);
  assert.ok(
    topMiddle.input.x + topMiddle.input.width -
      (topMiddle.output.x + topMiddle.output.width) >= 80
  );
  assert.equal(topRight.input.x + topRight.input.width, 1280);
  assert.equal(plan.tiles.at(-1).input.y + plan.tiles.at(-1).input.height, 720);
  assertExactCoverage(plan, 1280, 720);
});

test('aligns uneven tile origins and padded ends without losing halo or output coverage', () => {
  for (const [width, height, edge, overlap] of [[1300, 721, 432, 80], [960, 540, 512, 96], [317, 283, 32, 96]]) {
    const plan = planTileGrid(width, height, edge, overlap);
    assert.ok(plan.tiles.length > 1);
    assert.ok(plan.inputShapeCount <= 2);
    for (const { input, output } of plan.tiles) {
      for (const [start, length, outStart, outLength, imageSize] of [
        [input.x, input.width, output.x, output.width, width],
        [input.y, input.height, output.y, output.height, height]
      ]) {
        assert.equal(start % 16, 0);
        assert.equal(length % 16, 0);
        assert.ok(start <= Math.max(0, outStart - overlap));
        assert.ok(start + length >= Math.min(imageSize, outStart + outLength + overlap));
        assert.ok(start + length <= Math.ceil(imageSize / 16) * 16);
      }
    }
    assertExactCoverage(plan, width, height);
  }
});

test('aligns single-tile inputs while keeping output within the original image', () => {
  for (const [width, height] of [[300, 300], [7, 9]]) {
    const plan = planTileGrid(width, height, 432, 80);

    assert.equal(plan.tiles.length, 1);
    const { input, output } = plan.tiles[0];
    assert.equal(input.width % 16, 0);
    assert.equal(input.height % 16, 0);
    assert.equal(output.x, 0);
    assert.equal(output.y, 0);
    assert.equal(output.width, width);
    assert.equal(output.height, height);
    assert.ok(input.x + input.width >= width);
    assert.ok(input.y + input.height >= height);
    assertExactCoverage(plan, width, height);
  }
});

test('keeps aligned single and multi-tile dimensions unchanged', () => {
  for (const size of [320, 600]) {
    const plan = planTileGrid(size, size, 432, 80);
    assert.ok(plan.tiles.every(({ input }) =>
      input.width % 16 === 0 && input.height % 16 === 0));
    assertExactCoverage(plan, size, size);
  }
});

test('buckets common 1080p boundary shapes without exceeding the cache', () => {
  const plan = planTileGrid(1920, 1080, 432, 96);

  assert.equal(plan.columns, 5);
  assert.equal(plan.rows, 3);
  assert.equal(plan.inputShapeCount, 2);
  assert.equal(plan.inputPixelCount, 4_285_440);
  assert.deepEqual(
    [...new Set(plan.tiles.map(({ input }) => `${input.width}x${input.height}`))],
    ['576x464', '576x560']
  );
  assertExactCoverage(plan, 1920, 1080);
});

test('validates planner inputs', () => {
  assert.throws(() => planTileGrid(0, 720, 432, 96));
  assert.throws(() => planTileGrid(1280, -1, 432, 96));
  assert.throws(() => planTileGrid(1280, 720, 0, 96));
  assert.throws(() => planTileGrid(1280, 720, 432, -1));
});
