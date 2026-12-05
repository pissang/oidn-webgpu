const INITIAL_MS_PER_WORK = 1e-9;
const HEADROOM = 1.2;
const WINDOW = 8;

interface StageWork {
  stage: number;
  work: number;
}

export class LayeredPacing {
  private _rates = new Map<number, number[]>();

  private _rate(stage: number) {
    const observations = this._rates.get(stage);
    if (!observations?.length) return INITIAL_MS_PER_WORK;
    const sorted = observations.toSorted((a, b) => a - b);
    return sorted[Math.ceil(sorted.length * 0.75) - 1];
  }

  next(jobs: readonly StageWork[], first: number, targetMs: number) {
    let end = first;
    let expected = 0;
    const stageRates = new Map<number, number>();
    while (end < jobs.length) {
      const { stage, work } = jobs[end];
      const rate = stageRates.get(stage) ?? this._rate(stage);
      const cost = rate * work;
      if (end > first && (expected + cost) * HEADROOM > targetMs) break;
      expected += cost;
      stageRates.set(stage, rate);
      end++;
    }
    return { end, expected, stageRates };
  }

  observe(batch: ReturnType<LayeredPacing['next']>, durationMs: number) {
    if (!(durationMs > 0 && Number.isFinite(durationMs))) return;
    const correction = Math.max(0.25, Math.min(4, durationMs / batch.expected));
    for (const [stage, rate] of batch.stageRates) {
      const sample = rate * correction;
      let observations = this._rates.get(stage);
      if (!observations) this._rates.set(stage, observations = []);
      observations.push(sample);
      if (observations.length > WINDOW) observations.shift();
    }
  }
}
