// Self-check for ai.js: the network has the right shape, and evolution makes walkers better over generations.
// Usage: node test-ai.js [generations] [balance help 0-200, or auto]
const assert = require('assert');
const AI = require('./ai');
const Walker = require('./walker');

assert.strictEqual(AI.INPUTS, Walker.sense(Walker.create()).length, 'senses and network inputs must match');
assert.strictEqual(AI.GENES, 24 * 16 + 17 * 10);
const acts = AI.think(AI.randomGenome(), new Array(AI.INPUTS).fill(0.5));
assert.deepStrictEqual(acts.map(a => a.length), AI.LAYERS);
assert(acts[2].every(v => v >= -1 && v <= 1), 'muscles stay in -1..1');

const GENS = +process.argv[2] || 15, AUTO = process.argv[3] === 'auto', pop0 = 0,
  ASSIST_START = AUTO ? 200 : +(process.argv[3] ?? 200), pop = AI.population(40), t0 = Date.now();
let first = 0, last = 0, steps = 0, champ = null, ASSIST = ASSIST_START;
for (let g = 0; g < GENS; g++) {
  const runs = pop.genomes.map(genome => {
    const a = AI.attempt(genome, ASSIST);
    while (!a.done) { a.step(); steps++; }
    return a;
  });
  const scores = runs.map(a => a.fitness()), b = runs[scores.indexOf(Math.max(...scores))];
  if (g === 0) first = scores[runs.indexOf(b)];
  last = Math.max(...scores);
  champ = b.genome;
  console.log(`gen ${g}: best ${b.best.toFixed(1)} m (${b.why}), ${b.steps} steps, skated ${b.drag.toFixed(2)} m, score ${last.toFixed(2)}, help ${ASSIST}`);
  pop.next(scores);
  if (AUTO) ASSIST = AI.wheels(ASSIST, b.walked());
}
// replay the champion and measure how much it really bends its knees
const r = AI.attempt(champ, ASSIST);
let kneeMin = 0;
while (!r.done) { r.step(); kneeMin = Math.min(kneeMin, r.sim.joints[1].getJointAngle(), r.sim.joints[4].getJointAngle()); }
console.log(`champion: ${r.best.toFixed(1)} m, ${r.steps} steps, deepest knee bend ${(-kneeMin * 180 / Math.PI).toFixed(0)} deg`);
const secs = (Date.now() - t0) / 1000;
console.log(`${GENS} generations in ${secs.toFixed(1)} s, ${(steps / secs).toFixed(0)} physics steps/s`);
assert(last > first, 'the best walker should improve across generations');
console.log('ok');
