// Self-check for walker.js: he can stand still, and the "circle the mouse" gait moves him forward.
const assert = require('assert');
const W = require('./walker');

function run(control, seconds) {
  const sim = W.create();
  while (sim.t < seconds && !sim.fallen && !sim.won) W.step(sim, control(sim.t));
  return sim;
}

const stand = run(() => W.fromMouse(0.3, 0), 10);
console.log('stand still 10s: fallen =', stand.fallen, 'drift', W.distance(stand).toFixed(2), 'm');
assert(!stand.fallen, 'he should be able to stand with the mouse held still');

// clockwise mouse circles on screen (top -> right -> bottom -> left), about 1.2 per second
const walk = run(t => W.fromMouse(0.8 * Math.sin(2 * Math.PI * 1.2 * t), -0.8 * Math.cos(2 * Math.PI * 1.2 * t)), 40);
console.log('circle gait:', W.distance(walk).toFixed(1), 'm in', walk.t.toFixed(1), 's, won =', walk.won);
assert(W.distance(walk) > 10, 'clockwise circles should walk him well down the track');
console.log('ok');
