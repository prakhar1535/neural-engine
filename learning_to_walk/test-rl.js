// Self-check for rl.js: backpropagation matches numerical gradients, the actor is a valid brain, and PPO improves.
// Usage: node test-rl.js [physics steps, default 300000] [balance help 0-200, default auto]
const assert = require('assert');
const RL = require('./rl'), AI = require('./ai');

// 1. gradient check: nudge each weight a tiny bit and compare with what backward() says
for (const [layers, linear] of [[RL.ACTOR, false], [RL.CRITIC, true]]) {
  const p = RL.init(layers, 1), x = Array.from({ length: layers[0] }, () => Math.random() * 2 - 1);
  const w = Array.from({ length: layers[layers.length - 1] }, () => Math.random() * 2 - 1);
  const loss = () => RL.forward(p, layers, x, linear).at(-1).reduce((s, o, j) => s + o * w[j], 0);
  const grad = new Float64Array(p.length);
  RL.backward(p, layers, RL.forward(p, layers, x, linear), w, grad, linear);
  let worst = 0;
  for (let i = 0; i < p.length; i += 7) {
    const keep = p[i]; p[i] = keep + 1e-3; const up = loss(); p[i] = keep - 1e-3; const down = loss(); p[i] = keep;
    worst = Math.max(worst, Math.abs((up - down) / 2e-3 - grad[i]));
  }
  console.log(`gradient check ${layers.join('-')}: worst error ${worst.toExponential(1)}`);
  assert(worst < 1e-3, 'backpropagation must match numerical gradients');
}

// 2. the actor uses the same layout as an evolution genome, so AI.think gives the same muscles
const ag = RL.agent(), x = Array.from({ length: AI.INPUTS }, () => Math.random());
assert(RL.forward(ag.actor, RL.ACTOR, x)[2].every((v, k) => Math.abs(v - AI.think(ag.actor, x)[2][k]) < 1e-5));

// 3. learning: average distance per attempt should go up
const STEPS = +process.argv[2] || 300000, help = process.argv[3];
const A = RL.agent(help == null || help === 'auto' ? {} : { assist: +help }), t0 = Date.now();
for (let done = 0; done < STEPS; done += 2048) {
  const h = A.train(2048);
  if (h && (h.gen % 10 === 1 || done + 2048 >= STEPS))
    console.log(`update ${h.gen}: test ${h.test.toFixed(1)} m (${h.testSteps} steps, ${h.testWhy}), practice avg ${h.mean.toFixed(2)} m, help ${h.assist}, noise ${h.noise.toFixed(2)}`);
  if (h && h.restored != null) console.log(`  update ${h.gen}: brain got worse for 5 updates, went back to the saved best (${h.restored.toFixed(1)} m)`);
}
const H = A.history, early = H.slice(0, 5), late = H.slice(-5), avg = a => a.reduce((s, h) => s + h.mean, 0) / a.length;
const finishes = H.filter(h => h.testWhy === 'finished').length, lastFinish = H.findLastIndex(h => h.testWhy === 'finished');
console.log(`noise-free test finished in ${finishes} of ${H.length} updates${lastFinish >= 0 ? `; after the first finish, ${H.slice(H.findIndex(h => h.testWhy === 'finished')).filter(h => h.testWhy === 'finished').length} of ${H.length - H.findIndex(h => h.testWhy === 'finished')} tests finished` : ''}`);
console.log(`${STEPS} steps in ${((Date.now() - t0) / 1000).toFixed(0)} s. Avg distance: first 5 updates ${avg(early).toFixed(2)} m, last 5 ${avg(late).toFixed(2)} m`);
assert(avg(late) > avg(early), 'PPO should improve the average attempt');
console.log('ok');
