// Reinforcement learning: PPO (Proximal Policy Optimization), written from scratch.
// Runs in the browser (window.RL, after walker.js and ai.js) and in Node (require('./rl')).
//
// Evolution only sees one score per attempt. PPO learns from every moment instead:
//   1. The "actor" is the same brain shape as evolution uses (23 -> 16 -> 10). It outputs the average
//      muscle command, and we add a little random noise so it tries slight variations (exploration).
//   2. Every 1/60 s the body gets a reward: + for real progress and real steps, - for skating, a big - for falling.
//   3. The "critic" is a second network that learns to predict how much reward is still to come from here.
//      When it predicts a lot and then he falls, that was a mistake; when it predicts little and he does well, a good move.
//   4. After each batch of experience, every action is scored as better or worse than the critic expected
//      (the "advantage"), and backpropagation nudges the actor to make better-than-expected actions more likely
//      and worse ones less likely. PPO "clips" each nudge so one batch can't wreck what it already knows.
(function (root) {
  const node = typeof module !== 'undefined';
  const Walker = node ? require('./walker') : root.Walker, AI = node ? require('./ai') : root.AI;
  const ACTOR = AI.LAYERS, CRITIC = [AI.INPUTS, 32, 1], LOG2PI = Math.log(2 * Math.PI);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

  // ---- a tiny neural network, stored in the same flat layout as an evolution genome:
  //      for each neuron, its input weights then its bias. So AI.think() and the brain picture work on it too.
  const size = layers => layers.slice(1).reduce((n, s, i) => n + s * (layers[i] + 1), 0);
  function init(layers, outScale) {
    const p = new Float32Array(size(layers));
    let k = 0;
    layers.slice(1).forEach((s, l) => {
      const fan = layers[l] + 1, scale = l === layers.length - 2 ? outScale : 1;
      for (let j = 0; j < s; j++) { for (let i = 0; i < fan - 1; i++) p[k++] = gauss() / Math.sqrt(fan) * scale; p[k++] = 0; }
    });
    return p;
  }
  // hidden layers use tanh; the output is tanh (actor: muscles in -1..1) or linear (critic: any number)
  function forward(p, layers, x, linearOut) {
    const acts = [Float64Array.from(x)];
    let k = 0;
    for (let l = 1; l < layers.length; l++) {
      const prev = acts[l - 1], out = new Float64Array(layers[l]), last = l === layers.length - 1;
      for (let j = 0; j < out.length; j++) {
        let z = 0;
        for (let i = 0; i < prev.length; i++) z += prev[i] * p[k++];
        z += p[k++];
        out[j] = last && linearOut ? z : Math.tanh(z);
      }
      acts.push(out);
    }
    return acts;
  }
  // backpropagation: given d(loss)/d(output), add d(loss)/d(every weight) into grad
  function backward(p, layers, acts, dOut, grad, linearOut) {
    let d = Float64Array.from(dOut, (g, j) => linearOut ? g : g * (1 - acts[acts.length - 1][j] ** 2));
    let end = p.length;
    for (let l = layers.length - 1; l >= 1; l--) {
      const fan = layers[l - 1] + 1, start = end - layers[l] * fan, prev = acts[l - 1], dPrev = new Float64Array(prev.length);
      for (let j = 0; j < layers[l]; j++) {
        const o = start + j * fan;
        for (let i = 0; i < fan - 1; i++) { grad[o + i] += d[j] * prev[i]; dPrev[i] += d[j] * p[o + i]; }
        grad[o + fan - 1] += d[j];
      }
      if (l > 1) d = Float64Array.from(dPrev, (g, i) => g * (1 - prev[i] ** 2));
      end = start;
    }
  }
  // Adam: gradient descent with momentum and a per-weight step size
  function adam(p) {
    const m = new Float64Array(p.length), v = new Float64Array(p.length);
    let t = 0;
    const step = (grad, lr) => {
      t++;
      for (let i = 0; i < p.length; i++) {
        m[i] = 0.9 * m[i] + 0.1 * grad[i]; v[i] = 0.999 * v[i] + 0.001 * grad[i] ** 2;
        p[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8);
      }
    };
    step.reset = () => { m.fill(0); v.fill(0); t = 0; }; // forget momentum, e.g. after going back to a saved brain
    return step;
  }
  const clipNorm = (g, max) => { const n = Math.sqrt(g.reduce((s, x) => s + x * x, 0)); if (n > max) for (let i = 0; i < g.length; i++) g[i] *= max / n; };

  // ---- the learner
  function agent(o = {}) {
    const A = {
      actor: init(ACTOR, 0.1), critic: init(CRITIC, 1), logStd: new Float64Array(ACTOR[2]).fill(-0.7),
      batch: 2048, epochs: 8, minibatch: 256, gamma: 0.99, lambda: 0.95, clip: 0.2, lrActor: 3e-4, lrCritic: 1e-3,
      auto: o.assist == null, assist: o.assist ?? 200, updates: 0, total: 0, mastered: 0, keep: { help: -1 }, history: [], buf: [], ep: null, done: [],
    };
    const optActor = adam(A.actor), optCritic = adam(A.critic), optStd = adam(A.logStd);
    A.value = obs => forward(A.critic, CRITIC, obs, true)[2][0];

    function newAttempt() {
      let pending = null;
      // the exploring policy: average command from the actor, plus noise; remembers what it did for learning
      const ep = AI.attempt(A.actor, A.assist, obs => {
        const acts = forward(A.actor, ACTOR, obs), mean = acts[2], act = new Float64Array(mean.length);
        let logp = 0;
        for (let k = 0; k < act.length; k++) {
          const s = Math.exp(A.logStd[k]), e = gauss();
          act[k] = mean[k] + s * e;
          logp += -0.5 * e * e - A.logStd[k] - 0.5 * LOG2PI;
        }
        pending = { obs, act, logp, val: A.value(obs) };
        return [acts[0], acts[1], act];
      });
      ep.prev = { walked: 0, drag: 0, steps: 0 };
      ep.take = () => { const p = pending; pending = null; return p; };
      ep.ret = 0;
      return ep;
    }

    // run the body for up to n physics steps, learning whenever a batch is full; returns stats of any update made
    A.train = n => {
      let stats = null;
      for (let s = 0; s < n; s++) {
        if (A.buf.length >= A.batch) { const g = update(); let r; while (!(r = g.next()).done); stats = r.value; }
        collect();
      }
      return stats;
    };
    // browser version: work until the clock says stop, so the page can draw between slices.
    // The learning update is done one minibatch at a time instead of freezing the page.
    A.work = (now, until) => {
      while (now() < until) {
        if (A.learning) { const r = A.learning.next(); if (r.done) { A.learning = null; return r.value; } continue; }
        if (A.buf.length >= A.batch) { A.learning = update(); continue; }
        for (let k = 0; k < 10 && A.buf.length < A.batch; k++) collect();
      }
      return null;
    };

    function collect() {
        A.total++;
        if (!A.ep) A.ep = newAttempt();
        const ep = A.ep;
        ep.step();
        const tr = ep.take(), w = ep.walked();
        // reward for this moment: progress that real steps explain, a bonus per step, a cost for skating, a big cost for falling
        let r = 2 * (w - ep.prev.walked) + 0.5 * (ep.steps - ep.prev.steps) - 1.5 * (ep.drag - ep.prev.drag);
        if (ep.why === 'fell') r -= 2;
        if (ep.sim.won && w >= Walker.GOAL) r += 5;
        ep.prev = { walked: w, drag: ep.drag, steps: ep.steps };
        ep.ret += r;
        tr.rew = r;
        tr.terminal = ep.why === 'fell' || ep.why === 'finished' || ep.why === 'stalled';
        tr.next = ep.why === 'out of time' ? A.value(Walker.sense(ep.sim)) : null; // cut short by the clock: estimate the rest
        A.buf.push(tr);
        if (ep.done) { A.done.push({ walked: w, steps: ep.steps, why: ep.why, ret: ep.ret, x: ep.sim.torso.getPosition().x }); A.ep = null; }
    }

    function* update() {
      const B = A.buf, n = B.length;
      // the attempt still running gets the critic's estimate of what's left
      if (A.ep && !B[n - 1].terminal && B[n - 1].next == null) B[n - 1].next = A.value(Walker.sense(A.ep.sim));
      // advantages (GAE): how much better each moment went than the critic expected
      const adv = new Float64Array(n), ret = new Float64Array(n);
      let gae = 0;
      for (let t = n - 1; t >= 0; t--) {
        const b = B[t], nextV = b.terminal ? 0 : b.next != null ? b.next : B[t + 1].val;
        const cont = b.terminal || b.next != null ? 0 : 1;
        const delta = b.rew + A.gamma * nextV - b.val;
        gae = delta + A.gamma * A.lambda * cont * gae;
        adv[t] = gae; ret[t] = gae + b.val;
      }
      const mean = adv.reduce((a, b) => a + b) / n, sd = Math.sqrt(adv.reduce((a, b) => a + (b - mean) ** 2, 0) / n) + 1e-8;
      for (let t = 0; t < n; t++) adv[t] = (adv[t] - mean) / sd;

      const gA = new Float64Array(A.actor.length), gC = new Float64Array(A.critic.length), gS = new Float64Array(A.logStd.length);
      const idx = [...Array(n).keys()];
      let clipped = 0, seen = 0;
      for (let e = 0; e < A.epochs; e++) {
        for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
        for (let m0 = 0; m0 < n; m0 += A.minibatch) {
          gA.fill(0); gC.fill(0); gS.fill(0);
          const mb = idx.slice(m0, m0 + A.minibatch);
          for (const t of mb) {
            const b = B[t], acts = forward(A.actor, ACTOR, b.obs), mu = acts[2];
            let logp = 0;
            for (let k = 0; k < mu.length; k++) logp += -0.5 * ((b.act[k] - mu[k]) / Math.exp(A.logStd[k])) ** 2 - A.logStd[k] - 0.5 * LOG2PI;
            const ratio = Math.exp(logp - b.logp), a = adv[t];
            // PPO clip: once this action is already much more (or less) likely than before, stop pushing it
            const active = !((a > 0 && ratio > 1 + A.clip) || (a < 0 && ratio < 1 - A.clip));
            seen++; if (!active) clipped++;
            if (active) {
              const dLogp = -ratio * a / mb.length, dMu = new Float64Array(mu.length);
              for (let k = 0; k < mu.length; k++) {
                const s2 = Math.exp(2 * A.logStd[k]), diff = b.act[k] - mu[k];
                dMu[k] = dLogp * diff / s2;
                gS[k] += dLogp * (diff * diff / s2 - 1);
              }
              backward(A.actor, ACTOR, acts, dMu, gA);
            }
            const cActs = forward(A.critic, CRITIC, b.obs, true);
            backward(A.critic, CRITIC, cActs, [(cActs[2][0] - ret[t]) / mb.length], gC, true);
            if (seen % 64 === 0) yield; // let the page draw a frame now and then
          }
          clipNorm(gA, 0.5); clipNorm(gC, 0.5);
          optActor(gA, A.lrActor); optCritic(gC, A.lrCritic); optStd(gS, A.lrActor);
          for (let k = 0; k < A.logStd.length; k++) A.logStd[k] = Math.max(-2.5, Math.min(0, A.logStd[k]));
        }
      }
      A.buf = [];
      A.updates++;
      const D = A.done.length ? A.done : [{ walked: 0, steps: 0, why: 'running', ret: 0 }];
      const best = D.reduce((a, b) => b.walked > a.walked ? b : a);
      const h = {
        gen: A.updates, attempts: A.done.length, best: best.walked, steps: best.steps,
        mean: D.reduce((s, d) => s + d.walked, 0) / D.length, ret: D.reduce((s, d) => s + d.ret, 0) / D.length,
        fell: A.done.filter(d => d.why === 'fell').length, finished: A.done.filter(d => d.why === 'finished').length,
        assist: A.assist, noise: Math.exp(A.logStd.reduce((a, b) => a + b) / A.logStd.length), clipped: clipped / seen,
        falls: A.done.filter(d => d.why === 'fell').map(d => d.x),
      };
      // Test run: the brain with the noise switched off, so we see what it really can do (not a lucky practice run).
      const test = AI.attempt(A.actor, A.assist);
      while (!test.done) { for (let k = 0; k < 60 && !test.done; k++) test.step(); yield; }
      h.test = test.walked(); h.testSteps = test.steps; h.testWhy = test.why;

      // Keep the best brain so far (RL's version of evolution's elites). If the brain stays much worse
      // than its best for 5 updates in a row, go back to the saved best instead of drifting further.
      if (A.keep.help !== A.assist) A.keep = { help: A.assist, test: -1, bad: 0 }; // new difficulty, new record
      if (h.test >= A.keep.test) A.keep = { ...A.keep, test: h.test, bad: 0, actor: A.actor.slice(), critic: A.critic.slice(), logStd: A.logStd.slice() };
      else if (h.test < A.keep.test * 0.6 && ++A.keep.bad >= 5) {
        A.actor.set(A.keep.actor); A.critic.set(A.keep.critic); A.logStd.set(A.keep.logStd);
        optActor.reset(); optCritic.reset(); optStd.reset();
        // and be more careful from here: smaller learning steps, gentler exploration noise
        A.lrActor = Math.max(2e-5, A.lrActor * 0.5); A.lrCritic = Math.max(1e-4, A.lrCritic * 0.5);
        for (let k = 0; k < A.logStd.length; k++) A.logStd[k] = Math.max(-2.5, A.logStd[k] - 0.15);
        A.keep.bad = 0; h.restored = A.keep.test;
      } else if (h.test >= A.keep.test * 0.6) A.keep.bad = 0;

      // Training wheels come off only when the noise-free test walks 20 m three updates in a row (mastery, not luck).
      A.mastered = h.test >= 20 ? A.mastered + 1 : 0;
      if (A.auto && A.mastered >= 3) { A.assist = AI.wheels(A.assist, h.test); A.mastered = 0; }

      A.history.push(h);
      A.done = [];
      return h;
    }
    return A;
  }

  const api = { agent, forward, backward, init, size, ACTOR, CRITIC };
  if (node) module.exports = api; else root.RL = api;
})(this);
