// The brain and how it learns. Runs in the browser (window.AI, after walker.js) and in Node (require('./ai')).
//
// Brain: a small neural network. 23 senses -> 16 "thinking" neurons -> 10 muscles.
//   Each neuron adds up its inputs times a weight, plus a bias, and squashes the sum with tanh into -1..1.
//   All weights and biases together (554 numbers) are the brain's "genome".
// Learning: neuroevolution. Try a whole generation of brains, score each by how far it walked,
//   keep the best few unchanged, and fill the rest with mixed-and-mutated copies of good ones. Repeat.
(function (root) {
  const Walker = typeof module !== 'undefined' ? require('./walker') : root.Walker;
  const Gait = typeof module !== 'undefined' ? require('./gait') : root.Gait;

  const INPUTS = Walker.SENSES.reduce((n, [, k]) => n + k, 0), HIDDEN = 16, OUTPUTS = Walker.JOINTS.length;
  const LAYERS = [INPUTS, HIDDEN, OUTPUTS];
  const GENES = LAYERS.slice(1).reduce((n, size, i) => n + size * (LAYERS[i] + 1), 0);
  const MAX_T = 30, STALL_T = 3, SKATE_COST = 1.5, STRIDE_MAX = 0.9;
  // Walking-quality rules (added after the AI learned a stiff, feet-together shuffle):
  //   a step only counts if the foot was lifted (MIN_LIFT) and lands at least MIN_STRIDE ahead of the other foot;
  //   a stance foot may barely slide (SKATE_SLACK); muscle effort costs energy (ENERGY_COST per joule);
  //   moving like the reference walk earns IMIT_W points per second of perfect match.
  const MIN_STRIDE = 0.2, MIN_LIFT = 0.03, SKATE_SLACK = 0.1, ENERGY_COST = 0.0003, IMIT_W = 0.5;
  // (tuned on data: the shuffle uses LESS energy per metre than a real stride, so energy cost stays tiny; it only stops flailing)
  // How much each joint counts when comparing with the reference walk: legs most, arms a little.
  const IMIT_JOINTS = [1, 1, 0.3, 1, 1, 0.3, 0.3, 0.1, 0.3, 0.1];// an attempt ends after 30 s, or if it makes no progress for 3 s

  const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

  function randomGenome() {
    const g = new Float32Array(GENES);
    let k = 0;
    LAYERS.slice(1).forEach((size, l) => {
      const fanIn = LAYERS[l] + 1;
      for (let i = 0; i < size * fanIn; i++) g[k++] = gauss() / Math.sqrt(fanIn) * 1.5;
    });
    return g;
  }

  // Returns every layer's activations, so the page can draw what each neuron is doing.
  function think(genome, input) {
    const acts = [Float32Array.from(input)];
    let k = 0;
    for (let l = 1; l < LAYERS.length; l++) {
      const prev = acts[l - 1], out = new Float32Array(LAYERS[l]);
      for (let j = 0; j < out.length; j++) {
        let sum = 0;
        for (let i = 0; i < prev.length; i++) sum += prev[i] * genome[k++];
        out[j] = Math.tanh(sum + genome[k++]); // last weight of each neuron is its bias
      }
      acts.push(out);
    }
    return acts;
  }

  // Weight from neuron i in layer l-1 to neuron j in layer l (for drawing the connections).
  function weight(genome, l, i, j) {
    let k = 0;
    for (let m = 1; m < l; m++) k += LAYERS[m] * (LAYERS[m - 1] + 1);
    return genome[k + j * (LAYERS[l - 1] + 1) + i];
  }

  // Tasks: what an attempt is trying to do, how it ends, and how it's scored.
  //   walk:  get 25 m down the track with real steps (score in metres)
  //   stand: stay upright on the spot for 15 s with no help (score in seconds)
  const STAND_T = 15;
  const TASKS = {
    walk: { unit: 'm', goal: Walker.GOAL },
    stand: { unit: 's', goal: STAND_T },
  };

  // One attempt: a fresh body driven by one brain until it falls, finishes, times out or stalls.
  // policy (optional) replaces think(): reinforcement learning passes one that adds exploration noise.
  function attempt(genome, assist, policy, terrain, task = 'walk') {
    const sim = Walker.create({ terrain });
    sim.assist = assist;
    const a = { sim, genome, task, acts: null, best: 0, bestT: 0, done: false, why: '', drag: 0, steps: 0, lastFoot: '', down: { footL: true, footR: true },
      lift: { footL: 0, footR: 0 }, strides: [], lifts: [], energy: 0, imit: 0, kneeBend: 0, coach: task === 'walk' ? Gait.coach() : null };
    a.step = () => {
      if (a.done) return;
      a.acts = policy ? policy(Walker.sense(sim)) : think(genome, Walker.sense(sim));
      // imitation: compare the brain's muscle commands with what the coach would command right now, in this same situation
      if (a.coach) {
        const want = a.coach(sim), out = a.acts[a.acts.length - 1];
        let err = 0, wsum = 0;
        want.forEach((w, i) => { err += IMIT_JOINTS[i] * (Math.max(-1, Math.min(1, out[i])) - w) ** 2; wsum += IMIT_JOINTS[i]; });
        a.match = Math.exp(-3 * err / wsum); // 1 = exactly what the coach would do, near 0 = nothing like it
        a.imit += a.match * Walker.DT;
      }
      Walker.step(sim, a.acts[a.acts.length - 1]);
      for (const f of ['footL', 'footR']) {
        const foot = f === 'footL' ? sim.L.foot : sim.R.foot, other = f === 'footL' ? sim.R.foot : sim.L.foot, on = sim.touch[f] > 0;
        const fp = foot.getPosition(), clearance = fp.y - 0.03 - Walker.groundY(fp.x, sim.terrain);
        // skating: a foot sliding along the ground while it carries weight. Real stance feet stay planted.
        if (on) a.drag += Math.max(0, Math.abs(foot.getLinearVelocity().x) - SKATE_SLACK) * Walker.DT;
        else a.lift[f] = Math.max(a.lift[f], clearance);
        // a step: a lifted foot lands a real stride ahead of the other one, alternating left and right
        if (on && !a.down[f]) {
          const stride = fp.x - other.getPosition().x;
          if (a.lastFoot !== f && stride >= MIN_STRIDE && a.lift[f] >= MIN_LIFT) { a.steps++; a.lastFoot = f; a.strides.push(stride); a.lifts.push(a.lift[f]); }
          a.lift[f] = 0;
        }
        a.down[f] = on;
      }
      // effort: sum of |torque x speed| over all joints (joules), and the deepest knee bend
      for (const j of sim.joints) a.energy += Math.abs(j.getMotorTorque(1 / (Walker.DT / 2)) * j.getJointSpeed()) * Walker.DT;
      a.kneeBend = Math.max(a.kneeBend, -sim.joints[1].getJointAngle(), -sim.joints[4].getJointAngle());
      const d = Walker.distance(sim);
      if (d > a.best + 0.05) { a.best = d; a.bestT = sim.t; }
      if (task === 'stand') a.why = sim.fallen ? 'fell' : sim.t >= STAND_T ? 'stood' : '';
      else a.why = sim.won ? 'finished' : sim.fallen ? 'fell' : sim.t >= MAX_T ? 'out of time' : sim.t - a.bestT > STALL_T ? 'stalled' : '';
      a.done = !!a.why;
    };
    const drift = () => Math.abs(Walker.distance(sim));
    if (task === 'stand') {
      // score: seconds stayed up (the "walked" name is kept so charts and logs work for every task)
      a.walked = () => sim.t;
      a.fitness = () => sim.t - 0.5 * drift() + (a.why === 'stood' ? 5 : 0);
      // reward every moment: being up and straight, a little cost for wandering off; a big cost for falling
      a.reward = () => {
        const lean = Math.min(1, Math.abs(sim.torso.getAngle()) / 0.8);
        return 2 * Walker.DT * (1 - lean) - 0.5 * Walker.DT * Math.abs(sim.torso.getLinearVelocity().x) - (a.why === 'fell' ? 2 : 0);
      };
    } else {
      // score: furthest point reached, but only as far as real steps can explain (no hopping or lunging),
      // minus metres skated, plus a bonus for finishing quickly
      a.walked = () => Math.min(Math.max(0, a.best), 0.5 + a.steps * STRIDE_MAX);
      // distance only counts fully when the walk looks like the reference: x0.5 for nothing like it, x1.5 for a perfect copy
      // (added after the AI lunged 1.2 m per step and ignored a separate imitation bonus)
      const style = () => 0.5 + (sim.t ? a.imit / sim.t : 0);
      a.fitness = () => a.walked() * style() - SKATE_COST * a.drag - ENERGY_COST * a.energy + IMIT_W * a.imit
        + (sim.won && a.walked() >= Walker.GOAL ? (MAX_T - sim.t) * 0.5 : 0);
      // reward every moment: progress that real steps explain, a bonus per step, moving like the reference walk,
      // a cost for skating and for effort, a big cost for falling
      let prev = { walked: 0, drag: 0, steps: 0, energy: 0, imit: 0 };
      a.reward = () => {
        const w = a.walked();
        let r = 2 * (w - prev.walked) * (0.5 + (a.match ?? 0)) + 0.5 * (a.steps - prev.steps) - SKATE_COST * (a.drag - prev.drag)
          - ENERGY_COST * (a.energy - prev.energy) + IMIT_W * (a.imit - prev.imit);
        if (a.why === 'fell') r -= 2;
        if (sim.won && w >= Walker.GOAL) r += 5;
        prev = { walked: w, drag: a.drag, steps: a.steps, energy: a.energy, imit: a.imit };
        return r;
      };
    }
    // walk quality, for validation: is it a real human-like stride?
    const avg = arr => arr.length ? arr.reduce((x, y) => x + y, 0) / arr.length : 0;
    a.quality = () => ({ stride: +avg(a.strides).toFixed(2), lift: +(avg(a.lifts) * 100).toFixed(1), kneeBend: Math.round(a.kneeBend * 180 / Math.PI),
      match: +(sim.t ? a.imit / sim.t : 0).toFixed(2), energyPerMetre: +(a.energy / Math.max(0.5, a.best)).toFixed(0) });
    return a;
  }


  // A population of brains. next() takes their scores and breeds the next generation.
  function population(size = 40, elite = 4, genomes = null) {
    const pop = { gen: 0, size, elite, genomes: genomes || Array.from({ length: size }, randomGenome), rate: 0.1, sigma: 0.3 };
    pop.next = scores => {
      const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
      const pick = () => { // tournament: the best of 3 random brains gets to be a parent
        let b = order[Math.floor(Math.random() * size)];
        for (let n = 0; n < 2; n++) { const c = order[Math.floor(Math.random() * size)]; if (scores[c] > scores[b]) b = c; }
        return pop.genomes[b];
      };
      const kids = order.slice(0, elite).map(i => pop.genomes[i].slice()); // elites survive unchanged
      while (kids.length < size) {
        const ma = pick(), pa = pick(), kid = new Float32Array(GENES);
        for (let i = 0; i < GENES; i++) {
          kid[i] = Math.random() < 0.5 ? ma[i] : pa[i];                          // crossover: mix two parents
          if (Math.random() < pop.rate) kid[i] += gauss() * pop.sigma;           // mutation: small random change
        }
        kids.push(kid);
      }
      pop.genomes = kids;
      pop.gen++;
      return order[0];
    };
    return pop;
  }

  // Training wheels (curriculum learning): start with full balance help and take some away
  // each time the best brain walks most of the track, until it walks with none.
  // Steps get smaller near the end, where each bit of help matters most: 20 at a time down to 80, then 10, then 5.
  const wheels = (assist, walked) => walked >= 20 ? Math.max(0, assist - (assist > 80 ? 20 : assist > 40 ? 10 : 5)) : assist;

  const api = { TASKS, STAND_T, wheels, think, weight, attempt, population, randomGenome, LAYERS, GENES, INPUTS, HIDDEN, OUTPUTS, MAX_T };
  if (typeof module !== 'undefined') module.exports = api; else root.AI = api;
})(this);
