// The brain and how it learns. Runs in the browser (window.AI, after walker.js) and in Node (require('./ai')).
//
// Brain: a small neural network. 23 senses -> 16 "thinking" neurons -> 10 muscles.
//   Each neuron adds up its inputs times a weight, plus a bias, and squashes the sum with tanh into -1..1.
//   All weights and biases together (554 numbers) are the brain's "genome".
// Learning: neuroevolution. Try a whole generation of brains, score each by how far it walked,
//   keep the best few unchanged, and fill the rest with mixed-and-mutated copies of good ones. Repeat.
(function (root) {
  const Walker = typeof module !== 'undefined' ? require('./walker') : root.Walker;

  const INPUTS = Walker.SENSES.reduce((n, [, k]) => n + k, 0), HIDDEN = 16, OUTPUTS = Walker.JOINTS.length;
  const LAYERS = [INPUTS, HIDDEN, OUTPUTS];
  const GENES = LAYERS.slice(1).reduce((n, size, i) => n + size * (LAYERS[i] + 1), 0);
  const MAX_T = 30, STALL_T = 3, SKATE_COST = 1.5, STRIDE_MAX = 0.9;// an attempt ends after 30 s, or if it makes no progress for 3 s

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

  // One attempt: a fresh body driven by one brain until it falls, finishes, times out or stalls.
  // policy (optional) replaces think(): reinforcement learning passes one that adds exploration noise.
  function attempt(genome, assist, policy, terrain) {
    const sim = Walker.create({ terrain });
    sim.assist = assist;
    const a = { sim, genome, acts: null, best: 0, bestT: 0, done: false, why: '', drag: 0, steps: 0, lastFoot: '', down: { footL: true, footR: true } };
    a.step = () => {
      if (a.done) return;
      a.acts = policy ? policy(Walker.sense(sim)) : think(genome, Walker.sense(sim));
      Walker.step(sim, a.acts[a.acts.length - 1]);
      for (const f of ['footL', 'footR']) {
        const foot = f === 'footL' ? sim.L.foot : sim.R.foot, other = f === 'footL' ? sim.R.foot : sim.L.foot, on = sim.touch[f] > 0;
        // skating: a foot sliding along the ground while it carries weight. Real stance feet stay planted.
        if (on) a.drag += Math.max(0, Math.abs(foot.getLinearVelocity().x) - 0.2) * Walker.DT;
        // a step: a foot lands ahead of the other one, alternating left and right
        if (on && !a.down[f] && foot.getPosition().x > other.getPosition().x && a.lastFoot !== f) { a.steps++; a.lastFoot = f; }
        a.down[f] = on;
      }
      const d = Walker.distance(sim);
      if (d > a.best + 0.05) { a.best = d; a.bestT = sim.t; }
      a.why = sim.won ? 'finished' : sim.fallen ? 'fell' : sim.t >= MAX_T ? 'out of time' : sim.t - a.bestT > STALL_T ? 'stalled' : '';
      a.done = !!a.why;
    };
    // score: furthest point reached, but only as far as real steps can explain (no hopping or lunging),
    // minus metres skated, plus a bonus for finishing quickly
    a.walked = () => Math.min(Math.max(0, a.best), 0.5 + a.steps * STRIDE_MAX);
    a.fitness = () => a.walked() - SKATE_COST * a.drag + (sim.won && a.walked() >= Walker.GOAL ? (MAX_T - sim.t) * 0.5 : 0);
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
  const wheels = (assist, walked) => walked >= 20 ? Math.max(0, assist - 20) : assist;

  const api = { wheels, think, weight, attempt, population, randomGenome, LAYERS, GENES, INPUTS, HIDDEN, OUTPUTS, MAX_T };
  if (typeof module !== 'undefined') module.exports = api; else root.AI = api;
})(this);
