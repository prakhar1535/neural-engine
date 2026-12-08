// Train a walking brain in Node (much faster than the browser) and save it.
//
//   node train.js ppo --minutes 20                    reinforcement learning, Auto training wheels
//   node train.js evo --minutes 20 --help 200         evolution with full balance help
//   node train.js ppo --minutes 20 --resume models/ppo-run1.json    carry on from a saved model
//   node train.js ppo --task stand --help 0 --name stand-1            learn to stand with no help
//   node train.js ppo --task walk --init models/stand-1.json --name walk-1   start walking from the standing brain
//
// Writes:
//   models/<name>.json   the best brain so far (at the lowest balance help reached), plus what's needed to resume
//   runs/<name>.csv      one row per generation (evolution) or learning update (PPO)
//   runs/<name>.checkpoints.jsonl   snapshots of the brain as it learns (rounds 0,1,2,4,8,..., every record, every 25th),
//                                   which reel.html plays back, live while training runs
// Saves every minute, at the end, and when you press Ctrl+C.
const fs = require('fs'), path = require('path');
const AI = require('./ai'), RL = require('./rl');

const argv = process.argv.slice(2), method = argv[0];
const opt = k => { const i = argv.indexOf('--' + k); return i > 0 ? argv[i + 1] : undefined; };
if (!['ppo', 'evo'].includes(method)) { console.error('Usage: node train.js <ppo|evo> [--task walk|stand] [--minutes 10] [--help auto|0-200] [--name NAME] [--resume models/NAME.json] [--init models/NAME.json]'); process.exit(1); }
const resume = opt('resume') ? JSON.parse(fs.readFileSync(opt('resume'), 'utf8')) : null;
if (resume && resume.method !== method) { console.error(`That model was trained with ${resume.method}, not ${method}.`); process.exit(1); }
// a resumed run keeps its own balance-help setting unless you pass --help
const task = opt('task') || resume?.task || 'walk', init = opt('init') ? JSON.parse(fs.readFileSync(opt('init'), 'utf8')) : null;
if (!AI.TASKS[task]) { console.error('Unknown task ' + task); process.exit(1); }
const minutes = +(opt('minutes') ?? 10), helpArg = opt('help') ?? (resume ? (resume.resume.auto ? 'auto' : String(resume.resume.help ?? resume.resume.assist)) : 'auto');
const name = opt('name') || resume?.name || `${method}-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}`;
const MODELS = path.join(__dirname, 'models'), RUNS = path.join(__dirname, 'runs');
fs.mkdirSync(MODELS, { recursive: true }); fs.mkdirSync(RUNS, { recursive: true });
const modelFile = path.join(MODELS, name + '.json'), csvFile = path.join(RUNS, name + '.csv'), ckFile = path.join(RUNS, name + '.checkpoints.jsonl');

// save weights exactly: the physics is chaotic, so even rounding to 6 decimals changes how the brain walks
const round = arr => Array.from(arr);
const t0 = Date.now(), prior = resume?.trained || { physicsSteps: 0, seconds: 0, rounds: 0 };
// the brain worth keeping: lowest balance help first, then furthest noise-free walk at that help
let best = resume?.best || null;
if (best) { // re-test the saved best brain so its record is exactly what it really does
  const a = AI.attempt(Float32Array.from(best.genome), best.help, null, undefined, task);
  while (!a.done) a.step();
  best.test = { walked: +a.walked().toFixed(3), steps: a.steps, why: a.why };
}
// snapshots for the reel: the first rounds, powers of two, every new record, and every 25th round
let lastCk = -1;
const snapshot = (r, genome, help, test, record) => {
  const pow2 = r > 0 && (r & (r - 1)) === 0;
  if (r === lastCk || !(r <= 2 || pow2 || record || r % 25 === 0)) return;
  lastCk = r;
  fs.appendFileSync(ckFile, JSON.stringify({ round: r, roundsAre: method === 'ppo' ? 'updates' : 'generations', task, method, help, record,
    test: { walked: +test.walked.toFixed(3), steps: test.steps, why: test.why }, time: new Date().toISOString(), genome: Array.from(genome) }) + '\n');
};
const consider = (genome, help, test, r) => {
  const record = !best || help < best.help || (help === best.help && test.walked > best.test.walked);
  if (!best || help < best.help || (help === best.help && test.walked >= best.test.walked))
    best = { genome: round(genome), help, test: { walked: +test.walked.toFixed(3), steps: test.steps, why: test.why } };
  snapshot(r, genome, help, test, record);
};

const CSV_HEAD = {
  ppo: 'update,physics_steps,test_walked_m,test_steps,test_result,attempts,mean_practice_m,best_practice_m,avg_reward,balance_help,noise,clipped_fraction,restored_to_m',
  evo: 'generation,physics_steps,best_walked_m,best_steps,best_skated_m,mean_m,median_m,fell,stalled,timeout,finished,balance_help',
};
if (!resume || !fs.existsSync(csvFile)) fs.writeFileSync(csvFile, CSV_HEAD[method] + '\n');
const row = cells => fs.appendFileSync(csvFile, cells.join(',') + '\n');

const unit = AI.TASKS[task].unit;
let state, round_ = prior.rounds, steps = 0, stepsAt = () => prior.physicsSteps + steps;

if (method === 'ppo') {
  const A = RL.agent(helpArg === 'auto' ? { task } : { assist: +helpArg, task });
  if (init) A.actor.set(init.genome); // start from another brain (e.g. walking starts from standing)
  if (resume) {
    const r = resume.resume;
    A.actor.set(r.actor); A.critic.set(r.critic); A.logStd.set(r.logStd);
    Object.assign(A, { lrActor: r.lrActor, lrCritic: r.lrCritic, assist: helpArg === 'auto' ? r.assist : +helpArg, auto: helpArg === 'auto', mastered: r.mastered, updates: r.updates });
  }
  state = () => ({ actor: round(A.actor), critic: round(A.critic), logStd: round(A.logStd), lrActor: A.lrActor, lrCritic: A.lrCritic, assist: A.assist, auto: A.auto, mastered: A.mastered, updates: A.updates });
  var tick = () => {
    const before = A.total, h = A.train(2048);
    steps += A.total - before;
    if (!h) return;
    round_ = h.gen;
    consider(A.actor, h.assist, { walked: h.test, steps: h.testSteps, why: h.testWhy }, h.gen);
    row([h.gen, stepsAt(), h.test.toFixed(3), h.testSteps, h.testWhy, h.attempts, h.mean.toFixed(3), h.best.toFixed(3), h.ret.toFixed(3), h.assist, h.noise.toFixed(3), h.clipped.toFixed(3), h.restored ?? '']);
    if (h.gen % 10 === 0) console.log(`update ${h.gen}: test ${h.test.toFixed(1)} ${unit} (${h.testWhy}), practice avg ${h.mean.toFixed(1)} ${unit}, help ${h.assist}`);
    if (h.restored != null) console.log(`  update ${h.gen}: went back to saved best (${h.restored.toFixed(1)} m), learning more carefully`);
  };
} else {
  // starting from another brain: the population is that brain plus mutated copies of it
  const seeded = init ? Array.from({ length: 40 }, (_, i) => Float32Array.from(init.genome, x => i ? x + (Math.random() < 0.1 ? (Math.random() - 0.5) * 0.6 : 0) : x)) : null;
  const pop = AI.population(40, 4, resume ? resume.resume.genomes.map(g => Float32Array.from(g)) : seeded);
  let help = helpArg !== 'auto' ? +helpArg : resume ? resume.resume.help : 200;
  if (resume) pop.gen = resume.resume.gen;
  state = () => ({ genomes: pop.genomes.map(round), help, gen: pop.gen, auto: helpArg === 'auto' });
  var tick = () => {
    const genHelp = help;
    const runs = pop.genomes.map(g => { const a = AI.attempt(g, genHelp, null, undefined, task); while (!a.done) { a.step(); steps++; } return a; });
    const scores = runs.map(a => a.fitness()), top = runs[scores.indexOf(Math.max(...scores))];
    const d = runs.map(a => a.walked()), sorted = [...d].sort((x, y) => x - y), count = w => runs.filter(a => a.why === w).length;
    consider(top.genome, genHelp, { walked: top.walked(), steps: top.steps, why: top.why }, pop.gen);
    row([pop.gen, stepsAt(), top.walked().toFixed(3), top.steps, top.drag.toFixed(3), (d.reduce((x, y) => x + y) / d.length).toFixed(3), sorted[20].toFixed(3), count('fell'), count('stalled'), count('out of time'), count('finished'), genHelp]);
    if (pop.gen % 10 === 0) console.log(`generation ${pop.gen}: best ${top.walked().toFixed(1)} ${unit} (${top.why}), avg ${(d.reduce((x, y) => x + y) / d.length).toFixed(1)} ${unit}, help ${genHelp}`);
    if (helpArg === 'auto' && task === 'walk') help = AI.wheels(help, top.walked());
    pop.next(scores);
    round_ = pop.gen;
  };
}

function save() {
  if (!best) return;
  const seconds = prior.seconds + (Date.now() - t0) / 1000;
  const model = {
    format: 'learning-to-walk/brain-v1', name, method, task, layers: AI.LAYERS,
    genome: best.genome, help: best.help, test: best.test,
    trained: { physicsSteps: stepsAt(), seconds: Math.round(seconds), rounds: round_, roundsAre: method === 'ppo' ? 'learning updates' : 'generations' },
    created: resume?.created || new Date().toISOString(), updated: new Date().toISOString(),
    best, resume: state(),
  };
  fs.writeFileSync(modelFile, JSON.stringify(model));
}
process.on('SIGINT', () => { save(); console.log(`\nStopped. Saved ${path.relative(process.cwd(), modelFile)}`); process.exit(0); });

console.log(`Training ${name}: task ${task}, ${method === 'ppo' ? 'PPO' : 'evolution'}, ${minutes} min, balance help ${helpArg}${resume ? ' (resumed)' : ''}${init ? ', starting from ' + init.name : ''}`);
(async () => {
  let lastSave = Date.now(), lastBreath = Date.now();
  while (Date.now() - t0 < minutes * 60000) {
    tick();
    if (Date.now() - lastSave > 60000) { save(); lastSave = Date.now(); }
    // pause briefly now and then, so Node can notice Ctrl+C and run the save-on-exit handler
    if (Date.now() - lastBreath > 250) { await new Promise(r => setImmediate(r)); lastBreath = Date.now(); }
  }
  save();
console.log(`Done: ${stepsAt().toLocaleString()} physics steps. Best brain: ${best.test.walked.toFixed(1)} ${unit} (${best.test.why}) at balance help ${best.help}.`);
console.log(`Saved ${path.relative(process.cwd(), modelFile)} and ${path.relative(process.cwd(), csvFile)}. Check it with: node validate.js ${path.relative(process.cwd(), modelFile)}`);
})();
