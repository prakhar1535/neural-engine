// Validate a saved brain: did it learn to walk, or did it memorise one track?
//
//   node validate.js models/ppo-run1.json [--tracks 10]
//
// Runs the brain (no noise, no learning) on the training track and on unseen tracks it never trained on,
// at its own balance help and with no help at all. The unseen tracks always use the same seeds (1001, 1002, ...),
// so every model is tested on exactly the same courses and results can be compared.
// Writes models/<name>.validation.json next to the model.
const fs = require('fs');
const AI = require('./ai'), Walker = require('./walker');

const file = process.argv[2];
if (!file) { console.error('Usage: node validate.js models/NAME.json [--tracks 10]'); process.exit(1); }
const i = process.argv.indexOf('--tracks'), N = i > 0 ? +process.argv[i + 1] : 10;
const model = JSON.parse(fs.readFileSync(file, 'utf8'));
if (model.format !== 'learning-to-walk/brain-v1' || model.genome.length !== AI.GENES) { console.error('Not a learning-to-walk brain file, or a different network size.'); process.exit(1); }
const genome = Float32Array.from(model.genome);

const tracks = [{ name: 'training track', terrain: Walker.TERRAIN }];
for (let k = 1; k <= N; k++) tracks.push({ name: `unseen track ${k}`, seed: 1000 + k, terrain: Walker.randomTerrain(1000 + k) });
const helps = [...new Set([model.help, 0])];

const results = [];
for (const help of helps) for (const t of tracks) {
  const a = AI.attempt(genome, help, null, t.terrain, model.task || 'walk');
  while (!a.done) a.step();
  results.push({ help, track: t.name, seed: t.seed ?? null, walked: +a.walked().toFixed(2), steps: a.steps, skated: +a.drag.toFixed(2), result: a.why, seconds: +a.sim.t.toFixed(1), quality: a.quality() });
}

console.log(`\n${model.name}: ${model.method}, ${model.trained.rounds} ${model.trained.roundsAre}, ${model.trained.physicsSteps.toLocaleString()} physics steps`);
const summary = {};
for (const help of helps) {
  console.log(`\nBalance help ${help}${help === model.help ? ' (what it trained with)' : ''}`);
  console.log('  track              walked   steps  result        stride  lift  knee  match');
  const rs = results.filter(r => r.help === help);
  for (const r of rs) console.log(`  ${r.track.padEnd(18)} ${(r.walked.toFixed(1) + ' m').padStart(7)}  ${String(r.steps).padStart(5)}  ${r.result.padEnd(12)} ${(r.quality.stride + ' m').padStart(6)} ${(r.quality.lift + 'cm').padStart(6)} ${(r.quality.kneeBend + '°').padStart(5)}  ${r.quality.match}`);
  const unseen = rs.filter(r => r.seed != null);
  summary[help] = {
    trainingTrack: rs[0].walked,
    unseenMean: +(unseen.reduce((s, r) => s + r.walked, 0) / unseen.length).toFixed(2),
    unseenFinished: `${unseen.filter(r => r.result === 'finished').length}/${unseen.length}`,
  };
  console.log(`  -> training track ${summary[help].trainingTrack} m; unseen tracks: average ${summary[help].unseenMean} m, finished ${summary[help].unseenFinished}`);
}
const out = file.replace(/\.json$/, '.validation.json');
fs.writeFileSync(out, JSON.stringify({ model: model.name, validated: new Date().toISOString(), summary, results }, null, 2));
console.log(`\nSaved ${out}`);
