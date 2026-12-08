# Learning to walk

A ragdoll stickman that learns to walk 25 m, by evolution or by reinforcement learning (PPO).
Plain JavaScript; the only library is the planck.js physics engine (installed in `../node_modules`).

| File | What it is |
|---|---|
| `ai.html` | The live AI page: training, the brain picture, charts, and an explainer. Open it in a browser. |
| `index.html` | The mouse game: you are the brain. |
| `stickman-run.html` | The first prototype, a balance game with no physics engine. |
| `walker.js` | The body: physics world, terrain, joints and muscles, senses, fall rules. |
| `ai.js` | The brain (23 → 16 → 10 network), one attempt with the fair-play rules, and evolution. |
| `rl.js` | Reinforcement learning (PPO) from scratch: actor, critic, backpropagation, Adam. |
| `render.js` | Draws the track and the stickman. |
| `train.js` | Train in Node and save the brain: `node train.js ppo --minutes 30` (or `evo`; `--help auto\|0-200`; `--resume models/NAME.json`). |
| `validate.js` | Test a saved brain on the training track and 10 unseen tracks, with and without help: `node validate.js models/NAME.json`. |
| `models/` | Saved brains (`NAME.json`) and their validation reports (`NAME.validation.json`). |
| `runs/` | Training logs, one CSV row per generation or learning update. |
| `test-*.js` | Self-checks: `node test-walker.js`, `node test-ai.js 40 auto`, `node test-rl.js 400000 200`. |

## Model files

A model is a JSON file (`format: learning-to-walk/brain-v1`) holding:
- `genome`: the 554 numbers of the 23 → 16 → 10 network
- `help`: the balance help it walks with
- `test`: how far it walked in its noise-free test
- `trained`: how much training it got
- `resume`: the state needed to carry on training it

`train.js` keeps the brain that reached the **lowest balance help**, and the furthest walk at that level. To watch one, open `ai.html` and use **Watch a model file**. **Copy model (JSON)** saves the brain you're watching from the page.

## Validation

`validate.js` replays the brain with no noise and no learning on:
- the training track
- 10 unseen tracks: seeded random courses of notches, hills, bumps and dips, with seeds 1001–1010, so every model faces the same tests

It runs each track at the model's own help level and at **help 0**. A brain that only finishes the training track has memorised it. One that finishes unseen tracks has learned to walk. Only a result at help 0 shows it balances by itself.
