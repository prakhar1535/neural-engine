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
| `test-*.js` | Self-checks: `node test-walker.js`, `node test-ai.js 40 auto`, `node test-rl.js 400000 200`. |
