# neural-net-gen

Small, visual experiments where a neural network learns to do something by itself, and you can watch it think while it learns.

Each example is built from scratch in plain JavaScript: the network, the learning algorithm and the maths. There's no ML library, so every step can be read, changed and understood. Each one runs in the browser with a live view of the brain, charts of its progress, and a plain-language explanation of what is happening and why.

## The plan

Every example follows the same path:

1. **Build the world as a game first.** A human plays it with the mouse, which proves the task is possible and fair.
2. **Give the body senses and muscles**, so a network can play it exactly as a human does.
3. **Teach a network to play**, first with evolution, then with reinforcement learning, and compare the two.
4. **Watch for cheating.** When the AI finds a loophole in the score (it will), fix the rules and write down what happened.
5. **Explain it in the page itself**, so the example teaches as well as runs.

## Examples

### 1. Learning to walk ([`learning_to_walk/`](learning_to_walk/))

A ragdoll stickman with 10 joints has to walk 25 m over notches, hills and dips without falling.

**The mouse game:** you are the brain. Mouse left and right swings the legs, up and down bends the knees, and moving it in circles makes him walk.

![The mouse game: a stickman mid-stride on a track with metre marks](docs/screenshots/mouse-game.png)

**The AI:** a 23 → 16 → 10 network moves his muscles. At the top, the dots show what it senses, thinks and does, live. The chart shows it learning.

![The AI page: the network's neurons as coloured dots above the walking stickman, with training controls and a progress chart](docs/screenshots/ai-ppo-training.png)

It learns in two ways, and you can switch between them:

| | Evolution | Reinforcement learning (PPO) |
|---|---|---|
| How it learns | 40 brains per generation; the best breed, mutate and survive | One brain, adjusted after every batch of experience using backpropagation |
| Feedback | One score per attempt | A reward every 1/60 s, judged by a critic network that predicts what's coming |
| Learns from its mistakes? | No, bad brains just die out | Yes, moves that led to falls become less likely |
| Chart looks like | Smooth staircase (the best brain is kept) | Bumpy but faster per attempt |

Along the way it **cheated twice**, which became part of the lesson:
- **Stiff-legged lurch:** hunching forward and dragging its feet. Fixed with posture rules and a cost for sliding feet.
- **Bunny-hopping:** fixed by only counting distance that real alternating steps explain.

It also uses **training wheels** (curriculum learning): balance help that is removed bit by bit as it masters each level.

The page explains all of this below the game:

![The explainer section of the page, describing the body and the brain](docs/screenshots/explainer.png)

**Run it:** open `learning_to_walk/ai.html` (the AI) or `learning_to_walk/index.html` (the mouse game) in a browser. To run the self-checks:

```sh
npm install
cd learning_to_walk
node test-walker.js            # the body can stand and walk
node test-ai.js 40 auto        # evolution improves over generations
node test-rl.js 400000 200     # backprop is correct, and PPO learns
```

**Train and validate a model** (faster than the browser, and saved to disk):

```sh
node train.js ppo --minutes 30                # saves models/<name>.json and runs/<name>.csv
node validate.js models/<name>.json           # training track + 10 unseen tracks, with and without help
```

See [`learning_to_walk/README.md`](learning_to_walk/README.md) for what each file does and the model file format.

## Repo layout

```
neural-net-gen/
├── learning_to_walk/     example 1 (models/ = trained brains, runs/ = training logs)
├── docs/screenshots/     images for this README
├── package.json          shared dependency: planck (2D physics), used by every example
└── node_modules/         (not committed; run npm install)
```

New examples go in their own folder next to `learning_to_walk/`, and can reuse its pieces: the network and evolution in `ai.js`, and PPO in `rl.js`.
