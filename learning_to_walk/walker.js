// Shared ragdoll walker: physics world, terrain, body and muscles.
// Runs in the browser (window.Walker, needs window.planck) and in Node (require('./walker')),
// so the game and the future neural-network trainer drive the exact same body.
(function (root) {
  const planck = typeof module !== 'undefined' ? require('planck') : root.planck;
  const { World, Vec2, Box, Circle, Chain, RevoluteJoint } = planck;

  const DT = 1 / 60, SUBSTEPS = 2, ASSIST = 200, GOAL = 25, START_X = 1, HEAD_MIN = 1.25, LEAN_MAX = 0.8;
  // ground profile in metres: flat start, a notch, a hill, a bump, a dip
  const TERRAIN = [[-5, 0], [4, 0], [4.2, -0.08], [4.5, -0.08], [4.7, 0], [8, 0], [9.5, 0.25], [11, 0.25], [12.5, 0],
    [15, 0], [15.15, 0.08], [15.3, 0], [18, 0], [20, -0.3], [22, 0], [32, 0], [32, 4]];

  // name, [lower, upper] limit in radians, max torque. Positive hip = leg swings forward, negative knee = bends back.
  const JOINTS = [
    ['hipL', -0.6, 1.7, 160], ['kneeL', -2.2, 0, 140], ['ankleL', -0.5, 0.5, 80],
    ['hipR', -0.6, 1.7, 160], ['kneeR', -2.2, 0, 140], ['ankleR', -0.5, 0.5, 80],
    ['shL', -2.6, 2.6, 40], ['elL', 0, 2.4, 25], ['shR', -2.6, 2.6, 40], ['elR', 0, 2.4, 25],
  ];

  function groundY(x, terrain = TERRAIN) {
    for (let i = 1; i < terrain.length; i++) {
      const [x0, y0] = terrain[i - 1], [x1, y1] = terrain[i];
      if (x <= x1 && x1 > x0) return y0 + (y1 - y0) * Math.max(0, (x - x0) / (x1 - x0));
    }
    return 0;
  }

  // A different track of the same kind, for validation: tracks the brain has never trained on.
  // The same seed always gives the same track.
  function randomTerrain(seed) {
    let a = seed >>> 0;
    const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const pts = [[-5, 0], [3 + rnd() * 1.5, 0]];
    let x = pts[1][0];
    while (x < 26) {
      const kind = Math.floor(rnd() * 4), last = () => pts[pts.length - 1];
      if (kind === 0) { const d = 0.04 + rnd() * 0.06; pts.push([x + 0.2, -d], [x + 0.5, -d], [x + 0.7, 0]); x += 0.7; }          // notch
      else if (kind === 1) { const h = 0.1 + rnd() * 0.2, w = 1 + rnd() * 1.5; pts.push([x + 1.5, h], [x + 1.5 + w, h], [x + 3 + w, 0]); x += 3 + w; } // hill
      else if (kind === 2) { const h = 0.04 + rnd() * 0.05; pts.push([x + 0.15, h], [x + 0.3, 0]); x += 0.3; }                    // bump
      else { const d = 0.15 + rnd() * 0.2; pts.push([x + 2, -d], [x + 4, 0]); x += 4; }                                            // dip
      x += 1.5 + rnd() * 2.5;
      if (last()[0] < x) pts.push([x, 0]);
    }
    pts.push([Math.max(x + 2, 32), 0], [Math.max(x + 2, 32), 4]);
    return pts;
  }

  function create(opts = {}) {
    const terrain = opts.terrain || TERRAIN;
    const world = new World({ gravity: Vec2(0, -10) });
    const ground = world.createBody();
    ground.createFixture(new Chain(terrain.map(([x, y]) => Vec2(x, y))), { friction: 1, userData: 'ground' });

    const x = START_X, D = 60, part = { density: D, friction: 1, filterGroupIndex: -1 };
    const body = (cx, cy, hw, hh, tag, ox = 0) => {
      const b = world.createDynamicBody({ position: Vec2(x + cx, cy) });
      b.createFixture(new Box(hw, hh, Vec2(ox, 0), 0), { ...part, userData: tag });
      return b;
    };
    const torso = body(0, 1.26, 0.1, 0.3, 'torso');
    torso.createFixture(new Circle(Vec2(0, 0.44), 0.13), { ...part, density: 20, userData: 'head' });
    const leg = side => ({ thigh: body(0, 0.735, 0.05, 0.225, 'limb'), shin: body(0, 0.285, 0.045, 0.225, 'limb'), foot: body(0, 0.03, 0.13, 0.03, 'foot' + side, 0.06) });
    const arm = () => ({ upper: body(0, 1.34, 0.04, 0.16, 'limb'), fore: body(0, 1.03, 0.035, 0.15, 'limb') });
    const L = leg('L'), R = leg('R'), AL = arm(), AR = arm();
    const pairs = [[torso, L.thigh, 0.96], [L.thigh, L.shin, 0.51], [L.shin, L.foot, 0.06], [torso, R.thigh, 0.96], [R.thigh, R.shin, 0.51], [R.shin, R.foot, 0.06],
      [torso, AL.upper, 1.5], [AL.upper, AL.fore, 1.18], [torso, AR.upper, 1.5], [AR.upper, AR.fore, 1.18]];
    const joints = JOINTS.map(([, lo, hi, tq], i) => world.createJoint(new RevoluteJoint(
      { enableLimit: true, lowerAngle: lo, upperAngle: hi, enableMotor: true, maxMotorTorque: tq }, pairs[i][0], pairs[i][1], Vec2(x, pairs[i][2]))));

    const sim = { world, torso, L, R, AL, AR, joints, terrain, t: 0, fallen: false, won: false, assist: ASSIST, touch: { footL: 0, footR: 0 } };
    world.on('begin-contact', c => {
      const tags = [c.getFixtureA().getUserData(), c.getFixtureB().getUserData()];
      if (tags.includes('ground') && (tags.includes('head') || tags.includes('torso'))) sim.fallen = true;
      for (const f of ['footL', 'footR']) if (tags.includes('ground') && tags.includes(f)) sim.touch[f]++;
    });
    world.on('end-contact', c => {
      const tags = [c.getFixtureA().getUserData(), c.getFixtureB().getUserData()];
      for (const f of ['footL', 'footR']) if (tags.includes('ground') && tags.includes(f)) sim.touch[f]--;
    });
    return sim;
  }

  // muscles: one value in [-1, 1] per joint, mapped across that joint's range; motors pull towards it
  function step(sim, muscles) {
    if (sim.fallen || sim.won) return;
    sim.joints.forEach((j, i) => {
      const [, lo, hi] = JOINTS[i], m = Math.max(-1, Math.min(1, muscles[i] || 0));
      const target = lo + (m + 1) / 2 * (hi - lo);
      j.setMotorSpeed(Math.max(-12, Math.min(12, 10 * (target - j.getJointAngle()))));
    });
    for (let s = 0; s < SUBSTEPS; s++) {
      // core assist: an outside torque nudging the torso upright, so the game is playable; set sim.assist = 0 for pure physics
      const t = sim.torso;
      t.applyTorque(-sim.assist * (t.getAngle() + 0.25 * t.getAngularVelocity()));
      sim.world.step(DT / SUBSTEPS, 8, 3);
    }
    sim.t += DT;
    // posture: a hunched lurch or a crawl is not walking. Head below 1.25 m (standing is 1.7) or torso leaning past ~45 degrees is a fall.
    const head = sim.torso.getWorldPoint(Vec2(0, 0.44));
    if (head.y - groundY(head.x, sim.terrain) < HEAD_MIN || Math.abs(sim.torso.getAngle()) > LEAN_MAX) sim.fallen = true;
    if (distance(sim) >= GOAL) sim.won = true;
  }

  const distance = sim => sim.torso.getPosition().x - START_X;
  const norm = (i, angle) => 2 * (angle - JOINTS[i][1]) / (JOINTS[i][2] - JOINTS[i][1]) - 1;

  // Human control: mouse x (-1..1) scissors the legs, mouse y (-1 top .. 1 bottom) bends one knee or the other.
  // Moving the mouse in circles makes a walking cycle. Ankles keep the feet level, arms swing against the legs.
  function fromMouse(mx, my) {
    const hipL = 0.15 + mx * 0.9, hipR = 0.15 - mx * 0.9;
    const kneeL = -Math.max(0, -my) * 1.8, kneeR = -Math.max(0, my) * 1.8;
    const a = [hipL, kneeL, -(hipL + kneeL), hipR, kneeR, -(hipR + kneeR), -hipR * 0.8, 0.6, -hipL * 0.8, 0.6];
    return a.map((v, i) => norm(i, Math.max(JOINTS[i][1], Math.min(JOINTS[i][2], v))));
  }

  // What the body can feel, grouped the way the brain picture shows it. Every value is scaled to roughly -1..1.
  const SENSES = [['goal', 1], ['body', 2], ['joints', 10], ['speeds', 3], ['feet', 2], ['sight', 3], ['rhythm', 2]];
  const RHYTHM_HZ = 1.2; // a built-in metronome, about one stride per second
  function sense(sim) {
    const t = sim.torso, p = t.getPosition(), v = t.getLinearVelocity(), g = groundY(p.x, sim.terrain), w = 2 * Math.PI * RHYTHM_HZ * sim.t;
    return [
      distance(sim) / GOAL,                                             // goal: how far along the track
      t.getAngle(), (p.y - g - 1.26) * 2,                               // body: lean and height
      ...sim.joints.map((j, i) => norm(i, j.getJointAngle())),          // joints: where each limb is
      v.x / 3, v.y / 3, t.getAngularVelocity() / 5,                     // speeds: moving, falling, tipping
      sim.touch.footL > 0 ? 1 : -1, sim.touch.footR > 0 ? 1 : -1,       // feet: on the ground or not
      ...[0.5, 1, 1.5].map(d => (groundY(p.x + d, sim.terrain) - g) * 4),            // sight: ground ahead going up or down
      Math.sin(w), Math.cos(w),                                         // rhythm
    ];
  }

  const api = { create, step, sense, distance, fromMouse, norm, groundY, randomTerrain, TERRAIN, JOINTS, SENSES, GOAL, START_X, DT };
  if (typeof module !== 'undefined') module.exports = api; else root.Walker = api;
})(this);
