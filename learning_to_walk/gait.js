// Reference walks for the AI to learn from:
//   puppet(): a clean animated human walk cycle (no physics). Pretty, but our body can't perform it: copying it exactly falls.
//   coach():  a walking controller that really walks in our physics. This is what the AI imitates.
// Runs in the browser (window.Gait, after walker.js) and in Node (require('./gait')).
(function (root) {
  const node = typeof module !== 'undefined';
  const Walker = node ? require('./walker') : root.Walker, planck = node ? require('planck') : root.planck;
  const HZ = 1.2;            // one full stride (left step + right step) per beat of the rhythm the brain feels
  const LEAN = -0.05;        // a slight forward lean of the torso (negative = forward)
  const deg = Math.PI / 180;
  // a bump centred at c with width w, wrapping around the cycle
  const bump = (p, c, w) => { let d = p - c; d -= Math.round(d); return Math.exp(-((d / w) ** 2)); };

  // One leg through one stride, p = 0 at heel strike. Shapes follow textbook gait-lab averages, simplified.
  function leg(p) {
    return {
      hip: (7.5 + 17.5 * Math.cos(2 * Math.PI * (p - 0.02))) * deg,                              // +25° at heel strike, -10° at push-off
      knee: -(3 + 15 * bump(p, 0.15, 0.08) + 60 * bump(p, 0.72, 0.11)) * deg,                      // small bend landing, big bend in swing
      ankle: (-6 * bump(p, 0.06, 0.05) + 10 * bump(p, 0.42, 0.12) - 18 * bump(p, 0.62, 0.06)) * deg, // roll over the foot, push off
    };
  }
  // all 10 joint angles (radians, our joint order) at time t; arms swing with the opposite leg
  function angles(t) {
    const p = (t * HZ) % 1, L = leg(p), R = leg((p + 0.5) % 1);
    const shL = 0.9 * (R.hip - 7.5 * deg), shR = 0.9 * (L.hip - 7.5 * deg);
    const elbow = sh => (25 + 20 * Math.max(0, sh / deg) / 20) * deg; // elbows bend a little more as the arm swings forward
    return [L.hip, L.knee, L.ankle, R.hip, R.knee, R.ankle, shL, elbow(shL), shR, elbow(shR)];
  }
  // the same, as muscle commands (-1..1), which is what the brain outputs
  const muscles = t => angles(t).map((a, i) => Walker.norm(i, Math.max(Walker.JOINTS[i][1], Math.min(Walker.JOINTS[i][2], a))));

  // Body pose from joint angles, with the hip at (hx, hy). Returns [body, x, y, angle] for every part.
  function pose(sim, hx, hy, a) {
    const rot = (x, y, th) => [x * Math.cos(th) - y * Math.sin(th), x * Math.sin(th) + y * Math.cos(th)];
    const add = (p, v) => [p[0] + v[0], p[1] + v[1]], out = [];
    const tc = add([hx, hy], rot(0, 0.3, LEAN));
    out.push([sim.torso, ...tc, LEAN]);
    const legPose = (L, hip, knee, ankle) => {
      const th = LEAN + hip, sh = th + knee, ft = sh + ankle, H = [hx, hy];
      const K = add(H, rot(0, -0.45, th)), A = add(K, rot(0, -0.45, sh));
      out.push([L.thigh, ...add(H, rot(0, -0.225, th)), th], [L.shin, ...add(K, rot(0, -0.225, sh)), sh], [L.foot, ...add(A, rot(0, -0.03, ft)), ft]);
      return [add(A, rot(-0.07, -0.06, ft)), add(A, rot(0.19, -0.06, ft))]; // heel and toe, at the sole
    };
    const armPose = (A, sh, el) => {
      const S = add(tc, rot(0, 0.24, LEAN)), th = LEAN + sh, E = add(S, rot(0, -0.32, th));
      out.push([A.upper, ...add(S, rot(0, -0.16, th)), th], [A.fore, ...add(E, rot(0, -0.15, th + el)), th + el]);
    };
    const soles = [legPose(sim.L, a[0], a[1], a[2]), legPose(sim.R, a[3], a[4], a[5])];
    armPose(sim.AL, a[6], a[7]); armPose(sim.AR, a[8], a[9]);
    return { parts: out, soles };
  }

  // An animated walker: same bodies as the real one, but moved by the animation instead of by physics.
  // The foot on the ground stays planted and the body rolls over it, so nothing slides.
  function puppet(terrain) {
    const sim = Walker.create({ terrain });
    const pz = { sim, t: 0, done: false, why: '', steps: 0, acts: null, genome: null, anchor: null, stance: -1 };
    pz.walked = () => Walker.distance(sim);
    pz.step = () => {
      if (pz.done) return;
      pz.t += Walker.DT;
      const a = angles(pz.t), rel = pose(sim, 0, 0, a);
      // the weight goes onto a foot when its heel strikes, and stays until the other heel strikes;
      // that foot's lowest point (heel, then toe as it rolls) stays put on the ground
      const low = rel.soles.map(s => Math.min(s[0][1], s[1][1]));
      const st = (pz.t * HZ) % 1 < 0.5 ? 0 : 1, sole = rel.soles[st], toe = sole[1][1] < sole[0][1] ? 1 : 0, pt = sole[toe];
      if (pz.anchor === null) pz.anchor = Walker.START_X + pt[0];
      // switching foot, or rolling from heel to toe: re-anchor at that point's current spot, so the body never jumps
      const key = st * 2 + toe;
      if (key !== pz.key) { if (pz.key !== undefined) pz.anchor = pz.hx + pt[0]; if (st !== pz.stance && pz.stance >= 0) pz.steps++; pz.key = key; pz.stance = st; }
      pz.hx = pz.anchor - pt[0];
      const hy = Walker.groundY(pz.anchor, sim.terrain) - Math.min(low[0], low[1]); // rest on whichever sole is lowest: no foot sinks in
      for (const [b, x, y, th] of pose(sim, pz.hx, hy, a).parts) b.setTransform(planck.Vec2(x, y), th);
      pz.sim.t = pz.t;
      if (pz.walked() >= Walker.GOAL) { pz.done = true; pz.why = 'finished'; }
    };
    pz.step();
    return pz;
  }

  // ---- The coach: a walking controller that really works in our physics, with no help (SIMBICON-style, Yin et al. 2007).
  // It walks in four phases: swing one leg with the knee bent, then reach it forward until the foot lands; same for the other.
  // The standing leg's hip holds the torso upright; the swinging foot is placed further ahead when the body moves faster,
  // which is how it catches its balance. Its settings were tuned automatically on 6 tracks (see the README).
  // The AI is scored on how closely its muscle commands match what this coach would command in the AI's own situation.
  const COACH = {"sh0": 0.1864, "sh1": 0.2977, "k0": -1.2886, "k1": -0.3343, "ks": 0.1459, "a0": 0.5573, "a1": 0.1658, "as": 0.0765, "cd": -0.0229, "cv": 0.184, "dt": 0.2127, "tor": -0.1096};
  const PARTS = s => [s.torso, s.L.thigh, s.L.shin, s.L.foot, s.R.thigh, s.R.shin, s.R.foot, s.AL.upper, s.AL.fore, s.AR.upper, s.AR.fore];
  function coach(P = COACH) {
    let state = 0, t = 0; // 0: left foot down, right leg swinging (knee bent); 1: right leg reaching until it lands; 2, 3: the same, mirrored
    const J = Walker.JOINTS, cmd = (i, a) => Walker.norm(i, Math.max(J[i][1], Math.min(J[i][2], a)));
    return sim => {
      t += Walker.DT;
      const leftDown = state < 2, swing = leftDown ? sim.R : sim.L, stand = leftDown ? sim.L : sim.R;
      if (state % 2 === 0 && t >= P.dt) { state++; t = 0; }
      else if (state % 2 === 1 && t > 0.05 && sim.touch[leftDown ? 'footR' : 'footL'] > 0) { state = (state + 1) % 4; t = 0; }
      let m = 0, x = 0, vx = 0;
      for (const b of PARTS(sim)) { const k = b.getMass(); m += k; x += k * b.getPosition().x; vx += k * b.getLinearVelocity().x; }
      const early = state % 2 === 0, torso = sim.torso.getAngle(), d = x / m - stand.foot.getPosition().x;
      const swingHip = (early ? P.sh0 : P.sh1) + P.cd * d + P.cv * (vx / m) - torso; // foot placement for balance
      const standHip = stand.thigh.getAngle() - P.tor;                                // hold the torso at a slight lean
      const legs = leftDown ? [standHip, P.ks, P.as, swingHip, early ? P.k0 : P.k1, early ? P.a0 : P.a1]
                            : [swingHip, early ? P.k0 : P.k1, early ? P.a0 : P.a1, standHip, P.ks, P.as];
      const arm = hip => -0.6 * (hip - 0.1); // arms swing against the legs
      return [...legs.map((a, i) => cmd(i, a)), cmd(6, arm(legs[0])), cmd(7, 0.4), cmd(8, arm(legs[3])), cmd(9, 0.4)];
    };
  }

  const api = { HZ, angles, muscles, puppet, coach, COACH };
  if (node) module.exports = api; else root.Gait = api;
})(this);
