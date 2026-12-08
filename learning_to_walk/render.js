// Draws the track and the stickman. Shared by the mouse game (index.html) and the AI page (ai.html).
(function (root) {
  const { Walker, planck } = root;

  // o: { W, top, height, ppm (pixels per metre), camX, camY, v (theme colour lookup), falls: [x...] }
  function scene(ctx, sim, o) {
    const sx = x => (x - o.camX) * o.ppm + o.W * 0.38, base = o.top + o.height * 0.74, sy = y => base - (y - o.camY) * o.ppm;
    const v = o.v, ppm = o.ppm;
    ctx.save();
    ctx.beginPath(); ctx.rect(0, o.top, o.W, o.height); ctx.clip();
    // ground: sand under the terrain line, metre ticks, a label every 5 m
    const x0 = o.camX - o.W * 0.38 / ppm - 0.5, x1 = o.camX + o.W * 0.62 / ppm + 0.5;
    const line = () => { for (let x = x0; x <= x1; x += 0.05) ctx.lineTo(sx(x), sy(Walker.groundY(x))); };
    ctx.beginPath(); ctx.moveTo(sx(x0), o.top + o.height); line(); ctx.lineTo(sx(x1), o.top + o.height);
    ctx.fillStyle = v('--sand'); ctx.fill();
    ctx.beginPath(); line(); ctx.strokeStyle = v('--ink'); ctx.lineWidth = 3; ctx.stroke();
    ctx.fillStyle = v('--far'); ctx.font = '600 13px Nunito,system-ui'; ctx.textAlign = 'center';
    for (let m = Math.ceil(x0 - Walker.START_X); m <= x1 - Walker.START_X; m++) {
      const gx = m + Walker.START_X, gy = sy(Walker.groundY(gx));
      ctx.fillRect(sx(gx) - 1, gy + 12, 2, 12);
      if (m % 5 === 0 && m >= 0) ctx.fillText(m + ' m', sx(gx), gy + 42);
    }
    ctx.fillStyle = v('--red');
    for (const f of o.falls || []) ctx.fillRect(sx(f) - 2, sy(Walker.groundY(f)) - 14, 4, 14);
    // finish post
    const fx = Walker.GOAL + Walker.START_X, fy = sy(Walker.groundY(fx));
    for (let i = 0; i < 10; i++) { ctx.fillStyle = i % 2 ? v('--ink') : v('--bg'); ctx.fillRect(sx(fx) - 5, fy - i * 12 - 12, 10, 12); }
    ctx.strokeStyle = v('--ink'); ctx.lineWidth = 1.5; ctx.strokeRect(sx(fx) - 5, fy - 120, 10, 120);
    // stickman: far limbs grey, near limbs ink
    const seg = (b, ax, ay, bx, by, w, col) => {
      const p = b.getWorldPoint(planck.Vec2(ax, ay)), q = b.getWorldPoint(planck.Vec2(bx, by));
      ctx.strokeStyle = col; ctx.lineWidth = w * ppm; ctx.beginPath(); ctx.moveTo(sx(p.x), sy(p.y)); ctx.lineTo(sx(q.x), sy(q.y)); ctx.stroke();
    };
    const legs = (L, col) => { seg(L.thigh, 0, 0.2, 0, -0.225, 0.085, col); seg(L.shin, 0, 0.225, 0, -0.2, 0.08, col); seg(L.foot, -0.06, 0, 0.18, 0, 0.07, col); };
    const arms = (A, col) => {
      seg(A.upper, 0, 0.16, 0, -0.16, 0.07, col); seg(A.fore, 0, 0.15, 0, -0.15, 0.065, col);
      const h = A.fore.getWorldPoint(planck.Vec2(0, -0.16)); ctx.fillStyle = col; ctx.beginPath(); ctx.arc(sx(h.x), sy(h.y), 0.045 * ppm, 0, 7); ctx.fill();
    };
    ctx.lineCap = 'round';
    const ink = v('--ink'), far = v('--far');
    arms(sim.AR, far); legs(sim.R, far);
    seg(sim.torso, 0, 0.3, 0, -0.3, 0.1, ink);
    const hd = sim.torso.getWorldPoint(planck.Vec2(0, 0.44)), eye = sim.torso.getWorldPoint(planck.Vec2(0.06, 0.46));
    ctx.fillStyle = v('--bg'); ctx.strokeStyle = ink; ctx.lineWidth = 0.05 * ppm;
    ctx.beginPath(); ctx.arc(sx(hd.x), sy(hd.y), 0.13 * ppm, 0, 7); ctx.fill(); ctx.stroke();
    ctx.fillStyle = ink; ctx.beginPath(); ctx.arc(sx(eye.x), sy(eye.y), 0.022 * ppm, 0, 7); ctx.fill();
    legs(sim.L, ink); arms(sim.AL, ink);
    ctx.restore();
  }

  // Theme colours from CSS custom properties (they use light-dark(), which only the browser can resolve).
  function palette() {
    const probe = document.body.appendChild(document.createElement('i'));
    probe.hidden = true;
    let cache = {}, at = -1e9;
    return now => {
      if (now - at > 500) { at = now; cache = {}; } // re-read twice a second so theme switches apply
      return n => cache[n] ??= (probe.style.color = `var(${n})`, getComputedStyle(probe).color);
    };
  }

  root.Render = { scene, palette };
})(this);
