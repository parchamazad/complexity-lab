// Open web/index.html in headless Chrome, use it the way a keyboard or reduced-motion user
// would, and print what happened as JSON: { "<check>": true | "what went wrong", ... }.
//
//     node tools/web_page_checks.js [page.html]
//
// tests/test_web_accessibility.py runs this. It uses only Node's built-ins and a Chrome or
// Chromium binary (set CHROME to choose one), speaking the DevTools protocol directly.
const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const page = path.resolve(process.argv[2] || path.join(__dirname, '..', 'web', 'index.html'));
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'complexity-page-'));
const chrome = spawn(process.env.CHROME || 'google-chrome',
  ['--headless=new', '--disable-gpu', '--no-first-run', '--window-size=1200,800',
    `--user-data-dir=${profile}`, '--remote-debugging-port=0', 'about:blank'],
  { stdio: 'ignore' });
chrome.on('error', (error) => { console.error(error.message); process.exit(1); });

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function connect() {
  const portFile = path.join(profile, 'DevToolsActivePort');      // Chrome writes the port it chose here
  for (let i = 0; i < 200 && !fs.existsSync(portFile); i++) await sleep(100);
  await sleep(100);
  const port = fs.readFileSync(portFile, 'utf8').split('\n')[0];
  const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
  const socket = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  let next = 0;
  const waiting = new Map();
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) { waiting.get(message.id)(message); waiting.delete(message.id); }
  };
  return (method, params = {}) => new Promise((resolve) => {
    const id = ++next;
    waiting.set(id, resolve);
    socket.send(JSON.stringify({ id, method, params }));
  });
}

const KEYS = { Enter: [13, '\r'], ' ': [32, ' '], Tab: [9, ''], ArrowLeft: [37, ''], ArrowUp: [38, ''], ArrowRight: [39, ''], ArrowDown: [40, ''] };

(async () => {
  const results = {};
  try {
    const send = await connect();
    const run = async (expression) => {
      const { result, error } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
      if (error) throw new Error(error.message);
      if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description?.split('\n')[0] || 'exception');
      return result.result.value;
    };
    const press = async (key, times = 1) => {
      const [windowsVirtualKeyCode, text] = KEYS[key];
      for (let i = 0; i < times; i++) {
        await send('Input.dispatchKeyEvent', { type: text ? 'keyDown' : 'rawKeyDown', key, code: key === ' ' ? 'Space' : key, windowsVirtualKeyCode, text });
        await send('Input.dispatchKeyEvent', { type: 'keyUp', key, code: key === ' ' ? 'Space' : key, windowsVirtualKeyCode });
      }
    };
    const open = async (motion) => {
      await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: motion }] });
      await send('Page.navigate', { url: `file://${page}` });
      for (let i = 0; i < 100; i++) {
        await sleep(100);
        if (await run('document.readyState === "complete" && typeof active === "object" && !!active').catch(() => false)) return;
      }
      throw new Error('the page did not load');
    };
    const expect = (ok, message) => { if (!ok) throw new Error(message); };
    const check = async (name, motion, body) => {
      try { await open(motion); await body(); results[name] = true; } catch (error) { results[name] = error.message; }
    };
    const picture = () => run('active.canvas.toDataURL()');
    const togglePause = () => run('document.getElementById("pauseBtn").click()');
    const status = () => run('document.getElementById("status").textContent');
    await send('Page.enable');

    const MOVING = ['life', 'boids', 'ant', 'fire', 'physarum', 'turing', 'wealth', 'bank'];
    await check('pause freezes every moving tab, and play resumes it', 'no-preference', async () => {
      for (const id of MOVING) {
        await run(`selectSim("${id}")`);
        await togglePause(); await sleep(100);
        const before = await picture(); await sleep(250);
        expect(before === await picture(), `${id} moved while paused`);
        await togglePause(); await sleep(400);
        expect(before !== await picture(), `${id} did not resume`);
      }
    });
    await check('the pause button says what it will do', 'no-preference', async () => {
      const label = () => run('document.getElementById("pauseBtn").textContent');
      expect(/pause/i.test(await label()), 'does not say pause while running');
      await togglePause();
      expect(/play/i.test(await label()), 'does not say play while paused');
    });
    await check('painting still shows while paused', 'no-preference', async () => {
      await togglePause();
      await run('SIMS.life.grid.fill(0)'); await sleep(100);
      const empty = await picture();
      await run('lifePaint({ x: 300, y: 300 })'); await sleep(100);
      expect(empty !== await picture(), 'the painted cells are not drawn');
    });
    await check('reduced motion starts the page paused', 'reduce', async () => {
      await run('selectSim("ant")'); await sleep(100);
      const steps = await run('SIMS.ant.steps'); await sleep(250);
      expect(steps === await run('SIMS.ant.steps'), 'the ant is walking');
      await togglePause(); await sleep(250);
      expect(steps < await run('SIMS.ant.steps'), 'play does not start it');
    });
    await check('every tab can be opened while paused, and played from there', 'reduce', async () => {
      await run('window.broken = []; window.addEventListener("error", (e) => window.broken.push(active.title + ": " + e.message))');
      for (const id of await run('Object.keys(SIMS)')) { await run(`selectSim("${id}")`); await sleep(120); }
      await togglePause();
      for (const id of await run('Object.keys(SIMS)')) { await run(`selectSim("${id}")`); await sleep(120); }
      const broken = await run('broken.join("; ")');
      expect(!broken, broken);
      await run('selectSim("ant")'); await sleep(200);
      expect(await run('SIMS.ant.steps') > 0, 'the page stopped drawing');
    });
    await check('without that preference the page starts running', 'no-preference', async () => {
      await run('selectSim("ant")'); await sleep(300);
      expect(await run('SIMS.ant.steps') > 0, 'the ant is standing still');
    });
    await check('a paused tour waits for the reader', 'no-preference', async () => {
      await run('window.slow = 0; const realTimeout = window.setTimeout; window.setTimeout = (f, ms, ...rest) => { if (ms > 3000) window.slow++; return realTimeout(f, ms, ...rest); }');
      await run('startTour()');
      expect(await run('slow') === 1, 'a running tour should move on by itself');
      await togglePause();
      await run('tourNext()');
      expect(await run('slow') === 1, 'the paused tour still moves on by itself');
      expect(await run('tourTimer === null'), 'the old timer is still set');
      await togglePause();
      expect(await run('slow') === 2, 'the tour does not carry on after play');
    });
    await check('Vaccines can be won from the keyboard alone', 'no-preference', async () => {
      await run('selectSim("epidemic"); active.canvas.focus()');
      expect(await run('document.activeElement === active.canvas'), 'the network cannot take focus');
      await press('ArrowRight');
      const visited = new Set();
      for (let i = 0; i < 120; i++) { visited.add(await run('SIMS.epidemic.cursor')); await press('ArrowRight'); }
      expect(visited.size === 120, `the right arrow reaches ${visited.size} of 120 people`);
      const from = await run('SIMS.epidemic.cursor');
      await press('ArrowDown'); await press('ArrowUp');
      expect(typeof await run('SIMS.epidemic.cursor') === 'number', 'the cursor was lost');
      expect(/contact/.test(await status()), `person ${from} is not announced: "${await status()}"`);
      const colour = () => run('{ const s = SIMS.epidemic, [x, y] = s.pos[s.cursor]; s.ctx.getImageData(x, y, 1, 1).data.join() }');
      const plain = await colour();
      await press('Enter');
      expect(await run('SIMS.epidemic.vax.size') === 1, 'Enter gives no dose');
      await sleep(100);
      expect(plain !== await colour(), 'a vaccinated person looks like the others');
      expect(/14 doses left/.test(await status()), `the dose is not announced: "${await status()}"`);
      await press('Enter');
      expect(await run('SIMS.epidemic.vax.size') === 0, 'Enter does not take the dose back');
      for (let i = 0; i < 15; i++) { await press('Enter'); await press('ArrowRight'); }
      expect(await run('SIMS.epidemic.vax.size') === 15, 'could not spend 15 doses');
      await press('Enter');
      expect(await run('SIMS.epidemic.vax.size') === 15, 'gave a 16th dose');
      expect(/no doses left/i.test(await status()), `the refusal is not announced: "${await status()}"`);
      for (let i = 0; i < 10 && !(await run('/Outbreak/.test(document.activeElement.textContent)')); i++) await press('Tab');
      await press('Enter');
      for (let i = 0; i < 100 && !(await run('!!SIMS.epidemic.result')); i++) await sleep(100);
      await sleep(100);
      expect(/random .*%.*hubs .*%/.test(await status()), `the verdict is not announced: "${await status()}"`);
    });
    await check('an outbreak released while paused goes straight to its result', 'reduce', async () => {
      await run('selectSim("epidemic"); for (let i = 0; i < 15; i++) SIMS.epidemic.vax.add(i)');
      await run('[...document.querySelectorAll("#panel button")].find((b) => /Outbreak/.test(b.textContent)).click()');
      await sleep(300);
      expect(await run('!!SIMS.epidemic.result'), 'no result');
    });
    await check('arrow keys and Enter do what the mouse does on the painting tabs', 'reduce', async () => {
      const act = {
        life: ['SIMS.life.grid.fill(0)', 'SIMS.life.grid.reduce((a, b) => a + b)'],
        sand: ['0', 'SIMS.sand.total'],
        ant: ['0', 'SIMS.ant.x * 1000 + SIMS.ant.y'],
        physarum: ['0', 'JSON.stringify(SIMS.physarum.food)'],
        turing: ['SIMS.turing.B.fill(0)', 'SIMS.turing.B.reduce((a, b) => a + b)'],
      };
      for (const [id, [prepare, measure]] of Object.entries(act)) {
        await run(`selectSim("${id}"); active.canvas.focus(); ${prepare}`);
        const before = await run(measure);
        await press('ArrowRight', 5); await press('ArrowUp', 3); await press('Enter');
        expect(before !== await run(measure), `Enter does nothing on ${id}`);
        expect(await run('mouse.down') === false, `${id} is left with the button held down`);
      }
      await run('selectSim("boids"); active.canvas.focus()');
      await press('ArrowRight');
      expect(await run('mouse.inside'), 'the hawk does not follow the arrow keys');
      await run('active.canvas.blur()');
      expect(await run('!mouse.inside'), 'the hawk stays after focus leaves');
    });
    await check('names and states are exposed to a screen reader', 'no-preference', async () => {
      for (const id of await run('Object.keys(SIMS)')) {
        await run(`selectSim("${id}")`);
        expect(await run('(active.canvas.getAttribute("aria-label") || "").length > 10'), `${id}: the picture has no name`);
        const current = await run('[...document.querySelectorAll("nav button[aria-current=true]")].map((b) => b.dataset.id).join()');
        expect(current === id, `${id}: the tab marked current is "${current}"`);
      }
      expect(await run('[...document.querySelectorAll("button")].every((b) => /[a-z]{3}/i.test(b.getAttribute("aria-label") || b.textContent))'), 'a button has no readable name');
    });
    await check('text and edges have enough contrast', 'no-preference', async () => {
      const low = await run(`(() => {
        const paint = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
        // The colour of a stack of CSS colours painted over one another, then its WCAG luminance.
        const luminance = (...stack) => {
          paint.clearRect(0, 0, 1, 1);
          for (const colour of stack) { paint.fillStyle = colour; paint.fillRect(0, 0, 1, 1); }
          const [r, g, b] = [...paint.getImageData(0, 0, 1, 1).data].map((v) => v / 255).map((v) => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
          return 0.2126 * r + 0.7152 * g + 0.0722 * b;
        };
        const ratio = (a, b) => (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
        const style = (el) => getComputedStyle(el);
        selectSim("epidemic"); epidemicDraw();
        const danger = style(document.querySelector("#panel .danger")), hint = style(document.querySelector(".hint"));
        const error = document.createElement("p"); error.className = "glsl-error"; document.getElementById("panel").append(error);
        const rows = [
          ["danger button", ratio(luminance(danger.color), luminance(danger.backgroundColor)), 4.5],
          ["shader error", ratio(luminance(style(error).color), luminance(style(document.getElementById("panel")).backgroundColor)), 4.5],
          ["hint over a white cell", ratio(luminance(hint.color), luminance("#fff", hint.backgroundColor)), 4.5],
          ["contacts between people", ratio(luminance(SIMS.epidemic.ctx.strokeStyle), luminance("#09101c")), 3],
        ];
        return rows.filter(([, got, need]) => got < need).map(([name, got, need]) => name + " " + got.toFixed(2) + " < " + need).join("; ");
      })()`);
      expect(!low, low);
    });
    await check('every slider starts on the value it was given, and shows it', 'reduce', async () => {
      const odd = await run(`Object.keys(SIMS).flatMap((id) => { selectSim(id); return SIMS[id].controls.filter((c) => c.input && +c.input.value !== c.value).map((c) => id + " " + c.label + " " + c.input.value + " for " + c.value); }).join("; ")`);
      expect(!odd, odd);
      await run('selectSim("hole"); setSliders(SIMS.hole, { inclination: 80.5 })');
      expect(/80\.5/.test(await run('document.querySelector("#panel output").textContent')), 'an inclination of 80.5 is rounded away');
    });
    await check('choosing a tab ends the tour', 'no-preference', async () => {
      await run('startTour(); document.querySelector("nav button[data-id=ant]").click()');
      expect(await run('tourTimer === null'), 'the tour would still switch tabs');
      expect(!(await run('document.getElementById("tourBar").classList.contains("show")')), 'the tour bar is still up');
      expect(await run('active === SIMS.ant'), 'the chosen tab is not open');
    });
    const resize = (width, height) => send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
    await check('pictures follow the window size', 'reduce', async () => {
      try {
        for (const id of await run('Object.keys(SIMS)')) {
          await resize(1200, 800); await run(`selectSim("${id}")`); await sleep(120);
          await resize(800, 600); await sleep(200);
          const [wide, stage] = await run('[active.canvas.width / (active === SIMS.hole && active.gl ? active.scale : 1), stageEl.clientWidth]');
          expect(Math.abs(wide - stage) < 3, `${id} is drawn ${wide} wide on a stage of ${stage}`);
        }
        await resize(1200, 800); await run('selectSim("epidemic")'); await sleep(120); await resize(800, 600); await sleep(200);
        expect(await run('SIMS.epidemic.pos.every(([x, y]) => x < SIMS.epidemic.canvas.width && y < SIMS.epidemic.canvas.height)'), 'people are left outside the picture');
        await resize(1200, 800); await run('selectSim("boids")'); await sleep(120); await resize(800, 600); await sleep(200);
        expect(await run('SIMS.boids.w === SIMS.boids.canvas.width && [...SIMS.boids.px.slice(0, SIMS.boids.n)].every((x) => x <= SIMS.boids.w)'), 'the flock keeps the old box');
      } finally { await send('Emulation.clearDeviceMetricsOverride'); }
    });
    await check('a phone-sized screen leaves room for the picture', 'reduce', async () => {
      try {
        await resize(320, 640); await sleep(200);
        const [w, h, page] = await run('[stageEl.clientWidth, stageEl.clientHeight, document.documentElement.scrollWidth]');
        expect(w >= 300 && h >= 200, `the picture gets ${w} x ${h}`);
        expect(page <= 320, `the page is ${page} wide`);
      } finally { await send('Emulation.clearDeviceMetricsOverride'); }
    });
    await check('holding the button pours sand, onto the pile only, and clear starts the count again', 'no-preference', async () => {
      await run(`selectSim("sand"); { const c = active.canvas, r = c.getBoundingClientRect();
        c.dispatchEvent(new PointerEvent("pointerdown", { clientX: r.left + 200, clientY: r.top + 200, bubbles: true })); }`);
      const first = await run('SIMS.sand.total'); await sleep(400);
      expect(await run('SIMS.sand.total') > first + 6, 'holding still pours nothing more');
      await run('window.dispatchEvent(new PointerEvent("pointerup"))'); await sleep(100);
      const last = await run('SIMS.sand.total'); await sleep(200);
      expect(last === await run('SIMS.sand.total'), 'it still pours after the button is released');
      await run('[...document.querySelectorAll("#panel button")].find((b) => b.textContent === "clear").click()');
      expect(await run('SIMS.sand.total') === 0, 'clear keeps the old grain count');
      const far = await run('for (let i = 0; i < 60; i++) sandPour({ x: 0, y: 0 }); { const s = SIMS.sand, n = s.N; let far = 0; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (x > n / 2 || y > n / 2) far += s.grid[y * n + x]; far; }');
      expect(far === 0, `${far} grains poured in one corner landed across the pile`);
    });
    await check('a strike finds the last tree', 'reduce', async () => {
      const lit = await run('selectSim("fire"); { let lit = 0; for (let k = 0; k < 20; k++) { SIMS.fire.g.fill(0); SIMS.fire.g[777] = 1; fireStrike(); lit += SIMS.fire.g[777] === 2; } lit; }');
      expect(lit === 20, `it hit ${lit} times in 20`);
    });
    await check('clear puts the ant back at the start', 'no-preference', async () => {
      await run('selectSim("ant")'); await sleep(200);
      await run('setPaused(true); [...document.querySelectorAll("#panel button")].find((b) => b.textContent === "clear").click()');
      expect(await run('SIMS.ant.steps === 0 && SIMS.ant.x === SIMS.ant.N >> 1 && SIMS.ant.dir === 0'), 'the old count, place or heading is kept');
    });
    await check('a fast screen does not run the models faster', 'reduce', async () => {
      for (const hz of [60, 75, 120, 144]) {
        const steps = await run(`{ owed = 0; let steps = 0; for (let i = 0; i < ${hz} * 5; i++) steps += due(1 / ${hz}); steps; }`);
        expect(Math.abs(steps - 300) <= 2, `${steps} steps in 5 s at ${hz} Hz, not 300`);
      }
    });
    await check('a black hole that cannot be drawn says why', 'reduce', async () => {
      await run('HTMLCanvasElement.prototype.getContext = ((real) => function (kind, ...rest) { return kind === "webgl" ? null : real.call(this, kind, ...rest); })(HTMLCanvasElement.prototype.getContext); selectSim("hole")');
      expect(/webgl/i.test(await run('document.querySelector("#panel .glsl-error")?.textContent || ""')), 'no word that WebGL is missing');
      // a stand-in for a driver that rejects the shader
      await run(`HTMLCanvasElement.prototype.getContext = ((real) => function (kind, ...rest) {
        return kind !== "webgl" ? real.call(this, kind, ...rest) : new Proxy({}, { get: (_, name) => name === "getShaderInfoLog" ? () => "line 7: no such function" : () => null }); })(HTMLCanvasElement.prototype.getContext); selectSim("hole")`);
      expect(/line 7/.test(await run('document.querySelector("#panel .glsl-error")?.textContent || ""')), 'the shader error is not shown');
    });
    await check('after an outbreak, changing a dose clears the old verdict; too few doses says so', 'reduce', async () => {
      await run('selectSim("epidemic"); for (let i = 0; i < 15; i++) epidemicDose(i)');
      const outbreak = '[...document.querySelectorAll("#panel button")].find((b) => /Outbreak/.test(b.textContent)).click()';
      await run(outbreak); await sleep(200);
      expect(await run('!!SIMS.epidemic.result'), 'no result to begin with');
      await run('epidemicDose(0)');
      expect(await run('SIMS.epidemic.result === null && SIMS.epidemic.state.every((v) => v === 0)'), 'the old outbreak is still on the picture');
      await sleep(100); const before = await picture();
      await run(outbreak); await sleep(100);
      expect(before !== await picture(), 'nothing visible happens with 14 doses');
    });
    await check('what the words say about the numbers holds', 'reduce', async () => {
      const count = await run('SIMS.boids.controls.find((c) => c.label === "count").value');
      expect(await run(`TOUR.find(([id]) => id === "boids")[1].includes("${count} strangers")`), `the flock has ${count} boids`);
      const totals = await run('[0, 0.15, 0.3, 0.5].map((tax) => { const eco = bankEconomy(400, 100); for (let r = 0; r < 720; r++) bankRound(eco, tax, 0.5); return eco.total; })');
      expect(totals.every((v, i) => i === 0 || v > totals[i - 1]), `more tax does not always win: ${totals.map(Math.round)}`);
      expect(/more tax always wins/.test(await run('SIMS.bank.controls[0].text')), 'the bank note hides that more tax always wins');
      expect(!/one per cell/.test((await run('SIMS.physarum.controls[0].text')).replace('at most one per cell', '')), 'the Physarum note says one agent per cell');
      for (const [id, name] of [['turing', 'Pearson 1993'], ['hole', 'Luminet 1979']])
        expect((await run(`SIMS.${id}.controls[0].text`)).includes(name), `${id} cites no source`);
    });
    await check('a finger paints on the picture instead of scrolling the page', 'reduce', async () => {
      await send('Emulation.setTouchEmulationEnabled', { enabled: true });
      await run('selectSim("sand"); poured = 0; ((real) => { sandPour = (...a) => { poured++; return real(...a); }; })(sandPour)');
      const box = await run('(({ left, top, width, height }) => ({ x: left + width / 2, y: top + height / 2 }))(active.canvas.getBoundingClientRect())');
      await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [box] });
      for (let i = 1; i <= 12; i++) { await send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x: box.x, y: box.y - 6 * i }] }); await sleep(20); }
      const seen = await run('poured');
      await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
      await send('Emulation.setTouchEmulationEnabled', { enabled: false });
      expect(seen >= 8, `only ${seen} of 13 touches reached the sand`);
      expect(await run('getComputedStyle(active.canvas).touchAction') === 'none', 'the browser may take the drag for a scroll');
    });
    await check('the tour fits a phone', 'reduce', async () => {
      await send('Emulation.setDeviceMetricsOverride', { width: 375, height: 812, deviceScaleFactor: 1, mobile: true });
      await run('startTour()');
      const steps = await run('TOUR.length');
      for (let i = 0; i < steps; i++) {
        const [bar, text] = await run('[...document.querySelectorAll("#tourBar, #tourText")].map((e) => { const r = e.getBoundingClientRect(); return [r.left, r.right, r.height]; })');
        expect(bar[0] >= 0 && bar[1] <= 375 && bar[2] < 812 / 3 && text[1] - text[0] > 250, `step ${i + 1}: box ${bar.map(Math.round)}, text ${text.map(Math.round)}`);
        if (i < steps - 1) await run('tourNext()');
      }
      await send('Emulation.clearDeviceMetricsOverride');
    });
    await check('the Fire tab claims no criticality it does not have', 'reduce', async () => {
      const words = await run('SIMS.fire.hint + " " + TOUR.find(([id]) => id === "fire")[1]');
      expect(!/edge of catastrophe|critical landscapes/.test(words), words);
    });
    console.log(JSON.stringify(results, null, 1));
  } finally {
    chrome.kill();
    await sleep(300);
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
})().catch((error) => { chrome.kill(); console.error(error.message); process.exit(1); });
