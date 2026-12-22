// Render poster.html to poster.pdf as a single page, 720 CSS pixels wide, with headless Chrome.
//
//     node tools/render_poster.js [page.html] [poster.pdf] [width]
//
// tools/make_poster.py writes poster.html; this prints it. It uses only Node's built-ins and a
// Chrome or Chromium binary (set CHROME to choose one), speaking the DevTools protocol directly.
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');

const [html = 'poster.html', pdf = 'poster.pdf', widthArg = '720'] = process.argv.slice(2);
const width = parseFloat(widthArg);
const port = 9400 + Math.floor(Math.random() * 1000);
const profile = fs.mkdtempSync('/tmp/complexity-poster-');
const chrome = spawn(process.env.CHROME || 'google-chrome',
  ['--headless=new', '--disable-gpu', '--no-first-run', `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`, 'about:blank'],
  { stdio: 'ignore' });

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function target() {
  for (let _ = 0; _ < 100; _++) {                      // Chrome takes a moment to open its port
    try {
      const tab = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' });
      return await tab.json();
    } catch (_) {
      await sleep(100);
    }
  }
  throw new Error('Chrome did not open its debugging port');
}

(async () => {
  try {
    const tab = await target();
    const socket = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
    let next = 0;
    const waiting = new Map();
    const events = [];
    socket.onmessage = ({ data }) => {
      const message = JSON.parse(data);
      if (message.id) waiting.get(message.id)(message);
      else events.push(message);
    };
    const send = (method, params = {}) => new Promise((resolve) => {
      const id = ++next;
      waiting.set(id, resolve);
      socket.send(JSON.stringify({ id, method, params }));
    });
    const waitFor = async (method) => {
      for (let _ = 0; _ < 200; _++) {
        const found = events.findIndex((event) => event.method === method);
        if (found >= 0) return events.splice(found, 1)[0];
        await sleep(50);
      }
      throw new Error(`${method} did not arrive`);
    };

    await send('Page.enable');
    await send('Emulation.setEmulatedMedia', { media: 'print' });   // measure the page as it will print
    await send('Emulation.setDeviceMetricsOverride', { width, height: 1000, deviceScaleFactor: 1, mobile: false });
    const loaded = waitFor('Page.loadEventFired');
    await send('Page.navigate', { url: `file://${path.resolve(html)}` });
    await loaded;
    await sleep(1000);                                  // the frames are inline images, but let them decode
    const { result } = await send('Runtime.evaluate', {
      expression: 'Math.max(document.documentElement.scrollHeight, document.body.scrollHeight)', returnByValue: true,
    });
    // The printed page can be taller than the emulated one (a footer laid out in flow, a block that
    // will not split), so the true height is found by printing: double up until it fits on one page,
    // then bisect back down to the last pixel that still fits.
    const print = async (height) => {
      const printed = await send('Page.printToPDF', {
        paperWidth: width / 96, paperHeight: height / 96, printBackground: true,
        marginTop: 0, marginRight: 0, marginBottom: 0, marginLeft: 0,
      });
      if (printed.error) throw new Error(JSON.stringify(printed.error));
      return Buffer.from(printed.result.data, 'base64');
    };
    const fits = (buffer) => /\/Type\s*\/Pages\b[\s\S]{0,400}?\/Count\s+1\b/.test(buffer.toString('latin1'));
    let low = 0;
    let high = Math.ceil(result.result.value);
    let buffer = await print(high);
    for (let round = 0; !fits(buffer); round++) {
      if (round > 3) throw new Error('the poster needs more than sixteen times its measured height');
      low = high;
      high *= 2;
      buffer = await print(high);
    }
    while (high - low > 1) {
      const middle = Math.floor((low + high) / 2);
      const attempt = await print(middle);
      if (fits(attempt)) {
        high = middle;
        buffer = attempt;
      } else {
        low = middle;
      }
    }
    fs.writeFileSync(pdf, buffer);
    console.log(`${pdf}: one page of ${width} x ${high} CSS pixels, from ${html}`);
    socket.close();
  } finally {
    chrome.kill();
    await sleep(300);                                    // let Chrome let go of its profile before it is removed
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
})().catch((error) => { chrome.kill(); console.error(error.message); process.exit(1); });
