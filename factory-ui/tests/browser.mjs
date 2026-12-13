import { execFile } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { preview } from 'vite';

// Serve the test outside the published files. Chrome loads the real build under
// the same subpath as GitHub Pages, including the shared menu and stylesheets.
const smoke = readFileSync(new URL('./browser.html', import.meta.url));
const chrome = process.env.CHROME_BIN || ({
  win32: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  darwin: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
}[process.platform] ?? 'google-chrome');
const server = await preview({
  build: { outDir: process.argv[2] ?? 'dist' },
  preview: { host: '127.0.0.1', port: 0 },
  plugins: [{
    name: 'factory-browser-test',
    configurePreviewServer(server) {
      // Check recovery once, then serve the unmodified snapshot for both pages.
      let first = true;
      server.middlewares.use('/anki-rwkv/data/factory.json', (_, res, next) => {
        if (!first) return next();
        first = false;
        res.end(JSON.stringify({ updated: { invalid: true }, results: [] }));
      });
      server.middlewares.use('/check.html', (_, res) => {
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        res.end(smoke);
      });
    },
  }],
});
const profile = mkdtempSync(join(tmpdir(), 'factory-browser-'));
try {
  const url = 'http://127.0.0.1:' + server.httpServer.address().port + '/check.html';
  const { stdout } = await promisify(execFile)(chrome, [
    '--headless', '--disable-gpu', '--disable-background-networking',
    '--no-first-run', '--no-default-browser-check', '--user-data-dir=' + profile,
    '--dump-dom', '--virtual-time-budget=20000', url,
  ], { timeout: 45000, windowsHide: true });
  if (!stdout.includes('<body id="passed">')) throw new Error(stdout.slice(-800) || 'No browser output');
  console.log('Factory overview and archive passed Chrome checks at 1440 and 390 pixels.');
} finally {
  await server.close();
  rmSync(profile, { recursive: true, force: true, maxRetries: 3 });
}
