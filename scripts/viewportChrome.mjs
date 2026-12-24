import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright-core';

const urls = {
  '/dist/oidn.js': new URL('../dist/oidn.js', import.meta.url),
  '/spatial': process.env.OIDN_VIEWPORT_SPATIAL,
  '/temporal': process.env.OIDN_VIEWPORT_TEMPORAL,
  '/small': new URL('../weights/rt_hdr_alb_nrm_small.tza', import.meta.url),
  '/base': new URL('../weights/rt_hdr_alb_nrm.tza', import.meta.url)
};
const chrome = process.env.CHROME_PATH ?? [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
].find(existsSync);
assert.ok(chrome && urls['/spatial'] && urls['/temporal'], 'Set CHROME_PATH if needed and supply both TZA files');
// Playwright's default flags change browser features. Start a clean profile
// with only the headless and automation arguments needed by this runner.
export async function withViewportChrome(run, { experimental = false, baseline } = {}) {
  const files = new Map(Object.entries(urls));
  if (baseline) files.set('/baseline.js', baseline);
  const profile = mkdtempSync(join(tmpdir(), 'oidn-viewport-'));
  const args = ['--headless', '--no-first-run', '--no-default-browser-check', '--remote-debugging-pipe',
    '--user-data-dir=' + profile];
  if (experimental) args.push('--enable-unsafe-webgpu');
  let browser;
  try {
    browser = await chromium.launch({ executablePath: chrome, ignoreDefaultArgs: true, args: [...args, 'about:blank'] });
    const page = await browser.newPage();
    await page.route('http://127.0.0.1/**', route => {
      const path = new URL(route.request().url()).pathname;
      if (path === '/') return route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>Viewport</title>' });
      const file = files.get(path);
      if (!file) return route.fulfill({ status: 404 });
      return route.fulfill({ path: file instanceof URL ? fileURLToPath(file) : file,
        contentType: path.endsWith('.js') ? 'text/javascript' : 'application/octet-stream' });
    });
    await page.goto('http://127.0.0.1/');
    return await run(page, browser.version());
  } finally {
    await browser?.close();
    rmSync(profile, { recursive: true, force: true, maxRetries: 3 });
  }
}
