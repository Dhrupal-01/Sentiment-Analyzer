#!/usr/bin/env node
/**
 * Runs the live model in headless Chrome through the site's own code (src/lib/liveModel.ts)
 * and writes what it gave (ADR-071). scripts/demo_model.py browser-check calls this, then
 * compares the output with Python's ONNX path.
 *
 *   node scripts/browser-check.mjs --model-dir DIR --input IN.json --output OUT.json
 *
 * The model is served from DIR, a local folder laid out as the Hugging Face repository.
 * Every request that does not go to this local server is blocked and listed in the output.
 */
import { createReadStream } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';

const FRONTEND = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TIMEOUT_MS = 30 * 60 * 1000;

const { values: args } = parseArgs({
  options: {
    'model-dir': { type: 'string' },
    input: { type: 'string' },
    output: { type: 'string' },
  },
});
for (const name of ['model-dir', 'input', 'output']) {
  if (!args[name]) throw new Error(`--${name} is required`);
}
const modelDir = path.resolve(args['model-dir']);
const modelName = path.basename(modelDir);
const headlines = JSON.parse(await readFile(args.input, 'utf-8')).headlines;

const checkFiles = {
  name: 'browser-check-files',
  configureServer(server) {
    server.middlewares.use(async (req, res, next) => {
      const url = new URL(req.url ?? '/', 'http://localhost');
      if (url.pathname === '/__check/input.json') {
        res.setHeader('Content-Type', 'application/json');
        res.end(JSON.stringify({ modelId: modelName, localRoot: '/__check/models/', headlines }));
        return;
      }
      const prefix = `/__check/models/${modelName}/`;
      if (!url.pathname.startsWith(prefix)) return next();
      const file = path.resolve(modelDir, decodeURIComponent(url.pathname.slice(prefix.length)));
      const inside = file.startsWith(modelDir + path.sep);
      const found = inside && (await stat(file).catch(() => null))?.isFile();
      if (!found) {
        res.statusCode = 404;
        res.end();
        return;
      }
      createReadStream(file).pipe(res);
    });
  },
};

const server = await createServer({
  root: FRONTEND,
  configFile: path.join(FRONTEND, 'vite.config.ts'),
  plugins: [checkFiles],
  server: { port: 0 },
  logLevel: 'error',
});
await server.listen();
const base = server.resolvedUrls?.local[0];
if (!base) throw new Error('The Vite server did not start');

const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage();
  const external = [];
  await page.route('**/*', (route) => {
    const { hostname, href } = new URL(route.request().url());
    if (hostname === 'localhost' || hostname === '127.0.0.1') return route.continue();
    external.push(href);
    return route.abort();
  });
  const consoleErrors = [];
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(message.text());
  });
  page.on('pageerror', (error) => consoleErrors.push(String(error)));

  await page.goto(new URL('checks/browser-check.html', base).href);
  await page.waitForFunction(() => window.__browserCheck?.done === true, null, {
    timeout: TIMEOUT_MS,
  });
  const result = await page.evaluate(() => window.__browserCheck);
  const output = {
    browser: {
      name: 'Google Chrome (headless)',
      version: browser.version(),
      user_agent: await page.evaluate(() => navigator.userAgent),
    },
    external_requests: external,
    console_errors: consoleErrors,
    ...result,
  };
  await writeFile(args.output, JSON.stringify(output, null, 2) + '\n');
  if (result.error) {
    console.error(result.error);
    process.exitCode = 1;
  }
} finally {
  await browser.close();
  await server.close();
}
