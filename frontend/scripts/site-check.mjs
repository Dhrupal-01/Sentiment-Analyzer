#!/usr/bin/env node
/**
 * Checks the built site (dist/) as GitHub Pages serves it, with no API anywhere: the only
 * server is Vite's preview of dist/, and every request that is not for one of the site's own
 * files is blocked and reported. Each page is checked at 380 px and 1280 px wide: it must show
 * its content, not scroll sideways, and log no error. Run `npm run build` first.
 *
 *   node scripts/site-check.mjs
 */
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { preview } from 'vite';

const FRONTEND = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const WIDTHS = [380, 1280];
const TIMEOUT_MS = 30_000;

/** Each page, the heading it must show, and what to open so hidden parts are checked too. */
const PAGES = [
  {
    name: 'results',
    hash: '',
    heading: 'Results',
    async open(page) {
      await page.locator('#table-3').waitFor({ timeout: TIMEOUT_MS });
      await openEvery(page, 'details');
      await expectSome(page, 'table.rtable', 'result tables');
    },
  },
  {
    name: 'explore',
    hash: '#/explore',
    heading: 'Explore the headlines',
    async open(page) {
      await expectSome(page, 'li.item', 'headlines');
      await page.getByLabel('Only headlines with explanations').check();
      await page.locator('details.explain').first().waitFor({ timeout: TIMEOUT_MS });
      await openEvery(page, 'details');
      await expectSome(page, '.ww [data-sign]', 'highlighted words');
      await page.locator('#credits-title').waitFor({ timeout: TIMEOUT_MS });
    },
  },
  {
    name: 'try',
    hash: '#/try',
    heading: 'Try a headline',
    async open(page) {
      await page
        .getByRole('button', { name: /^Download the model/ })
        .waitFor({ timeout: TIMEOUT_MS });
    },
  },
];

async function openEvery(page, selector) {
  for (const details of await page.locator(selector).all()) {
    if (!(await details.evaluate((element) => element.open))) {
      await details.locator(':scope > summary').click();
    }
  }
}

async function expectSome(page, selector, what) {
  await page.locator(selector).first().waitFor({ timeout: TIMEOUT_MS });
  const count = await page.locator(selector).count();
  if (count === 0) throw new Error(`no ${what} (${selector})`);
}

/** How far the page scrolls sideways, and the elements that stick out past the viewport. */
function sideways() {
  const width = document.documentElement.clientWidth;
  const outside = [];
  for (const element of document.body.querySelectorAll('*')) {
    const box = element.getBoundingClientRect();
    if (box.width > 0 && box.right > width + 0.5) {
      outside.push(`${element.tagName.toLowerCase()}.${element.className} right=${box.right}`);
    }
  }
  return { overflow: document.documentElement.scrollWidth - width, outside: outside.slice(0, 5) };
}

const server = await preview({
  root: FRONTEND,
  configFile: path.join(FRONTEND, 'vite.config.ts'),
  preview: { port: 0, open: false },
  logLevel: 'error',
});
const siteUrl = server.resolvedUrls?.local[0];
if (!siteUrl) throw new Error('The Vite preview server did not start');
const site = new URL(siteUrl);

const failures = [];
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  for (const width of WIDTHS) {
    for (const spec of PAGES) {
      const context = await browser.newContext({ viewport: { width, height: 800 } });
      const page = await context.newPage();
      const blocked = [];
      await page.route('**/*', (route) => {
        const url = new URL(route.request().url());
        if (url.origin === site.origin && url.pathname.startsWith(site.pathname)) {
          return route.continue();
        }
        blocked.push(url.href);
        return route.abort();
      });
      const errors = [];
      page.on('console', (message) => {
        if (message.type() === 'error') errors.push(message.text());
      });
      page.on('pageerror', (error) => errors.push(String(error)));

      const where = `${spec.name} at ${width} px`;
      const before = failures.length;
      try {
        await page.goto(new URL(spec.hash, site).href);
        await page.getByRole('heading', { level: 1, name: spec.heading }).waitFor({
          timeout: TIMEOUT_MS,
        });
        await spec.open(page);
        const { overflow, outside } = await page.evaluate(sideways);
        if (overflow > 0) {
          failures.push(`${where}: scrolls ${overflow} px sideways: ${outside.join('; ')}`);
        }
      } catch (error) {
        failures.push(`${where}: ${error.message.split('\n')[0]}`);
      }
      if (blocked.length)
        failures.push(`${where}: requests outside the site: ${blocked.join(', ')}`);
      if (errors.length) failures.push(`${where}: errors: ${errors.join(' | ')}`);
      console.log(`${failures.length > before ? 'FAIL' : 'ok'} ${where}`);
      await context.close();
    }
  }
} finally {
  await browser.close();
  await server.close();
}

if (failures.length) {
  console.error(`\nThe site check failed:\n- ${failures.join('\n- ')}`);
  process.exitCode = 1;
} else {
  console.log(
    `\nEvery page rendered at ${WIDTHS.join(' and ')} px with no request outside the site, ` +
      'no sideways scrolling and no error.'
  );
}
