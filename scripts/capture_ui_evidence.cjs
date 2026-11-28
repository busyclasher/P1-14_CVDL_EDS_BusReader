// Screenshots of every page and an axe accessibility audit, saved for the README.
// Usage (app running on 127.0.0.1:8000, Google Chrome installed):
//   node scripts/capture_ui_evidence.cjs [--camera-video path/to/feed.y4m]
// Writes docs/images/*.png and evaluation/accessibility/axe_results.json.
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright');
const AxeBuilder = require('@axe-core/playwright').default;

const root = path.resolve(__dirname, '..');
const base = process.env.EDS_TEST_URL || 'http://127.0.0.1:8000';
const images = path.join(root, 'docs/images');
const report = path.join(root, 'evaluation/accessibility/axe_results.json');
const videoArg = process.argv.indexOf('--camera-video');
const cameraVideo = videoArg > 0 ? path.resolve(process.argv[videoArg + 1]) : null;

async function audit(page, name, results) {
  const axe = await new AxeBuilder({page}).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
  results[name] = {
    violations: axe.violations.map(v => ({id: v.id, impact: v.impact, nodes: v.nodes.length})),
    passes: axe.passes.length,
    incomplete: axe.incomplete.length,
  };
}

async function shot(page, file, height = 1100) {
  await page.waitForTimeout(400);
  await page.screenshot({path: path.join(images, file), clip: {x: 0, y: 0, width: page.viewportSize().width, height}});
}

(async () => {
  fs.mkdirSync(images, {recursive: true});
  fs.mkdirSync(path.dirname(report), {recursive: true});
  const args = ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'];
  if (cameraVideo) args.push(`--use-file-for-fake-video-capture=${cameraVideo}`);
  const browser = await chromium.launch({channel: 'chrome', headless: true, args});
  const results = {};
  try {
    const context = await browser.newContext({viewport: {width: 1280, height: 1100}, permissions: ['camera']});
    const page = await context.newPage();
    page.setDefaultTimeout(60000);

    await page.goto(`${base}/`);
    await page.waitForLoadState('networkidle');
    await audit(page, 'home', results);
    await shot(page, 'home.png', 800);

    await page.goto(`${base}/detect`);
    await page.waitForFunction(() => document.getElementById('status').textContent === 'Analysis complete.');
    await audit(page, 'detect', results);
    await shot(page, 'detect.png', 1250);

    await page.goto(`${base}/live`);
    await page.locator('#options summary').waitFor();
    const first = page.waitForResponse(r => r.url().endsWith('/api/analysis') && r.status() === 200);
    await page.getByRole('button', {name: 'Start', exact: true}).click();
    await first;
    await page.locator('#viewer img').waitFor();
    await page.waitForTimeout(4000);
    await audit(page, 'live', results);
    await shot(page, 'live.png', 1150);
    await page.getByRole('button', {name: 'Stop', exact: true}).click();

    await page.goto(`${base}/evaluation`);
    await page.locator('#compare:not([disabled])').waitFor();
    const compared = page.waitForResponse(r => r.url().endsWith('/api/comparisons') && r.status() === 200);
    await page.getByRole('button', {name: 'Compare pipelines', exact: true}).click();
    await compared;
    await page.locator('#comparison-results .field-card').first().waitFor();
    await audit(page, 'evaluation', results);
    await shot(page, 'evaluation.png', 960);

    await page.goto(`${base}/models`);
    await page.locator('#walkthrough-viewer img').waitFor();
    await page.getByRole('button', {name: '2. Find the sign'}).click();
    await page.locator('#walkthrough-viewer .box').first().waitFor();
    await audit(page, 'how_it_works', results);
    await shot(page, 'how-it-works.png', 1000);

    await page.setViewportSize({width: 390, height: 844});
    await page.goto(`${base}/detect`);
    await page.waitForFunction(() => document.getElementById('status').textContent === 'Analysis complete.');
    await shot(page, 'detect-phone.png', 1700);
    await context.close();
  } finally {
    await browser.close();
  }
  const summary = {
    tool: 'axe-core via @axe-core/playwright, tags wcag2a, wcag2aa, wcag21aa',
    url: base,
    measured_at: new Date().toISOString(),
    pages: results,
  };
  fs.writeFileSync(report, JSON.stringify(summary, null, 2) + '\n');
  console.log(JSON.stringify(summary, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; });
