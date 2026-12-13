// Render each paper-figure composite to an SVG via bigraph-loom (headless).
//
// Drives the running dashboard's loom (Download → svg export, which embeds fonts
// + KaTeX and writes UTF-8), saving one SVG per study under
// studies/<slug>/visualizations/. Run with the loom worktree as cwd so
// `import 'playwright'` resolves:
//   cd <loom-worktree>/vivarium_workbench/loom && node <abs>/render_loom_svgs.mjs
import { createRequire } from 'module';
import { mkdirSync, writeFileSync, readFileSync, existsSync } from 'fs';
import { dirname } from 'path';
// playwright + lz-string live in the serving workbench's loom node_modules.
// VW_LOOM (set by build_all_figures, discovered from the running dashboard) points
// at that loom dir; no hardcoded machine path.
const loomDir = process.env.VW_LOOM;
if (!loomDir || !existsSync(`${loomDir}/package.json`)) {
  console.error('render_loom_svgs: set VW_LOOM to the workbench loom dir '
    + '(…/vivarium_workbench/loom, with node_modules). '
    + 'Run figures via: python scripts/build_all_figures.py');
  process.exit(2);
}
const require = createRequire(`${loomDir}/package.json`);
const { chromium } = require('playwright');
const LZ = require('lz-string');  // encode committed default views into ?view=

// Override for a dashboard on a different port / a worktree: VW_BASE / VW_WS.
const BASE = process.env.VW_BASE || 'http://127.0.0.1:8099';
const WS = process.env.VW_WS || '/Users/eranagmon/code/spatio-flux';

// [studySlug, compositeId, svgStem, flags?]
//   flags: { detail: '<tier>', collapse: true, hyperedges: true,
//            ports: 'none'|'plain'|'types', config: 'on'|'off', contract: 'on'|'off' }
// nopersist=1 always loads the composite's saved default view for POSITIONS;
// these per-panel flags are applied ON TOP and OVERRIDE the saved view — so a
// panel saved in one mode still renders collapsed / as hyperedges when flagged
// (e.g. Fig 2a is the process-bigraph view saved in process mode, re-read as
// hyperedges; fig07e collapses its 16 per-bin dFBA processes). `detail` pins the
// whole loom detail tier ('' = Auto); ports/config/contract force individual
// Detail-menu features. Layout is always computed at the `full` tier.
// Jobless executor: the panel graph lives in figures-pipeline.yaml and is driven
// by build_all_figures.py, which writes the jobs to render for THIS run to a JSON
// file and passes it here. No embedded JOBS table (it used to be duplicated + the
// sync tool regex-parsed it back out). Job shape: [studySlug, compositeId, stem, flags].
//   node render_loom_svgs.mjs --jobs <path-to-json>
const jobsFlagIdx = process.argv.indexOf('--jobs');
if (jobsFlagIdx === -1 || !process.argv[jobsFlagIdx + 1]) {
  console.error('render_loom_svgs: --jobs <file.json> is required '
    + '(a JSON array of [studySlug, compositeId, stem, flags]). '
    + 'Run figures via: python scripts/build_all_figures.py');
  process.exit(2);
}
let RUN_JOBS;
try {
  RUN_JOBS = JSON.parse(readFileSync(process.argv[jobsFlagIdx + 1], 'utf-8'));
  if (!Array.isArray(RUN_JOBS)) throw new Error('jobs file is not an array');
} catch (e) {
  console.error('render_loom_svgs: could not read --jobs file:', String(e).split('\n')[0]);
  process.exit(2);
}

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1700, height: 1200 }, deviceScaleFactor: 2 });
let ok = 0;
for (const [slug, id, name, flags = {}] of RUN_JOBS) {
  const out = `${WS}/studies/${slug}/visualizations/${name}.svg`;
  // nopersist=1 → the render never writes layouts back (so it can't clobber the
  // user's saved default view). The composite's workspace default view (mode +
  // positions + detail + collapse) is applied on load; the render captures it.
  // Then the per-panel flags below are applied on top (they override the view).
  // bg=transparent → the loom exports SVG/PNG with NO white backdrop, so a panel
  // composited onto a colored figure background lets that background show through.
  const params = ['tabs=explore,document', 'nopersist=1', 'bg=transparent'];
  // Embed the composite's COMMITTED default view (positions + saved detail mix)
  // if one exists — this makes the render REPRODUCIBLE anywhere, independent of
  // the machine-local .pbg/loom-views. Loaded via ?view= (highest priority); the
  // per-panel flags below still override it (they apply after the view).
  // Per-panel flags FIRST, so a large ?view= (many nodes → long LZ string) can't
  // push them past a URL-length limit and get dropped (that silently disabled
  // font/contract/detail on big collapsed figures like fig-08).
  if (flags.detail) params.push(`detail=${flags.detail}`);
  if (flags.collapse) params.push('collapse=1');
  if (flags.hyperedges) params.push('hyperedges=1');
  if (flags.ports) params.push(`ports=${flags.ports}`);
  if (flags.stores) params.push(`stores=${flags.stores}`);
  if (flags.config) params.push(`config=${flags.config}`);
  if (flags.contract) params.push(`contract=${flags.contract}`);
  if (flags.figures) params.push(`figures=${flags.figures}`);
  if (flags.font) params.push(`font=${flags.font}`);
  if (flags.figure) params.push(`figure=${flags.figure}`);
  if (flags.layout) params.push(`layout=${flags.layout}`);
  // Committed default view (positions + saved detail mix) LAST — makes the render
  // reproducible; the per-panel flags above still override it (applied after).
  // EXCEPT a `layout` flag: a saved view restores POSITIONS, which pin the old
  // shape and silently defeat the chosen layout mode. So when a panel asks for a
  // layout, skip its saved view and let that mode compute the layout fresh (the
  // layout modes are deterministic, so the render stays reproducible).
  const viewFile = `${WS}/investigations/paper-figures/loom-views/${id}.json`;
  if (!flags.layout && existsSync(viewFile)) {
    try {
      const view = JSON.parse(readFileSync(viewFile, 'utf-8'));
      params.push('view=' + LZ.compressToEncodedURIComponent(JSON.stringify(view)));
    } catch { /* corrupt view file → fall back to the server default */ }
  }
  const url = `${BASE}/bigraph-loom/?id=${encodeURIComponent(id)}&${params.join('&')}`;
  const outPng = `${WS}/studies/${slug}/visualizations/${name}.png`;
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForSelector('.react-flow__node', { timeout: 40000 });
    // Extra settle: applying the workspace default view can switch layout mode
    // and re-run layout + fitView, on top of the initial layout + font load.
    await page.waitForTimeout(5000);
    // Grab the SVG string + PNG data-URL from loom's headless export hooks.
    const svg = await page.evaluate(async () => {
      const fn = window.__loomExportSvg;
      return fn ? await fn() : null;
    });
    if (!svg) throw new Error('__loomExportSvg returned null');
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, svg, 'utf-8');
    // PNG twin (same framing/fonts, 2×). Best-effort — a PNG failure must not
    // drop the SVG we already wrote.
    let pngKB = 0;
    try {
      const png = await page.evaluate(async () => {
        const fn = window.__loomExportPng;
        return fn ? await fn() : null;
      });
      if (png && png.startsWith('data:image/png')) {
        const buf = Buffer.from(png.slice(png.indexOf(',') + 1), 'base64');
        writeFileSync(outPng, buf);
        pngKB = Math.round(buf.length / 1024);
      }
    } catch { /* png best-effort */ }
    console.log('OK  ', slug, name, `(svg ${Math.round(svg.length / 1024)} KB, png ${pngKB} KB)`);
    ok++;
  } catch (e) {
    console.log('FAIL', slug, name, String(e).split('\n')[0].slice(0, 140));
  }
}
await browser.close();
console.log(`rendered ${ok}/${RUN_JOBS.length} loom figures (svg + png)`);
// Non-zero exit on ANY panel failure — a silent exit 0 let stale/missing panels
// slip into the stitched figure + the download.
if (ok < RUN_JOBS.length) process.exit(1);
