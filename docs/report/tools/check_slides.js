// Screenshot every slide of the HTML deck at 1920x1080 and report layout problems:
// body overflow, elements past the frame (right 1810 / bottom 1000 px) and clipped table or list text.
// usage (from docs/report/tools): node check_slides.js ../freshretail_inventory_rl.html ../.preview
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const [html, outDir] = process.argv.slice(2).map(p => path.resolve(p));
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.PW_EXE || undefined });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto('file://' + html, { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  const n = await page.evaluate(() => document.querySelectorAll('.slide').length);
  let problems = 0;
  for (let i = 0; i < n; i++) {
    await page.evaluate(k => window.deck.showSlide(k), i);
    await page.waitForTimeout(900);  // let the reveal animation finish
    const issues = await page.evaluate(k => {
      const slide = document.querySelectorAll('.slide')[k];
      const found = [];
      const body = slide.querySelector('.body');
      if (body && body.scrollHeight > body.clientHeight + 1) found.push(`body overflow ${body.scrollHeight - body.clientHeight}px`);
      slide.querySelectorAll('.frame *').forEach(el => {
        const r = el.getBoundingClientRect();
        if (r.width && (r.bottom > 1001 || r.right > 1811)) found.push(`${el.tagName} past frame (bottom ${r.bottom | 0}, right ${r.right | 0})`);
      });
      slide.querySelectorAll('td, th, li, p').forEach(el => {
        if (el.scrollWidth > el.clientWidth + 2) found.push('clipped: ' + el.textContent.slice(0, 30));
      });
      return [...new Set(found)].slice(0, 6);
    }, i);
    if (issues.length) { problems++; console.log(`slide ${i + 1}: ${issues.join(' | ')}`); }
    await page.screenshot({ path: path.join(outDir, `s${String(i + 1).padStart(2, '0')}.png`) });
  }
  await browser.close();
  console.log(`${n} slides, ${problems} with problems, screenshots in ${outDir}`);
  process.exitCode = problems ? 1 : 0;
})();
