// Export the HTML deck to a 1920x1080 PDF, one slide per page (uses the deck's print CSS).
// usage (from docs/report/tools): node html_to_pdf.js ../freshretail_inventory_rl.html ../freshretail-inventory-rl_발표자료.pdf
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const [html, out] = process.argv.slice(2).map(p => path.resolve(p));
  const browser = await chromium.launch({ executablePath: process.env.PW_EXE || undefined });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto('file://' + html, { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  await page.emulateMedia({ media: 'print' });
  await page.pdf({ path: out, width: '1920px', height: '1080px', printBackground: true });
  await browser.close();
  console.log(out);
})();
