// 可选界面验收。使用已安装的 Playwright；不属于运行时依赖。
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const fs = require('node:fs');
const path = require('node:path');
(async () => {
  const root = path.resolve(__dirname, '..');
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  const page = await browser.newPage({ viewport: {width: 1440, height: 1000}, deviceScaleFactor: 1 });
  for (let attempt=0;attempt<40;attempt++) {
    try { const response=await fetch('http://127.0.0.1:8765/api/health'); if(response.ok) break; } catch {}
    await new Promise(resolve=>setTimeout(resolve,500));
  }
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto('http://127.0.0.1:8765', {waitUntil: 'domcontentloaded'});
  await page.locator('#connection').filter({hasText: '已连接'}).waitFor();
  await page.locator('#answerMode').click();
  await page.screenshot({path: path.join(root, 'reports/ui-desktop.png'), fullPage: true});
  await page.locator('#question').fill('贵州茅台2024年的营业收入是多少？');
  await page.locator('#submit').click();
  await page.locator('#answer').filter({hasText:'170,899,152,276.34'}).waitFor({timeout:30000});
  if (await page.locator('#sources .source-item').count() < 1) throw Error('No source citations');
  await page.screenshot({path:path.join(root,'reports/ui-answer.png'),fullPage:true});
  await page.locator('#question').fill('华为2024年的营业收入是多少？');
  await page.locator('#submit').click();
  await page.locator('#answer').filter({hasText:'没有足够证据'}).waitFor({timeout:30000});
  await page.locator('#question').fill('比亚迪明天股价会涨吗？');
  await page.locator('#submit').click();
  await page.locator('#answer').filter({hasText:'不提供荐股'}).waitFor({timeout:30000});
  await page.setViewportSize({width:390,height:844});
  await page.locator('#newQuestion').evaluate(el => el.click());
  await page.screenshot({path:path.join(root,'reports/ui-mobile.png'),fullPage:true});
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
  if (overflow || errors.length) throw Error(JSON.stringify({overflow,errors}));
  fs.writeFileSync(path.join(root,'reports/ui-check.json'),JSON.stringify({desktop:true,factual_query:true,unknown_company_refusal:true,policy_refusal:true,mobile_no_horizontal_overflow:true,javascript_errors:errors},null,2));
  await browser.close();
  console.log('UI smoke checks passed');
})().catch(e => { console.error(e); process.exit(1); });
