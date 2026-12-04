// 可选界面回归：隔离浏览器并模拟接口，不调用付费模型。
const assert = require('node:assert/strict');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base = process.env.RAG_UI_URL || 'http://127.0.0.1:8765';
const row = {company:'甲公司', period:'2024', page:2, title:'甲公司2024年年度报告', excerpt:'营业收入100亿元。', source_url:'https://example.org/report.pdf'};
(async () => {
  const browser = await chromium.launch({channel:'msedge', headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    let summaries = 0, pending;
    await page.route('**/api/search', route => {
      const query = route.request().postDataJSON();
      return route.fulfill({json:{available:true,total:4,latency_ms:2,results:Array.from({length:query.offset ? 1:3}, () => row)}});
    });
    await page.route('**/api/search/summary', async route => {
      summaries++;
      const question = route.request().postDataJSON().question;
      if (question === '失败演示') return route.abort('failed');
      if (question === '等待整理') await new Promise(resolve => { pending = resolve; });
      return route.fulfill({json:{status:'ready',text:question === '新问题' ? '新问题的要点 [1]' : '甲公司2024年营业收入为100亿元。 [1]'}}).catch(() => {});
    });
    await page.route('**/api/ask', route => route.fulfill({json:{status:'answered',mode:'llm_narrative',answer:'甲公司2024年营业收入为100亿元。 [2]\n\n可核对原文。',reason:'通过证据检查',trace:{latency_ms:100},citations:[{...row,citation:2}]}}));
    await page.goto(base, {waitUntil:'domcontentloaded'});
    await page.locator('#question').fill('等待整理');
    await page.locator('#submit').click();
    await page.locator('#overviewTag').filter({hasText:'正在整理'}).waitFor();
    assert.equal(await page.locator('#searchItems .search-card').count(), 3);
    assert.equal(await page.locator('#searchItems details[open]').count(), 0);
    pending();
    await page.locator('#overviewTag').filter({hasText:'附原文引用'}).waitFor();
    await page.locator('#moreResults').click();
    await page.locator('#searchItems .search-card').nth(3).waitFor();
    assert.equal(summaries, 1);
    assert.match(await page.locator('#searchItems .search-card').nth(3).innerText(), /\[4\]/);
    await page.locator('#question').fill('失败演示');
    await page.locator('#submit').click();
    await page.locator('#overviewTag').filter({hasText:'原文已保留'}).waitFor();
    assert.equal(await page.locator('#searchItems .search-card').count(), 3);
    await page.locator('#question').fill('等待整理');
    await page.locator('#submit').click();
    await page.locator('#overviewTag').filter({hasText:'正在整理'}).waitFor();
    await page.locator('#question').fill('新问题');
    await page.locator('#submit').click();
    await page.locator('#overviewText').filter({hasText:'新问题的要点'}).waitFor();
    pending();
    await page.locator('#answerMode').click();
    await page.locator('#question').fill('甲公司2024年营业收入');
    await page.locator('#submit').click();
    await page.locator('#answerTag').filter({hasText:'AI 整理'}).waitFor();
    assert.equal(await page.locator('#answer p').count(), 2);
    assert.equal(await page.locator('#sources details[open]').count(), 0);
    await page.locator('#sources summary').click();
    assert.equal(await page.locator('#sources details[open]').count(), 1);
    await page.setViewportSize({width:390,height:844});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({passed:true,checks:['results before summary','pagination without regeneration','failure preserves sources','stale response isolation','answer paragraphs and expandable evidence','mobile width','no JS errors']}));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
