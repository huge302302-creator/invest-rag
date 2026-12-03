// 运行方式与 ui_smoke.cjs 相同。延迟 API 响应以稳定重现切换会话的竞态。
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

(async () => {
  const browser = await chromium.launch({channel: 'msedge', headless: true});
  try {
    const page = await browser.newPage();
    const web = path.join(__dirname, '..', 'web');
    const corpus = {companies: [], periods: [], doc_types: [], documents: [], chunks: 0};
    const response = {
      question: '测试', status: 'answered', mode: 'extractive', answer: '已返回', reason: '完成',
      session_id: 'previous', trace: {latency_ms: 1},
      citations: [{citation: 1, company: '甲公司', title: '公开报告', coverage: 1, dense_score: 1}]
    };
    let pending;
    await page.route('http://invest.test/**', route => {
      const url = new URL(route.request().url());
      if (url.pathname === '/api/ask') { pending = route; return; }
      if (url.pathname === '/api/sessions') return route.fulfill({json: {sessions: [
        {session_id: 'other', last_question: '历史记录', turns: 1}
      ]}});
      if (url.pathname === '/api/corpus') return route.fulfill({json: corpus});
      if (url.pathname.endsWith('/memory')) return route.fulfill({json: {stats: {turns: 1}}});
      if (url.pathname === '/api/health') return route.fulfill({json: {backend: {}}});
      return route.fulfill({path: path.join(web, path.basename(url.pathname) || 'index.html')});
    });
    await page.goto('http://invest.test/');
    await page.locator('#answerMode').click();
    const submit = async () => {
      await page.locator('#question').fill('测试');
      await Promise.all([page.waitForRequest('**/api/ask'), page.locator('#submit').click()]);
    };
    for (const target of ['new', 'other']) {
      await submit();
      if (target === 'new') await page.locator('#newQuestion').click();
      else await page.locator('#sessionHistory').selectOption(target);
      await pending.fulfill({json: response});
      await page.waitForFunction(() => !document.querySelector('#submit').disabled);
      assert.equal(await page.evaluate(() => localStorage.getItem('investrag:session')), target === 'new' ? null : target);
      assert.equal(await page.locator('#results').isVisible(), false);
    }
    await submit();
    await pending.fulfill({json: response});
    await page.locator('#sources .source-item').waitFor();
    assert.doesNotMatch(await page.locator('#sources').innerText(), /source-item/);
    console.log('Passed new-session, restored-session and source-card checks');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
