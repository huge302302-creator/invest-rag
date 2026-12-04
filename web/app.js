const $ = id => document.getElementById(id);
let corpus, sessionId = null, viewRevision = 0, mode = 'search', lastSearch = null;
let overviewController = null;
try { sessionId = localStorage.getItem('investrag:session'); } catch {}
function rememberSession(value) {
  sessionId = value || null;
  try { if (sessionId) localStorage.setItem('investrag:session', sessionId); else localStorage.removeItem('investrag:session'); } catch {}
}
function textEl(tag, text, cls) { const el = document.createElement(tag); el.textContent = text; if (cls) el.className = cls; return el; }
function status(message, error = false) { $('status').textContent = message; $('status').className = error ? 'status error' : 'status'; }
function safeLink(raw, page) {
  try { const url = new URL(raw); if (!['https:', 'http:'].includes(url.protocol)) return '#'; if (page) url.hash = 'page=' + page; return url.href; } catch { return '#'; }
}
function sourceLink(c) {
  const a = textEl('a', c.page ? '查看原文 · 第 ' + c.page + ' 页' : '查看公开原文');
  a.href = safeLink(c.source_url, c.page); a.target = '_blank'; a.rel = 'noopener noreferrer'; return a;
}
function resetResults() { overviewController?.abort(); ['results', 'searchResults', 'library', 'searchOverview'].forEach(id => { $(id).hidden = true; }); $('principles').hidden = false; }
function renderNarrative(target, text) {
  target.replaceChildren(...text.split(/\n\s*\n/).filter(Boolean).map(paragraph => textEl('p', paragraph)));
}
function selectMode(value) {
  mode = value; ++viewRevision; resetResults(); status(''); refreshFilters();
  ['search', 'answer'].forEach(name => { $(name + 'Mode').classList.toggle('selected', name === mode); $(name + 'Mode').setAttribute('aria-pressed', String(name === mode)); });
  $('submit').textContent = mode === 'search' ? '搜索财报' : '检索并回答';
  document.querySelectorAll('[data-question]').forEach(button => {
    if (!button.dataset.searchQuestion) button.dataset.searchQuestion = button.dataset.question;
    button.dataset.question = mode === 'search' ? button.dataset.searchQuestion : button.dataset.searchQuestion.replace('2025', '2024');
  });
  $('question').placeholder = mode === 'search' ? '搜索公司、财务指标，或一个你关心的问题…' : '例如：贵州茅台 2024 年的营业收入是多少？';
}
$('searchMode').addEventListener('click', () => selectMode('search'));
$('answerMode').addEventListener('click', () => selectMode('answer'));
async function loadSessions() {
  try {
    const r = await fetch('/api/sessions?limit=100'); if (!r.ok) return;
    const data = await r.json(), select = $('sessionHistory');
    select.replaceChildren(new Option('新建会话', ''));
    for (const item of data.sessions) select.add(new Option(item.last_question.slice(0, 24) + ' · ' + item.turns + '轮', item.session_id));
    if (sessionId && !Array.from(select.options).some(o => o.value === sessionId)) select.add(new Option('继续当前会话', sessionId));
    select.value = sessionId || '';
  } catch {}
}
function renderLibrary() {
  const query = $('librarySearch').value.trim().toLowerCase();
  const docs = (corpus?.documents || []).filter(d => (d.title + d.company + d.period).toLowerCase().includes(query));
  $('libraryItems').replaceChildren();
  for (const doc of docs) {
    const row = textEl('div', '', 'library-item'), a = textEl('a', doc.title);
    a.href = safeLink(doc.source_url, 1); a.target = '_blank'; a.rel = 'noopener noreferrer';
    row.append(a, textEl('small', doc.company + ' · ' + doc.period + (doc.pages ? ' · ' + doc.pages + ' 页' : ' · 原文摘录')));
    $('libraryItems').appendChild(row);
  }
}
function refreshFilters() {
  if (!corpus) return;
  const companies = mode === 'answer' ? corpus.answer_companies || corpus.companies : corpus.companies;
  const periods = mode === 'answer' ? corpus.answer_periods || corpus.periods : corpus.periods;
  for (const [id, values] of [['company', companies], ['period', periods], ['docType', corpus.doc_types]]) {
    const selected = $(id).value, initial = $(id).options[0].text;
    $(id).replaceChildren(new Option(initial, ''));
    for (const value of values) $(id).add(new Option(value, value));
    if (values.includes(selected)) $(id).value = selected;
  }
  updateScope();
}
async function initialize() {
  void loadSessions();
  try {
    const r = await fetch('/api/corpus'); if (!r.ok) throw Error('知识库尚未就绪'); corpus = await r.json();
    if (!corpus.archive_reports && corpus.chunks && mode === 'search') selectMode('answer');
    else refreshFilters();
    const docs = new Map();
    for (const doc of corpus.documents) { if (!docs.has(doc.source_url) || doc.pages) docs.set(doc.source_url, doc); }
    corpus.documents = [...docs.values()];
    $('statDocs').textContent = corpus.documents.length.toLocaleString();
    $('statCompanies').textContent = corpus.companies.length.toLocaleString();
    $('statPeriods').textContent = corpus.periods.length;
    $('statPages').textContent = (corpus.archive_pages || 0).toLocaleString();
    $('docCount').textContent = corpus.documents.length;
    $('connection').replaceChildren(textEl('i', ''), document.createTextNode('公开资料库已连接'));
    $('modeLabel').textContent = corpus.llm_enabled ? '证据问答已启用' : '本地证据摘录';
    $('librarySummary').textContent = corpus.documents.length + ' 份公开文档 · ' + (corpus.archive_pages || 0).toLocaleString() + ' 页全文索引';
    renderLibrary();
  } catch (e) { $('connection').textContent = '资料库连接失败'; status('无法连接服务，' + e.message, true); }
}
function renderSource(c) {
  const row = textEl('div', '', 'source-item');
  const evidence = textEl('details', '', 'evidence');
  evidence.append(textEl('summary', '展开原文摘录'), textEl('p', (c.excerpt || '').replace(/^#+\s/gm, '')));
  row.append(textEl('div', '[' + c.citation + '] ' + c.company + ' · ' + c.period, 'source-top'), textEl('h3', c.title), evidence, sourceLink(c));
  return row;
}
function renderSearch(data, append) {
  const items = data.results.map((c, index) => {
    const row = textEl('article', '', 'search-card'), meta = textEl('div', '', 'search-meta');
    meta.append(textEl('span', '[' + ((append ? lastSearch.offset - data.results.length : 0) + index + 1) + '] ' + c.company, 'company-pill'), textEl('span', c.period + ' 年报'), textEl('span', 'PDF 第 ' + c.page + ' 页'));
    const evidence = textEl('details', '', 'evidence');
    evidence.append(textEl('summary', '查看匹配的原文'), textEl('p', c.excerpt));
    row.append(meta, textEl('h3', c.title), evidence, sourceLink(c));
    return row;
  });
  if (append) $('searchItems').append(...items); else $('searchItems').replaceChildren(...items);
  if (!append && !data.results.length) {
    const empty = textEl('div', '', 'empty-state');
    empty.append(textEl('strong', '暂时没有找到匹配的报告页'), textEl('p', '试试具体的公司名、报告年度或财务指标，也可以调整检索范围。'));
    $('searchItems').append(empty);
  }
  $('searchSummary').textContent = data.total.toLocaleString() + ' 页匹配 · ' + data.latency_ms + ' ms';
  $('searchResults').hidden = false; $('principles').hidden = true;
  $('moreResults').hidden = !lastSearch || lastSearch.offset >= data.total;
}
async function requestSearch(payload, append, revision) {
  const r = await fetch('/api/search', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
  const data = await r.json(); if (revision !== viewRevision) return;
  if (!r.ok) throw Error(typeof data.detail === 'string' ? data.detail : '查询参数无效');
  if (!data.available) throw Error('全文索引尚未建立，请先完成财报采集');
  lastSearch = {...payload, offset: payload.offset + data.results.length};
  renderSearch(data, append); status('');
  if (!append && data.results.length) void requestOverview(payload, revision);
}
async function requestOverview(payload, revision) {
  overviewController?.abort();
  const controller = new AbortController(); overviewController = controller;
  $('searchOverview').hidden = false; $('overviewTag').textContent = '正在整理';
  renderNarrative($('overviewText'), '正在阅读匹配页面，整理与你的问题有关的要点…');
  try {
    const r = await fetch('/api/search/summary', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload), signal: controller.signal});
    const data = await r.json(); if (revision !== viewRevision) return;
    if (!r.ok) throw Error('AI 整理暂不可用');
    $('overviewTag').textContent = data.status === 'ready' ? '附原文引用' : '原文已保留';
    renderNarrative($('overviewText'), data.text || data.notice || 'AI 整理暂不可用，可查看下方原文。');
  } catch (err) {
    if (controller.signal.aborted || revision !== viewRevision) return;
    $('overviewTag').textContent = '原文已保留';
    renderNarrative($('overviewText'), 'AI 整理暂未完成，可继续查看下方搜索结果。');
  }
}
$('queryForm').addEventListener('submit', async e => {
  e.preventDefault(); const question = $('question').value.trim(); if (!question || $('submit').disabled) return;
  const revision = ++viewRevision;
  $('submit').disabled = true; $('submit').textContent = mode === 'search' ? '搜索中…' : '核对证据中…';
  resetResults(); status(mode === 'search' ? '正在查找报告原文…' : '正在检索并核对证据…');
  try {
    if (mode === 'search') {
      await requestSearch({question, company: $('company').value || null, period: $('period').value || null, offset: 0, limit: 20}, false, revision);
    } else {
      const r = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question, company: $('company').value || null, period: $('period').value || null, doc_type: $('docType').value || null, strategy: $('strategy').value, session_id: sessionId})});
      const data = await r.json(); if (revision !== viewRevision) { void loadSessions(); return; }
      if (!r.ok) throw Error(typeof data.detail === 'string' ? data.detail : '请求参数无效');
      if (data.session_id) { rememberSession(data.session_id); void loadSessions(); }
      $('results').hidden = false; $('principles').hidden = true; renderNarrative($('answer'), data.answer); $('trace').textContent = JSON.stringify(data.trace, null, 2);
      $('answerTag').textContent = data.status === 'answered' ? (data.mode === 'llm_narrative' ? 'AI 整理 · 附原文引用' : '原文证据已核验') : '证据不足 / 范围限制';
      $('traceSummary').textContent = data.trace.latency_ms + ' ms · ' + data.citations.length + ' 条来源';
      $('sourceCount').textContent = data.citations.length; $('sources').replaceChildren(...data.citations.map(renderSource));
      status(data.trace.presentation?.notice || data.reason);
    }
  } catch (err) { if (revision === viewRevision) status('本次查询未完成，' + err.message, true); }
  finally { $('submit').disabled = false; $('submit').textContent = mode === 'search' ? '搜索财报' : '检索并回答'; }
});
$('moreResults').addEventListener('click', async () => {
  if (!lastSearch) return;
  const revision = viewRevision; $('moreResults').disabled = true;
  try { await requestSearch({...lastSearch}, true, revision); }
  catch (err) { if (revision === viewRevision) status(err.message, true); }
  finally { $('moreResults').disabled = false; }
});
document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click', () => {
  $('question').value = button.dataset.question; $('company').value = ''; $('period').value = ''; $('docType').value = '';
  updateScope(); $('queryForm').requestSubmit();
}));
function updateScope() { $('scopeLabel').textContent = [$('company').value, $('period').value && $('period').value + ' 年', $('docType').value].filter(Boolean).join(' · ') || (mode === 'search' ? '全部公开财报' : '已核验问答语料'); }
['company', 'period', 'docType'].forEach(id => $(id).addEventListener('change', updateScope));
$('showLibrary').addEventListener('click', () => { ++viewRevision; const open = $('library').hidden; resetResults(); $('library').hidden = !open; if (open) { $('principles').hidden = true; $('library').scrollIntoView({behavior: 'smooth'}); } });
$('librarySearch').addEventListener('input', renderLibrary);
$('newQuestion').addEventListener('click', () => {
  ++viewRevision; rememberSession(null); void loadSessions(); $('question').value = ''; resetResults(); status(''); $('question').focus(); window.scrollTo({top: 0, behavior: 'smooth'});
});
$('sessionHistory').addEventListener('change', async e => {
  const chosen = e.target.value; selectMode('answer'); rememberSession(chosen); $('question').value = '';
  const revision = viewRevision;
  if (!sessionId) return;
  try {
    const r = await fetch('/api/session/' + sessionId + '/memory'); if (!r.ok) throw Error('会话暂时无法读取');
    const data = await r.json(); if (revision === viewRevision) status('已恢复 ' + data.stats.turns + ' 轮历史，可以继续追问。');
  } catch (err) { if (revision === viewRevision) status(err.message, true); }
});
$('question').addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !$('submit').disabled) $('queryForm').requestSubmit(); });
initialize();
