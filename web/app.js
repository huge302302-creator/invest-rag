const $ = id => document.getElementById(id);
let corpus, sessionId = null, viewRevision = 0;
try { sessionId = localStorage.getItem('investrag:session'); } catch {}
function rememberSession(value) {
  sessionId = value || null;
  try { if (sessionId) localStorage.setItem('investrag:session', sessionId); else localStorage.removeItem('investrag:session'); } catch {}
}
async function loadSessions() {
  try {
    const r = await fetch('/api/sessions?limit=100'); if (!r.ok) return;
    const data = await r.json(); const select = $('sessionHistory');
    select.replaceChildren(new Option('新建会话', ''));
    for (const item of data.sessions) select.add(new Option(`${item.last_question.slice(0, 24)} · ${item.turns}轮`, item.session_id));
    if (sessionId && !Array.from(select.options).some(o => o.value === sessionId)) select.add(new Option('继续当前会话', sessionId));
    select.value = sessionId || '';
  } catch {}
}
function safeLink(raw, page) {
  try { const url = new URL(raw); if (!['https:', 'http:'].includes(url.protocol)) return '#'; if (page) url.hash = `page=${page}`; return url.href; } catch { return '#'; }
}
function textEl(tag, text, cls) { const el = document.createElement(tag); el.textContent = text; if (cls) el.className = cls; return el; }
function status(message, error = false) { $('status').textContent = message; $('status').className = error ? 'status error' : 'status'; }
function populate(id, values) { for (const v of values) { const o = document.createElement('option'); o.value = v; o.textContent = v; $(id).appendChild(o); } }
async function initialize() {
  await loadSessions();
  try {
    const r = await fetch('/api/corpus'); if (!r.ok) throw Error('知识库尚未就绪'); corpus = await r.json();
    populate('company', corpus.companies); populate('period', corpus.periods); populate('docType', corpus.doc_types);
    $('statDocs').textContent = corpus.documents.length; $('statCompanies').textContent = corpus.companies.length; $('statPeriods').textContent = corpus.periods.length; $('docCount').textContent = corpus.documents.length;
    $('connection').replaceChildren(textEl('i', ''), document.createTextNode('本地知识库已就绪'));
    $('modeLabel').textContent = corpus.llm_enabled ? 'LLM 证据压缩已启用' : '本地证据摘录 · 无需 API';
    fetch('/api/health').then(r => r.json()).then(h => { const rr = h.backend && h.backend.reranker; $('connection').title = rr && rr.enabled ? '精排已启用' : '精排未启用（未配置模型）'; }).catch(() => {});
    $('librarySummary').textContent = `${new Set(corpus.documents.map(d => d.source_url)).size} 份公开来源 · ${corpus.documents.length} 个文档 / 摘录`;
    for (const doc of corpus.documents) {
      const row = textEl('div', '', 'library-item'); const a = textEl('a', doc.title); a.href = safeLink(doc.source_url, doc.page); a.target = '_blank'; a.rel = 'noopener noreferrer';
      row.append(a, textEl('small', `${doc.period} · ${doc.page ? `PDF 第 ${doc.page} 页` : '公开原文'}`)); $('libraryItems').appendChild(row);
    }
  } catch (e) { $('connection').textContent = '知识库连接失败'; status(`无法连接服务：${e.message}。请确认已构建索引并启动项目。`, true); }
}
function renderSource(c) {
  const row = textEl('div', '', 'source-item');
  row.append(textEl('div', `[${c.citation}] ${c.company} · ${c.period} ${c.doc_type}`, 'source-top'), textEl('h3', c.title), textEl('p', (c.excerpt || '').replace(/^#+\s/gm, '')));
  const a = textEl('a', c.page ? `打开公开报告 · PDF 第 ${c.page} 页 ↗` : '打开公开来源 ↗'); a.href = safeLink(c.source_url, c.page); a.target = '_blank'; a.rel = 'noopener noreferrer'; row.appendChild(a);
  row.appendChild(textEl('div', `相关性 ${c.dense_score.toFixed(3)} · 词面覆盖 ${Math.round(c.coverage * 100)}%${c.rerank_score != null ? ` · 精排 ${c.rerank_score.toFixed(3)}` : ''}`, 'source-scores')); return row;
}
$('queryForm').addEventListener('submit', async e => {
  e.preventDefault(); const question = $('question').value.trim(); if (!question || $('submit').disabled) return;
  const revision = ++viewRevision;
  $('submit').disabled = true; $('submit').textContent = '正在核对证据…'; status('正在检索公开文档，并检查证据是否覆盖问题…'); $('library').hidden = true;
  try {
    const r = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question, company: $('company').value || null, period: $('period').value || null, doc_type: $('docType').value || null, strategy: $('strategy').value, session_id: sessionId})});
    const data = await r.json(); if (revision !== viewRevision) { void loadSessions(); return; }
    if (!r.ok) throw Error(typeof data.detail === 'string' ? data.detail : '请求参数无效');
    if (data.session_id) { rememberSession(data.session_id); void loadSessions(); }
    $('results').hidden = false; $('principles').hidden = true; $('answer').textContent = data.answer; $('trace').textContent = JSON.stringify(data.trace, null, 2);
    $('answerTag').textContent = data.status === 'answered' ? (data.mode === 'llm_extractive' ? 'LLM 引文已核验' : '原文证据摘录') : '证据不足 / 范围限制';
    $('traceSummary').textContent = `${data.trace.latency_ms} ms · ${data.strategy} · ${data.citations.length} 条来源 · trace ${data.trace_id}`; $('sourceCount').textContent = data.citations.length;
    $('sources').replaceChildren(...data.citations.map(renderSource)); if (!data.citations.length) $('sources').appendChild(textEl('p', '未提供满足条件的来源。可调整报告期或补充语料。', 'library-note'));
    status(data.reason); $('results').scrollIntoView({behavior: 'smooth', block: 'start'});
  } catch (err) { if (revision === viewRevision) status(`本次检索未完成：${err.message}`, true); }
  finally { $('submit').disabled = false; $('submit').replaceChildren(document.createTextNode('检索并回答 '), textEl('span', '↗')); }
});
document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click', () => { $('question').value = button.dataset.question; $('company').value = ''; $('period').value = ''; $('queryForm').requestSubmit(); }));
['company', 'period', 'docType'].forEach(id => $(id).addEventListener('change', () => { const labels = [$('company').value, $('period').value && `${$('period').value} 年`, $('docType').value].filter(Boolean); $('scopeLabel').textContent = labels.join(' · ') || '全库检索 · 可在左侧限定公司和报告期'; }));
$('showLibrary').addEventListener('click', () => { $('library').hidden = !$('library').hidden; if (!$('library').hidden) $('library').scrollIntoView({behavior: 'smooth'}); });
$('newQuestion').addEventListener('click', () => { ++viewRevision; rememberSession(null); loadSessions(); $('question').value = ''; $('results').hidden = true; $('library').hidden = true; $('principles').hidden = false; status('已新建会话，历史会话仍保留。'); $('question').focus(); window.scrollTo({top: 0, behavior: 'smooth'}); });
$('sessionHistory').addEventListener('change', async e => {
  const revision = ++viewRevision;
  rememberSession(e.target.value); $('results').hidden = true; $('question').value = '';
  if (!sessionId) { status('已新建会话，历史会话仍保留。'); return; }
  try {
    const r = await fetch(`/api/session/${sessionId}/memory`); if (!r.ok) throw Error('会话无法读取，请稍后重试');
    const data = await r.json(); if (revision === viewRevision) status(`已恢复 ${data.stats.turns} 轮历史，可继续追问。`);
  } catch (err) { if (revision === viewRevision) status(err.message, true); }
});
$('question').addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !$('submit').disabled) $('queryForm').requestSubmit(); });
initialize();
