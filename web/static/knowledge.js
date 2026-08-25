(() => {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const docList = document.getElementById('doc-list');
  const detailOverlay = document.getElementById('detail-overlay');
  const detailTitle = document.getElementById('detail-title');
  const detailRendered = document.getElementById('detail-rendered');
  const detailJson = document.getElementById('detail-json');
  const detailClose = document.getElementById('detail-close');
  const viewRenderedBtn = document.getElementById('view-rendered');
  const viewJsonBtn = document.getElementById('view-json');

  let pollTimer = null;

  function escapeHtml(s) {
    const div = document.createElement('div');
    div.textContent = s;
    return div.innerHTML;
  }

  async function fetchDocuments() {
    const res = await fetch('/api/documents');
    if (!res.ok) return;
    const docs = await res.json();
    render(docs);
    const anyProcessing = docs.some((d) => d.status === 'pending' || d.status === 'processing');
    if (anyProcessing && !pollTimer) {
      pollTimer = setInterval(fetchDocuments, 2000);
    } else if (!anyProcessing && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  const STATUS_BADGE = {
    pending: 'badge-warning',
    processing: 'badge-warning',
    ready: 'badge-success',
    failed: 'badge-danger',
  };

  function render(docs) {
    docList.innerHTML = '';
    if (docs.length === 0) {
      docList.innerHTML = `<tr><td colspan="6"><div id="empty-state">No documents yet — upload a PDF, TXT, or MD file to get started.</div></td></tr>`;
      return;
    }
    for (const doc of docs) {
      const tr = document.createElement('tr');

      const topics = (doc.topics || []).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join(' ');
      const summary = doc.summary
        ? `<details><summary class="muted">summary</summary><p>${escapeHtml(doc.summary)}</p></details>${topics}`
        : topics || '<span class="muted">—</span>';

      tr.innerHTML = `
        <td>${escapeHtml(doc.title)}</td>
        <td><span class="badge ${STATUS_BADGE[doc.status] || 'badge-neutral'}">${doc.status}</span></td>
        <td>${doc.chunk_count}</td>
        <td class="muted">${escapeHtml(doc.created_at.slice(0, 10))}</td>
        <td>${summary}</td>
        <td>
          <a class="btn-ghost view-btn" href="/api/documents/${doc.id}/file" target="_blank" rel="noopener">View</a>
          <button class="details-btn btn-ghost" data-id="${doc.id}" ${doc.status !== 'ready' ? 'disabled' : ''}>Details</button>
          <button class="del-btn btn-danger" data-id="${doc.id}">Delete</button>
        </td>
      `;
      docList.appendChild(tr);
    }
    for (const btn of docList.querySelectorAll('.del-btn')) {
      btn.addEventListener('click', async () => {
        if (!confirm('Delete this document and all its chunks?')) return;
        await fetch(`/api/documents/${btn.dataset.id}`, { method: 'DELETE' });
        fetchDocuments();
      });
    }
    for (const btn of docList.querySelectorAll('.details-btn')) {
      btn.addEventListener('click', () => openDetail(btn.dataset.id));
    }
  }

  async function openDetail(id) {
    const [res, extractedRes] = await Promise.all([
      fetch(`/api/documents/${id}`),
      fetch(`/api/documents/${id}/extracted`),
    ]);
    if (!res.ok) {
      alert('Failed to load document details.');
      return;
    }
    const doc = await res.json();

    detailTitle.textContent = doc.title;
    detailJson.textContent = extractedRes.ok
      ? JSON.stringify(await extractedRes.json(), null, 2)
      : JSON.stringify({ error: 'failed to load extracted metadata' }, null, 2);

    const topics = (doc.topics || []).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join(' ');
    const chunksHtml = (doc.chunks || [])
      .map((c) => {
        const chunkTopics = (c.topics || []).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join(' ');
        const entities = (c.entities || [])
          .map((e) => `<span class="tag tag-alt">${escapeHtml(e.text)} · ${escapeHtml(e.label)}</span>`)
          .join(' ');
        return `
          <div class="chunk-card">
            <h4>Chunk ${c.chunk_index}</h4>
            <p>${escapeHtml(c.summary || '(no summary extracted)')}</p>
            <p>${chunkTopics || '<em style="opacity:0.5">no topics</em>'}</p>
            <p>${entities || '<em style="opacity:0.5">no entities</em>'}</p>
            <details><summary>chunk text</summary><div class="chunk-text">${escapeHtml(c.text)}</div></details>
          </div>
        `;
      })
      .join('');

    detailRendered.innerHTML = `
      <p>${escapeHtml(doc.summary || '(no summary)')}</p>
      <p>${topics || '<em style="opacity:0.5">no topics</em>'}</p>
      <h3>Chunks (${(doc.chunks || []).length})</h3>
      ${chunksHtml}
    `;

    showRenderedView();
    detailOverlay.classList.add('open');
  }

  function showRenderedView() {
    detailRendered.style.display = '';
    detailJson.style.display = 'none';
    viewRenderedBtn.classList.add('active');
    viewJsonBtn.classList.remove('active');
  }

  function showJsonView() {
    detailRendered.style.display = 'none';
    detailJson.style.display = 'block';
    viewJsonBtn.classList.add('active');
    viewRenderedBtn.classList.remove('active');
  }

  viewRenderedBtn.addEventListener('click', showRenderedView);
  viewJsonBtn.addEventListener('click', showJsonView);
  detailClose.addEventListener('click', () => detailOverlay.classList.remove('open'));
  detailOverlay.addEventListener('click', (e) => {
    if (e.target === detailOverlay) detailOverlay.classList.remove('open');
  });

  /// Mirrors `routes::documents::MAX_UPLOAD_BYTES`. Checked here too so an
  /// oversized file is rejected instantly instead of after uploading tens of
  /// megabytes only to be refused.
  const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;

  async function uploadFile(file) {
    if (file.size > MAX_UPLOAD_BYTES) {
      alert(
        `"${file.name}" is ${(file.size / 1048576).toFixed(1)} MB, over the ` +
        `${MAX_UPLOAD_BYTES / 1048576} MB limit. Try splitting it into smaller documents.`
      );
      return;
    }
    const form = new FormData();
    form.append('file', file);
    const res = await fetch('/api/documents', { method: 'POST', body: form });
    if (!res.ok) {
      const body = await res.json().catch(() => ({ error: res.statusText }));
      alert(`Upload failed: ${body.error || res.statusText}`);
      return;
    }
    fetchDocuments();
  }

  dropzone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) uploadFile(fileInput.files[0]);
    fileInput.value = '';
  });
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) uploadFile(e.dataTransfer.files[0]);
  });

  fetchDocuments();
})();

// ---- Deep extraction ------------------------------------------------------
//
// Summaries/topics/entities come from the LLM. When `deep_extraction_enabled`
// is on, uploads skip that step (fast, and the document is searchable
// immediately) and it is done here instead — by a server that has re-exec'd
// with every other model unloaded, so a much larger LLM fits.
(() => {
  const bar = document.getElementById('extract-bar');
  const btn = document.getElementById('extract-btn');
  const msg = document.getElementById('extract-msg');
  const status = document.getElementById('extract-status');
  if (!bar || !btn) return;

  async function refresh() {
    try {
      const docs = await (await fetch('/api/documents', { cache: 'no-store' })).json();
      const list = Array.isArray(docs) ? docs : (docs.documents || []);
      const waiting = list.filter((d) => d.awaiting_extraction).length;
      bar.style.display = waiting ? 'flex' : 'none';
      msg.textContent = waiting
        ? `${waiting} document(s) are searchable but have no summaries yet.`
        : '';
    } catch (e) { /* leave the bar as-is */ }
  }

  btn.addEventListener('click', async () => {
    if (!confirm(
      'Run deep extraction?\n\nThe robot goes offline while a larger model writes the '
      + 'summaries, then comes back on its own. This can take several minutes.')) return;
    btn.disabled = true;
    status.textContent = 'Starting…';
    try {
      const res = await fetch('/api/documents/extract', { method: 'POST' });
      const data = await res.json();
      if (!data.started) { status.textContent = data.message; btn.disabled = false; return; }
      status.textContent = data.message;
      // Poll until the server comes back. Far longer than the config page's
      // restart wait: this is a batch job over every queued chunk, not a
      // reload, and giving up early would look like a failure that isn't one.
      const deadline = Date.now() + 45 * 60 * 1000;
      await new Promise((r) => setTimeout(r, 3000));
      while (Date.now() < deadline) {
        try {
          const h = await fetch(`/api/health?t=${Date.now()}`, { cache: 'no-store' });
          if (h.ok) { status.textContent = 'Finished — reloading.'; location.reload(); return; }
        } catch (e) { /* still down */ }
        const mins = Math.round((deadline - Date.now()) / 60000);
        status.textContent = `Extracting… robot is offline (up to ${mins} min left)`;
        await new Promise((r) => setTimeout(r, 4000));
      }
      status.textContent = 'Still running after 45 minutes — check the server log.';
    } catch (e) {
      status.textContent = `Failed: ${e.message}`;
      btn.disabled = false;
    }
  });

  refresh();
  setInterval(refresh, 10000);
})();
