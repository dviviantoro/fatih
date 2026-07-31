(() => {
  const form = document.getElementById('config-form');
  const saveStatus = document.getElementById('save-status');
  const voiceSelect = document.getElementById('tts_voice');
  const previewBtn = document.getElementById('preview-btn');
  const previewAudio = document.getElementById('preview-audio');

  const fields = {
    system_prompt: document.getElementById('system_prompt'),
    idle_timeout_seconds: document.getElementById('idle_timeout_seconds'),
    wake_threshold: document.getElementById('wake_threshold'),
    rag_document_similarity_threshold: document.getElementById('rag_document_similarity_threshold'),
    rag_chunk_top_k: document.getElementById('rag_chunk_top_k'),
  };

  function bindRangeOutput(id) {
    const input = document.getElementById(id);
    const out = document.getElementById(`${id}_out`);
    const update = () => { out.textContent = Number(input.value).toFixed(2); };
    input.addEventListener('input', update);
    update();
  }
  bindRangeOutput('wake_threshold');
  bindRangeOutput('rag_document_similarity_threshold');

  async function loadVoices(selected) {
    const res = await fetch('/api/voices');
    if (!res.ok) return;
    const voices = await res.json();
    voiceSelect.innerHTML = '';
    for (const v of voices) {
      const opt = document.createElement('option');
      opt.value = v.id;
      opt.textContent = `${v.display_name} (${v.language})`;
      if (v.id === selected) opt.selected = true;
      voiceSelect.appendChild(opt);
    }
  }

  async function loadConfig() {
    const res = await fetch('/api/config');
    if (!res.ok) return;
    const cfg = await res.json();
    fields.system_prompt.value = cfg.system_prompt;
    fields.idle_timeout_seconds.value = cfg.idle_timeout_seconds;
    fields.wake_threshold.value = cfg.wake_threshold;
    fields.rag_document_similarity_threshold.value = cfg.rag_document_similarity_threshold;
    fields.rag_chunk_top_k.value = cfg.rag_chunk_top_k;
    document.getElementById('wake_threshold_out').textContent = Number(cfg.wake_threshold).toFixed(2);
    document.getElementById('rag_document_similarity_threshold_out').textContent =
      Number(cfg.rag_document_similarity_threshold).toFixed(2);
    await loadVoices(cfg.tts_voice);
  }

  previewBtn.addEventListener('click', async () => {
    const voiceId = voiceSelect.value;
    if (!voiceId) return;
    previewBtn.disabled = true;
    previewBtn.textContent = 'Synthesizing...';
    try {
      const res = await fetch(`/api/voices/${voiceId}/preview`, { method: 'POST' });
      if (!res.ok) throw new Error(res.statusText);
      const blob = await res.blob();
      previewAudio.src = URL.createObjectURL(blob);
      await previewAudio.play();
    } catch (e) {
      alert(`Preview failed: ${e.message}`);
    } finally {
      previewBtn.disabled = false;
      previewBtn.textContent = '▶ Preview';
    }
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const body = {
      system_prompt: fields.system_prompt.value,
      tts_voice: voiceSelect.value,
      idle_timeout_seconds: Number(fields.idle_timeout_seconds.value),
      wake_threshold: Number(fields.wake_threshold.value),
      rag_document_similarity_threshold: Number(fields.rag_document_similarity_threshold.value),
      rag_chunk_top_k: Number(fields.rag_chunk_top_k.value),
    };
    saveStatus.textContent = 'Saving...';
    const res = await fetch('/api/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    saveStatus.textContent = res.ok ? 'Saved.' : `Failed: ${res.statusText}`;
    setTimeout(() => { saveStatus.textContent = ''; }, 3000);
  });

  loadConfig();
})();
