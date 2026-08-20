(() => {
  const form = document.getElementById('config-form');
  const saveStatus = document.getElementById('save-status');
  const voiceSelect = document.getElementById('tts_voice');
  const previewBtn = document.getElementById('preview-btn');
  const previewAudio = document.getElementById('preview-audio');
  const llmSelect = document.getElementById('llm_model_path');
  const embeddingSelect = document.getElementById('embedding_model_path');
  const asrSelect = document.getElementById('asr_model_path');
  const backendSelect = document.getElementById('llm_backend');
  const openrouterFields = document.getElementById('openrouter-fields');
  const apiKeyInput = document.getElementById('openrouter_api_key');
  const keyStatus = document.getElementById('key-status');
  const clearKeyBtn = document.getElementById('clear-key-btn');
  const modelInput = document.getElementById('openrouter_model');
  const modelList = document.getElementById('openrouter-model-list');
  const modelInfo = document.getElementById('model-info');
  const reloadModelsBtn = document.getElementById('reload-models-btn');
  const testBtn = document.getElementById('test-openrouter-btn');
  const testStatus = document.getElementById('openrouter-test-status');
  const sttBackendSelect = document.getElementById('stt_backend');
  const sttFields = document.getElementById('stt-openrouter-fields');
  const sttModelInput = document.getElementById('openrouter_stt_model');
  const sttModelList = document.getElementById('openrouter-stt-model-list');
  const sttModelInfo = document.getElementById('stt-model-info');
  const reloadSttModelsBtn = document.getElementById('reload-stt-models-btn');
  const ttsBackendSelect = document.getElementById('tts_backend');
  const ttsFields = document.getElementById('tts-openrouter-fields');
  const ttsModelSelect = document.getElementById('openrouter_tts_model');
  const ttsVoiceSelect = document.getElementById('openrouter_tts_voice');
  const testVoiceBtn = document.getElementById('test-voice-btn');
  const ttsTestStatus = document.getElementById('tts-test-status');
  const ttsTestAudio = document.getElementById('tts-test-audio');
  const retrainBtn = document.getElementById('retrain-btn');
  const newWakePhraseInput = document.getElementById('new-wake-phrase');
  const retrainProgress = document.getElementById('retrain-progress');
  const retrainProgressBar = document.getElementById('retrain-progress-bar');
  const retrainProgressPct = document.getElementById('retrain-progress-pct');
  const retrainProgressMsg = document.getElementById('retrain-progress-msg');
  const wakewordSelect = document.getElementById('wakeword-select');
  const activateBtn = document.getElementById('activate-btn');
  const wakewordStatusMsg = document.getElementById('wakeword-status-msg');
  const dirtyStatus = document.getElementById('dirty-status');
  const llmLocalFields = document.getElementById('llm-local-fields');
  const sttLocalFields = document.getElementById('stt-local-fields');
  const ttsLocalFields = document.getElementById('tts-local-fields');
  const bargeInSelect = document.getElementById('barge_in_enabled');
  const mcuModeSelect = document.getElementById('mcu_mode');
  const mcuSerialFields = document.getElementById('mcu-serial-fields');
  const mcuEnabledFields = document.getElementById('mcu-enabled-fields');
  const mcuPortInput = document.getElementById('mcu_port');
  const mcuPortList = document.getElementById('mcu-port-list');
  const mcuPortInfo = document.getElementById('mcu-port-info');
  const reloadPortsBtn = document.getElementById('reload-ports-btn');
  const mcuMotionSelect = document.getElementById('mcu_motion_from_llm');
  const mcuTestBtn = document.getElementById('mcu-test-btn');
  const mcuTestStatus = document.getElementById('mcu-test-status');

  const fields = {
    system_prompt: document.getElementById('system_prompt'),
    default_language: document.getElementById('default_language'),
    idle_timeout_seconds: document.getElementById('idle_timeout_seconds'),
    wake_threshold: document.getElementById('wake_threshold'),
    rag_document_similarity_threshold: document.getElementById('rag_document_similarity_threshold'),
    rag_chunk_top_k: document.getElementById('rag_chunk_top_k'),
    conversation_memory_turns: document.getElementById('conversation_memory_turns'),
    conversation_resume_minutes: document.getElementById('conversation_resume_minutes'),
    speaker_volume: document.getElementById('speaker_volume'),
    extraction_prompt: document.getElementById('extraction_prompt'),
    vad_mode: document.getElementById('vad_mode'),
    ack_phrase: document.getElementById('ack_phrase'),
    vocabulary_hints: document.getElementById('vocabulary_hints'),
    wake_phrase: document.getElementById('wake_phrase'),
    robot_mode: document.getElementById('robot_mode'),
    llm_device: document.getElementById('llm_device'),
    stt_device: document.getElementById('stt_device'),
    tts_device: document.getElementById('tts_device'),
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
  bindRangeOutput('speaker_volume');

  function formatSize(bytes) {
    if (!bytes) return '';
    return ` — ${(bytes / (1024 * 1024)).toFixed(0)} MB`;
  }

  function fillModelSelect(select, options, selectedPath) {
    select.innerHTML = '';
    const def = document.createElement('option');
    def.value = '';
    def.textContent = '(default from config.toml)';
    select.appendChild(def);
    for (const o of options) {
      const opt = document.createElement('option');
      opt.value = o.path;
      opt.textContent = `${o.filename}${formatSize(o.size_bytes)}`;
      select.appendChild(opt);
    }
    select.value = selectedPath && options.some(o => o.path === selectedPath) ? selectedPath : '';
  }

  // ---- Page chrome: tabs, segmented backend switches, unsaved state ------

  /// True while `loadConfig` is populating fields, so programmatic writes
  /// don't register as user edits and light up "Unsaved changes".
  let loading = true;
  let dirty = false;

  function markDirty() {
    if (loading || dirty) return;
    dirty = true;
    dirtyStatus.textContent = 'Unsaved changes';
  }

  function markClean() {
    dirty = false;
    dirtyStatus.textContent = '';
  }

  form.addEventListener('input', markDirty);
  form.addEventListener('change', markDirty);
  // Leaving with unsaved edits is almost always a mistake on a page this long.
  window.addEventListener('beforeunload', (e) => {
    if (!dirty) return;
    e.preventDefault();
    e.returnValue = '';
  });

  function updateMcuVisibility() {
    const mode = mcuModeSelect.value;
    mcuSerialFields.hidden = mode !== 'serial';
    // "Let the assistant move" is meaningless with no controller at all.
    mcuEnabledFields.hidden = mode === 'off';
  }

  async function loadMcuPorts() {
    mcuPortInfo.textContent = 'Scanning…';
    try {
      const res = await fetch('/api/mcu/ports');
      if (!res.ok) throw new Error(res.statusText);
      const data = await res.json();
      const ports = data.ports || [];
      mcuPortList.innerHTML = ports.map((p) => `<option value="${p}">`).join('');
      mcuPortInfo.textContent = ports.length
        ? `${ports.length} port(s) detected: ${ports.join(', ')}`
        : 'No serial ports detected. Plug the controller in and rescan, or type the path.';
    } catch (e) {
      mcuPortInfo.textContent = `Could not scan ports: ${e.message}`;
    }
  }

  mcuModeSelect.addEventListener('change', () => {
    updateMcuVisibility();
    if (mcuModeSelect.value === 'serial') loadMcuPorts();
  });
  reloadPortsBtn.addEventListener('click', loadMcuPorts);

  mcuTestBtn.addEventListener('click', async () => {
    mcuTestBtn.disabled = true;
    mcuTestStatus.style.color = '';
    mcuTestStatus.textContent = 'Sending…';
    try {
      const res = await fetch('/api/mcu/test', { method: 'POST' });
      const data = await res.json();
      mcuTestStatus.textContent = data.message;
      mcuTestStatus.style.color = data.ok ? 'var(--success)' : 'var(--danger)';
    } catch (e) {
      mcuTestStatus.textContent = `Failed: ${e.message}`;
      mcuTestStatus.style.color = 'var(--danger)';
    } finally {
      mcuTestBtn.disabled = false;
    }
  });

  const tabButtons = Array.from(document.querySelectorAll('#config-tabs button'));
  const panels = Array.from(document.querySelectorAll('.tabpanel'));

  function showTab(name) {
    for (const b of tabButtons) b.setAttribute('aria-selected', String(b.dataset.tab === name));
    for (const p of panels) p.hidden = p.dataset.panel !== name;
    // Deep-linkable and survives a reload, so "check the speech settings"
    // doesn't mean hunting through tabs again.
    if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
  }

  for (const b of tabButtons) b.addEventListener('click', () => showTab(b.dataset.tab));
  showTab(panels.some((p) => p.dataset.panel === location.hash.slice(1))
    ? location.hash.slice(1)
    : 'assistant');

  /// Binds an offline/online segmented control to the hidden <select> that
  /// remains the single source of truth for load/save, so the rest of the
  /// page keeps reading `select.value` and knows nothing about the radios.
  function bindSegment(name, select, onChange) {
    const radios = Array.from(document.querySelectorAll(`input[name="${name}"]`));
    for (const r of radios) {
      r.addEventListener('change', () => {
        if (!r.checked) return;
        select.value = r.value;
        onChange();
        markDirty();
      });
    }
    return () => {
      // Reflect the select back onto the radios (used after loadConfig).
      for (const r of radios) r.checked = r.value === select.value;
    };
  }

  const syncLlmSegment = bindSegment('llm_backend_seg', backendSelect, () => {
    updateBackendVisibility();
    if (backendSelect.value === 'openrouter' && openrouterModels.length === 0) {
      loadOpenRouterModels();
    }
  });
  const syncSttSegment = bindSegment('stt_backend_seg', sttBackendSelect, () => {
    updateSttVisibility();
    if (sttBackendSelect.value === 'openrouter') refreshSttModels();
  });
  const syncTtsSegment = bindSegment('tts_backend_seg', ttsBackendSelect, () => {
    updateTtsVisibility();
    if (ttsBackendSelect.value === 'openrouter') loadTtsCatalogue();
  });

  // ---- OpenRouter -------------------------------------------------------

  /// Models fetched from OpenRouter, kept so the model field can show context
  /// window and price for whatever is currently typed/selected.
  let openrouterModels = [];
  /// Whether the server currently has a key stored. Drives the placeholder
  /// text, since the key itself is never sent to the browser.
  let apiKeySet = false;
  /// Set when the user presses Remove, applied on save.
  let clearApiKey = false;

  /// Each stage shows only the half that's in use, so "offline" doesn't leave
  /// a cloud key field on screen and vice versa. The local model select stays
  /// visible under online too — it's the documented fallback — but everything
  /// else is hidden.
  function showBackendHalf(online, onlineEl, localEl) {
    onlineEl.hidden = !online;
    if (localEl) localEl.hidden = online;
  }

  function updateBackendVisibility() {
    showBackendHalf(backendSelect.value === 'openrouter', openrouterFields, llmLocalFields);
  }

  function renderKeyStatus(hint) {
    if (clearApiKey) {
      keyStatus.textContent = 'Key will be removed when you save.';
      apiKeyInput.placeholder = 'sk-or-…';
      return;
    }
    if (apiKeySet) {
      keyStatus.textContent = `A key is saved${hint ? ` (${hint})` : ''}. Leave empty to keep it.`;
      apiKeyInput.placeholder = '•••••••• saved';
    } else {
      keyStatus.textContent = 'No key saved yet.';
      apiKeyInput.placeholder = 'sk-or-…';
    }
  }

  function price(m) {
    if (m.prompt_price_per_m === null || m.prompt_price_per_m === undefined) return '';
    return ` · $${m.prompt_price_per_m.toFixed(2)}/M in`;
  }

  function renderModelInfo() {
    const m = openrouterModels.find((x) => x.id === modelInput.value.trim());
    if (!m) {
      modelInfo.textContent = openrouterModels.length
        ? `${openrouterModels.length} models available.`
        : '';
      return;
    }
    const ctx = m.context_length ? ` · ${m.context_length.toLocaleString()} token context` : '';
    modelInfo.textContent = `${m.name}${ctx}${price(m)}`;
  }

  async function loadOpenRouterModels() {
    modelInfo.textContent = 'Loading models…';
    try {
      const res = await fetch('/api/openrouter/models');
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error || res.statusText);
      }
      const data = await res.json();
      openrouterModels = data.models || [];
      modelList.innerHTML = openrouterModels
        .map((m) => {
          const ctx = m.context_length ? ` (${(m.context_length / 1000).toFixed(0)}k)` : '';
          return `<option value="${m.id}">${m.name}${ctx}</option>`;
        })
        .join('');
      renderModelInfo();
    } catch (e) {
      openrouterModels = [];
      modelList.innerHTML = '';
      modelInfo.textContent = `Could not load the model list (${e.message}). Type a model id instead.`;
    }
  }

  /// Fills a datalist with the subset of the catalogue that can do a given
  /// job, so speech-to-text isn't offered 400 text-only models.
  function fillModalityList(listEl, infoEl, predicate, emptyHint) {
    const usable = openrouterModels.filter(predicate);
    listEl.innerHTML = usable
      .map((m) => `<option value="${m.id}">${m.name}</option>`)
      .join('');
    infoEl.textContent = usable.length
      ? `${usable.length} suitable models available.`
      : emptyHint;
    return usable;
  }

  const speechToText = (m) => (m.input_modalities || []).includes('audio');

  async function refreshSttModels() {
    if (openrouterModels.length === 0) await loadOpenRouterModels();
    fillModalityList(
      sttModelList,
      sttModelInfo,
      speechToText,
      'Could not load the list. Type a model id instead.',
    );
  }

  function updateSttVisibility() {
    showBackendHalf(sttBackendSelect.value === 'openrouter', sttFields, sttLocalFields);
  }

  sttBackendSelect.addEventListener('change', () => {
    updateSttVisibility();
    if (sttBackendSelect.value === 'openrouter') refreshSttModels();
  });
  reloadSttModelsBtn.addEventListener('click', async () => {
    openrouterModels = [];
    await refreshSttModels();
  });

  /// Cloud speech models/voices are their own catalogue — the chat model list
  /// is nearly useless for this (see /api/openrouter/tts-models).
  let ttsCatalogueLoaded = false;

  async function loadTtsCatalogue(selectedModel, selectedVoice) {
    if (ttsCatalogueLoaded && !selectedModel && !selectedVoice) return;
    try {
      const res = await fetch('/api/openrouter/tts-models');
      if (!res.ok) throw new Error(res.statusText);
      const data = await res.json();
      const wantModel = selectedModel ?? ttsModelSelect.value;
      const wantVoice = selectedVoice ?? ttsVoiceSelect.value;
      ttsModelSelect.innerHTML = (data.models || [])
        .map((m) => `<option value="${m.id}">${m.id}${m.suggested ? ' (suggested)' : ''}</option>`)
        .join('');
      ttsVoiceSelect.innerHTML = (data.voices || [])
        .map((v) => `<option value="${v}">${v}</option>`)
        .join('');
      if (wantModel) ttsModelSelect.value = wantModel;
      if (wantVoice) ttsVoiceSelect.value = wantVoice;
      ttsCatalogueLoaded = true;
    } catch (e) {
      ttsTestStatus.textContent = `Could not load speech models: ${e.message}`;
    }
  }

  function updateTtsVisibility() {
    showBackendHalf(ttsBackendSelect.value === 'openrouter', ttsFields, ttsLocalFields);
  }

  ttsBackendSelect.addEventListener('change', () => {
    updateTtsVisibility();
    if (ttsBackendSelect.value === 'openrouter') loadTtsCatalogue();
  });

  testVoiceBtn.addEventListener('click', async () => {
    testVoiceBtn.disabled = true;
    ttsTestStatus.style.color = '';
    ttsTestStatus.textContent = 'Synthesizing…';
    try {
      const res = await fetch('/api/openrouter/test-voice', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        // Send the current selection so it can be heard before saving.
        body: JSON.stringify({
          api_key: apiKeyInput.value,
          model: ttsModelSelect.value,
          voice: ttsVoiceSelect.value,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error || res.statusText);
      }
      const blob = await res.blob();
      ttsTestAudio.src = URL.createObjectURL(blob);
      await ttsTestAudio.play();
      ttsTestStatus.textContent = `Playing ${ttsModelSelect.value} / ${ttsVoiceSelect.value}.`;
      ttsTestStatus.style.color = 'var(--success)';
    } catch (e) {
      ttsTestStatus.textContent = e.message;
      ttsTestStatus.style.color = 'var(--danger)';
    } finally {
      testVoiceBtn.disabled = false;
    }
  });

  backendSelect.addEventListener('change', () => {
    updateBackendVisibility();
    // Only reach out to OpenRouter once the user actually asks for it, so an
    // offline robot never makes an outbound request just by opening /config.
    if (backendSelect.value === 'openrouter' && openrouterModels.length === 0) {
      loadOpenRouterModels();
    }
  });
  reloadModelsBtn.addEventListener('click', loadOpenRouterModels);
  modelInput.addEventListener('input', renderModelInfo);

  clearKeyBtn.addEventListener('click', () => {
    clearApiKey = true;
    apiKeyInput.value = '';
    renderKeyStatus('');
  });
  apiKeyInput.addEventListener('input', () => {
    // Typing a new key overrides a pending removal.
    if (apiKeyInput.value) clearApiKey = false;
    renderKeyStatus('');
  });

  testBtn.addEventListener('click', async () => {
    testBtn.disabled = true;
    testStatus.style.color = '';
    testStatus.textContent = 'Testing…';
    try {
      const res = await fetch('/api/openrouter/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        // Send the typed key/model so a setting can be verified *before*
        // saving it; the server falls back to the stored ones when empty.
        body: JSON.stringify({ api_key: apiKeyInput.value, model: modelInput.value }),
      });
      const data = await res.json();
      testStatus.textContent = data.message;
      testStatus.style.color = data.ok ? 'var(--success)' : 'var(--danger)';
    } catch (e) {
      testStatus.textContent = `Test failed: ${e.message}`;
      testStatus.style.color = 'var(--danger)';
    } finally {
      testBtn.disabled = false;
    }
  });

  /// What the server actually booted with, so saving can tell the difference
  /// between "saved" and "saved, but not live until you restart".
  const loadedModelPaths = {
    llm_model_path: '',
    embedding_model_path: '',
    asr_model_path: '',
  };

  async function loadModels(selectedLlm, selectedEmbedding, selectedAsr) {
    const res = await fetch('/api/models');
    if (!res.ok) return;
    const models = await res.json();
    fillModelSelect(llmSelect, models.llm, selectedLlm);
    fillModelSelect(embeddingSelect, models.embedding, selectedEmbedding);
    fillModelSelect(asrSelect, models.asr || [], selectedAsr);
  }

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
    loading = true;
    const res = await fetch('/api/config');
    if (!res.ok) { loading = false; return; }
    const cfg = await res.json();
    fields.system_prompt.value = cfg.system_prompt;
    fields.default_language.value = cfg.default_language;
    fields.idle_timeout_seconds.value = cfg.idle_timeout_seconds;
    fields.wake_threshold.value = cfg.wake_threshold;
    fields.rag_document_similarity_threshold.value = cfg.rag_document_similarity_threshold;
    fields.rag_chunk_top_k.value = cfg.rag_chunk_top_k;
    fields.conversation_memory_turns.value = cfg.conversation_memory_turns;
    backendSelect.value = cfg.llm_backend || 'local';
    modelInput.value = cfg.openrouter_model || '';
    apiKeySet = !!cfg.openrouter_api_key_set;
    clearApiKey = false;
    apiKeyInput.value = '';
    renderKeyStatus(cfg.openrouter_api_key_hint || '');
    updateBackendVisibility();
    sttBackendSelect.value = cfg.stt_backend || 'local';
    sttModelInput.value = cfg.openrouter_stt_model || '';
    updateSttVisibility();
    ttsBackendSelect.value = cfg.tts_backend || 'local';
    updateTtsVisibility();
    if (backendSelect.value === 'openrouter') loadOpenRouterModels();
    if (sttBackendSelect.value === 'openrouter') refreshSttModels();
    if (ttsBackendSelect.value === 'openrouter') {
      await loadTtsCatalogue(cfg.openrouter_tts_model || '', cfg.openrouter_tts_voice || 'alloy');
    }
    fields.conversation_resume_minutes.value = cfg.conversation_resume_minutes;
    fields.speaker_volume.value = cfg.speaker_volume;
    fields.extraction_prompt.value = cfg.extraction_prompt;
    fields.vad_mode.value = cfg.vad_mode;
    fields.ack_phrase.value = cfg.ack_phrase;
    fields.vocabulary_hints.value = cfg.vocabulary_hints;
    fields.wake_phrase.value = cfg.wake_phrase;
    fields.robot_mode.value = cfg.robot_mode || 'wake_word';
    mcuModeSelect.value = cfg.mcu_mode || 'off';
    mcuPortInput.value = cfg.mcu_port || '';
    document.getElementById('mcu_baud').value = cfg.mcu_baud || 115200;
    mcuMotionSelect.value = cfg.mcu_motion_from_llm ? 'true' : 'false';
    updateMcuVisibility();
    if (mcuModeSelect.value === 'serial') loadMcuPorts();
    bargeInSelect.value = cfg.barge_in_enabled ? 'true' : 'false';
    fields.llm_device.value = cfg.llm_device || 'gpu';
    fields.stt_device.value = cfg.stt_device || 'gpu';
    fields.tts_device.value = cfg.tts_device || 'gpu';
    document.getElementById('wake_threshold_out').textContent = Number(cfg.wake_threshold).toFixed(2);
    document.getElementById('rag_document_similarity_threshold_out').textContent =
      Number(cfg.rag_document_similarity_threshold).toFixed(2);
    document.getElementById('speaker_volume_out').textContent = Number(cfg.speaker_volume).toFixed(2);
    await loadVoices(cfg.tts_voice);
    loadedModelPaths.llm_model_path = cfg.llm_model_path || '';
    loadedModelPaths.embedding_model_path = cfg.embedding_model_path || '';
    loadedModelPaths.asr_model_path = cfg.asr_model_path || '';
    await loadModels(cfg.llm_model_path, cfg.embedding_model_path, cfg.asr_model_path);
    syncLlmSegment();
    syncSttSegment();
    syncTtsSegment();
    loading = false;
    markClean();
  }

  let retrainPollTimer = null;

  function renderRetrainStatus(status) {
    if (status.state === 'running' || status.state === 'idle' && retrainPollTimer) {
      retrainProgress.style.display = '';
    }
    if (status.state === 'running') {
      retrainBtn.disabled = true;
      retrainBtn.textContent = 'Retraining...';
      retrainProgressBar.value = status.pct || 0;
      retrainProgressPct.textContent = `${status.pct || 0}%`;
      retrainProgressMsg.textContent = `${status.stage || ''}: ${status.message || ''}`;
    } else if (status.state === 'succeeded') {
      stopRetrainPolling();
      retrainBtn.disabled = false;
      retrainBtn.textContent = 'Train new wake word';
      retrainProgressBar.value = 100;
      retrainProgressPct.textContent = '100%';
      retrainProgressMsg.textContent =
        `Done training "${status.phrase}". Added to the list above — select it and click ` +
        `Activate when you're ready to use it.`;
      newWakePhraseInput.value = '';
      loadWakewordModels();
    } else if (status.state === 'failed') {
      stopRetrainPolling();
      retrainBtn.disabled = false;
      retrainBtn.textContent = 'Train new wake word';
      retrainProgressMsg.textContent = `Failed: ${status.error || 'unknown error'}`;
    }
  }

  function stopRetrainPolling() {
    if (retrainPollTimer) {
      clearInterval(retrainPollTimer);
      retrainPollTimer = null;
    }
  }

  async function pollRetrainStatus() {
    const res = await fetch('/api/wakeword/retrain');
    if (!res.ok) return;
    renderRetrainStatus(await res.json());
  }

  function startRetrainPolling() {
    if (retrainPollTimer) return;
    retrainProgress.style.display = '';
    retrainPollTimer = setInterval(pollRetrainStatus, 2000);
    pollRetrainStatus();
  }

  retrainBtn.addEventListener('click', async () => {
    const phrase = newWakePhraseInput.value.trim();
    if (!phrase) {
      alert('Enter a phrase to train first.');
      return;
    }
    if (!confirm(
      `Train a new wake-word model for "${phrase}"? This synthesizes training audio and trains ` +
      `a small model on-device — takes a few minutes and uses significant CPU.`
    )) {
      return;
    }
    const res = await fetch('/api/wakeword/retrain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ phrase }),
    });
    if (res.status === 400) {
      const body = await res.json().catch(() => ({}));
      alert(`Could not start training: ${body.error || res.statusText}`);
      return;
    }
    // 202 (started) or 409 (already running) both mean there's now a job
    // to watch — either way, start polling.
    startRetrainPolling();
  });

  function renderWakewordModels(list) {
    wakewordSelect.innerHTML = '';
    for (const m of list.models) {
      const opt = document.createElement('option');
      opt.value = m.filename;
      const runningTag = m.filename === list.running_filename ? ' — running now' : '';
      opt.textContent = `${m.phrase} (${m.filename})${runningTag}`;
      wakewordSelect.appendChild(opt);
    }
    wakewordSelect.value = list.staged_filename;
    if (list.staged_filename !== list.running_filename) {
      const staged = list.models.find((m) => m.filename === list.staged_filename);
      wakewordStatusMsg.textContent =
        `"${staged ? staged.phrase : list.staged_filename}" is staged — restart robot-server to ` +
        `actually activate it. Currently running: ${list.running_filename}.`;
    } else {
      wakewordStatusMsg.textContent = `Currently running: ${list.running_filename}.`;
    }
  }

  async function loadWakewordModels() {
    const res = await fetch('/api/wakeword/models');
    if (!res.ok) return;
    renderWakewordModels(await res.json());
  }

  activateBtn.addEventListener('click', async () => {
    const filename = wakewordSelect.value;
    if (!filename) return;
    activateBtn.disabled = true;
    try {
      const res = await fetch('/api/wakeword/activate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        alert(`Could not activate: ${body.error || res.statusText}`);
        return;
      }
      renderWakewordModels(await res.json());
      // Activating syncs AppConfig.wake_phrase server-side — reflect that
      // in the fuzzy-backup field without clobbering any other unsaved edits.
      const cfgRes = await fetch('/api/config');
      if (cfgRes.ok) {
        fields.wake_phrase.value = (await cfgRes.json()).wake_phrase;
      }
    } finally {
      activateBtn.disabled = false;
    }
  });

  // Resume watching an in-flight job if one was already running when this
  // page loaded (e.g. started from another tab, or this tab was refreshed).
  (async () => {
    const res = await fetch('/api/wakeword/retrain');
    if (!res.ok) return;
    const status = await res.json();
    if (status.state === 'running') {
      startRetrainPolling();
    }
  })();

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
      default_language: fields.default_language.value,
      tts_voice: voiceSelect.value,
      idle_timeout_seconds: Number(fields.idle_timeout_seconds.value),
      wake_threshold: Number(fields.wake_threshold.value),
      rag_document_similarity_threshold: Number(fields.rag_document_similarity_threshold.value),
      rag_chunk_top_k: Number(fields.rag_chunk_top_k.value),
      conversation_memory_turns: Number(fields.conversation_memory_turns.value),
      llm_backend: backendSelect.value,
      openrouter_model: modelInput.value.trim(),
      stt_backend: sttBackendSelect.value,
      openrouter_stt_model: sttModelInput.value.trim(),
      tts_backend: ttsBackendSelect.value,
      openrouter_tts_model: ttsModelSelect.value || '',
      openrouter_tts_voice: ttsVoiceSelect.value || 'alloy',
      // Empty means "keep the stored key"; removal is a separate explicit flag
      // so a blank field can never silently wipe a working key.
      openrouter_api_key: apiKeyInput.value,
      clear_openrouter_api_key: clearApiKey,
      conversation_resume_minutes: Number(fields.conversation_resume_minutes.value),
      speaker_volume: Number(fields.speaker_volume.value),
      extraction_prompt: fields.extraction_prompt.value,
      vad_mode: fields.vad_mode.value,
      ack_phrase: fields.ack_phrase.value,
      vocabulary_hints: fields.vocabulary_hints.value,
      wake_phrase: fields.wake_phrase.value,
      robot_mode: fields.robot_mode.value,
      mcu_mode: mcuModeSelect.value,
      mcu_port: mcuPortInput.value.trim(),
      mcu_baud: Number(document.getElementById('mcu_baud').value) || 115200,
      mcu_motion_from_llm: mcuMotionSelect.value === 'true',
      // Sent as a real boolean; the <select> can only hold strings.
      barge_in_enabled: bargeInSelect.value === 'true',
      llm_device: fields.llm_device.value,
      stt_device: fields.stt_device.value,
      tts_device: fields.tts_device.value,
      llm_model_path: llmSelect.value,
      embedding_model_path: embeddingSelect.value,
      asr_model_path: asrSelect.value,
    };
    saveStatus.textContent = 'Saving...';
    const res = await fetch('/api/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      saveStatus.textContent = `Failed: ${res.statusText}`;
      setTimeout(() => { saveStatus.textContent = ''; }, 3000);
      return;
    }
    // Model paths aren't hot-reloadable, so saying just "Saved." would be
    // misleading — the models actually running are still the old ones.
    const modelChanged = ['llm_model_path', 'embedding_model_path', 'asr_model_path']
      .some((k) => body[k] !== loadedModelPaths[k]);
    if (modelChanged) {
      Object.assign(loadedModelPaths, {
        llm_model_path: body.llm_model_path,
        embedding_model_path: body.embedding_model_path,
        asr_model_path: body.asr_model_path,
      });
      markClean();
      saveStatus.textContent = 'Saved — restart robot-server to load the new model.';
      setTimeout(() => { saveStatus.textContent = ''; }, 10000);
    } else {
      markClean();
      saveStatus.textContent = 'Saved.';
      setTimeout(() => { saveStatus.textContent = ''; }, 3000);
    }
    // Re-read so the key status reflects what the server actually stored
    // (and so a removal clears the "a key is saved" line).
    if (apiKeyInput.value || clearApiKey) {
      apiKeyInput.value = '';
      clearApiKey = false;
      const fresh = await fetch('/api/config').then((r) => r.json()).catch(() => null);
      if (fresh) {
        apiKeySet = !!fresh.openrouter_api_key_set;
        renderKeyStatus(fresh.openrouter_api_key_hint || '');
      }
    }
  });

  loadConfig();
  loadWakewordModels();
})();
