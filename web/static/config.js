(() => {
  const form = document.getElementById('config-form');
  const saveStatus = document.getElementById('save-status');
  const voiceSelect = document.getElementById('tts_voice');
  const previewBtn = document.getElementById('preview-btn');
  const previewAudio = document.getElementById('preview-audio');
  const llmSelect = document.getElementById('llm_model_path');
  const embeddingSelect = document.getElementById('embedding_model_path');
  const asrSelect = document.getElementById('asr_model_path');
  const extractionSelect = document.getElementById('extraction_llm_model_path');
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
  const groqFields = document.getElementById('groq-fields');
  const groqKeyInput = document.getElementById('groq_api_key');
  const groqKeyStatus = document.getElementById('groq-key-status');
  const clearGroqKeyBtn = document.getElementById('clear-groq-key-btn');
  const groqModelInput = document.getElementById('groq_model');
  const groqModelList = document.getElementById('groq-model-list');
  const groqModelInfo = document.getElementById('groq-model-info');
  const reloadGroqModelsBtn = document.getElementById('reload-groq-models-btn');
  const testGroqBtn = document.getElementById('test-groq-btn');
  const groqTestStatus = document.getElementById('groq-test-status');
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
  const bargeInSelect = document.getElementById('barge_in_enabled');
  const backchannelSelect = document.getElementById('backchannel_enabled');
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
    mic_gain: document.getElementById('mic_gain'),
    extraction_prompt: document.getElementById('extraction_prompt'),
    vad_mode: document.getElementById('vad_mode'),
    vad_trailing_silence_ms: document.getElementById('vad_trailing_silence_ms'),
    vad_min_speech_ms: document.getElementById('vad_min_speech_ms'),
    ack_phrase: document.getElementById('ack_phrase'),
    backchannel_phrase: document.getElementById('backchannel_phrase'),
    backchannel_phrases: document.getElementById('backchannel_phrases'),
    vocabulary_hints: document.getElementById('vocabulary_hints'),
    wake_phrase: document.getElementById('wake_phrase'),
    robot_mode: document.getElementById('robot_mode'),
    llm_device: document.getElementById('llm_device'),
    stt_device: document.getElementById('stt_device'),
    tts_device: document.getElementById('tts_device'),
    rag_device: document.getElementById('rag_device'),
    wakeword_device: document.getElementById('wakeword_device'),
    llm_temperature: document.getElementById('llm_temperature'),
    asr_temperature: document.getElementById('asr_temperature'),
    llm_top_p: document.getElementById('llm_top_p'),
    llm_max_tokens: document.getElementById('llm_max_tokens'),
    llm_voice_max_tokens: document.getElementById('llm_voice_max_tokens'),
    llm_n_ctx: document.getElementById('llm_n_ctx'),
    memory_budget_percent: document.getElementById('memory_budget_percent'),
    rag_idle_unload_seconds: document.getElementById('rag_idle_unload_seconds'),
    deep_extraction_enabled: document.getElementById('deep_extraction_enabled'),
    rag_metadata_weight: document.getElementById('rag_metadata_weight'),
    rag_context_mode: document.getElementById('rag_context_mode'),
    rag_min_candidates: document.getElementById('rag_min_candidates'),
    rag_term_match_threshold: document.getElementById('rag_term_match_threshold'),
    rag_term_match_top_n: document.getElementById('rag_term_match_top_n'),
    tts_steps: document.getElementById('tts_steps'),
    tts_first_chunk_steps: document.getElementById('tts_first_chunk_steps'),
    tts_speed: document.getElementById('tts_speed'),
  };

  // `digits` because not every slider is a 0-1 ratio: the VAD timings are
  // whole milliseconds and would otherwise read "350.00".
  function bindRangeOutput(id, digits = 2) {
    const input = document.getElementById(id);
    const out = document.getElementById(`${id}_out`);
    const update = () => { out.textContent = Number(input.value).toFixed(digits); };
    input.addEventListener('input', update);
    update();
  }
  bindRangeOutput('wake_threshold');
  bindRangeOutput('rag_document_similarity_threshold');
  bindRangeOutput('speaker_volume');
  bindRangeOutput('mic_gain', 1);
  bindRangeOutput('vad_trailing_silence_ms', 0);
  bindRangeOutput('vad_min_speech_ms', 0);
  bindRangeOutput('llm_temperature');
  bindRangeOutput('asr_temperature');
  bindRangeOutput('rag_metadata_weight');
  bindRangeOutput('rag_term_match_threshold');
  bindRangeOutput('llm_top_p');
  bindRangeOutput('tts_speed');
  bindRangeOutput('tts_steps', 0);
  bindRangeOutput('tts_first_chunk_steps', 0);

  /// Last `/api/models` payload, kept so the Memory tab can recompute its
  /// estimate from a dropdown change without re-fetching.
  ///
  /// Declared up here, far from the code that uses it, on purpose: `showTab`
  /// runs during initial setup — before `loadModels` has ever been called —
  /// and calls `renderMemory`, so a `let` sitting next to `loadModels` further
  /// down put this in the temporal dead zone and threw on every page load.
  let availableModels = { llm: [], embedding: [], asr: [], tts_bytes: 0 };

  /// Per-stage runtime cost *on top of* the model file, in MB.
  ///
  /// Measured on this board, not guessed — each figure is
  /// `process RSS - model file size` from a real load:
  ///
  ///   whisper base   691MB RSS - 148MB file = 543   (GPU)
  ///   whisper small  914MB RSS - 488MB file = 426   (GPU)
  ///   whisper medium 1283MB RSS - 539MB file = 744  (GPU)
  ///   whisper turbo  1007MB RSS - 574MB file = 433  (GPU)
  ///   whisper base   376MB RSS - 148MB file = 228   (CPU, no CUDA context)
  ///
  /// The GPU figures cluster around ~500MB, dominated by the CUDA context and
  /// cuBLAS/cuDNN workspaces rather than by anything model-specific — which is
  /// why one constant per device is honest here and a per-model table would be
  /// false precision. TTS and RAG come from CLAUDE.md's footprint table
  /// (~0.5GB and ~0.5-0.7GB resident against 398MB and 470MB of weights).
  const OVERHEAD_MB = {
    sttGpu: 500,
    sttCpu: 230,
    ttsGpu: 110,
    ttsCpu: 90,
    ragGpu: 120,
    ragCpu: 90,
    // llama.cpp's compute buffers and scratch, excluding the KV cache, which
    // is computed exactly from the GGUF header instead.
    llmFixed: 400,
    // The server process itself: tokio, axum, SQLite, the wake-word ONNX
    // sessions (~2.7MB of weights), and the Rust runtime.
    base: 260,
    // CUDA contexts, cuBLAS/cuDNN workspaces, and the ORT arenas that `tts`
    // and `rag` reserve (512MB caps that are claimed up front, not on demand).
    // Charged once, not per stage, because the driver context is shared.
    //
    // This is the term that makes the estimate match reality, and it was
    // *calibrated*, not derived — summing only weights + KV + per-stage
    // overhead under-predicted actual RSS by roughly 2GB on every
    // configuration measured. Checked against three real observations
    // (robot-server RSS + whisper-server RSS, from `/api/system`):
    //
    //   qwen2.5-1.5b + medium-q5_0, both GPU     est 4860 vs 4987   -2.5%
    //   gemma2-2b + base on CPU                  est 5058 vs 5348   -5.4%
    //   qwen2.5-1.5b + medium-q5_0, + RAG loaded est 5428 vs 5155   +5.3%
    //
    // So the whole estimate lands within about +/-6% on this hardware. That
    // is why the tab says "within ~0.5GB of the limit means try it and watch
    // the log" rather than pretending to a tighter tolerance.
    cudaRuntime: 1700,
  };

  /// Total pool, learned from `/api/system` so it isn't hardcoded to this
  /// board; 7.4GB until the first poll lands.
  let memTotalMb = 7619;
  /// Set by `renderMemory`; gates Save. Module-level because the submit
  /// handler and the estimator are far apart in this file.
  let overBudget = false;
  const saveBtn = document.querySelector('.save-row button[type="submit"]');
  let memLive = null;
  /// Whether the retrieval model is resident, from `/api/health`. Needed to
  /// compare the estimate against reality honestly: the estimate always
  /// charges retrieval (the budget has to hold when it *is* loaded), so
  /// comparing that total against a process that has since evicted it would
  /// report a ~500MB overestimate that is really just the model being idle.
  let ragLoadedNow = true;
  /// Resident memory held by everything that is *not* robot-server or its
  /// whisper-server child, from `/api/system`.
  ///
  /// The ceiling used to be a percentage of total RAM, which is wrong on a
  /// machine that runs anything else at all: with ~1.2GB held by other
  /// processes the 85%-of-total ceiling came out at 6,476MB against a pool
  /// of only 6,385MB actually reachable — a limit above the amount of memory
  /// that existed. That is how a configuration reported as 'fits with 99MB
  /// to spare' pushed whisper off the GPU on startup.
  let memOthersMb = 0;


  function formatSize(bytes) {
    if (!bytes) return '';
    return ` — ${(bytes / (1024 * 1024)).toFixed(0)} MB`;
  }

  /// Populates a model dropdown with real files only.
  ///
  /// There used to be a synthetic "(default from config.toml)" entry whose
  /// value was the empty string. It listed the same file twice — once unnamed,
  /// once by name — so the dropdown could show a selection that told you
  /// nothing about which model was actually loaded, and picking the named
  /// entry looked like a change when it was a no-op. Now every option is a
  /// real model and the `config.toml` one is merely *annotated*, so what the
  /// dropdown says and what the robot loads are the same thing.
  function fillModelSelect(select, options, selectedPath) {
    select.innerHTML = '';
    for (const o of options) {
      const opt = document.createElement('option');
      opt.value = o.path;
      opt.dataset.sizeBytes = String(o.size_bytes || 0);
      opt.textContent =
        `${o.filename}${formatSize(o.size_bytes)}${o.is_default ? ' — default from config.toml' : ''}`;
      select.appendChild(opt);
    }
    // An empty stored value means "whatever config.toml points at", which is
    // now a real option rather than a blank one — resolve it to that entry so
    // the dropdown never displays an empty selection.
    const fallback = (options.find((o) => o.is_default) || options[0] || {}).path || '';
    select.value = options.some((o) => o.path === selectedPath) ? selectedPath : fallback;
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
  // The Memory estimate is a pure function of the form's current state, so
  // recomputing on every edit is what makes it answer "would this fit?" while
  // you are still deciding, rather than after a save and a restart. Cheap:
  // no network, just arithmetic over a handful of rows.
  form.addEventListener('input', () => renderMemory());
  form.addEventListener('change', () => renderMemory());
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

  // Detail lives behind a badge rather than in four paragraphs above the
  // control you came to change. Delegated so badges added later just work.
  for (const badge of document.querySelectorAll('.help-badge')) {
    badge.addEventListener('click', () => {
      const body = document.getElementById(badge.dataset.help);
      if (!body) return;
      const open = body.hidden;
      body.hidden = !open;
      badge.setAttribute('aria-expanded', String(open));
    });
  }

  const tabButtons = Array.from(document.querySelectorAll('#config-tabs button'));
  const panels = Array.from(document.querySelectorAll('.tabpanel'));

  /// Polls `/api/system` only while the Memory tab is actually visible —
  /// every other tab would be paying for a request per tick to update a table
  /// nobody is looking at.
  let memTimer = null;

  function showTab(name) {
    for (const b of tabButtons) b.setAttribute('aria-selected', String(b.dataset.tab === name));
    for (const p of panels) p.hidden = p.dataset.panel !== name;
    // Deep-linkable and survives a reload, so "check the speech settings"
    // doesn't mean hunting through tabs again.
    if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);

    if (memTimer) { clearInterval(memTimer); memTimer = null; }
    if (name === 'memory') {
      renderMemory();
      refreshMemLive();
      memTimer = setInterval(refreshMemLive, 4000);
    }
  }

  for (const b of tabButtons) b.addEventListener('click', () => showTab(b.dataset.tab));
  showTab(panels.some((p) => p.dataset.panel === location.hash.slice(1))
    ? location.hash.slice(1)
    : 'behavior');



  // ---- OpenRouter -------------------------------------------------------

  /// Models fetched from OpenRouter, kept so the model field can show context
  /// window and price for whatever is currently typed/selected.
  let openrouterModels = [];
  /// Whether the server currently has a key stored. Drives the placeholder
  /// text, since the key itself is never sent to the browser.
  let apiKeySet = false;
  /// Set when the user presses Remove, applied on save.
  let clearApiKey = false;
  /// Same pair of flags for the Groq key, tracked separately so removing one
  /// provider's credential never touches the other's.
  let groqKeySet = false;
  let clearGroqApiKey = false;

  function renderGroqKeyStatus(hint) {
    if (clearGroqApiKey) {
      groqKeyStatus.textContent = 'Key will be removed when you save.';
      groqKeyInput.placeholder = 'gsk_…';
      return;
    }
    if (groqKeySet) {
      groqKeyStatus.textContent = `A key is saved${hint ? ` (${hint})` : ''}. Leave empty to keep it.`;
      groqKeyInput.placeholder = '•••••••• saved';
    } else {
      groqKeyStatus.textContent = 'No key saved yet.';
      groqKeyInput.placeholder = 'gsk_…';
    }
  }

  /// Groq needs a saved key even to enumerate models, so an empty catalogue
  /// here usually means "save the key first" rather than "network down".
  async function loadGroqModels() {
    groqModelInfo.textContent = 'Loading models…';
    try {
      const res = await fetch('/api/openrouter/models?provider=groq');
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error || res.statusText);
      }
      const data = await res.json();
      const models = data.models || [];
      groqModelList.innerHTML = models.map((m) => `<option value="${m.id}">${m.name}</option>`).join('');
      groqModelInfo.textContent = models.length
        ? `${models.length} models available.`
        : 'No models returned — save a Groq API key first, then reload.';
    } catch (e) {
      groqModelList.innerHTML = '';
      groqModelInfo.textContent = `Could not load the model list (${e.message}). Type a model id instead.`;
    }
  }

  clearGroqKeyBtn.addEventListener('click', () => {
    clearGroqApiKey = true;
    groqKeyInput.value = '';
    renderGroqKeyStatus('');
  });
  groqKeyInput.addEventListener('input', () => {
    if (groqKeyInput.value) clearGroqApiKey = false;
    renderGroqKeyStatus('');
  });
  reloadGroqModelsBtn.addEventListener('click', loadGroqModels);

  testGroqBtn.addEventListener('click', async () => {
    testGroqBtn.disabled = true;
    groqTestStatus.style.color = '';
    groqTestStatus.textContent = 'Testing…';
    try {
      const res = await fetch('/api/openrouter/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          provider: 'groq',
          api_key: groqKeyInput.value,
          model: groqModelInput.value,
        }),
      });
      const data = await res.json();
      groqTestStatus.textContent = data.message;
      groqTestStatus.style.color = data.ok ? 'var(--success)' : 'var(--danger)';
    } catch (e) {
      groqTestStatus.textContent = `Test failed: ${e.message}`;
      groqTestStatus.style.color = 'var(--danger)';
    } finally {
      testGroqBtn.disabled = false;
    }
  });

  /// Each stage shows only the half that's in use, so "offline" doesn't leave
  /// a cloud key field on screen and vice versa. The local model select stays
  /// visible under online too — it's the documented fallback — but everything
  /// else is hidden.
  function showBackendHalf(online, onlineEl, localEl) {
    onlineEl.hidden = !online;
    if (localEl) localEl.hidden = online;
  }

  /// Three-way now (local / OpenRouter / Groq), so this can't use the
  /// two-state `showBackendHalf` helper the other stages share.
  function updateBackendVisibility() {
    const kind = backendSelect.value;
    openrouterFields.hidden = kind !== 'openrouter';
    groqFields.hidden = kind !== 'groq';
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
    showBackendHalf(sttBackendSelect.value === 'openrouter', sttFields, null);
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
    showBackendHalf(ttsBackendSelect.value === 'openrouter', ttsFields, null);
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
  /// between "saved" and "saved, but not live until you restart". Model paths
  /// and the context window are both fixed when the model loads.
  const loadedRestartOnly = {
    llm_model_path: '',
    embedding_model_path: '',
    asr_model_path: '',
    llm_n_ctx: 0,
  };

  async function loadModels(selectedLlm, selectedEmbedding, selectedAsr, selectedExtraction) {
    const res = await fetch('/api/models');
    if (!res.ok) return;
    const models = await res.json();
    availableModels = models;
    fillModelSelect(llmSelect, models.llm, selectedLlm);
    fillModelSelect(embeddingSelect, models.embedding, selectedEmbedding);
    fillModelSelect(asrSelect, models.asr || [], selectedAsr);
    // Same GGUF list as the chat model — the extraction pass runs alone, so
    // anything in the directory is a candidate regardless of whether it would
    // fit alongside the conversational stack.
    fillModelSelect(extractionSelect, models.llm, selectedExtraction);
    renderMemory();
  }

  // ---- Memory tab ---------------------------------------------------------

  function mb(x) { return `${Math.round(x).toLocaleString()} MB`; }

  function selectedOption(select, list) {
    return (list || []).find((o) => o.path === select.value) || null;
  }

  /// Recomputes the Memory tab from the *current form state* — not from what
  /// the server has saved, which is the point: it has to answer "would this
  /// fit?" before you save and restart.
  ///
  /// Writes into fixed cells rather than rebuilding the table. The table holds
  /// the <select>s themselves, so re-rendering its markup would destroy the
  /// very control the user is interacting with mid-change.
  function renderMemory() {
    const totalCell = document.getElementById('mem-total');
    if (!totalCell) return;

    const val = (id) => (document.getElementById(id) || {}).value;
    const put = (id, mbytes) => {
      const el = document.getElementById(id);
      if (el) el.textContent = mbytes === null ? '—' : mb(mbytes);
    };

    let gpuMb = 0;
    let cpuMb = 0;
    const charge = (mbytes, device) => {
      if (device === 'gpu') gpuMb += mbytes; else cpuMb += mbytes;
      return mbytes;
    };

    // Selecting an online backend does NOT free the offline model's memory:
    // startup loads TTS, the LLM and whisper-server unconditionally, because
    // each online backend falls back to its local engine the moment a cloud
    // request fails. Showing those rows as 0 would be the single most
    // misleading number here — it would say a config fits when nothing about
    // its footprint changed.
    const ttsLocal = val('tts_backend') === 'local';
    const llmLocal = val('llm_backend') === 'local';
    const sttLocal = val('stt_backend') === 'local';

    const ttsDev = val('tts_device');
    put('mem-est-tts', charge(
      (availableModels.tts_bytes || 0) / 1048576 +
        (ttsDev === 'gpu' ? OVERHEAD_MB.ttsGpu : OVERHEAD_MB.ttsCpu), ttsDev));

    const llmDev = val('llm_device');
    const llmOpt = selectedOption(llmSelect, availableModels.llm);
    const nCtx = Number(val('llm_n_ctx')) || 2048;
    const kvMb = llmOpt && llmOpt.kv_bytes_per_token
      ? (llmOpt.kv_bytes_per_token * nCtx) / 1048576 : 0;
    put('mem-est-llm', charge(
      (llmOpt ? llmOpt.size_bytes : 0) / 1048576 + kvMb + OVERHEAD_MB.llmFixed, llmDev));

    const sttDev = val('stt_device');
    const sttOpt = selectedOption(asrSelect, availableModels.asr);
    put('mem-est-stt', charge(
      (sttOpt ? sttOpt.size_bytes : 0) / 1048576 +
        (sttDev === 'gpu' ? OVERHEAD_MB.sttGpu : OVERHEAD_MB.sttCpu), sttDev));

    // Retrieval is the one stage whose cost comes and goes during a run: it
    // loads on the first knowledge question and is dropped again after the
    // idle window. Charged in full anyway — the budget has to hold at the
    // moment it *is* loaded, which is exactly when everything else is busy.
    const ragDev = val('rag_device');
    const ragOpt = selectedOption(embeddingSelect, availableModels.embedding);
    put('mem-est-rag', charge(
      (ragOpt ? ragOpt.size_bytes : 0) / 1048576 +
        (ragDev === 'gpu' ? OVERHEAD_MB.ragGpu : OVERHEAD_MB.ragCpu), ragDev));

    put('mem-est-base', charge(OVERHEAD_MB.base, 'cpu'));

    // Charged once for the process, and only when something is on the GPU —
    // an all-CPU configuration pays none of it.
    const anyGpu = [ttsDev, llmDev, sttDev, ragDev].some((d) => d === 'gpu');
    const cudaCell = document.getElementById('mem-cuda-dev');
    if (cudaCell) cudaCell.textContent = anyGpu ? 'GPU' : '—';
    put('mem-est-cuda', anyGpu ? charge(OVERHEAD_MB.cudaRuntime, 'gpu') : null);

    const totalMb = gpuMb + cpuMb;
    const ceilingPct = Number(val('memory_budget_percent')) || 100;
    // Against what the robot can actually reach, not total RAM.
    const usablePoolMb = Math.max(0, memTotalMb - memOthersMb);
    const ceilingMb = (usablePoolMb * ceilingPct) / 100;
    const freeMb = Math.max(0, ceilingMb - totalMb);
    overBudget = totalMb > ceilingMb;

    document.getElementById('mem-total-gpu').textContent = `${mb(gpuMb)} GPU`;
    totalCell.textContent = mb(totalMb);

    const bar = document.getElementById('mem-bar');
    const pct = (v) => `${Math.max(0, Math.min(100, (v / (usablePoolMb || memTotalMb)) * 100))}%`;
    if (!overBudget) {
      bar.innerHTML =
        `<span class="mem-seg-gpu" style="width:${pct(gpuMb)}" title="GPU ${mb(gpuMb)}"></span>` +
        `<span class="mem-seg-cpu" style="width:${pct(cpuMb)}" title="CPU ${mb(cpuMb)}"></span>` +
        `<span class="mem-seg-free" style="width:${pct(usablePoolMb - totalMb)}"></span>`;
    } else {
      bar.innerHTML = '<span class="mem-seg-over" style="width:100%"></span>';
    }
    const mark = document.getElementById('mem-ceiling-mark');
    if (mark) {
      mark.textContent = memOthersMb > 0
        ? `Ceiling ${mb(ceilingMb)} (${ceilingPct}% of ${mb(usablePoolMb)} free after ${mb(memOthersMb)} used by other apps)`
        : `Ceiling ${ceilingPct}% = ${mb(ceilingMb)}`;
    }

    const v = document.getElementById('mem-verdict');
    if (overBudget) {
      v.className = 'verdict-bad';
      v.textContent = `${mb(totalMb - ceilingMb)} over the ${ceilingPct}% ceiling — saving is blocked.`;
    } else if (freeMb < 512) {
      v.className = 'verdict-warn';
      v.textContent = `Fits, ${mb(freeMb)} under the ceiling. Watch the startup log.`;
    } else {
      v.className = 'verdict-ok';
      v.textContent = `Fits with ${mb(freeMb)} to spare.`;
    }

    const notes = [];
    const online = [!ttsLocal && 'speech', !llmLocal && 'the language model', !sttLocal && 'transcription']
      .filter(Boolean);
    if (online.length) {
      notes.push(`${online.join(' and ')} set to online — still counted, because the offline model ` +
        'stays loaded as fallback.');
    }
    if (llmLocal && llmOpt && llmOpt.train_context && nCtx > llmOpt.train_context) {
      notes.push(`Context ${nCtx.toLocaleString()} exceeds ${llmOpt.filename}'s trained ` +
        `${llmOpt.train_context.toLocaleString()} — the extra KV cache cannot be used.`);
    }
    // How far the estimate is from the machine, for the config actually
    // running. Shown rather than hidden: it is the only honest way to convey
    // how much to trust the number, and it caught this estimator
    // under-predicting by 2GB.
    if (memLive && !dirty) {
      const actual = (memLive.processes || []).reduce((a, p) => a + p.rss_mb, 0);
      if (actual > 0) {
        const ragMb = Number(
          (document.getElementById('mem-est-rag').textContent || '0').replace(/[^0-9]/g, '')) || 0;
        const comparable = ragLoadedNow ? totalMb : totalMb - ragMb;
        const diff = comparable - actual;
        const idleNote = ragLoadedNow ? '' : ' (excluding retrieval, currently unloaded)';
        notes.push(`Estimate is ${mb(Math.abs(diff))} ${diff >= 0 ? 'above' : 'below'} actual` +
          `${idleNote} (${diff >= 0 ? '+' : ''}${((diff / actual) * 100).toFixed(1)}%).`);
      }
    }
    document.getElementById('mem-basis').textContent = notes.join(' ');

    updateSaveGate();
  }

  /// Restarts `robot-server` and waits for it to come back.
  ///
  /// The settings that need this — model paths, compute devices, the context
  /// window — are exactly the ones people change most on the Memory tab, and
  /// "now go and restart it yourself" is a strange thing to ask of someone who
  /// just used a web UI. `/api/system/restart` re-execs the binary, so the
  /// server is unreachable for the ~30-60s it takes to reload the models.
  ///
  /// Polls rather than reloading immediately: reloading into a server that is
  /// still loading a 2GB model gives a connection error, which reads like the
  /// restart failed when it is merely in progress.
  async function restartServer() {
    saveStatus.textContent = 'Restarting…';

    // Note the *old* process's uptime first. Waiting for "health responds"
    // alone is a race: the server re-execs a moment after replying, so a poll
    // that lands in that window gets a healthy answer from the process that is
    // about to disappear, and the page reloads into a dying server. Uptime
    // going backwards is unambiguous proof the new image is the one serving.
    let before = null;
    try {
      before = (await (await fetch('/api/system', { cache: 'no-store' })).json()).uptime_seconds;
    } catch (e) { /* fall back to plain reachability below */ }

    try {
      const res = await fetch('/api/system/restart', { method: 'POST' });
      if (!res.ok) throw new Error(res.statusText);
    } catch (e) {
      // A dropped connection here is expected-ish — the process may exec
      // before the response drains. Fall through to polling either way.
    }

    // Generous: a cold load of the LLM + whisper + TTS is tens of seconds on
    // this board (a warm page cache makes it ~3s), and giving up early would
    // be worse than waiting.
    const deadline = Date.now() + 120000;
    await new Promise((r) => setTimeout(r, 1500));
    while (Date.now() < deadline) {
      try {
        const res = await fetch(`/api/system?t=${Date.now()}`, { cache: 'no-store' });
        if (res.ok) {
          const now = (await res.json()).uptime_seconds;
          // `before === null` means we never got a baseline, so fall back to
          // plain reachability rather than hanging forever.
          if (before === null || now < before) {
            saveStatus.textContent = 'Restarted — reloading.';
            location.reload();
            return;
          }
        }
      } catch (e) {
        /* still down */
      }
      const left = Math.ceil((deadline - Date.now()) / 1000);
      saveStatus.textContent = `Restarting… (${left}s left)`;
      await new Promise((r) => setTimeout(r, 2000));
    }
    saveStatus.textContent = 'Restart is taking longer than expected — check the server log.';
  }

  /// Blocks Save while the selection exceeds the ceiling.
  ///
  /// Deliberately blunt: the button is shared by every tab, so this also stops
  /// unrelated edits from being saved. That is the intended reading of "when
  /// over limit, save button disabled" — a config that cannot load is not
  /// worth persisting, and the fix (pick a smaller model, or raise the
  /// ceiling) is two controls away on this same page.
  function updateSaveGate() {
    if (!saveBtn) return;
    saveBtn.disabled = overBudget;
    saveBtn.title = overBudget
      ? 'Over the memory ceiling — reduce a model or raise the ceiling on the Memory tab.'
      : '';
    if (overBudget) {
      dirtyStatus.textContent = 'Over memory ceiling — cannot save';
      dirtyStatus.className = 'verdict-bad';
    } else if (dirtyStatus.className === 'verdict-bad') {
      dirtyStatus.className = '';
      dirtyStatus.textContent = dirty ? 'Unsaved changes' : '';
    }
  }

  /// Live actuals, polled while the Memory tab is open. Deliberately separate
  /// from the estimate: this is what the machine reports, and where the two
  /// disagree it is the estimate that is wrong.
  async function refreshMemLive() {
    const el = document.getElementById('mem-live');
    if (!el) return;
    try {
      const res = await fetch('/api/system');
      if (!res.ok) return;
      const d = await res.json();
      memLive = d;
      memTotalMb = d.memory.total_mb || memTotalMb;
      const robotMb = (d.processes || []).reduce((a, p) => a + p.rss_mb, 0);
      // `used_mb` counts every process, so the remainder is everything the
      // robot is competing with. Clamped at 0 because the two readings come
      // from separate /proc samples and can disagree by a few MB.
      memOthersMb = Math.max(0, (d.memory.used_mb || 0) - robotMb);
      const procs = (d.processes || [])
        .map((p) => `<tr><td>${p.name}</td><td class="num">${mb(p.rss_mb)}</td></tr>`)
        .join('');
      // Retrieval is the one model that comes and goes during a run, so its
      // residency is worth stating outright — the estimate charges it in full
      // regardless, and without this there is no way to tell whether the row
      // is costing anything right now.
      let ragRow = '';
      try {
        const h = await (await fetch('/api/health', { cache: 'no-store' })).json();
        ragLoadedNow = !!h.rag_embedder_loaded;
        ragRow = `<tr><td>Retrieval model</td><td class="num">${
          ragLoadedNow ? 'loaded' : 'unloaded (idle)'}</td></tr>`;
      } catch (e) { /* leave it out rather than blocking the table */ }
      el.innerHTML =
        '<tr><th>Process</th><th class="num">Resident</th></tr>' + procs + ragRow +
        `<tr><td>Other apps on this board</td><td class="num">${mb(memOthersMb)}</td></tr>` +
        `<tr><td>Available</td><td class="num">${mb(d.memory.available_mb)}</td></tr>` +
        `<tr><td>Swap in use</td><td class="num">${mb(d.memory.swap_used_mb)}</td></tr>` +
        `<tr class="total"><td>Pool</td><td class="num">${mb(d.memory.total_mb)}</td></tr>`;
      renderMemory();
    } catch (e) {
      /* transient — the next tick retries */
    }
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
    groqKeySet = !!cfg.groq_api_key_set;
    clearGroqApiKey = false;
    groqKeyInput.value = '';
    groqModelInput.value = cfg.groq_model || '';
    renderGroqKeyStatus(cfg.groq_api_key_hint || '');
    updateBackendVisibility();
    if (backendSelect.value === 'groq') loadGroqModels();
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
    fields.mic_gain.value = cfg.mic_gain;
    fields.extraction_prompt.value = cfg.extraction_prompt;
    fields.vad_mode.value = cfg.vad_mode;
    fields.vad_trailing_silence_ms.value = cfg.vad_trailing_silence_ms;
    fields.vad_min_speech_ms.value = cfg.vad_min_speech_ms;
    fields.ack_phrase.value = cfg.ack_phrase;
    fields.backchannel_phrase.value = cfg.backchannel_phrase;
    // Falls back to the pre-0023 singular phrase so a deployment that
    // customized it sees its own wording here, not the stock list.
    fields.backchannel_phrases.value = cfg.backchannel_phrases || cfg.backchannel_phrase || '';
    backchannelSelect.value = cfg.backchannel_enabled ? 'true' : 'false';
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
    fields.rag_device.value = cfg.rag_device || 'gpu';
    // Defaults to CPU, unlike every other stage.
    fields.wakeword_device.value = cfg.wakeword_device || 'cpu';
    fields.llm_temperature.value = cfg.llm_temperature;
    fields.asr_temperature.value = cfg.asr_temperature;
    fields.memory_budget_percent.value = String(cfg.memory_budget_percent);
    fields.rag_idle_unload_seconds.value = String(cfg.rag_idle_unload_seconds);
    fields.deep_extraction_enabled.value = String(cfg.deep_extraction_enabled);
    fields.rag_metadata_weight.value = cfg.rag_metadata_weight;
    fields.rag_context_mode.value = cfg.rag_context_mode;
    fields.rag_min_candidates.value = cfg.rag_min_candidates;
    fields.rag_term_match_threshold.value = cfg.rag_term_match_threshold;
    fields.rag_term_match_top_n.value = cfg.rag_term_match_top_n;
    document.getElementById('rag_metadata_weight_out').textContent =
      Number(cfg.rag_metadata_weight).toFixed(2);
    document.getElementById('rag_term_match_threshold_out').textContent =
      Number(cfg.rag_term_match_threshold).toFixed(2);
    document.getElementById('last-extraction-report').textContent =
      cfg.last_extraction_report ? `Last pass: ${cfg.last_extraction_report}.` : '';
    fields.llm_top_p.value = cfg.llm_top_p;
    fields.llm_max_tokens.value = cfg.llm_max_tokens;
    fields.llm_voice_max_tokens.value = cfg.llm_voice_max_tokens;
    fields.llm_n_ctx.value = cfg.llm_n_ctx;
    fields.tts_steps.value = cfg.tts_steps;
    fields.tts_first_chunk_steps.value = cfg.tts_first_chunk_steps;
    fields.tts_speed.value = cfg.tts_speed;
    document.getElementById('llm_temperature_out').textContent = Number(cfg.llm_temperature).toFixed(2);
    document.getElementById('asr_temperature_out').textContent = Number(cfg.asr_temperature).toFixed(2);
    document.getElementById('llm_top_p_out').textContent = Number(cfg.llm_top_p).toFixed(2);
    document.getElementById('tts_speed_out').textContent = Number(cfg.tts_speed).toFixed(2);
    document.getElementById('tts_steps_out').textContent = String(cfg.tts_steps);
    document.getElementById('tts_first_chunk_steps_out').textContent = String(cfg.tts_first_chunk_steps);
    document.getElementById('wake_threshold_out').textContent = Number(cfg.wake_threshold).toFixed(2);
    document.getElementById('rag_document_similarity_threshold_out').textContent =
      Number(cfg.rag_document_similarity_threshold).toFixed(2);
    document.getElementById('speaker_volume_out').textContent = Number(cfg.speaker_volume).toFixed(2);
    document.getElementById('mic_gain_out').textContent = Number(cfg.mic_gain).toFixed(1);
    document.getElementById('vad_trailing_silence_ms_out').textContent = String(cfg.vad_trailing_silence_ms);
    document.getElementById('vad_min_speech_ms_out').textContent = String(cfg.vad_min_speech_ms);
    await loadVoices(cfg.tts_voice);
    loadedRestartOnly.llm_model_path = cfg.llm_model_path || '';
    loadedRestartOnly.embedding_model_path = cfg.embedding_model_path || '';
    loadedRestartOnly.asr_model_path = cfg.asr_model_path || '';
    loadedRestartOnly.llm_n_ctx = cfg.llm_n_ctx;
    await loadModels(
      cfg.llm_model_path,
      cfg.embedding_model_path,
      cfg.asr_model_path,
      cfg.extraction_llm_model_path,
    );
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
      groq_model: groqModelInput.value.trim(),
      groq_api_key: groqKeyInput.value,
      clear_groq_api_key: clearGroqApiKey,
      conversation_resume_minutes: Number(fields.conversation_resume_minutes.value),
      speaker_volume: Number(fields.speaker_volume.value),
      mic_gain: Number(fields.mic_gain.value),
      extraction_prompt: fields.extraction_prompt.value,
      vad_mode: fields.vad_mode.value,
      vad_trailing_silence_ms: Number(fields.vad_trailing_silence_ms.value),
      vad_min_speech_ms: Number(fields.vad_min_speech_ms.value),
      ack_phrase: fields.ack_phrase.value,
      backchannel_phrase: fields.backchannel_phrase.value,
      backchannel_phrases: fields.backchannel_phrases.value,
      asr_temperature: Number(fields.asr_temperature.value),
      memory_budget_percent: Number(fields.memory_budget_percent.value),
      rag_idle_unload_seconds: Number(fields.rag_idle_unload_seconds.value),
      deep_extraction_enabled: fields.deep_extraction_enabled.value === 'true',
      rag_metadata_weight: Number(fields.rag_metadata_weight.value),
      rag_context_mode: fields.rag_context_mode.value,
      rag_min_candidates: Number(fields.rag_min_candidates.value),
      rag_term_match_threshold: Number(fields.rag_term_match_threshold.value),
      rag_term_match_top_n: Number(fields.rag_term_match_top_n.value),
      extraction_llm_model_path: extractionSelect.value,
      backchannel_enabled: backchannelSelect.value === 'true',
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
      rag_device: fields.rag_device.value,
      wakeword_device: fields.wakeword_device.value,
      llm_temperature: Number(fields.llm_temperature.value),
      llm_top_p: Number(fields.llm_top_p.value),
      llm_max_tokens: Number(fields.llm_max_tokens.value),
      llm_voice_max_tokens: Number(fields.llm_voice_max_tokens.value),
      llm_n_ctx: Number(fields.llm_n_ctx.value),
      tts_steps: Number(fields.tts_steps.value),
      tts_first_chunk_steps: Number(fields.tts_first_chunk_steps.value),
      tts_speed: Number(fields.tts_speed.value),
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
    // Model paths and the context window aren't hot-reloadable, so saying
    // just "Saved." would be misleading — what's running is still the old one.
    const restartKeys = Object.keys(loadedRestartOnly);
    const needsRestart = restartKeys.some((k) => body[k] !== loadedRestartOnly[k]);
    if (needsRestart) {
      for (const k of restartKeys) loadedRestartOnly[k] = body[k];
      markClean();
      await restartServer();
    } else {
      markClean();
      saveStatus.textContent = 'Saved.';
      setTimeout(() => { saveStatus.textContent = ''; }, 3000);
    }
    // Re-read so the key status reflects what the server actually stored
    // (and so a removal clears the "a key is saved" line).
    if (groqKeyInput.value || clearGroqApiKey) {
      groqKeyInput.value = '';
      clearGroqApiKey = false;
      const fresh = await fetch('/api/config').then((r) => r.json()).catch(() => null);
      if (fresh) {
        groqKeySet = !!fresh.groq_api_key_set;
        renderGroqKeyStatus(fresh.groq_api_key_hint || '');
      }
    }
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
