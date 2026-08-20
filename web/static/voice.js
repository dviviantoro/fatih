(() => {
  const STATE_COLORS = {
    idle: '#888',
    listening: '#3b82f6',
    transcribing: '#3b82f6',
    generating: '#d97706',
    speaking: '#16a34a',
  };

  const stateEl = document.getElementById('state');
  const stateText = document.getElementById('state-text');
  const stateDot = stateEl.querySelector('.dot');
  const transcriptEl = document.getElementById('transcript');
  const toggleBtn = document.getElementById('toggle-btn');
  const errorBanner = document.getElementById('error-banner');
  const conversationEl = document.getElementById('conversation');

  // Debug/status line (connected/disconnected, etc) — kept separate from
  // the you/assistant turns so it doesn't get mixed into the conversation.
  function log(msg) {
    const line = document.createElement('div');
    line.className = 'turn';
    line.style.opacity = '0.6';
    line.style.fontSize = '0.78rem';
    line.textContent = msg;
    conversationEl.appendChild(line);
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  // Streaming turn helpers: `you` turns arrive complete (one ASR transcript
  // per utterance); `assistant` turns arrive token-by-token from the LLM, same
  // streaming granularity the text /chat page shows, so this appends to the
  // current turn's bubble rather than creating a new one per token.
  let currentAssistantTurn = null;

  function addTurn(who, text) {
    const el = document.createElement('div');
    el.className = `turn ${who}`;
    const label = document.createElement('span');
    label.className = 'who';
    label.textContent = who === 'you' ? 'You' : 'Assistant';
    el.appendChild(label);
    el.appendChild(document.createTextNode(text));
    conversationEl.appendChild(el);
    conversationEl.scrollTop = conversationEl.scrollHeight;
    return el;
  }

  function appendAssistantToken(text) {
    if (!currentAssistantTurn) {
      currentAssistantTurn = addTurn('assistant', '');
    }
    currentAssistantTurn.appendChild(document.createTextNode(text));
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.style.display = 'block';
  }

  function clearError() {
    errorBanner.style.display = 'none';
  }

  function setState(value) {
    stateText.textContent = value;
    const color = STATE_COLORS[value] || STATE_COLORS.idle;
    stateDot.style.background = color;
    stateEl.style.color = color;
  }

  // getUserMedia is only available in a "secure context" (HTTPS, or HTTP on
  // localhost/127.0.0.1) — accessing this page over plain http://<lan-ip>
  // from another device silently leaves navigator.mediaDevices undefined,
  // which used to be the most common reason "nothing happens" when clicking
  // Start. The server also listens on a self-signed HTTPS port (see
  // /api/server-info), so instead of just telling the user to go set that up
  // themselves, bounce them there automatically.
  const micApiAvailable = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  if (!micApiAvailable) {
    if (!window.isSecureContext) {
      fetch('/api/server-info')
        .then((r) => r.json())
        .then(({ tls_port }) => {
          const url = `https://${location.hostname}:${tls_port}${location.pathname}${location.search}`;
          location.replace(url);
        })
        .catch(() => {
          showError(
            'Microphone access is unavailable on this page. Browsers only allow it over HTTPS, ' +
            'or over HTTP on "localhost" — try opening this page directly on the Jetson ' +
            '(http://localhost:8080/voice), or reload once the server is reachable to be ' +
            'redirected to HTTPS automatically.'
          );
          toggleBtn.disabled = true;
        });
    } else {
      showError(
        'Microphone access is unavailable on this page even over a secure connection. ' +
        'Your browser may not support it, or permission was blocked.'
      );
      toggleBtn.disabled = true;
    }
    return;
  }

  let ws = null;
  let active = false;
  // Guards the worklet's ws.send so audio frames can't reach the server
  // before it has processed `start_session` and created the orchestrator
  // session — without this, frames sent in that window were silently
  // dropped server-side (no session to push them into yet), which could eat
  // the very start of "fatih" if the user spoke right as they clicked.
  let sessionStarted = false;

  let captureCtx = null;
  let workletNode = null;
  let micStream = null;

  const playbackCtx = new (window.AudioContext || window.webkitAudioContext)();
  let nextStartTime = 0;
  let scheduledSources = [];
  let pendingChunk = null; // { seq, sampleRate }

  function stopScheduledPlayback() {
    for (const src of scheduledSources) {
      try { src.stop(); } catch (_) { /* already stopped */ }
    }
    scheduledSources = [];
    nextStartTime = playbackCtx.currentTime;
  }

  function playChunk(samples, sampleRate) {
    const buffer = playbackCtx.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = playbackCtx.createBufferSource();
    source.buffer = buffer;
    source.connect(playbackCtx.destination);
    const startAt = Math.max(nextStartTime, playbackCtx.currentTime);
    source.start(startAt);
    nextStartTime = startAt + buffer.duration;
    scheduledSources.push(source);
  }

  function handleServerMessage(event) {
    if (typeof event.data === 'string') {
      const msg = JSON.parse(event.data);
      switch (msg.type) {
        case 'state':
          setState(msg.value);
          if (msg.value === 'listening') {
            stopScheduledPlayback();
            transcriptEl.textContent = '';
            currentAssistantTurn = null;
          }
          break;
        case 'transcript':
          transcriptEl.textContent = msg.text;
          addTurn('you', msg.text);
          currentAssistantTurn = null;
          break;
        case 'response_token':
          appendAssistantToken(msg.text);
          break;
        case 'interrupt':
          stopScheduledPlayback();
          currentAssistantTurn = null;
          break;
        case 'audio_chunk_start':
          pendingChunk = { seq: msg.seq, sampleRate: msg.sample_rate };
          break;
        case 'audio_chunk_end':
          pendingChunk = null;
          break;
        default:
          break;
      }
    } else if (pendingChunk) {
      const samples = new Float32Array(event.data);
      playChunk(samples, pendingChunk.sampleRate);
    }
  }

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/ws/voice`);
    ws.binaryType = 'arraybuffer';
    ws.addEventListener('message', handleServerMessage);
    ws.addEventListener('open', () => log('connected'));
    ws.addEventListener('close', () => {
      log('disconnected');
      if (active) stopListening('Connection to the server was lost.');
    });
    ws.addEventListener('error', () => {
      if (active) showError('WebSocket connection error — is robot-server running?');
    });
  }

  async function startListening() {
    if (active) return;
    clearError();
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      showError(
        e.name === 'NotAllowedError'
          ? 'Microphone permission was denied. Allow mic access for this site and try again.'
          : `Could not access the microphone: ${e.message || e.name}`
      );
      return;
    }

    try {
      captureCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      await captureCtx.audioWorklet.addModule('/voice-worklet.js');
      const source = captureCtx.createMediaStreamSource(micStream);
      workletNode = new AudioWorkletNode(captureCtx, 'pcm-capture-processor');
      workletNode.port.onmessage = (e) => {
        if (sessionStarted && ws && ws.readyState === WebSocket.OPEN) {
          ws.send(e.data.buffer);
        }
      };
      source.connect(workletNode);
    } catch (e) {
      showError(`Failed to set up audio capture: ${e.message || e}`);
      micStream.getTracks().forEach((t) => t.stop());
      return;
    }

    if (!ws || ws.readyState !== WebSocket.OPEN) {
      connect();
      await new Promise((resolve) => {
        if (ws.readyState === WebSocket.OPEN) return resolve();
        ws.addEventListener('open', resolve, { once: true });
      });
    }
    ws.send(JSON.stringify({ type: 'start_session' }));
    sessionStarted = true;

    active = true;
    transcriptEl.textContent = '';
    toggleBtn.textContent = 'Stop listening';
    toggleBtn.classList.add('active');
  }

  function stopListening(errorMsg) {
    if (!active) return;
    active = false;
    sessionStarted = false;
    if (workletNode) workletNode.disconnect();
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    captureCtx?.close();
    stopScheduledPlayback();
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'stop_session' }));
    }
    toggleBtn.textContent = 'Start listening';
    toggleBtn.classList.remove('active');
    setState('idle');
    if (errorMsg) showError(errorMsg);
  }

  toggleBtn.addEventListener('click', () => {
    if (active) {
      stopListening();
    } else {
      startListening();
    }
  });

  connect();
  setState('idle');
})();
