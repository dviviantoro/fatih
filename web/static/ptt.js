(() => {
  const STATE_COLORS = {
    idle: '#888',
    recording: '#dc2626',
    transcribing: '#3b82f6',
    generating: '#d97706',
    speaking: '#16a34a',
  };

  const stateEl = document.getElementById('state');
  const stateText = document.getElementById('state-text');
  const stateDot = stateEl.querySelector('.dot');
  const talkBtn = document.getElementById('talk-btn');
  const errorBanner = document.getElementById('error-banner');
  const conversationEl = document.getElementById('conversation');

  function log(msg) {
    const line = document.createElement('div');
    line.className = 'turn';
    line.style.opacity = '0.6';
    line.style.fontSize = '0.78rem';
    line.textContent = msg;
    conversationEl.appendChild(line);
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  // `you` turns arrive complete (one ASR transcript per utterance);
  // `assistant` turns arrive token-by-token, so this appends to the current turn's
  // bubble rather than creating a new one per token.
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
  // localhost/127.0.0.1) — a phone opening the plain http:// LAN address
  // would otherwise just silently find navigator.mediaDevices undefined.
  // The server also listens on a self-signed HTTPS port (see
  // /api/server-info), so bounce there automatically instead of making the
  // user figure that out themselves.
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
            'Microphone access is unavailable on this page. Browsers only allow it over HTTPS. ' +
            'Reload once the server is reachable to be redirected to HTTPS automatically, or open ' +
            'https://<this-device-ip>:8443/ptt directly (you will need to accept the self-signed ' +
            'certificate warning once).'
          );
          talkBtn.disabled = true;
        });
    } else {
      showError(
        'Microphone access is unavailable on this page even over a secure connection. ' +
        'Your browser may not support it, or permission was blocked.'
      );
      talkBtn.disabled = true;
    }
    return;
  }

  let ws = null;
  let held = false;
  let busy = false;

  let captureCtx = null;
  let workletNode = null;
  let micStream = null;
  let micReady = false;

  function setBusy(value) {
    busy = value;
    talkBtn.disabled = value;
  }

  // The robot's reply plays out of the robot's own physical speaker, not this
  // page — see ws.rs's handle_ptt doc comment. This page only ever sends
  // mic audio and shows text (state + transcript + reply tokens).
  function handleServerMessage(event) {
    if (typeof event.data !== 'string') return;
    const msg = JSON.parse(event.data);
    switch (msg.type) {
      case 'state':
        setState(msg.value);
        if (msg.value === 'idle') setBusy(false);
        break;
      case 'transcript':
        addTurn('you', msg.text);
        currentAssistantTurn = null;
        break;
      case 'response_token':
        appendAssistantToken(msg.text);
        break;
      case 'error':
        showError(msg.message);
        break;
      default:
        break;
    }
  }

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/ws/ptt`);
    ws.addEventListener('message', handleServerMessage);
    ws.addEventListener('open', () => log('connected'));
    ws.addEventListener('close', () => {
      log('disconnected');
      showError('Connection to the server was lost. Reload the page to reconnect.');
      talkBtn.disabled = true;
    });
    ws.addEventListener('error', () => {
      showError('WebSocket connection error — is robot-server running?');
    });
  }

  async function ensureMicReady() {
    if (micReady) return true;
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      showError(
        e.name === 'NotAllowedError'
          ? 'Microphone permission was denied. Allow mic access for this site and try again.'
          : `Could not access the microphone: ${e.message || e.name}`
      );
      return false;
    }
    try {
      captureCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      await captureCtx.audioWorklet.addModule('/voice-worklet.js');
      const source = captureCtx.createMediaStreamSource(micStream);
      workletNode = new AudioWorkletNode(captureCtx, 'pcm-capture-processor');
      // Kept alive across presses (not torn down after each release) so
      // subsequent talks start instantly — only the very first press pays
      // for the permission prompt + worklet setup.
      workletNode.port.onmessage = (e) => {
        if (held && ws && ws.readyState === WebSocket.OPEN) {
          ws.send(e.data.buffer);
        }
      };
      source.connect(workletNode);
    } catch (e) {
      showError(`Failed to set up audio capture: ${e.message || e}`);
      micStream.getTracks().forEach((t) => t.stop());
      return false;
    }
    micReady = true;
    return true;
  }

  async function startTalking() {
    if (held || busy) return;
    clearError();
    const ok = await ensureMicReady();
    if (!ok) return;

    if (!ws || ws.readyState !== WebSocket.OPEN) {
      connect();
      await new Promise((resolve) => {
        if (ws.readyState === WebSocket.OPEN) return resolve();
        ws.addEventListener('open', resolve, { once: true });
      });
    }

    currentAssistantTurn = null;
    held = true;
    ws.send(JSON.stringify({ type: 'press' }));
    setState('recording');
    talkBtn.classList.add('active');
  }

  function stopTalking() {
    if (!held) return;
    held = false;
    talkBtn.classList.remove('active');
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'release' }));
      setBusy(true);
    } else {
      setState('idle');
    }
  }

  talkBtn.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    startTalking();
  });
  // Listened on `window`, not just the button, so letting go anywhere
  // (dragging off the button, a notification stealing focus, ...) still
  // ends recording instead of leaving the mic stuck open.
  window.addEventListener('pointerup', stopTalking);
  window.addEventListener('pointercancel', stopTalking);
  window.addEventListener('blur', stopTalking);

  connect();
  setState('idle');
})();
