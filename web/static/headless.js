(() => {
  // Keys match `orchestrator_activity_label` in crates/api/src/ws.rs —
  // one entry per orchestrator::State variant, kept distinct (routing vs
  // thinking) specifically so "looking for docs" shows up as its own step.
  const ACTIVITY = {
    idle: { text: 'Idle — waiting for you to speak', color: '#888' },
    ack: { text: 'Acknowledged — go ahead', color: '#3b82f6' },
    listening: { text: 'Listening for your question', color: '#3b82f6' },
    transcribing: { text: 'Transcribing your voice into text', color: '#3b82f6' },
    routing: { text: 'Looking through your documents', color: '#a855f7' },
    thinking: { text: 'Thinking — generating a response', color: '#d97706' },
    speaking: { text: 'Generating and speaking the response', color: '#16a34a' },
  };

  const stateEl = document.getElementById('state');
  const stateText = document.getElementById('state-text');
  const stateDot = stateEl.querySelector('.dot');
  const conversationEl = document.getElementById('conversation');
  const activityEl = document.getElementById('activity');
  const bannerEl = document.getElementById('banner');
  const deviceNameEl = document.getElementById('device-name');
  const clearChatBtn = document.getElementById('clear-chat-btn');
  const clearActivityBtn = document.getElementById('clear-activity-btn');

  function setState(value) {
    const info = ACTIVITY[value] || ACTIVITY.idle;
    stateText.textContent = value;
    stateDot.style.background = info.color;
    stateEl.style.color = info.color;
  }

  function showBanner(msg, kind) {
    bannerEl.textContent = msg;
    bannerEl.className = kind;
    bannerEl.style.display = 'block';
  }

  function hideBanner() {
    bannerEl.style.display = 'none';
  }

  // ---------- activity panel: a running log of pipeline events ----------
  // Consecutive identical states collapse into one entry (a lagging
  // connection can otherwise replay the same state several times).
  let lastLoggedState = null;

  function logEvent(text, color, opts = {}) {
    const el = document.createElement('div');
    el.className = 'event' + (opts.heard ? ' heard' : '');
    const time = document.createElement('time');
    time.textContent = new Date().toLocaleTimeString([], { hour12: false });
    const dot = document.createElement('span');
    dot.className = 'edot';
    if (color) dot.style.background = color;
    const etext = document.createElement('span');
    etext.className = 'etext';
    etext.textContent = text;
    el.append(time, dot, etext);
    activityEl.appendChild(el);
    activityEl.parentElement.scrollTop = activityEl.parentElement.scrollHeight;
  }

  function logState(value) {
    if (value === lastLoggedState) return;
    lastLoggedState = value;
    const info = ACTIVITY[value] || { text: value, color: '#888' };
    logEvent(info.text, info.color);
  }

  // ---------- chat panel: conversational turns only ----------
  // The assistant's replies stream in token by token, so they append to the
  // turn that's already open rather than creating a bubble per token.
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
    conversationEl.parentElement.scrollTop = conversationEl.parentElement.scrollHeight;
    return el;
  }

  function appendAssistantToken(text) {
    if (!currentAssistantTurn) currentAssistantTurn = addTurn('assistant', '');
    currentAssistantTurn.appendChild(document.createTextNode(text));
    conversationEl.parentElement.scrollTop = conversationEl.parentElement.scrollHeight;
  }

  clearChatBtn.addEventListener('click', () => {
    conversationEl.replaceChildren();
    currentAssistantTurn = null;
  });

  clearActivityBtn.addEventListener('click', () => {
    activityEl.replaceChildren();
    lastLoggedState = null;
  });

  function describeStatus(msg) {
    if (msg.input_device) deviceNameEl.textContent = msg.input_device;
    else deviceNameEl.textContent = 'system default input';

    if (msg.running) {
      hideBanner();
    } else {
      showBanner(
        'The hands-free loop is not running' +
          (msg.error ? ` — ${msg.error}` : '') +
          '. Check that the USB microphone is plugged in and that [audio] input_device ' +
          'in config.toml matches its name, then restart the server.',
        'error'
      );
    }
  }

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/handsfree`);

    ws.addEventListener('message', (event) => {
      const msg = JSON.parse(event.data);
      switch (msg.type) {
        case 'status':
          describeStatus(msg);
          break;
        case 'state':
          setState(msg.value);
          logState(msg.value);
          // A new listening phase means the next reply is a new turn.
          if (msg.value === 'listening') currentAssistantTurn = null;
          break;
        case 'transcript':
          addTurn('you', msg.text);
          logEvent(`Heard: "${msg.text}"`, '#3b82f6', { heard: true });
          currentAssistantTurn = null;
          break;
        case 'response_token':
          appendAssistantToken(msg.text);
          break;
        default:
          break;
      }
    });

    ws.addEventListener('close', () => {
      setState('idle');
      showBanner('Disconnected from the server — retrying…', 'error');
      // The physical loop keeps running server-side regardless; just
      // re-attach the viewer.
      setTimeout(connect, 2000);
    });
  }

  setState('idle');
  connect();
})();
