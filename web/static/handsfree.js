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
  const conversationEl = document.getElementById('conversation');
  const bannerEl = document.getElementById('banner');
  const deviceNameEl = document.getElementById('device-name');
  const clearBtn = document.getElementById('clear-btn');

  function setState(value) {
    stateText.textContent = value;
    const color = STATE_COLORS[value] || STATE_COLORS.idle;
    stateDot.style.background = color;
    stateEl.style.color = color;
  }

  function showBanner(msg, kind) {
    bannerEl.textContent = msg;
    bannerEl.className = kind;
    bannerEl.style.display = 'block';
  }

  function hideBanner() {
    bannerEl.style.display = 'none';
  }

  // The assistant's replies stream in token by token, so they append to the turn
  // that's already open rather than creating a bubble per token.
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
    if (!currentAssistantTurn) currentAssistantTurn = addTurn('assistant', '');
    currentAssistantTurn.appendChild(document.createTextNode(text));
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  clearBtn.addEventListener('click', () => {
    conversationEl.replaceChildren();
    currentAssistantTurn = null;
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
          // A new listening phase means the next reply is a new turn.
          if (msg.value === 'listening') currentAssistantTurn = null;
          break;
        case 'transcript':
          addTurn('you', msg.text);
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
