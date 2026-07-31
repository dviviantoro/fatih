(() => {
  const STATE_COLORS = {
    idle: '#888',
    listening: '#3b82f6',
    transcribing: '#3b82f6',
    generating: '#d97706',
    speaking: '#16a34a',
  };

  const badge = document.getElementById('state-badge');
  const stateText = document.getElementById('state-text');
  const dot = badge.querySelector('.dot');
  const healthEl = document.getElementById('health');

  function setState(value) {
    stateText.textContent = value;
    const color = STATE_COLORS[value] || STATE_COLORS.idle;
    dot.style.background = color;
    badge.style.color = color;
  }

  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/status`);
  ws.addEventListener('message', (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === 'state') setState(msg.value);
  });

  fetch('/api/health')
    .then((r) => r.json())
    .then((h) => {
      healthEl.textContent = `models loaded: ${h.models_loaded}`;
    })
    .catch(() => {});

  function escapeHtml(s) {
    const div = document.createElement('div');
    div.textContent = s;
    return div.innerHTML;
  }

  const recentBody = document.getElementById('recent-body');
  fetch('/api/conversations/recent')
    .then((r) => r.json())
    .then((recent) => {
      if (!recent || !recent.messages || recent.messages.length === 0) {
        recentBody.textContent = 'No conversations yet.';
        return;
      }
      recentBody.classList.remove('muted');
      recentBody.innerHTML = recent.messages
        .map((m) => `<div class="turn"><b>${escapeHtml(m.role)}:</b> ${escapeHtml(m.text)}</div>`)
        .join('');
    })
    .catch(() => {
      recentBody.textContent = 'Could not load recent conversation.';
    });
})();
