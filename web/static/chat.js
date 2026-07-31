(() => {
  const messagesEl = document.getElementById('messages');
  const form = document.getElementById('chat-form');
  const input = document.getElementById('chat-input');
  const sendBtn = document.getElementById('send-btn');

  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/chat`);

  let currentAssistantEl = null;

  function addMessage(role, text) {
    const el = document.createElement('div');
    el.className = `msg ${role}`;
    el.textContent = text;
    messagesEl.appendChild(el);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return el;
  }

  function setSending(sending) {
    sendBtn.disabled = sending;
    input.disabled = sending;
  }

  ws.addEventListener('open', () => setSending(false));
  ws.addEventListener('close', () => setSending(true));

  ws.addEventListener('message', (event) => {
    const msg = JSON.parse(event.data);
    switch (msg.type) {
      case 'token':
        if (!currentAssistantEl) {
          currentAssistantEl = addMessage('assistant', '');
        } else if (currentAssistantEl.classList.contains('typing')) {
          currentAssistantEl.classList.remove('typing');
          currentAssistantEl.textContent = '';
        }
        currentAssistantEl.textContent += msg.text;
        messagesEl.scrollTop = messagesEl.scrollHeight;
        break;
      case 'sources':
        if (currentAssistantEl && msg.documents && msg.documents.length > 0) {
          const details = document.createElement('details');
          details.className = 'sources';
          const summary = document.createElement('summary');
          summary.textContent = `${msg.documents.length} source${msg.documents.length > 1 ? 's' : ''}`;
          details.appendChild(summary);
          const list = document.createElement('ul');
          for (const doc of msg.documents) {
            const li = document.createElement('li');
            li.textContent = doc.title;
            list.appendChild(li);
          }
          details.appendChild(list);
          currentAssistantEl.appendChild(details);
        }
        break;
      case 'done':
        currentAssistantEl = null;
        setSending(false);
        input.focus();
        break;
      default:
        break;
    }
  });

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || ws.readyState !== WebSocket.OPEN) return;
    addMessage('user', text);
    currentAssistantEl = addMessage('assistant', 'Thinking...');
    currentAssistantEl.classList.add('typing');
    ws.send(JSON.stringify({ type: 'user_message', text }));
    input.value = '';
    setSending(true);
  });

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
})();
