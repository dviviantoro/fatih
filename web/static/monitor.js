(() => {
  const HISTORY = 60; // ~1 minute of sparkline at the default 1s refresh
  const el = (id) => document.getElementById(id);
  const cpuHist = [];
  const gpuHist = [];
  let timer = null;
  let lastTimestamp = 0;

  const fmt = (n, digits = 0) =>
    n === null || n === undefined || Number.isNaN(n) ? '–' : Number(n).toFixed(digits);

  /** Bars and chips go amber past 75% and red past 90% — the same thresholds
   *  everywhere so a glance at any card means the same thing. */
  function severity(pct) {
    if (pct >= 90) return 'hot';
    if (pct >= 75) return 'warn';
    return '';
  }

  function setBar(barEl, pct) {
    const clamped = Math.max(0, Math.min(100, pct || 0));
    barEl.className = `bar ${severity(clamped)}`.trim();
    barEl.firstElementChild.style.width = `${clamped}%`;
  }

  /** Draws a filled area sparkline scaled 0-100. */
  function drawSpark(svg, values) {
    const w = 100;
    const h = 100;
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    if (values.length < 2) {
      svg.innerHTML = '';
      return;
    }
    const step = w / (HISTORY - 1);
    const pts = values.map((v, i) => {
      // Right-align so the newest sample is always at the right edge.
      const x = w - (values.length - 1 - i) * step;
      const y = h - Math.max(0, Math.min(100, v)) * (h / 100);
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    });
    const line = `M${pts.join(' L')}`;
    const area = `${line} L${w},${h} L${pts[0].split(',')[0]},${h} Z`;
    const latest = values[values.length - 1];
    const stroke =
      latest >= 90 ? 'var(--danger)' : latest >= 75 ? 'var(--warning)' : 'var(--accent)';
    svg.innerHTML =
      `<path d="${area}" fill="${stroke}" opacity="0.12"/>` +
      `<path d="${line}" fill="none" stroke="${stroke}" stroke-width="1.6" ` +
      `vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>`;
  }

  function renderCores(perCore) {
    const host = el('cores');
    // Rebuild only when the core count changes; otherwise just update widths
    // so we're not re-creating DOM every second.
    if (host.children.length !== perCore.length) {
      host.innerHTML = perCore
        .map((_, i) => `<div class="core">c${i}<div class="bar"><span></span></div></div>`)
        .join('');
    }
    perCore.forEach((pct, i) => {
      const node = host.children[i];
      if (!node) return;
      node.firstChild.nodeValue = `c${i} ${fmt(pct)}%`;
      setBar(node.querySelector('.bar'), pct);
    });
  }

  function renderChips(host, items) {
    host.innerHTML = items
      .map((it) => `<span class="chip ${it.cls || ''}">${it.text}</span>`)
      .join('');
  }

  function render(s) {
    // ---- CPU ----
    cpuHist.push(s.cpu.percent);
    if (cpuHist.length > HISTORY) cpuHist.shift();
    el('cpu-pct').textContent = fmt(s.cpu.percent);
    drawSpark(el('cpu-spark'), cpuHist);
    renderCores(s.cpu.per_core || []);
    const freqs = s.cpu.freq_mhz || [];
    if (freqs.length) {
      const avg = freqs.reduce((a, b) => a + b, 0) / freqs.length;
      el('cpu-freq').textContent = `${freqs.length} cores · ${fmt(avg)} MHz`;
    }

    // ---- GPU ----
    const gpuPct = s.gpu.percent;
    if (gpuPct === null || gpuPct === undefined) {
      el('gpu-pct').textContent = '–';
      el('gpu-note').textContent = 'this kernel exposes no GPU load counter';
    } else {
      gpuHist.push(gpuPct);
      if (gpuHist.length > HISTORY) gpuHist.shift();
      el('gpu-pct').textContent = fmt(gpuPct);
      drawSpark(el('gpu-spark'), gpuHist);
      el('gpu-note').textContent =
        'LLM, ASR, TTS and embeddings all share this GPU — and its memory is the same pool as the CPU’s.';
    }
    if (s.gpu.freq_mhz) {
      el('gpu-freq').textContent = s.gpu.max_freq_mhz
        ? `${s.gpu.freq_mhz} / ${s.gpu.max_freq_mhz} MHz`
        : `${s.gpu.freq_mhz} MHz`;
    }

    // ---- Memory ----
    const m = s.memory;
    const memPct = m.total_mb ? (m.used_mb / m.total_mb) * 100 : 0;
    el('mem-used').textContent = fmt(m.used_mb);
    el('mem-total').textContent = `${fmt(m.total_mb)} MB total`;
    setBar(el('mem-bar'), memPct);
    el('mem-sub').textContent = `${fmt(memPct)}% used · ${fmt(m.available_mb)} MB available`;
    const swapPct = m.swap_total_mb ? (m.swap_used_mb / m.swap_total_mb) * 100 : 0;
    setBar(el('swap-bar'), swapPct);
    el('swap-sub').textContent = m.swap_total_mb
      ? `swap ${fmt(m.swap_used_mb)} / ${fmt(m.swap_total_mb)} MB`
      : 'no swap configured';

    // ---- Power & temps ----
    const rails = s.power || [];
    const total = rails.find((r) => r.name === 'VDD_IN');
    el('power-total').textContent = total ? fmt(total.milliwatts / 1000, 1) : '–';
    renderChips(
      el('power-chips'),
      rails
        .filter((r) => r.name !== 'VDD_IN')
        .map((r) => ({ text: `${r.name} ${fmt(r.milliwatts / 1000, 1)} W` })),
    );
    renderChips(
      el('temp-chips'),
      (s.thermal || []).map((t) => ({
        text: `${t.name} ${fmt(t.celsius, 1)}°C`,
        // The Orin throttles in the 80s; flag well before that.
        cls: t.celsius >= 80 ? 'hot' : t.celsius >= 70 ? 'warn' : '',
      })),
    );

    // ---- Processes ----
    const procs = s.processes || [];
    el('procs').innerHTML = procs.length
      ? procs
          .map(
            (p) =>
              `<tr><td class="name">${p.name}</td><td>${p.pid}</td>` +
              `<td class="num">${fmt(p.rss_mb)} MB</td>` +
              `<td class="num">${fmt(p.cpu_percent)}%</td></tr>`,
          )
          .join('')
      : '<tr><td colspan="4" class="stat-sub">no processes reporting</td></tr>';
    const totalRss = procs.reduce((a, p) => a + p.rss_mb, 0);
    const up = s.uptime_seconds || 0;
    const h = Math.floor(up / 3600);
    const min = Math.floor((up % 3600) / 60);
    el('proc-note').textContent =
      `${fmt(totalRss)} MB resident across ${procs.length} process${procs.length === 1 ? '' : 'es'}` +
      ` · server up ${h ? `${h}h ` : ''}${min}m` +
      ` · CPU is share of one core, so 200% means two full cores.`;
  }

  function setLive(ok, text) {
    el('live-dot').className = ok ? 'dot' : 'dot stale';
    el('live-text').textContent = text;
  }

  async function poll() {
    try {
      const res = await fetch('/api/system');
      if (!res.ok) throw new Error(res.statusText);
      const s = await res.json();
      if (!s.timestamp_ms) {
        setLive(true, 'waiting for the first sample…');
        return;
      }
      // The server samples once a second; if the snapshot stops advancing,
      // say so rather than showing a frozen number that looks live.
      if (s.timestamp_ms === lastTimestamp) {
        setLive(true, 'live · waiting for next sample');
      } else {
        lastTimestamp = s.timestamp_ms;
        setLive(true, `live · updated ${new Date(s.timestamp_ms).toLocaleTimeString()}`);
      }
      render(s);
    } catch (e) {
      setLive(false, `disconnected — is robot-server running? (${e.message})`);
    }
  }

  function schedule(ms) {
    if (timer) clearInterval(timer);
    timer = null;
    if (ms > 0) {
      poll();
      timer = setInterval(poll, ms);
    } else {
      setLive(false, 'paused');
    }
  }

  el('refresh').addEventListener('change', (e) => schedule(Number(e.target.value)));
  // Stop polling while the tab is hidden — on a phone this page would
  // otherwise keep waking the radio in the background for no benefit.
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (timer) clearInterval(timer);
      timer = null;
    } else {
      schedule(Number(el('refresh').value));
    }
  });

  schedule(1000);
})();
