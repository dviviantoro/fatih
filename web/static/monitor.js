(() => {
  const HISTORY = 300; // up to 5 minutes of history at the default 1s refresh
  const el = (id) => document.getElementById(id);
  const cpuHist = [];
  const gpuHist = [];
  const vddInHist = [];
  /// One history array per detail metric (CPU core, power rail, thermal
  /// zone, process RSS/CPU, ...), keyed by a stable id. Persists for the
  /// life of the page — a rail/zone/process only ever grows this Map by a
  /// few entries, so a long-open tab costs nothing meaningful.
  const histories = new Map();
  let timer = null;
  let lastTimestamp = 0;
  let refreshMs = 1000;

  const fmt = (n, digits = 0) =>
    n === null || n === undefined || Number.isNaN(n) ? '–' : Number(n).toFixed(digits);

  /** Bars and chips go amber past 75% and red past 90% — the same thresholds
   *  everywhere so a glance at any card means the same thing. */
  function severity(pct) {
    if (pct >= 90) return 'hot';
    if (pct >= 75) return 'warn';
    return '';
  }

  function pctColor(pct) {
    const s = severity(pct);
    return s === 'hot' ? 'var(--danger)' : s === 'warn' ? 'var(--warning)' : 'var(--accent)';
  }

  /** The Orin throttles in the 80s — same thresholds as the temperature chips. */
  function tempColor(c) {
    if (c >= 80) return 'var(--danger)';
    if (c >= 70) return 'var(--warning)';
    return 'var(--accent)';
  }

  function setBar(barEl, pct) {
    const clamped = Math.max(0, Math.min(100, pct || 0));
    barEl.className = `bar ${severity(clamped)}`.trim();
    barEl.firstElementChild.style.width = `${clamped}%`;
  }

  /** Draws a filled-area sparkline scaled 0-100 (for percentages). */
  function drawSpark(svg, values) {
    const w = 100;
    const h = 100;
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    if (values.length < 2) {
      svg.innerHTML = '';
      return;
    }
    // Span the full width from the samples we actually have, rather than
    // reserving room for a full `HISTORY` window — otherwise a freshly
    // opened page draws a blip in the right-hand 5% until the buffer fills,
    // which reads as a broken graph rather than a short history.
    const step = w / (values.length - 1);
    const pts = values.map((v, i) => {
      const x = i * step;
      const y = h - Math.max(0, Math.min(100, v)) * (h / 100);
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    });
    const line = `M${pts.join(' L')}`;
    const area = `${line} L${w},${h} L${pts[0].split(',')[0]},${h} Z`;
    const latest = values[values.length - 1];
    const stroke = pctColor(latest);
    svg.innerHTML =
      `<path d="${area}" fill="${stroke}" opacity="0.12"/>` +
      `<path d="${line}" fill="none" stroke="${stroke}" stroke-width="1.6" ` +
      `vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>`;
  }

  /** Draws a filled-area sparkline auto-scaled to the series' own min/max —
   *  for metrics with no fixed 0-100 range (MB, watts, °C). A flat series
   *  (span = 0) draws a centered flat line instead of collapsing to the
   *  bottom edge. */
  function drawAutoSpark(svg, values, colorFn) {
    const w = 100;
    const h = 100;
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    if (values.length < 2) {
      svg.innerHTML = '';
      return;
    }
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min;
    const step = w / (values.length - 1);
    const pts = values.map((v, i) => {
      const x = i * step;
      const y = span === 0 ? h / 2 : h - ((v - min) / span) * h;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    });
    const line = `M${pts.join(' L')}`;
    const area = `${line} L${w},${h} L${pts[0].split(',')[0]},${h} Z`;
    const latest = values[values.length - 1];
    const stroke = colorFn ? colorFn(latest) : 'var(--accent)';
    svg.innerHTML =
      `<path d="${area}" fill="${stroke}" opacity="0.12"/>` +
      `<path d="${line}" fill="none" stroke="${stroke}" stroke-width="1.6" ` +
      `vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>`;
  }

  function statsLine(values, digits, unit) {
    if (!values.length) return '';
    const min = Math.min(...values);
    const max = Math.max(...values);
    const avg = values.reduce((a, b) => a + b, 0) / values.length;
    return `min ${fmt(min, digits)}${unit} · avg ${fmt(avg, digits)}${unit} · max ${fmt(max, digits)}${unit}`;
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

  // ---- Generic per-parameter detail cards (CPU cores, power rails,
  // thermal zones, process RSS/CPU) — one small history card per metric,
  // created lazily and updated in place so the grid doesn't get rebuilt
  // every second. ----

  function ensureMetricCard(container, key, label, unit) {
    let card = container.querySelector(`[data-key="${CSS.escape(key)}"]`);
    if (card) return card;
    card = document.createElement('div');
    card.className = 'card metric-card';
    card.dataset.key = key;
    card.innerHTML =
      '<div class="metric-head"><span class="metric-name"></span>' +
      '<span class="metric-now">–<span class="unit"></span></span></div>' +
      '<svg class="metric-spark" preserveAspectRatio="none"></svg>' +
      '<div class="metric-stats">' +
      '<span>min <b class="m-min">–</b></span>' +
      '<span>avg <b class="m-avg">–</b></span>' +
      '<span>max <b class="m-max">–</b></span>' +
      '</div>';
    card.querySelector('.metric-name').textContent = label;
    card.querySelector('.unit').textContent = ` ${unit}`;
    container.appendChild(card);
    return card;
  }

  function clearEmptyNote(container) {
    const note = container.querySelector('.empty-note');
    if (note) note.remove();
  }

  function showEmptyNote(container, message) {
    if (container.children.length === 0) {
      container.innerHTML = `<div class="empty-note">${message}</div>`;
    }
  }

  /** Pushes `value` into `key`'s history, then updates (or creates) its card:
   *  current value, auto-scaled sparkline, and min/avg/max over the window. */
  function updateMetric(container, key, label, unit, value, decimals, colorFn) {
    if (value === null || value === undefined || Number.isNaN(value)) return;
    clearEmptyNote(container);
    let hist = histories.get(key);
    if (!hist) {
      hist = [];
      histories.set(key, hist);
    }
    hist.push(value);
    if (hist.length > HISTORY) hist.shift();

    const card = ensureMetricCard(container, key, label, unit);
    card.querySelector('.metric-now').firstChild.nodeValue = fmt(value, decimals);
    drawAutoSpark(card.querySelector('.metric-spark'), hist, colorFn);
    const min = Math.min(...hist);
    const max = Math.max(...hist);
    const avg = hist.reduce((a, b) => a + b, 0) / hist.length;
    card.querySelector('.m-min').textContent = fmt(min, decimals);
    card.querySelector('.m-avg').textContent = fmt(avg, decimals);
    card.querySelector('.m-max').textContent = fmt(max, decimals);
  }

  function renderCoreDetail(perCore) {
    const grid = el('core-detail-grid');
    if (!perCore.length) {
      showEmptyNote(grid, 'No per-core data exposed by this kernel.');
      return;
    }
    perCore.forEach((pct, i) => updateMetric(grid, `core-${i}`, `Core ${i}`, '%', pct, 0, pctColor));
  }

  function renderMemoryDetail(m) {
    const grid = el('memory-detail-grid');
    updateMetric(grid, 'mem-used', 'Used', 'MB', m.used_mb, 0, null);
    updateMetric(grid, 'mem-avail', 'Available', 'MB', m.available_mb, 0, null);
    if (m.swap_total_mb) {
      updateMetric(grid, 'swap-used', 'Swap used', 'MB', m.swap_used_mb, 0, null);
    }
  }

  function renderPowerDetail(rails) {
    const grid = el('power-detail-grid');
    if (!rails.length) {
      showEmptyNote(grid, 'No INA3221 power rails exposed by this kernel.');
      return;
    }
    for (const r of rails) {
      updateMetric(grid, `rail-${r.name}`, r.name, 'W', r.milliwatts / 1000, 2, null);
    }
  }

  function renderThermalDetail(zones) {
    const grid = el('thermal-detail-grid');
    if (!zones.length) {
      showEmptyNote(grid, 'No thermal zones exposed by this kernel.');
      return;
    }
    for (const t of zones) {
      updateMetric(grid, `zone-${t.name}`, t.name, '°C', t.celsius, 1, tempColor);
    }
  }

  function renderProcessDetail(procs) {
    const grid = el('process-detail-grid');
    if (!procs.length) {
      showEmptyNote(grid, 'No processes reporting yet.');
      return;
    }
    for (const p of procs) {
      updateMetric(grid, `proc-${p.name}-rss`, `${p.name} RSS`, 'MB', p.rss_mb, 0, null);
      updateMetric(grid, `proc-${p.name}-cpu`, `${p.name} CPU`, '%', p.cpu_percent, 0, pctColor);
    }
  }

  function render(s) {
    // ---- CPU ----
    cpuHist.push(s.cpu.percent);
    if (cpuHist.length > HISTORY) cpuHist.shift();
    el('cpu-pct').textContent = fmt(s.cpu.percent);
    drawSpark(el('cpu-spark'), cpuHist);
    el('cpu-stats').textContent = statsLine(cpuHist, 0, '%');
    renderCores(s.cpu.per_core || []);
    renderCoreDetail(s.cpu.per_core || []);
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
      el('gpu-stats').textContent = '';
    } else {
      gpuHist.push(gpuPct);
      if (gpuHist.length > HISTORY) gpuHist.shift();
      el('gpu-pct').textContent = fmt(gpuPct);
      drawSpark(el('gpu-spark'), gpuHist);
      el('gpu-stats').textContent = statsLine(gpuHist, 0, '%');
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
    renderMemoryDetail(m);

    // ---- Power & temps ----
    const rails = s.power || [];
    const total = rails.find((r) => r.name === 'VDD_IN');
    if (total) {
      vddInHist.push(total.milliwatts / 1000);
      if (vddInHist.length > HISTORY) vddInHist.shift();
    }
    el('power-total').textContent = total ? fmt(total.milliwatts / 1000, 1) : '–';
    el('power-total-stats').textContent = vddInHist.length
      ? `${statsLine(vddInHist, 1, 'W')} · total board draw (VDD_IN)`
      : 'total board draw (VDD_IN)';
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
    renderPowerDetail(rails);
    renderThermalDetail(s.thermal || []);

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
    renderProcessDetail(procs);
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

  function updateHistoryWindowNote() {
    const totalSeconds = (HISTORY * refreshMs) / 1000;
    const label =
      totalSeconds >= 60 ? `~${(totalSeconds / 60).toFixed(1)} min` : `~${totalSeconds.toFixed(0)} s`;
    el('history-window-note').textContent = `${label} of samples at the current refresh rate`;
  }

  function schedule(ms) {
    if (timer) clearInterval(timer);
    timer = null;
    refreshMs = ms > 0 ? ms : refreshMs;
    updateHistoryWindowNote();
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
