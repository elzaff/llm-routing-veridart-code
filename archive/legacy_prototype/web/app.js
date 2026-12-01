const $ = (selector) => document.querySelector(selector);
const state = { models: [], lastRoute: null, toastTimer: null };
const numberFormat = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 2 });

const labels = {
  adaptive: 'Router adaptif',
  cheapest: 'Model termurah',
  best_single: 'Model terbaik tunggal',
  mean_score: 'Skor preferensi rata-rata',
  total_cost: 'Total biaya relatif',
  mean_cost: 'Biaya rata-rata',
  cost_savings_pct: 'Penghematan biaya',
  quality_retention_pct: 'Retensi preferensi',
  selected_model_counts: 'Frekuensi model terpilih',
  n_queries: 'Jumlah prompt',
  coverage: 'Cakupan evaluasi',
  oracle: 'Oracle · batas atas',
};

function displayLabel(value) {
  const key = String(value ?? '');
  return labels[key] || key.replaceAll('_', ' ');
}

function asNumber(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function asPercent(value) {
  const number = asNumber(value);
  if (number === null) return null;
  if (number >= 0 && number <= 1) return number * 100;
  return number;
}

function normalizedBar(value) {
  const percent = asPercent(value);
  if (percent !== null) return Math.max(0, Math.min(100, percent));
  const number = asNumber(value);
  if (number === null) return 0;
  return Math.max(0, Math.min(100, number * 10));
}

function formatNumber(value, digits = 2) {
  const number = asNumber(value);
  return number === null ? '—' : new Intl.NumberFormat('id-ID', { maximumFractionDigits: digits }).format(number);
}

function formatPercent(value) {
  const number = asNumber(value);
  if (number === null) return '—';
  return `${formatNumber(asPercent(number), 1)}%`;
}

function create(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined && text !== null) element.textContent = String(text);
  return element;
}

async function requestJSON(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
  });
  let payload;
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  if (!response.ok) {
    const message = payload.error || payload.detail || payload.message || `Permintaan gagal (${response.status})`;
    throw new Error(message);
  }
  if (payload.error) throw new Error(payload.error);
  return payload;
}

function setAPIStatus(status, text) {
  const pill = $('#api-status');
  pill.dataset.state = status;
  $('#api-status-text').textContent = text;
}

function showAlert(message) {
  const alert = $('#api-alert');
  alert.textContent = message;
  alert.classList.remove('hidden');
}

function hideAlert() {
  $('#api-alert').classList.add('hidden');
}

function showToast(message, kind = 'error') {
  const toast = $('#toast');
  toast.textContent = message;
  toast.classList.toggle('success', kind === 'success');
  toast.classList.add('show');
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => toast.classList.remove('show'), 4200);
}

function normalizeModel(model = {}) {
  return {
    modelKey: String(model.model_key || ''),
    modelId: String(model.model_id || model.id || model.name || 'unknown-model'),
    label: String(model.label || model.display_name || model.model_id || model.id || 'Model'),
    relativeCost: asNumber(model.relative_cost ?? model.cost) ?? 1,
    capability: asNumber(model.capability ?? model.predicted_success ?? model.score),
    calibrated: Boolean(model.calibrated),
  };
}

function modelById(modelId) {
  const id = String(modelId || '');
  return state.models.find((model) => model.modelId === id || model.label === id);
}

function renderModels(models) {
  const host = $('#model-list');
  host.replaceChildren();
  state.models = (Array.isArray(models) ? models : []).map(normalizeModel);
  const modelChoice = $('#model-choice');
  const previousChoice = modelChoice.value || 'auto';
  modelChoice.replaceChildren();
  const autoOption = create('option', '', 'Router adaptif · otomatis');
  autoOption.value = 'auto';
  modelChoice.append(autoOption);
  state.models.forEach((model) => {
    if (!model.modelKey) return;
    const option = create('option', '', `${model.label} · langsung`);
    option.value = model.modelKey;
    modelChoice.append(option);
  });
  modelChoice.value = [...modelChoice.options].some((option) => option.value === previousChoice) ? previousChoice : 'auto';
  $('#model-count').textContent = String(state.models.length || '—');
  $('#model-subtitle').textContent = state.models.length
    ? `${state.models.length} kandidat siap untuk eksperimen`
    : 'Daftar model belum tersedia dari API';
  updateModelChoiceHint();

  if (!state.models.length) {
    host.append(create('div', 'score-empty', 'API belum mengirim daftar model. Periksa konfigurasi backend Modal.'));
    return;
  }

  state.models.forEach((model, index) => {
    const row = create('div', 'model-row');
    const avatar = create('span', 'model-avatar', `0${index + 1}`);
    const info = create('div', 'model-info');
    info.append(create('div', 'model-name', model.label));
    info.append(create('div', 'model-id', model.modelId));
    const meta = create('div', 'model-capability');
    const capabilityText = model.calibrated
      ? `Rata-rata judge ${formatPercent(model.capability)}`
      : 'Prior heuristik · belum kalibrasi';
    meta.append(create('span', '', capabilityText));
    meta.append(create('small', '', `Biaya ${formatNumber(model.relativeCost)}×`));
    row.append(avatar, info, meta);
    host.append(row);
  });
}

function updateSlider(input, output, formatter) {
  const value = Number(input.value);
  const min = Number(input.min);
  const max = Number(input.max);
  const progress = ((value - min) / (max - min)) * 100;
  input.style.setProperty('--range-progress', `${progress}%`);
  output.textContent = formatter(value);
}

function updatePromptCount() {
  const count = $('#prompt').value.length;
  $('#prompt-count').textContent = `${numberFormat.format(count)} / 12.000 karakter`;
}

function requestBody() {
  const modelKey = $('#model-choice').value;
  return {
    prompt: $('#prompt').value.trim(),
    strategy: 'adaptive',
    model_key: modelKey === 'auto' ? null : modelKey,
    threshold: Number($('#threshold').value),
    max_tokens: Number($('#max-tokens').value),
    temperature: Number($('#temperature').value),
  };
}

function validatePrompt() {
  const prompt = $('#prompt').value.trim();
  if (!prompt) {
    $('#prompt').focus();
    showToast('Isi prompt dulu sebelum menjalankan eksperimen.');
    return false;
  }
  if (prompt.length > 12000) {
    showToast('Prompt terlalu panjang. Maksimum 12.000 karakter.');
    return false;
  }
  return true;
}

function setButtonsBusy(buttonIds, busy, loadingLabel) {
  buttonIds.forEach((id) => {
    const button = $(id);
    button.disabled = busy;
    button.setAttribute('aria-busy', busy ? 'true' : 'false');
    const label = button.querySelector('.button-label');
    if (label) {
      if (busy) {
        button.dataset.originalLabel = label.textContent;
        label.textContent = loadingLabel;
      } else if (button.dataset.originalLabel) {
        label.textContent = button.dataset.originalLabel;
        delete button.dataset.originalLabel;
      }
    }
  });
}

function shortPrompt(prompt) {
  const clean = String(prompt || '').replace(/\s+/g, ' ').trim();
  return clean.length > 40 ? `${clean.slice(0, 38)}…` : clean || 'Prompt';
}

function renderDecision(payload, prompt) {
  const route = payload.route || {};
  const inference = payload.inference || {};
  state.lastRoute = payload;
  $('#decision-empty').classList.add('hidden');
  $('#decision-content').classList.remove('hidden');

  $('#flow-query').textContent = shortPrompt(prompt);
  $('#flow-query-meta').textContent = `${prompt.trim().length} karakter`;
  const manual = route.strategy === 'manual';
  const difficulty = asNumber(route.difficulty_score);
  $('#flow-mode').textContent = manual ? 'MANUAL' : route.calibrated ? 'TERKALIBRASI' : 'HEURISTIK';
  const selectedScore = (route.scores || []).find((row) => String(row.model_id) === String(route.selected_model_id))?.predicted_success;
  $('#flow-difficulty').textContent = route.calibrated
    ? `Skor ${formatPercent(selectedScore)}`
    : difficulty === null ? 'Kesulitan —' : `Kesulitan ${formatPercent(difficulty)}`;
  $('#flow-threshold').textContent = manual
    ? 'Ambang dilewati'
    : `Ambang ${formatPercent(route.threshold ?? requestBody().threshold)}`;

  const selectedId = route.selected_model_id || route.selected_model || '';
  const selectedModel = modelById(selectedId);
  const selectedLabel = selectedModel?.label || route.selected_model || selectedId || 'Tidak ada model';
  $('#flow-model').textContent = selectedLabel;
  $('#flow-model').title = selectedId;
  $('#flow-model-meta').textContent = manual
    ? 'Dipilih dari dropdown'
    : route.calibrated ? 'TF-IDF + Ridge · skor judge' : 'Router heuristik awal';
  $('#route-reason').textContent = route.reason || (manual
    ? 'Model dipilih langsung dari dropdown.'
    : 'Router memilih model berdasarkan estimasi cocok dan biaya relatif.');

  renderScores(route.scores || [], selectedId, route.threshold ?? requestBody().threshold, manual);
  $('#answer-model').textContent = selectedLabel;
  $('#answer-model').title = selectedId;
  const meta = [];
  if (asNumber(inference.latency_seconds) !== null) meta.push(`${formatNumber(inference.latency_seconds, 2)} dtk`);
  if (inference.cold_start === true) meta.push('cold start');
  else if (inference.cold_start === false) meta.push('warm');
  $('#inference-meta').textContent = meta.join(' · ');
  const answer = String(inference.answer || '').trim();
  const answerHost = $('#answer-text');
  answerHost.replaceChildren();
  answerHost.append(answer ? document.createTextNode(answer) : create('span', 'answer-placeholder', 'Model tidak mengembalikan teks jawaban.'));
}

function renderScores(scores, selectedId, threshold, manual = false) {
  const host = $('#score-list');
  host.replaceChildren();
  const scoreRows = Array.isArray(scores) ? scores : [];
  $('#score-count').textContent = `${scoreRows.length} MODEL`;
  if (!scoreRows.length) {
    host.append(create('div', 'score-empty', 'API belum mengirim rincian skor kandidat untuk keputusan ini.'));
    return;
  }

  const maxCost = Math.max(1, ...scoreRows.map((score) => asNumber(score.relative_cost) ?? 0));
  scoreRows.forEach((entry) => {
    const model = modelById(entry.model_id);
    const isSelected = String(entry.model_id) === String(selectedId);
    const row = create('div', `score-row${isSelected ? ' is-selected' : ''}`);
    const name = create('div', 'score-model');
    name.append(create('strong', '', entry.label || model?.label || entry.model_id || 'Model'));
    name.append(create('small', '', entry.model_id || ''));

    const capability = asNumber(entry.predicted_success);
    const capabilityCell = create('div', 'bar-cell');
    const capabilityLabel = create('div', 'bar-label');
    capabilityLabel.append(create('span', '', 'Skor judge'), create('b', '', formatPercent(capability)));
    const capabilityTrack = create('div', 'bar-track');
    const capabilityFill = create('div', 'bar-fill');
    capabilityFill.style.width = `${normalizedBar(capability)}%`;
    capabilityTrack.append(capabilityFill);
    capabilityCell.append(capabilityLabel, capabilityTrack);

    const cost = asNumber(entry.relative_cost);
    const costCell = create('div', 'bar-cell');
    const costLabel = create('div', 'bar-label');
    costLabel.append(create('span', '', 'Biaya relatif'), create('b', '', cost === null ? '—' : `${formatNumber(cost)}×`));
    const costTrack = create('div', 'bar-track');
    const costFill = create('div', 'bar-fill cost-fill');
    costFill.style.width = `${cost === null ? 0 : Math.max(4, (cost / maxCost) * 100)}%`;
    costTrack.append(costFill);
    costCell.append(costLabel, costTrack);

    const badgeText = isSelected ? 'DIPILIH' : manual ? 'TIDAK DIPILIH' : entry.eligible ? 'LAYAK' : 'DI BAWAH';
    const badgeKind = isSelected ? 'selected' : !manual && entry.eligible ? 'eligible' : 'ineligible';
    const badge = create('span', `score-badge ${badgeKind}`, badgeText);
    const accessibleThreshold = asNumber(threshold);
    if (!manual && accessibleThreshold !== null) badge.title = `Ambang estimasi cocok: ${formatPercent(accessibleThreshold)}`;
    row.append(name, capabilityCell, costCell, badge);
    host.append(row);
  });
}

function renderInferenceError(message) {
  $('#decision-empty').classList.add('hidden');
  $('#decision-content').classList.remove('hidden');
  $('#answer-model').textContent = 'Inferensi gagal';
  $('#inference-meta').textContent = '';
  const answer = $('#answer-text');
  answer.replaceChildren(create('span', 'answer-error', message));
}

async function runRouting() {
  if (!validatePrompt()) return;
  hideAlert();
  const body = requestBody();
  setButtonsBusy(['#route-button'], true, body.model_key ? 'Menjalankan model...' : 'Menjalankan di Modal...');
  $('#decision-empty').classList.add('hidden');
  $('#decision-content').classList.remove('hidden');
  $('#answer-model').textContent = 'Menghubungkan ke Modal';
  $('#inference-meta').textContent = '';
  $('#answer-text').replaceChildren(create('span', 'answer-placeholder', body.model_key
    ? 'Memuat model pilihan, lalu membuat jawaban…'
    : 'Menghitung estimasi routing, lalu membuat jawaban…'));
  try {
    const payload = await requestJSON('/api/route', { method: 'POST', body: JSON.stringify(body) });
    renderDecision(payload, body.prompt);
    showToast(body.model_key ? 'Inferensi model selesai.' : 'Routing dan inferensi selesai.', 'success');
  } catch (error) {
    renderInferenceError(error.message || 'Permintaan routing gagal.');
    showToast(error.message || 'Permintaan routing gagal.');
  } finally {
    setButtonsBusy(['#route-button'], false);
  }
}

function metricText(key, value) {
  const lower = key.toLowerCase();
  if (typeof value === 'number') {
    if (lower.includes('pct') || lower.includes('percent') || lower.includes('retention') || lower.includes('savings')) return formatPercent(value);
    if (lower.includes('latency') || lower.includes('seconds')) return `${formatNumber(value)} dtk`;
    return formatNumber(value, 3);
  }
  if (typeof value === 'boolean') return value ? 'Ya' : 'Tidak';
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function renderMetricTable(rows) {
  const wrapper = create('div', 'metric-table-wrap');
  const table = create('table', 'metric-table');
  const columns = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const head = document.createElement('thead');
  const headerRow = document.createElement('tr');
  columns.forEach((column) => headerRow.append(create('th', '', displayLabel(column))));
  head.append(headerRow);
  const body = document.createElement('tbody');
  rows.forEach((row) => {
    const tableRow = document.createElement('tr');
    columns.forEach((column) => {
      const cell = document.createElement('td');
      cell.textContent = metricText(column, row[column]);
      tableRow.append(cell);
    });
    body.append(tableRow);
  });
  table.append(head, body);
  wrapper.append(table);
  return wrapper;
}

function renderMetrics(payload) {
  const host = $('#benchmark-results');
  host.replaceChildren();
  host.classList.remove('hidden');
  $('#benchmark-empty').classList.add('hidden');
  const metrics = payload.metrics ?? payload.results ?? payload;

  if (Array.isArray(metrics)) {
    if (metrics.length && metrics.every((row) => row && typeof row === 'object')) host.append(renderMetricTable(metrics));
    else metrics.forEach((value, index) => host.append(metricCard(String(index + 1), value)));
    return;
  }

  if (!metrics || typeof metrics !== 'object') {
    host.append(metricCard('Hasil evaluasi', metrics));
    return;
  }

  const nestedRows = Object.entries(metrics).filter(([, value]) => value && typeof value === 'object' && !Array.isArray(value));
  const scalarEntries = Object.entries(metrics).filter(([, value]) => value === null || typeof value !== 'object');
  if (nestedRows.length && !scalarEntries.length) {
    const rows = nestedRows.map(([name, value]) => ({ strategi: displayLabel(name), ...value }));
    host.append(renderMetricTable(rows));
    return;
  }
  scalarEntries.forEach(([key, value]) => host.append(metricCard(key, value)));
  nestedRows.forEach(([key, value]) => host.append(metricCard(key, value)));
  if (!host.childElementCount) host.append(metricCard('Hasil evaluasi', metrics));
}

function metricCard(key, value) {
  const card = create('div', 'metric-card');
  card.append(create('span', 'metric-label', displayLabel(key)));
  card.append(create('strong', 'metric-value', metricText(key, value)));
  if (key === 'quality_retention_pct') card.append(create('small', 'metric-sub', 'Dibanding baseline model tunggal terbaik'));
  return card;
}

async function runEvaluation() {
  const button = $('#evaluate-button');
  button.disabled = true;
  button.setAttribute('aria-busy', 'true');
  const label = button.querySelector('.button-label');
  const originalLabel = label.textContent;
  label.textContent = 'Menghitung benchmark...';
  const host = $('#benchmark-results');
  host.classList.remove('hidden');
  host.replaceChildren();
  const loading = create('div', 'benchmark-spinner');
  loading.append(create('span', 'spinner'), create('span', '', 'Mengevaluasi strategi di data benchmark…'));
  host.append(loading);
  $('#benchmark-empty').classList.add('hidden');
  try {
    const payload = await requestJSON('/api/evaluate', {
      method: 'POST',
      body: JSON.stringify({ threshold: Number($('#threshold').value) }),
    });
    renderMetrics(payload);
    showToast('Evaluasi benchmark selesai.', 'success');
  } catch (error) {
    host.replaceChildren(create('div', 'score-empty', error.message || 'Evaluasi benchmark gagal.'));
    showToast(error.message || 'Evaluasi benchmark gagal.');
  } finally {
    label.textContent = originalLabel;
    button.disabled = false;
    button.setAttribute('aria-busy', 'false');
  }
}

function setCalibrationProgress(job) {
  const wrap = $('#calibration-progress-wrap');
  wrap.classList.remove('hidden');
  $('#calibration-empty').classList.add('hidden');
  $('#calibration-results').classList.add('hidden');
  const total = Math.max(0, Number(job.total) || 0);
  const completed = Math.max(0, Number(job.completed) || 0);
  const percent = total ? Math.min(100, (completed / total) * 100) : 0;
  $('#calibration-progress-bar').style.width = `${percent}%`;
  $('#calibration-count').textContent = `${numberFormat.format(completed)} / ${numberFormat.format(total)}`;
  $('#calibration-phase').textContent = job.phase === 'judging'
    ? 'Judge Qwen3.8-27B · A100'
    : job.phase === 'inference' ? 'Inferensi kandidat · L4' : 'Menyiapkan kalibrasi';
  $('#calibration-message').textContent = job.error || job.message || 'Menjalankan kalibrasi...';
}

function renderCalibrationResult(result) {
  $('#calibration-progress-wrap').classList.add('hidden');
  $('#calibration-empty').classList.add('hidden');
  const host = $('#calibration-results');
  host.classList.remove('hidden');

  const summary = $('#calibration-summary');
  summary.replaceChildren();
  summary.append(create('strong', '', `${result.n_prompts} prompt · ${result.train_prompts} latih · ${result.test_prompts} uji`));
  summary.append(create('div', '', `${result.judge_model} · cache ${result.signature}`));
  summary.append(create('div', '', result.source || ''));

  const cards = $('#calibration-model-scores');
  cards.replaceChildren();
  (result.model_scores || []).forEach((model) => {
    const card = create('div', 'calibration-model-card');
    card.append(create('strong', '', model.label));
    card.append(create('span', '', `Rata-rata ${formatPercent(model.mean_score)}`));
    card.append(create('span', '', `Latih ${formatPercent(model.train_score)} · uji ${formatPercent(model.test_score)}`));
    if (asNumber(model.mean_request_seconds) !== null) card.append(create('span', '', `Wall time ${formatNumber(model.mean_request_seconds)} dtk`));
    cards.append(card);
  });

  const metrics = $('#calibration-metrics');
  metrics.replaceChildren();
  if (Array.isArray(result.metrics) && result.metrics.length) {
    const rows = result.metrics.map((row) => ({ strategi: displayLabel(row.method), ...row }));
    metrics.append(renderMetricTable(rows));
  }
  metrics.append(create('p', 'calibration-summary', result.cost_note || ''));
  metrics.append(create('p', 'calibration-summary', result.quality_note || ''));
}

async function pollCalibration(jobId) {
  while (true) {
    const statePayload = await requestJSON(`/api/calibration/status?job_id=${encodeURIComponent(jobId)}`);
    const job = statePayload.job || {};
    if (job.job_id !== jobId) throw new Error('Status job kalibrasi berubah; muat ulang panel kalibrasi.');
    if (job.status === 'complete' && job.result) return job.result;
    if (job.status === 'failed') throw new Error(job.error || job.message || 'Kalibrasi gagal.');
    setCalibrationProgress(job);
    await new Promise((resolve) => setTimeout(resolve, 2200));
  }
}

async function watchCalibration(jobId) {
  const button = $('#calibrate-button');
  const label = button.querySelector('.button-label');
  button.disabled = true;
  button.setAttribute('aria-busy', 'true');
  label.textContent = 'Menjalankan kalibrasi...';
  try {
    const result = await pollCalibration(jobId);
    renderCalibrationResult(result);
    await loadHealth();
    showToast('Router terkalibrasi; skor tersimpan dan dipakai oleh routing live.', 'success');
  } catch (error) {
    $('#calibration-message').textContent = error.message || 'Kalibrasi gagal.';
    showToast(error.message || 'Kalibrasi gagal.');
  } finally {
    label.textContent = 'Kalibrasi router';
    button.disabled = false;
    button.setAttribute('aria-busy', 'false');
  }
}

async function runCalibration() {
  const button = $('#calibrate-button');
  const label = button.querySelector('.button-label');
  button.disabled = true;
  button.setAttribute('aria-busy', 'true');
  label.textContent = 'Menjalankan kalibrasi...';
  hideAlert();
  $('#calibration-results').classList.add('hidden');
  setCalibrationProgress({ phase: 'preparing', completed: 0, total: Number($('#calibration-size').value), message: 'Menghubungkan backend dan memeriksa cache...' });
  try {
    const started = await requestJSON('/api/calibration/start', {
      method: 'POST',
      body: JSON.stringify({
        prompt_count: Number($('#calibration-size').value),
        threshold: Number($('#threshold').value),
      }),
    });
    await watchCalibration(started.job_id);
  } catch (error) {
    $('#calibration-message').textContent = error.message || 'Kalibrasi gagal.';
    showToast(error.message || 'Kalibrasi gagal.');
  } finally {
    label.textContent = 'Kalibrasi router';
    button.disabled = false;
    button.setAttribute('aria-busy', 'false');
  }
}

async function loadCalibrationState() {
  try {
    const payload = await requestJSON('/api/calibration/status');
    const job = payload.job || {};
    if (job.status === 'complete' && job.result) renderCalibrationResult(job.result);
    else if ((job.status === 'running' || job.status === 'queued') && job.job_id) {
      setCalibrationProgress(job);
      void watchCalibration(job.job_id);
    }
    else if (payload.cache?.ready) {
      $('#calibration-empty').querySelector('strong').textContent = `Cache siap · ${payload.cache.scored_prompts} prompt`;
      $('#calibration-empty').querySelector('p').textContent = `${payload.cache.train_prompts} latih, ${payload.cache.test_prompts} uji. Jalankan ukuran yang sama untuk menghitung ulang metrik tanpa inference baru.`;
    }
  } catch {
    // Health status already reports backend connectivity.
  }
}

function updateModelChoiceHint() {
  const selected = $('#model-choice').value;
  const manual = selected !== 'auto';
  const model = state.models.find((candidate) => candidate.modelKey === selected);
  $('#model-choice-hint').textContent = manual
    ? `Memanggil ${model?.label || 'model pilihan'} langsung; router dan ambang dilewati.`
    : 'Router adaptif memilih model termurah yang melewati estimasi cocok.';
  $('#threshold').disabled = manual;
  $('#threshold-hint').textContent = manual
    ? 'Tidak digunakan saat memilih model langsung.'
    : 'Pilih model termurah dengan skor judge prediksi di atas ambang; bukan probabilitas akurasi.';
  $('#route-button .button-label').textContent = manual ? 'Jalankan inferensi' : 'Jalankan routing';
}

async function loadHealth() {
  setAPIStatus('checking', 'Mengecek API');
  try {
    const health = await requestJSON('/api/health');
    if (health.status && health.status !== 'ok' && health.status !== 'healthy') throw new Error(health.message || 'Backend belum siap.');
    setAPIStatus('online', 'API terhubung');
    renderModels(health.models || []);
    const calibration = health.calibration || {};
    $('#calibration-status-note').textContent = calibration.ready
      ? `Router memakai skor judge Qwen3.8 dari ${calibration.train_prompts} prompt latih; skor adalah preferensi judge, bukan probabilitas benar.`
      : calibration.scored_prompts
        ? `Cache berisi ${calibration.scored_prompts} prompt yang sudah dinilai. Lanjutkan kalibrasi untuk melengkapi data latih dan uji.`
        : 'Router belum terkalibrasi. Skor awal hanya heuristik prompt; jalankan kalibrasi di bawah untuk belajar dari jawaban kandidat yang dinilai Qwen3.8.';
    hideAlert();
  } catch (error) {
    setAPIStatus('offline', 'API belum siap');
    renderModels([]);
    showAlert(`Backend belum bisa dihubungi: ${error.message || 'koneksi gagal'}. Pastikan server lokal berjalan, lalu muat ulang halaman.`);
  }
}

$('#prompt').addEventListener('input', updatePromptCount);
$('#threshold').addEventListener('input', () => updateSlider($('#threshold'), $('#threshold-value'), (value) => formatNumber(value, 2)));
$('#max-tokens').addEventListener('input', () => updateSlider($('#max-tokens'), $('#tokens-value'), (value) => `${numberFormat.format(value)} token`));
$('#temperature').addEventListener('input', () => updateSlider($('#temperature'), $('#temperature-value'), (value) => formatNumber(value, 2)));
$('#model-choice').addEventListener('change', updateModelChoiceHint);
$('#route-button').addEventListener('click', runRouting);
$('#evaluate-button').addEventListener('click', runEvaluation);
$('#calibrate-button').addEventListener('click', runCalibration);

updatePromptCount();
updateSlider($('#threshold'), $('#threshold-value'), (value) => formatNumber(value, 2));
updateSlider($('#max-tokens'), $('#tokens-value'), (value) => `${numberFormat.format(value)} token`);
updateSlider($('#temperature'), $('#temperature-value'), (value) => formatNumber(value, 2));
updateModelChoiceHint();
loadHealth();
loadCalibrationState();
