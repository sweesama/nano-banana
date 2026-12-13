const fs = require('node:fs');
const path = require('node:path');
const { AUTO_LOCALE_STRINGS } = require('./auto-onboard-model.cjs');

const RANKING_START = '<!-- MODEL-RANKING:START -->';
const RANKING_END = '<!-- MODEL-RANKING:END -->';
const DIRECTORY_START = '<!-- MODEL-DIRECTORY:START -->';
const DIRECTORY_END = '<!-- MODEL-DIRECTORY:END -->';

const FIXED_LOCALE_STRINGS = {
  'Updated weekly': {
    ar: 'يُحدَّث أسبوعياً',
    es: 'Actualizado semanalmente',
  },
  'Live Leaderboard Snapshot': {
    ar: 'لقطة الترتيب المباشر للنماذج',
    es: 'Clasificación actual de modelos',
  },
  'Top 5 models on Artificial Analysis paired with local deployment status.': {
    ar: 'أفضل 5 نماذج على Artificial Analysis مقترنة بحالة التشغيل المحلي.',
    es: 'Los 5 mejores modelos en Artificial Analysis junto con su estado de despliegue local.',
  },
  'Text-to-Image Top 5': {
    ar: 'أفضل 5 نماذج تحويل النص إلى صورة',
    es: 'Top 5 de texto a imagen',
  },
  'Image Editing Top 5': {
    ar: 'أفضل 5 نماذج تحرير الصور',
    es: 'Top 5 de edición de imágenes',
  },
  Model: {
    ar: 'النموذج',
    es: 'Modelo',
  },
  Creator: {
    ar: 'المطوّر',
    es: 'Creador',
  },
  Elo: {
    ar: 'Elo',
    es: 'Elo',
  },
  Weights: {
    ar: 'الأوزان',
    es: 'Pesos',
  },
  Open: {
    ar: 'مفتوح',
    es: 'Abierto',
  },
  Closed: {
    ar: 'مغلق',
    es: 'Cerrado',
  },
  Unverified: {
    ar: 'غير مُتحقّق',
    es: 'Sin verificar',
  },
  'Open (auto-detected)': {
    ar: 'مفتوح (مُكتشف تلقائياً)',
    es: 'Abierto (detectado autom.)',
  },
  'API only': {
    ar: 'عبر API فقط',
    es: 'Solo API',
  },
  'Top open-weight models you can run yourself': {
    ar: 'أبرز النماذج مفتوحة الأوزان التي يمكنك تشغيلها محلياً',
    es: 'Principales modelos de pesos abiertos que puedes ejecutar en local',
  },
  'Install guide →': {
    ar: 'دليل التثبيت ←',
    es: 'Guía de instalación →',
  },
  Snapshot: {
    ar: 'لقطة البيانات',
    es: 'Instantánea',
  },
  'source: Artificial Analysis': {
    ar: 'المصدر: Artificial Analysis',
    es: 'fuente: Artificial Analysis',
  },
  'From leaderboard': {
    ar: 'من التصنيف',
    es: 'Del ranking',
  },
  'Verified local guide': {
    ar: 'دليل محلي مُتحقّق',
    es: 'Guía local verificada',
  },
  'Pick an open model by your GPU': {
    ar: 'اختر نموذجاً مفتوحاً حسب بطاقة الرسوميات',
    es: 'Elige un modelo abierto según tu GPU',
  },
  'Match your graphics card VRAM to a verified open-weight release before reading full install commands.': {
    ar: 'طابق ذاكرة بطاقة الرسوميات (VRAM) مع إصدار موثّق مفتوح الأوزان قبل قراءة أوامر التثبيت الكاملة.',
    es: 'Compara la VRAM de tu tarjeta gráfica con una versión verificada de pesos abiertos antes de pasar a la instalación.',
  },
  'GPU VRAM Tier': {
    ar: 'فئة ذاكرة GPU',
    es: 'Nivel de VRAM',
  },
  'Best For': {
    ar: 'الأنسب لـ',
    es: 'Ideal para',
  },
  License: {
    ar: 'الترخيص',
    es: 'Licencia',
  },
  Guide: {
    ar: 'الدليل',
    es: 'Guía',
  },
  '≤ 8 GB VRAM': {
    ar: '≤ 8 GB VRAM',
    es: '≤ 8 GB VRAM',
  },
  '12–16 GB VRAM': {
    ar: '12–16 GB VRAM',
    es: '12–16 GB VRAM',
  },
  '24 GB VRAM': {
    ar: '24 GB VRAM',
    es: '24 GB VRAM',
  },
  'Multi-GPU / Cloud': {
    ar: 'بطاقات متعددة / سحابة',
    es: 'Multi-GPU / Nube',
  },
  'Verify exact variant': {
    ar: 'تحقق من النسخة المطلوبة',
    es: 'Verificar variante exacta',
  },
  'Hardware and VRAM guide': {
    ar: 'دليل العتاد وذاكرة VRAM',
    es: 'Guía de hardware y VRAM',
  },
  'No verified 2026 top-10 open-weight release at 8 GB yet': {
    ar: 'لا يوجد إصدار مفتوح الأوزان مُتحقّق ضمن أفضل 10 لعام 2026 يعمل على 8 GB حتى الآن',
    es: 'Ningún modelo abierto del top 10 de 2026 está verificado para 8 GB todavía',
  },
  'Cloud API or GPU rental': {
    ar: 'واجهة سحابية أو استئجار GPU',
    es: 'API en la nube o alquiler de GPU',
  },
  'Cloud or GPU options →': {
    ar: 'خيارات السحابة وGPU ←',
    es: 'Opciones en nube o GPU →',
  },
  'Open weights': {
    ar: 'أوزان مفتوحة',
    es: 'Pesos abiertos',
  },
  'Apache-2.0': {
    ar: 'Apache-2.0',
    es: 'Apache-2.0',
  },
  MIT: {
    ar: 'MIT',
    es: 'MIT',
  },
  'Tencent Hunyuan Community License': {
    ar: 'رخصة مجتمع Tencent Hunyuan',
    es: 'Licencia comunitaria Tencent Hunyuan',
  },
  '20B BF16 · verify offload or multi-GPU': {
    ar: '20B BF16 · تحقق من التفريغ أو تعدد البطاقات',
    es: '20B BF16 · verifica offload o multi-GPU',
  },
  'Base ≥ 3×80 GB, Instruct ≥ 8×80 GB': {
    ar: 'الأساسي ≥ 3×80 GB، وInstruct ≥ 8×80 GB',
    es: 'Base ≥ 3×80 GB, Instruct ≥ 8×80 GB',
  },
  '8B UiT · verify full or Dev variant': {
    ar: '8B UiT · تحقق من النسخة الكاملة أو Dev',
    es: '8B UiT · verifica la variante completa o Dev',
  },
  'Fits within 16 GB consumer GPU memory': {
    ar: 'يعمل ضمن 16 GB من ذاكرة البطاقات الاستهلاكية',
    es: 'Cabe en tarjetas gráficas de consumo de 16 GB',
  },
  '~23 GB with CPU offload (34–45 GB native)': {
    ar: '~23 GB مع تفريغ المعالج (34–45 GB أصلي)',
    es: '~23 GB con CPU offload (34–45 GB nativo)',
  },
  '2x32 GB lossless TP2, or ~24 GB int8 offload': {
    ar: '2x32 GB بدون فقدان TP2 أو ~24 GB بتفريغ int8',
    es: '2x32 GB TP2 sin pérdida o ~24 GB con offload int8',
  },
  'Image editing, subject consistency, LoRA workflows': {
    ar: 'تحرير الصور، ثبات الشخصيات، ومسارات LoRA',
    es: 'Edición de imágenes, consistencia de sujeto y flujos LoRA',
  },
  'CoT reasoning, editing, multi-image fusion (up to 3 inputs)': {
    ar: 'استدلال CoT، تحرير، ودمج حتى 3 صور',
    es: 'Razonamiento CoT, edición y fusión de hasta 3 imágenes',
  },
  'Long-text rendering, instruction editing, up to 2048px': {
    ar: 'رسم النصوص الطويلة، التحرير بالتعليمات، حتى 2048px',
    es: 'Texto largo, edición por instrucciones y hasta 2048px',
  },
  'Fast 8-step local generation on single GPUs': {
    ar: 'توليد محلي سريع بـ 8 خطوات على بطاقة واحدة',
    es: 'Generación local rápida en 8 pasos en una sola GPU',
  },
  'Dense knowledge layouts and glyph text rendering': {
    ar: 'تخطيطات معرفية كثيفة ورسم دقيق للنصوص',
    es: 'Diseños densos de conocimiento y renderizado de texto',
  },
  'Native T2I and T2VA generation (~108 GB weights)': {
    ar: 'توليد صور وصوت/فيديو أصلي (حوالي 108 GB أوزان)',
    es: 'Generación nativa T2I y T2VA (~108 GB de pesos)',
  },
  ...AUTO_LOCALE_STRINGS,
};

function cleanModelText(value) {
  return String(value ?? '')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060\uFEFF\u00AD\uFFF0-\uFFFF]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function escapeHtml(value) {
  return cleanModelText(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function modelLabel(item) {
  return cleanModelText(item?.name || item?.slug || '');
}

function creatorLabel(item) {
  return cleanModelText(item?.model_creator?.name || item?.creator || 'Unknown');
}

function matchRegistryEntry(item, registry = []) {
  const rawCandidates = [item?.name, item?.slug, item?.id].map(cleanModelText).filter(Boolean);
  const candidates = [];
  for (const cand of rawCandidates) {
    const low = cand.toLowerCase();
    candidates.push(low);
    const compact = low.replace(/\s+/g, '');
    if (compact !== low) candidates.push(compact);
  }
  if (!candidates.length) return null;
  let best = null;
  let bestScore = -1;
  for (const entry of registry) {
    for (const rawPattern of entry.match || []) {
      const pattern = cleanModelText(rawPattern).toLowerCase();
      if (!pattern) continue;
      for (const candidate of candidates) {
        if (candidate === pattern) return entry;
        if (candidate.includes(pattern) && pattern.length > bestScore) {
          best = entry;
          bestScore = pattern.length;
        }
      }
    }
  }
  return best;
}

function resolveDetection(item, detections) {
  if (item?.hfDetection) return item.hfDetection;
  if (!detections) return null;
  const key = modelLabel(item).toLowerCase();
  if (!key) return null;
  if (detections instanceof Map) return detections.get(key) || null;
  return detections[key] || null;
}

function statusBadge(entry, detection = null, isoDate = '') {
  if (entry && entry.openWeights === true) {
    return '<span class="badge badge-primary">Open</span>';
  }
  if (entry && entry.openWeights === false) {
    return '<span class="badge badge-gray">Closed</span>';
  }
  if (detection && detection.status === 'open' && detection.repoId) {
    return `<a href="https://huggingface.co/${escapeHtml(detection.repoId)}" target="_blank" rel="noopener" class="badge badge-primary">Open (auto-detected)</a>`;
  }
  if (detection && detection.status === 'api_only') {
    const checked = cleanModelText(detection.checkedDate || isoDate);
    const titleAttr = checked
      ? ` title="No public weights found on Hugging Face as of ${escapeHtml(checked)}"`
      : '';
    return `<span class="badge badge-gray"${titleAttr}>API only</span>`;
  }
  return '<span class="badge badge-gray">Unverified</span>';
}

function renderBoardTable(title, rows, registry, detections, isoDate) {
  const body = rows.slice(0, 5).map((item, index) => {
    const rank = Number(item.rank) || index + 1;
    const entry = matchRegistryEntry(item, registry);
    const name = modelLabel(item);
    const creator = creatorLabel(item);
    const elo = Number.isFinite(Number(item.elo)) ? Number(item.elo).toLocaleString('en-US') : '—';
    const detection = resolveDetection(item, detections);
    return `              <tr>
                <td>${rank}</td>
                <td>${escapeHtml(name)}</td>
                <td>${escapeHtml(creator)}</td>
                <td>${elo}</td>
                <td>${statusBadge(entry, detection, isoDate)}</td>
              </tr>`;
  }).join('\n');

  return `        <div class="table-wrapper ranking-board-card" style="margin-top: 14px;">
          <h4>${escapeHtml(title)}</h4>
          <table class="data-table ranking-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Model</th>
                <th>Creator</th>
                <th>Elo</th>
                <th>Weights</th>
              </tr>
            </thead>
            <tbody>
${body}
            </tbody>
          </table>
        </div>`;
}

function selectTopOpenWeightModels({ textToImage = [], editing = [], registry = [] }) {
  const ranked = new Map();
  const consider = (board) => {
    board.forEach((item, index) => {
      const entry = matchRegistryEntry(item, registry);
      if (!entry || entry.openWeights !== true || !entry.localRoute) return;
      const rank = Number(item.rank) || index + 1;
      const elo = Number(item.elo) || 0;
      const key = entry.name || entry.localRoute;
      const prev = ranked.get(key);
      if (!prev || rank < prev.rank || (rank === prev.rank && elo > prev.elo)) {
        ranked.set(key, {
          name: entry.name || modelLabel(item),
          license: entry.license || 'Open weights',
          vramLabel: entry.vramLabel || 'Verify GPU / variant',
          localRoute: entry.localRoute,
          rank,
          elo,
          onBoard: true,
        });
      }
    });
  };
  consider(textToImage);
  consider(editing);

  const fromBoards = [...ranked.values()].sort((a, b) => a.rank - b.rank || b.elo - a.elo);
  const picked = [...fromBoards];
  const seen = new Set(picked.map(m => m.name));
  const byOrder = [...registry]
    .filter(entry => entry.openWeights === true && entry.localRoute && !seen.has(entry.name))
    .sort((a, b) => (a.order ?? 999) - (b.order ?? 999));

  for (const entry of byOrder) {
    if (picked.length >= 5) break;
    picked.push({
      name: entry.name,
      license: entry.license || 'Open weights',
      vramLabel: entry.vramLabel || 'Verify GPU / variant',
      localRoute: entry.localRoute,
      onBoard: false,
    });
  }
  return picked.slice(0, 5);
}

function unreviewedModels({ textToImage = [], editing = [], registry = [], detections = null }) {
  const seen = new Set();
  const missing = [];
  for (const [boardName, board] of [['text-to-image', textToImage], ['image-editing', editing]]) {
    for (const item of board.slice(0, 10)) {
      const name = modelLabel(item);
      if (!name) continue;
      const entry = matchRegistryEntry(item, registry);
      if (entry) continue;
      const key = name.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      const detection = resolveDetection(item, detections);
      missing.push({
        name,
        creator: creatorLabel(item),
        board: boardName,
        elo: item.elo ?? null,
        hfDetection: detection || null,
      });
    }
  }
  return missing;
}

function renderQuickstartRanking({ textToImage = [], editing = [], registry = [], detections = null, date }) {
  const isoDate = cleanModelText(date || new Date().toISOString().slice(0, 10)).slice(0, 10);
  const openModels = selectTopOpenWeightModels({ textToImage, editing, registry });
  const openCards = openModels.map(model => {
    const tag = model.onBoard ? 'From leaderboard' : 'Verified local guide';
    return `          <div class="open-pick-card">
            <div class="open-pick-top">
              <strong>${escapeHtml(model.name)}</strong>
              <span class="badge badge-primary">${escapeHtml(model.license)}</span>
            </div>
            <div class="open-pick-meta"><span>${escapeHtml(tag)}</span> · <span>${escapeHtml(model.vramLabel)}</span></div>
            <a class="open-pick-link" href="${escapeHtml(model.localRoute)}">Install guide →</a>
          </div>`;
  }).join('\n');

  return `${RANKING_START}
    <div class="overview-panel ranking-featured-panel" id="live-model-ranking" style="margin-top: 24px;">
      <div class="overview-top">
        <div>
          <div class="ranking-heading-row">
            <span class="badge badge-primary">Updated weekly</span>
            <h3>Live Leaderboard Snapshot</h3>
          </div>
          <p>Top 5 models on Artificial Analysis paired with local deployment status.</p>
        </div>
      </div>
      <div class="ranking-boards">
${renderBoardTable('Text-to-Image Top 5', textToImage, registry, detections, isoDate)}
${renderBoardTable('Image Editing Top 5', editing, registry, detections, isoDate)}
      </div>
      <div style="margin-top: 20px;">
        <h4>Top open-weight models you can run yourself</h4>
        <div class="open-picks-grid">
${openCards}
        </div>
      </div>
      <p class="overview-note"><span>Snapshot</span> <time datetime="${escapeHtml(isoDate)}">${escapeHtml(isoDate)}</time> · <span>source: Artificial Analysis</span></p>
    </div>
    ${RANKING_END}`;
}

function renderModelDirectory(registry = []) {
  const openEntries = [...registry]
    .filter(entry => entry.openWeights === true && entry.localRoute)
    .sort((a, b) => (a.order ?? 999) - (b.order ?? 999));

  const tiers = [
    { key: '8', label: '≤ 8 GB VRAM' },
    { key: '16', label: '12–16 GB VRAM' },
    { key: '24', label: '24 GB VRAM' },
    { key: 'multi', label: 'Multi-GPU / Cloud' },
    { key: null, label: 'Verify exact variant' },
  ];

  const rows = [];
  for (const tier of tiers) {
    const matches = openEntries.filter(entry => (entry.vramTier ?? null) === tier.key);
    if (tier.key === '8' && matches.length === 0) {
      rows.push(`              <tr>
                <td><strong>${escapeHtml(tier.label)}</strong></td>
                <td><a href="../blog/hardware-requirements.html">Hardware and VRAM guide</a></td>
                <td>No verified 2026 top-10 open-weight release at 8 GB yet</td>
                <td><span class="badge badge-gray">Cloud API or GPU rental</span></td>
                <td><a href="#route-cloud">Cloud or GPU options →</a></td>
              </tr>`);
      continue;
    }
    for (const entry of matches) {
      rows.push(`              <tr>
                <td><strong>${escapeHtml(tier.label)}</strong></td>
                <td><a href="${escapeHtml(entry.localRoute)}">${escapeHtml(entry.name)}</a></td>
                <td>${escapeHtml(entry.bestFor || '')}</td>
                <td><span class="badge badge-primary">${escapeHtml(entry.license || 'Open weights')}</span></td>
                <td><a href="${escapeHtml(entry.localRoute)}">Install guide →</a></td>
              </tr>`);
    }
  }

  return `${DIRECTORY_START}
    <div class="overview-panel" id="gpu-model-picker" style="margin-top: 24px;">
      <div class="overview-top">
        <div>
          <h3>Pick an open model by your GPU</h3>
          <p>Match your graphics card VRAM to a verified open-weight release before reading full install commands.</p>
        </div>
      </div>
      <div class="table-wrapper" style="margin-top: 14px;">
        <table class="data-table">
          <thead>
            <tr>
              <th>GPU VRAM Tier</th>
              <th>Model</th>
              <th>Best For</th>
              <th>License</th>
              <th>Guide</th>
            </tr>
          </thead>
          <tbody>
${rows.join('\n')}
          </tbody>
        </table>
      </div>
    </div>
    ${DIRECTORY_END}`;
}

function replaceBlockBetween(html, startMarker, endMarker, block) {
  const startAt = html.indexOf(startMarker);
  const endAt = html.indexOf(endMarker);
  if (startAt < 0 || endAt < startAt) {
    throw new Error(`Expected ${startMarker} markers in quickstart.html`);
  }
  return html.slice(0, startAt) + block + html.slice(endAt + endMarker.length);
}

function replaceQuickstartRankingBlock(html, block) {
  return replaceBlockBetween(html, RANKING_START, RANKING_END, block);
}

function replaceQuickstartDirectoryBlock(html, block) {
  return replaceBlockBetween(html, DIRECTORY_START, DIRECTORY_END, block);
}

function updateQuickstartLocaleJson({
  textToImage = [],
  editing = [],
  registry = [],
  extraLocaleStrings = {},
  localeJsonPath = path.join(__dirname, 'locale-pages', 'guides', 'quickstart.html.json'),
  write = fs.writeFileSync,
} = {}) {
  const dict = JSON.parse(fs.readFileSync(localeJsonPath, 'utf8'));
  let changed = false;

  for (const [key, translations] of Object.entries({ ...FIXED_LOCALE_STRINGS, ...extraLocaleStrings })) {
    if (!dict[key] || dict[key].ar !== translations.ar || dict[key].es !== translations.es) {
      dict[key] = translations;
      changed = true;
    }
  }

  const identityKeys = new Set();
  for (const item of [...textToImage.slice(0, 5), ...editing.slice(0, 5)]) {
    const model = modelLabel(item);
    const creator = creatorLabel(item);
    if (model) identityKeys.add(model);
    if (creator) identityKeys.add(creator);
  }
  for (const entry of registry) {
    if (entry.name) identityKeys.add(cleanModelText(entry.name));
    if (entry.license) identityKeys.add(cleanModelText(entry.license));
  }
  for (const key of identityKeys) {
    if (!/[A-Za-z\u00C0-\u024F]/.test(key)) continue;
    if (!dict[key]) {
      dict[key] = { ar: key, es: key };
      changed = true;
    }
  }

  if (changed) {
    write(localeJsonPath, JSON.stringify(dict, null, 2) + '\n', 'utf8');
  }
  return changed;
}

function parseBenchmarkTables(benchmarksHtml) {
  const readBoard = (sectionId) => {
    const sectionStart = benchmarksHtml.indexOf(`id="${sectionId}"`);
    if (sectionStart < 0) return [];
    const tbodyStart = benchmarksHtml.indexOf('<tbody>', sectionStart);
    const tbodyEnd = benchmarksHtml.indexOf('</tbody>', tbodyStart);
    if (tbodyStart < 0 || tbodyEnd < 0) return [];
    const tbody = benchmarksHtml.slice(tbodyStart, tbodyEnd);
    return [...tbody.matchAll(/<tr\b[\s\S]*?<\/tr>/g)].map((match, idx) => {
      const cells = [...match[0].matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)]
        .map(cell => cleanModelText(
          cell[1]
            .replace(/<span class="creator-fallback"[\s\S]*?<\/span>/g, '')
            .replace(/<img\b[\s\S]*?onerror="[^"]*">/g, '')
            .replace(/<[^>]+>/g, ' ')
        ));
      const rank = Number((cells[0] || '').replace(/[^\d]/g, '')) || idx + 1;
      const creator = cells[2] || 'Unknown';
      const name = cells[3] || '';
      const elo = Number((cells[4] || '').replace(/,/g, '')) || 0;
      return { rank, name, elo, model_creator: { name: creator } };
    }).filter(item => item.name);
  };
  return {
    textToImage: readBoard('text-to-image'),
    editing: readBoard('image-editing'),
  };
}

module.exports = {
  DIRECTORY_END,
  DIRECTORY_START,
  FIXED_LOCALE_STRINGS,
  RANKING_END,
  RANKING_START,
  cleanModelText,
  matchRegistryEntry,
  parseBenchmarkTables,
  renderModelDirectory,
  renderQuickstartRanking,
  replaceQuickstartDirectoryBlock,
  replaceQuickstartRankingBlock,
  resolveDetection,
  selectTopOpenWeightModels,
  statusBadge,
  unreviewedModels,
  updateQuickstartLocaleJson,
};
