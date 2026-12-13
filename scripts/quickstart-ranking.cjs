const fs = require('node:fs');
const path = require('node:path');

const RANKING_START = '<!-- MODEL-RANKING:START -->';
const RANKING_END = '<!-- MODEL-RANKING:END -->';

const FIXED_LOCALE_STRINGS = {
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
  Unverified: {
    ar: 'غير مُتحقّق',
    es: 'Sin verificar',
  },
  'Top open-weight models you can run yourself': {
    ar: 'أبرز النماذج مفتوحة الأوزان التي يمكنك تشغيلها محلياً',
    es: 'Principales modelos de pesos abiertos que puedes ejecutar en local',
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
};

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function modelLabel(item) {
  return String(item?.name || item?.slug || '').trim();
}

function creatorLabel(item) {
  return String(item?.model_creator?.name || item?.creator || 'Unknown').trim();
}

function matchRegistryEntry(item, registry = []) {
  const candidates = [item?.name, item?.slug, item?.id].map(v => String(v || '').toLowerCase()).filter(Boolean);
  if (!candidates.length) return null;
  let best = null;
  let bestScore = -1;
  for (const entry of registry) {
    for (const rawPattern of entry.match || []) {
      const pattern = String(rawPattern || '').toLowerCase().trim();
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

function statusBadge(entry) {
  if (!entry || entry.openWeights === null || entry.openWeights === undefined) {
    return '<span class="badge badge-gray">Unverified</span>';
  }
  return entry.openWeights
    ? '<span class="badge badge-primary">Open</span>'
    : '<span class="badge badge-gray">Closed</span>';
}

function renderBoardTable(title, rows, registry) {
  const body = rows.slice(0, 5).map((item, index) => {
    const rank = Number(item.rank) || index + 1;
    const name = modelLabel(item);
    const creator = creatorLabel(item);
    const elo = Number.isFinite(Number(item.elo)) ? Number(item.elo).toLocaleString('en-US') : '—';
    const entry = matchRegistryEntry(item, registry);
    return `              <tr>
                <td>${rank}</td>
                <td>${escapeHtml(name)}</td>
                <td>${escapeHtml(creator)}</td>
                <td>${elo}</td>
                <td>${statusBadge(entry)}</td>
              </tr>`;
  }).join('\n');

  return `        <div class="table-wrapper" style="margin-top: 14px;">
          <h4>${escapeHtml(title)}</h4>
          <table class="data-table">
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
  if (fromBoards.length > 0) return fromBoards.slice(0, 5);

  return registry
    .filter(entry => entry.openWeights === true && entry.localRoute)
    .slice(0, 5)
    .map(entry => ({
      name: entry.name,
      localRoute: entry.localRoute,
      onBoard: false,
    }));
}

function unreviewedModels({ textToImage = [], editing = [], registry = [] }) {
  const seen = new Set();
  const missing = [];
  for (const [boardName, board] of [['text-to-image', textToImage], ['image-editing', editing]]) {
    for (const item of board.slice(0, 10)) {
      const name = modelLabel(item);
      if (!name) continue;
      if (matchRegistryEntry(item, registry)) continue;
      const key = name.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      missing.push({
        name,
        creator: creatorLabel(item),
        board: boardName,
        elo: item.elo ?? null,
      });
    }
  }
  return missing;
}

function renderQuickstartRanking({ textToImage = [], editing = [], registry = [], date }) {
  const isoDate = String(date || new Date().toISOString().slice(0, 10)).slice(0, 10);
  const openModels = selectTopOpenWeightModels({ textToImage, editing, registry });
  const openLinks = openModels.map(model => {
    const tag = model.onBoard ? 'From leaderboard' : 'Verified local guide';
    return `<li><a href="${escapeHtml(model.localRoute)}">${escapeHtml(model.name)}</a> (<span>${tag}</span>)</li>`;
  }).join('\n          ');

  return `${RANKING_START}
    <div class="overview-panel" id="live-model-ranking" style="margin-top: 24px;">
      <div class="overview-top">
        <div>
          <h3>Live Leaderboard Snapshot</h3>
          <p>Top 5 models on Artificial Analysis paired with local deployment status.</p>
        </div>
      </div>
      <div class="ranking-boards">
${renderBoardTable('Text-to-Image Top 5', textToImage, registry)}
${renderBoardTable('Image Editing Top 5', editing, registry)}
      </div>
      <div style="margin-top: 18px;">
        <h4>Top open-weight models you can run yourself</h4>
        <ul>
          ${openLinks}
        </ul>
      </div>
      <p class="overview-note">Snapshot <time datetime="${escapeHtml(isoDate)}">${escapeHtml(isoDate)}</time> · <span>source: Artificial Analysis</span></p>
    </div>
    ${RANKING_END}`;
}

function replaceQuickstartRankingBlock(html, block) {
  const startAt = html.indexOf(RANKING_START);
  const endAt = html.indexOf(RANKING_END);
  if (startAt < 0 || endAt < startAt) {
    throw new Error('Expected MODEL-RANKING markers in quickstart.html');
  }
  return html.slice(0, startAt) + block + html.slice(endAt + RANKING_END.length);
}

function updateQuickstartLocaleJson({
  textToImage = [],
  editing = [],
  registry = [],
  localeJsonPath = path.join(__dirname, 'locale-pages', 'guides', 'quickstart.html.json'),
  write = fs.writeFileSync,
} = {}) {
  const dict = JSON.parse(fs.readFileSync(localeJsonPath, 'utf8'));
  let changed = false;

  for (const [key, translations] of Object.entries(FIXED_LOCALE_STRINGS)) {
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
    if (entry.name) identityKeys.add(entry.name);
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
        .map(cell => cell[1]
          .replace(/<span class="creator-fallback"[\s\S]*?<\/span>/g, '')
          .replace(/<img\b[\s\S]*?onerror="[^"]*">/g, '')
          .replace(/<[^>]+>/g, ' ')
          .replace(/\s+/g, ' ')
          .trim());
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
  FIXED_LOCALE_STRINGS,
  RANKING_END,
  RANKING_START,
  matchRegistryEntry,
  parseBenchmarkTables,
  renderQuickstartRanking,
  replaceQuickstartRankingBlock,
  selectTopOpenWeightModels,
  unreviewedModels,
  updateQuickstartLocaleJson,
};
