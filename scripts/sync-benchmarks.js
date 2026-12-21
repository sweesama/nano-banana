const fs = require('fs');
const path = require('path');
const { SITE_URL, updateSitemapDates } = require('./content-metadata.cjs');
const { syncPageSeo } = require('./sync-page-seo.cjs');
const { onboardOpenModels } = require('./auto-onboard-model.cjs');
const {
  cleanModelText,
  matchRegistryEntry,
  renderModelDirectory,
  renderQuickstartRanking,
  replaceQuickstartDirectoryBlock,
  replaceQuickstartRankingBlock,
  unreviewedModels,
  updateQuickstartLocaleJson,
} = require('./quickstart-ranking.cjs');

const HF_ORG_MAP = {
  'black forest labs': 'black-forest-labs',
  'black forest': 'black-forest-labs',
  tencent: 'tencent',
  alibaba: 'Qwen',
  qwen: 'Qwen',
  'microsoft ai': 'microsoft',
  microsoft: 'microsoft',
  openai: 'openai',
  google: 'google',
  klingai: 'Kwai-Kolors',
  hidream: 'HiDream-ai',
};

const API_KEY = process.env.AA_API_KEY;
const ROOT = path.resolve(__dirname, '..');
const HTML_PATH = path.join(ROOT, 'web', 'benchmarks', 'index.html');
const API_BASE = 'https://artificialanalysis.ai/api/v2/media';

function escapeHtml(value) {
  return String(value ?? '—')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatCi(value) {
  if (value === null || value === undefined || value === '') return '—';
  const number = Number(value);
  return Number.isFinite(number) ? `±${number}` : escapeHtml(value);
}

function creatorDomain(creator) {
  const domains = {
    OpenAI: 'openai.com',
    Google: 'google.com',
    'Black Forest Labs': 'blackforestlabs.ai',
    'Black Forest': 'blackforestlabs.ai',
    ByteDance: 'seed.bytedance.com',
    Bytedance: 'seed.bytedance.com',
    Reve: 'app.reve.com',
    Sourceful: 'riverflow.ai',
    Tencent: 'tencent.com',
    Alibaba: 'alibaba.com',
    xAI: 'x.ai',
    NVIDIA: 'nvidia.com',
    'Microsoft AI': 'microsoft.com',
    HiDream: 'hidream.ai',
    Recraft: 'recraft.ai',
  };
  return domains[creator] || '';
}

function creatorCell(creator) {
  const safeCreator = escapeHtml(creator || 'Unknown');
  const domain = creatorDomain(creator);
  const initials = (creator || 'Unknown').split(/\s+/).map(part => part[0]).join('').slice(0, 2).toUpperCase();
  const fallback = `<span class="creator-fallback" aria-hidden="true">${escapeHtml(initials)}</span>`;
  const icon = domain
    ? `<img src="https://www.google.com/s2/favicons?domain=${domain}&sz=32" class="creator-icon" alt="${safeCreator}" onload="if (this.naturalWidth >= 20) this.previousElementSibling.style.display='none'; else this.style.display='none'" onerror="this.style.display='none'">`
    : '';
  return `${fallback}${icon}${safeCreator}`;
}

function rowClass(rank) {
  if (rank === 1) return 'rank-1';
  if (rank === 2) return 'rank-2';
  if (rank === 3) return 'rank-3';
  return '';
}

function formatSamples(value) {
  return Number.isFinite(Number(value)) ? Number(value).toLocaleString() : '—';
}

function formatReleaseDate(value) {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? escapeHtml(value) : date.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' });
}

function formatPrice(value) {
  return Number.isFinite(Number(value)) ? `$${Number(value).toFixed(1)}/1k imgs` : '—';
}

function textRows(data) {
  return data.map((item, index) => {
    const rank = Number(item.rank) || index + 1;
    const creator = cleanModelText(item.model_creator?.name || 'Unknown');
    const name = cleanModelText(item.name);
    return `              <tr class="${rowClass(rank)}">
                <td style="font-weight:${rank <= 3 ? 800 : 700};color:${rank === 1 ? '#ffd700' : rank === 2 ? '#e5e7eb' : rank === 3 ? '#fb923c' : '#d1d5db'};font-size:1.1rem;">${rank}</td>
                <td style="color:#9ca3af;">—</td>
                <td>${creatorCell(creator)}</td>
                <td style="font-weight:600;">${escapeHtml(name)}</td>
                <td style="text-align:center;font-weight:${rank <= 3 ? 700 : 600};color:#fff;font-size:1.05rem;">${Number(item.elo).toLocaleString()}</td>
                <td style="text-align:center;color:#6b7280;font-size:0.85rem;">${formatCi(item.ci_95)}</td>
                <td data-field="samples" style="text-align:center;color:#9ca3af;">${formatSamples(item.samples)}</td>
                <td data-field="release_date" style="text-align:center;color:#9ca3af;font-size:0.85rem;">${formatReleaseDate(item.release_date)}</td>
                <td data-field="price_per_1k_images" style="text-align:right;color:#9ca3af;font-size:0.8rem;">${formatPrice(item.price_per_1k_images)}</td>
              </tr>`;
  }).join('\n');
}

function editingRows(data) {
  return data.map((item, index) => {
    const rank = Number(item.rank) || index + 1;
    const creator = cleanModelText(item.model_creator?.name || 'Unknown');
    const name = cleanModelText(item.name);
    return `              <tr class="${rowClass(rank)}">
                <td style="font-weight:${rank <= 3 ? 800 : 700};color:${rank === 1 ? '#ffd700' : rank === 2 ? '#e5e7eb' : rank === 3 ? '#fb923c' : '#4ade80'};font-size:1.1rem;">${rank}</td>
                <td style="color:#9ca3af;">—</td>
                <td>${creatorCell(creator)}</td>
                <td style="font-weight:600;">${escapeHtml(name)}</td>
                <td style="text-align:center;font-weight:${rank <= 3 ? 700 : 600};color:${rank <= 3 ? '#fff' : '#4ade80'};font-size:1.05rem;">${Number(item.elo).toLocaleString()}</td>
                <td style="text-align:center;color:#6b7280;font-size:0.85rem;">${formatCi(item.ci_95)}</td>
                <td data-field="samples" style="text-align:center;color:#9ca3af;">${formatSamples(item.samples)}</td>
                <td data-field="release_date" style="text-align:center;color:#9ca3af;font-size:0.85rem;">${formatReleaseDate(item.release_date)}</td>
                <td data-field="price_per_1k_images" style="text-align:right;color:#9ca3af;font-size:0.8rem;">${formatPrice(item.price_per_1k_images)}</td>
              </tr>`;
  }).join('\n');
}

function replaceTbody(html, sectionId, rows) {
  const sectionStart = html.indexOf(`id="${sectionId}"`);
  if (sectionStart < 0) throw new Error(`Section not found: ${sectionId}`);
  const tbodyStart = html.indexOf('<tbody>', sectionStart);
  const tbodyEnd = html.indexOf('</tbody>', tbodyStart);
  if (tbodyStart < 0 || tbodyEnd < 0) throw new Error(`Table body not found: ${sectionId}`);
  return `${html.slice(0, tbodyStart)}<tbody>\n${rows}\n            ${html.slice(tbodyEnd)}`;
}

function setFieldVisibility(html, sectionId, field, visible) {
  const sectionStart = html.indexOf(`id="${sectionId}"`);
  const sectionEnd = html.indexOf('</section>', sectionStart);
  if (sectionStart < 0 || sectionEnd < 0) throw new Error(`Section not found: ${sectionId}`);
  const section = html.slice(sectionStart, sectionEnd);
  const updated = section.replace(new RegExp(`<([a-z]+)([^>]*data-field="${field}"[^>]*)>`, 'gi'), (match, tag, attributes) => {
    const withoutHidden = attributes.replace(/\shidden(?:="hidden")?/gi, '');
    return `<${tag}${visible ? withoutHidden : `${withoutHidden} hidden`}>`;
  });
  return `${html.slice(0, sectionStart)}${updated}${html.slice(sectionEnd)}`;
}

async function fetchLeaderboard(endpoint) {
  const requestedTier = process.env.AA_API_TIER || 'auto';
  const paths = requestedTier === 'free'
    ? [`${API_BASE}/${endpoint}/models/free`]
    : [`${API_BASE}/${endpoint}/models`, `${API_BASE}/${endpoint}/models/free`];
  let lastError;
  for (const url of paths) {
    try {
      const response = await fetch(url, { headers: { 'x-api-key': API_KEY, accept: 'application/json' } });
      if (!response.ok) {
        lastError = new Error(`${url} request failed with HTTP ${response.status}`);
        if (response.status === 401 || response.status === 403) continue;
        throw lastError;
      }
      const payload = await response.json();
      if (!Array.isArray(payload.data) || payload.data.length === 0) throw new Error(`${url} returned no models`);
      console.log(`${endpoint}: using ${payload.tier || (url.endsWith('/free') ? 'free' : 'pro')} response`);
      return payload.data.slice(0, 10);
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError || new Error(`${endpoint} returned no usable response`);
}

function refreshBenchmarkHtml(html, textToImage, imageEditing, now = new Date()) {
  const refreshed = new Intl.DateTimeFormat('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' }).format(now);
  html = replaceTbody(html, 'text-to-image', textRows(textToImage));
  html = replaceTbody(html, 'image-editing', editingRows(imageEditing));
  for (const field of ['samples', 'release_date', 'price_per_1k_images']) {
    const available = textToImage.some(item => item[field] !== null && item[field] !== undefined && item[field] !== '')
      || imageEditing.some(item => item[field] !== null && item[field] !== undefined && item[field] !== '');
    html = setFieldVisibility(html, 'text-to-image', field, available);
    html = setFieldVisibility(html, 'image-editing', field, available);
  }
  html = html.replace(/Static leaderboard snapshot sourced from/g, 'Automated leaderboard snapshot sourced from');
  html = html.replace(/Snapshot date shown below\./g, 'The snapshot is refreshed automatically when the scheduled sync succeeds.');
  html = html.replace(/Data refreshed: <strong>.*?<\/strong>/, `Data refreshed: <strong>${refreshed}</strong>`);
  html = html.replace(/<th style="text-align:center;">Released<\/th>\s*<th style="text-align:right;">API Pricing<\/th>/, '<th style="text-align:center;">Released</th>\n                <th style="text-align:right;">API Pricing</th>');
  html = html.replace(/Updated April \d{1,2}, \d{4}/, `Updated ${refreshed}`);
  return html;
}

function formatLocaleDate(date, locale) {
  return new Intl.DateTimeFormat(locale === 'ar' ? 'ar-EG-u-nu-latn' : 'es-ES', {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    timeZone: 'UTC',
  }).format(date);
}

function updateBenchmarksLocaleJson({
  textToImage = [],
  imageEditing = [],
  now = new Date(),
  localeJsonPath = path.join(ROOT, 'scripts', 'locale-pages', 'benchmarks', 'index.html.json'),
  write = fs.writeFileSync,
} = {}) {
  if (!fs.existsSync(localeJsonPath)) return false;
  const dict = JSON.parse(fs.readFileSync(localeJsonPath, 'utf8'));
  let changed = false;
  const addIdentity = (value) => {
    const key = cleanModelText(value);
    if (!key || dict[key]) return;
    dict[key] = { ar: key, es: key };
    changed = true;
  };
  const enDate = new Intl.DateTimeFormat('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' }).format(now);
  if (!dict[enDate]) {
    const arDate = new Intl.DateTimeFormat('ar-EG-u-nu-latn', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' })
      .format(now)
      .replace(/،/g, '');
    const esDate = formatLocaleDate(now, 'es');
    dict[enDate] = { ar: arDate, es: esDate };
    changed = true;
  }
  for (const item of [...textToImage, ...imageEditing]) {
    if (item?.name) addIdentity(item.name);
    const creator = cleanModelText(item?.model_creator?.name || '');
    if (creator) {
      addIdentity(creator);
      const initials = creator.split(/\s+/).map(part => part[0]).join('').slice(0, 2).toUpperCase();
      if (initials) addIdentity(initials);
    }
  }
  if (changed) write(localeJsonPath, JSON.stringify(dict, null, 2) + '\n', 'utf8');
  return changed;
}

function writeBenchmarkSnapshot(html, date, webDir = path.join(ROOT, 'web'), write = fs.writeFileSync) {
  const htmlPath = path.join(webDir, 'benchmarks', 'index.html');
  const sitemapPath = path.join(webDir, 'sitemap.xml');
  const originalHtml = fs.readFileSync(htmlPath, 'utf8');
  const originalSitemap = fs.readFileSync(sitemapPath, 'utf8');
  const sitemap = updateSitemapDates(originalSitemap, { [SITE_URL + '/benchmarks/']: date });
  try {
    write(htmlPath, html, 'utf8');
    write(sitemapPath, sitemap, 'utf8');
  } catch (error) {
    fs.writeFileSync(htmlPath, originalHtml, 'utf8');
    fs.writeFileSync(sitemapPath, originalSitemap, 'utf8');
    throw error;
  }
}

function stripVariantSuffix(name) {
  return cleanModelText(name)
    .replace(/\s*\([^)]*\)\s*/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeSlug(value) {
  return cleanModelText(value).toLowerCase().replace(/[^a-z0-9]+/g, '');
}

function repoMatchesModel(repo, baseName, creator) {
  const repoId = String(repo?.id || '');
  const parts = repoId.split('/');
  if (parts.length !== 2 || !parts[0] || !parts[1]) return false;
  if (repo.private || repo.disabled) return false;

  const repoOrg = parts[0].toLowerCase();
  const mappedOrg = HF_ORG_MAP[cleanModelText(creator).toLowerCase()];
  if (mappedOrg) {
    if (repoOrg !== mappedOrg.toLowerCase()) return false;
  } else {
    const creatorSlug = normalizeSlug(creator);
    if (!creatorSlug || normalizeSlug(repoOrg) !== creatorSlug) return false;
  }

  const coreName = stripVariantSuffix(baseName).replace(/\bimage\b/gi, ' ').replace(/\s+/g, ' ').trim();
  const coreSlug = normalizeSlug(coreName || baseName);
  const repoSlug = normalizeSlug(parts[1]);
  return Boolean(coreSlug && repoSlug.includes(coreSlug));
}

async function detectHuggingFaceWeights(models = [], {
  fetchFn = fetch,
  date = new Date().toISOString().slice(0, 10),
  timeoutMs = 10000,
} = {}) {
  const checkedDate = cleanModelText(date).slice(0, 10);
  const detections = new Map();
  const seen = new Set();

  for (const item of models) {
    const label = cleanModelText(item?.name || item?.slug || '');
    if (!label) continue;
    const key = label.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);

    const baseName = stripVariantSuffix(label) || label;
    const creator = cleanModelText(item?.model_creator?.name || item?.creator || '');
    const org = HF_ORG_MAP[creator.toLowerCase()] || null;
    const url = `https://huggingface.co/api/models?search=${encodeURIComponent(baseName)}&limit=10`;

    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    try {
      const response = await fetchFn(url, {
        headers: { accept: 'application/json' },
        ...(controller ? { signal: controller.signal } : {}),
      });
      if (!response.ok) {
        console.warn(`HF lookup failed for "${label}": HTTP ${response.status}`);
        detections.set(key, { status: 'unverified', checkedDate, repoId: null, org });
        continue;
      }
      const repos = await response.json();
      const match = Array.isArray(repos)
        ? repos.find(repo => repoMatchesModel(repo, baseName, creator))
        : null;
      if (match) {
        detections.set(key, { status: 'open', checkedDate, repoId: match.id, org: match.id.split('/')[0] });
      } else {
        detections.set(key, { status: 'api_only', checkedDate, repoId: null, org });
      }
    } catch (error) {
      console.warn(`HF lookup error for "${label}": ${error.message}`);
      detections.set(key, { status: 'unverified', checkedDate, repoId: null, org });
    } finally {
      if (timer) clearTimeout(timer);
    }
  }
  return detections;
}

function writeQuickstartSnapshot({
  textToImage,
  imageEditing,
  date,
  webDir = path.join(ROOT, 'web'),
  registryPath = path.join(ROOT, 'scripts', 'model-registry.json'),
  localeJsonPath = path.join(ROOT, 'scripts', 'locale-pages', 'guides', 'quickstart.html.json'),
  detections = null,
  extraLocaleStrings = {},
  forceSyncQuickstart = false,
  write = fs.writeFileSync,
} = {}) {
  const registry = JSON.parse(fs.readFileSync(registryPath, 'utf8'));
  const quickstartPath = path.join(webDir, 'guides', 'quickstart.html');
  const backupTargets = [
    quickstartPath,
    path.join(webDir, 'ar', 'guides', 'quickstart.html'),
    path.join(webDir, 'es', 'guides', 'quickstart.html'),
    path.join(webDir, 'sitemap.xml'),
    localeJsonPath,
  ];
  const backups = new Map(
    backupTargets.filter(file => fs.existsSync(file)).map(file => [file, fs.readFileSync(file, 'utf8')])
  );

  try {
    updateQuickstartLocaleJson({
      textToImage,
      editing: imageEditing,
      registry,
      extraLocaleStrings,
      localeJsonPath,
      write,
    });
    const original = fs.readFileSync(quickstartPath, 'utf8').replace(/\r\n/g, '\n');
    const block = renderQuickstartRanking({ textToImage, editing: imageEditing, registry, detections, date });
    let updated = replaceQuickstartRankingBlock(original, block);
    if (updated.includes('<!-- MODEL-DIRECTORY:START -->')) {
      updated = replaceQuickstartDirectoryBlock(updated, renderModelDirectory(registry));
    }
    const changed = updated !== original;
    if (changed) write(quickstartPath, updated, 'utf8');
    syncPageSeo({
      webDir,
      date,
      modifiedFiles: (changed || forceSyncQuickstart) ? ['guides/quickstart.html'] : [],
      write,
    });
  } catch (error) {
    for (const [file, content] of backups) fs.writeFileSync(file, content, 'utf8');
    throw error;
  }

  return unreviewedModels({ textToImage, editing: imageEditing, registry, detections });
}

async function main() {
  if (!API_KEY) throw new Error('Missing AA_API_KEY. Create an Artificial Analysis API key and expose it only as a server-side secret.');
  const [textToImage, imageEditing] = await Promise.all([
    fetchLeaderboard('text-to-image'),
    fetchLeaderboard('image-editing'),
  ]);
  const now = new Date();
  const isoDate = now.toISOString().slice(0, 10);
  const registryPath = path.join(ROOT, 'scripts', 'model-registry.json');
  const quickstartPath = path.join(ROOT, 'web', 'guides', 'quickstart.html');
  const registry = JSON.parse(fs.readFileSync(registryPath, 'utf8'));
  const candidates = [...textToImage.slice(0, 10), ...imageEditing.slice(0, 10)].filter(item => {
    const entry = matchRegistryEntry(item, registry);
    return !entry || entry.openWeights === null || entry.openWeights === undefined;
  });
  const detections = await detectHuggingFaceWeights(candidates, { date: isoDate });

  const r2Config = {
    accountId: process.env.R2_ACCOUNT_ID || '',
    accessKeyId: process.env.R2_ACCESS_KEY_ID || '',
    secretAccessKey: process.env.R2_SECRET_ACCESS_KEY || '',
    bucket: process.env.R2_BUCKET || '',
    publicBaseUrl: process.env.R2_PUBLIC_URL || '',
  };
  const originalQuickstart = fs.readFileSync(quickstartPath, 'utf8').replace(/\r\n/g, '\n');
  const onboardResult = await onboardOpenModels({
    detections,
    textToImage,
    editing: imageEditing,
    registry,
    quickstartHtml: originalQuickstart,
    date: isoDate,
    r2Config,
  });
  let onboardedChanged = false;
  if (onboardResult.onboarded.length > 0) {
    fs.writeFileSync(registryPath, JSON.stringify(onboardResult.registry, null, 2) + '\n', 'utf8');
    if (onboardResult.quickstartHtml !== originalQuickstart) {
      fs.writeFileSync(quickstartPath, onboardResult.quickstartHtml, 'utf8');
      onboardedChanged = true;
    }
  }

  const html = refreshBenchmarkHtml(fs.readFileSync(HTML_PATH, 'utf8'), textToImage, imageEditing, now);
  updateBenchmarksLocaleJson({ textToImage, imageEditing, now });
  writeBenchmarkSnapshot(html, isoDate);
  const unreviewed = writeQuickstartSnapshot({
    textToImage,
    imageEditing,
    date: isoDate,
    detections,
    extraLocaleStrings: onboardResult.localeAdditions,
    forceSyncQuickstart: onboardedChanged,
  });

  console.log('Updated ' + textToImage.length + ' text-to-image and ' + imageEditing.length + ' image-editing models.');
  console.log('Top 5 Text-to-Image:', textToImage.slice(0, 5).map(m => `${cleanModelText(m.name)} (${m.elo})`).join(', '));
  console.log('Top 5 Image Editing:', imageEditing.slice(0, 5).map(m => `${cleanModelText(m.name)} (${m.elo})`).join(', '));
  if (detections.size) {
    console.log('HF weight checks:', [...detections.entries()].map(([k, v]) => `${k}=${v.status}${v.repoId ? `(${v.repoId})` : ''}`).join(', '));
  }
  console.log(`Auto-onboarded open models (${onboardResult.onboarded.length}):`, onboardResult.onboarded.map(m => `${m.name} [R2=${m.r2Urls.length}]`).join(', ') || 'none');
  console.log(`Unreviewed top-10 models (${unreviewed.length}):`, unreviewed.map(m => `${m.name} [${m.board}]`).join(', ') || 'none');
  console.log('Snapshot date: ' + isoDate);

  if (process.env.GITHUB_STEP_SUMMARY) {
    const lines = [
      `## Benchmark & Quick Start Ranking Sync (${isoDate})`,
      '',
      `- Text-to-Image Top 5: ${textToImage.slice(0, 5).map(m => `${cleanModelText(m.name)} (${m.elo})`).join(', ')}`,
      `- Image Editing Top 5: ${imageEditing.slice(0, 5).map(m => `${cleanModelText(m.name)} (${m.elo})`).join(', ')}`,
      `- Hugging Face checks (${detections.size}): ${detections.size ? [...detections.entries()].map(([k, v]) => `${k} -> ${v.status}${v.repoId ? ` (${v.repoId})` : ''}`).join('; ') : 'None'}`,
      `- Auto-onboarded Open Models (${onboardResult.onboarded.length}): ${onboardResult.onboarded.length ? onboardResult.onboarded.map(m => `${m.name} (${m.repoId}, R2 imgs: ${m.r2Urls.length})`).join('; ') : 'None'}`,
      `- Unreviewed Top-10 Models (${unreviewed.length}): ${unreviewed.length ? unreviewed.map(m => `${m.name} (${m.creator}, ${m.board})`).join('; ') : 'None'}`,
      '',
    ];
    fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, lines.join('\n'), 'utf8');
  }

  const unreviewedOut = process.env.UNREVIEWED_MODELS_PATH
    || (process.env.RUNNER_TEMP ? path.join(process.env.RUNNER_TEMP, 'unreviewed-models.json') : '');
  if (unreviewedOut) {
    fs.mkdirSync(path.dirname(unreviewedOut), { recursive: true });
    fs.writeFileSync(unreviewedOut, JSON.stringify(unreviewed, null, 2) + '\n', 'utf8');
  }
}

if (require.main === module) {
  main().catch(error => {
    console.error(error.message);
    process.exit(1);
  });
}

module.exports = {
  detectHuggingFaceWeights,
  refreshBenchmarkHtml,
  updateBenchmarksLocaleJson,
  writeBenchmarkSnapshot,
  writeQuickstartSnapshot,
};
