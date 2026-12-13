const crypto = require('node:crypto');

const AUTO_OPEN_START = '<!-- AUTO-OPEN-MODELS:START -->';
const AUTO_OPEN_END = '<!-- AUTO-OPEN-MODELS:END -->';

const MAX_IMAGE_BYTES = 15 * 1024 * 1024;
const DEFAULT_TIMEOUT_MS = 10000;

const AUTO_LOCALE_STRINGS = {
  'Auto-detected Open': {
    ar: 'مفتوح (مُكتشف تلقائياً)',
    es: 'Abierto (automático)',
  },
  'Synced automatically from official Hugging Face repository': {
    ar: 'مُزامَن تلقائياً من المستودع الرسمي على Hugging Face',
    es: 'Sincronizado automáticamente desde el repositorio oficial de Hugging Face',
  },
  'Official Model Card': {
    ar: 'بطاقة النموذج الرسمية',
    es: 'Ficha oficial del modelo',
  },
  'Official README Snippet': {
    ar: 'مقتطف التثبيت من التوثيق الرسمي',
    es: 'Fragmento del README oficial',
  },
  'Auto-extracted from official Hugging Face model card': {
    ar: 'مقتبس تلقائياً من بطاقة النموذج الرسمية على Hugging Face',
    es: 'Extraído automáticamente de la ficha oficial en Hugging Face',
  },
  'No local VRAM minimum verified yet — check the official model card before downloading.': {
    ar: 'لم يُتحقق من الحد الأدنى لذاكرة VRAM محلياً بعد — راجع بطاقة النموذج الرسمية قبل التنزيل.',
    es: 'Aún no se ha verificado un mínimo oficial de VRAM local: revisa la ficha del modelo antes de descargar.',
  },
  'Check HF License': {
    ar: 'تحقق من ترخيص HF',
    es: 'Revisar licencia en HF',
  },
  'Check official HF model card': {
    ar: 'راجع بطاقة النموذج الرسمية على HF',
    es: 'Consultar ficha oficial en HF',
  },
  'Auto-detected open-weight leaderboard model': {
    ar: 'نموذج مفتوح الأوزان مُكتشف تلقائياً في التصنيف',
    es: 'Modelo de pesos abiertos detectado automáticamente en el ranking',
  },
  'Official model showcase preview': {
    ar: 'معاينة رسمية لمخرجات النموذج',
    es: 'Vista previa oficial del modelo',
  },
  'Local status:': {
    ar: 'حالة التشغيل المحلي:',
    es: 'Estado local:',
  },
  'Synced on:': {
    ar: 'تاريخ المزامنة:',
    es: 'Sincronizado el:',
  },
};

function cleanText(value) {
  return String(value ?? '')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060\uFEFF\u00AD\uFFF0-\uFFFF]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function escapeHtml(value) {
  return cleanText(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function escapeCodeBlock(value) {
  return String(value ?? '')
    .replace(/\r\n/g, '\n')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function slugifyModel(name) {
  const clean = cleanText(name)
    .replace(/\s*\([^)]*\)\s*/g, ' ')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return clean || 'open-model';
}

function stripVariantSuffix(name) {
  return cleanText(name)
    .replace(/\s*\([^)]*\)\s*/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeLicense(rawLicense) {
  const lic = cleanText(rawLicense);
  if (!lic) return 'Check HF License';
  if (/^apache[- ]2\.0$/i.test(lic)) return 'Apache-2.0';
  if (/^mit$/i.test(lic)) return 'MIT';
  return lic;
}

function isBadgeOrDecorativeUrl(url) {
  return /(?:shields\.io|img\.shields|badge|codecov|travis|star-history|discord\.gg|twitter\.com|x\.com|favicon|logo|huggingface\.co\/datasets\/huggingface\/badges)/i.test(url)
    || /\.svg(?:$|\?)/i.test(url);
}

function resolveImageUrl(rawUrl, repoId) {
  const trimmed = cleanText(rawUrl).replace(/^<|>$/g, '');
  if (!trimmed || isBadgeOrDecorativeUrl(trimmed)) return null;
  if (/^https?:\/\//i.test(trimmed)) {
    if (!/\.(?:png|jpe?g|webp|gif)(?:$|\?)/i.test(trimmed)) return null;
    if (/^https:\/\/github\.com\/[^/]+\/[^/]+\/blob\//i.test(trimmed)) {
      return trimmed.includes('?') ? trimmed : `${trimmed}?raw=true`;
    }
    return trimmed;
  }
  const cleanRel = trimmed.replace(/^\.?\//, '').replace(/^\/+/, '');
  if (!cleanRel || !/\.(?:png|jpe?g|webp|gif)(?:$|\?)/i.test(cleanRel)) return null;
  return `https://huggingface.co/${repoId}/resolve/main/${cleanRel}`;
}

function extractOfficialReadmeAssets(markdown, repoId) {
  const text = String(markdown ?? '');
  const seenUrls = new Set();
  const imageUrls = [];

  const mdMatches = [...text.matchAll(/!\[[^\]]*\]\(([^)\s]+)(?:\s+["'][^"']*["'])?\)/g)].map(m => m[1]);
  const htmlMatches = [...text.matchAll(/<img\b[^>]*\bsrc=["']([^"']+)["']/gi)].map(m => m[1]);

  for (const raw of [...mdMatches, ...htmlMatches]) {
    if (imageUrls.length >= 2) break;
    const resolved = resolveImageUrl(raw, repoId);
    if (!resolved || seenUrls.has(resolved)) continue;
    seenUrls.add(resolved);
    imageUrls.push(resolved);
  }

  let codeSnippet = null;
  for (const match of text.matchAll(/```(?:python|py|bash|sh)?\s*\n([\s\S]*?)```/gi)) {
    const body = match[1].trim();
    if (!/(?:diffusers|DiffusionPipeline|sglang|from_pretrained|pip install)/i.test(body)) continue;
    const lines = body.split('\n');
    if (lines.length > 40) continue;
    codeSnippet = body;
    break;
  }

  return { imageUrls, codeSnippet };
}

function hmacSha256(key, data, encoding) {
  return crypto.createHmac('sha256', key).update(data, 'utf8').digest(encoding);
}

function sha256Hex(data) {
  return crypto.createHash('sha256').update(data).digest('hex');
}

function encodeR2Path(objectKey) {
  return String(objectKey)
    .split('/')
    .filter(Boolean)
    .map(seg => encodeURIComponent(seg))
    .join('/');
}

function signR2PutRequest({
  accountId,
  accessKeyId,
  secretAccessKey,
  bucket,
  objectKey,
  contentType,
  bodyBuffer,
  now = new Date(),
}) {
  const host = `${accountId}.r2.cloudflarestorage.com`;
  const encodedKey = encodeR2Path(objectKey);
  const canonicalUri = `/${bucket}/${encodedKey}`;
  const url = `https://${host}${canonicalUri}`;

  const iso = now.toISOString().replace(/[:-]|\.\d{3}/g, '');
  const amzDate = iso;
  const dateStamp = iso.slice(0, 8);
  const payloadHash = sha256Hex(bodyBuffer);

  const canonicalHeaders =
    `content-type:${contentType}\n` +
    `host:${host}\n` +
    `x-amz-content-sha256:${payloadHash}\n` +
    `x-amz-date:${amzDate}\n`;
  const signedHeaders = 'content-type;host;x-amz-content-sha256;x-amz-date';

  const canonicalRequest = [
    'PUT',
    canonicalUri,
    '',
    canonicalHeaders,
    signedHeaders,
    payloadHash,
  ].join('\n');

  const credentialScope = `${dateStamp}/auto/s3/aws4_request`;
  const stringToSign = [
    'AWS4-HMAC-SHA256',
    amzDate,
    credentialScope,
    sha256Hex(canonicalRequest),
  ].join('\n');

  const kDate = hmacSha256(`AWS4${secretAccessKey}`, dateStamp);
  const kRegion = hmacSha256(kDate, 'auto');
  const kService = hmacSha256(kRegion, 's3');
  const kSigning = hmacSha256(kService, 'aws4_request');
  const signature = hmacSha256(kSigning, stringToSign, 'hex');

  const authorization =
    `AWS4-HMAC-SHA256 Credential=${accessKeyId}/${credentialScope}, ` +
    `SignedHeaders=${signedHeaders}, Signature=${signature}`;

  return {
    url,
    headers: {
      'content-type': contentType,
      'x-amz-content-sha256': payloadHash,
      'x-amz-date': amzDate,
      authorization,
    },
  };
}

function guessExt(imageUrl, contentType) {
  const ct = String(contentType || '').toLowerCase();
  if (ct.includes('webp')) return 'webp';
  if (ct.includes('png')) return 'png';
  if (ct.includes('gif')) return 'gif';
  if (ct.includes('jpeg') || ct.includes('jpg')) return 'jpg';
  const extMatch = String(imageUrl).match(/\.([a-z0-9]+)(?:$|\?)/i);
  return extMatch ? extMatch[1].toLowerCase() : 'png';
}

async function fetchWithTimeout(fetchFn, url, options = {}, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const controller = typeof AbortController === 'function' ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    return await fetchFn(url, {
      ...options,
      ...(controller ? { signal: controller.signal } : {}),
    });
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function uploadBufferToR2({ buffer, contentType, objectKey, r2Config, fetchFn = fetch }) {
  if (!Buffer.isBuffer(buffer) || buffer.length === 0 || buffer.length > MAX_IMAGE_BYTES) {
    throw new Error(`Invalid image size for ${objectKey}`);
  }
  if (!String(contentType || '').toLowerCase().startsWith('image/')) {
    throw new Error(`Invalid content-type "${contentType}" for ${objectKey}`);
  }

  const { url, headers } = signR2PutRequest({
    accountId: r2Config.accountId,
    accessKeyId: r2Config.accessKeyId,
    secretAccessKey: r2Config.secretAccessKey,
    bucket: r2Config.bucket,
    objectKey,
    contentType,
    bodyBuffer: buffer,
  });

  const putRes = await fetchWithTimeout(fetchFn, url, { method: 'PUT', headers, body: buffer });
  if (!putRes.ok) {
    throw new Error(`R2 PUT failed (${putRes.status}) for ${objectKey}`);
  }

  const base = String(r2Config.publicBaseUrl).replace(/\/+$/, '');
  const publicUrl = `${base}/${encodeR2Path(objectKey)}`;
  const headRes = await fetchWithTimeout(fetchFn, publicUrl, { method: 'HEAD' });
  if (!headRes.ok) {
    throw new Error(`R2 public HEAD check failed (${headRes.status}) for ${publicUrl}`);
  }
  return publicUrl;
}

function renderAutoOnboardedCard({
  slug,
  name,
  license,
  repoId,
  isoDate,
  r2Urls = [],
  codeSnippet = null,
}) {
  const hfUrl = `https://huggingface.co/${repoId}`;
  const galleryHtml = r2Urls.length
    ? `\n      <div class="gallery-stack">\n${r2Urls
        .map(
          url =>
            `        <div><img src="${escapeHtml(url)}" class="gallery-item" loading="lazy" alt="Official model showcase preview"></div>`
        )
        .join('\n')}\n      </div>`
    : '';

  const snippetHtml = codeSnippet
    ? `\n      <details class="model-details">
        <summary>Official README Snippet</summary>
        <div class="details-body repo-content">
          <p class="source-note">Auto-extracted from official Hugging Face model card</p>
          <pre><code>${escapeCodeBlock(codeSnippet)}</code></pre>
        </div>
      </details>`
    : '';

  return `    <div id="${escapeHtml(slug)}" class="card" data-auto-onboarded="true" style="border-top: 1px solid rgba(192, 235, 117, 0.35);">
      <div class="model-header">
        <h2 class="model-title">${escapeHtml(name)}</h2>
        <div class="badges"><span class="badge badge-primary">Auto-detected Open</span> <span class="badge badge-gray">${escapeHtml(license)}</span></div>
      </div>
      <p><span>Synced automatically from official Hugging Face repository</span> (<a href="${escapeHtml(hfUrl)}" target="_blank" rel="noopener">${escapeHtml(repoId)}</a>).</p>
      <div class="hardware-specs">
        <div class="spec-item"><span class="dot dot-yellow"></span> <strong>Local status:</strong> <span>No local VRAM minimum verified yet — check the official model card before downloading.</span></div>
        <div class="spec-item"><span class="dot dot-green"></span> <strong>Synced on:</strong> <time datetime="${escapeHtml(isoDate)}">${escapeHtml(isoDate)}</time></div>
      </div>${galleryHtml}
      <div style="display:flex; gap:16px; margin:20px 0; flex-wrap: wrap;">
        <a href="${escapeHtml(hfUrl)}" target="_blank" rel="noopener" class="btn btn-primary">🤗 Official Model Card</a>
      </div>${snippetHtml}
    </div>`;
}

function appendAutoOpenCard(quickstartHtml, cardHtml, slug) {
  if (quickstartHtml.includes(`id="${slug}"`)) return quickstartHtml;
  const endAt = quickstartHtml.indexOf(AUTO_OPEN_END);
  const startAt = quickstartHtml.indexOf(AUTO_OPEN_START);
  if (startAt < 0 || endAt < startAt) return quickstartHtml;
  const existing = quickstartHtml.slice(startAt + AUTO_OPEN_START.length, endAt).trim();
  const inner = existing ? `\n${existing}\n\n${cardHtml}\n    ` : `\n${cardHtml}\n    `;
  return quickstartHtml.slice(0, startAt + AUTO_OPEN_START.length) + inner + quickstartHtml.slice(endAt);
}

function hasValidR2Config(r2Config) {
  return Boolean(
    r2Config
    && r2Config.accountId
    && r2Config.accessKeyId
    && r2Config.secretAccessKey
    && r2Config.bucket
    && r2Config.publicBaseUrl
  );
}

async function onboardOpenModels({
  detections,
  textToImage = [],
  editing = [],
  registry = [],
  quickstartHtml = '',
  date = new Date().toISOString().slice(0, 10),
  r2Config = null,
  fetchFn = fetch,
} = {}) {
  const { matchRegistryEntry } = require('./quickstart-ranking.cjs');
  const isoDate = cleanText(date).slice(0, 10);
  const nextRegistry = registry.map(e => ({ ...e, match: [...(e.match || [])], links: e.links ? { ...e.links } : undefined }));
  let updatedHtml = quickstartHtml;
  const onboarded = [];
  const localeAdditions = {};

  if (!detections || (detections instanceof Map && detections.size === 0)) {
    return { registry: nextRegistry, quickstartHtml: updatedHtml, onboarded, localeAdditions };
  }

  const getDetection = (key) => (detections instanceof Map ? detections.get(key) : detections[key]) || null;
  const seenRepo = new Set();
  const candidates = [...textToImage.slice(0, 10), ...editing.slice(0, 10)];

  let maxOpenOrder = nextRegistry
    .filter(e => e.openWeights === true)
    .reduce((max, e) => Math.max(max, Number(e.order) || 0), 6);

  for (const item of candidates) {
    const rawName = cleanText(item?.name || item?.slug || '');
    if (!rawName) continue;
    const detection = getDetection(rawName.toLowerCase());
    if (!detection || detection.status !== 'open' || !detection.repoId) continue;

    const existing = matchRegistryEntry(item, nextRegistry);
    if (existing && existing.openWeights === true) continue;
    if (seenRepo.has(detection.repoId.toLowerCase())) continue;
    seenRepo.add(detection.repoId.toLowerCase());

    const baseName = stripVariantSuffix(rawName) || rawName;
    const slug = slugifyModel(baseName);

    try {
      let rawLicense = '';
      try {
        const metaRes = await fetchWithTimeout(fetchFn, `https://huggingface.co/api/models/${detection.repoId}`);
        if (metaRes.ok) {
          const metaJson = await metaRes.json();
          rawLicense = metaJson?.cardData?.license || '';
        }
      } catch (err) {
        console.warn(`HF metadata lookup skipped for ${detection.repoId}: ${err.message}`);
      }

      const license = normalizeLicense(rawLicense);
      let assets = { imageUrls: [], codeSnippet: null };
      try {
        const readmeRes = await fetchWithTimeout(fetchFn, `https://huggingface.co/${detection.repoId}/raw/main/README.md`);
        if (readmeRes.ok) {
          const readmeText = await readmeRes.text();
          assets = extractOfficialReadmeAssets(readmeText, detection.repoId);
        }
      } catch (err) {
        console.warn(`HF README lookup skipped for ${detection.repoId}: ${err.message}`);
      }

      const r2Urls = [];
      if (hasValidR2Config(r2Config) && assets.imageUrls.length > 0) {
        for (let i = 0; i < assets.imageUrls.length; i++) {
          const imgUrl = assets.imageUrls[i];
          try {
            const imgRes = await fetchWithTimeout(fetchFn, imgUrl);
            if (!imgRes.ok) continue;
            const contentType = imgRes.headers?.get?.('content-type') || 'image/png';
            if (!String(contentType).toLowerCase().startsWith('image/')) continue;
            const arrayBuf = await imgRes.arrayBuffer();
            const buffer = Buffer.from(arrayBuf);
            if (buffer.length === 0 || buffer.length > MAX_IMAGE_BYTES) continue;
            const ext = guessExt(imgUrl, contentType);
            const objectKey = `auto/${slug}/sample-${i + 1}.${ext}`;
            const uploadedUrl = await uploadBufferToR2({ buffer, contentType, objectKey, r2Config, fetchFn });
            r2Urls.push(uploadedUrl);
          } catch (imgErr) {
            console.warn(`R2 image upload skipped for ${imgUrl}: ${imgErr.message}`);
          }
        }
      }

      const hfUrl = `https://huggingface.co/${detection.repoId}`;
      maxOpenOrder += 1;
      const newEntryData = {
        name: baseName,
        match: [...new Set([baseName.toLowerCase(), rawName.toLowerCase(), slug])],
        openWeights: true,
        license,
        vramTier: null,
        vramLabel: 'Check official HF model card',
        bestFor: 'Auto-detected open-weight leaderboard model',
        localRoute: `#${slug}`,
        links: { hf: hfUrl, github: null, demo: null },
        image: r2Urls[0] || null,
        order: maxOpenOrder,
        source: hfUrl,
        autoOnboarded: true,
      };

      if (existing) {
        Object.assign(existing, {
          ...newEntryData,
          match: [...new Set([...(existing.match || []), ...newEntryData.match])],
          links: { ...(existing.links || {}), hf: hfUrl },
          image: r2Urls[0] || existing.image || null,
        });
      } else {
        nextRegistry.push(newEntryData);
      }

      const cardHtml = renderAutoOnboardedCard({
        slug,
        name: baseName,
        license,
        repoId: detection.repoId,
        isoDate,
        r2Urls,
        codeSnippet: assets.codeSnippet,
      });
      updatedHtml = appendAutoOpenCard(updatedHtml, cardHtml, slug);

      localeAdditions[baseName] = { ar: baseName, es: baseName };
      localeAdditions[detection.repoId] = { ar: detection.repoId, es: detection.repoId };
      if (/[A-Za-z\u00C0-\u024F]/.test(license)) {
        localeAdditions[license] = AUTO_LOCALE_STRINGS[license] || { ar: license, es: license };
      }

      onboarded.push({
        name: baseName,
        slug,
        repoId: detection.repoId,
        license,
        r2Urls,
        hasSnippet: Boolean(assets.codeSnippet),
      });
    } catch (error) {
      console.warn(`Auto-onboard skipped for "${baseName}": ${error.message}`);
    }
  }

  return { registry: nextRegistry, quickstartHtml: updatedHtml, onboarded, localeAdditions };
}

module.exports = {
  AUTO_LOCALE_STRINGS,
  AUTO_OPEN_END,
  AUTO_OPEN_START,
  appendAutoOpenCard,
  extractOfficialReadmeAssets,
  onboardOpenModels,
  renderAutoOnboardedCard,
  signR2PutRequest,
  slugifyModel,
  uploadBufferToR2,
};
