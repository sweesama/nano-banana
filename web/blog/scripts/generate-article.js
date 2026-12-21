import OpenAI from 'openai';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomUUID } from 'node:crypto';
import contentMetadata from '../../../scripts/content-metadata.cjs';
import pageSeo from '../../../scripts/page-seo.cjs';
import hostGuard from '../../../scripts/host-guard.cjs';
import homeLocale from '../../../scripts/home-locale.cjs';
import localeSite from '../../../scripts/locale-site.cjs';

const { SITE_URL, updateSitemapDates, updateArticleSummary } = contentMetadata;
const { HUBS, applyPageSeo, buildPageMetadata, breadcrumbsFor, renderBreadcrumbs, updateTopicHub } = pageSeo;
const { renderLocaleHomepage } = homeLocale;
const { syncLocaleSite } = localeSite;
const { HOST_GUARD_SCRIPT } = hostGuard;

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const BLOG_DIR = path.resolve(__dirname, '..');
const WEB_DIR = path.resolve(BLOG_DIR, '..');
const ROOT_DIR = path.resolve(WEB_DIR, '..');
const QUEUE_PATH = path.join(BLOG_DIR, 'queue.json');
const ARTICLES_PATH = path.join(BLOG_DIR, 'articles.json');
const SEO_RESEARCH_PATH = path.join(BLOG_DIR, 'seo-research.json');
const BLOG_INDEX_PATH = path.join(WEB_DIR, 'blog.html');
const SITEMAP_PATH = path.join(WEB_DIR, 'sitemap.xml');
const SUMMARY_PATHS = ['llms.txt', 'llms-full.txt'].map(file => path.join(WEB_DIR, file));
const DIAGNOSTICS_DIR = process.env.BLOG_DIAGNOSTICS_DIR || path.join(__dirname, '.diagnostics');
const QUEUE_RETRY_DELAY_MS = 24 * 60 * 60 * 1000;
const MAX_QUEUE_FAILURES = 3;
const MAX_TOPICS_PER_RUN = 2;
const PROVIDER_CONFIG = Object.freeze({
  minimax: {
    label: 'MiniMax',
    apiKey: process.env.MINIMAX_API_KEY,
    baseURL: process.env.MINIMAX_BASE_URL || 'https://api.minimaxi.com/v1',
  },
  deepseek: {
    label: 'DeepSeek',
    apiKey: process.env.DEEPSEEK_API_KEY,
    baseURL: process.env.DEEPSEEK_BASE_URL || 'https://api.deepseek.com',
  },
  nvidia: {
    label: 'NVIDIA NIM',
    apiKey: process.env.NVIDIA_API_KEY,
    baseURL: process.env.NVIDIA_BASE_URL || 'https://integrate.api.nvidia.com/v1',
  },
});
const providerClients = new Map();
const MODEL_ROUTE = Symbol('modelRoute');

function parseModelList(value, fallback) {
  const parsed = String(value || '').split(',').map(item => item.trim()).filter(Boolean);
  return parsed.length > 0 ? [...new Set(parsed)] : fallback;
}

// MiniMax M3 writes the article and DeepSeek performs an independent source
// audit. Retired or slow NVIDIA routes can still be supplied through the
// environment, but are not default fallbacks for unattended publishing.
const MODELS = parseModelList(process.env.BLOG_MODEL_LIST, [
  'minimax:MiniMax-M3',
  'deepseek:deepseek-v4-flash',
]);
const VERIFIER_MODELS = parseModelList(process.env.BLOG_VERIFIER_MODEL_LIST, [
  'deepseek:deepseek-v4-flash',
  'minimax:MiniMax-M3',
]);
const API_TIMEOUT_MS = Number(process.env.BLOG_API_TIMEOUT_MS || 180000);
const MAX_MODEL_ATTEMPTS = 2;
const disabledModels = new Set();
const DEPTHS = { brief: [450, 700], standard: [700, 1100], deep: [1100, 1600] };
const BANNED_PHRASES = ['in today\'s rapidly evolving', 'game-changer', 'seamlessly', 'revolutionize', 'it is worth noting', 'delve into', 'unlock the power'];
const ALLOWED_TAGS = new Set(['p', 'h2', 'h3', 'ul', 'ol', 'li', 'pre', 'code', 'strong', 'em', 'blockquote', 'a', 'br']);
const AUTHORITATIVE_SOURCE_HOSTS = new Set([
  'ai.google.dev',
  'blog.google',
  'developers.google.com',
  'developers.openai.com',
  'github.com',
  'huggingface.co',
  'opensource.org',
  'artificialanalysis.ai',
  'www.runpod.io',
  'runpod.io',
  'docs.runpod.io',
  'vast.ai',
  'www.vast.ai',
]);
const SITE_HOST = 'www.nano-banana.live';
const RUNPOD_REFERRAL_URL = 'https://runpod.io?ref=jcni0c53';
const VASTAI_REFERRAL_URL = 'https://cloud.vast.ai/?ref_id=913297';
const CLOUD_GPU_CTA_CATEGORIES = new Set(['Cloud GPU', 'Local Models', 'Hardware', 'Comparisons', 'Cloud & Budget']);
const HOME_LOCALE_STRINGS_PATH = path.join(ROOT_DIR, 'scripts', 'home-locale-strings.cjs');
const LOCALE_PAGES_DIR = path.join(ROOT_DIR, 'scripts', 'locale-pages');
const BLOG_HUB_LOCALE_FILES = [
  'blog.html.json',
  'guides/quickstart.html.json',
  'guides/cloud-deployment.html.json',
  'faq.html.json',
  'benchmarks/index.html.json',
];

function modelsForItem(item) {
  return MODELS;
}

function escapeHtml(value) {
  return String(value ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

function sourceHost(url) {
  try {
    return new URL(url).hostname.toLowerCase();
  } catch {
    return '';
  }
}

function isAuthoritativeExternalSource(url) {
  const host = sourceHost(url);
  return host !== SITE_HOST && AUTHORITATIVE_SOURCE_HOSTS.has(host);
}

function findSeoCluster(item, research) {
  const cluster = research.clusters.find(entry => entry.categories.includes(item.category));
  if (!cluster) throw new Error(`No SEO research cluster matches category: ${item.category}`);
  return cluster;
}

function writeJson(filePath, value) {
  fs.writeFileSync(filePath, `${JSON.stringify(value, null, 2)}\n`, 'utf8');
}

function redactSecrets(value) {
  let text = String(value);
  for (const config of Object.values(PROVIDER_CONFIG)) {
    if (config.apiKey) text = text.replaceAll(config.apiKey, '[REDACTED]');
  }
  return text;
}

function saveDiagnostic(item, phase, details, directory = DIAGNOSTICS_DIR) {
  const { error, ...content } = details;
  const record = {
    recordedAt: new Date().toISOString(),
    topic: item,
    phase,
    ...content,
    ...(error ? { error: {
      message: error.message,
      status: getErrorStatus(error),
      audit: error.audit,
    } } : {}),
  };
  fs.mkdirSync(directory, { recursive: true });
  const slug = String(item?.slug || 'model-response').replace(/[^a-z0-9-]/gi, '_');
  const file = path.join(directory, `${slug}-${phase}-${randomUUID()}.json`);
  fs.writeFileSync(file, redactSecrets(JSON.stringify(record, null, 2)), 'utf8');
  return file;
}

function selectQueueItem(queue, existingSlugs, now = new Date()) {
  return queue
    .filter(item => item.status === 'pending' && !existingSlugs.has(item.slug)
      && (!item.nextAttemptAt || Date.parse(item.nextAttemptAt) <= now.getTime()))
    .sort((a, b) => (a.failureCount || 0) - (b.failureCount || 0)
      || (Date.parse(a.lastAttemptAt) || 0) - (Date.parse(b.lastAttemptAt) || 0))[0];
}

function recordQueueFailure(item, error, now = new Date()) {
  item.failureCount = (item.failureCount || 0) + 1;
  item.lastAttemptAt = now.toISOString();
  item.lastError = redactSecrets(error.message || String(error)).slice(0, 2000);
  if (item.failureCount >= MAX_QUEUE_FAILURES) {
    item.status = 'needs-review';
    delete item.nextAttemptAt;
  } else {
    item.nextAttemptAt = new Date(now.getTime() + QUEUE_RETRY_DELAY_MS).toISOString();
  }
}

async function generateFromQueue(queue, articles, research, {
  now = new Date(), generate = generateArticle, diagnosticsDir = DIAGNOSTICS_DIR,
} = {}) {
  const existingSlugs = new Set(articles.map(article => article.slug));
  let lastError;
  for (let attempt = 0; attempt < MAX_TOPICS_PER_RUN; attempt++) {
    const item = selectQueueItem(queue, existingSlugs, now);
    if (!item) {
      if (lastError) throw lastError;
      return null;
    }
    let article;
    try {
      const cluster = findSeoCluster(item, research);
      article = await generate(item, articles, cluster);
      const structuralScore = scoreArticle(article, item, cluster);
      if (structuralScore < 75) throw new Error(`Structural score ${structuralScore}/100 is below the 75-point publishing threshold.`);
      item.lastAttemptAt = now.toISOString();
      saveDiagnostic(item, 'validated', { article, structuralScore }, diagnosticsDir);
      return { item, article, structuralScore };
    } catch (error) {
      // Provider outages must not consume a topic's editorial retry budget.
      if (['auth', 'unconfigured', 'permanent', 'transient', 'timeout'].includes(classifyModelError(error))) {
        saveDiagnostic(item, 'provider-failure', { article, error }, diagnosticsDir);
        throw error;
      }
      recordQueueFailure(item, error, now);
      saveDiagnostic(item, 'queue-failure', { article, error }, diagnosticsDir);
      lastError = error;
      console.warn(`Deferred ${item.slug} after failure ${item.failureCount}/${MAX_QUEUE_FAILURES}: ${error.message}`);
    }
  }
  throw lastError;
}

function parseJson(text) {
  const cleaned = text.replace(/^```json\s*/i, '').replace(/\s*```$/i, '').trim();
  const start = cleaned.indexOf('{');
  const end = cleaned.lastIndexOf('}');
  if (start < 0 || end < start) throw new Error('Model did not return a JSON object.');
  return JSON.parse(cleaned.slice(start, end + 1));
}

function getErrorStatus(error) {
  return Number(error?.status || error?.response?.status || 0);
}

function isJsonModeUnsupported(error) {
  return getErrorStatus(error) === 400 && /response[_ -]?format|json[_ -]?object|structured output/i.test(error?.message || '');
}

function parseModelRoute(routeName) {
  const raw = String(routeName || '').trim();
  const separator = raw.indexOf(':');
  if (separator > 0) {
    const provider = raw.slice(0, separator);
    const model = raw.slice(separator + 1);
    if (PROVIDER_CONFIG[provider] && model) return { provider, model, routeName: raw };
  }
  return { provider: 'nvidia', model: raw, routeName: raw };
}

function getProviderClient(provider) {
  const config = PROVIDER_CONFIG[provider];
  if (!config?.apiKey) return null;
  if (!providerClients.has(provider)) {
    providerClients.set(provider, new OpenAI({
      apiKey: config.apiKey,
      baseURL: config.baseURL,
      maxRetries: 0,
    }));
  }
  return providerClients.get(provider);
}

function verifierModelsForAuthor(authorRoute) {
  const authorProvider = authorRoute ? parseModelRoute(authorRoute).provider : '';
  const independent = VERIFIER_MODELS.filter(routeName => parseModelRoute(routeName).provider !== authorProvider);
  return independent.length > 0 ? independent : VERIFIER_MODELS;
}

function resolveMaxTokens(provider, label, requested) {
  if (provider === 'minimax') {
    // M3's reasoning tokens share the completion budget. A 7k ceiling can cut
    // otherwise valid long-form JSON midway through a quoted HTML string.
    return Math.max(requested, label === 'source-audit' ? 16384 : 24576);
  }
  if (provider === 'deepseek' && label === 'source-audit') {
    return Math.max(requested, 12288);
  }
  return requested;
}

function classifyModelError(error) {
  const status = getErrorStatus(error);
  const message = error?.message || '';
  if (['PROVIDER_UNCONFIGURED', 'PROVIDER_UNAVAILABLE'].includes(error?.code)) return 'unconfigured';
  if (status === 401 || status === 403) return 'auth';
  if (status === 404 || status === 410 || status === 400) return 'permanent';
  if (status === 429 || status >= 500 || /quota|RESOURCE_EXHAUSTED|high demand/i.test(message)) return 'transient';
  if (/AbortError|aborted|timeout/i.test(message)) return 'timeout';
  if (/Connection|ECONNRESET|socket|network|fetch/i.test(message)) return 'transient';
  if (error instanceof SyntaxError || /JSON object|JSON.parse|Unexpected token|Unexpected end/i.test(message)) return 'retryable-output';
  return 'unknown';
}

const DANGLING_DESCRIPTION_ENDING = /(?:\b(?:and|or|but|nor|so|yet|with|without|for|to|of|in|on|at|by|from|into|through|including|covering|a|an|the)|\b(?:such as|as well as))[\s,;:\-]*[.!?]?$/i;

function hasDanglingDescriptionEnding(value) {
  return DANGLING_DESCRIPTION_ENDING.test(String(value || '').trim());
}

function finishDescription(value) {
  let result = String(value || '').trim().replace(/[\s,;:\-]+$/g, '');
  while (result && hasDanglingDescriptionEnding(result)) {
    result = result.replace(DANGLING_DESCRIPTION_ENDING, '').trim().replace(/[\s,;:\-]+$/g, '');
  }
  if (!result) return '';
  return /[.!?]$/.test(result) ? result : `${result}.`;
}

function normalizeDescription(value, maxLength = 170) {
  const compact = String(value || '').replace(/\s+/g, ' ').trim();
  const finished = finishDescription(compact);
  if (finished.length <= maxLength) return finished;
  const candidate = compact.slice(0, maxLength - 1);
  const sentenceBoundary = Math.max(candidate.lastIndexOf('. '), candidate.lastIndexOf('! '), candidate.lastIndexOf('? '));
  const wordBoundary = candidate.lastIndexOf(' ');
  const cutAt = sentenceBoundary >= 100 ? sentenceBoundary + 1 : wordBoundary;
  return finishDescription(candidate.slice(0, cutAt > 0 ? cutAt : maxLength - 1));
}

function normalizeTitle(value) {
  // Length is repaired by the editor; slicing words can destroy the title's meaning.
  return String(value || '').replace(/\s+/g, ' ').trim();
}

function hasDanglingTitleEnding(value) {
  return /\b(?:and|or|versus|vs\.?|should you)$/i.test(String(value || '').trim().replace(/[:,;\-]+$/g, '').trim());
}

async function requestJsonModel(model, messages, { label, temperature, maxTokens }) {
  if (disabledModels.has(model)) throw new Error(`Model ${model} is disabled for this run.`);
  const route = parseModelRoute(model);
  const client = getProviderClient(route.provider);
  if (!client) {
    disabledModels.add(model);
    const error = new Error(`${PROVIDER_CONFIG[route.provider]?.label || route.provider} API key is not configured.`);
    error.code = 'PROVIDER_UNCONFIGURED';
    throw error;
  }
  let lastError;
  let retryInstruction;
  for (let attempt = 1; attempt <= MAX_MODEL_ATTEMPTS; attempt++) {
    let responseText = '';
    let finishReason;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(new Error(`Model timeout after ${Math.round(API_TIMEOUT_MS / 1000)}s`)), API_TIMEOUT_MS);
    const payload = {
      model: route.model,
      // MiniMax rejects an exact zero; 0.01 keeps fact-checking deterministic
      // while remaining inside its documented (0, 1] range.
      temperature: route.provider === 'minimax' ? Math.max(temperature, 0.01) : temperature,
      top_p: 0.95,
      max_tokens: resolveMaxTokens(route.provider, label, maxTokens),
      response_format: { type: 'json_object' },
      messages: retryInstruction ? [...messages, { role: 'user', content: retryInstruction }] : messages,
      ...(route.provider === 'minimax' ? { reasoning_split: true } : {}),
      ...(route.provider === 'deepseek' ? {
        thinking: { type: label === 'source-audit' ? 'enabled' : 'disabled' },
        ...(label === 'source-audit' ? { reasoning_effort: 'low' } : {}),
      } : {}),
    };
    try {
      console.log(`[${label}] Trying ${model} (${attempt}/${MAX_MODEL_ATTEMPTS})...`);
      let response;
      try {
        response = await client.chat.completions.create(payload, { signal: controller.signal });
      } catch (error) {
        if (!isJsonModeUnsupported(error)) throw error;
        console.log(`[${label}] ${model} does not accept response_format; retrying with prompt-enforced JSON.`);
        response = await client.chat.completions.create({ ...payload, response_format: undefined }, { signal: controller.signal });
      }
      responseText = response.choices?.[0]?.message?.content || '';
      finishReason = response.choices?.[0]?.finish_reason;
      if (!responseText.trim()) {
        throw new Error(`Model did not return a JSON object (empty content, finish_reason=${finishReason || 'unknown'}).`);
      }
      const data = parseJson(responseText);
      Object.defineProperty(data, MODEL_ROUTE, { value: model, enumerable: false, configurable: true });
      console.log(`[${label}] ${model} returned valid JSON.`);
      return data;
    } catch (error) {
      lastError = error;
      const kind = classifyModelError(error);
      saveDiagnostic(null, label, { model, attempt, finishReason, rawResponse: responseText || undefined, error });
      if (kind === 'retryable-output') {
        retryInstruction = 'The last response was not valid JSON. Return one JSON object only. Escape double quotes and line breaks inside string values; do not include raw control characters or markdown fences.';
      }
      const status = getErrorStatus(error);
      const summary = status ? `HTTP ${status}` : (error.message || 'Unknown error');
      console.warn(`[${label}] ${model} failed: ${summary}`);
      if (kind === 'unconfigured' || kind === 'auth') {
        disabledModels.add(model);
        console.warn(`[${label}] ${model} is unavailable; trying another provider.`);
        break;
      }
      if (kind === 'permanent') {
        disabledModels.add(model);
        console.warn(`[${label}] ${model} is disabled for the remainder of this run.`);
        break;
      }
      if (kind === 'timeout') {
        disabledModels.add(model);
        console.warn(`[${label}] ${model} timed out and is disabled for the remainder of this run.`);
        break;
      }
      if (attempt < MAX_MODEL_ATTEMPTS && ['transient', 'retryable-output', 'unknown'].includes(kind)) {
        await new Promise(resolve => setTimeout(resolve, kind === 'transient' ? 12000 : 3000));
        continue;
      }
      break;
    } finally {
      clearTimeout(timeout);
    }
  }
  throw lastError || new Error(`Model ${model} failed.`);
}

function sanitizeHtml(input) {
  const codeBlocks = [];
  const protectedInput = String(input || '').replace(/<pre\b[^>]*>\s*<code\b[^>]*>([\s\S]*?)<\/code>\s*<\/pre>/gi, (_full, code) => {
    const safeCode = String(code)
      .replace(/&(?!(?:amp|lt|gt|quot|#39);)/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
    const token = `@@NANO_CODE_BLOCK_${codeBlocks.length}@@`;
    codeBlocks.push(`<pre><code>${safeCode}</code></pre>`);
    return token;
  });
  const sanitized = protectedInput
    .replace(/<!--([\s\S]*?)-->/g, '')
    .replace(/<(script|style|iframe|object|embed|form|input|button)[^>]*>[\s\S]*?<\/\1>/gi, '')
    .replace(/<\/?([a-z0-9-]+)([^>]*)>/gi, (full, tag, attrs) => {
      const lower = tag.toLowerCase();
      if (!ALLOWED_TAGS.has(lower)) return '';
      if (full.startsWith('</')) return `</${lower}>`;
      if (lower === 'a') {
        const hrefMatch = attrs.match(/href\s*=\s*["']([^"']+)["']/i);
        const href = hrefMatch ? hrefMatch[1] : '#';
        const safeHref = /^(https?:\/\/|\/|\.\.\/|#)/i.test(href) ? href : '#';
        const external = /^https?:\/\//i.test(safeHref);
        return `<a href="${escapeHtml(safeHref)}"${external ? ' target="_blank" rel="noopener"' : ''}>`;
      }
      if (lower === 'br') return '<br>';
      return `<${lower}>`;
    })
    .trim();
  return sanitized.replace(/@@NANO_CODE_BLOCK_(\d+)@@/g, (_full, index) => codeBlocks[Number(index)] || '');
}

function formatDisplayDate(isoDate) {
  const date = new Date(`${isoDate}T00:00:00Z`);
  return Number.isNaN(date.getTime())
    ? isoDate
    : date.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' });
}

function countWords(value) {
  return String(value).replace(/<[^>]+>/g, ' ').trim().split(/\s+/).filter(Boolean).length;
}

function findAbsoluteProductClaim(value) {
  const text = String(value)
    .replace(/<\/(?:p|li|h[23]|blockquote|pre)>/gi, '\n')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&(?:apos|#39|#x27);/gi, "'")
    .replace(/[^\S\n]+/g, ' ');
  const patterns = [
    /\bnever fails\b/ig,
    /\bunlimited\s+(?:usage|requests?|access|credits?|storage|generations?|downloads?)\b/ig,
    /\bguaranteed\s+(?:results?|quality|accuracy|availability|uptime|success)\b/ig,
    /\balways\s+(?:works?|available|free|accurate|secure|private|succeeds?|produces?|delivers?|supports?)\b/ig,
  ];
  for (const pattern of patterns) {
    for (const match of text.matchAll(pattern)) {
      const prefix = text.slice(Math.max(0, match.index - 120), match.index).split(/[.!?;:\n]/).pop();
      const suffix = text.slice(match.index + match[0].length, match.index + match[0].length + 100);
      // Recognize explicit absence, without exempting other claims in the sentence.
      const negatedBefore = /\b(?:no|without)\s+(?:(?:a|an|any|documented|contractual|explicit|evidence|promise|of)\s+){0,4}$/i.test(prefix)
        || /\b(?:not|never|cannot|can't|doesn't|don't|isn't|aren't|won't)\s+(?:(?:be|offer|offers|offered|provide|provides|provided|promise|promises|promised|include|includes|included|assume|expect|claim|claims|claimed|have|has|imply|implies|implied|currently|necessarily|explicitly)\s+){0,5}$/i.test(prefix);
      const negatedAfter = /^\s+(?:is|are|was|were)\s+not\s+(?:included|offered|provided|promised|documented|available|assured|established)\b/i.test(suffix);
      if (!negatedBefore && !negatedAfter) return match[0];
    }
  }
  return '';
}

function countQuickstartLinks(content) {
  return (String(content || '').match(/<a\b[^>]*href=["'][^"']*\/guides\/quickstart\.html(?:[#?][^"']*)?["']/gi) || []).length;
}

function hasTitleKeyword(title, item, cluster) {
  const lower = String(title || '').toLowerCase();
  if (item?.titleTerm && lower.includes(item.titleTerm.toLowerCase())) return true;
  return cluster.primaryTerms.some(term => lower.includes(term.toLowerCase()));
}

function scoreArticle(article, item, cluster) {
  const text = `${article.title} ${article.description} ${article.content}`.toLowerCase();
  const [minWords] = DEPTHS[item.depth] || DEPTHS.standard;
  const primaryTermInTitle = hasTitleKeyword(article.title, item, cluster);
  const primaryTermInBody = (item?.titleTerm && article.content.toLowerCase().includes(item.titleTerm.toLowerCase()))
    || cluster.primaryTerms.some(term => article.content.toLowerCase().includes(term.toLowerCase()));
  const internalLinkCount = (article.content.match(/href=["'](?:\.\.\/|\/|https:\/\/www\.nano-banana\.live)/gi) || []).length;
  const quickstartLinkCount = countQuickstartLinks(article.content);
  const hasFaqSection = /<h2\b[^>]*>\s*FAQ\s*<\/h2>/i.test(article.content);
  let score = 0;
  if (article.title.length >= 35 && article.title.length <= 70) score += 15;
  if (article.description.length >= 100 && article.description.length <= 170) score += 10;
  if (countWords(article.content) >= minWords) score += 20;
  if ((article.content.match(/<h2>/g) || []).length >= 2) score += 15;
  if ((article.content.match(/<a /g) || []).length >= 2) score += 10;
  if ((article.content.match(/<li>/g) || []).length >= 3) score += 10;
  if (primaryTermInTitle) score += 10;
  if (primaryTermInBody) score += 5;
  if (internalLinkCount >= 2) score += 5;
  if (quickstartLinkCount >= 2) score += 5;
  if (hasFaqSection) score += 5;
  if (!BANNED_PHRASES.some(phrase => text.includes(phrase))) score += 5;
  return Math.min(score, 100);
}

function validateArticle(article, item, cluster) {
  const required = ['title', 'description', 'content'];
  for (const field of required) {
    if (typeof article[field] !== 'string' || !article[field].trim()) throw new Error(`Missing article field: ${field}`);
  }
  if (article.title.length > 80) throw new Error('Title is too long.');
  if (hasDanglingTitleEnding(article.title)) throw new Error('Title ends with an incomplete phrase.');
  if (article.description.length > 180) throw new Error('Description is too long.');
  if (hasDanglingDescriptionEnding(article.description)) throw new Error('Description ends with an incomplete phrase.');
  if (/<(script|iframe|object|embed|form)\b/i.test(article.content)) throw new Error('Unsafe HTML detected.');
  if (/<a\b[^>]*>(?:(?!<\/a>)[\s\S])*<a\b/i.test(article.content)) throw new Error('Nested anchor detected.');
  if (/href=["']#["']/i.test(article.content)) throw new Error('Placeholder link detected.');
  for (const tag of ['a', 'pre', 'code']) {
    const opens = (article.content.match(new RegExp(`<${tag}\\b`, 'gi')) || []).length;
    const closes = (article.content.match(new RegExp(`</${tag}>`, 'gi')) || []).length;
    if (opens !== closes) throw new Error(`Unbalanced <${tag}> tags.`);
  }
  if (!hasTitleKeyword(article.title, item, cluster)) throw new Error('Title does not contain a researched primary keyword.');
  if (cluster.internalLinks.filter(url => article.content.includes(url)).length < 2) throw new Error('Article does not contain at least two researched internal links.');
  if (countQuickstartLinks(article.content) < 2) throw new Error('Article must link to /guides/quickstart.html in both the intro and conclusion.');
  if (item.sourceUrls.filter(url => article.content.includes(url)).length !== item.sourceUrls.length) throw new Error('Article does not cite every required source near the relevant claim.');
  if (!item.sourceUrls.some(isAuthoritativeExternalSource)) throw new Error('Queue item needs at least one approved authoritative external source.');
  if (/\b(?:we tested|our tests show|our customers|users say)\b/i.test(article.content)) throw new Error('Unsubstantiated first-party experience or testimonial claim detected.');
  const absoluteClaim = findAbsoluteProductClaim(article.content);
  if (absoluteClaim) throw new Error(`Absolute product claim detected: "${absoluteClaim}".`);
  if (/\bfree tier\b/i.test(article.content) && !item.sourceUrls.some(url => url.includes('ai.google.dev/gemini-api/docs/pricing'))) {
    throw new Error('A free-tier claim requires the live Gemini pricing page as a source.');
  }
}

function isRepairableContentError(error) {
  return /title is too long|title ends with an incomplete phrase|researched primary keyword|researched internal links|quickstart\.html|cite every required source|absolute product claim|free-tier claim|first-party experience|testimonial claim/i.test(error?.message || '');
}

function extractRelevantSourceText(value, keyword = '', maxChars = 12000) {
  const text = String(value || '').replace(/\s+/g, ' ').trim();
  if (text.length <= maxChars) return text;

  const lower = text.toLowerCase();
  const stopWords = new Set(['about', 'after', 'before', 'guide', 'image', 'using', 'with', 'workflow']);
  const keywordTerms = String(keyword || '')
    .toLowerCase()
    .split(/[^a-z0-9_.-]+/)
    .filter(term => term.length >= 5 && !stopWords.has(term));
  const anchors = [...new Set([
    String(keyword || '').toLowerCase(),
    'client.interactions.create',
    'client.models.generate_content',
    'response_format',
    'response format',
    'mime_type',
    'aspect_ratio',
    'image editing',
    'text-and-image',
    'input image',
    'base64',
    'synthid',
    'breaking changes',
    ...keywordTerms,
  ].filter(term => term.length >= 5))];

  const ranges = [{ start: 0, end: Math.min(text.length, 1400), priority: -1 }];
  anchors.forEach((anchor, priority) => {
    let cursor = 0;
    let matches = 0;
    while (matches < 2) {
      const index = lower.indexOf(anchor, cursor);
      if (index < 0) break;
      ranges.push({
        start: Math.max(0, index - 650),
        end: Math.min(text.length, index + anchor.length + 1550),
        priority,
      });
      cursor = index + anchor.length;
      matches += 1;
    }
  });

  const selected = [];
  let estimatedLength = 0;
  for (const range of ranges.sort((a, b) => a.priority - b.priority)) {
    const overlap = selected.some(existing => range.start <= existing.end && range.end >= existing.start);
    if (overlap) continue;
    const length = range.end - range.start;
    if (estimatedLength + length > maxChars && selected.length > 0) continue;
    selected.push(range);
    estimatedLength += length;
  }

  const ordered = selected.sort((a, b) => a.start - b.start);
  const excerpts = ordered.map(range => text.slice(range.start, range.end));
  return excerpts.join(' [...] ').slice(0, maxChars).trim();
}

async function fetchSourceNotes(urls, keyword = '') {
  if (!Array.isArray(urls) || urls.length < 2) throw new Error('Every queue item needs at least two source URLs.');
  if (!urls.some(isAuthoritativeExternalSource)) throw new Error('No approved authoritative external source is configured.');

  return Promise.all(urls.map(async (url, index) => {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 20000);
    try {
      const response = await fetch(url, {
        headers: {
          accept: 'text/html,application/json,text/plain',
          'user-agent': 'NanoBananaSourceCheck/1.0 (+https://www.nano-banana.live/about.html)',
        },
        redirect: 'follow',
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const raw = await response.text();
      const text = raw
        .replace(/<script[\s\S]*?<\/script>/gi, ' ')
        .replace(/<style[\s\S]*?<\/style>/gi, ' ')
        .replace(/<[^>]+>/g, ' ')
        .replace(/&nbsp;|&#160;/gi, ' ')
        .replace(/&amp;/gi, '&')
        .replace(/\s+/g, ' ')
        .trim();
      if (text.length < 200) throw new Error('source text is too short to verify claims');
      return { index: index + 1, url, text: extractRelevantSourceText(text, keyword) };
    } catch (error) {
      throw new Error(`Required source unavailable: ${url} (${error.message})`);
    } finally {
      clearTimeout(timeout);
    }
  }));
}

function promptFor(item, existingArticles, sourceRecords, cluster, requiredTerm) {
  const [minWords, maxWords] = DEPTHS[item.depth] || DEPTHS.standard;
  const existingTitles = existingArticles.map(article => article.title).join(' | ');
  const sourceNotes = sourceRecords.map(source => `[SOURCE ${source.index}] ${source.url}\n${source.text}`).join('\n\n');
  const searchQueries = Array.isArray(item.searchQueries) && item.searchQueries.length
    ? item.searchQueries
    : [item.keyword];
  const needsCloudStep = ['Local Models', 'Cloud GPU', 'Troubleshooting'].includes(item.category);
  const cloudStepRule = needsCloudStep
    ? `\n- End the article with a "Next step" paragraph linking https://www.nano-banana.live/guides/cloud-deployment.html for readers whose local VRAM is insufficient, together with the required https://www.nano-banana.live/guides/quickstart.html conclusion link.`
    : '';
  return `You write an accurate English-first technical article for Nano Banana, a site about Gemini image APIs and open-weight local image models.

Topic keyword: ${item.keyword}
Real search queries this page must answer: ${searchQueries.join(' | ')}
Category: ${item.category}
Target length: ${minWords}-${maxWords} words
Required sources: ${item.sourceUrls.join(', ')}
Primary SEO terms: ${cluster.primaryTerms.join(', ')}
Required title phrase (must appear verbatim, case-insensitive, in the title): "${requiredTerm}"
Related SEO terms: ${cluster.relatedTerms.join(', ')}
Search intent: ${cluster.intent}
Preferred internal links: ${cluster.internalLinks.join(', ')}
Source notes fetched at generation time:
${sourceNotes}
Existing article titles to avoid repeating: ${existingTitles}

Return JSON only with exactly these fields:
{"title":"...","description":"...","content":"..."}

Content rules:
- Return article body HTML only, without h1, html, head, body, style, script, or markdown fences.
- Use h2, h3, p, ul, ol, li, pre, code, strong, em, blockquote, and a tags only.
- Include at least two h2 headings, one practical list, and concrete steps or comparisons.
- The title MUST contain the required title phrase above, word-for-word (case-insensitive), and should read naturally as the searcher's question or task. Do not append generic category phrases; use related terms only where they help the reader.
- Write a complete, concise title of 35-70 characters. Do not leave an unfinished question or cut off a phrase to meet the length.
- Make the opening paragraph a direct 40-60 word answer that names the main query (featured-snippet / AI-overview friendly); never stuff keywords or write a generic introduction.
- Add a closing <h2>FAQ</h2> section answering 2-3 of the real search queries above as <h3>Question?</h3> followed by <p>Answer</p>, using only evidence already present in the supplied sources.
- Include at least two links from the preferred internal-link list with descriptive anchor text, and link to https://www.nano-banana.live/guides/quickstart.html both in the opening section (intro) and again in the closing section (conclusion).${cloudStepRule}
- Cite claims by linking to source URLs near the relevant discussion. Do not add a Sources section — the publishing script generates one automatically.
- Treat the supplied source text as the complete evidence boundary. A fact absent from it must be omitted or explicitly labeled unknown.
- Keep volatile prices, quotas, rankings, and availability dated and linked to the source that states them.
- Do not mention prices, costs, free tiers, quotas, or regional availability unless the supplied evidence includes an official source that states the claim.
- For executable API examples, use only the API surface and field names shown in the supplied evidence. Do not mention or compare alternative or older API names unless the evidence explicitly discusses both.
- Do not add environment auto-loading behavior, request-size limits, rate-limit advice, retry policy, model compatibility, or extra allowed values unless the supplied evidence states them.
- If the evidence does not contain the exact syntax needed for a runnable example, explain the boundary and link the official source instead of inventing code.
- When relevant official evidence describes provenance labeling or breaking API changes, summarize the practical implication with a nearby citation.
- For benchmark or Elo topics, prefer explaining how to interpret the metric. Do not reproduce a live ranking table, exact current ranks, prices, sample counts, confidence intervals, or model scores when fetched sources show different snapshots. Hypothetical numbers must be explicitly labeled as examples.
- A keyword may appear as a question, but answer it directly. Never imply that an API client makes a hosted model local or offline.
- Always close every HTML tag properly. Close <a> tags with </a>, never use <a href="#"> as a closing tag.
- Put code samples inside <pre><code> blocks and HTML-escape literal angle brackets inside code.
- Never invent benchmark scores, model release status, API prices, hardware requirements, or product features. If a source does not confirm a detail, say that it is unknown.
- Clearly distinguish cloud APIs from local open-weight models.
- Mention Nano Banana naturally only when relevant. Do not keyword-stuff.
- Avoid generic AI phrases such as “game-changer”, “seamlessly”, “delve into”, and “unlock the power”.
- Do not claim first-hand testing unless the source or site content explicitly supports it.
- Do not assert universal reliability, unlimited usage, or guaranteed product outcomes. Describe only the commitments and limitations documented by the supplied evidence.
- Write for a technically curious beginner and keep the advice actionable.`;
}

async function verifyArticle(article, item, sourceRecords) {
  const evidence = sourceRecords.map(source => `[SOURCE ${source.index}] ${source.url}\n${source.text}`).join('\n\n');
  const messages = [
      {
        role: 'system',
        content: 'You are a strict publication fact checker. Treat the supplied source excerpts as the only evidence for factual product claims. Return JSON only.',
      },
      {
        role: 'user',
        content: `Audit this proposed article before automatic publication.

Topic: ${item.keyword}
Title: ${article.title}
Description: ${article.description}
Article HTML:
${article.content}

Allowed evidence:
${evidence}

Return exactly:
{"verdict":"pass|fail","unsupportedClaims":[],"contradictions":[],"missingQualifications":[]}

Fail when a claim about model identity, capabilities, weights, license, pricing, quota, ranking, release status, hardware, API syntax, or provider policy is absent from or contradicted by the evidence. Fail undated volatile numbers, claims of first-hand testing without evidence, universal superiority claims, and language that confuses a local API client with local inference. General workflow advice does not need a citation.`,
      },
    ];
  let lastError;
  for (const verifierModel of verifierModelsForAuthor(article[MODEL_ROUTE])) {
    if (disabledModels.has(verifierModel)) continue;
    let audit;
    try {
      audit = await requestJsonModel(verifierModel, messages, {
        label: 'source-audit',
        temperature: 0,
        maxTokens: 1800,
      });
    } catch (error) {
      lastError = error;
      saveDiagnostic(item, 'source-audit', { model: verifierModel, article, error, sourceRecords });
      continue;
    }
    const issueCount = ['unsupportedClaims', 'contradictions', 'missingQualifications']
      .reduce((total, key) => total + (Array.isArray(audit[key]) ? audit[key].length : 1), 0);
    if (audit.verdict !== 'pass' || issueCount > 0) {
      const auditError = new Error(`Source audit failed: ${JSON.stringify(audit)}`);
      auditError.audit = audit;
      throw auditError;
    }
    return;
  }
  throw lastError || Object.assign(new Error('All verifier models were unavailable.'), { code: 'PROVIDER_UNAVAILABLE' });
}

function prepareArticle(article, item, cluster, requiredTerm) {
  const originalTitle = article.title;
  const originalDescription = article.description;
  article.title = normalizeTitle(article.title, requiredTerm);
  article.description = normalizeDescription(article.description);
  if (article.title !== originalTitle) {
    console.log(`Normalized title whitespace from ${String(originalTitle || '').length} to ${article.title.length} characters.`);
  }
  if (article.description !== originalDescription) {
    console.log(`Shortened meta description from ${String(originalDescription || '').length} to ${article.description.length} characters.`);
  }
  article.content = sanitizeHtml(article.content);
  validateArticle(article, item, cluster);
  return article;
}

function repairArticleAfterAudit(article, item, sourceRecords, cluster, requiredTerm, audit) {
  const evidence = sourceRecords.map(source => `[SOURCE ${source.index}] ${source.url}\n${source.text}`).join('\n\n');
  const searchQueries = Array.isArray(item.searchQueries) && item.searchQueries.length
    ? item.searchQueries
    : [item.keyword];
  const needsCloudStep = ['Local Models', 'Cloud GPU', 'Troubleshooting'].includes(item.category);
  return repairArticleAfterAuditLoop(article, item, sourceRecords, cluster, requiredTerm, audit, evidence, searchQueries, needsCloudStep);
}

async function repairArticleAfterAuditLoop(article, item, sourceRecords, cluster, requiredTerm, audit, evidence, searchQueries, needsCloudStep) {
  let currentArticle = article;
  let currentAudit = audit;
  let lastError;
  const repairModels = MODELS.filter(model => !disabledModels.has(model));
  for (const repairModel of repairModels) {
    if (disabledModels.has(repairModel)) continue;
    const messages = [
      {
        role: 'system',
        content: 'You are a conservative publication editor. Revise an article to resolve every fact-check issue using only the supplied evidence. Return JSON only.',
      },
      {
        role: 'user',
        content: `Revise this article after a failed source audit.

Topic: ${item.keyword}
Real search queries this page must answer: ${searchQueries.join(' | ')}
Required title phrase: ${requiredTerm}
Required source URLs: ${item.sourceUrls.join(', ')}
Required internal links: ${cluster.internalLinks.join(', ')}
Audit findings: ${JSON.stringify(currentAudit)}

Current article:
${JSON.stringify(currentArticle)}

Allowed evidence:
${evidence}

Return exactly {"title":"...","description":"...","content":"..."}.
Write a natural title of 35-70 characters that reads like the searcher's question or task without generic category suffixes; rewrite it concisely instead of truncating words.
Keep a direct 40-60 word opening answer naming the query, a closing <h2>FAQ</h2> answering 2-3 search queries from supplied evidence only, and links to https://www.nano-banana.live/guides/quickstart.html in both the intro and conclusion.${needsCloudStep ? ' Preserve a closing Next step paragraph linking https://www.nano-banana.live/guides/cloud-deployment.html for insufficient VRAM.' : ''}
Avoid repeating an absolute-product phrase flagged in the findings, including in a negation or heading. Use neutral wording about documented commitments or unknown limitations instead.
Treat every audit finding as a deletion or correction instruction. Do not retain a disputed claim merely because it is generally plausible, and do not replace it with a nearby unsupported detail. Remove unsupported or conflicting ranks, scores, prices, sample counts, open-weight labels, and model status claims. Do not mention prices, costs, free tiers, quotas, regional availability, environment auto-loading, request-size limits, rate-limit advice, retry policy, model compatibility, alternative API names, or extra allowed values unless an official supplied source explicitly states them. For API code, preserve only the exact documented API surface and field names. If exact executable syntax is absent from the evidence, omit the code rather than guessing. When relevant evidence documents provenance labels or breaking API changes, include the practical implication with a nearby citation. For benchmark topics, explain the interpretation method and snapshot drift without copying a current leaderboard table. Preserve every required source URL, at least two required internal links in relevant anchor tags, and links to https://www.nano-banana.live/guides/quickstart.html in both the intro and conclusion. Keep the title phrase verbatim. Use valid article-body HTML only.`,
      },
    ];
    let repaired;
    try {
      console.log(`[source-repair] Revising with ${repairModel}...`);
      repaired = await requestJsonModel(repairModel, messages, {
        label: 'source-repair',
        temperature: 0.15,
        maxTokens: 7000,
      });
      prepareArticle(repaired, item, cluster, requiredTerm);
      await verifyArticle(repaired, item, sourceRecords);
      console.log(`[source-repair] ${repairModel} passed the second source audit.`);
      return repaired;
    } catch (error) {
      lastError = error;
      saveDiagnostic(item, 'source-repair', { model: repairModel, article: repaired || currentArticle, error, sourceRecords });
      console.warn(`[source-repair] ${repairModel} revision failed: ${error.message}`);
      if (repaired) {
        currentArticle = repaired;
        currentAudit = error.audit || {
          verdict: 'fail',
          unsupportedClaims: [],
          contradictions: [],
          missingQualifications: [error.message],
        };
        console.log('[source-repair] Passing the latest revision and audit findings to the next editor.');
      }
    }
  }
  throw lastError || Object.assign(new Error('All configured models failed to repair the source audit findings.'), { code: 'PROVIDER_UNAVAILABLE' });
}

async function generateArticle(item, existingArticles, cluster) {
  const sourceRecords = await fetchSourceNotes(item.sourceUrls, item.keyword);
  const requiredTerm = item.titleTerm || cluster.primaryTerms[0];
  let lastError;
  for (const model of modelsForItem(item)) {
    if (disabledModels.has(model)) continue;
    let article;
    try {
      article = await requestJsonModel(model, [
          { role: 'system', content: 'You produce precise, source-aware technical HTML articles. Output valid JSON only.' },
          { role: 'user', content: promptFor(item, existingArticles, sourceRecords, cluster, requiredTerm) }
        ], {
        label: 'article',
        temperature: 0.25,
        maxTokens: 7000,
      });
    } catch (error) {
      lastError = error;
      saveDiagnostic(item, 'generation', { model, error });
      console.warn(`Model ${model} failed to respond: ${error.message}`);
      continue;
    }
    try {
      try {
        prepareArticle(article, item, cluster, requiredTerm);
      } catch (error) {
        if (!isRepairableContentError(error)) throw error;
        saveDiagnostic(item, 'preparation', { model, article, error, sourceRecords });
        article = await repairArticleAfterAudit(article, item, sourceRecords, cluster, requiredTerm, {
          verdict: 'fail',
          unsupportedClaims: [],
          contradictions: [],
          missingQualifications: [error.message],
        });
        return article;
      }
      try {
        await verifyArticle(article, item, sourceRecords);
      } catch (error) {
        if (!error.audit) throw error;
        // 排行榜快照最容易发生数据漂移；与其反复修补数字，不如换模型重新生成一篇不依赖易变数字的文章。
        if (item.category === 'Benchmarks') throw error;
        article = await repairArticleAfterAudit(article, item, sourceRecords, cluster, requiredTerm, error.audit);
      }
    } catch (error) {
      lastError = error;
      console.warn(`Model ${model} produced invalid content: ${error.message}`);
      saveDiagnostic(item, 'validation', { model, article, error, sourceRecords });
      continue;
    }
    return article;
  }
  throw lastError || Object.assign(new Error('All configured models failed to produce a valid article.'), { code: 'PROVIDER_UNAVAILABLE' });
}

function renderCloudGpuReferralCta(item, content = '') {
  if (!CLOUD_GPU_CTA_CATEGORIES.has(item?.category)) return '';
  const body = String(content || '');
  if (body.includes(RUNPOD_REFERRAL_URL) && body.includes(VASTAI_REFERRAL_URL)) return '';
  return `<!-- CLOUD-GPU-CTA:START -->
<div class="card" style="margin:28px 0;padding:20px;border:1px solid var(--border);">
  <h3 style="margin-top:0;">Need 24 GB–80 GB+ VRAM Without Buying a GPU?</h3>
  <p style="margin:8px 0 14px;">Rent an on-demand cloud GPU by the hour for open-weight image models, or compare providers in the <a href="../guides/cloud-deployment.html">Cloud GPU Deployment Guide</a>.</p>
  <p style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:0 0 10px;">
    <a class="btn btn-primary" href="${RUNPOD_REFERRAL_URL}" target="_blank" rel="sponsored noopener noreferrer" data-track="runpod_signup">Check RunPod GPUs →</a>
    <a class="btn" href="${VASTAI_REFERRAL_URL}" target="_blank" rel="sponsored noopener noreferrer" data-track="vastai_signup">Browse Vast.ai GPUs →</a>
  </p>
  <p class="disclosure" style="margin:0;font-size:0.85rem;color:var(--text-muted);"><strong>Disclosure:</strong> the RunPod and Vast.ai buttons above are referral links; qualifying usage may support this site at no extra cost to you.</p>
</div>
<!-- CLOUD-GPU-CTA:END -->`;
}

function escapeSingleQuotedJs(value) {
  return String(value ?? '').replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\r?\n/g, ' ');
}

function upsertHomeLocaleArticle(source, slug, ar, es) {
  const safeSlug = String(slug || '').trim();
  const safeAr = String(ar || '').trim();
  const safeEs = String(es || '').trim();
  if (!safeSlug || !safeAr || !safeEs) return source;
  if (source.includes(`article('${safeSlug}'`)) return source;
  const line = `article('${escapeSingleQuotedJs(safeSlug)}', '${escapeSingleQuotedJs(safeAr)}', '${escapeSingleQuotedJs(safeEs)}');`;
  const marker = 'module.exports = {';
  const index = source.indexOf(marker);
  if (index < 0) throw new Error('Could not find module.exports marker in home-locale-strings.cjs');
  const newline = source.includes('\r\n') ? '\r\n' : '\n';
  return `${source.slice(0, index)}${line}${newline}${newline}${source.slice(index)}`;
}

function upsertLocaleBundleEntries(bundle, entries) {
  const next = { ...bundle };
  let changed = false;
  for (const [key, translation] of Object.entries(entries || {})) {
    const cleanKey = String(key || '').trim();
    const ar = String(translation?.ar || '').trim();
    const es = String(translation?.es || '').trim();
    if (!cleanKey || !ar || !es || next[cleanKey]) continue;
    next[cleanKey] = { ar, es };
    changed = true;
  }
  return { bundle: next, changed };
}

function isValidTranslatedText(value, original) {
  const text = String(value || '').trim();
  const source = String(original || '').trim();
  return Boolean(text && text !== source);
}

async function translateArticleMetadata(article, item, date) {
  const metaLine = `${item.category} • ${formatDisplayDate(date)}`;
  const messages = [
    {
      role: 'system',
      content: 'You translate short blog UI metadata into natural Arabic and Spanish. Keep product/model names like Nano Banana, Gemini, MiniMax, Qwen, HunyuanImage, RunPod, Vast.ai, ComfyUI, Diffusers, VRAM, GPU, PC, API, APK, and .exe in Latin script. Return JSON only.',
    },
    {
      role: 'user',
      content: `Translate these three fields into Arabic (ar) and Spanish (es).
Title: ${article.title}
Description: ${article.description}
Meta line: ${metaLine}

Return exactly:
{"titleAr":"...","titleEs":"...","descriptionAr":"...","descriptionEs":"...","metaAr":"...","metaEs":"..."}`,
    },
  ];
  const routes = [...new Set([...VERIFIER_MODELS, ...MODELS])].filter(model => !disabledModels.has(model));
  for (const model of routes) {
    try {
      const translated = await requestJsonModel(model, messages, {
        label: 'locale-meta',
        temperature: 0.1,
        maxTokens: 1000,
      });
      if (
        isValidTranslatedText(translated.titleAr, article.title)
        && isValidTranslatedText(translated.titleEs, article.title)
        && isValidTranslatedText(translated.descriptionAr, article.description)
        && isValidTranslatedText(translated.descriptionEs, article.description)
        && isValidTranslatedText(translated.metaAr, metaLine)
        && isValidTranslatedText(translated.metaEs, metaLine)
      ) {
        return {
          title: { ar: translated.titleAr.trim(), es: translated.titleEs.trim() },
          description: { ar: translated.descriptionAr.trim(), es: translated.descriptionEs.trim() },
          metaLine,
          meta: { ar: translated.metaAr.trim(), es: translated.metaEs.trim() },
        };
      }
      console.warn(`[locale-meta] ${model} returned incomplete translations.`);
    } catch (error) {
      console.warn(`[locale-meta] ${model} failed: ${error.message}`);
    }
  }
  return null;
}

function buildArticleHtml(article, item, date) {
  const canonical = SITE_URL + '/blog/' + item.slug + '.html';
  const breadcrumbs = breadcrumbsFor(canonical, article.title);
  const sources = item.sourceUrls.map(url => `<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener">${escapeHtml(url)}</a></li>`).join('');
  const ctaBlock = renderCloudGpuReferralCta(item, article.content);
  const schema = JSON.stringify({
    '@context': 'https://schema.org',
    '@type': 'Article',
    headline: article.title,
    description: article.description,
    datePublished: date,
    dateModified: date,
    author: { '@type': 'Organization', name: 'Nano Banana' },
    publisher: { '@type': 'Organization', name: 'Nano Banana' },
    mainEntityOfPage: `https://www.nano-banana.live/blog/${item.slug}.html`,
    isPartOf: { '@type': 'Blog', name: 'Nano Banana Blog', url: 'https://www.nano-banana.live/blog.html' },
  }).replace(/</g, '\\u003c');
  const metadata = buildPageMetadata({ title: article.title + ' | Nano Banana', description: article.description, canonical, schemas: [JSON.parse(schema)], breadcrumbs });
  return `<!doctype html>
<html lang="en">
<head>
  ${HOST_GUARD_SCRIPT}
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>${escapeHtml(article.title)} | Nano Banana</title>
  <meta name="description" content="${escapeHtml(article.description)}">
  <meta name="robots" content="index, follow">
  <link rel="canonical" href="https://www.nano-banana.live/blog/${escapeHtml(item.slug)}.html">
  ${metadata}
  <link rel="stylesheet" href="../styles.css">
  <script src="../analytics.js" defer></script>
</head>
<body>
  <div class="container">
    <nav class="nav">
      <a href="../index.html"><img src="../favicon.png" alt="Nano Banana" width="20" height="20">Nano Banana</a>
      <div class="nav-links">
        <a href="../benchmarks/index.html">Benchmarks</a>
        <a href="../prompts/index.html">Prompts</a>
        <a href="../guides/quickstart.html">Quickstart</a>
        <a href="../faq.html">FAQ</a>
        <a href="../blog.html" class="active">Blog</a>
      </div>
    </nav>
    ${renderBreadcrumbs(breadcrumbs, canonical)}
    <article class="article-container">
      <a href="../blog.html" class="article-back">← Back to Blog</a>
      <header class="article-header">
        <div class="meta" style="justify-content:center;display:flex;">${escapeHtml(item.category)} • ${escapeHtml(formatDisplayDate(date))}</div>
        <h1>${escapeHtml(article.title)}</h1>
        <p class="lead" style="margin:20px auto;">${escapeHtml(article.description)}</p>
      </header>
      <div class="article-content">
        ${article.content}
        ${ctaBlock ? `${ctaBlock}\n        ` : ''}<h2>Sources</h2>
        <ul>${sources}</ul>
      </div>
    </article>
    <footer class="footer"><p style="text-align:center;">© <script>document.write(new Date().getFullYear())</script> Nano Banana</p></footer>
  </div>
</body>
</html>
`;
}

function updateBlogIndex(article, item, date) {
  const html = fs.readFileSync(BLOG_INDEX_PATH, 'utf8').replace(/\r\n/g, '\n');
  const gridStart = html.indexOf('<div class="grid"');
  if (gridStart === -1) throw new Error('Blog index grid container not found.');
  const rowEnd = html.indexOf('>', gridStart) + 1;
  const card = `\n        <a href="./blog/${escapeHtml(item.slug)}.html" class="card article-card"><div class="article-image bg-gradient-4" style="display:flex;align-items:center;justify-content:center;"><span style="font-size:40px;">${escapeHtml(item.emoji)}</span></div><div class="article-meta">${escapeHtml(item.category)} • ${escapeHtml(formatDisplayDate(date))}</div><h3>${escapeHtml(article.title)}</h3><p>${escapeHtml(article.description)}</p></a>`;
  return html.slice(0, rowEnd) + card + html.slice(rowEnd);
}

function updateSitemap(slug, date, changedHubUrls = []) {
  const sitemap = fs.readFileSync(SITEMAP_PATH, 'utf8');
  return updateSitemapDates(sitemap, {
    [SITE_URL + '/blog/' + slug + '.html']: date,
    [SITE_URL + '/blog.html']: date,
    ...Object.fromEntries(changedHubUrls.map(url => [url, date])),
  });
}

async function main() {
  const configuredRoutes = [...MODELS, ...VERIFIER_MODELS]
    .map(parseModelRoute)
    .filter(route => PROVIDER_CONFIG[route.provider]?.apiKey);
  if (configuredRoutes.length === 0) {
    throw new Error('No model API key is configured. Set MINIMAX_API_KEY, DEEPSEEK_API_KEY, or NVIDIA_API_KEY.');
  }
  const queue = readJson(QUEUE_PATH);
  const articles = readJson(ARTICLES_PATH);
  const seoResearch = readJson(SEO_RESEARCH_PATH);
  let result;
  try {
    result = await generateFromQueue(queue, articles, seoResearch);
  } finally {
    // Keep scheduling progress even when no article can pass publication checks.
    writeJson(QUEUE_PATH, queue);
  }
  if (!result) {
    console.log('No eligible blog keyword. Pending retries may be cooling down.');
    return;
  }
  const { item, article, structuralScore } = result;
  const date = new Date().toISOString().slice(0, 10);
  const htmlPath = path.join(BLOG_DIR, `${item.slug}.html`);
  if (fs.existsSync(htmlPath)) throw new Error(`Article already exists: ${item.slug}.html`);
  const localeMeta = await translateArticleMetadata(article, item, date).catch(error => {
    console.warn(`locale-warning: metadata translation skipped for ${item.slug}: ${error.message}`);
    return null;
  });
  const localeBundlePaths = BLOG_HUB_LOCALE_FILES
    .map(rel => path.join(LOCALE_PAGES_DIR, rel))
    .filter(file => fs.existsSync(file));
  const backups = {
    articles: fs.readFileSync(ARTICLES_PATH, 'utf8'),
    queue: fs.readFileSync(QUEUE_PATH, 'utf8'),
    blog: fs.readFileSync(BLOG_INDEX_PATH, 'utf8'),
    sitemap: fs.readFileSync(SITEMAP_PATH, 'utf8'),
    summaries: SUMMARY_PATHS.map(file => [file, fs.readFileSync(file, 'utf8')]),
    hubs: HUBS.map(hub => [path.join(WEB_DIR, hub.file), fs.readFileSync(path.join(WEB_DIR, hub.file), 'utf8')]),
    localeHomes: ['ar/index.html', 'es/index.html'].map(rel => [path.join(WEB_DIR, rel), fs.readFileSync(path.join(WEB_DIR, rel), 'utf8')]),
    homeLocaleStrings: fs.readFileSync(HOME_LOCALE_STRINGS_PATH, 'utf8'),
    localeBundles: localeBundlePaths.map(file => [file, fs.readFileSync(file, 'utf8')]),
  };
  try {
    if (localeMeta) {
      const updatedStrings = upsertHomeLocaleArticle(backups.homeLocaleStrings, item.slug, localeMeta.title.ar, localeMeta.title.es);
      if (updatedStrings !== backups.homeLocaleStrings) {
        fs.writeFileSync(HOME_LOCALE_STRINGS_PATH, updatedStrings, 'utf8');
      }
      for (const [file, source] of backups.localeBundles) {
        const isBlogIndex = file.endsWith(path.join('locale-pages', 'blog.html.json'));
        const entries = isBlogIndex
          ? { [article.title]: localeMeta.title, [article.description]: localeMeta.description, [localeMeta.metaLine]: localeMeta.meta }
          : { [article.title]: localeMeta.title };
        const merged = upsertLocaleBundleEntries(JSON.parse(source), entries);
        if (merged.changed) {
          fs.writeFileSync(file, `${JSON.stringify(merged.bundle, null, 2)}\n`, 'utf8');
        }
      }
      console.log(`Added ar/es metadata translations for ${item.slug}.`);
    }
    fs.writeFileSync(htmlPath, buildArticleHtml(article, item, date), 'utf8');
    articles.push({ slug: item.slug, publishDate: date, title: article.title, description: article.description, category: item.category, emoji: item.emoji, keyword: item.keyword, structuralScore, sourceAudit: 'automated-pass', sourceUrls: item.sourceUrls });
    item.status = 'done';
    item.structuralScore = structuralScore;
    item.sourceAudit = 'automated-pass';
    delete item.nextAttemptAt;
    delete item.lastError;
    writeJson(ARTICLES_PATH, articles);
    writeJson(QUEUE_PATH, queue);
    fs.writeFileSync(BLOG_INDEX_PATH, updateBlogIndex(article, item, date), 'utf8');
    const changedHubUrls = [];
    for (const [file, source] of backups.hubs) {
      const relative = path.relative(WEB_DIR, file).replaceAll('\\', '/');
      const hub = HUBS.find(entry => entry.file === relative);
      const normalized = source.replace(/\r\n/g, '\n');
      const linked = updateTopicHub(normalized, articles, hub);
      if (linked === normalized) continue;
      fs.writeFileSync(file, applyPageSeo(linked, relative, articles, { modifiedDate: date }), 'utf8');
      changedHubUrls.push(linked.match(/<link\s+rel=["']canonical["'][^>]+href=["']([^"']+)["']/i)[1]);
    }
    const englishHtml = fs.readFileSync(path.join(WEB_DIR, 'index.html'), 'utf8');
    const localeOverrides = localeMeta ? { articles: { [item.slug]: localeMeta.title } } : undefined;
    for (const locale of ['ar', 'es']) {
      const file = path.join(WEB_DIR, locale, 'index.html');
      const rendered = renderLocaleHomepage(englishHtml, locale, articles, localeOverrides);
      if (rendered === fs.readFileSync(file, 'utf8')) continue;
      fs.writeFileSync(file, rendered);
      changedHubUrls.push(`${SITE_URL}/${locale}/`);
    }
    const localeBefore = new Set();
    const collectLocale = (dir) => {
      if (!fs.existsSync(dir)) return;
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const target = path.join(dir, entry.name);
        if (entry.isDirectory()) collectLocale(target);
        else if (entry.name.endsWith('.html')) localeBefore.add(target);
      }
    };
    collectLocale(path.join(WEB_DIR, 'ar'));
    collectLocale(path.join(WEB_DIR, 'es'));
    backups.localeBefore = localeBefore;
    const localeResult = syncLocaleSite({ webDir: WEB_DIR });
    for (const warning of localeResult.warnings) {
      console.warn('locale-warning: skipped locale page for ' + warning);
    }
    fs.writeFileSync(SITEMAP_PATH, updateSitemap(item.slug, date, changedHubUrls), 'utf8');
    for (const [file, source] of backups.summaries) {
      fs.writeFileSync(file, updateArticleSummary(source, articles), 'utf8');
    }
    console.log(`Prepared source-audited article ${item.slug}.html with structural score ${structuralScore}/100.`);
  } catch (error) {
    fs.writeFileSync(ARTICLES_PATH, backups.articles, 'utf8');
    fs.writeFileSync(QUEUE_PATH, backups.queue, 'utf8');
    fs.writeFileSync(BLOG_INDEX_PATH, backups.blog, 'utf8');
    fs.writeFileSync(SITEMAP_PATH, backups.sitemap, 'utf8');
    for (const [file, source] of backups.summaries) fs.writeFileSync(file, source, 'utf8');
    for (const [file, source] of backups.hubs) fs.writeFileSync(file, source, 'utf8');
    for (const [file, source] of backups.localeHomes) fs.writeFileSync(file, source, 'utf8');
    fs.writeFileSync(HOME_LOCALE_STRINGS_PATH, backups.homeLocaleStrings, 'utf8');
    for (const [file, source] of backups.localeBundles) fs.writeFileSync(file, source, 'utf8');
    if (backups.localeBefore) {
      const removeNew = (dir) => {
        if (!fs.existsSync(dir)) return;
        for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
          const target = path.join(dir, entry.name);
          if (entry.isDirectory()) removeNew(target);
          else if (entry.name.endsWith('.html') && !backups.localeBefore.has(target)) fs.unlinkSync(target);
        }
      };
      removeNew(path.join(WEB_DIR, 'ar'));
      removeNew(path.join(WEB_DIR, 'es'));
    }
    if (fs.existsSync(htmlPath)) fs.unlinkSync(htmlPath);
    throw error;
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  main().catch(error => {
    console.error(error.message);
    process.exit(1);
  });
}

export {
  MODELS,
  VERIFIER_MODELS,
  classifyModelError,
  extractRelevantSourceText,
  fetchSourceNotes,
  isAuthoritativeExternalSource,
  isRepairableContentError,
  modelsForItem,
  hasDanglingDescriptionEnding,
  normalizeDescription,
  normalizeTitle,
  buildArticleHtml,
  renderCloudGpuReferralCta,
  upsertHomeLocaleArticle,
  upsertLocaleBundleEntries,
  hasDanglingTitleEnding,
  parseModelList,
  parseModelRoute,
  findAbsoluteProductClaim,
  sanitizeHtml,
  scoreArticle,
  validateArticle,
  verifierModelsForAuthor,
  resolveMaxTokens,
  generateFromQueue,
  recordQueueFailure,
  saveDiagnostic,
  selectQueueItem,
};
