const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..');
const DEFAULT_CONFIG_PATH = path.join(__dirname, 'indexnow.json');
const INDEXNOW_ENDPOINT = 'https://api.indexnow.org/indexnow';
const SITE_ORIGIN = 'https://www.nano-banana.live';

const EXCLUDED_REL_PATHS = new Set([
  'web/404.html',
  'web/blog/run-ai-image-models-without-gpu.html',
]);

const CORE_URLS = [
  `${SITE_ORIGIN}/`,
  `${SITE_ORIGIN}/guides/quickstart.html`,
  `${SITE_ORIGIN}/faq.html`,
  `${SITE_ORIGIN}/blog/how-to-run-locally.html`,
  `${SITE_ORIGIN}/guides/minimax-h3-locally.html`,
  `${SITE_ORIGIN}/benchmarks/`,
  `${SITE_ORIGIN}/ar/`,
  `${SITE_ORIGIN}/es/`,
  `${SITE_ORIGIN}/ar/guides/quickstart.html`,
  `${SITE_ORIGIN}/es/guides/quickstart.html`,
];

function loadIndexNowConfig(configPath = DEFAULT_CONFIG_PATH) {
  return JSON.parse(fs.readFileSync(configPath, 'utf8'));
}

function toCanonicalUrl(filePath) {
  const norm = String(filePath || '').replaceAll('\\', '/').replace(/^\.\//, '');
  if (!norm.startsWith('web/') || !norm.endsWith('.html')) return null;
  if (EXCLUDED_REL_PATHS.has(norm)) return null;
  const sub = norm.slice('web/'.length);
  if (sub === 'index.html') return `${SITE_ORIGIN}/`;
  if (sub.endsWith('/index.html')) return `${SITE_ORIGIN}/${sub.slice(0, -'index.html'.length)}`;
  return `${SITE_ORIGIN}/${sub}`;
}

function changedUrlsFromGit(cwd = ROOT) {
  const out = execFileSync('git', ['diff', '--name-only', 'HEAD~1', 'HEAD'], {
    cwd,
    encoding: 'utf8',
  });
  return out
    .split(/\r?\n/)
    .map(toCanonicalUrl)
    .filter(Boolean);
}

async function submitIndexNow(urls = [], {
  config = loadIndexNowConfig(),
  fetchFn = fetch,
  timeoutMs = 10000,
} = {}) {
  const urlList = [...new Set(
    urls
      .map(u => String(u || '').trim())
      .filter(u => u.startsWith(`${SITE_ORIGIN}/`))
  )];

  if (!urlList.length) {
    return { ok: true, status: 0, submitted: [] };
  }

  const controller = typeof AbortController === 'function' ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const response = await fetchFn(INDEXNOW_ENDPOINT, {
      method: 'POST',
      headers: { 'content-type': 'application/json; charset=utf-8' },
      body: JSON.stringify({
        host: config.host,
        key: config.key,
        keyLocation: config.keyLocation,
        urlList,
      }),
      ...(controller ? { signal: controller.signal } : {}),
    });
    const text = typeof response.text === 'function' ? await response.text() : '';
    return { ok: Boolean(response.ok), status: response.status, body: text, submitted: urlList };
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function main() {
  const args = process.argv.slice(2);
  const bestEffort = args.includes('--best-effort');
  const cleanArgs = args.filter(a => a !== '--best-effort');

  let urls = [];
  if (cleanArgs.includes('--core')) {
    urls.push(...CORE_URLS);
  }
  if (cleanArgs.includes('--from-git')) {
    urls.push(...changedUrlsFromGit());
  }
  for (const arg of cleanArgs) {
    if (arg.startsWith('http://') || arg.startsWith('https://')) urls.push(arg);
  }

  if (!urls.length) {
    console.log('IndexNow: no matching URLs to submit.');
    return;
  }

  try {
    const res = await submitIndexNow(urls);
    console.log(`IndexNow response: HTTP ${res.status} (ok=${res.ok}) for ${res.submitted.length} URL(s).`);
    if (res.body) console.log('IndexNow body:', res.body.slice(0, 300));
    if (!res.ok && !bestEffort) {
      process.exitCode = 1;
    }
  } catch (error) {
    console.warn(`IndexNow submission warning: ${error.message}`);
    if (!bestEffort) {
      process.exitCode = 1;
    }
  }
}

if (require.main === module) {
  main();
}

module.exports = {
  CORE_URLS,
  INDEXNOW_ENDPOINT,
  loadIndexNowConfig,
  submitIndexNow,
  toCanonicalUrl,
};
