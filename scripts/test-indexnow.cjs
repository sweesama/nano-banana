const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {
  CORE_URLS,
  INDEXNOW_ENDPOINT,
  loadIndexNowConfig,
  submitIndexNow,
  toCanonicalUrl,
} = require('./indexnow-ping.cjs');

// 1. Validate scripts/indexnow.json & web/<key>.txt match
const config = loadIndexNowConfig();
assert.equal(config.host, 'www.nano-banana.live');
assert.match(config.key, /^[0-9a-f]{32}$/);
assert.equal(config.keyLocation, `https://www.nano-banana.live/${config.key}.txt`);

const keyFile = path.resolve(__dirname, '..', 'web', `${config.key}.txt`);
assert.ok(fs.existsSync(keyFile), `Expected key file ${keyFile}`);
assert.equal(fs.readFileSync(keyFile, 'utf8').trim(), config.key);

// 2. Canonical URL mapping & exclusions
assert.equal(toCanonicalUrl('web/index.html'), 'https://www.nano-banana.live/');
assert.equal(toCanonicalUrl('web/ar/index.html'), 'https://www.nano-banana.live/ar/');
assert.equal(toCanonicalUrl('web/guides/quickstart.html'), 'https://www.nano-banana.live/guides/quickstart.html');
assert.equal(toCanonicalUrl('web/404.html'), null);
assert.equal(toCanonicalUrl('web/blog/run-ai-image-models-without-gpu.html'), null);
assert.equal(toCanonicalUrl('scripts/indexnow.json'), null);
assert.ok(CORE_URLS.includes('https://www.nano-banana.live/guides/quickstart.html'));

// 3. Submission deduplicates and filters external URLs with expected JSON payload
async function runMockSubmit() {
  let calledUrl = '';
  let calledInit = null;
  const mockFetch = async (url, init) => {
    calledUrl = url;
    calledInit = init;
    return { ok: true, status: 200, async text() { return ''; } };
  };

  const res = await submitIndexNow(
    [
      'https://www.nano-banana.live/',
      'https://www.nano-banana.live/',
      'https://www.nano-banana.live/faq.html',
      'https://evil.example.com/phish',
    ],
    { config, fetchFn: mockFetch }
  );

  assert.equal(res.ok, true);
  assert.equal(res.status, 200);
  assert.equal(calledUrl, INDEXNOW_ENDPOINT);
  assert.equal(calledInit.method, 'POST');
  assert.equal(calledInit.headers['content-type'], 'application/json; charset=utf-8');
  const body = JSON.parse(calledInit.body);
  assert.equal(body.host, config.host);
  assert.equal(body.key, config.key);
  assert.equal(body.keyLocation, config.keyLocation);
  assert.deepEqual(body.urlList, [
    'https://www.nano-banana.live/',
    'https://www.nano-banana.live/faq.html',
  ]);
}

runMockSubmit()
  .then(() => console.log('IndexNow config & submission tests passed.'))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
