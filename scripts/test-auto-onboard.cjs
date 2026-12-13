const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {
  AUTO_OPEN_END,
  AUTO_OPEN_START,
  extractOfficialReadmeAssets,
  onboardOpenModels,
  signR2PutRequest,
  slugifyModel,
} = require('./auto-onboard-model.cjs');
const { updateQuickstartLocaleJson } = require('./quickstart-ranking.cjs');

// 1. AWS SigV4 signature generation
const signed = signR2PutRequest({
  accountId: 'a91ff778e97e57ae9de4132418a8c968',
  accessKeyId: 'AKIAEXAMPLE',
  secretAccessKey: 'SECRETEXAMPLE',
  bucket: 'nanobanana-live',
  objectKey: 'auto/flux-dev/sample-1.webp',
  contentType: 'image/webp',
  bodyBuffer: Buffer.from('fake-webp-bytes'),
  now: new Date('2026-12-13T12:00:00.000Z'),
});
assert.equal(signed.url, 'https://a91ff778e97e57ae9de4132418a8c968.r2.cloudflarestorage.com/nanobanana-live/auto/flux-dev/sample-1.webp');
assert.equal(signed.headers['x-amz-date'], '20261213T120000Z');
assert.match(signed.headers.authorization, /^AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE\/20261213\/auto\/s3\/aws4_request, SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, Signature=[0-9a-f]{64}$/);

// 2. README asset extraction skips badges/svgs and keeps relative images + verbatim python code
const sampleReadme = `
![badge](https://img.shields.io/badge/license-MIT-green.svg)
![logo](assets/logo.png)
![demo1](./samples/city.png "Demo 1")
<img src="samples/portrait.webp" alt="Portrait">
<img src="assets/third.jpg" alt="Third">

\`\`\`python
from diffusers import DiffusionPipeline
pipe = DiffusionPipeline.from_pretrained("NewLab/OpenCanvas-2")
\`\`\`
`;
const assets = extractOfficialReadmeAssets(sampleReadme, 'NewLab/OpenCanvas-2');
assert.deepEqual(assets.imageUrls, [
  'https://huggingface.co/NewLab/OpenCanvas-2/resolve/main/samples/city.png',
  'https://huggingface.co/NewLab/OpenCanvas-2/resolve/main/samples/portrait.webp',
]);
assert.match(assets.codeSnippet, /from diffusers import DiffusionPipeline/);

async function runTests() {
  const baseRegistry = JSON.parse(fs.readFileSync(path.join(__dirname, 'model-registry.json'), 'utf8'));
  const baseHtml = `<html><body><div id="model-directory">\n    ${AUTO_OPEN_START}\n    ${AUTO_OPEN_END}\n</div></body></html>`;
  const textToImage = [
    { rank: 1, name: 'OpenCanvas 2 (Fast)', elo: 1201, model_creator: { name: 'NewLab' } },
  ];
  const detections = new Map([
    ['opencanvas 2 (fast)', { status: 'open', repoId: 'NewLab/OpenCanvas-2', checkedDate: '2026-12-13' }],
  ]);

  const uploadedPuts = [];
  const headChecks = [];
  const mockFetch = async (url, init = {}) => {
    if (url === 'https://huggingface.co/api/models/NewLab/OpenCanvas-2') {
      return { ok: true, async json() { return { cardData: { license: 'apache-2.0' } }; } };
    }
    if (url === 'https://huggingface.co/NewLab/OpenCanvas-2/raw/main/README.md') {
      return { ok: true, async text() { return sampleReadme; } };
    }
    if (url.startsWith('https://huggingface.co/NewLab/OpenCanvas-2/resolve/main/')) {
      return {
        ok: true,
        headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'image/webp' : null) },
        async arrayBuffer() { return Uint8Array.from([1, 2, 3, 4]).buffer; },
      };
    }
    if (url.includes('.r2.cloudflarestorage.com/') && init.method === 'PUT') {
      uploadedPuts.push(url);
      return { ok: true };
    }
    if (url.startsWith('https://pub-example.r2.dev/') && init.method === 'HEAD') {
      headChecks.push(url);
      return { ok: true };
    }
    return { ok: false, status: 404 };
  };

  // 3. With R2 credentials: downloads images, uploads to R2, appends card & registry, stays idempotent
  const withR2 = await onboardOpenModels({
    detections,
    textToImage,
    editing: [],
    registry: baseRegistry,
    quickstartHtml: baseHtml,
    date: '2026-12-13',
    r2Config: {
      accountId: 'a91ff778e97e57ae9de4132418a8c968',
      accessKeyId: 'AKIAEXAMPLE',
      secretAccessKey: 'SECRETEXAMPLE',
      bucket: 'nanobanana-live',
      publicBaseUrl: 'https://pub-example.r2.dev',
    },
    fetchFn: mockFetch,
  });

  assert.equal(withR2.onboarded.length, 1);
  assert.equal(uploadedPuts.length, 2);
  assert.equal(headChecks.length, 2);
  assert.match(withR2.quickstartHtml, /id="opencanvas-2"/);
  assert.match(withR2.quickstartHtml, /https:\/\/pub-example\.r2\.dev\/auto\/opencanvas-2\/sample-1\.webp/);
  assert.match(withR2.quickstartHtml, /Auto-detected Open/);
  assert.match(withR2.quickstartHtml, /Apache-2\.0/);
  assert.match(withR2.quickstartHtml, /Official README Snippet/);
  assert.equal(withR2.registry.at(-1).autoOnboarded, true);
  assert.equal(withR2.registry.at(-1).localRoute, '#opencanvas-2');

  // Re-running with already-updated registry/html does not duplicate
  const rerun = await onboardOpenModels({
    detections,
    textToImage,
    editing: [],
    registry: withR2.registry,
    quickstartHtml: withR2.quickstartHtml,
    date: '2026-12-13',
    fetchFn: mockFetch,
  });
  assert.equal(rerun.onboarded.length, 0);
  assert.equal(rerun.quickstartHtml, withR2.quickstartHtml);

  // 4. Without R2 credentials: omits hotlinked images gracefully while onboarding metadata
  const withoutR2 = await onboardOpenModels({
    detections,
    textToImage,
    editing: [],
    registry: baseRegistry,
    quickstartHtml: baseHtml,
    date: '2026-12-13',
    r2Config: null,
    fetchFn: mockFetch,
  });
  assert.equal(withoutR2.onboarded.length, 1);
  assert.doesNotMatch(withoutR2.quickstartHtml, /<img\b/);
  assert.equal(withoutR2.registry.at(-1).image, null);

  // 5. Temp quickstart locale dict sync checks zero missing translations in generated card HTML
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'auto-onboard-'));
  const tmpLocale = path.join(tmpDir, 'quickstart.html.json');
  fs.copyFileSync(path.join(__dirname, 'locale-pages', 'guides', 'quickstart.html.json'), tmpLocale);
  updateQuickstartLocaleJson({
    textToImage,
    editing: [],
    registry: withR2.registry,
    extraLocaleStrings: withR2.localeAdditions,
    localeJsonPath: tmpLocale,
  });
  const dict = JSON.parse(fs.readFileSync(tmpLocale, 'utf8'));
  assert.ok(dict['Auto-detected Open']?.ar && dict['Auto-detected Open']?.es);
  assert.ok(dict['NewLab/OpenCanvas-2']?.ar);
  fs.rmSync(tmpDir, { recursive: true, force: true });

  assert.equal(slugifyModel('FLUX 3.1 Image (Fast)'), 'flux-3-1-image');
}

runTests()
  .then(() => console.log('Auto-onboard & R2 SigV4 tests passed.'))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
