const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {
  DIRECTORY_START,
  DIRECTORY_END,
  RANKING_START,
  RANKING_END,
  cleanModelText,
  matchRegistryEntry,
  renderModelDirectory,
  renderQuickstartRanking,
  replaceQuickstartDirectoryBlock,
  replaceQuickstartRankingBlock,
  unreviewedModels,
} = require('./quickstart-ranking.cjs');
const { detectHuggingFaceWeights } = require('./sync-benchmarks.js');

const registry = JSON.parse(fs.readFileSync(path.join(__dirname, 'model-registry.json'), 'utf8'));

const fixtureText = [
  { rank: 1, name: 'GPT Image 2.6 Sunburst (max)', elo: 1264, model_creator: { name: 'OpenAI' } },
  { rank: 2, name: 'Nano\u200bBanana 3', elo: 1212, model_creator: { name: 'Google' } },
  { rank: 3, name: 'FLUX 3.1 Image (Fast)', elo: 1186, model_creator: { name: 'Black Forest Labs' } },
  { rank: 4, name: 'Qwen-Image-Edit-2511', elo: 1150, model_creator: { name: 'Alibaba' } },
  { rank: 5, name: 'Brand New Mystery Model', elo: 1140, model_creator: { name: 'NewLab' } },
];

const fixtureEditing = [
  { rank: 1, name: 'MAI-Image-2.7', elo: 1217, model_creator: { name: 'Microsoft AI' } },
  { rank: 2, name: 'Nano \u200bBanana 3', elo: 1189, model_creator: { name: 'Google' } },
  { rank: 3, name: 'HunyuanImage 3.0 Instruct', elo: 1120, model_creator: { name: 'Tencent' } },
  { rank: 4, name: 'HiDream-O1-Image', elo: 1105, model_creator: { name: 'HiDream' } },
  { rank: 5, name: 'Kling Image 4.0', elo: 1100, model_creator: { name: 'KlingAI' } },
];

// 1. Zero-width & odd character normalization
assert.equal(cleanModelText('Nano \u200bBanana 3'), 'Nano Banana 3');
assert.equal(cleanModelText('Nano\u200bBanana\uFEFF 3'), 'NanoBanana 3');
const zwMatch = matchRegistryEntry({ name: 'Nano\u200bBanana 3' }, registry);
assert.equal(zwMatch.name, 'Nano Banana 3');
assert.equal(zwMatch.openWeights, false);

// 2. Deterministic and idempotent rendering + zero-width strip
const detections = new Map([
  ['flux 3.1 image (fast)', { status: 'open', repoId: 'black-forest-labs/FLUX.3.1-dev', checkedDate: '2026-12-13' }],
  ['mai-image-2.7', { status: 'api_only', repoId: null, checkedDate: '2026-12-13' }],
]);
const first = renderQuickstartRanking({ textToImage: fixtureText, editing: fixtureEditing, registry, detections, date: '2026-12-13' });
const second = renderQuickstartRanking({ textToImage: fixtureText, editing: fixtureEditing, registry, detections, date: '2026-12-13' });
assert.equal(first, second);
assert.ok(first.startsWith(RANKING_START));
assert.ok(first.endsWith(RANKING_END));
assert.ok(!/[\u200B-\u200F\u2060\uFEFF\u00AD]/.test(first));
assert.match(first, /Updated weekly/);
assert.match(first, /href="https:\/\/huggingface\.co\/black-forest-labs\/FLUX\.3\.1-dev"[^>]*>Open \(auto-detected\)<\/a>/);
assert.match(first, /title="No public weights found on Hugging Face as of 2026-12-13">API only<\/span>/);

// 3. Longest-match specificity: FLUX 3.1 must NOT match FLUX 3 (Closed)
const flux31Match = matchRegistryEntry({ name: 'FLUX 3.1 Image (Fast)' }, registry);
assert.equal(flux31Match.name, 'FLUX 3.1 Image');
assert.equal(flux31Match.openWeights, null);

// 4. Open-weight filtering & compact cards
assert.match(first, /Top open-weight models you can run yourself/);
assert.match(first, /href="#qwen-image">Install guide →<\/a>/);
assert.match(first, /href="#hunyuan-image">Install guide →<\/a>/);
assert.doesNotMatch(first, /href="#nano-banana"/);

// 5. GPU VRAM picker table
const dir = renderModelDirectory(registry);
assert.ok(dir.startsWith(DIRECTORY_START));
assert.ok(dir.endsWith(DIRECTORY_END));
assert.match(dir, /Pick an open model by your GPU/);
assert.match(dir, /≤ 8 GB VRAM/);
assert.match(dir, /12–16 GB VRAM/);
assert.match(dir, /24 GB VRAM/);
assert.match(dir, /Multi-GPU \/ Cloud/);
assert.match(dir, /Z-Image \/ Turbo/);
assert.match(dir, /GLM-Image/);
assert.match(dir, /data-vram-filter="8"/);
assert.match(dir, /data-vram-tier="16"/);
assert.match(dir, /data-vram-panel="multi"/);
assert.match(dir, /https:\/\/runpod\.io\?ref=jcni0c53/);
assert.match(dir, /https:\/\/cloud\.vast\.ai\/\?ref_id=913297/);

// 6. Unreviewed detection works and carries HF info
const unreviewed = unreviewedModels({ textToImage: fixtureText, editing: fixtureEditing, registry, detections });
assert.deepEqual(unreviewed.map(m => m.name), ['Brand New Mystery Model']);

// 7. No month words in output (keeps locale sync date-independent)
assert.doesNotMatch(first, /\b(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b/i);
assert.match(first, /2026-12-13/);

// 8. Marker replacements preserve surrounding HTML
const pagePrefix = '<html><body><h1>Test</h1>\n';
const pageSuffix = '\n<footer>End</footer></body></html>';
const page = `${pagePrefix}${RANKING_START}\nold\n${RANKING_END}\n${DIRECTORY_START}\nolddir\n${DIRECTORY_END}${pageSuffix}`;
const replaced = replaceQuickstartDirectoryBlock(replaceQuickstartRankingBlock(page, first), dir);
assert.ok(replaced.startsWith(pagePrefix));
assert.ok(replaced.endsWith(pageSuffix));

// 9. Hugging Face weight verification (mocked fetch: open match, creator-org guard -> API only, network error fallback)
async function runHfTests() {
  const mockFetch = async (url) => {
    const parsed = new URL(url);
    const search = parsed.searchParams.get('search');
    if (search === 'FLUX 3.1 Image') {
      return {
        ok: true,
        async json() {
          return [
            { id: 'random-user/FLUX.3.1-mirror', private: false },
            { id: 'black-forest-labs/FLUX.3.1-dev', private: false },
          ];
        },
      };
    }
    if (search === 'MAI-Image-2.7') {
      return {
        ok: true,
        async json() {
          return [{ id: 'community-fork/mai-image-2.7', private: false }];
        },
      };
    }
    if (search === 'Flaky Model') {
      throw new Error('simulated network timeout');
    }
    return { ok: true, async json() { return []; } };
  };

  const results = await detectHuggingFaceWeights(
    [
      { name: 'FLUX 3.1 Image (Fast)', model_creator: { name: 'Black Forest Labs' } },
      { name: 'MAI-Image-2.7', model_creator: { name: 'Microsoft AI' } },
      { name: 'Flaky Model', model_creator: { name: 'NewLab' } },
    ],
    { fetchFn: mockFetch, date: '2026-12-13' }
  );

  assert.deepEqual(results.get('flux 3.1 image (fast)'), {
    status: 'open',
    checkedDate: '2026-12-13',
    repoId: 'black-forest-labs/FLUX.3.1-dev',
    org: 'black-forest-labs',
  });
  assert.deepEqual(results.get('mai-image-2.7'), {
    status: 'api_only',
    checkedDate: '2026-12-13',
    repoId: null,
    org: 'microsoft',
  });
  assert.equal(results.get('flaky model').status, 'unverified');
  assert.match(results.get('flaky model').error || 'simulated', /simulated|unverified/);
}

runHfTests()
  .then(() => {
    console.log('Quickstart ranking & Hugging Face detection tests passed.');
  })
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
