const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {
  RANKING_START,
  RANKING_END,
  matchRegistryEntry,
  renderQuickstartRanking,
  replaceQuickstartRankingBlock,
  unreviewedModels,
} = require('./quickstart-ranking.cjs');

const registry = JSON.parse(fs.readFileSync(path.join(__dirname, 'model-registry.json'), 'utf8'));

const fixtureText = [
  { rank: 1, name: 'GPT Image 2.6 Sunburst (max)', elo: 1264, model_creator: { name: 'OpenAI' } },
  { rank: 2, name: 'Nano Banana 3', elo: 1212, model_creator: { name: 'Google' } },
  { rank: 3, name: 'FLUX 3.1 Image (Fast)', elo: 1186, model_creator: { name: 'Black Forest Labs' } },
  { rank: 4, name: 'Qwen-Image-Edit-2511', elo: 1150, model_creator: { name: 'Alibaba' } },
  { rank: 5, name: 'Brand New Mystery Model', elo: 1140, model_creator: { name: 'NewLab' } },
];

const fixtureEditing = [
  { rank: 1, name: 'MAI-Image-2.7', elo: 1217, model_creator: { name: 'Microsoft AI' } },
  { rank: 2, name: 'Nano Banana 3', elo: 1189, model_creator: { name: 'Google' } },
  { rank: 3, name: 'HunyuanImage 3.0 Instruct', elo: 1120, model_creator: { name: 'Tencent' } },
  { rank: 4, name: 'HiDream-O1-Image', elo: 1105, model_creator: { name: 'HiDream' } },
  { rank: 5, name: 'Kling Image 4.0', elo: 1100, model_creator: { name: 'KlingAI' } },
];

// 1. Deterministic and idempotent rendering
const first = renderQuickstartRanking({ textToImage: fixtureText, editing: fixtureEditing, registry, date: '2026-12-13' });
const second = renderQuickstartRanking({ textToImage: fixtureText, editing: fixtureEditing, registry, date: '2026-12-13' });
assert.equal(first, second);
assert.ok(first.startsWith(RANKING_START));
assert.ok(first.endsWith(RANKING_END));

// 2. Longest-match specificity: FLUX 3.1 must NOT match FLUX 3 (Closed)
const flux31Match = matchRegistryEntry({ name: 'FLUX 3.1 Image (Fast)' }, registry);
assert.equal(flux31Match.name, 'FLUX 3.1 Image');
assert.equal(flux31Match.openWeights, null);

// 3. Open-weight filtering & links
assert.match(first, /Top open-weight models you can run yourself/);
assert.match(first, /href="#qwen-image"[^>]*>Qwen-Image-Edit-2511<\/a>/);
assert.match(first, /href="#hunyuan-image"[^>]*>HunyuanImage 3\.0<\/a>/);
assert.doesNotMatch(first, /href="#nano-banana"[^>]*>Nano Banana 3<\/a>/);

// 4. Unreviewed detection works
const unreviewed = unreviewedModels({ textToImage: fixtureText, editing: fixtureEditing, registry });
assert.deepEqual(unreviewed.map(m => m.name), ['Brand New Mystery Model']);

// 5. No month words in output (keeps locale sync date-independent)
assert.doesNotMatch(first, /\b(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b/i);
assert.match(first, /2026-12-13/);

// 6. Replacing between markers leaves the rest of the page byte-identical
const pagePrefix = '<html><body><h1>Test</h1>\n';
const pageSuffix = '\n<footer>End</footer></body></html>';
const page = `${pagePrefix}${RANKING_START}\nold\n${RANKING_END}${pageSuffix}`;
const replaced = replaceQuickstartRankingBlock(page, first);
assert.ok(replaced.startsWith(pagePrefix));
assert.ok(replaced.endsWith(pageSuffix));
assert.equal(replaceQuickstartRankingBlock(replaced, first), replaced);

console.log('Quickstart ranking tests passed.');
