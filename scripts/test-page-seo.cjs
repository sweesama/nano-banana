const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { SITE_URL } = require('./content-metadata.cjs');
const { IMAGE_URL, HUBS, applyPageSeo, buildPageMetadata, breadcrumbsFor, renderBreadcrumbs, updateTopicHub } = require('./page-seo.cjs');
const { syncPageSeo } = require('./sync-page-seo.cjs');
const { LOCALE_FILES, renderLocaleHomepage } = require('./home-locale.cjs');
const { syncLocaleSite, missingKeys, renderLocalePage, englishRelativeFromAbsolute, localeCopiesAvailable, localeDriftProblems, localePublishBlockers, pageDict, visiblePieces } = require('./locale-site.cjs');
const { updateBenchmarksLocaleJson } = require('./sync-benchmarks.js');
assert.deepEqual(
  visiblePieces('<img src="https://example.com/icon.png" alt="Black Forest Labs" onload="if (this.naturalWidth >= 20) this.previousElementSibling.style.display=\'none\'; else this.style.display=\'none\'">Black Forest Labs'),
  ['Black Forest Labs'],
  'visiblePieces ignores > inside quoted HTML attributes',
);
const web = path.resolve(__dirname, '..', 'web');
const articles = JSON.parse(fs.readFileSync(path.join(web, 'blog', 'articles.json'), 'utf8'));
const graphFor = html => JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)[1])['@graph'];
const crumbs = breadcrumbsFor(SITE_URL + '/blog/example.html', 'An example');
assert.equal(crumbs.length, 3);
assert.match(renderBreadcrumbs(crumbs, SITE_URL + '/blog/example.html'), /href="\.\.\/index\.html"/);
assert.match(renderBreadcrumbs(crumbs, SITE_URL + '/blog/example.html'), /aria-current="page"/);
assert.deepEqual(breadcrumbsFor(SITE_URL + '/', 'Home'), []);
const unsafe = buildPageMetadata({ title: 'A "title"', description: '</script><script>bad()</script>', canonical: SITE_URL + '/blog/example.html', breadcrumbs: crumbs,
  schemas: [{ '@type': 'Article', headline: 'An example', description: '</script><script>bad()</script>', datePublished: '2026-01-20', author: { '@type': 'Organization', name: 'Nano Banana' } }] });
assert.ok(unsafe.includes('A &quot;title&quot;'));
assert.doesNotMatch(unsafe, /<\/script><script>bad/);
assert.match(unsafe, /\\u003c/);
const nodes = graphFor(unsafe);
assert.equal(nodes.find(node => node['@type'] === 'Organization').url, SITE_URL + '/about.html');
assert.equal(nodes.find(node => node['@type'] === 'Article').datePublished, '2026-01-20');
assert.ok(!nodes.find(node => node['@type'] === 'Article').image);
const quotedPage = '<html><head><title>A guide</title><meta name="description" content="Google\'s hosted model &amp; local choices"><link rel="canonical" href="' + SITE_URL + '/guides/example.html"></head><body><nav></nav><h1>A guide &#8212; choices</h1></body></html>';
const quotedSeo = applyPageSeo(quotedPage, 'guides/example.html', []);
assert.equal(graphFor(quotedSeo).find(node => node['@type'] === 'TechArticle').description, "Google's hosted model & local choices");
assert.equal(graphFor(quotedSeo).find(node => node['@type'] === 'TechArticle').headline, 'A guide \u2014 choices');
assert.doesNotMatch(quotedSeo, /og:locale/);
const localizedPage = '<html lang="ar" dir="rtl"><head><title>عنوان</title><meta name="description" content="وصف"><link rel="canonical" href="' + SITE_URL + '/ar/"><meta property="og:locale" content="ar_AR"></head><body><nav class="nav"></nav><nav class="breadcrumbs" aria-label="مسار الصفحة"><ol><li><a href="../index.html">الرئيسية بالإنجليزية</a></li><li><span aria-current="page">نانو بنانا بالعربية</span></li></ol></nav><h1>عنوان الصفحة</h1><script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"WebPage","name":"عنوان","description":"وصف","url":"' + SITE_URL + '/ar/"},{"@type":"BreadcrumbList","itemListElement":[{"@type":"ListItem","position":1,"name":"الرئيسية بالإنجليزية","item":"' + SITE_URL + '/"},{"@type":"ListItem","position":2,"name":"نانو بنانا بالعربية","item":"' + SITE_URL + '/ar/"}]}]}</script></body></html>';
const localizedSeo = applyPageSeo(localizedPage, 'ar/index.html', []);
assert.equal(applyPageSeo(localizedSeo, 'ar/index.html', []), localizedSeo, 'Localized page stays idempotent');
assert.match(localizedSeo, /property="og:locale" content="ar_AR"/);
assert.match(localizedSeo, /aria-label="مسار الصفحة"/);
assert.equal((localizedSeo.match(/<nav class="breadcrumbs"/g) || []).length, 1);
assert.match(localizedSeo, /"name":"نانو بنانا بالعربية"/);
assert.doesNotMatch(localizedSeo, /"name":"Home"/);
for (const hub of HUBS) {
  const source = fs.readFileSync(path.join(web, hub.file), 'utf8').replace(/\r\n/g, '\n');
  assert.equal(updateTopicHub(source, articles, hub), source, hub.file);
  const added = [...articles, { slug: 'newly-published', title: 'A new Gemini image API guide', publishDate: '2099-01-01', category: 'API Tutorial' }];
  if (hub.groups.includes('api')) assert.match(updateTopicHub(source, added, hub), /newly-published\.html/);
}
assert.ok(!HUBS.some(hub => hub.file === 'ar/index.html' || hub.file === 'es/index.html'));
const englishHome = fs.readFileSync(path.join(web, 'index.html'), 'utf8').replace(/\r\n/g, '\n');
const homeHub = HUBS.find(hub => hub.file === 'index.html');
function guideHrefs(html) {
  const block = html.match(/<!-- TOPIC-LINKS:START -->[\s\S]*?<!-- TOPIC-LINKS:END -->/)[0];
  return [...block.matchAll(/href="([^"]+)"/g)].map(match => match[1].replace(/^\.\.\//, ''));
}
for (const locale of ['ar', 'es']) {
  const rendered = renderLocaleHomepage(englishHome, locale, articles);
  assert.equal(renderLocaleHomepage(englishHome, locale, articles), rendered, locale + ' homepage render is idempotent');
  assert.equal(rendered, fs.readFileSync(path.join(web, LOCALE_FILES[locale]), 'utf8').replace(/\r\n/g, '\n'), locale);
  assert.equal(applyPageSeo(rendered, LOCALE_FILES[locale], articles), rendered);
  assert.match(rendered, new RegExp('property="og:locale" content="' + (locale === 'ar' ? 'ar_AR' : 'es_ES') + '"'));
  assert.match(rendered, /<nav class="breadcrumbs"/);
  assert.doesNotMatch(rendered, /"name":"Home"/);
  assert.doesNotMatch(rendered, />Guides by task</);
  assert.doesNotMatch(rendered, />Cloud API and troubleshooting</);
  assert.equal((rendered.match(/<section\b/g) || []).length, (englishHome.match(/<section\b/g) || []).length);
  assert.equal((rendered.match(/class="tag"/g) || []).length, (englishHome.match(/class="tag"/g) || []).length);
  assert.equal((rendered.match(/class="card"/g) || []).length, (englishHome.match(/class="card"/g) || []).length);
  assert.match(rendered, /class="art"/);
  assert.match(rendered, /class="route-table"/);
  const omittedSlugs = [...rendered.matchAll(/locale-warning: omitted (\S+) from the /g)].map(match => match[1]);
  for (const slug of omittedSlugs) assert.ok(articles.some(article => article.slug === slug), 'Omitted homepage link must be a published article: ' + slug);
  const expectedHrefs = guideHrefs(englishHome).filter(href => !omittedSlugs.some(slug => href.endsWith('blog/' + slug + '.html')));
  assert.deepEqual(guideHrefs(rendered), expectedHrefs);
  if (locale === 'ar') assert.match(rendered, /<html lang="ar" dir="rtl">/);
}
const extraArticle = { slug: 'newly-published-locale', title: 'A new Gemini image API guide', publishDate: '2099-01-01', category: 'API Tutorial' };
const articlesWithExtra = [...articles, extraArticle];
const englishWithExtra = updateTopicHub(englishHome, articlesWithExtra, homeHub);
assert.match(englishWithExtra, /newly-published-locale\.html/, 'English homepage lists the new article');
for (const locale of ['ar', 'es']) {
  const omitted = renderLocaleHomepage(englishWithExtra, locale, articlesWithExtra);
  assert.doesNotMatch(omitted, /newly-published-locale\.html/);
  assert.doesNotMatch(omitted, /A new Gemini image API guide/);
  assert.match(omitted, new RegExp(`locale-warning: omitted newly-published-locale from the ${locale} homepage`));
  assert.doesNotMatch(omitted, />Guides by task</);
  assert.equal((omitted.match(/<section\b/g) || []).length, 11);
  assert.match(omitted, /class="art"/);
  assert.match(omitted, /class="route-table"/);
  assert.equal((omitted.match(/class="card"/g) || []).length, 11);
  assert.equal((omitted.match(/class="tag"/g) || []).length, (englishHome.match(/class="tag"/g) || []).length);
}
const translatedHome = renderLocaleHomepage(englishWithExtra, 'ar', articlesWithExtra, {
  articles: { 'newly-published-locale': { ar: 'دليل جديد لواجهة صور Gemini', es: 'Una guía nueva de la API de imágenes de Gemini' } },
});
assert.match(translatedHome, /دليل جديد لواجهة صور Gemini/);
assert.match(translatedHome, /newly-published-locale\.html/);
assert.doesNotMatch(translatedHome, /A new Gemini image API guide/);
assert.doesNotMatch(translatedHome, /locale-warning: omitted newly-published-locale/);
assert.doesNotMatch(translatedHome, />Guides by task</);
const workflow = fs.readFileSync(path.join(__dirname, '..', '.github', 'workflows', 'weekly-blog.yml'), 'utf8');
assert.match(workflow, /git add [^\n]*\bweb\/ar\b [^\n]*\bweb\/es\b/);
assert.deepEqual(localePublishBlockers(web), []);
const localeSync = syncLocaleSite({ webDir: web, write() { throw new Error('unexpected locale write'); } });
assert.deepEqual(localeSync.written, []);
const aboutEnglish = fs.readFileSync(path.join(web, 'about.html'), 'utf8');
const aboutArabic = fs.readFileSync(path.join(web, 'ar/about.html'), 'utf8');
const aboutSample = visiblePieces(aboutEnglish)
  .map(key => ({ key, ar: pageDict('about.html')[key]?.ar }))
  .filter(item => item.ar && item.ar !== item.key && aboutArabic.includes(item.ar))
  .sort((a, b) => b.ar.length - a.ar.length)[0];
assert.ok(aboutSample, 'about page has an Arabic translation to use as a fixture');
const aboutWithNewParagraph = aboutEnglish.replace('</h1>', '</h1>\n<p>A newly published sentence with no Arabic or Spanish translation.</p>');
assert.deepEqual(localeDriftProblems({ englishHtml: aboutWithNewParagraph, localeHtml: aboutArabic, englishRelative: 'about.html', locale: 'ar' }), []);
const leakedAbout = aboutArabic.split(aboutSample.ar).join(aboutSample.key);
const leakedProblems = localeDriftProblems({ englishHtml: aboutEnglish, localeHtml: leakedAbout, englishRelative: 'about.html', locale: 'ar' });
assert.ok(leakedProblems.some(problem => problem.startsWith('ar/about.html contains English source text:')), leakedProblems.join('\n'));
const strippedAbout = aboutArabic.split(aboutSample.ar).join('');
const strippedProblems = localeDriftProblems({ englishHtml: aboutEnglish, localeHtml: strippedAbout, englishRelative: 'about.html', locale: 'ar' });
assert.ok(strippedProblems.some(problem => problem.startsWith('ar/about.html lost its translation for')), strippedProblems.join('\n'));
assert.deepEqual(localeDriftProblems({ englishHtml: aboutEnglish, englishRelative: 'about.html', locale: 'ar', localeExists: false }), ['ar/about.html lost its translated page']);
const futureArticle = fs.readFileSync(path.join(web, 'blog/how-to-run-locally.html'), 'utf8');
assert.deepEqual(localeDriftProblems({ englishHtml: futureArticle, englishRelative: 'blog/future-untranslated-article.html', locale: 'ar', localeExists: false }), []);
const localeTargets = localeCopiesAvailable(web);
assert.equal(renderLocalePage(aboutEnglish, 'about.html', 'ar', localeTargets).html, aboutArabic.replace(/\r\n/g, '\n'));
const droppedTargets = new Set(localeTargets);
droppedTargets.delete('blog.html');
droppedTargets.delete('benchmarks/index.html');
droppedTargets.delete('guides/quickstart.html');
const retargetedAbout = renderLocalePage(aboutEnglish, 'about.html', 'ar', droppedTargets);
assert.match(retargetedAbout.html, /href="\.\.\/blog\.html"/);
assert.match(retargetedAbout.html, /href="\.\.\/benchmarks\/index\.html"/);
assert.match(retargetedAbout.html, /href="\.\.\/guides\/quickstart\.html"/);
assert.doesNotMatch(retargetedAbout.html, /href="\.\/blog\.html"/);
const benchmarkEnglish = fs.readFileSync(path.join(web, 'benchmarks/index.html'), 'utf8');
const benchmarkArabic = fs.readFileSync(path.join(web, 'ar/benchmarks/index.html'), 'utf8');
const benchmarkNote = 'Locale check snapshot note December 15, 2026.';
const refreshedBenchmark = benchmarkEnglish.replace('</h1>', '</h1><p>' + benchmarkNote + '</p>');
assert.notEqual(refreshedBenchmark, benchmarkEnglish);
assert.deepEqual(localeDriftProblems({ englishHtml: refreshedBenchmark, localeHtml: benchmarkArabic, englishRelative: 'benchmarks/index.html', locale: 'ar' }), []);
const leakedBenchmark = benchmarkArabic.replace('</h1>', '</h1><p>' + benchmarkNote + '</p>');
const leakedBenchmarkProblems = localeDriftProblems({ englishHtml: refreshedBenchmark, localeHtml: leakedBenchmark, englishRelative: 'benchmarks/index.html', locale: 'ar' });
assert.ok(leakedBenchmarkProblems.some(problem => problem.includes('contains untranslated English')), leakedBenchmarkProblems.join('\n'));
for (const rel of ['about.html', 'faq.html', 'blog.html', 'guides/quickstart.html', 'blog/nano-banana-api-image-editing-python.html']) {
  const english = fs.readFileSync(path.join(web, rel), 'utf8');
  for (const locale of ['ar', 'es']) {
    const localized = fs.readFileSync(path.join(web, locale, rel), 'utf8');
    assert.equal((localized.match(/<section\b/g) || []).length, (english.match(/<section\b/g) || []).length, rel + ' ' + locale);
    assert.equal((localized.match(/<img\b/g) || []).length, (english.match(/<img\b/g) || []).length, rel);
    assert.doesNotMatch(localized, /\.\.\/\//);
    assert.match(localized, /property="og:locale"/);
    assert.match(localized, /class="lang-switch"/);
  }
  assert.match(english, /hreflang="ar"/);
  assert.match(english, /hreflang="es"/);
}
function englishAnchorsWithLocaleCopy(locale) {
  const dir = path.join(web, locale);
  const files = [];
  const walkLocale = (folder) => {
    for (const entry of fs.readdirSync(folder, { withFileTypes: true })) {
      const target = path.join(folder, entry.name);
      if (entry.isDirectory()) walkLocale(target);
      else if (entry.name.endsWith('.html')) files.push(target);
    }
  };
  walkLocale(dir);
  let count = 0;
  for (const file of files) {
    const html = fs.readFileSync(file, 'utf8').replace(/<pre\b[\s\S]*?<\/pre>/gi, '').replace(/<code\b[\s\S]*?<\/code>/gi, '');
    for (const match of html.matchAll(/<a\b[^>]*\bhref="(https:\/\/www\.nano-banana\.live\/[^"]*)"/gi)) {
      const target = englishRelativeFromAbsolute(match[1]);
      if (!target) continue;
      const localeFile = target.rel === 'index.html' ? path.join(web, locale, 'index.html') : path.join(web, locale, target.rel);
      if (fs.existsSync(localeFile)) count++;
    }
  }
  return count;
}
const zoomImages = ['motorbike-original.jpg', 'motorbike-gemini.jpg', 'motorbike-nanobanana.jpg'];
for (const locale of ['ar', 'es']) {
  const portrait = fs.readFileSync(path.join(web, locale, 'benchmarks/portrait-editing.html'), 'utf8');
  const full = [...portrait.matchAll(/data-fullsrc="([^"]+)"/g)].map(match => match[1]);
  assert.deepEqual(full, zoomImages.map(name => '../../assets/ab/' + name));
  for (const name of zoomImages) assert.ok(fs.existsSync(path.join(web, 'assets/ab', name)), name);
}
assert.equal(englishAnchorsWithLocaleCopy('ar'), 0);
assert.equal(englishAnchorsWithLocaleCopy('es'), 0);
const futureHtml = fs.readFileSync(path.join(web, 'blog/how-to-run-locally.html'), 'utf8');
assert.ok(missingKeys(futureHtml, 'blog/future-untranslated-article.html').length > 0);
const skipped = renderLocalePage(futureHtml, 'blog/future-untranslated-article.html', 'ar', new Set());
assert.equal(skipped.html, '');
assert.ok(skipped.missing.length > 0);
assert.deepEqual(syncPageSeo({ webDir: web, write() { throw new Error('unexpected homepage write'); } }), []);
function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).filter(entry => !['node_modules', '.diagnostics'].includes(entry.name))
    .flatMap(entry => entry.isDirectory() ? walk(path.join(dir, entry.name)) : [path.join(dir, entry.name)]);
}
const indexed = walk(web).filter(file => file.endsWith('.html') && !/name=["']robots["'][^>]+content=["'][^"']*noindex/i.test(fs.readFileSync(file, 'utf8')));
const incoming = new Map(indexed.map(file => [file, new Set()]));
for (const file of indexed) {
  const source = fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
  const relative = path.relative(web, file).replaceAll('\\', '/');
  assert.equal(applyPageSeo(source, relative, articles), source, 'Idempotent SEO sync: ' + relative);
  const canonical = source.match(/<link\s+rel=["']canonical["'][^>]+href=["']([^"']+)["']/i)[1];
  assert.ok(source.includes('property="og:url" content="' + canonical + '"'));
  assert.ok(source.includes('property="og:image" content="' + IMAGE_URL + '"'));
  const breadcrumb = graphFor(source).find(node => node['@type'] === 'BreadcrumbList');
  if (canonical !== SITE_URL + '/') {
    assert.equal(breadcrumb.itemListElement.at(-1).item, canonical);
    assert.match(source, /<nav class="breadcrumbs"[^>]*aria-label="[^"]+"/);
    if (!/property="og:locale"/.test(source)) assert.match(source, /aria-label="Breadcrumb"/);
  }
  for (const match of source.matchAll(/<a\b[^>]*href=["']([^"']+)["']/gi)) {
    let url;
    try { url = new URL(match[1], canonical); } catch { continue; }
    if (url.origin !== SITE_URL) continue;
    let pathname = decodeURIComponent(url.pathname);
    if (pathname.endsWith('/')) pathname += 'index.html';
    const target = path.resolve(web, '.' + pathname);
    if (target !== file && incoming.has(target)) incoming.get(target).add(file);
  }
}
for (const article of articles) assert.ok(incoming.get(path.join(web, 'blog', article.slug + '.html'))?.size >= 2, 'Needs more than one incoming page: ' + article.slug);
assert.ok(incoming.get(path.join(web, 'benchmarks', 'portrait-editing.html')).size >= 2);
const png = fs.readFileSync(path.join(web, 'og.png'));
assert.equal(png.readUInt32BE(16), 1200);
assert.equal(png.readUInt32BE(20), 630);
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nano-banana-page-seo-'));
try {
  fs.mkdirSync(path.join(dir, 'blog'));
  fs.mkdirSync(path.join(dir, 'node_modules'));
  fs.writeFileSync(path.join(dir, 'node_modules', 'dependency.html'), 'not a public site page');
  const home = '<html><head><title>Home</title><meta name="description" content="Description"><link rel="canonical" href="' + SITE_URL + '/"></head><body><nav></nav><h1>Home</h1><!-- TOPIC-LINKS:START --><!-- TOPIC-LINKS:END --></body></html>';
  fs.writeFileSync(path.join(dir, 'index.html'), home);
  fs.writeFileSync(path.join(dir, '404.html'), '<meta name="robots" content="noindex">');
  fs.writeFileSync(path.join(dir, 'blog', 'articles.json'), '[]');
  for (const name of ['llms.txt', 'llms-full.txt']) fs.writeFileSync(path.join(dir, name), '<!-- BLOG-INDEX:START --><!-- BLOG-INDEX:END -->');
  fs.writeFileSync(path.join(dir, 'sitemap.xml'), '<urlset><url><loc>' + SITE_URL + '/</loc><lastmod>2026-08-13</lastmod></url></urlset>');
  const originals = new Map(walk(dir).map(file => [file, fs.readFileSync(file, 'utf8')]));
  let writes = 0;
  assert.throws(() => syncPageSeo({ webDir: dir, date: '2026-10-09', write: (...args) => {
    if (++writes === 2) throw new Error('Simulated SEO write failure');
    fs.writeFileSync(...args);
  } }), /Simulated/);
  for (const [file, original] of originals) assert.equal(fs.readFileSync(file, 'utf8'), original);
  syncPageSeo({ webDir: dir, date: '2026-10-09' });
  assert.match(fs.readFileSync(path.join(dir, 'sitemap.xml'), 'utf8'), /2026-10-09/);
  assert.deepEqual(syncPageSeo({ webDir: dir }), []);
  assert.equal(fs.readFileSync(path.join(dir, '404.html'), 'utf8'), '<meta name="robots" content="noindex">');
  assert.equal(fs.readFileSync(path.join(dir, 'node_modules', 'dependency.html'), 'utf8'), 'not a public site page');
  const benchLocalePath = path.join(dir, 'benchmarks-locale.json');
  fs.writeFileSync(benchLocalePath, '{}', 'utf8');
  assert.equal(updateBenchmarksLocaleJson({
    textToImage: [{ name: 'Test Model X', model_creator: { name: 'Black Forest Labs' } }],
    imageEditing: [],
    now: new Date('2026-12-21T00:00:00Z'),
    localeJsonPath: benchLocalePath,
  }), true);
  const benchDict = JSON.parse(fs.readFileSync(benchLocalePath, 'utf8'));
  assert.equal(benchDict['Test Model X'].ar, 'Test Model X');
  assert.equal(benchDict['Black Forest Labs'].es, 'Black Forest Labs');
  assert.equal(benchDict.BF.ar, 'BF');
  assert.equal(benchDict['December 21, 2026'].es, '21 de diciembre de 2026');
} finally {
  const target = fs.realpathSync(dir);
  assert.equal(path.dirname(target), fs.realpathSync(os.tmpdir()));
  assert.ok(path.basename(target).startsWith('nano-banana-page-seo-'));
  fs.rmSync(target, { recursive: true, force: true });
}
console.log('Page SEO tests passed: ' + indexed.length + ' indexable pages, ' + articles.length + ' articles with multiple incoming pages, and atomic sync.');
