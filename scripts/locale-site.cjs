const fs = require('node:fs');
const path = require('node:path');
const { SITE_URL, updateSitemapDates } = require('./content-metadata.cjs');
const { applyPageSeo } = require('./page-seo.cjs');
const { englishRelativeFromAbsolute, retargetAbsoluteInternalLinks, rewriteAttributeUrls } = require('./home-locale.cjs');
const homeStrings = require('./home-locale-strings.cjs');
const chrome = require('./locale-chrome.cjs');

const ASSET_EXT = /\.(css|js|mjs|png|jpe?g|webp|svg|gif|ico|woff2?|txt|xml|map|json)$/i;
const LOCALES = ['ar', 'es'];
const LOCALE_META = { ar: { lang: 'ar', dir: 'rtl', og: 'ar_AR' }, es: { lang: 'es', dir: '', og: 'es_ES' } };
const PAGE_DIR = path.join(__dirname, 'locale-pages');
const SKIP_DIRS = new Set(['ar', 'es', 'zh', 'zh-hant', 'node_modules', '.diagnostics']);

function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).filter(entry => !SKIP_DIRS.has(entry.name))
    .flatMap(entry => entry.isDirectory() ? walk(path.join(dir, entry.name)) : [path.join(dir, entry.name)]);
}

function englishPages(webDir) {
  return walk(webDir).filter(file => file.endsWith('.html')).map(file => path.relative(webDir, file).replaceAll('\\', '/'))
    .filter(rel => rel !== 'index.html' && rel !== '404.html' && !/name=["']robots["'][^>]+content=["'][^"']*noindex/i.test(fs.readFileSync(path.join(webDir, rel), 'utf8')));
}

function bundlePath(englishRelative) {
  return path.join(PAGE_DIR, englishRelative + '.json');
}

function readBundle(englishRelative) {
  const file = bundlePath(englishRelative);
  if (!fs.existsSync(file)) return {};
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function sharedDict() {
  const dict = { ...chrome };
  for (const [key, value] of Object.entries(homeStrings.text)) {
    if (value && typeof value.ar === 'string' && typeof value.es === 'string' && !value.ar.includes('<') && !value.es.includes('<')) dict[key] = value;
  }
  for (const [key, value] of Object.entries(homeStrings.attributes || {})) dict[key] = value;
  return dict;
}

function pageDict(englishRelative) {
  return { ...sharedDict(), ...readBundle(englishRelative) };
}

function findTagEnd(html, start) {
  let quote = null;
  for (let i = start + 1; i < html.length; i++) {
    const ch = html[i];
    if (quote) {
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === '>') {
      return i;
    }
  }
  return -1;
}

function visiblePieces(html) {
  const pieces = [];
  let i = 0;
  const skip = [];
  while (i < html.length) {
    if (html.startsWith('<!--', i)) {
      const end = html.indexOf('-->', i);
      i = end < 0 ? html.length : end + 3;
      continue;
    }
    if (html[i] === '<') {
      const end = findTagEnd(html, i);
      if (end < 0) break;
      const tag = html.slice(i, end + 1);
      const name = /^<\/?\s*([a-zA-Z0-9]+)/.exec(tag);
      if (name && /^(script|style|pre|code)$/i.test(name[1])) {
        if (tag[1] === '/') skip.pop();
        else if (!/\/\s*>$/.test(tag)) skip.push(name[1].toLowerCase());
      }
      i = end + 1;
      continue;
    }
    const next = html.indexOf('<', i);
    const j = next < 0 ? html.length : next;
    if (!skip.length) {
      const key = html.slice(i, j).replace(/\s+/g, ' ').trim();
      if (key && /[A-Za-z\u00C0-\u024F]/.test(key)) pieces.push(key);
    }
    i = j;
  }
  const title = html.match(/<title>([^<]*)<\/title>/i)?.[1]?.replace(/\s+/g, ' ').trim();
  if (title) pieces.push(title);
  const description = html.match(/<meta\s+name=["']description["'][^>]*content=["']([^"']*)["']/i)?.[1]?.replace(/\s+/g, ' ').trim();
  if (description) pieces.push(description);
  for (const match of html.matchAll(/\b(?:alt|aria-label)="([^"]+)"/gi)) {
    const key = match[1].replace(/\s+/g, ' ').trim();
    if (key && /[A-Za-z\u00C0-\u024F]/.test(key)) pieces.push(key);
  }
  return [...new Set(pieces)];
}

function missingKeys(englishHtml, englishRelative) {
  const dict = pageDict(englishRelative);
  return visiblePieces(englishHtml).filter(key => !dict[key] || !dict[key].ar || !dict[key].es);
}

function translatePiece(text, dict, locale, missing) {
  const key = text.replace(/\s+/g, ' ').trim();
  if (!key) return text;
  const value = dict[key]?.[locale];
  if (!value) {
    if (/[A-Za-z\u00C0-\u024F]/.test(key)) missing.push(key);
    return text;
  }
  const lead = text.match(/^\s*/)[0];
  const tail = text.match(/\s*$/)[0];
  if (lead && tail && lead.length + tail.length >= text.length) return text;
  return lead + value + tail;
}

function mapVisibleText(html, dict, locale, missing) {
  let i = 0;
  let out = '';
  const skip = [];
  while (i < html.length) {
    if (html.startsWith('<!--', i)) {
      const end = html.indexOf('-->', i);
      const j = end < 0 ? html.length : end + 3;
      out += html.slice(i, j);
      i = j;
      continue;
    }
    if (html[i] === '<') {
      const end = findTagEnd(html, i);
      if (end < 0) break;
      const tag = html.slice(i, end + 1);
      const name = /^<\/?\s*([a-zA-Z0-9]+)/.exec(tag);
      if (name && /^(script|style|pre|code)$/i.test(name[1])) {
        if (tag[1] === '/') skip.pop();
        else if (!/\/\s*>$/.test(tag)) skip.push(name[1].toLowerCase());
      }
      out += tag;
      i = end + 1;
      continue;
    }
    const next = html.indexOf('<', i);
    const j = next < 0 ? html.length : next;
    const text = html.slice(i, j);
    out += skip.length ? text : translatePiece(text, dict, locale, missing);
    i = j;
  }
  return out;
}

function escapeHtml(value) {
  return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function canonicalFor(locale, englishRelative) {
  const file = locale === 'en' ? englishRelative : locale + '/' + englishRelative;
  if (file === 'index.html') return SITE_URL + '/';
  if (file.endsWith('/index.html')) return SITE_URL + '/' + file.slice(0, -'index.html'.length);
  return SITE_URL + '/' + file;
}

function hrefBetween(fromFile, toFile) {
  const toIsDir = toFile === 'index.html' || toFile.endsWith('/index.html');
  const fromDir = path.posix.dirname(fromFile);
  const target = toIsDir ? path.posix.dirname(toFile) : toFile;
  let rel = path.posix.relative(fromDir === '.' ? '' : fromDir, target === '' ? '.' : target);
  if (!rel) rel = '.';
  if (toIsDir) rel = rel.replace(/\/$/, '') + '/';
  return rel;
}

const LOCALE_DIR = { en: '', ar: 'ar', es: 'es', 'zh-Hans': 'zh', 'zh-Hant': 'zh-hant' };

function languageSwitcher(englishRelative, current, cluster) {
  const fromFile = current === 'en' ? englishRelative : LOCALE_DIR[current] + '/' + englishRelative;
  const link = (code, label) => {
    const toFile = code === 'en' ? englishRelative : LOCALE_DIR[code] + '/' + englishRelative;
    const currentAttr = code === current ? ' aria-current="page"' : '';
    return `<a href="${hrefBetween(fromFile, toFile)}" hreflang="${code}" lang="${code}"${currentAttr}>${label}</a>`;
  };
  const labels = { en: 'English', ar: 'العربية', es: 'Español', 'zh-Hans': '简体中文', 'zh-Hant': '繁體中文' };
  const links = cluster.map(code => link(code, labels[code] || code));
  return `<p class="lang-switch" dir="ltr">\n      ${links.join('\n      ')}\n    </p>`;
}

function existingAlternates(html) {
  const found = {};
  for (const match of html.matchAll(/<link\b[^>]*rel=["']alternate["'][^>]*>/gi)) {
    const tag = match[0];
    const lang = tag.match(/\bhreflang=["']([^"']+)["']/i)?.[1];
    const href = tag.match(/\bhref=["']([^"']+)["']/i)?.[1];
    if (lang && href) found[lang] = href;
  }
  return found;
}

function hreflangBlock(englishHtml, englishRelative, cluster) {
  const existing = existingAlternates(englishHtml);
  const tags = [];
  for (const code of cluster) {
    const href = code === 'zh-Hans' || code === 'zh-Hant' ? existing[code] : canonicalFor(code === 'en' ? 'en' : code, englishRelative);
    if (!href) continue;
    tags.push(`<link rel="alternate" hreflang="${code}" href="${href}">`);
  }
  const xDefault = existing['x-default'] || canonicalFor('en', englishRelative);
  tags.push(`<link rel="alternate" hreflang="x-default" href="${xDefault}">`);
  return tags.join('\n  ');
}

function upsertHeadLinks(html, block) {
  html = html.replace(/[ \t]*<link\b[^>]*\brel=["']alternate["'][^>]*>[ \t]*\r?\n?/gi, '');
  if (/<link\s+rel=["']canonical["'][^>]*>/i.test(html)) {
    return html.replace(/(<link\s+rel=["']canonical["'][^>]*>)/i, '$1\n  ' + block);
  }
  return html.replace(/<\/head>/i, '  ' + block + '\n</head>');
}

function crumbNames(html) {
  const nav = html.match(/<nav class="breadcrumbs"[\s\S]*?<\/nav>/i)?.[0] || '';
  return [...nav.matchAll(/<(?:a|span)\b[^>]*>([\s\S]*?)<\/(?:a|span)>/gi)]
    .map(match => match[1].replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim())
    .filter(Boolean);
}

function localeUrl(url, locale) {
  let parsed;
  try { parsed = new URL(url); } catch { return url; }
  if (parsed.origin !== SITE_URL) return url;
  if (parsed.pathname === `/${locale}` || parsed.pathname.startsWith(`/${locale}/`)) return url;
  if (parsed.pathname === '/') return `${SITE_URL}/${locale}/`;
  return `${SITE_URL}/${locale}${parsed.pathname}`;
}

function localizeJsonLd(html, locale) {
  const names = crumbNames(html);
  return html.replace(/<script\b[^>]*type=["']application\/ld\+json["'][^>]*>([\s\S]*?)<\/script>/gi, (full, json) => {
    let data;
    try { data = JSON.parse(json); } catch { return full; }
    const nodes = data['@graph'] || [data];
    for (const node of nodes) {
      if (node['@type'] === 'BreadcrumbList' && Array.isArray(node.itemListElement) && names.length === node.itemListElement.length) {
        node.itemListElement.forEach((item, index) => {
          item.name = names[index];
          if (item.item) item.item = localeUrl(item.item, locale);
        });
      }
    }
    return full.replace(json, JSON.stringify(data).replace(/</g, '\\u003c'));
  });
}

function rewriteAssets(html, englishRelative) {
  return rewriteAttributeUrls(html, englishRelative);
}

function resolveEnglishPage(englishRelative, url) {
  if (!url || url.startsWith('#') || url.startsWith('/') || url.startsWith('//') || /^[a-z][a-z0-9+.-]*:/i.test(url)) return null;
  const before = url.split('#')[0];
  if (!before || ASSET_EXT.test(before)) return null;
  const dir = path.posix.dirname(englishRelative);
  let resolved = path.posix.normalize(path.posix.join(dir === '.' ? '' : dir, before));
  if (resolved.endsWith('/')) resolved += 'index.html';
  else if (!path.posix.extname(resolved)) resolved = path.posix.join(resolved, 'index.html');
  if (!resolved.endsWith('.html') || resolved.startsWith('..')) return null;
  return resolved;
}

function retargetMissingPages(html, englishRelative, locale, available) {
  const fromFile = `${locale}/${englishRelative}`;
  return html.replace(/\bhref="([^"]+)"/gi, (full, url) => {
    const hashAt = url.indexOf('#');
    const hash = hashAt >= 0 ? url.slice(hashAt) : '';
    const resolved = resolveEnglishPage(englishRelative, url);
    if (!resolved || available.has(resolved) || resolved === 'index.html') return full;
    const rel = path.posix.relative(path.posix.dirname(fromFile), resolved) + hash;
    return `href="${rel}"`;
  });
}

function clusterFor(englishHtml, availableLocales) {
  const existing = Object.keys(existingAlternates(englishHtml));
  const cluster = ['en'];
  for (const code of ['zh-Hans', 'zh-Hant', 'ar', 'es']) {
    if ((code === 'ar' || code === 'es') ? availableLocales.includes(code) : existing.includes(code)) cluster.push(code);
  }
  return cluster;
}

function renderLocalePage(englishHtml, englishRelative, locale, available) {
  const meta = LOCALE_META[locale];
  const dict = pageDict(englishRelative);
  const missing = [];
  let html = englishHtml.replace(/\r\n/g, '\n');
  html = mapVisibleText(html, dict, locale, missing);
  const title = englishHtml.match(/<title>([^<]*)<\/title>/i)?.[1]?.replace(/\s+/g, ' ').trim();
  const description = englishHtml.match(/<meta\s+name=["']description["'][^>]*content=["']([^"']*)["']/i)?.[1];
  if (title && dict[title]?.[locale]) html = html.replace(/<title>[^<]*<\/title>/i, `<title>${escapeHtml(dict[title][locale])}</title>`);
  else if (title) missing.push(title);
  if (description && dict[description]?.[locale]) {
    html = html.replace(/(<meta\s+name=["']description["'][^>]*content=["'])[^"']*(["'])/i, `$1${escapeHtml(dict[description][locale])}$2`);
  } else if (description) missing.push(description);
  html = html.replace(/\b(alt|aria-label)="([^"]+)"/gi, (full, name, value) => {
    const key = value.replace(/\s+/g, ' ').trim();
    if (!dict[key]?.[locale]) {
      if (/[A-Za-z]/.test(key)) missing.push(key);
      return full;
    }
    return `${name}="${escapeHtml(dict[key][locale])}"`;
  });
  const uniqueMissing = [...new Set(missing)];
  if (uniqueMissing.length) return { html: '', missing: uniqueMissing };
  html = html.replace(/<p class="lang-switch"[\s\S]*?<\/p>\s*/i, '');
  html = html.replace(/<html lang="en">/i, meta.dir ? `<html lang="${meta.lang}" dir="${meta.dir}">` : `<html lang="${meta.lang}">`);
  html = html.replace(/<link\s+rel=["']canonical["'][^>]*>/i, `<link rel="canonical" href="${canonicalFor(locale, englishRelative)}">`);
  html = upsertHeadLinks(html, hreflangBlock(englishHtml, englishRelative, clusterFor(englishHtml, LOCALES)));
  html = html.replace(/<!-- BREADCRUMBS:START -->\s*/g, '').replace(/\s*<!-- BREADCRUMBS:END -->/g, '');
  html = rewriteAssets(html, englishRelative);
  html = retargetMissingPages(html, englishRelative, locale, available);
  html = retargetAbsoluteInternalLinks(html, locale, available);
  html = html.replace(/(<nav class="nav">[\s\S]*?<\/nav>)/i, '$1\n    ' + languageSwitcher(englishRelative, locale, clusterFor(englishHtml, LOCALES)));
  html = html.replace(/style="([^"]*)"/gi, (full, style) => 'style="' + style.replace(/text-align:\s*left/gi, 'text-align:start').replace(/margin-left:/gi, 'margin-inline-start:') + '"');
  html = localizeJsonLd(html, locale);
  if (!/property=["']og:locale["']/i.test(html)) html = html.replace(/<\/head>/i, `<meta property="og:locale" content="${meta.og}">\n</head>`);
  const rendered = applyPageSeo(html, locale + '/' + englishRelative, []);
  if (applyPageSeo(rendered, locale + '/' + englishRelative, []) !== rendered) {
    throw new Error('Localized SEO is not idempotent: ' + locale + '/' + englishRelative);
  }
  if (!rendered.includes(`property="og:locale" content="${meta.og}"`)) throw new Error('og:locale missing: ' + englishRelative);
  if (rendered.includes('"name":"Home"')) throw new Error('English breadcrumb remains: ' + englishRelative);
  if (rendered.includes('..//')) throw new Error('Broken asset path: ' + englishRelative);
  return { html: rendered, missing: [] };
}

function ensureEnglishSwitcher(html, englishRelative, locales) {
  if (!locales.length) return html;
  let next = html.replace(/\r\n/g, '\n');
  const cluster = clusterFor(next, locales);
  next = upsertHeadLinks(next, hreflangBlock(next, englishRelative, cluster));
  if (/class="lang-switch"/.test(next)) {
    next = next.replace(/(<p class="lang-switch"[^>]*>[\s\S]*?)(<\/p>)/i, (full, inner, close) => {
      let body = inner;
      for (const code of ['ar', 'es']) {
        if (!locales.includes(code) || body.includes(`hreflang="${code}"`)) continue;
        const label = code === 'ar' ? 'العربية' : 'Español';
        body += `\n      <a href="${hrefBetween(englishRelative, code + '/' + englishRelative)}" hreflang="${code}" lang="${code}">${label}</a>`;
      }
      return body + close;
    });
    return next;
  }
  if (!/<nav class="nav">/i.test(next)) return next;
  return next.replace(/(<nav class="nav">[\s\S]*?<\/nav>)/i, '$1\n    ' + languageSwitcher(englishRelative, 'en', cluster));
}

function localeCopiesAvailable(webDir, pages = englishPages(webDir)) {
  const present = [];
  for (const rel of pages) {
    if (LOCALES.every(locale => fs.existsSync(path.join(webDir, locale, rel)))) present.push(rel);
  }
  return new Set(present);
}

function clipLocaleText(value) {
  const text = String(value).replace(/\s+/g, ' ').trim();
  return JSON.stringify(text.length > 80 ? text.slice(0, 77) + '...' : text);
}

// A missing Arabic/Spanish dictionary entry is not a publish failure. The
// locale page is skipped, and an older locale page is left in place. Fail
// only when that page disappears or English source text is what remains.
function localeDriftProblems({ englishHtml, localeHtml = '', englishRelative, locale, localeExists = true } = {}) {
  if (!localeExists) {
    return fs.existsSync(bundlePath(englishRelative))
      ? [`${locale}/${englishRelative} lost its translated page`]
      : [];
  }
  const problems = [];
  const dict = pageDict(englishRelative);
  const localePieces = new Set(visiblePieces(localeHtml));
  for (const key of visiblePieces(englishHtml)) {
    const translated = dict[key]?.[locale];
    const norm = translated ? translated.replace(/\s+/g, ' ').trim() : '';
    if (norm && norm !== key) {
      if (!localeHtml.includes(norm)) problems.push(`${locale}/${englishRelative} lost its translation for ${clipLocaleText(key)}`);
      if (localePieces.has(key)) problems.push(`${locale}/${englishRelative} contains English source text: ${clipLocaleText(key)}`);
    } else if (!norm && localePieces.has(key)) {
      problems.push(`${locale}/${englishRelative} contains untranslated English: ${clipLocaleText(key)}`);
    }
  }
  if (problems.length <= 8) return problems;
  return [...problems.slice(0, 8), `${locale}/${englishRelative} has ${problems.length - 8} more locale regressions`];
}

function localePublishBlockers(webDir = path.resolve(__dirname, '..', 'web')) {
  const problems = [];
  for (const rel of englishPages(webDir)) {
    const englishHtml = fs.readFileSync(path.join(webDir, rel), 'utf8');
    const present = LOCALES.filter(locale => fs.existsSync(path.join(webDir, locale, rel)));
    for (const locale of LOCALES) {
      const file = path.join(webDir, locale, rel);
      const localeExists = present.includes(locale);
      if (!localeExists && present.length) {
        problems.push(`${locale}/${rel} lost its translated page`);
        continue;
      }
      problems.push(...localeDriftProblems({
        englishHtml,
        localeHtml: localeExists ? fs.readFileSync(file, 'utf8') : '',
        englishRelative: rel,
        locale,
        localeExists,
      }));
    }
  }
  return problems;
}

function syncLocaleSite({ webDir = path.resolve(__dirname, '..', 'web'), write = fs.writeFileSync, date = '2026-12-12' } = {}) {
  const pages = englishPages(webDir);
  const warnings = [];
  const ready = [];
  for (const rel of pages) {
    const html = fs.readFileSync(path.join(webDir, rel), 'utf8');
    const missing = missingKeys(html, rel);
    if (missing.length) {
      warnings.push(rel + ' (' + missing.length + ' strings)');
      continue;
    }
    ready.push(rel);
  }
  // Keep links on a locale page that already exists. New untranslated strings
  // skip regeneration; they must not send readers from /ar or /es to English.
  const available = localeCopiesAvailable(webDir, pages);
  for (const rel of ready) available.add(rel);
  const written = [];
  for (const rel of ready) {
    const html = fs.readFileSync(path.join(webDir, rel), 'utf8');
    for (const locale of LOCALES) {
      const rendered = renderLocalePage(html, rel, locale, available);
      if (rendered.missing.length) throw new Error('Incomplete after ready check: ' + rel);
      const file = path.join(webDir, locale, rel);
      fs.mkdirSync(path.dirname(file), { recursive: true });
      const current = fs.existsSync(file) ? fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n') : '';
      if (rendered.html !== current) {
        write(file, rendered.html);
        written.push(locale + '/' + rel);
      }
    }
    const englishFile = path.join(webDir, rel);
    const updatedEnglish = ensureEnglishSwitcher(html, rel, LOCALES);
    if (updatedEnglish !== html.replace(/\r\n/g, '\n')) {
      write(englishFile, updatedEnglish);
      written.push(rel);
    }
    const cluster = clusterFor(html, LOCALES);
    for (const [code, prefix] of [['zh-Hans', 'zh'], ['zh-Hant', 'zh-hant']]) {
      if (!cluster.includes(code)) continue;
      const zhFile = path.join(webDir, prefix, rel);
      if (!fs.existsSync(zhFile)) continue;
      const zhHtml = fs.readFileSync(zhFile, 'utf8').replace(/\r\n/g, '\n');
      const zhUpdated = upsertHeadLinks(zhHtml, hreflangBlock(html, rel, cluster));
      if (zhUpdated !== zhHtml) {
        write(zhFile, zhUpdated);
        written.push(prefix + '/' + rel);
      }
    }
  }
  const sitemapPath = path.join(webDir, 'sitemap.xml');
  if (fs.existsSync(sitemapPath)) {
    const urls = [];
    for (const rel of ready) for (const locale of LOCALES) urls.push(canonicalFor(locale, rel));
    const original = fs.readFileSync(sitemapPath, 'utf8');
    const missing = urls.filter(url => !original.includes('<loc>' + url + '</loc>'));
    if (missing.length) {
      write(sitemapPath, updateSitemapDates(original, Object.fromEntries(missing.map(url => [url, date]))));
      written.push('sitemap.xml');
    }
  }
  for (const warning of warnings) console.warn('locale-warning: no Arabic/Spanish page for ' + warning);
  return { ready, warnings, written };
}

function extractMissing(webDir = path.resolve(__dirname, '..', 'web')) {
  const todoDir = path.join(__dirname, 'locale-work');
  fs.mkdirSync(todoDir, { recursive: true });
  const summary = [];
  for (const rel of englishPages(webDir)) {
    const html = fs.readFileSync(path.join(webDir, rel), 'utf8');
    const missing = missingKeys(html, rel);
    summary.push({ rel, missing: missing.length });
    if (!missing.length) continue;
    const file = path.join(todoDir, rel + '.json');
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(missing, null, 2));
  }
  summary.sort((a, b) => b.missing - a.missing);
  return summary;
}

if (require.main === module) {
  try {
    if (process.argv.includes('--extract')) {
      const summary = extractMissing();
      console.log(summary.filter(item => item.missing).map(item => item.missing + '\t' + item.rel).join('\n'));
      console.log('pages with gaps', summary.filter(item => item.missing).length);
    } else {
      const result = syncLocaleSite();
      console.log('Ready pages: ' + result.ready.length + '. Wrote ' + result.written.length + '. Warnings: ' + result.warnings.length + '.');
    }
  } catch (error) {
    console.error(error.stack || error.message);
    process.exitCode = 1;
  }
}

module.exports = {
  LOCALES,
  canonicalFor,
  englishPages,
  englishRelativeFromAbsolute,
  extractMissing,
  findTagEnd,
  hrefBetween,
  localeCopiesAvailable,
  localeDriftProblems,
  localePublishBlockers,
  missingKeys,
  pageDict,
  renderLocalePage,
  retargetAbsoluteInternalLinks,
  syncLocaleSite,
  visiblePieces,
};
