const fs = require('node:fs');
const path = require('node:path');
const { SITE_URL } = require('./content-metadata.cjs');
const { applyPageSeo } = require('./page-seo.cjs');
const catalog = require('./home-locale-strings.cjs');

const LOCALES = ['ar', 'es'];
const LOCALE_FILES = { ar: 'ar/index.html', es: 'es/index.html' };
const TOPIC_START = '<!-- TOPIC-LINKS:START -->';
const TOPIC_END = '<!-- TOPIC-LINKS:END -->';
const LANG_SLOT = '<!-- LANG-SLOT -->';
const TOPIC_SLOT = '<!-- TOPIC-SLOT -->';
const BLOCK_TAGS = ['p', 'h1', 'h2', 'h3', 'h4'];

function escapeHtml(value) {
  return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function normalize(value) {
  return String(value).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
}

function mergedCatalog(overrides = {}) {
  return {
    meta: catalog.meta,
    text: { ...catalog.text, ...overrides.text },
    guides: { ...catalog.guides, ...overrides.guides },
    articles: { ...catalog.articles, ...overrides.articles },
    attributes: { ...catalog.attributes, ...overrides.attributes },
  };
}

function withoutRegions(html) {
  return html
    .replace(/<!-- PAGE-METADATA:START -->[\s\S]*?<!-- PAGE-METADATA:END -->/g, '')
    .replace(/<script\b[\s\S]*?<\/script>/gi, '')
    .replace(/<style\b[\s\S]*?<\/style>/gi, '')
    .replace(/<p class="lang-switch"[\s\S]*?<\/p>/, '')
    .replace(/<a\b[^>]*class="logo"[\s\S]*?<\/a>/, '');
}

function splitTopic(html) {
  const start = html.indexOf(TOPIC_START);
  const end = html.indexOf(TOPIC_END);
  if (start < 0 || end < start) throw new Error('English homepage is missing the guides-by-task markers');
  return {
    before: html.slice(0, start),
    topic: html.slice(start, end + TOPIC_END.length),
    after: html.slice(end + TOPIC_END.length),
  };
}

function blockKeys(html) {
  const keys = [];
  const re = new RegExp(`<(${BLOCK_TAGS.join('|')})\\b[^>]*>([\\s\\S]*?)<\\/\\1>`, 'gi');
  for (const match of html.matchAll(re)) {
    if (new RegExp(`<(?:${BLOCK_TAGS.join('|')})\\b`, 'i').test(match[2])) continue;
    const key = normalize(match[2]);
    if (key) keys.push(key);
  }
  return keys;
}

function textOnlyKeys(html) {
  const stripped = html.replace(new RegExp(`<(${BLOCK_TAGS.join('|')})\\b[^>]*>[\\s\\S]*?<\\/\\1>`, 'gi'), '');
  const keys = [];
  for (const match of stripped.matchAll(/<(th|td|a)\b([^>]*)>([^<]*)<\/\1>/gi)) {
    if (/\bclass="logo"/.test(match[2])) continue;
    const key = normalize(match[3]);
    if (key) keys.push(key);
  }
  for (const match of stripped.matchAll(/<(span|div)\b([^>]*)>([^<]*)<\/\1>/gi)) {
    if (!/\bclass="(?:tag|num|label|hint)"/.test(match[2])) continue;
    const key = normalize(match[3]);
    if (key) keys.push(key);
  }
  return keys;
}

function attributeKeys(html) {
  const keys = [];
  for (const match of html.matchAll(/\b(?:aria-label|alt)="([^"]*)"/gi)) {
    if (match[1] && match[1] !== 'Nano Banana') keys.push(match[1]);
  }
  return keys;
}

function topicParts(topic) {
  const headings = [...topic.matchAll(/<(h2|h3)\b[^>]*>([^<]*)<\/\1>/gi)].map(match => normalize(match[2]));
  const links = [...topic.matchAll(/<a\b[^>]*href="([^"]+)"[^>]*>([^<]*)<\/a>/gi)].map(match => ({
    href: match[1],
    text: normalize(match[2]),
  }));
  return { headings, links };
}

function homepageMessageKeys(englishHtml) {
  const { before, topic, after } = splitTopic(englishHtml);
  const body = withoutRegions(before + after);
  return {
    blocks: blockKeys(body),
    leaves: textOnlyKeys(body),
    attributes: attributeKeys(withoutRegions(englishHtml)),
    topic: topicParts(topic),
  };
}

function requireMessage(dict, key, locale, kind) {
  const value = dict[key]?.[locale];
  if (!value) throw new Error(`Missing ${locale} homepage ${kind}: ${key}`);
  return value;
}

function replaceBlocks(html, dict, locale, missing) {
  const re = new RegExp(`<(${BLOCK_TAGS.join('|')})\\b([^>]*)>([\\s\\S]*?)<\\/\\1>`, 'gi');
  return html.replace(re, (full, tag, attrs, inner) => {
    if (new RegExp(`<(?:${BLOCK_TAGS.join('|')})\\b`, 'i').test(inner)) return full;
    const key = normalize(inner);
    if (!key) return full;
    if (!dict[key]?.[locale]) {
      missing.push(key);
      return full;
    }
    return `<${tag}${attrs}>${dict[key][locale]}</${tag}>`;
  });
}

function replaceLeaves(html, dict, locale, missing) {
  const strippedBlocks = new RegExp(`<(${BLOCK_TAGS.join('|')})\\b[^>]*>[\\s\\S]*?<\\/\\1>`, 'gi');
  const protectedBlocks = [];
  const masked = html.replace(strippedBlocks, (block) => {
    const token = `%%BLOCK${protectedBlocks.length}%%`;
    protectedBlocks.push(block);
    return token;
  });
  let next = masked.replace(/<(th|td|a)\b([^>]*)>([^<]*)<\/\1>/gi, (full, tag, attrs, inner) => {
    if (/\bclass="logo"/.test(attrs)) return full;
    const key = normalize(inner);
    if (!key) return full;
    if (!dict[key]?.[locale]) {
      missing.push(key);
      return full;
    }
    return `<${tag}${attrs}>${dict[key][locale]}</${tag}>`;
  });
  next = next.replace(/<(span|div)\b([^>]*)>([^<]*)<\/\1>/gi, (full, tag, attrs, inner) => {
    if (!/\bclass="(?:tag|num|label|hint)"/.test(attrs)) return full;
    const key = normalize(inner);
    if (!key) return full;
    if (!dict[key]?.[locale]) {
      missing.push(key);
      return full;
    }
    return `<${tag}${attrs}>${dict[key][locale]}</${tag}>`;
  });
  return next.replace(/%%BLOCK(\d+)%%/g, (_, index) => protectedBlocks[Number(index)]);
}

function replaceAttributes(html, dict, locale, missing) {
  return html.replace(/\b(aria-label|alt)="([^"]*)"/gi, (full, name, value) => {
    if (!value || value === 'Nano Banana') return full;
    if (!dict[value]?.[locale]) {
      missing.push(value);
      return full;
    }
    return `${name}="${escapeHtml(dict[value][locale])}"`;
  });
}

function translateTopic(topic, messages, locale, available = localeLinkTargets()) {
  let html = topic.replace(/<(h2|h3)\b([^>]*)>([^<]*)<\/\1>/gi, (full, tag, attrs, inner) => {
    const key = normalize(inner);
    return `<${tag}${attrs}>${requireMessage(messages.text, key, locale, 'heading')}</${tag}>`;
  });
  html = html.replace(/<li>\s*<a\b([^>]*href="([^"]+)"[^>]*)>([^<]*)<\/a>\s*<\/li>/gi, (full, attrs, href, inner) => {
    const slug = href.match(/(?:^|\/)blog\/([^"/]+)\.html$/)?.[1];
    const source = normalize(inner);
    if (slug) {
      const translated = messages.articles[slug]?.[locale];
      if (!translated || normalize(translated) === source) {
        const warning = `locale-warning: omitted ${slug} from the ${locale} homepage because it has no translated title`;
        console.warn(warning);
        return `<!-- ${warning} -->`;
      }
      const nextAttrs = available.has(`blog/${slug}.html`)
        ? attrs
        : attrs.replace(`href="${href}"`, `href="../blog/${slug}.html"`);
      return `<li><a${nextAttrs}>${escapeHtml(translated)}</a></li>`;
    }
    const translated = messages.guides[source]?.[locale];
    if (!translated) throw new Error(`Missing ${locale} homepage title for guide link “${source}”. Add it to scripts/home-locale-strings.cjs.`);
    if (normalize(translated) === source) throw new Error(`Refusing to publish the English guide label on the ${locale} homepage: ${source}`);
    return `<li><a${attrs}>${escapeHtml(translated)}</a></li>`;
  });
  if (/Guides by task|Cloud API and troubleshooting|Offline models and hardware|Cloud GPUs and deployment choices/.test(html)) {
    throw new Error(`English guide headings remain on the ${locale} homepage`);
  }
  return html;
}

const ASSET_EXT = /\.(css|js|mjs|png|jpe?g|webp|svg|gif|ico|woff2?|txt|xml|map|json)$/i;

function localeLinkTargets() {
  const targets = new Set(['index.html']);
  const root = path.join(__dirname, 'locale-pages');
  const walk = (dir, prefix) => {
    if (!fs.existsSync(dir)) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const rel = prefix ? prefix + '/' + entry.name : entry.name;
      if (entry.isDirectory()) walk(path.join(dir, entry.name), rel);
      else if (entry.name.endsWith('.html.json')) targets.add(rel.slice(0, -'.json'.length));
    }
  };
  walk(root, '');
  return targets;
}

function englishRelativeFromAbsolute(url) {
  let parsed;
  try { parsed = new URL(url); } catch { return null; }
  if (parsed.protocol !== 'https:' || parsed.hostname !== 'www.nano-banana.live') return null;
  let pathname = decodeURIComponent(parsed.pathname);
  if (pathname === '/' || pathname === '') return { rel: 'index.html', parsed };
  if (/^\/(ar|es|zh|zh-hant)(\/|$)/.test(pathname)) return null;
  if (pathname.endsWith('/')) pathname += 'index.html';
  else if (!path.posix.extname(pathname)) pathname += '/index.html';
  const rel = pathname.replace(/^\//, '');
  if (!rel.endsWith('.html') || ASSET_EXT.test(rel) || rel.startsWith('..')) return null;
  return { rel, parsed };
}

function absoluteLocaleUrl(locale, rel, parsed) {
  const file = locale + '/' + rel;
  const base = file.endsWith('/index.html') ? SITE_URL + '/' + file.slice(0, -'index.html'.length) : SITE_URL + '/' + file;
  return base + parsed.search + parsed.hash;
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

function retargetAbsoluteInternalLinks(html, locale, available) {
  const hasCopy = (rel) => rel === 'index.html' || available.has(rel);
  let i = 0;
  let out = '';
  const skip = [];
  let pending = null;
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
      let tag = html.slice(i, end + 1);
      const name = /^<\/?\s*([a-zA-Z0-9]+)/.exec(tag);
      if (name && /^(script|style|pre|code)$/i.test(name[1])) {
        if (tag[1] === '/') skip.pop();
        else if (!/\/\s*>$/.test(tag)) skip.push(name[1].toLowerCase());
      } else if (!skip.length && name && name[1].toLowerCase() === 'a' && tag[1] !== '/') {
        pending = null;
        tag = tag.replace(/\bhref="(https:\/\/www\.nano-banana\.live\/[^"]*)"/i, (full, url) => {
          const target = englishRelativeFromAbsolute(url);
          if (!target || !hasCopy(target.rel)) return full;
          const next = absoluteLocaleUrl(locale, target.rel, target.parsed);
          pending = { from: url, to: next };
          return `href="${next}"`;
        });
      } else if (!skip.length && name && name[1].toLowerCase() === 'a' && tag[1] === '/') pending = null;
      out += tag;
      i = end + 1;
      continue;
    }
    const next = html.indexOf('<', i);
    const j = next < 0 ? html.length : next;
    let text = html.slice(i, j);
    if (!skip.length && pending && text.replace(/\s+/g, ' ').trim() === pending.from) text = text.replace(pending.from, pending.to);
    out += text;
    i = j;
  }
  return out;
}

function adjustAssetUrl(url, englishRelative) {
  if (!url || url.startsWith('#') || url.startsWith('/') || url.startsWith('//') || /^[a-z][a-z0-9+.-]*:/i.test(url)) return url;
  const hashAt = url.indexOf('#');
  const before = hashAt >= 0 ? url.slice(0, hashAt) : url;
  const hash = hashAt >= 0 ? url.slice(hashAt) : '';
  if (!before) return url;
  const dir = path.posix.dirname(englishRelative);
  const resolved = path.posix.normalize(path.posix.join(dir === '.' ? '' : dir, before));
  if (resolved.startsWith('..') || !ASSET_EXT.test(resolved)) return url;
  const fromDir = path.posix.dirname(path.posix.join('locale', englishRelative));
  const rel = path.posix.relative(fromDir === '.' ? '' : fromDir, resolved);
  if (!rel || rel.startsWith('/')) return url;
  return rel + hash;
}

function rewriteAttributeUrls(html, englishRelative) {
  const rewrite = (url) => adjustAssetUrl(url, englishRelative);
  const rewriteValue = (attr, value) => {
    if (attr.toLowerCase() === 'srcset') {
      return value.split(',').map(part => {
        const bits = part.trim().split(/\s+/);
        if (bits[0]) bits[0] = rewrite(bits[0]);
        return bits.join(' ');
      }).join(', ');
    }
    return rewrite(value);
  };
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
      let tag = html.slice(i, end + 1);
      const name = /^<\/?\s*([a-zA-Z0-9]+)/.exec(tag);
      if (!skip.length && tag[1] !== '/') {
        tag = tag.replace(/\b([\w:-]+)="([^"]*)"/g, (full, attr, value) => attr + '="' + rewriteValue(attr, value) + '"');
      }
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
    out += html.slice(i, j);
    i = j;
  }
  return out;
}

function rewriteRelativeUrls(html) {
  return rewriteAttributeUrls(html, 'index.html');
}

function languageSwitch(locale) {
  const link = (code, href, label, current) => `<a href="${href}" hreflang="${code}" lang="${code}"${current ? ' aria-current="page"' : ''}>${label}</a>`;
  return `<p class="lang-switch" dir="ltr">\n      ${link('en', '../index.html', 'English', false)}\n      ${link('ar', locale === 'ar' ? './' : '../ar/', 'العربية', locale === 'ar')}\n      ${link('es', locale === 'es' ? './' : '../es/', 'Español', locale === 'es')}\n    </p>`;
}

function breadcrumbNav(meta) {
  return `<nav class="breadcrumbs" aria-label="${escapeHtml(meta.breadcrumbAria)}"><ol><li><a href="../index.html">${escapeHtml(meta.breadcrumbHome)}</a></li><li><span aria-current="page">${escapeHtml(meta.breadcrumbCurrent)}</span></li></ol></nav>`;
}

function localizeShareLinks(html, locale, shareText) {
  const page = encodeURIComponent(`${SITE_URL}/${locale}/`);
  const text = encodeURIComponent(shareText);
  return html
    .replace(/https:\/\/twitter\.com\/intent\/tweet\?text=[^"&\s]*&(?:amp;)?url=[^"&\s]*/g, `https://twitter.com/intent/tweet?text=${text}&url=${page}`)
    .replace(/https:\/\/www\.linkedin\.com\/sharing\/share-offsite\/\?url=[^"&\s]*/g, `https://www.linkedin.com/sharing/share-offsite/?url=${page}`);
}

function renderLocaleHomepage(englishHtml, locale, articles, overrides) {
  if (!LOCALES.includes(locale)) throw new Error('Unsupported homepage locale: ' + locale);
  const messages = mergedCatalog(overrides);
  const meta = messages.meta[locale];
  if (!meta?.title || !meta.description || !meta.locale || !meta.shareText) throw new Error('Incomplete homepage metadata for ' + locale);
  const source = englishHtml.replace(/\r\n/g, '\n');
  const parts = splitTopic(source);
  const staticHtml = withoutRegions(parts.before + parts.after);
  const missing = [];
  const required = new Set([...blockKeys(staticHtml), ...textOnlyKeys(staticHtml), ...topicParts(parts.topic).headings]);
  for (const key of required) {
    if (!messages.text[key]?.[locale]) missing.push(key);
  }
  for (const key of new Set(attributeKeys(withoutRegions(source)))) {
    if (!messages.attributes[key]?.[locale]) missing.push(key);
  }
  for (const key of Object.keys(messages.text)) {
    if (!required.has(key)) missing.push('stale string: ' + key);
  }
  const guideLabels = topicParts(parts.topic).links
    .filter(link => !/(?:^|\/)blog\/[^"/]+\.html$/.test(link.href))
    .map(link => link.text);
  for (const label of guideLabels) {
    if (!messages.guides[label]?.[locale]) missing.push(label);
  }
  for (const label of Object.keys(messages.guides)) {
    if (!guideLabels.includes(label)) missing.push('stale guide: ' + label);
  }
  if (missing.length) throw new Error(`Missing ${locale} homepage strings:\n- ` + missing.join('\n- '));
  const topic = translateTopic(parts.topic, messages, locale, localeLinkTargets());
  return finishLocaleDocument(source, topic, messages, meta, locale, articles);
}

function finishLocaleDocument(englishHtml, translatedTopic, messages, meta, locale, articles) {
  const parts = splitTopic(englishHtml.replace(/\r\n/g, '\n'));
  let html = parts.before + TOPIC_SLOT + parts.after;
  html = html.replace(/<p class="lang-switch"[\s\S]*?<\/p>/, LANG_SLOT);
  html = replaceBlocks(html, messages.text, locale, []);
  html = replaceLeaves(html, messages.text, locale, []);
  html = replaceAttributes(html, messages.attributes, locale, []);
  html = rewriteRelativeUrls(html);
  const topic = rewriteRelativeUrls(translatedTopic);
  if (!html.includes(LANG_SLOT) || !html.includes(TOPIC_SLOT)) throw new Error('Homepage slots were lost while translating ' + locale);
  html = html.replace(LANG_SLOT, languageSwitch(locale) + '\n    ' + breadcrumbNav(meta));
  html = html.replace(TOPIC_SLOT, topic);
  html = html.replace(/<html lang="en">/, locale === 'ar' ? '<html lang="ar" dir="rtl">' : '<html lang="es">');
  html = html.replace(/<title>[^<]*<\/title>/, `<title>${escapeHtml(meta.title)}</title>`);
  html = html.replace(/(<meta\s+name=["']description["'][^>]*content=["'])[^"']*(["'])/i, `$1${escapeHtml(meta.description)}$2`);
  html = html.replace(/<link\s+rel=["']canonical["'][^>]*>/i, `<link rel="canonical" href="${SITE_URL}/${locale}/" />`);
  html = html.replace(/style="margin-left:12px"/g, 'style="margin-inline-start:12px"');
  html = localizeShareLinks(html, locale, meta.shareText);
  html = html.replace(/<!-- PAGE-METADATA:START -->[\s\S]*?<!-- PAGE-METADATA:END -->\n?/, '');
  html = html.replace(/[ \t]*<meta\b[^>]*(?:property|name)=["'](?:og:|twitter:)[^"']+["'][^>]*>[ \t]*\r?\n?/gmi, '');
  html = html.replace(/[ \t]*<script\b[^>]*type=["']application\/ld\+json["'][^>]*>[\s\S]*?<\/script>[ \t]*\r?\n?/gmi, '');
  const h1 = normalize(html.match(/<h1\b[^>]*>([\s\S]*?)<\/h1>/i)?.[1] || '');
  const seed = {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'WebPage',
        name: h1,
        url: `${SITE_URL}/${locale}/`,
        inLanguage: locale,
        description: meta.description,
        isPartOf: { '@id': `${SITE_URL}/#website` },
        publisher: { '@id': `${SITE_URL}/#publisher` },
      },
      {
        '@type': 'BreadcrumbList',
        itemListElement: [
          { '@type': 'ListItem', position: 1, name: meta.breadcrumbHome, item: `${SITE_URL}/` },
          { '@type': 'ListItem', position: 2, name: meta.breadcrumbCurrent, item: `${SITE_URL}/${locale}/` },
        ],
      },
    ],
  };
  const headExtra = `<meta property="og:locale" content="${meta.locale}">\n<script type="application/ld+json">${JSON.stringify(seed).replace(/</g, '\\u003c')}</script>\n`;
  html = html.replace(/<\/head>/i, headExtra + '</head>');
  html = html.replace('<body>', '<body>\n  <!-- LOCALE-HOME: copied from the English homepage by scripts/home-locale.cjs. Edit scripts/home-locale-strings.cjs. -->');
  html = retargetAbsoluteInternalLinks(html, locale, localeLinkTargets());
  const rendered = applyPageSeo(html, LOCALE_FILES[locale], articles || []);
  if (applyPageSeo(rendered, LOCALE_FILES[locale], articles || []) !== rendered) {
    throw new Error(`Localized ${locale} homepage SEO is not idempotent`);
  }
  if (!rendered.includes(`property="og:locale" content="${meta.locale}"`)) throw new Error(`og:locale missing on ${locale} homepage`);
  if (rendered.includes('"name":"Home"')) throw new Error(`English breadcrumb rewritten on ${locale} homepage`);
  return rendered;
}

function syncLocaleHomepages({ englishHtml, articles, webDir = path.resolve(__dirname, '..', 'web'), write = fs.writeFileSync, overrides } = {}) {
  const changed = [];
  for (const locale of LOCALES) {
    const relative = LOCALE_FILES[locale];
    const rendered = renderLocaleHomepage(englishHtml, locale, articles, overrides);
    const file = path.join(webDir, relative);
    const current = fs.existsSync(file) ? fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n') : '';
    if (rendered !== current) {
      write(file, rendered, 'utf8');
      changed.push(relative);
    }
  }
  return changed;
}

if (require.main === module) {
  const webDir = path.resolve(__dirname, '..', 'web');
  const englishHtml = fs.readFileSync(path.join(webDir, 'index.html'), 'utf8');
  const articles = JSON.parse(fs.readFileSync(path.join(webDir, 'blog', 'articles.json'), 'utf8'));
  try {
    const changed = syncLocaleHomepages({ englishHtml, articles, webDir });
    console.log(changed.length ? 'Updated ' + changed.join(', ') : 'Locale homepages already match the English homepage.');
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}

module.exports = {
  LOCALES,
  LOCALE_FILES,
  adjustAssetUrl,
  englishRelativeFromAbsolute,
  rewriteAttributeUrls,
  retargetAbsoluteInternalLinks,
  homepageMessageKeys,
  renderLocaleHomepage,
  syncLocaleHomepages,
};
