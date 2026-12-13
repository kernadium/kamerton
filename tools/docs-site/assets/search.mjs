// Search and level rules shared by the page shell, the labs and the tests; no side effects.
/**
 * @typedef {{
 *   title: string,
 *   url: string,
 *   section: string,
 *   summary: string,
 *   text: string,
 *   kind?: "page" | "glossary",
 *   termId?: string,
 *   canonicalTerm?: string,
 *   aliases?: string[]
 * }} SearchPage
 * @typedef {{page: SearchPage, matchedAlias: string | null, score: number}} SearchHit
 * @typedef {{id: string, term: string, category: string, synonyms: string[], abbreviations: string[], guided: string, expert: string}} GlossaryEntry
 */

export const LOCAL_ROUTE_RE = /^[a-z0-9-]+\.html(?:#[a-z0-9-]+)?$/;
export const TERM_ID_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

/** @param {string} text @returns {string} */
export function normalizeSearchText(text) {
  return String(text || "").toLowerCase().replace(/[^a-z0-9+]+/g, " ").trim();
}

/**
 * Find the best matching synonym/abbreviation for a query if it is not already an exact title match.
 * @param {string} title
 * @param {string[] | undefined} aliases
 * @param {string} normQuery
 * @param {string[]} normWords
 * @returns {{alias: string | null, bonus: number}}
 */
export function findMatchedAlias(title, aliases, normQuery, normWords) {
  if (!normQuery || !Array.isArray(aliases) || !aliases.length) return {alias: null, bonus: 0};
  const normTitle = normalizeSearchText(title);
  if (normTitle === normQuery) return {alias: null, bonus: 0};
  let best = {alias: /** @type {string | null} */ (null), bonus: 0};
  for (const rawAlias of aliases) {
    const normAlias = normalizeSearchText(rawAlias);
    if (!normAlias) continue;
    let bonus = 0;
    if (normAlias === normQuery) bonus = 60;
    else if (normAlias.includes(normQuery)) bonus = 35;
    else if (normWords.every(word => normAlias.includes(word))) bonus = 25;
    if (bonus > best.bonus) best = {alias: rawAlias, bonus};
  }
  return best;
}

/** @param {SearchPage[]} pages @param {string} query @returns {SearchHit[]} */
export function searchWithMatches(pages, query) {
  const rawWords = String(query || "").trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (!rawWords.length) return [];
  const normQuery = normalizeSearchText(query);
  const normWords = normQuery ? normQuery.split(" ").filter(Boolean) : [];
  const results = [];
  for (const page of pages) {
    const aliasList = Array.isArray(page.aliases) ? page.aliases : [];
    const aliasText = aliasList.join(" ");
    if (!normWords.length) {
      const rawContent = `${page.title} ${aliasText} ${page.section} ${page.summary} ${page.text}`.toLowerCase();
      if (!rawWords.every(word => rawContent.includes(word))) continue;
      const rawTitle = page.title.toLowerCase();
      const score = rawWords.reduce((total, word) => total + (rawTitle.includes(word) ? 10 : 1), 0);
      results.push({page, matchedAlias: null, score});
      continue;
    }
    const normTitle = normalizeSearchText(page.title);
    const normCorpus = normalizeSearchText(`${page.title} ${aliasText} ${page.section} ${page.summary} ${page.text}`);
    if (!normWords.every(word => normCorpus.includes(word))) continue;
    let score = normWords.reduce((total, word) => total + (normTitle.includes(word) ? 10 : 1), 0);
    if (normTitle === normQuery) score += 100;
    else if (normTitle.includes(normQuery)) score += 40;
    const aliasHit = findMatchedAlias(page.title, aliasList, normQuery, normWords);
    score += aliasHit.bonus;
    results.push({page, matchedAlias: aliasHit.alias, score});
  }
  return results
    .sort((left, right) => right.score - left.score || left.page.title.localeCompare(right.page.title))
    .slice(0, 20);
}

/** @param {SearchPage[]} pages @param {string} query @returns {SearchPage[]} */
export function searchPages(pages, query) {
  return searchWithMatches(pages, query).map(result => result.page);
}

/** @param {unknown} value @returns {SearchPage[]} */
export function searchIndex(value) {
  if (!Array.isArray(value)) throw new Error("Search index is not an array");
  return value.map(record => {
    if (!record || typeof record !== "object" ||
        !["title", "url", "section", "summary", "text"].every(key => typeof record[key] === "string") ||
        !LOCAL_ROUTE_RE.test(record.url)) {
      throw new Error("Search record differs");
    }
    if (record.aliases !== undefined && (!Array.isArray(record.aliases) ||
        !record.aliases.every(alias => typeof alias === "string" && alias.trim().length > 0))) {
      throw new Error("Search record differs");
    }
    if (record.kind !== undefined && record.kind !== "page" && record.kind !== "glossary") {
      throw new Error("Search record differs");
    }
    if (record.termId !== undefined && (typeof record.termId !== "string" || !TERM_ID_RE.test(record.termId))) {
      throw new Error("Search record differs");
    }
    if (record.canonicalTerm !== undefined && (typeof record.canonicalTerm !== "string" || !record.canonicalTerm.trim())) {
      throw new Error("Search record differs");
    }
    return record;
  });
}

/** @param {unknown} saved @returns {"simple" | "expert"} */
export function resolveLevel(saved) {
  return saved === "expert" ? "expert" : "simple";
}
