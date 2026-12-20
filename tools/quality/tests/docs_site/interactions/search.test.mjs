import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {
  normalizeSearchText,
  resolveLevel,
  searchIndex,
  searchPages,
  searchWithMatches,
} from '../../../../docs-site/assets/search.mjs';

const glossaryDoc = JSON.parse(readFileSync(new URL('../../../../docs-site/data/glossary.json', import.meta.url)));
const glossaryRecords = glossaryDoc.terms.map(term => ({
  title: term.term,
  url: `glossary.html#${term.id}`,
  section: 'Glossary',
  kind: 'glossary',
  termId: term.id,
  canonicalTerm: term.term,
  aliases: [...term.synonyms, ...term.abbreviations],
  summary: term.guided,
  text: `${term.term} ${term.synonyms.join(' ')} ${term.abbreviations.join(' ')} ${term.guided} ${term.expert}`,
}));

const pages = [
  {title: 'Saved tuning', url: 'replay.html', section: 'Tools', summary: 'Frozen choices', text: 'Checked and timed replay'},
  {title: 'Learning checks', url: 'learning.html', section: 'Tools', summary: 'Optional dataset', text: 'Teacher and saved tuning are distinct'},
];

test('should find title matches first when both pages contain the query', () => {
  assert.equal(searchPages(pages, 'saved tuning')[0].url, 'replay.html');
});
test('should require every word when a query contains several terms', () => {
  assert.deepEqual(searchPages(pages, 'teacher replay'), []);
});
test('should return no selection when the query is empty', () => {
  assert.deepEqual(searchPages(pages, '   '), []);
});
test('should preserve typed current index when every local route and glossary anchor is valid', () => {
  assert.deepEqual(searchIndex(pages), pages);
  assert.equal(glossaryDoc.terms.length, 65);
  assert.equal(searchIndex(glossaryRecords).length, 65);
});
test('should refuse redirecting paths and invalid anchors when index entries are malformed', () => {
  for (const route of [
    '../outside',
    '../outside.html#ok',
    'glossary.html#../bad',
    '//example.invalid',
    'javascript:alert(1)',
    'https://example.invalid',
  ]) {
    assert.throws(() => searchIndex([{...pages[0], url: route}]), /differs/);
  }
  assert.throws(() => searchIndex([{...pages[0], aliases: 'q8 state'}]), /differs/);
  assert.throws(() => searchIndex([{...pages[0], aliases: ['   ']}]), /differs/);
  assert.throws(() => searchIndex([{...pages[0], kind: 'external'}]), /differs/);
  assert.throws(() => searchIndex([{...pages[0], termId: '../bad'}]), /differs/);
});
test('should refuse malformed records when fields or the index shape are missing', () => {
  assert.throws(() => searchIndex({pages}), /not an array/);
  assert.throws(() => searchIndex([{url: 'index.html'}]), /differs/);
});
test('should default unknown saved explanation levels to the guided simple track', () => {
  assert.equal(resolveLevel('simple'), 'simple');
  assert.equal(resolveLevel('expert'), 'expert');
  assert.equal(resolveLevel(null), 'simple');
  assert.equal(resolveLevel(undefined), 'simple');
  assert.equal(resolveLevel('unknown'), 'simple');
});
test('should not match stripped engine pages on block directive syntax', () => {
  const enginePages = [
    {title: 'cpp_hip', url: 'engine-cpp-hip.html', section: 'Engines', summary: 'AMD GPU engine', text: 'Runs on AMD GPU with HIP and hipBLASLt.'},
  ];
  assert.deepEqual(searchPages(enginePages, ':::'), []);
  assert.deepEqual(searchPages(enginePages, 'guided'), []);
  assert.deepEqual(searchPages(enginePages, 'expert'), []);
  assert.equal(searchPages(enginePages, 'hipblaslt')[0].url, 'engine-cpp-hip.html');
});
test('should find canonical glossary terms across synonyms, spellings, hyphens and abbreviations', () => {
  // Given: the live glossary search records built from tools/docs-site/data/glossary.json.
  assert.equal(normalizeSearchText('Q8-State'), 'q8 state');
  assert.equal(normalizeSearchText("Banker's Rounding"), 'banker s rounding');
  // When: synonym queries (including British/US spelling, hyphenation and abbreviations) are run.
  // Then: each query surfaces the exact canonical glossary anchor and matched synonym badge.
  const cases = [
    ['8-bit optimizer state', 'glossary.html#optimizer-state-q8', null],
    ['q8 state', 'glossary.html#optimizer-state-q8', 'q8 state'],
    ['Q8-State', 'glossary.html#optimizer-state-q8', 'q8 state'],
    ['quanti', 'glossary.html#optimizer-state-q8', 'quantized moments'],
    ['quantised moments', 'glossary.html#optimizer-state-q8', 'quantised moments'],
    ['quantized moments', 'glossary.html#optimizer-state-q8', 'quantized moments'],
    ['8-bit moments', 'glossary.html#optimizer-state-q8', '8-bit moments'],
    ["banker's rounding", 'glossary.html#round-to-nearest-even', "banker's rounding"],
    ['backprop', 'glossary.html#backward-pass', 'backprop'],
    ['TensorFloat-32', 'glossary.html#tf32', 'TensorFloat-32'],
    ['denormal', 'glossary.html#subnormal', 'denormal'],
    ['flush-to-zero', 'glossary.html#ftz-daz', 'flush-to-zero'],
    ['vector instructions', 'glossary.html#simd', 'vector instructions'],
    ['SiLU-gated linear unit', 'glossary.html#swiglu', 'SiLU-gated linear unit'],
    ['OpenBLAS', 'glossary.html#blas', null],
    ['hipBLASLt', 'glossary.html#blas', null],
  ];
  for (const [query, expectedUrl, expectedAlias] of cases) {
    const hits = searchWithMatches([...pages, ...glossaryRecords], query);
    assert.ok(hits.length > 0, query);
    assert.equal(hits[0].page.url, expectedUrl, query);
    assert.equal(hits[0].matchedAlias, expectedAlias, query);
  }
  const byId = Object.fromEntries(glossaryRecords.map(r => [r.termId, r]));
  assert.equal(byId.philox.aliases.includes('PRNG'), false);
  assert.equal(byId.blas.aliases.includes('OpenBLAS'), false);
  assert.equal(byId.blas.aliases.includes('hipBLASLt'), false);
  assert.equal(byId.swiglu.aliases.includes('gated linear unit'), false);
  assert.equal(byId['residual-stream'].aliases.includes('skip connection'), false);
});
