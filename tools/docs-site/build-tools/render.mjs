// Build-time code highlighting (Shiki) and formulas (Temml), called once per build.
// argv[2]: the pinned node_modules folder. stdin: {"code":[{id,lang,text}],"tex":[{id,tex,display}]}.
// stdout: {"code":{id: lines html}, "tex":{id: MathML}}. Any failure exits non-zero: no fallback.
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const modules = process.argv[2];
const require = createRequire(join(modules, 'noop.cjs'));
const load = async (name) => import(pathToFileURL(require.resolve(name)).href);

const LANGUAGES = {
  python: 'python', cpp: 'cpp', csharp: 'csharp', rust: 'rust', julia: 'julia', bash: 'bash',
  json: 'json', toml: 'toml', yaml: 'yaml', javascript: 'javascript', mojo: 'python', text: 'text',
};

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const job = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const out = { code: {}, tex: {} };

if (job.code.length) {
  const { createHighlighter } = await load('shiki');
  const wanted = new Set(job.code.map((block) => {
    const lang = LANGUAGES[block.lang];
    if (!lang) throw new Error(`code block ${block.id}: unknown language ${block.lang}`);
    return lang;
  }));
  wanted.delete('text');
  const highlighter = await createHighlighter({ themes: ['github-light', 'github-dark-dimmed'], langs: [...wanted] });
  for (const block of job.code) {
    const html = highlighter.codeToHtml(block.text, {
      lang: LANGUAGES[block.lang], themes: { light: 'github-light', dark: 'github-dark-dimmed' }, defaultColor: false,
    });
    const inner = html.match(/<code[^>]*>([\s\S]*)<\/code>/);
    if (!inner) throw new Error(`code block ${block.id}: highlighter output has no code element`);
    out.code[block.id] = inner[1];
  }
}

if (job.tex.length) {
  const temml = (await load('temml')).default;
  for (const formula of job.tex) {
    out.tex[formula.id] = temml.renderToString(formula.tex, { displayMode: formula.display, throwOnError: true, annotate: true });
  }
}

process.stdout.write(JSON.stringify(out));
