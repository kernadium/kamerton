// Runs in <head> before the first paint: theme, reading level and code choice are set before
// anything is drawn, so a page never shifts or flashes. Shared link parameters win over storage.
(function () {
  var root = document.documentElement;
  var theme = null;
  var level = null;
  var codeLang = null;
  var codeEngine = null;
  root.classList.add("js");
  try {
    theme = localStorage.getItem("kamerton-docs-theme");
    level = localStorage.getItem("kamerton-docs-level");
    codeLang = localStorage.getItem("kamerton-docs-lang");
    codeEngine = localStorage.getItem("kamerton-docs-engine");
  } catch (error) {
    /* storage is optional: the system theme, Guided level and default code apply */
  }
  var params = new URLSearchParams(location.search);
  var askedLevel = params.get("level");
  var askedLang = params.get("lang");
  var askedEngine = params.get("engine");
  var langAliases = {
    py: "python",
    python: "python",
    cs: "csharp",
    "c#": "csharp",
    csharp: "csharp",
    dotnet: "csharp",
    ".net": "csharp",
    rs: "rust",
    rust: "rust",
    "c++": "cpp",
    cpp: "cpp",
    cxx: "cpp",
    jl: "julia",
    julia: "julia",
    mo: "mojo",
    mojo: "mojo",
  };
  function cleanLang(raw) {
    if (typeof raw !== "string") return null;
    var trimmed = raw.trim().toLowerCase();
    return Object.prototype.hasOwnProperty.call(langAliases, trimmed) ? langAliases[trimmed] : null;
  }
  var safeEngine = /^[a-z0-9_]{1,40}$/i;
  function cleanEngine(raw) {
    if (typeof raw !== "string") return null;
    var trimmed = raw.trim();
    return safeEngine.test(trimmed) ? trimmed.toLowerCase() : null;
  }
  codeLang = cleanLang(codeLang);
  codeEngine = cleanEngine(codeEngine);
  if (askedLevel === "simple" || askedLevel === "expert") level = askedLevel;
  var queryLang = cleanLang(askedLang);
  var queryEngine = cleanEngine(askedEngine);
  if (queryLang) codeLang = queryLang;
  if (queryEngine) codeEngine = queryEngine;
  if (theme === "light" || theme === "dark") root.setAttribute("data-theme", theme);
  root.setAttribute("data-level-active", level === "expert" ? "expert" : "simple");
  if (codeLang) root.setAttribute("data-code-lang", codeLang);
  if (codeEngine) root.setAttribute("data-code-engine", codeEngine);
  window.KAMERTON = { data: {}, figures: {}, labs: null };
})();
