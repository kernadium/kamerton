// The docs header on this page: the reader's site theme and reading level, shared with every
// docs page through the site's own preference keys. The experiment itself stores nothing.
(function () {
  var root = document.documentElement;
  var lightQuery = matchMedia("(prefers-color-scheme: light)");
  var theme = null, level = null;
  function remember(key, value) {
    try { localStorage.setItem(key, value); } catch (error) { /* storage is optional */ }
  }
  root.classList.add("js");
  try {
    theme = localStorage.getItem("kamerton-docs-theme");
    level = localStorage.getItem("kamerton-docs-level");
  } catch (error) {
    /* storage is optional: the system theme and the Guided level apply */
  }
  var asked = new URLSearchParams(location.search).get("level");
  if (asked === "simple" || asked === "expert") level = asked;
  if (theme === "light" || theme === "dark") root.setAttribute("data-theme", theme);
  var activeLevel = level === "expert" ? "expert" : "simple";
  root.setAttribute("data-level-active", activeLevel);

  var levelSwitch = document.querySelector("[data-level-switch]");
  function paintLevel() {
    if (!levelSwitch) return;
    var active = null;
    levelSwitch.querySelectorAll("[data-level-choice]").forEach(function (button) {
      var on = button.dataset.levelChoice === activeLevel;
      button.setAttribute("aria-checked", String(on));
      button.tabIndex = on ? 0 : -1;
      if (on) active = button;
    });
    if (active) {
      levelSwitch.style.setProperty("--thumb-x", (active.offsetLeft - 3) + "px");
      levelSwitch.style.setProperty("--thumb-w", active.offsetWidth + "px");
    }
  }
  function setLevel(next) {
    activeLevel = next === "expert" ? "expert" : "simple";
    root.setAttribute("data-level-active", activeLevel);
    remember("kamerton-docs-level", activeLevel);
    paintLevel();
  }
  if (levelSwitch) {
    levelSwitch.addEventListener("click", function (event) {
      var button = event.target.closest("[data-level-choice]");
      if (button) setLevel(button.dataset.levelChoice);
    });
    levelSwitch.addEventListener("keydown", function (event) {
      if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].indexOf(event.key) < 0) return;
      event.preventDefault();
      setLevel(activeLevel === "simple" ? "expert" : "simple");
      levelSwitch.querySelector('[data-level-choice="' + activeLevel + '"]').focus();
    });
  }
  paintLevel();
  if (document.fonts) document.fonts.ready.then(paintLevel);
  addEventListener("resize", paintLevel);

  var themeButton = document.querySelector("[data-theme-toggle]");
  if (themeButton) themeButton.addEventListener("click", function () {
    var current = root.getAttribute("data-theme") || (lightQuery.matches ? "light" : "dark");
    var next = current === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    remember("kamerton-docs-theme", next);
  });
})();

// Module workers need an HTTP origin. The reference pictures work even from disk.
if (location.protocol === "http:" || location.protocol === "https:") {
  import("./page.mjs").catch(() => {
    document.getElementById("availability").textContent = "Live training is unavailable here. The reference comparison is still available.";
  });
}
