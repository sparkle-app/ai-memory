(function () {
  try {
    var stored = window.localStorage.getItem("ai-memory-color-scheme");
    var meta = document.querySelector('meta[name="color-scheme"]');
    if (meta && (stored === "light" || stored === "dark")) {
      meta.setAttribute("content", stored);
    }
  } catch (_) {
    // Ignore storage restriction errors; follow system preference.
  }
})();
