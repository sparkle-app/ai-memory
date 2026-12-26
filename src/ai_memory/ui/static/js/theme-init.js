(function () {
  try {
    var stored = window.localStorage.getItem("ai-memory-color-scheme");
    var meta = document.querySelector('meta[name="color-scheme"]');
    if (stored === "light" || stored === "dark") {
      if (meta) meta.setAttribute("content", stored);
      document.documentElement.setAttribute("data-theme", stored);
    }
  } catch (_) {
    // Ignore storage restriction errors; follow system preference.
  }
})();
