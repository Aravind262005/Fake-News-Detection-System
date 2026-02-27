document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("prediction-form");
  const submitBtn = document.getElementById("submit-btn");
  const loadingOverlay = document.getElementById("loading-overlay");
  const highlightedTextEl = document.getElementById("highlighted-text");

  if (form && submitBtn && loadingOverlay) {
    form.addEventListener("submit", () => {
      // Show loading overlay
      loadingOverlay.classList.add("visible");
      // Disable button to prevent duplicate submissions
      submitBtn.disabled = true;
    });
  }

  if (highlightedTextEl) {
    const original = highlightedTextEl.getAttribute("data-original") || "";
    const importantData =
      highlightedTextEl.getAttribute("data-important-words") || "[]";

    let importantWords = [];
    try {
      const parsed = JSON.parse(importantData);
      importantWords = Array.isArray(parsed) ? parsed : [];
    } catch {
      importantWords = [];
    }

    if (original && importantWords.length > 0) {
      const words = importantWords
        .map((item) => item.word)
        .filter((w) => typeof w === "string" && w.trim().length > 0);

      if (words.length > 0) {
        // Sort by length descending to avoid shorter words breaking longer ones
        words.sort((a, b) => b.length - a.length);

        let highlighted = original;

        const escapeRegExp = (s) =>
          s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

        words.forEach((word) => {
          const pattern = new RegExp(
            "\\b" + escapeRegExp(word) + "\\b",
            "gi",
          );
          highlighted = highlighted.replace(
            pattern,
            (match) => `<span class="word-highlight">${match}</span>`,
          );
        });

        highlightedTextEl.innerHTML = highlighted;
      } else {
        highlightedTextEl.textContent = original;
      }
    } else {
      highlightedTextEl.textContent = original;
    }
  }
});
