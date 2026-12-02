/**
 * ExamShift Interactive Scientific Dashboard Script
 * Client-side utilities for responsive metrics and data export
 */

document.addEventListener("DOMContentLoaded", function () {
  console.log("ExamShift Scientific Dashboard Initialized.");

  // Attach tooltips or active card highlights
  const metricCards = document.querySelectorAll(".metric-card");
  metricCards.forEach((card) => {
    card.addEventListener("mouseenter", () => {
      card.style.borderColor = "#3b82f6";
    });
    card.addEventListener("mouseleave", () => {
      card.style.borderColor = "#e2e8f0";
    });
  });
});

/**
 * Copies table or code snippet to clipboard with visual feedback
 */
function copyToClipboard(elementId) {
  const el = document.getElementById(elementId);
  if (!el) return;
  const text = el.innerText || el.textContent;
  navigator.clipboard.writeText(text).then(() => {
    alert("Copied to clipboard!");
  }).catch((err) => {
    console.error("Failed to copy:", err);
  });
}
