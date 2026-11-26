const API_URL = "http://127.0.0.1:8765";
const reviewInput = document.querySelector("#review");
const extractButton = document.querySelector("#extract");
const checkButton = document.querySelector("#check");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
const verdict = document.querySelector("#verdict");
const confidence = document.querySelector("#confidence");
const meterFill = document.querySelector("#meter-fill");
const explanation = document.querySelector("#explanation");

function setStatus(message) {
  status.textContent = message;
}

function activeTab() {
  return chrome.tabs.query({ active: true, currentWindow: true }).then(([tab]) => tab);
}

extractButton.addEventListener("click", async () => {
  setStatus("Looking for a review on this page...");
  try {
    const tab = await activeTab();
    const response = await chrome.tabs.sendMessage(tab.id, { type: "get-review-text" });
    if (!response?.text) {
      setStatus("No review found. Select text or paste it below.");
      return;
    }
    reviewInput.value = response.text;
    setStatus("Review loaded from the page.");
  } catch {
    setStatus("This page does not allow text extraction. Paste the review below.");
  }
});

checkButton.addEventListener("click", async () => {
  const text = reviewInput.value.trim();
  if (text.length < 3) {
    setStatus("Enter at least 3 characters.");
    return;
  }

  checkButton.disabled = true;
  result.hidden = true;
  setStatus("Checking locally...");
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The model rejected this review.");

    verdict.textContent = data.verdict;
    confidence.textContent = `${data.confidence_percent}% confidence`;
    meterFill.style.width = `${Math.max(4, data.confidence_percent)}%`;
    explanation.textContent = data.label === "CG"
      ? "The model found patterns commonly associated with computer-generated or incentivized reviews."
      : "The model found patterns more consistent with an original customer review.";
    result.classList.remove("error");
    result.hidden = false;
    setStatus("Analysis complete.");
  } catch (error) {
    verdict.textContent = "Service unavailable";
    confidence.textContent = "";
    explanation.textContent = "Start the local model server, then try again.";
    result.classList.add("error");
    result.hidden = false;
    setStatus(error.message || "Could not reach the local model.");
  } finally {
    checkButton.disabled = false;
  }
});
