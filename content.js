const REVIEW_SELECTORS = [
  '[data-hook="review-body"]',
  '[data-review-body]',
  '.review-text',
  '.review-content',
  '.review-body',
  '[itemprop="reviewBody"]'
];

function findReviewText() {
  for (const selector of REVIEW_SELECTORS) {
    const element = document.querySelector(selector);
    const text = element?.innerText?.trim();
    if (text && text.length >= 3) return text;
  }
  return window.getSelection()?.toString().trim() || "";
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === "get-review-text") {
    sendResponse({ text: findReviewText(), url: window.location.href });
  }
  return true;
});
