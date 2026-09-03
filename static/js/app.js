/**
 * ENGINEERING GRAPHICS AI (EG-AI) — CLIENT LOGIC
 * Handles futuristic chat workstation, markdown/step parsing, prompt quick-chips,
 * LaTeX math rendering via KaTeX, and technical HUD interactions.
 */

/* ==========================================================================
   KATEX MATH RENDERING
   KaTeX is loaded with `defer` in the HTML. We queue rendering requests until
   the library is ready, then drain the queue.
   ========================================================================== */

// Shared KaTeX auto-render options
window._katexOpts = {
  delimiters: [
    { left: '$$', right: '$$', display: true },
    { left: '$',  right: '$',  display: false },
  ],
  throwOnError: false,
  strict: false,
};
window._katexQueue = [];
window._katexReady = false;

/**
 * Render LaTeX math inside a DOM element.
 * Queues the render if KaTeX has not loaded yet.
 */
function renderMath(element) {
  if (window._katexReady && typeof renderMathInElement === 'function') {
    renderMathInElement(element, window._katexOpts);
  } else {
    window._katexQueue.push(element);
  }
}

/* ==========================================================================
   MARKDOWN & PROCEDURAL STEP PARSER
   Math delimiters ($...$, $$...$$) are preserved as-is through HTML escaping
   so that KaTeX can find them in the rendered DOM.
   ========================================================================== */
function formatAIMessage(rawText) {
  if (!rawText) return '';

  // -----------------------------------------------------------------------
  // STEP 1 — Protect LaTeX spans from HTML-escaping.
  // We replace $...$ / $$...$$ with placeholder tokens before escaping HTML,
  // then restore them afterward.  This prevents the HTML escaper from
  // corrupting the raw LaTeX (e.g. \frac, \sqrt, etc.).
  // -----------------------------------------------------------------------
  const mathSpans = [];
  let protected_ = rawText;

  // Protect $$...$$ blocks first (they must be matched before single $)
  protected_ = protected_.replace(/\$\$([\s\S]+?)\$\$/g, (_, body) => {
    const idx = mathSpans.length;
    mathSpans.push({ display: true, body });
    return `\x00MATH${idx}\x00`;
  });

  // Protect inline $...$
  protected_ = protected_.replace(/\$([^\$\n]+?)\$/g, (_, body) => {
    const idx = mathSpans.length;
    mathSpans.push({ display: false, body });
    return `\x00MATH${idx}\x00`;
  });

  // -----------------------------------------------------------------------
  // STEP 2 — Escape HTML special characters (XSS prevention)
  // -----------------------------------------------------------------------
  let html = protected_
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');

  // -----------------------------------------------------------------------
  // STEP 3 — Restore LaTeX placeholders with KaTeX-friendly delimiters
  // -----------------------------------------------------------------------
  html = html.replace(/\x00MATH(\d+)\x00/g, (_, idx) => {
    const span = mathSpans[parseInt(idx, 10)];
    if (span.display) {
      return `$$${span.body}$$`;
    } else {
      return `$${span.body}$`;
    }
  });

  // -----------------------------------------------------------------------
  // STEP 4 — Markdown transformations (headings, bold, hr)
  // -----------------------------------------------------------------------

  // Headings
  html = html.replace(/^### (.*$)/gim, '<h3>$1</h3>');
  html = html.replace(/^## (.*$)/gim, '<h2>$1</h2>');
  html = html.replace(/^# (.*$)/gim, '<h2>$1</h2>');

  // Bold text (**text**)
  html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

  // Horizontal Rules
  html = html.replace(/^---$/gim, '<hr>');

  // -----------------------------------------------------------------------
  // STEP 5 — Line-by-line processing (steps, bullets, paragraphs)
  // -----------------------------------------------------------------------
  const lines = html.split('\n');
  const outputLines = [];
  let inList = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();

    // Source citation lines
    if (line.startsWith('* **Source:**') || line.startsWith('(Source:') || line.startsWith('*Source:')) {
      if (inList) { outputLines.push('</ul>'); inList = false; }
      outputLines.push(`<div class="citation-block"><span>provenance //</span> ${line.replace(/\*/g, '')}</div>`);
      continue;
    }

    // Numbered step pattern (e.g. "1. Draw line...", "Step 1: ...")
    const stepMatch = line.match(/^(\d+)[\.\)]\s+(.*)/) || line.match(/^Step\s+(\d+)[:\.]?\s+(.*)/i);
    if (stepMatch) {
      if (inList) { outputLines.push('</ul>'); inList = false; }
      const stepNum = stepMatch[1].padStart(2, '0');
      const stepContent = stepMatch[2];
      outputLines.push(
        `<div class="step-block"><div class="step-label">STEP ${stepNum}</div><div class="step-text">${stepContent}</div></div>`
      );
      continue;
    }

    // Bullet points
    if (line.startsWith('* ') || line.startsWith('- ')) {
      if (!inList) { outputLines.push('<ul>'); inList = true; }
      outputLines.push(`<li>${line.substring(2)}</li>`);
      continue;
    } else if (inList && line === '') {
      outputLines.push('</ul>');
      inList = false;
      continue;
    }

    if (line) {
      if (!line.startsWith('<h2>') && !line.startsWith('<h3>') && !line.startsWith('<hr>') && !line.startsWith('<div')) {
        outputLines.push(`<p>${line}</p>`);
      } else {
        outputLines.push(line);
      }
    }
  }

  if (inList) outputLines.push('</ul>');

  return outputLines.join('\n');
}

/* ==========================================================================
   CHAT WORKSTATION
   ========================================================================== */
document.addEventListener('DOMContentLoaded', () => {
  initChat();
  initLandingPage();
});

function initChat() {
  const chatForm = document.getElementById('chat-form');
  const textarea = document.getElementById('chat-input');
  const messagesContainer = document.getElementById('messages-container');
  const welcomeSection = document.getElementById('chat-welcome');
  const clearBtn = document.getElementById('clear-chat-btn');
  const sendBtn = document.getElementById('send-btn');

  if (!chatForm || !textarea || !messagesContainer) return;

  // Auto-resize textarea
  textarea.addEventListener('input', () => {
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 140) + 'px';
  });

  // Enter to send, Shift+Enter for new line
  textarea.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      chatForm.dispatchEvent(new Event('submit'));
    }
  });

  // Clear chat session
  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      messagesContainer.innerHTML = '';
      if (welcomeSection) welcomeSection.style.display = 'flex';
      sessionStorage.removeItem('eg_ai_chat_history');
    });
  }

  // Handle Form Submission
  chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const question = textarea.value.trim();
    if (!question) return;

    if (welcomeSection) welcomeSection.style.display = 'none';

    appendMessage('user', question);
    textarea.value = '';
    textarea.style.height = 'auto';
    sendBtn.disabled = true;

    const thinkingElem = appendThinkingIndicator();
    scrollToBottom();

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });

      const data = await response.json();
      thinkingElem.remove();

      if (data.answer) {
        appendMessage('ai', data.answer);
      } else {
        appendMessage('ai', "I'm sorry, I could not process your query at this moment.");
      }
    } catch (err) {
      console.error('Chat API Error:', err);
      thinkingElem.remove();
      appendMessage('ai', 'Error connecting to Engineering Graphics AI service. Please verify your connection.');
    } finally {
      sendBtn.disabled = false;
      textarea.focus();
      scrollToBottom();
    }
  });

  // Handle Quick Prompt Chips
  document.querySelectorAll('.prompt-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const promptText = chip.getAttribute('data-prompt') || chip.innerText.trim();
      textarea.value = promptText;
      chatForm.dispatchEvent(new Event('submit'));
    });
  });

  // Check URL query parameters (e.g. /chat?q=What+is+a+cycloid)
  const urlParams = new URLSearchParams(window.location.search);
  const initialQuery = urlParams.get('q');
  if (initialQuery) {
    textarea.value = initialQuery;
    setTimeout(() => { chatForm.dispatchEvent(new Event('submit')); }, 150);
  }

  function appendMessage(sender, text) {
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const row = document.createElement('div');
    row.className = `message-row ${sender}`;

    if (sender === 'user') {
      row.innerHTML = `
        <div class="message-meta">
          <span class="meta-sender">USER // QUERY</span>
          <span class="meta-time">${timeStr}</span>
        </div>
        <div class="message-box">${escapeHtml(text)}</div>
      `;
    } else {
      const formattedContent = formatAIMessage(text);
      row.innerHTML = `
        <div class="message-meta">
          <span class="meta-sender">EG-AI // RESPONSE</span>
          <span class="meta-badge">GROUNDED BIS-SP46</span>
          <span class="meta-time">${timeStr}</span>
        </div>
        <div class="message-box ai-content">${formattedContent}</div>
      `;
      // Render LaTeX math in the AI message box after DOM insertion
      const msgBox = row.querySelector('.ai-content');
      if (msgBox) {
        messagesContainer.appendChild(row);
        renderMath(msgBox);
        scrollToBottom();
        return; // Skip the second appendChild below
      }
    }

    messagesContainer.appendChild(row);
    scrollToBottom();
  }

  function appendThinkingIndicator() {
    const row = document.createElement('div');
    row.className = 'message-row ai thinking-row';
    row.innerHTML = `
      <div class="thinking-bubble">
        <div class="radar-spinner"></div>
        <span class="thinking-text">CONSULTING VERIFIED KNOWLEDGE UNITS &amp; SYNTHESIZING PROJECTION...</span>
      </div>
    `;
    messagesContainer.appendChild(row);
    return row;
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      messagesContainer.scrollTop = messagesContainer.scrollHeight;
    });
  }

  function escapeHtml(str) {
    const p = document.createElement('p');
    p.textContent = str;
    return p.innerHTML;
  }
}

/* ==========================================================================
   LANDING PAGE & TOPIC CARD ACTIONS
   ========================================================================== */
function initLandingPage() {
  document.querySelectorAll('.topic-card').forEach((card) => {
    const prompt = card.getAttribute('data-prompt');
    const actionBtn = card.querySelector('.topic-action-btn');
    if (actionBtn && prompt) {
      actionBtn.href = `/chat?q=${encodeURIComponent(prompt)}`;
    }
  });
}
