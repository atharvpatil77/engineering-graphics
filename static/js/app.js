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

  // Multimodal attachment state (also retained as follow-up context during session)
  const attachBtn = document.getElementById('attach-btn');
  const fileInput = document.getElementById('attachment-input');
  const dropZone = document.getElementById('drop-zone');
  const attachBar = document.getElementById('attachment-bar');
  const attachThumb = document.getElementById('attachment-thumb');
  const attachPdfBadge = document.getElementById('attachment-pdf-badge');
  const attachName = document.getElementById('attachment-name');
  const attachMeta = document.getElementById('attachment-meta');
  const removeAttachBtn = document.getElementById('remove-attachment-btn');
  const uploadError = document.getElementById('upload-error');

  const ALLOWED_EXT = ['.png', '.jpg', '.jpeg', '.webp', '.pdf'];
  const MAX_BYTES = 15 * 1024 * 1024;
  let activeFile = null;          // File currently attached for follow-up or send
  let activePreviewUrl = null;    // Data URL / Object URL for preview
  let isFollowUpContext = false;  // True after initial upload succeeds

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showUploadError(msg) {
    if (!uploadError) return;
    if (!msg) {
      uploadError.style.display = 'none';
      uploadError.textContent = '';
    } else {
      uploadError.style.display = 'block';
      uploadError.textContent = msg;
    }
  }

  function clearAttachment() {
    if (activePreviewUrl) {
      URL.revokeObjectURL(activePreviewUrl);
      activePreviewUrl = null;
    }
    activeFile = null;
    isFollowUpContext = false;
    if (fileInput) fileInput.value = '';
    if (attachBar) attachBar.style.display = 'none';
    if (attachThumb) { attachThumb.src = ''; attachThumb.style.display = 'none'; }
    if (attachPdfBadge) attachPdfBadge.style.display = 'none';
    showUploadError('');
  }

  function setAttachment(file) {
    showUploadError('');
    if (!file) return;
    const lower = (file.name || '').toLowerCase();
    const validExt = ALLOWED_EXT.some((ext) => lower.endsWith(ext));
    const validMime = file.type && (file.type.startsWith('image/') || file.type === 'application/pdf');
    if (!validExt && !validMime) {
      showUploadError('Unsupported file type. Please upload PNG, JPG, JPEG, WEBP, or PDF.');
      return;
    }
    if (file.size === 0) {
      showUploadError('Selected file is empty.');
      return;
    }
    if (file.size > MAX_BYTES) {
      showUploadError('File exceeds the 15 MB upload limit.');
      return;
    }

    if (activePreviewUrl) URL.revokeObjectURL(activePreviewUrl);
    activeFile = file;
    isFollowUpContext = false;
    const isPdf = lower.endsWith('.pdf') || file.type === 'application/pdf';

    if (attachBar) attachBar.style.display = 'flex';
    if (attachName) attachName.textContent = file.name || 'clipboard_screenshot.png';
    if (attachMeta) attachMeta.textContent = `${formatBytes(file.size)} • Ready to analyze`;

    if (isPdf) {
      if (attachThumb) attachThumb.style.display = 'none';
      if (attachPdfBadge) attachPdfBadge.style.display = 'flex';
      activePreviewUrl = null;
    } else {
      activePreviewUrl = URL.createObjectURL(file);
      if (attachPdfBadge) attachPdfBadge.style.display = 'none';
      if (attachThumb) {
        attachThumb.src = activePreviewUrl;
        attachThumb.style.display = 'block';
      }
    }
  }

  if (attachBtn && fileInput) {
    attachBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) setAttachment(e.target.files[0]);
    });
  }
  if (removeAttachBtn) {
    removeAttachBtn.addEventListener('click', clearAttachment);
  }

  // Drag-and-drop support
  if (dropZone) {
    ['dragenter', 'dragover'].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.style.outline = '2px dashed #00f0ff';
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.style.outline = '';
      });
    });
    dropZone.addEventListener('drop', (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) setAttachment(files[0]);
    });
  }

  // Clipboard screenshot paste (Ctrl+V)
  document.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (let i = 0; i < items.length; i++) {
      if (items[i].type && items[i].type.startsWith('image/')) {
        const blob = items[i].getAsFile();
        if (blob) {
          const ext = (blob.type.split('/')[1] || 'png').replace('jpeg', 'jpg');
          const named = new File([blob], `pasted_drawing_${Date.now()}.${ext}`, { type: blob.type });
          setAttachment(named);
          break;
        }
      }
    }
  });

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
      clearAttachment();
      sessionStorage.removeItem('eg_ai_chat_history');
    });
  }

  // Handle Form Submission (supports text-only, image-only, image+question, and follow-up!)
  chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const rawQuestion = textarea.value.trim();
    if (!rawQuestion && !activeFile) return;

    if (welcomeSection) welcomeSection.style.display = 'none';
    showUploadError('');

    const displayQuestion = rawQuestion || `[Analyze attached drawing: ${activeFile.name}]`;
    const thumbForBubble = (!isFollowUpContext && activePreviewUrl) ? activePreviewUrl : null;
    appendMessage('user', displayQuestion, thumbForBubble);

    textarea.value = '';
    textarea.style.height = 'auto';
    sendBtn.disabled = true;

    const thinkingElem = appendThinkingIndicator(
      activeFile
        ? 'ANALYZING DRAWING + RUNNING HYBRID PRECISION & AUTOCAD RAG...'
        : 'CONSULTING VERIFIED KNOWLEDGE UNITS & SYNTHESIZING PROJECTION...'
    );
    scrollToBottom();

    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 75000);
      let response;
      try {
        if (activeFile) {
          const fd = new FormData();
          fd.append('file', activeFile);
          fd.append('question', rawQuestion);
          response = await fetch('/api/image_chat', { method: 'POST', body: fd, signal: controller.signal });
        } else {
          response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question: rawQuestion }),
            signal: controller.signal,
          });
        }
      } finally {
        clearTimeout(timeoutId);
      }

      const data = await response.json();
      thinkingElem.remove();

      if (!response.ok) {
        showUploadError(data.detail || 'Upload rejected by server.');
        appendMessage('ai', data.detail || 'Could not process the uploaded file.', null, 'ERROR', null);
      } else if (data.answer) {
        const isErr = ['error', 'provider_error', 'rate_limited', 'configuration_error'].includes(data.status);
        const badge = data.badge || (isErr
          ? 'PROVIDER ERROR'
          : (data.source && data.source.includes('deterministic_solver')
              ? 'VERIFIED SOLVER'
              : (data.source && data.source.includes('autocad') ? 'RETRIEVAL GROUNDED' : 'GROUNDED BIS-SP46')));
        appendMessage('ai', data.answer, null, badge, data.svg_diagram || null, {
          exportId: data.export_id || null,
          maxStep: data.max_step || 1,
          toolTrace: data.tool_trace || [],
        });
        if (activeFile && !isErr) {
          isFollowUpContext = true;
          if (attachMeta) {
            attachMeta.textContent = `${formatBytes(activeFile.size)} • Retained for follow-up questions`;
          }
        }
      } else {
        appendMessage('ai', "I'm sorry, I could not process your query at this moment.", null, 'ERROR', null);
      }
    } catch (err) {
      console.error('Chat API Error:', err);
      thinkingElem.remove();
      const msg = err && err.name === 'AbortError'
        ? 'The request timed out after 75 seconds. The upstream AI provider may be overloaded — please retry.'
        : 'Error connecting to Engineering Graphics AI service. Please verify your connection.';
      appendMessage('ai', msg, null, 'ERROR', null);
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

  function appendMessage(sender, text, previewUrl = null, badgeLabel = 'GROUNDED BIS-SP46', svgDiagram = null, extra = {}) {
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const row = document.createElement('div');
    row.className = `message-row ${sender}`;

    if (sender === 'user') {
      const imgHtml = previewUrl
        ? `<div style="margin-bottom:8px;"><img src="${previewUrl}" alt="Uploaded drawing" style="max-width:260px; max-height:180px; border-radius:6px; border:1px solid rgba(0,240,255,0.4);" /></div>`
        : '';
      row.innerHTML = `
        <div class="message-meta">
          <span class="meta-sender">USER // QUERY</span>
          <span class="meta-time">${timeStr}</span>
        </div>
        <div class="message-box">${imgHtml}${escapeHtml(text)}</div>
      `;
    } else {
      const formattedContent = formatAIMessage(text);
      const exportId = extra && extra.exportId;
      const maxStep = (extra && extra.maxStep) || 1;
      const trace = (extra && extra.toolTrace) || [];

      let drawingBlock = '';
      if (svgDiagram) {
        const dlButtons = exportId
          ? `<span style="margin-left:auto; display:inline-flex; gap:6px;">
              <a href="/api/v3/exports/${exportId}/svg" download style="color:#00f0ff;font-size:10px;text-decoration:none;border:1px solid rgba(0,240,255,0.4);padding:2px 6px;border-radius:4px;">SVG</a>
              <a href="/api/v3/exports/${exportId}/png" download style="color:#00f0ff;font-size:10px;text-decoration:none;border:1px solid rgba(0,240,255,0.4);padding:2px 6px;border-radius:4px;">PNG</a>
              <a href="/api/v3/exports/${exportId}/pdf" download style="color:#00f0ff;font-size:10px;text-decoration:none;border:1px solid rgba(0,240,255,0.4);padding:2px 6px;border-radius:4px;">PDF</a>
              <a href="/api/v3/exports/${exportId}/dxf" download style="color:#34d399;font-size:10px;text-decoration:none;border:1px solid rgba(52,211,153,0.45);padding:2px 6px;border-radius:4px;">DXF</a>
            </span>`
          : '';
        const playbackBar = maxStep > 1
          ? `<div class="eg-playback-bar" style="display:flex;align-items:center;gap:8px;margin-top:8px;font-family:'JetBrains Mono',monospace;font-size:10px;color:#94a3b8;">
              <button type="button" class="pb-prev" style="background:#0f172a;color:#00f0ff;border:1px solid rgba(0,240,255,0.3);border-radius:4px;padding:2px 7px;cursor:pointer;">◀</button>
              <button type="button" class="pb-play" style="background:#0f172a;color:#00f0ff;border:1px solid rgba(0,240,255,0.3);border-radius:4px;padding:2px 8px;cursor:pointer;">▶ PLAY</button>
              <button type="button" class="pb-next" style="background:#0f172a;color:#00f0ff;border:1px solid rgba(0,240,255,0.3);border-radius:4px;padding:2px 7px;cursor:pointer;">▶</button>
              <span class="pb-label">STEP ${maxStep}/${maxStep}</span>
              <button type="button" class="pb-dims" style="background:#0f172a;color:#a78bfa;border:1px solid rgba(167,139,250,0.4);border-radius:4px;padding:2px 7px;cursor:pointer;">DIMS</button>
              ${dlButtons}
            </div>`
          : (dlButtons ? `<div style="display:flex;margin-top:8px;font-family:'JetBrains Mono',monospace;">${dlButtons}</div>` : '');
        drawingBlock = `<div class="eg-drawing-wrap" style="margin-top:12px;">${svgDiagram}${playbackBar}</div>`;
      }

      const traceHtml = trace.length
        ? `<details style="margin-top:10px;font-family:'JetBrains Mono',monospace;font-size:10px;color:#94a3b8;">
            <summary style="cursor:pointer;color:#38bdf8;">[ TOOL EXECUTION REPORT (${trace.length} step${trace.length>1?'s':''}) ]</summary>
            <div style="margin-top:6px;padding:6px 8px;background:rgba(15,23,42,0.7);border-radius:4px;">
              ${trace.map(t => `<div>• <strong>${escapeHtml(t.tool_name)}</strong> — ${escapeHtml(t.status)} (${t.latency_ms} ms): ${escapeHtml(t.summary)}</div>`).join('')}
            </div>
          </details>`
        : '';

      const badgeStyle = (badgeLabel === 'PROVIDER ERROR' || badgeLabel === 'ERROR')
        ? ' style="background:rgba(239,68,68,0.2);color:#fca5a5;border-color:rgba(239,68,68,0.5);"'
        : '';
      row.innerHTML = `
        <div class="message-meta">
          <span class="meta-sender">EG AGENT // RESPONSE</span>
          <span class="meta-badge"${badgeStyle}>${badgeLabel}</span>
          <span class="meta-time">${timeStr}</span>
        </div>
        <div class="message-box ai-content">${formattedContent}${drawingBlock}${traceHtml}</div>
      `;

      // Attach interactive step-by-step construction playback handlers
      const wrap = row.querySelector('.eg-drawing-wrap');
      if (wrap) {
        const svgEl = wrap.querySelector('svg');
        const labelEl = wrap.querySelector('.pb-label');
        const prevBtn = wrap.querySelector('.pb-prev');
        const nextBtn = wrap.querySelector('.pb-next');
        const playBtn = wrap.querySelector('.pb-play');
        const dimsBtn = wrap.querySelector('.pb-dims');
        if (svgEl && maxStep > 1) {
          let curStep = maxStep;
          let dimsOn = true;
          let timer = null;
          const applyStep = () => {
            svgEl.querySelectorAll('[data-step]').forEach((el) => {
              const s = parseInt(el.getAttribute('data-step') || '1', 10);
              const isDim = el.getAttribute('data-layer') === 'DIMENSION';
              el.style.display = (s <= curStep && (dimsOn || !isDim)) ? '' : 'none';
            });
            if (labelEl) labelEl.textContent = `STEP ${curStep}/${maxStep}`;
          };
          if (prevBtn) prevBtn.addEventListener('click', () => { curStep = Math.max(1, curStep - 1); applyStep(); });
          if (nextBtn) nextBtn.addEventListener('click', () => { curStep = Math.min(maxStep, curStep + 1); applyStep(); });
          if (dimsBtn) dimsBtn.addEventListener('click', () => { dimsOn = !dimsOn; applyStep(); });
          if (playBtn) playBtn.addEventListener('click', () => {
            if (timer) { clearInterval(timer); timer = null; playBtn.textContent = '▶ PLAY'; return; }
            curStep = 1; applyStep(); playBtn.textContent = '⏸ PAUSE';
            timer = setInterval(() => {
              if (curStep >= maxStep) { clearInterval(timer); timer = null; playBtn.textContent = '▶ PLAY'; return; }
              curStep += 1; applyStep();
            }, 700);
          });
        }
      }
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

  function appendThinkingIndicator(labelText = 'CONSULTING VERIFIED KNOWLEDGE UNITS &amp; SYNTHESIZING PROJECTION...') {
    const row = document.createElement('div');
    row.className = 'message-row ai thinking-row';
    row.innerHTML = `
      <div class="thinking-bubble">
        <div class="radar-spinner"></div>
        <span class="thinking-text">${labelText}</span>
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
