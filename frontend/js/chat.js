(function () {
  let currentThreadId = null;
  let currentThreadTitle = null;
  let allThreads = [];
  let messages = [];
  let isSending = false;
  let streamAbortController = null;
  let isGuestUser = false;
  let guestUsed = 0;
  let guestLimit = 6;
  let pendingAttachments = [];

  // Continuous Voice Mode state machine:
  // "off" | "listening" | "transcribing" | "thinking" | "speaking" | "muted"
  let voiceState = "off";
  let voiceModeActive = false;
  let micMuted = false;
  let voiceEpoch = 0;
  let micStream = null;
  let audioContext = null;
  let analyser = null;
  let vadTimer = null;
  let mediaRecorder = null;
  let speechChunks = [];
  let speechDetectedInTurn = false;
  let speechActiveFrames = 0;
  let bargeInHitCount = 0;
  let lastSpeechAt = 0;
  let turnStartedAt = 0;
  let noiseFloor = 0.005;

  // Synchronized parallel TTS + live word reveal state
  let ttsQueue = [];
  let ttsPendingQueue = [];
  let ttsInFlight = 0;
  const MAX_CONCURRENT_TTS = 3;
  let ttsPlaying = false;
  let currentTtsAudio = null;
  let activeTtsControllers = new Set();
  let ttsFinishWaiters = [];
  let revealRafId = null;
  let activeStreamProseNode = null;
  let activeCommittedText = "";

  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebar-backdrop");
  const emptyView = document.getElementById("empty-view");
  const activeView = document.getElementById("active-view");
  const homeSlot = document.getElementById("home-composer-slot");
  const activeSlot = document.getElementById("active-composer-slot");
  const composerWrapper = document.getElementById("composer-wrapper");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const micBtn = document.getElementById("mic-btn");
  const micIconOn = document.getElementById("mic-icon-on");
  const micIconOff = document.getElementById("mic-icon-off");
  const sendBtn = document.getElementById("send-btn");
  const sendWave = document.getElementById("send-icon-wave");
  const sendArrow = document.getElementById("send-icon-arrow");
  const sendClose = document.getElementById("send-icon-close");
  const voiceOrbContainer = document.getElementById("voice-orb-container");
  const voiceOrb = document.getElementById("voice-orb");
  const voiceOrbLabel = document.getElementById("voice-orb-label");
  const voiceStatus = document.getElementById("voice-status");
  const threadList = document.getElementById("thread-list");
  const messagesContainer = document.getElementById("messages-container");
  const messagesScroll = document.getElementById("messages-scroll");
  const scrollBottomBtn = document.getElementById("scroll-bottom-btn");
  const headerTitle = document.getElementById("header-title");
  const searchBoxWrap = document.getElementById("search-box-wrap");
  const threadSearchInput = document.getElementById("thread-search-input");
  const guestPill = document.getElementById("guest-pill");
  const guestRemainingText = document.getElementById("guest-remaining-text");
  const guestLimitModal = document.getElementById("guest-limit-modal");
  const closeGuestModalBtn = document.getElementById("close-guest-modal-btn");

  function updateGuestUi() {
    if (!isGuestUser) return;
    const left = Math.max(0, guestLimit - guestUsed);
    if (guestPill && guestRemainingText) {
      guestPill.classList.remove("hidden");
      guestRemainingText.textContent = `Guest • ${left} left`;
    }
  }

  function showGuestLimitModal() {
    stopVoiceMode();
    if (guestLimitModal) guestLimitModal.classList.remove("hidden");
  }

  if (closeGuestModalBtn && guestLimitModal) {
    closeGuestModalBtn.addEventListener("click", () => guestLimitModal.classList.add("hidden"));
    guestLimitModal.addEventListener("click", (e) => {
      if (e.target === guestLimitModal) guestLimitModal.classList.add("hidden");
    });
  }

  function setStatus(text, showTopAlert = false) {
    if (voiceOrbLabel && text) {
      voiceOrbLabel.textContent = text;
    }
    if (showTopAlert && text) {
      voiceStatus.textContent = text;
      voiceStatus.classList.remove("hidden");
    } else {
      voiceStatus.classList.add("hidden");
      voiceStatus.textContent = "";
    }
  }

  function updateHeaderTitle() {
    if (messages.length > 0 && currentThreadTitle) {
      headerTitle.textContent = currentThreadTitle;
    } else {
      headerTitle.textContent = "AI Assistant";
    }
  }

  function escapeHtml(str) {
    return (str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInline(line) {
    return line
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  }

  function renderMarkdown(raw) {
    const escaped = escapeHtml(raw || "");
    const codeBlocks = [];
    const withPlaceholders = escaped.replace(/```(?:\w+)?\n?([\s\S]*?)```/g, (_, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });

    const lines = withPlaceholders.split("\n");
    const out = [];
    let listType = null;

    function closeList() {
      if (listType) {
        out.push(`</${listType}>`);
        listType = null;
      }
    }

    function splitTableRow(line) {
      return line
        .trim()
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((c) => c.trim());
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const codeMatch = line.trim().match(/^@@CODEBLOCK_(\d+)@@$/);
      if (codeMatch) {
        closeList();
        out.push(codeBlocks[Number(codeMatch[1])]);
        continue;
      }

      // Markdown table detection
      if (
        line.trim().startsWith("|") &&
        i + 1 < lines.length &&
        /^\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1].trim())
      ) {
        closeList();
        const headers = splitTableRow(line);
        let htmlTable = "<table><thead><tr>" + headers.map((h) => `<th>${formatInline(h)}</th>`).join("") + "</tr></thead><tbody>";
        i += 2;
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          const cells = splitTableRow(lines[i]);
          htmlTable += "<tr>" + headers.map((_, idx) => `<td>${formatInline(cells[idx] || "")}</td>`).join("") + "</tr>";
          i += 1;
        }
        i -= 1;
        htmlTable += "</tbody></table>";
        out.push(htmlTable);
        continue;
      }

      const headingMatch = line.match(/^(#{1,4})\s+(.+)/);
      if (headingMatch) {
        closeList();
        const lvl = headingMatch[1].length;
        out.push(`<h${lvl}>${formatInline(headingMatch[2])}</h${lvl}>`);
        continue;
      }

      const ulMatch = line.match(/^\s*[-*]\s+(.+)/);
      if (ulMatch) {
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = line.match(/^\s*\d+\.\s+(.+)/);
      if (olMatch) {
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      closeList();
      if (line.trim()) {
        out.push(`<p>${formatInline(line)}</p>`);
      }
    }
    closeList();
    return out.join("") || `<p>${formatInline(escaped)}</p>`;
  }

  function syncComposerPlacement() {
    if (messages.length === 0) {
      emptyView.classList.remove("hidden");
      activeView.classList.add("hidden");
      homeSlot.appendChild(composerWrapper);
    } else {
      emptyView.classList.add("hidden");
      activeView.classList.remove("hidden");
      activeSlot.appendChild(composerWrapper);
    }
    updateHeaderTitle();
  }

  function updateComposerControls() {
    const hasText = chatInput.value.trim().length > 0;
    chatInput.placeholder = voiceModeActive ? "Type" : "Ask anything";

    voiceOrbContainer.classList.toggle("hidden", !voiceModeActive);
    micIconOn.classList.toggle("hidden", voiceModeActive && micMuted);
    micIconOff.classList.toggle("hidden", !(voiceModeActive && micMuted));
    micBtn.title = voiceModeActive ? (micMuted ? "Unmute mic" : "Mute mic") : "Start voice conversation";

    sendWave.classList.toggle("hidden", hasText || voiceModeActive);
    sendArrow.classList.toggle("hidden", !hasText);
    sendClose.classList.toggle("hidden", hasText || !voiceModeActive);
    sendBtn.title = hasText ? "Send" : voiceModeActive ? "End voice mode" : "Start voice mode";
  }

  function scrollToBottom(smooth = false) {
    if (!messagesScroll) return;
    messagesScroll.scrollTo({
      top: messagesScroll.scrollHeight,
      behavior: smooth ? "smooth" : "auto",
    });
  }

  function stopWordReveal() {
    if (revealRafId !== null) {
      cancelAnimationFrame(revealRafId);
      revealRafId = null;
    }
  }

  function resolveTtsWaiters() {
    const waiters = ttsFinishWaiters;
    ttsFinishWaiters = [];
    waiters.forEach((fn) => fn());
  }

  function cancelActivePlayback() {
    stopWordReveal();
    ttsQueue = [];
    ttsPendingQueue = [];
    ttsInFlight = 0;
    ttsPlaying = false;
    activeTtsControllers.forEach((ctrl) => {
      try {
        ctrl.abort();
      } catch (_) {}
    });
    activeTtsControllers.clear();

    if (currentTtsAudio) {
      try {
        currentTtsAudio.onended = null;
        currentTtsAudio.onerror = null;
        currentTtsAudio.pause();
        currentTtsAudio.currentTime = 0;
      } catch (_) {}
      currentTtsAudio = null;
    }
    voiceOrb.classList.remove("orb-speaking");
    resolveTtsWaiters();
  }

  function cancelActiveResponse() {
    voiceEpoch += 1;
    cancelActivePlayback();
    if (streamAbortController) {
      try {
        streamAbortController.abort();
      } catch (_) {}
      streamAbortController = null;
    }
  }

  function cleanTextForSpeech(raw) {
    return (raw || "")
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/[*_`#>-]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function pumpTtsPrefetch() {
    while (ttsInFlight < MAX_CONCURRENT_TTS && ttsPendingQueue.length > 0) {
      const task = ttsPendingQueue.shift();
      if (!task || task.epoch !== voiceEpoch) {
        if (task) task.resolveBlob(null);
        continue;
      }
      ttsInFlight += 1;
      const controller = new AbortController();
      activeTtsControllers.add(controller);

      fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: task.speechText }),
        signal: controller.signal,
      })
        .then((res) => (res.ok ? res.blob() : null))
        .catch(() => null)
        .then((blob) => {
          activeTtsControllers.delete(controller);
          ttsInFlight = Math.max(0, ttsInFlight - 1);
          task.resolveBlob(blob);
          pumpTtsPrefetch();
        });
    }
  }

  function revealChunkSyncedWithAudio(rawText, audio, proseNode, epoch) {
    stopWordReveal();
    const tokens = rawText.match(/\S+\s*/g) || [rawText];
    const baseText = activeCommittedText;
    const startMs = performance.now();

    function paintUpToCount(count) {
      if (!proseNode || epoch !== voiceEpoch) return;
      const partial = tokens.slice(0, count).join("");
      const combined = baseText + partial;
      proseNode.innerHTML = renderMarkdown(combined) + '<span class="stream-cursor"></span>';
      scrollToBottom(false);
    }

    function step() {
      if (epoch !== voiceEpoch || !audio || currentTtsAudio !== audio) return;
      const dur = audio.duration && isFinite(audio.duration) && audio.duration > 0
        ? audio.duration
        : Math.max(0.6, tokens.length * 0.24);
      const elapsed = audio.currentTime > 0
        ? audio.currentTime
        : (performance.now() - startMs) / 1000;
      const progress = Math.min(1, Math.max(0.05, elapsed / dur));
      const count = Math.max(1, Math.ceil(progress * tokens.length));
      paintUpToCount(count);
      if (progress < 1 && !audio.ended && !audio.paused) {
        revealRafId = requestAnimationFrame(step);
      }
    }

    paintUpToCount(1);
    revealRafId = requestAnimationFrame(step);

    return () => {
      stopWordReveal();
      if (epoch === voiceEpoch) {
        activeCommittedText = baseText + rawText;
        if (proseNode) {
          proseNode.innerHTML = renderMarkdown(activeCommittedText) + '<span class="stream-cursor"></span>';
          scrollToBottom(false);
        }
      }
    };
  }

  async function revealChunkFallback(rawText, proseNode, epoch) {
    stopWordReveal();
    const tokens = rawText.match(/\S+\s*/g) || [rawText];
    const baseText = activeCommittedText;
    for (let i = 1; i <= tokens.length; i++) {
      if (epoch !== voiceEpoch) return;
      const combined = baseText + tokens.slice(0, i).join("");
      if (proseNode) {
        proseNode.innerHTML = renderMarkdown(combined) + '<span class="stream-cursor"></span>';
        scrollToBottom(false);
      }
      await new Promise((r) => setTimeout(r, 45));
    }
    if (epoch === voiceEpoch) {
      activeCommittedText = baseText + rawText;
    }
  }

  async function processTtsQueue() {
    if (ttsPlaying) return;
    ttsPlaying = true;

    while (ttsQueue.length > 0) {
      const item = ttsQueue.shift();
      if (!item || item.epoch !== voiceEpoch) continue;

      try {
        const blob = await item.blobPromise;
        if (item.epoch !== voiceEpoch) break;

        if (voiceModeActive) {
          voiceState = "speaking";
          setStatus("Speaking...");
        }
        voiceOrb.classList.add("orb-speaking");

        if (!blob) {
          await revealChunkFallback(item.rawText, item.proseNode, item.epoch);
          continue;
        }

        const url = URL.createObjectURL(blob);
        await new Promise((resolve) => {
          const audio = new Audio(url);
          currentTtsAudio = audio;
          let finalizeReveal = null;

          const finish = () => {
            if (finalizeReveal) finalizeReveal();
            URL.revokeObjectURL(url);
            if (currentTtsAudio === audio) currentTtsAudio = null;
            resolve();
          };

          audio.onplay = () => {
            if (item.revealOnPlay && item.proseNode && !finalizeReveal) {
              finalizeReveal = revealChunkSyncedWithAudio(item.rawText, audio, item.proseNode, item.epoch);
            }
          };
          audio.onended = finish;
          audio.onerror = finish;
          audio.play().catch(async () => {
            if (item.revealOnPlay && item.proseNode) {
              await revealChunkFallback(item.rawText, item.proseNode, item.epoch);
            }
            finish();
          });
        });
      } catch (_) {
      }
    }

    ttsPlaying = false;
    voiceOrb.classList.remove("orb-speaking");
    resolveTtsWaiters();
  }

  function enqueueTtsChunk(rawText, epoch, proseNode = null, revealOnPlay = false) {
    const speechText = cleanTextForSpeech(rawText);
    if (!speechText) {
      if (revealOnPlay && proseNode && epoch === voiceEpoch) {
        activeCommittedText += rawText;
        proseNode.innerHTML = renderMarkdown(activeCommittedText) + '<span class="stream-cursor"></span>';
      }
      return;
    }
    if (epoch !== voiceEpoch) return;

    let resolveBlob;
    const blobPromise = new Promise((r) => {
      resolveBlob = r;
    });

    ttsQueue.push({
      epoch,
      rawText,
      speechText,
      proseNode,
      revealOnPlay,
      blobPromise,
    });
    ttsPendingQueue.push({ epoch, speechText, resolveBlob });
    pumpTtsPrefetch();
    processTtsQueue();
  }

  function extractNextSpeakableChunk(buffer) {
    const sentenceMatch = buffer.match(/^([\s\S]{15,}?(?:[.!?]+(?=\s|$)|\n+))([\s\S]*)$/);
    if (sentenceMatch) {
      return [sentenceMatch[1], sentenceMatch[2]];
    }
    if (buffer.length >= 90) {
      const clauseMatch = buffer.match(/^([\s\S]{45,105}?[,;:]\s+)([\s\S]*)$/);
      if (clauseMatch) {
        return [clauseMatch[1], clauseMatch[2]];
      }
      const spaceMatch = buffer.match(/^([\s\S]{80,115}?\s+)([\s\S]*)$/);
      if (spaceMatch) {
        return [spaceMatch[1], spaceMatch[2]];
      }
    }
    return null;
  }

  function waitForTtsQueue(epoch) {
    if (!ttsPlaying && ttsQueue.length === 0) return Promise.resolve();
    if (epoch !== voiceEpoch) return Promise.resolve();
    return new Promise((resolve) => {
      ttsFinishWaiters.push(resolve);
    });
  }

  async function playSingleText(text) {
    cancelActivePlayback();
    const epoch = voiceEpoch;
    const parts = (text || "").match(/[\s\S]{1,120}(?:[.!?\n]+|\s|$)/g) || [text];
    for (const part of parts) {
      if (part.trim()) enqueueTtsChunk(part, epoch, null, false);
    }
    await waitForTtsQueue(epoch);
  }

  function createAssistantActions(text) {
    const bar = document.createElement("div");
    bar.className = "flex items-center gap-1 mt-2";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.title = "Copy response";
    copyBtn.className = "p-1.5 rounded-lg text-[#737373] hover:text-[#ececec] hover:bg-white/[0.06] transition text-xs flex items-center gap-1";
    copyBtn.innerHTML = '<svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
    copyBtn.onclick = async () => {
      try {
        await navigator.clipboard.writeText(text);
        copyBtn.innerHTML = '<span class="text-[11px] text-emerald-400">Copied</span>';
        setTimeout(() => {
          copyBtn.innerHTML = '<svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
        }, 1400);
      } catch (_) {}
    };

    const speakBtn = document.createElement("button");
    speakBtn.type = "button";
    speakBtn.title = "Read aloud";
    speakBtn.className = "p-1.5 rounded-lg text-[#737373] hover:text-[#ececec] hover:bg-white/[0.06] transition text-xs flex items-center gap-1";
    speakBtn.innerHTML = '<svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>';
    speakBtn.onclick = () => playSingleText(text);

    bar.appendChild(copyBtn);
    bar.appendChild(speakBtn);
    return bar;
  }

  function renderMessages() {
    syncComposerPlacement();
    messagesContainer.innerHTML = "";

    messages.forEach((msg) => {
      if (msg.role === "user") {
        const row = document.createElement("div");
        row.className = "flex flex-col items-end gap-2";

        if (Array.isArray(msg.attachments) && msg.attachments.length > 0) {
          const filesWrap = document.createElement("div");
          filesWrap.className = "flex flex-wrap justify-end gap-2 max-w-[78%]";
          for (const fname of msg.attachments) {
            const ext = (fname.split(".").pop() || "DOC").toUpperCase().slice(0, 4);
            const card = document.createElement("div");
            card.className = "flex items-center gap-2.5 px-3 py-2 rounded-2xl bg-[#1c1c1c] border border-white/10 text-xs text-[#ececec]";
            card.innerHTML = `<span class="px-1.5 py-0.5 rounded-md bg-[#fb3c00] text-white text-[10px] font-bold tracking-wide">${escapeHtml(ext)}</span><span class="max-w-[200px] truncate font-medium">${escapeHtml(fname)}</span>`;
            filesWrap.appendChild(card);
          }
          row.appendChild(filesWrap);
        }

        const bubble = document.createElement("div");
        bubble.className = "bg-[#96adf8] text-[#111827] font-medium px-4 py-2.5 rounded-[22px] max-w-[78%] text-[15px] leading-relaxed whitespace-pre-wrap break-words shadow-sm";
        bubble.textContent = msg.content;
        row.appendChild(bubble);
        messagesContainer.appendChild(row);
      } else {
        const block = document.createElement("div");
        block.className = "bg-[#1c1c1c] border border-white/[0.07] rounded-[22px] px-5 py-4 shadow-sm";
        const wrap = document.createElement("div");
        wrap.className = "assistant-prose";
        wrap.innerHTML = renderMarkdown(msg.content);
        block.appendChild(wrap);
        block.appendChild(createAssistantActions(msg.content));
        messagesContainer.appendChild(block);
      }
    });

    scrollToBottom(false);
  }

  async function loadUser() {
    const res = await fetch("/api/auth/me");
    if (res.status === 401) {
      window.location.href = "/login";
      return false;
    }
    const data = await res.json();
    if (!data.ok) {
      window.location.href = "/login";
      return false;
    }
    const user = data.user;
    isGuestUser = user.role === "guest";
    if (isGuestUser) {
      guestUsed = Number(user.guest_used || 0);
      guestLimit = Number(user.guest_limit || 6);
      document.getElementById("home-greeting").textContent = "Good to see you.";
      document.getElementById("user-name").textContent = "Guest";
      document.getElementById("user-email").textContent = "Chats not saved";
      document.getElementById("user-avatar").textContent = "G";
      document.querySelectorAll(".user-only-suggestion").forEach((el) => el.classList.add("hidden"));
      document.querySelectorAll(".guest-only-suggestion").forEach((el) => el.classList.remove("hidden"));
      updateGuestUi();
      if (guestUsed >= guestLimit) {
        showGuestLimitModal();
      }
      return true;
    }

    const firstName = (user.name || "there").split(/\s+/)[0];
    document.getElementById("home-greeting").textContent = `Good to see you, ${firstName}.`;
    document.getElementById("user-name").textContent = user.name || "User";
    document.getElementById("user-email").textContent = user.email || "";
    const initials = (user.name || "U")
      .split(/\s+/)
      .map((p) => p[0])
      .join("")
      .slice(0, 2)
      .toUpperCase();
    document.getElementById("user-avatar").textContent = initials;
    loadGoogleIntegration();
    loadUploadedDocs();
    return true;
  }

  function renderAttachedDocs(docs) {
    const bar = document.getElementById("attached-docs-bar");
    if (!bar) return;
    if (isGuestUser || !docs || docs.length === 0) {
      bar.innerHTML = "";
      bar.classList.add("hidden");
      return;
    }

    bar.innerHTML = "";
    bar.classList.remove("hidden");
    for (const d of docs) {
      const chip = document.createElement("span");
      chip.className = "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#1b1b1b] border border-white/10 text-xs text-[#d4d4d4]";

      const label = document.createElement("span");
      label.className = "max-w-[160px] truncate";
      label.textContent = d.filename;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.title = "Remove document";
      delBtn.className = "text-[#8e8e8e] hover:text-white leading-none";
      delBtn.textContent = "×";
      delBtn.onclick = async () => {
        pendingAttachments = pendingAttachments.filter((p) => p.id !== d.id);
        renderAttachedDocs(pendingAttachments);
        await fetch(`/api/rag/docs/${encodeURIComponent(d.id)}`, { method: "DELETE" });
      };

      chip.appendChild(label);
      chip.appendChild(delBtn);
      bar.appendChild(chip);
    }
  }

  async function loadUploadedDocs() {
    // Keep composer chips clean for newly attached files; docs stay indexed in RAG store
  }

  async function loadGoogleIntegration() {
    const wrap = document.getElementById("google-connect-wrap");
    const btn = document.getElementById("google-connect-btn");
    const dot = document.getElementById("google-connect-dot");
    const text = document.getElementById("google-connect-text");
    if (!wrap || !btn || isGuestUser) return;

    wrap.classList.remove("hidden");
    const res = await fetch("/api/integrations/status");
    if (!res.ok) return;
    const data = await res.json();

    if (data.connected) {
      dot.className = "w-2 h-2 rounded-full bg-emerald-400";
      text.textContent = "Google Connected";
      btn.href = "#";
      btn.title = "Click to disconnect your Google Calendar & Gmail";
      btn.onclick = async (e) => {
        e.preventDefault();
        await fetch("/api/integrations/google/disconnect", { method: "POST" });
        loadGoogleIntegration();
      };
    } else {
      dot.className = "w-2 h-2 rounded-full bg-[#fb3c00]";
      text.textContent = "Connect Google";
      btn.href = "/api/integrations/google/connect";
      btn.title = "Connect your own Google Calendar & Gmail";
      btn.onclick = null;
    }
  }

  function renderThreadList(filterText = "") {
    if (isGuestUser) {
      threadList.innerHTML = '<div class="px-2.5 py-2 text-xs text-[#737373]">Guest chats are not saved.</div>';
      return;
    }
    const query = filterText.trim().toLowerCase();
    const filtered = query
      ? allThreads.filter((t) => (t.title || "").toLowerCase().includes(query))
      : allThreads;

    threadList.innerHTML = "";
    if (filtered.length === 0) {
      threadList.innerHTML = `<div class="px-2.5 py-2 text-xs text-[#737373]">${query ? "No matching chats" : "No recent chats"}</div>`;
      return;
    }

    for (const t of filtered) {
      const btn = document.createElement("button");
      const active = t.id === currentThreadId;
      btn.className = `w-full text-left px-3 py-2 rounded-full text-[13px] truncate transition ${
        active
          ? "bg-[#242424] text-white border border-white/10 font-medium"
          : "text-[#b4b4b4] hover:bg-[#1b1b1b] hover:text-white"
      }`;
      btn.textContent = t.title || "New chat";
      btn.onclick = () => selectThread(t.id, t.title);
      threadList.appendChild(btn);
    }
  }

  async function loadThreads() {
    const res = await fetch("/api/threads");
    if (!res.ok) return;
    const data = await res.json();
    allThreads = data.threads || [];
    renderThreadList(threadSearchInput ? threadSearchInput.value : "");
  }

  async function selectThread(threadId, title = null) {
    cancelActiveResponse();
    currentThreadId = threadId;
    currentThreadTitle = title;
    const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}`);
    if (!res.ok) return;
    const data = await res.json();
    messages = data.messages || [];
    if (!currentThreadTitle && messages.length > 0) {
      currentThreadTitle = messages[0].content.slice(0, 42);
    }
    renderMessages();
    renderThreadList(threadSearchInput ? threadSearchInput.value : "");
    closeMobileSidebar();
  }

  function startNewChat() {
    cancelActiveResponse();
    currentThreadId = null;
    currentThreadTitle = null;
    messages = [];
    renderMessages();
    renderThreadList(threadSearchInput ? threadSearchInput.value : "");
    chatInput.focus();
    closeMobileSidebar();
  }

  async function sendMessage(text, speakOut = false, lockedEpoch = null) {
    const cleaned = text.trim();
    if (!cleaned) return;
    if (isGuestUser && guestUsed >= guestLimit) {
      showGuestLimitModal();
      return;
    }

    if (lockedEpoch === null) {
      cancelActiveResponse();
    } else {
      cancelActivePlayback();
      if (streamAbortController) {
        try {
          streamAbortController.abort();
        } catch (_) {}
      }
    }

    const myEpoch = lockedEpoch !== null ? lockedEpoch : voiceEpoch;
    isSending = true;
    if (voiceModeActive) {
      voiceState = "thinking";
      setStatus("Thinking...");
    }

    streamAbortController = new AbortController();
    chatInput.value = "";
    chatInput.style.height = "auto";
    updateComposerControls();

    if (!currentThreadTitle) {
      currentThreadTitle = cleaned.slice(0, 42) + (cleaned.length > 42 ? "…" : "");
    }

    const isNewThread = !currentThreadId;
    const attachedNames = pendingAttachments.map((d) => d.filename);
    pendingAttachments = [];
    renderAttachedDocs(pendingAttachments);

    messages.push({ role: "user", content: cleaned, attachments: attachedNames });
    renderMessages();

    const streamBlock = document.createElement("div");
    streamBlock.className = "bg-[#1c1c1c] border border-white/[0.07] rounded-[22px] px-5 py-4 shadow-sm";
    const toolBadge = document.createElement("div");
    toolBadge.className = "hidden text-xs text-[#96adf8] font-medium mb-2 flex items-center gap-1.5";
    const proseNode = document.createElement("div");
    proseNode.className = "assistant-prose";
    proseNode.innerHTML = '<span class="stream-cursor"></span>';
    streamBlock.appendChild(toolBadge);
    streamBlock.appendChild(proseNode);
    messagesContainer.appendChild(streamBlock);
    scrollToBottom(false);

    activeStreamProseNode = proseNode;
    activeCommittedText = "";

    let streamedText = "";
    let chunkBuffer = "";
    let streamPaintScheduled = false;

    function scheduleStreamPaint() {
      if (streamPaintScheduled) return;
      streamPaintScheduled = true;
      requestAnimationFrame(() => {
        streamPaintScheduled = false;
        if (myEpoch !== voiceEpoch || !proseNode.isConnected) return;
        proseNode.innerHTML = renderMarkdown(streamedText) + '<span class="stream-cursor"></span>';
        scrollToBottom(false);
      });
    }

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: cleaned,
          thread_id: currentThreadId,
          attachments: attachedNames,
        }),
        signal: streamAbortController.signal,
      });

      if (res.status === 401) {
        window.location.href = "/login";
        return;
      }
      if (res.status === 403) {
        isSending = false;
        streamAbortController = null;
        messages.pop();
        renderMessages();
        showGuestLimitModal();
        return;
      }
      if (!res.ok || !res.body) {
        throw new Error(`Server returned ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done || myEpoch !== voiceEpoch) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const rawEvent of events) {
          const line = rawEvent.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;

          let evt;
          try {
            evt = JSON.parse(line.slice(6));
          } catch (_) {
            continue;
          }

          if (evt.type === "tool") {
            const stageLabels = {
              retriever: "Searching your documents...",
              grade_docs: "Checking document relevance...",
              generate_rag: "Drafting grounded answer...",
              grade_answer: "Verifying answer against document...",
              web_search: "Searching the web...",
            };
            toolBadge.textContent = stageLabels[evt.name] || `Running ${evt.name}...`;
            toolBadge.classList.remove("hidden");
          } else if (evt.type === "token") {
            toolBadge.classList.add("hidden");
            streamedText += evt.content;

            if (speakOut && myEpoch === voiceEpoch) {
              // Buffer chunks so words reveal on screen synchronized with spoken audio
              chunkBuffer += evt.content;
              let extracted;
              while ((extracted = extractNextSpeakableChunk(chunkBuffer)) !== null) {
                enqueueTtsChunk(extracted[0], myEpoch, proseNode, true);
                chunkBuffer = extracted[1];
              }
            } else {
              // Text-only mode: coalesce DOM markdown renders per animation frame
              scheduleStreamPaint();
            }
          } else if (evt.type === "done") {
            currentThreadId = evt.thread_id || currentThreadId;
            currentThreadTitle = evt.title || currentThreadTitle;
            if (isGuestUser && typeof evt.guest_used === "number") {
              guestUsed = evt.guest_used;
              guestLimit = evt.guest_limit || guestLimit;
              updateGuestUi();
            }
            if (!streamedText && evt.reply) {
              streamedText = evt.reply;
              chunkBuffer = evt.reply;
            }
          }
        }
      }

      isSending = false;
      streamAbortController = null;

      if (speakOut && myEpoch === voiceEpoch && voiceModeActive) {
        if (chunkBuffer.trim()) {
          enqueueTtsChunk(chunkBuffer, myEpoch, proseNode, true);
          chunkBuffer = "";
        }
        await waitForTtsQueue(myEpoch);
      }

      if (myEpoch === voiceEpoch) {
        const finalReply = streamedText || "No response.";
        messages.push({ role: "assistant", content: finalReply });
        renderMessages();
        if (isNewThread) loadThreads();
        if (isGuestUser && guestUsed >= guestLimit) {
          showGuestLimitModal();
        }
      } else {
        // Interrupted mid-speech: commit whatever words had already appeared cleanly
        const partialShown = activeCommittedText.trim();
        if (partialShown) {
          messages.push({ role: "assistant", content: partialShown });
        }
        renderMessages();
        if (isNewThread) loadThreads();
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        const shown = (speakOut ? activeCommittedText : streamedText).trim();
        if (shown) {
          messages.push({ role: "assistant", content: shown });
        }
        renderMessages();
      } else {
        messages.push({ role: "assistant", content: "Error while streaming response from server." });
        renderMessages();
      }
    } finally {
      isSending = false;
      streamAbortController = null;
      activeStreamProseNode = null;
    }
  }

  // -------------------
  // Sequential Voice Mode with Adaptive VAD & Barge-in
  // -------------------
  function stopTurnRecorderDiscard() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      try {
        speechDetectedInTurn = false;
        speechActiveFrames = 0;
        mediaRecorder.stop();
      } catch (_) {}
    }
  }

  function startListeningTurn() {
    if (!voiceModeActive || !micStream || micMuted) return;
    if (voiceState === "thinking" || voiceState === "speaking" || voiceState === "transcribing") return;
    if (mediaRecorder && mediaRecorder.state === "recording") return;

    const track = micStream.getAudioTracks()[0];
    if (!track || track.readyState !== "live") {
      stopVoiceMode();
      setStatus("Microphone disconnected", true);
      setTimeout(() => setStatus(""), 3000);
      return;
    }

    voiceState = "listening";
    setStatus("Listening...");
    speechChunks = [];
    speechDetectedInTurn = false;
    speechActiveFrames = 0;
    bargeInHitCount = 0;
    turnStartedAt = Date.now();
    lastSpeechAt = 0;

    const myEpoch = voiceEpoch;
    const rec = new MediaRecorder(micStream);
    mediaRecorder = rec;

    rec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) speechChunks.push(e.data);
    };

    rec.onstop = async () => {
      const hadSpeech = speechDetectedInTurn;
      const frames = speechActiveFrames;
      const chunks = speechChunks;
      speechChunks = [];
      if (mediaRecorder === rec) mediaRecorder = null;

      if (!voiceModeActive || micMuted || myEpoch !== voiceEpoch) return;

      if (!hadSpeech || frames < 2 || chunks.length === 0) {
        if (voiceState === "listening") {
          setTimeout(startListeningTurn, 40);
        }
        return;
      }

      const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
      if (blob.size < 300) {
        if (voiceState === "listening") {
          setTimeout(startListeningTurn, 40);
        }
        return;
      }

      voiceState = "transcribing";
      setStatus("Transcribing...");
      const form = new FormData();
      form.append("audio", blob, "voice_turn.webm");

      try {
        const res = await fetch("/api/stt", { method: "POST", body: form });
        const data = await res.json();
        if (!voiceModeActive || micMuted || myEpoch !== voiceEpoch) return;

        const transcript = (data.text || "").trim();
        const hasLettersOrDigits = /[a-zA-Z0-9]/.test(transcript);
        if (res.ok && hasLettersOrDigits) {
          await sendMessage(transcript, true, myEpoch);
        }
      } catch (_) {
      }

      if (voiceModeActive && !micMuted && myEpoch === voiceEpoch) {
        voiceState = "listening";
        setTimeout(startListeningTurn, 80);
      }
    };

    rec.start(200);
  }

  function triggerBargeIn() {
    bargeInHitCount = 0;
    cancelActiveResponse();
    voiceState = "listening";
    setStatus("Listening...");
    setTimeout(() => {
      if (voiceModeActive && !micMuted && voiceState === "listening") {
        startListeningTurn();
      }
    }, 140);
  }

  async function startVoiceMode() {
    if (isGuestUser && guestUsed >= guestLimit) {
      showGuestLimitModal();
      return;
    }
    if (voiceModeActive) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Microphone unavailable in this browser", true);
      setTimeout(() => setStatus(""), 3000);
      return;
    }

    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      audioContext = new (window.AudioContext || window.webkitAudioContext)();
      if (audioContext.state === "suspended") {
        await audioContext.resume();
      }
      const source = audioContext.createMediaStreamSource(micStream);
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);

      voiceModeActive = true;
      micMuted = false;
      voiceState = "listening";
      noiseFloor = 0.005;
      voiceOrb.classList.remove("orb-muted", "orb-speaking");
      updateComposerControls();

      const floatData = new Float32Array(analyser.fftSize);
      vadTimer = setInterval(() => {
        if (!voiceModeActive || !analyser || micMuted) return;

        analyser.getFloatTimeDomainData(floatData);
        let sumSq = 0;
        for (let i = 0; i < floatData.length; i++) {
          sumSq += floatData[i] * floatData[i];
        }
        const rms = Math.sqrt(sumSq / floatData.length);
        const now = Date.now();

        if (voiceState === "thinking" || voiceState === "speaking") {
          const bargeThreshold = Math.max(0.065, noiseFloor * 6.0);
          if (rms > bargeThreshold) {
            bargeInHitCount += 1;
            if (bargeInHitCount >= 3) {
              triggerBargeIn();
            }
          } else {
            bargeInHitCount = 0;
          }
          return;
        }

        if (voiceState !== "listening") return;

        const speechThreshold = Math.max(0.009, Math.min(0.035, noiseFloor * 2.3));

        if (rms > speechThreshold) {
          speechActiveFrames += 1;
          lastSpeechAt = now;
          if (speechActiveFrames >= 2 && !speechDetectedInTurn) {
            speechDetectedInTurn = true;
            setStatus("Hearing you...");
          }
          const scale = Math.min(1.18, 1 + rms * 2.2);
          voiceOrb.style.transform = `scale(${scale.toFixed(2)})`;
        } else {
          noiseFloor = noiseFloor * 0.94 + rms * 0.06;
          voiceOrb.style.transform = "";
        }

        if (mediaRecorder && mediaRecorder.state === "recording") {
          if (speechDetectedInTurn && lastSpeechAt > 0 && now - lastSpeechAt > 850) {
            mediaRecorder.stop();
          } else if (!speechDetectedInTurn && speechActiveFrames === 0 && now - turnStartedAt > 10000) {
            mediaRecorder.stop();
          }
        }
      }, 90);

      startListeningTurn();
    } catch (err) {
      stopVoiceMode();
      setStatus("Microphone permission denied", true);
      setTimeout(() => setStatus(""), 3000);
    }
  }

  function stopVoiceMode() {
    voiceModeActive = false;
    micMuted = false;
    voiceState = "off";

    if (vadTimer) {
      clearInterval(vadTimer);
      vadTimer = null;
    }
    cancelActiveResponse();
    stopTurnRecorderDiscard();
    mediaRecorder = null;
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    if (audioContext) {
      audioContext.close().catch(() => {});
      audioContext = null;
      analyser = null;
    }
    voiceOrb.style.transform = "";
    voiceOrb.classList.remove("orb-muted", "orb-speaking");
    setStatus("");
    updateComposerControls();
  }

  function toggleVoiceMute() {
    if (!voiceModeActive) {
      startVoiceMode();
      return;
    }
    micMuted = !micMuted;
    voiceOrb.classList.toggle("orb-muted", micMuted);
    if (micMuted) {
      voiceState = "muted";
      stopTurnRecorderDiscard();
      setStatus("Mic muted");
    } else {
      voiceState = "listening";
      setStatus("Listening...");
      startListeningTurn();
    }
    updateComposerControls();
  }

  voiceOrb.addEventListener("click", () => {
    if (voiceModeActive && (voiceState === "speaking" || voiceState === "thinking")) {
      triggerBargeIn();
    }
  });

  function openMobileSidebar() {
    sidebar.classList.remove("-translate-x-full");
    backdrop.classList.remove("hidden");
  }
  function closeMobileSidebar() {
    sidebar.classList.add("-translate-x-full");
    backdrop.classList.add("hidden");
  }

  messagesScroll.addEventListener("scroll", () => {
    const nearBottom =
      messagesScroll.scrollHeight - messagesScroll.scrollTop - messagesScroll.clientHeight < 90;
    scrollBottomBtn.classList.toggle("hidden", nearBottom);
  });
  scrollBottomBtn.addEventListener("click", () => scrollToBottom(true));

  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 144) + "px";
    updateComposerControls();
  });

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (chatInput.value.trim()) {
        sendMessage(chatInput.value, voiceModeActive);
      }
    }
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (chatInput.value.trim()) {
      sendMessage(chatInput.value, voiceModeActive);
    } else if (voiceModeActive) {
      stopVoiceMode();
    } else {
      startVoiceMode();
    }
  });

  micBtn.addEventListener("click", toggleVoiceMute);
  document.getElementById("new-chat-btn").addEventListener("click", startNewChat);

  const docUploadInput = document.getElementById("doc-upload-input");
  document.getElementById("composer-plus-btn").addEventListener("click", () => {
    if (isGuestUser) {
      setStatus("Sign in to upload documents", true);
      setTimeout(() => setStatus(""), 3000);
      return;
    }
    if (docUploadInput) docUploadInput.click();
  });

  if (docUploadInput) {
    docUploadInput.addEventListener("change", async () => {
      if (!docUploadInput.files || docUploadInput.files.length === 0) return;
      const form = new FormData();
      for (const f of docUploadInput.files) {
        form.append("files", f);
      }
      docUploadInput.value = "";
      setStatus("Indexing document...", true);
      try {
        const res = await fetch("/api/rag/upload", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          setStatus(data.error || "Upload failed", true);
          setTimeout(() => setStatus(""), 4000);
        } else {
          const newlyAdded = data.uploaded || [];
          pendingAttachments = [...pendingAttachments, ...newlyAdded];
          renderAttachedDocs(pendingAttachments);
          setStatus("Attached to message", true);
          setTimeout(() => setStatus(""), 2500);
        }
      } catch (_) {
        setStatus("Upload failed", true);
        setTimeout(() => setStatus(""), 3500);
      }
    });
  }
  document.getElementById("open-sidebar-btn").addEventListener("click", openMobileSidebar);
  document.getElementById("close-sidebar-btn").addEventListener("click", closeMobileSidebar);
  backdrop.addEventListener("click", closeMobileSidebar);

  document.getElementById("toggle-search-btn").addEventListener("click", () => {
    searchBoxWrap.classList.toggle("hidden");
    if (!searchBoxWrap.classList.contains("hidden")) {
      threadSearchInput.focus();
    } else {
      threadSearchInput.value = "";
      renderThreadList("");
    }
  });

  threadSearchInput.addEventListener("input", () => renderThreadList(threadSearchInput.value));

  document.querySelectorAll(".suggestion-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendMessage(btn.dataset.prompt || "", voiceModeActive));
  });

  document.getElementById("logout-btn").addEventListener("click", async () => {
    stopVoiceMode();
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/";
  });

  syncComposerPlacement();
  updateComposerControls();
  loadUser().then((ok) => {
    if (!ok) return;
    if (isGuestUser) {
      renderThreadList();
    } else {
      loadThreads();
    }
  });
})();
