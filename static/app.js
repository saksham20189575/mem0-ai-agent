const STORAGE_KEY = "memorymate_user_id";

const chatEl = document.getElementById("chat");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("message-input");
const sendButtonEl = document.getElementById("send-button");
const userIdEl = document.getElementById("user-id");
const loadingEl = document.getElementById("loading");
const errorBannerEl = document.getElementById("error-banner");
const memoriesUsedEl = document.getElementById("memories-used");
const memoriesAllEl = document.getElementById("memories-all");
const memoriesAllHintEl = document.getElementById("memories-all-hint");
const loadAllButtonEl = document.getElementById("load-all-memories");
const toggleMemoriesEl = document.getElementById("toggle-memories");
const memoriesPanelEl = document.getElementById("memories-panel");

let previousUserId = null;

function showError(message) {
  errorBannerEl.textContent = message;
  errorBannerEl.classList.remove("hidden");
}

function clearError() {
  errorBannerEl.textContent = "";
  errorBannerEl.classList.add("hidden");
}

function setLoading(isLoading) {
  loadingEl.classList.toggle("hidden", !isLoading);
  inputEl.disabled = isLoading;
  sendButtonEl.disabled = isLoading;
}

function getUserId() {
  return userIdEl.value.trim().toLowerCase();
}

function appendMessage(role, text) {
  const row = document.createElement("div");
  row.className = `message-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  row.appendChild(bubble);
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function formatTimestamp(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
}

function scoreClass(score) {
  if (score >= 0.7) return "score score-high";
  if (score >= 0.5) return "score score-mid";
  return "score score-low";
}

function renderMemoryList(container, memories, emptyText, { showTimestamps = false } = {}) {
  container.innerHTML = "";

  if (!memories.length) {
    const empty = document.createElement("li");
    empty.className = "memories-empty";
    empty.textContent = emptyText;
    container.appendChild(empty);
    return;
  }

  const sorted = [...memories].sort((a, b) => {
    const aScore = a.score ?? -1;
    const bScore = b.score ?? -1;
    return bScore - aScore;
  });

  for (const item of sorted) {
    const li = document.createElement("li");

    const text = document.createElement("span");
    text.className = "memory-text";
    text.textContent = item.memory;
    li.appendChild(text);

    if (item.score != null) {
      const score = document.createElement("span");
      score.className = scoreClass(item.score);
      score.textContent = `semantic score: ${item.score.toFixed(2)}`;
      li.appendChild(score);
    }
    if (showTimestamps && item.updated_at) {
      const timestamp = document.createElement("span");
      timestamp.className = "timestamp";
      timestamp.textContent = `updated: ${formatTimestamp(item.updated_at)}`;
      li.appendChild(timestamp);
    }
    container.appendChild(li);
  }
}

async function fetchConfig() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) return;
    const data = await response.json();
    if (!localStorage.getItem(STORAGE_KEY) && data.default_user_id) {
      userIdEl.value = data.default_user_id;
    }
  } catch {
    // Non-fatal — fallback user id remains in the input.
  }
}

async function loadAllMemories() {
  const userId = getUserId();
  if (!userId) {
    showError("Enter a user id before loading memories.");
    return;
  }

  try {
    const response = await fetch(`/api/memories?user_id=${encodeURIComponent(userId)}`);
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Failed to load memories");
    }
    memoriesAllEl.classList.remove("hidden");
    memoriesAllHintEl.classList.remove("hidden");
    renderMemoryList(memoriesAllEl, data.memories, "No stored memories yet.", {
      showTimestamps: true,
    });
  } catch (error) {
    showError(error.message || "Failed to load memories");
  }
}

async function sendMessage(message) {
  const userId = getUserId();
  if (!userId) {
    showError("User id is required.");
    return;
  }

  clearError();
  setLoading(true);
  appendMessage("user", message);
  inputEl.value = "";

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, user_id: userId }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(
        typeof data.detail === "string" ? data.detail : "Chat request failed"
      );
    }

    appendMessage("assistant", data.response);
    renderMemoryList(
      memoriesUsedEl,
      data.memories_used || [],
      "No relevant memories for this turn."
    );
    memoriesAllEl.classList.add("hidden");
    memoriesAllEl.innerHTML = "";
    memoriesAllHintEl.classList.add("hidden");
  } catch (error) {
    showError(error.message || "Something went wrong. Try again.");
  } finally {
    setLoading(false);
    inputEl.focus();
  }
}

function handleUserIdChange() {
  const userId = getUserId();
  localStorage.setItem(STORAGE_KEY, userId);

  if (previousUserId && previousUserId !== userId) {
    chatEl.innerHTML = "";
    renderMemoryList(memoriesUsedEl, [], "No relevant memories for this turn.");
    memoriesAllEl.classList.add("hidden");
    memoriesAllEl.innerHTML = "";
    memoriesAllHintEl.classList.add("hidden");
  }
  previousUserId = userId;
}

document.addEventListener("DOMContentLoaded", async () => {
  userIdEl.value = localStorage.getItem(STORAGE_KEY) || "priya";
  previousUserId = getUserId();
  await fetchConfig();
  handleUserIdChange();

  renderMemoryList(memoriesUsedEl, [], "No relevant memories for this turn.");

  formEl.addEventListener("submit", (event) => {
    event.preventDefault();
    const message = inputEl.value.trim();
    if (!message) return;
    sendMessage(message);
  });

  userIdEl.addEventListener("change", handleUserIdChange);
  userIdEl.addEventListener("blur", handleUserIdChange);

  loadAllButtonEl.addEventListener("click", loadAllMemories);

  toggleMemoriesEl.addEventListener("click", () => {
    const collapsed = memoriesPanelEl.classList.toggle("collapsed");
    toggleMemoriesEl.textContent = collapsed ? "Show" : "Hide";
  });
});
