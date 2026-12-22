let currentThreadId = localStorage.getItem("travel_thread_id") || null;
let latestAnswerMarkdown = "";
let latestResultBlocked = false;
let waitingForApproval = false;
const storedAuthToken = sessionStorage.getItem("tripmate_auth_token") || "";

function applyTheme(theme) {
  const isDark = theme === "dark";
  const themeToggle = document.getElementById("themeToggle");

  document.documentElement.dataset.theme = theme;
  themeToggle.setAttribute("aria-pressed", String(isDark));
  themeToggle.setAttribute("aria-label", `Switch to ${isDark ? "light" : "dark"} mode`);
  themeToggle.querySelector(".theme-label").textContent = `${isDark ? "Light" : "Dark"} mode`;
  themeToggle.querySelector(".theme-moon").classList.toggle("hidden", isDark);
  themeToggle.querySelector(".theme-sun").classList.toggle("hidden", !isDark);
}

function initializeTheme() {
  const savedTheme = localStorage.getItem("tripmate_theme");
  const initialTheme = savedTheme === "light" || savedTheme === "dark"
    ? savedTheme
    : (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const themeToggle = document.getElementById("themeToggle");

  applyTheme(initialTheme);
  themeToggle.addEventListener("click", () => {
    const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem("tripmate_theme", nextTheme);
    applyTheme(nextTheme);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initializeTheme();
  const tokenInput = document.getElementById("authToken");
  if (tokenInput && storedAuthToken) {
    tokenInput.value = storedAuthToken;
  }
});

function authHeaders() {
  const tokenInput = document.getElementById("authToken");
  const token = tokenInput ? tokenInput.value.trim() : storedAuthToken;
  if (token) {
    sessionStorage.setItem("tripmate_auth_token", token);
    return {
      "Authorization": `Bearer ${token}`,
      "Content-Type": "application/json"
    };
  }
  return {
    "Content-Type": "application/json"
  };
}

async function streamProgress(threadId) {
  const response = await fetch(`/api/travel/progress/${encodeURIComponent(threadId)}`, {
    headers: authHeaders()
  });
  if (!response.ok || !response.body) {
    return;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  while (true) {
    const chunk = await reader.read();
    if (chunk.done) {
      break;
    }
    const text = decoder.decode(chunk.value, { stream: true });
    text.split("\n\n").forEach((block) => {
      const dataLine = block.split("\n").find((line) => line.startsWith("data: "));
      if (dataLine) {
        try {
          const eventData = JSON.parse(dataLine.slice(6));
          if (eventData.message) {
            document.getElementById("supervisorReasoning").textContent =
              eventData.message;
          }
        } catch (_error) {
          // Ignore malformed transport frames.
        }
      }
    });
  }
}

const AGENT_LABELS = {
  flight_agent: "✈️ Flight Agent",
  hotel_agent: "🏨 Hotel Agent",
  weather_agent: "🌦️ Weather Agent",
  budget_agent: "💰 Budget Agent",
  itinerary_agent: "🗓️ Itinerary Agent"
};

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");

  sendBtn.disabled = isLoading;
  approveBtn.disabled = isLoading;
  reviseBtn.disabled = isLoading;

  if (isLoading && mode === "draft") {
    btnText.classList.add("hidden");
    btnLoader.classList.remove("hidden");
  } else {
    btnText.classList.remove("hidden");
    btnLoader.classList.add("hidden");
  }
}

function showError(message) {
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideError() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function renderMarkdown(element, markdown) {
  if (typeof marked !== "undefined") {
    const parsed = marked.parse(markdown || "");
    if (typeof DOMPurify !== "undefined") {
      element.innerHTML = DOMPurify.sanitize(parsed);
    } else {
      element.textContent = markdown || "";
    }
  } else {
    element.innerText = markdown || "";
  }
}

function showWorkflow(data) {
  const section = document.getElementById("workflowSection");
  const workflowStatus = document.getElementById("workflowStatus");
  const workflowTitle = document.getElementById("workflowTitle");
  const reasoning = document.getElementById("supervisorReasoning");
  const chips = document.getElementById("agentChips");
  const guardrailBadge = document.getElementById("guardrailBadge");
  const isBlocked = data.guardrail_allowed === false;

  reasoning.textContent = data.supervisor_reasoning || "Supervisor routing completed.";
  workflowStatus.textContent = isBlocked ? "REQUEST BLOCKED" : "IN PROGRESS";
  workflowTitle.textContent = isBlocked
    ? "This request wasn't processed"
    : "Putting your plan together";
  chips.innerHTML = "";

  (data.selected_agents || []).forEach((agent) => {
    const chip = document.createElement("span");
    chip.className = "agent-chip";
    chip.textContent = AGENT_LABELS[agent] || agent;
    chips.appendChild(chip);
  });

  if (isBlocked) {
    guardrailBadge.textContent = "Guardrail blocked";
    guardrailBadge.classList.add("blocked");
  } else {
    guardrailBadge.textContent = "Guardrail passed";
    guardrailBadge.classList.remove("blocked");
  }

  section.classList.remove("hidden");
}

function showResult(answer, threadId, isDraft = false, isBlocked = false) {
  latestAnswerMarkdown = answer || "";
  latestResultBlocked = isBlocked;

  const resultSection = document.getElementById("resultSection");
  const resultBox = document.getElementById("resultBox");
  const threadInfo = document.getElementById("threadInfo");
  const resultEyebrow = document.getElementById("resultEyebrow");
  const resultActions = document.getElementById("resultActions");
  const resultTitle = document.getElementById("resultTitle");

  renderMarkdown(resultBox, latestAnswerMarkdown);
  threadInfo.textContent = `Thread ID: ${threadId}`;
  resultEyebrow.textContent = isBlocked ? "REQUEST STATUS" : "YOUR ITINERARY";
  resultTitle.textContent = isBlocked
    ? "Request Not Accepted"
    : isDraft
      ? "Draft Travel Plan"
      : "Your Final AI Travel Plan";
  resultActions.classList.toggle("hidden", isBlocked);
  resultSection.classList.remove("hidden");

  resultSection.scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}

function showApproval(data) {
  waitingForApproval = true;
  const section = document.getElementById("approvalSection");
  const approvalRequest = document.getElementById("approvalRequest");
  approvalRequest.textContent = data.approval_request ||
    "Approve the draft or provide feedback before the final plan is generated.";
  section.classList.remove("hidden");
}

function hideApproval() {
  waitingForApproval = false;
  document.getElementById("approvalSection").classList.add("hidden");
  document.getElementById("approvalFeedback").value = "";
}

async function sendMessage() {
  hideError();

  if (waitingForApproval) {
    showError("Please approve or revise the current draft before starting another plan.");
    return;
  }

  const input = document.getElementById("userInput");
  const message = input.value.trim();

  if (!message) {
    showError("Please enter your travel request first.");
    return;
  }

  setLoading(true, "draft");

  try {
    const response = await fetch("/api/travel", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        message: message,
        thread_id: currentThreadId
      })
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(data.error || data.detail || "Something went wrong.");
    }

    currentThreadId = data.thread_id;
    localStorage.setItem("travel_thread_id", currentThreadId);

    showWorkflow(data);

    if (data.guardrail_allowed === false) {
      hideApproval();
      showResult(data.answer, data.thread_id, false, true);
    } else {
      streamProgress(data.thread_id).catch(() => {});
      if (data.requires_approval) {
        showResult(data.itinerary || data.answer, data.thread_id, true);
        showApproval(data);
      } else {
        hideApproval();
        showResult(data.answer, data.thread_id, false);
      }
    }
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "draft");
  }
}

async function submitApproval(approved) {
  hideError();

  if (!currentThreadId || !waitingForApproval) {
    showError("There is no draft waiting for approval.");
    return;
  }

  const feedbackInput = document.getElementById("approvalFeedback");
  const feedback = feedbackInput.value.trim();

  if (!approved && !feedback) {
    showError("Please enter revision feedback before requesting changes.");
    feedbackInput.focus();
    return;
  }

  setLoading(true, "approval");

  try {
    const response = await fetch("/api/travel/approve", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        thread_id: currentThreadId,
        approved: approved,
        feedback: feedback
      })
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(data.error || data.detail || "Could not resume the travel workflow.");
    }

    showWorkflow(data);

    if (data.requires_approval) {
      showResult(data.answer, data.thread_id, true);
      showApproval(data);
    } else {
      hideApproval();
      showResult(data.answer, data.thread_id, false);
    }
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}

function copyResult() {
  const resultBox = document.getElementById("resultBox");
  const text = resultBox.innerText;

  if (!text) {
    return;
  }

  navigator.clipboard.writeText(text)
    .then(() => {
      const copyBtn = document.querySelector(".copy-btn");
      const oldText = copyBtn.textContent;
      copyBtn.textContent = "Copied!";

      setTimeout(() => {
        copyBtn.textContent = oldText;
      }, 1400);
    })
    .catch(() => {
      showError("Could not copy result.");
    });
}

function downloadPDF() {
  const pdfContent = document.getElementById("pdfContent");

  if (latestResultBlocked) {
    showError("A blocked request has no travel plan to download.");
    return;
  }

  if (!latestAnswerMarkdown || !pdfContent) {
    showError("No travel plan available to download.");
    return;
  }

  const downloadBtn = document.querySelector(".download-btn");
  const oldText = downloadBtn.textContent;
  downloadBtn.textContent = "Preparing PDF...";
  downloadBtn.disabled = true;

  const options = {
    margin: 0.5,
    filename: "ai-travel-plan.pdf",
    image: {
      type: "jpeg",
      quality: 0.98
    },
    html2canvas: {
      scale: 2,
      useCORS: true,
      backgroundColor: "#ffffff",
      scrollY: 0
    },
    jsPDF: {
      unit: "in",
      format: "a4",
      orientation: "portrait"
    },
    pagebreak: {
      mode: ["css", "legacy"],
      avoid: [
        ".result-box h1",
        ".result-box h2",
        ".result-box h3"
      ]
    }
  };

  pdfContent.classList.add("pdf-exporting");

  html2pdf()
    .set(options)
    .from(pdfContent)
    .save()
    .then(() => {
      pdfContent.classList.remove("pdf-exporting");
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
    })
    .catch(() => {
      pdfContent.classList.remove("pdf-exporting");
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
      showError("Could not download PDF.");
    });
}

document.addEventListener("keydown", function(event) {
  if (event.ctrlKey && event.key === "Enter") {
    sendMessage();
  }
});
