async function fetchJSON(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || "请求失败");
  return data;
}

function renderHistory(items) {
  const qaList = document.getElementById("qaList");
  qaList.innerHTML = "";
  if (!items.length) {
    qaList.innerHTML = '<div class="qa-card">暂无历史问答记录。</div>';
    return;
  }

  items.forEach((item) => {
    const card = document.createElement("div");
    card.className = "qa-card";
    const sourceText = (item.sources || [])
      .slice(0, 6)
      .map((s) => s.source_file || "")
      .filter(Boolean)
      .join("；");
    card.innerHTML = `
      <div class="qa-q">Q：${item.question}</div>
      <div class="qa-a">A：${item.answer}</div>
      <div class="qa-a" style="margin-top:8px;color:#667;">来源：${sourceText || "无"}</div>
    `;
    qaList.appendChild(card);
  });

  qaList.scrollTop = qaList.scrollHeight;
}

async function loadHistory() {
  const data = await fetchJSON("/api/history");
  renderHistory(data.data || []);
}

async function refreshStatus() {
  const data = await fetchJSON("/api/status");
  document.getElementById("loadedDocs").innerText = data.loaded_docs;
  document.getElementById("chunkCount").innerText = data.chunk_count;
  document.getElementById("missingPaths").innerText =
    (data.missing_paths || []).join("；") || "无";
  if (data.init_error) {
    document.getElementById("loadingText").style.display = "inline";
    document.getElementById("loadingText").style.color = "#dc3545";
    document.getElementById("loadingText").innerText = `初始化失败：${data.init_error}`;
    document.getElementById("askBtn").disabled = true;
  }
}

async function runHealthCheck() {
  try {
    const data = await fetchJSON("/api/health");
    document.getElementById("healthStatus").innerText = data.ok ? "正常" : "异常";
    if (data.ok) {
      document.getElementById("healthDetails").innerText =
        `chat=${data.chat_model}，embedding=${data.embedding_model}`;
      return;
    }
    document.getElementById("healthDetails").innerText =
      (data.errors || []).join(" | ") || "未知错误";
  } catch (err) {
    document.getElementById("healthStatus").innerText = "异常";
    document.getElementById("healthDetails").innerText = err.message || "健康检查失败";
  }
}

function setLoading(flag) {
  document.getElementById("loadingText").style.display = flag ? "inline" : "none";
  document.getElementById("askBtn").disabled = flag;
}

async function askQuestion() {
  const input = document.getElementById("questionInput");
  const question = input.value.trim();
  if (!question) {
    alert("请输入问题");
    return;
  }

  try {
    setLoading(true);
    await fetchJSON("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    input.value = "";
    await loadHistory();
    await refreshStatus();
  } catch (err) {
    alert(err.message || "提问失败");
  } finally {
    setLoading(false);
  }
}

async function clearHistory() {
  try {
    await fetchJSON("/api/history/clear", { method: "POST" });
    await loadHistory();
    await refreshStatus();
  } catch (err) {
    alert(err.message || "清空历史失败");
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  document.getElementById("askBtn").addEventListener("click", askQuestion);
  document.getElementById("clearBtn").addEventListener("click", clearHistory);
  await loadHistory();
  await refreshStatus();
  await runHealthCheck();
});
