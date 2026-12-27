export async function getJSON(url) {
  const res = await fetch(url, { cache: "no-store" });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

export async function postJSON(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

export function createLiveConnection({ onState, onConnectionChange }) {
  let source = null;
  let pollTimer = null;
  let closed = false;
  let pollingActive = false;
  let lastSeq = -1;
  let sseGen = 0;

  function startPolling() {
    if (closed || pollingActive) return;
    pollingActive = true;
    onConnectionChange(false);
    const tick = async () => {
      if (closed || !pollingActive) return;
      const reqGen = sseGen;
      try {
        const data = await getJSON("/api/state");
        if (!closed && pollingActive && sseGen === reqGen) {
          onState(data);
          onConnectionChange(true);
        }
      } catch (_err) {
        if (!closed && pollingActive) {
          onConnectionChange(false);
        }
      }
      if (!closed && pollingActive) {
        pollTimer = window.setTimeout(tick, 1500);
      }
    };
    tick();
  }

  function stopPolling() {
    pollingActive = false;
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function connect() {
    if (closed) return;
    if (typeof window.EventSource !== "function") {
      startPolling();
      return;
    }
    try {
      source = new EventSource("/api/events");
      source.onopen = () => {
        lastSeq = -1;
      };
      source.addEventListener("state", (evt) => {
        if (evt.lastEventId !== undefined && evt.lastEventId !== "") {
          const seq = Number(evt.lastEventId);
          if (Number.isFinite(seq)) {
            if (lastSeq >= 0 && seq < lastSeq) return;
            lastSeq = seq;
          }
        }
        sseGen += 1;
        stopPolling();
        onConnectionChange(true);
        try {
          onState(JSON.parse(evt.data));
        } catch (_err) {
          // Ignore malformed frame
        }
      });
      source.onerror = () => {
        if (!closed) {
          startPolling();
        }
      };
    } catch (_err) {
      startPolling();
    }
  }

  function close() {
    closed = true;
    stopPolling();
    if (source) {
      source.close();
      source = null;
    }
  }

  window.addEventListener("pagehide", close);
  connect();
  return { close };
}
