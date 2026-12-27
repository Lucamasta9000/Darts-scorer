const SUN_SVG =
  '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>';
const MOON_SVG =
  '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

let toastTimer = null;
export function showToast(message) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = message;
  el.classList.add("show");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => el.classList.remove("show"), 2400);
}

export function initThemeToggle() {
  const btn = document.getElementById("theme-toggle");
  const icon = document.getElementById("theme-icon");
  const label = document.getElementById("theme-label");

  function syncUI(theme) {
    if (icon) icon.innerHTML = theme === "dark" ? SUN_SVG : MOON_SVG;
    if (label) label.textContent = theme === "dark" ? "Light" : "Dark";
    if (btn) btn.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
  }

  const current = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  syncUI(current);

  if (btn) {
    btn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("oche-theme", next);
      } catch (_err) {
        // Ignore storage failures
      }
      syncUI(next);
    });
  }
}

export function syncSeg(seg) {
  if (!seg) return;
  const active = seg.querySelector(":scope > .active");
  const thumb = seg.querySelector(":scope > .seg-thumb");
  if (!active || !thumb) return;
  if (active.offsetWidth === 0) return;
  thumb.style.width = `${active.offsetWidth}px`;
  thumb.style.transform = `translateX(${active.offsetLeft}px)`;
}

const segObserver = typeof ResizeObserver === "function"
  ? new ResizeObserver((entries) => {
      for (const entry of entries) {
        syncSeg(entry.target);
      }
    })
  : null;

export function initSeg(segOrId, onSelect) {
  const seg = typeof segOrId === "string" ? document.getElementById(segOrId) : segOrId;
  if (!seg) return;

  seg.querySelectorAll(":scope > button").forEach((btn) => {
    btn.addEventListener("click", () => {
      seg.querySelectorAll(":scope > button, :scope > a").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
      syncSeg(seg);
      if (onSelect) onSelect(btn);
    });
  });

  if (segObserver) segObserver.observe(seg);
  requestAnimationFrame(() => syncSeg(seg));
}

export function setSegActive(segOrId, predicate) {
  const seg = typeof segOrId === "string" ? document.getElementById(segOrId) : segOrId;
  if (!seg) return;
  seg.querySelectorAll(":scope > button").forEach((btn) => {
    btn.classList.toggle("active", Boolean(predicate(btn)));
  });
  syncSeg(seg);
}

export function setSwitch(el, checked) {
  if (!el) return;
  el.setAttribute("aria-checked", String(Boolean(checked)));
}

export function isSwitchOn(el) {
  return Boolean(el && el.getAttribute("aria-checked") === "true");
}

export function bindSwitch(el, onChange) {
  if (!el) return;
  el.addEventListener("click", () => {
    const next = !isSwitchOn(el);
    setSwitch(el, next);
    if (onChange) onChange(next);
  });
}

// Accessible Sheet Modal Manager with Focus Trap & Return
const sheetReturnFocus = new Map();

function focusablesIn(container) {
  return Array.from(
    container.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])')
  ).filter((el) => el.offsetParent !== null);
}

export function openSheet(id) {
  const backdrop = document.getElementById(id);
  if (!backdrop) return;
  sheetReturnFocus.set(id, document.activeElement);
  backdrop.classList.add("open");
  requestAnimationFrame(() => {
    backdrop.querySelectorAll(".seg").forEach(syncSeg);
    const first = focusablesIn(backdrop)[0];
    if (first) first.focus();
  });
}

export function closeSheet(id) {
  const backdrop = document.getElementById(id);
  if (!backdrop || !backdrop.classList.contains("open")) return;
  backdrop.classList.remove("open");
  const prev = sheetReturnFocus.get(id);
  if (prev && typeof prev.focus === "function") {
    prev.focus();
  }
  sheetReturnFocus.delete(id);
}

export function bindSheetClosers() {
  document.querySelectorAll(".sheet-backdrop").forEach((backdrop) => {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeSheet(backdrop.id);
    });
  });
  document.querySelectorAll("[data-close-sheet]").forEach((btn) => {
    btn.addEventListener("click", () => closeSheet(btn.dataset.closeSheet));
  });
  document.addEventListener("keydown", (e) => {
    const open = document.querySelector(".sheet-backdrop.open");
    if (!open) return;
    if (e.key === "Escape") {
      e.preventDefault();
      closeSheet(open.id);
      return;
    }
    if (e.key === "Tab") {
      const items = focusablesIn(open);
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  });
}
