/* FindIt Detective — Vanilla JS progressive enhancement (WCAG 2.1 AA) */
document.addEventListener("DOMContentLoaded", () => {
  initMobileNav();
  initLiveCounters();
  initGauges();
  initReportWizard();
  initInterrogationWizard();
  initDemoRunner();
});

/* ---------------- Accessible Toast Helper ---------------- */
function showToast(message) {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.setAttribute("role", "status");

  const text = document.createElement("span");
  text.textContent = message;

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "toast-close";
  closeBtn.setAttribute("aria-label", "Dismiss notification");
  closeBtn.textContent = "×";
  closeBtn.addEventListener("click", () => toast.remove());

  toast.appendChild(text);
  toast.appendChild(closeBtn);
  region.appendChild(toast);

  window.setTimeout(() => {
    if (toast.isConnected) toast.remove();
  }, 6000);
}

/* ---------------- Mobile Hamburger Toggle ---------------- */
function initMobileNav() {
  const toggle = document.getElementById("nav-toggle");
  const nav = document.getElementById("primary-nav");
  if (!toggle || !nav) return;

  toggle.addEventListener("click", () => {
    const expanded = toggle.getAttribute("aria-expanded") === "true";
    toggle.setAttribute("aria-expanded", String(!expanded));
    nav.classList.toggle("is-open", !expanded);
  });
}

/* ---------------- Live Case Counter Strip on Home ---------------- */
function initLiveCounters() {
  const openEl = document.getElementById("counter-open");
  const leadsEl = document.getElementById("counter-leads");
  const recoveredEl = document.getElementById("counter-recovered");
  if (!openEl || !leadsEl || !recoveredEl) return;

  Promise.all([
    fetch("/api/v1/items?limit=100").then((r) => (r.ok ? r.json() : [])),
    fetch("/api/v1/matches?limit=100").then((r) => (r.ok ? r.json() : [])),
  ])
    .then(([items, matches]) => {
      if (!Array.isArray(items) || !Array.isArray(matches)) return;
      const openCases = items.filter((i) => i.workflow_state !== "RECOVERED").length;
      const recovered = matches.filter((m) => m.status === "RECOVERED").length;
      openEl.textContent = String(openCases);
      leadsEl.textContent = String(matches.length);
      recoveredEl.textContent = String(recovered);
    })
    .catch(() => {
      // Keep server-rendered fallback counts silently
    });
}

/* ---------------- Animated SVG Circular Match Gauges ---------------- */
function initGauges() {
  const arcs = document.querySelectorAll("[data-gauge-pct]");
  const circumference = 2 * Math.PI * 38; // r=38
  arcs.forEach((arc) => {
    const pct = Math.max(0, Math.min(100, Number(arc.getAttribute("data-gauge-pct") || 0)));
    arc.style.strokeDasharray = `${circumference} ${circumference}`;
    arc.style.strokeDashoffset = String(circumference);
    window.requestAnimationFrame(() => {
      const offset = circumference - (pct / 100) * circumference;
      arc.style.strokeDashoffset = String(offset);
    });
  });
}

/* ---------------- 3-Step Report Wizard + Drag & Drop ---------------- */
function initReportWizard() {
  const form = document.getElementById("report-wizard-form");
  if (!form) return;

  const panels = Array.from(form.querySelectorAll("[data-wizard-step]"));
  const pills = Array.from(document.querySelectorAll("[data-step-pill]"));
  const liveStatus = document.getElementById("form-live-status");
  const nextButtons = form.querySelectorAll("[data-wizard-next]");
  const prevButtons = form.querySelectorAll("[data-wizard-prev]");
  const skeleton = document.getElementById("report-skeleton");

  let currentStep = 1;

  function showStep(step) {
    currentStep = step;
    panels.forEach((panel) => {
      const s = Number(panel.getAttribute("data-wizard-step"));
      panel.hidden = s !== step;
    });
    pills.forEach((pill) => {
      const s = Number(pill.getAttribute("data-step-pill"));
      pill.classList.toggle("is-active", s === step);
      pill.classList.toggle("is-done", s < step);
    });
    if (liveStatus) {
      liveStatus.textContent = `Step ${step} of ${panels.length}`;
    }
  }

  function validatePanel(panel) {
    const inputs = Array.from(panel.querySelectorAll("input, select, textarea"));
    let firstInvalid = null;
    inputs.forEach((el) => {
      const errId = `${el.id}-error`;
      let errNode = document.getElementById(errId);
      if (!el.checkValidity()) {
        if (!firstInvalid) firstInvalid = el;
        if (!errNode) {
          errNode = document.createElement("p");
          errNode.id = errId;
          errNode.className = "field-error-msg";
          el.insertAdjacentElement("afterend", errNode);
        }
        errNode.textContent = el.validationMessage;
        el.setAttribute("aria-invalid", "true");
      } else {
        if (errNode) errNode.remove();
        el.removeAttribute("aria-invalid");
      }
    });
    if (firstInvalid) {
      firstInvalid.focus();
      if (liveStatus) {
        liveStatus.textContent = `Please check required fields: ${firstInvalid.validationMessage}`;
      }
      return false;
    }
    return true;
  }

  nextButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const panel = panels.find((p) => Number(p.getAttribute("data-wizard-step")) === currentStep);
      if (panel && !validatePanel(panel)) return;
      showStep(Math.min(panels.length, currentStep + 1));
    });
  });

  prevButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      showStep(Math.max(1, currentStep - 1));
    });
  });

  form.addEventListener("submit", () => {
    if (skeleton) skeleton.classList.add("is-visible");
    if (liveStatus) {
      liveStatus.textContent = "IntakeAgent & MatcherAgent are filing your case and scanning candidates...";
    }
  });

  // If server-side errors exist on reload, show all steps so every errored field is visible
  if (document.querySelector(".noir-alert-crimson")) {
    panels.forEach((panel) => {
      panel.hidden = false;
    });
  } else {
    showStep(1);
  }

  // Drag-and-drop & preview
  const imageInput = document.getElementById("image");
  const previewImg = document.getElementById("image-preview");
  const dropzone = document.getElementById("image-dropzone");

  function handleFile(file) {
    if (!file || !previewImg) return;
    if (file.size > 5 * 1024 * 1024) {
      showToast("Image exceeds the 5 MB limit.");
      if (imageInput) imageInput.value = "";
      previewImg.classList.remove("visible");
      return;
    }
    const reader = new FileReader();
    reader.onload = (ev) => {
      if (ev.target && typeof ev.target.result === "string") {
        previewImg.src = ev.target.result;
        previewImg.classList.add("visible");
        showToast("Evidence photo ready for EXIF stripping.");
      }
    };
    reader.readAsDataURL(file);
  }

  if (imageInput) {
    imageInput.addEventListener("change", () => {
      const file = imageInput.files && imageInput.files[0];
      handleFile(file);
    });
  }

  if (dropzone && imageInput) {
    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("is-dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0) {
        imageInput.files = files;
        handleFile(files[0]);
      }
    });
  }

  // Location presets & GPS
  const presetButtons = document.querySelectorAll("[data-preset-lat]");
  const latInput = document.getElementById("lat");
  const lngInput = document.getElementById("lng");
  const labelInput = document.getElementById("location_label");

  presetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (latInput && lngInput && labelInput) {
        latInput.value = btn.getAttribute("data-preset-lat") || "";
        lngInput.value = btn.getAttribute("data-preset-lng") || "";
        labelInput.value = btn.getAttribute("data-preset-label") || "";
        showToast(`Location set to ${labelInput.value}.`);
      }
    });
  });

  const geoBtn = document.getElementById("use-my-location");
  if (geoBtn && navigator.geolocation && latInput && lngInput) {
    geoBtn.addEventListener("click", () => {
      if (liveStatus) liveStatus.textContent = "Requesting browser location...";
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          latInput.value = pos.coords.latitude.toFixed(4);
          lngInput.value = pos.coords.longitude.toFixed(4);
          showToast("Coordinates captured from browser location.");
        },
        () => {
          showToast("Location access unavailable; enter coordinates manually.");
        }
      );
    });
  }
}

/* ---------------- One-Question-At-A-Time Interrogation ---------------- */
function initInterrogationWizard() {
  const form = document.getElementById("interrogation-form");
  if (!form) return;

  const cards = Array.from(form.querySelectorAll("[data-question-step]"));
  const progressBar = document.getElementById("interrogation-progress");
  const stepLabel = document.getElementById("interrogation-step-label");
  const nextBtns = form.querySelectorAll("[data-q-next]");
  const prevBtns = form.querySelectorAll("[data-q-prev]");

  if (cards.length === 0) return;
  let current = 0;

  function render() {
    cards.forEach((c, idx) => {
      c.hidden = idx !== current;
    });
    if (progressBar) {
      progressBar.value = current + 1;
      progressBar.max = cards.length;
    }
    if (stepLabel) {
      stepLabel.textContent = `Prompt ${current + 1} of ${cards.length}`;
    }
  }

  nextBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const activeCard = cards[current];
      const field = activeCard.querySelector("input, textarea");
      if (field && !field.checkValidity()) {
        field.reportValidity();
        field.focus();
        return;
      }
      current = Math.min(cards.length - 1, current + 1);
      render();
      const nextField = cards[current].querySelector("input, textarea");
      if (nextField) nextField.focus();
    });
  });

  prevBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      current = Math.max(0, current - 1);
      render();
    });
  });

  render();
}

/* ---------------- Animated Live Demo Pipeline Runner ---------------- */
function initDemoRunner() {
  const btn = document.getElementById("run-live-demo-btn");
  const statusLine = document.getElementById("demo-live-status");
  const skeleton = document.getElementById("demo-skeleton");
  if (!btn || !statusLine) return;

  btn.addEventListener("click", async () => {
    btn.disabled = true;
    if (skeleton) skeleton.classList.add("is-visible");

    const steps = [
      "IntakeAgent is extracting visual & text attributes...",
      "MatcherAgent is comparing opposite-type candidates by embedding, time, and Haversine distance...",
      "VerifierAgent is preparing non-leaking ownership questions...",
      "NotifierAgent is dispatching masked alerts and awaiting response...",
    ];
    let idx = 0;
    statusLine.textContent = steps[0];
    const ticker = window.setInterval(() => {
      idx = Math.min(steps.length - 1, idx + 1);
      statusLine.textContent = steps[idx];
    }, 900);

    try {
      const res = await fetch("/api/v1/demo/seed?reset=true", { method: "POST" });
      window.clearInterval(ticker);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      statusLine.textContent = data.message || "Demo pipeline complete!";
      showToast(data.message || "Live demo complete.");
      window.setTimeout(() => window.location.reload(), 500);
    } catch {
      window.clearInterval(ticker);
      statusLine.textContent = "Could not run live demo via API; try the standard reload button.";
      btn.disabled = false;
      if (skeleton) skeleton.classList.remove("is-visible");
    }
  });
}
