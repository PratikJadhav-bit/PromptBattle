/* FindIt Detective — Progressive enhancement for image preview & accessible location picker */
document.addEventListener("DOMContentLoaded", () => {
  const imageInput = document.getElementById("image");
  const previewImg = document.getElementById("image-preview");
  const statusRegion = document.getElementById("form-live-status");

  if (imageInput && previewImg) {
    imageInput.addEventListener("change", () => {
      const file = imageInput.files && imageInput.files[0];
      if (!file) {
        previewImg.classList.remove("visible");
        previewImg.removeAttribute("src");
        return;
      }
      if (file.size > 5 * 1024 * 1024) {
        if (statusRegion) {
          statusRegion.textContent = "Selected image exceeds the 5 MB maximum size limit.";
        }
        imageInput.value = "";
        previewImg.classList.remove("visible");
        return;
      }
      const reader = new FileReader();
      reader.onload = (event) => {
        if (event.target && typeof event.target.result === "string") {
          previewImg.src = event.target.result;
          previewImg.classList.add("visible");
          if (statusRegion) {
            statusRegion.textContent = "Image preview loaded.";
          }
        }
      };
      reader.readAsDataURL(file);
    });
  }

  // Accessible location presets (keyboard-friendly alternative to dragging a map pin)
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
        if (statusRegion) {
          statusRegion.textContent = `Location set to ${labelInput.value}.`;
        }
      }
    });
  });

  // Optional browser geolocation helper
  const geoBtn = document.getElementById("use-my-location");
  if (geoBtn && navigator.geolocation && latInput && lngInput) {
    geoBtn.addEventListener("click", () => {
      if (statusRegion) {
        statusRegion.textContent = "Requesting browser coordinates...";
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          latInput.value = pos.coords.latitude.toFixed(4);
          lngInput.value = pos.coords.longitude.toFixed(4);
          if (statusRegion) {
            statusRegion.textContent = "Coordinates filled from browser location.";
          }
        },
        () => {
          if (statusRegion) {
            statusRegion.textContent = "Location access unavailable; please enter coordinates manually.";
          }
        }
      );
    });
  }
});
