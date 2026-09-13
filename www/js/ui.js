/* UI state management */

function setStatus(text, color, pulsing) {
    if (pulsing === undefined) pulsing = false;
    SP.elements.statusText.textContent = text;
    SP.elements.statusEl.style.color = color;
    SP.elements.statusDot.classList.toggle("pulse", pulsing);
}

// ---- Adaptive buffer-building overlay (client tier) ----
// Shown while ClientPlayer holds playback paused to fill the escalated buffer
// after the first network stall. `onPlayNow` is invoked if the user bails early.
function formatBufferTime(sec) {
    sec = Math.max(0, Math.floor(sec || 0));
    var m = Math.floor(sec / 60);
    var s = sec % 60;
    return m + ":" + (s < 10 ? "0" : "") + s;
}

function showBufferOverlay(onPlayNow) {
    var ov = document.getElementById("bufferOverlay");
    if (!ov) return;
    var btn = document.getElementById("bufferOverlayBtn");
    if (btn) {
        btn.onclick = function() { if (typeof onPlayNow === "function") onPlayNow(); };
    }
    updateBufferOverlay(0, 0);
    ov.hidden = false;
}

function updateBufferOverlay(currentSec, targetSec) {
    var fill = document.getElementById("bufferOverlayFill");
    var text = document.getElementById("bufferOverlayText");
    var pct = targetSec > 0 ? Math.min(100, (currentSec / targetSec) * 100) : 0;
    if (fill) fill.style.width = pct.toFixed(1) + "%";
    if (text) text.textContent = formatBufferTime(currentSec) + " / " + formatBufferTime(targetSec);
}

function hideBufferOverlay() {
    var ov = document.getElementById("bufferOverlay");
    if (ov) ov.hidden = true;
}

function updateQualityDisplay() {
    var resEl = document.getElementById("adaptiveQualityRes");

    // Update current quality display
    if (resEl) {
        var qualityText;
        if (SP.state.currentResolution === "auto") {
            qualityText = SP.state.actualResolution ? "Auto (" + SP.state.actualResolution + "p)" : "Auto";
        } else if (SP.state.currentResolution === "original") {
            qualityText = "Original";
        } else {
            qualityText = SP.state.currentResolution + "p";
        }
        resEl.textContent = qualityText;
    }
}

function showSubtitleProgress(trackName) {
    SP.elements.subtitleProgress.classList.add("active");
    SP.elements.subtitleProgressFill.style.width = "0%";
    SP.elements.subtitleProgressText.textContent = 'Extracting "' + trackName + '" from video...';

    // Animate progress bar (simulated since we don't have real progress)
    var progress = 0;
    if (SP.state.subtitleProgressInterval) clearInterval(SP.state.subtitleProgressInterval);

    SP.state.subtitleProgressInterval = setInterval(function() {
        // Slow down as we approach 90% (never reach 100% until actually done)
        var remaining = 90 - progress;
        var increment = Math.max(0.5, remaining * 0.1);
        progress = Math.min(90, progress + increment);
        SP.elements.subtitleProgressFill.style.width = progress + "%";

        // Update text based on progress
        if (progress < 30) {
            SP.elements.subtitleProgressText.textContent = 'Extracting "' + trackName + '" from video...';
        } else if (progress < 60) {
            SP.elements.subtitleProgressText.textContent = 'Converting subtitle format...';
        } else {
            SP.elements.subtitleProgressText.textContent = 'Finalizing subtitles...';
        }
    }, 200);
}

function hideSubtitleProgress(success) {
    if (success === undefined) success = true;

    if (SP.state.subtitleProgressInterval) {
        clearInterval(SP.state.subtitleProgressInterval);
        SP.state.subtitleProgressInterval = null;
    }

    if (success) {
        SP.elements.subtitleProgressFill.style.width = "100%";
        SP.elements.subtitleProgressText.textContent = "Subtitles loaded!";
        setTimeout(function() {
            SP.elements.subtitleProgress.classList.remove("active");
        }, 500);
    } else {
        SP.elements.subtitleProgress.classList.remove("active");
    }
}
