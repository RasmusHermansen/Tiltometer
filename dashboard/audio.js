// Tiltometer Audio Stream Visualization — canvas waveform + flowing transcript overlay
(function() {
    'use strict';

    var BUFFER_SIZE = 300; // ~30s at 10Hz
    var NUM_LANES = 2;
    var LANE_GAP_PX = 20; // min horizontal gap between entries in same lane
    var MAX_TEXT_CHARS = 50;
    var FADE_IN_MS = 300;
    var buffer = [];
    var totalSampleCount = 0;
    var canvas = null;
    var ctx = null;
    var tCanvas = null;
    var tCtx = null;
    var animFrameId = null;
    var speakerMeters = {};
    var decayTimers = {};
    var lastSampleTime = 0;
    var sampleInterval = 100;
    var barWidthCSS = 0;          // CSS px per bar, cached for CSS transform
    var fadeAnimating = false;     // tracks whether fade-in rAF loop is running

    // Shared state for cross-IIFE communication
    window.audioStreamState = { totalSamples: 0, bufferSize: BUFFER_SIZE };
    window.transcriptStream = { entries: [] };

    function initCanvas() {
        canvas = document.getElementById('audio-canvas');
        if (!canvas) return;
        ctx = canvas.getContext('2d');

        tCanvas = document.getElementById('transcript-canvas');
        if (tCanvas) tCtx = tCanvas.getContext('2d');

        resizeCanvases();

        var ro = new ResizeObserver(function() { resizeCanvases(); });
        ro.observe(canvas.parentElement);

        scheduleRedraw();
    }

    function resizeCanvases() {
        if (!canvas) return;
        var rect = canvas.parentElement.getBoundingClientRect();
        var dpr = window.devicePixelRatio || 1;
        var w = rect.width * dpr;
        var h = rect.height * dpr;

        canvas.width = w;
        canvas.height = h;

        if (tCanvas) {
            tCanvas.width = w;
            tCanvas.height = h;
        }

        // Cache CSS bar width for transform
        barWidthCSS = rect.width / BUFFER_SIZE;

        // Reset transforms on resize
        canvas.style.transition = 'none';
        canvas.style.transform = 'translateX(0)';
        if (tCanvas) {
            tCanvas.style.transition = 'none';
            tCanvas.style.transform = 'translateX(0)';
        }

        // Invalidate cached text widths on resize
        var entries = window.transcriptStream.entries;
        for (var i = 0; i < entries.length; i++) {
            entries[i].cachedWidth = null;
            entries[i].speakerLabelWidth = null;
        }
    }

    function scheduleRedraw() {
        drawWaveform();
        drawTranscripts();
    }

    function fadeLoop() {
        // Check if any entries are still fading in
        var now = performance.now();
        var entries = window.transcriptStream.entries;
        var stillFading = false;
        for (var i = 0; i < entries.length; i++) {
            if ((now - entries[i].createdAt) < FADE_IN_MS) {
                stillFading = true;
                break;
            }
        }
        if (stillFading) {
            drawTranscripts();
            animFrameId = requestAnimationFrame(fadeLoop);
        } else {
            fadeAnimating = false;
            animFrameId = null;
        }
    }

    function ensureFadeLoop() {
        if (!fadeAnimating) {
            fadeAnimating = true;
            animFrameId = requestAnimationFrame(fadeLoop);
        }
    }

    function drawWaveform() {
        if (!ctx || !canvas) return;
        var w = canvas.width;
        var h = canvas.height;
        var dpr = window.devicePixelRatio || 1;

        ctx.clearRect(0, 0, w, h);

        // Waveform occupies the lower 75% of the canvas
        var waveTop = h * 0.25;
        var waveH = h * 0.75;

        if (buffer.length === 0) {
            // Draw subtle baseline in waveform area
            ctx.strokeStyle = themeColor('waveform-baseline');
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(0, waveTop + waveH / 2);
            ctx.lineTo(w, waveTop + waveH / 2);
            ctx.stroke();
            return;
        }

        var barWidth = Math.max(1, (w / BUFFER_SIZE));
        var gap = Math.max(0.5, barWidth * 0.15);

        for (var i = 0; i < buffer.length; i++) {
            var sample = buffer[i];
            var x = w - (buffer.length - i) * barWidth;
            if (x + barWidth < 0) continue;

            var level = Math.min(sample.rms * 5, 1);
            var barH = Math.max(1 * dpr, level * (waveH * 0.9));
            var y = waveTop + (waveH - barH) / 2;

            if (sample.is_speech) {
                ctx.fillStyle = themeColor('waveform-speech');
                ctx.shadowColor = themeColor('waveform-speech-glow');
                ctx.shadowBlur = 4 * dpr;
            } else {
                ctx.fillStyle = themeColor('waveform-silence');
                ctx.shadowColor = 'transparent';
                ctx.shadowBlur = 0;
            }

            ctx.fillRect(x, y, barWidth - gap, barH);
        }
        ctx.shadowBlur = 0;
    }

    function drawTranscripts() {
        if (!tCtx || !tCanvas) return;
        var w = tCanvas.width;
        var h = tCanvas.height;
        var dpr = window.devicePixelRatio || 1;
        var entries = window.transcriptStream.entries;

        tCtx.clearRect(0, 0, w, h);
        if (entries.length === 0) return;

        var barWidth = Math.max(1, (w / BUFFER_SIZE));
        var fontSize = Math.round(11 * dpr);
        var boldFont = '600 ' + fontSize + 'px -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif';
        var normalFont = fontSize + 'px -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif';

        // Lanes occupy top ~30% of canvas
        var laneRegionH = h * 0.30;
        var laneHeight = laneRegionH / NUM_LANES;
        var laneGap = LANE_GAP_PX * dpr;
        var spacerAfterSpeaker = 5 * dpr;

        var now = performance.now();
        var reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        // Cache text measurements on first encounter
        for (var m = 0; m < entries.length; m++) {
            var e = entries[m];
            if (e.cachedWidth === null || e.cachedWidth === undefined) {
                tCtx.font = boldFont;
                e.speakerLabelWidth = tCtx.measureText(e.speakerLabel).width;
                tCtx.font = normalFont;
                e.cachedWidth = e.speakerLabelWidth + spacerAfterSpeaker + tCtx.measureText(e.text).width;
            }
        }

        // Reset lane right-edge trackers
        var rightEdges = [];
        for (var l = 0; l < NUM_LANES; l++) rightEdges[l] = -Infinity;

        // Draw entries oldest-first (leftmost) so lanes fill naturally
        for (var i = 0; i < entries.length; i++) {
            var entry = entries[i];
            var age = totalSampleCount - entry.sampleIndex;
            var x = w - age * barWidth;

            // Off-screen left — skip
            if (x + entry.cachedWidth < 0) continue;

            // Lane assignment — greedy topmost available
            var lane = -1;
            for (var li = 0; li < NUM_LANES; li++) {
                if (x > rightEdges[li] + laneGap) {
                    lane = li;
                    break;
                }
            }
            if (lane === -1) lane = NUM_LANES - 1; // overflow to last lane

            var yCenter = lane * laneHeight + laneHeight / 2;
            rightEdges[lane] = x + entry.cachedWidth;

            // Fade-in
            var fadeIn = reducedMotion ? 1 : Math.min(1, (now - entry.createdAt) / FADE_IN_MS);
            tCtx.globalAlpha = fadeIn * 0.92;

            // Text shadow for readability over waveform bars
            tCtx.shadowColor = themeColor('transcript-shadow');
            tCtx.shadowBlur = 3 * dpr;

            // Speaker label (bold, colored)
            tCtx.font = boldFont;
            tCtx.fillStyle = entry.color;
            tCtx.textBaseline = 'middle';
            tCtx.fillText(entry.speakerLabel, x, yCenter);

            // Transcript text (normal, light)
            tCtx.font = normalFont;
            tCtx.fillStyle = themeColor('transcript-text');
            tCtx.fillText(entry.text, x + entry.speakerLabelWidth + spacerAfterSpeaker, yCenter);

            tCtx.shadowBlur = 0;
            tCtx.globalAlpha = 1.0;
        }

        // Prune entries that have scrolled off-screen
        while (entries.length > 0) {
            var oldest = entries[0];
            var oldestAge = totalSampleCount - oldest.sampleIndex;
            var oldestX = w - oldestAge * barWidth;
            if (oldestX + (oldest.cachedWidth || 0) < 0) {
                entries.shift();
            } else {
                break;
            }
        }
    }

    function updateSpeakerMeter(data) {
        var container = document.getElementById('speaker-levels');
        if (!container) return;

        var id = data.speaker_id;
        var el = speakerMeters[id];

        // Guard: skip if element is detached from DOM
        if (el && !el.isConnected) {
            delete speakerMeters[id];
            if (decayTimers[id]) { clearTimeout(decayTimers[id]); delete decayTimers[id]; }
            el = null;
        }

        if (!el) {
            el = document.createElement('div');
            el.className = 'speaker-level';
            el.setAttribute('data-speaker-id', id);

            var label = document.createElement('span');
            label.className = 'speaker-label';
            label.textContent = id;

            var track = document.createElement('div');
            track.className = 'meter-track';

            var fill = document.createElement('div');
            fill.className = 'meter-fill';

            track.appendChild(fill);
            el.appendChild(label);
            el.appendChild(track);
            container.appendChild(el);
            speakerMeters[id] = el;
        }

        var fill = el.querySelector('.meter-fill');
        var pct = Math.min(data.rms_level * 400, 100);
        fill.style.width = pct + '%';

        if (data.is_speech) {
            el.classList.add('speaking');
            el.classList.remove('silent');
        } else {
            el.classList.remove('speaking');
            el.classList.add('silent');
        }

        // Decay timer — drop to 0 if no data for 500ms
        if (decayTimers[id]) clearTimeout(decayTimers[id]);
        decayTimers[id] = setTimeout(function() {
            fill.style.width = '0%';
            el.classList.remove('speaking');
            el.classList.add('silent');
        }, 500);
    }

    window.handleAudioActivity = function(data) {
        // Push to circular buffer for waveform
        buffer.push({ rms: data.rms_level, is_speech: data.is_speech });
        if (buffer.length > BUFFER_SIZE) buffer.shift();

        // Smooth scrolling: track sample arrival timing
        var now = performance.now();
        if (lastSampleTime > 0) {
            sampleInterval = 0.8 * sampleInterval + 0.2 * (now - lastSampleTime);
        }
        lastSampleTime = now;

        // Monotonic counter for transcript sync
        totalSampleCount++;
        window.audioStreamState.totalSamples = totalSampleCount;

        // Redraw at fixed grid positions, then let CSS animate the slide
        scheduleRedraw();
        ensureFadeLoop();

        // CSS transition: reset instantly, then animate
        canvas.style.transition = 'none';
        if (tCanvas) tCanvas.style.transition = 'none';
        canvas.style.transform = 'translateX(0)';
        if (tCanvas) tCanvas.style.transform = 'translateX(0)';
        void canvas.offsetWidth;  // single reflow flushes both resets
        var dur = Math.round(sampleInterval) + 'ms';
        canvas.style.transition = 'transform ' + dur + ' linear';
        if (tCanvas) tCanvas.style.transition = 'transform ' + dur + ' linear';
        canvas.style.transform = 'translateX(' + (-barWidthCSS) + 'px)';
        if (tCanvas) tCanvas.style.transform = 'translateX(' + (-barWidthCSS) + 'px)';

        // Update per-speaker meter
        updateSpeakerMeter(data);
    };

    window.resetAudioStream = function() {
        buffer.length = 0;
        totalSampleCount = 0;
        window.audioStreamState.totalSamples = 0;
        window.transcriptStream.entries.length = 0;

        // Reset CSS transforms
        if (canvas) {
            canvas.style.transition = 'none';
            canvas.style.transform = 'translateX(0)';
        }
        if (tCanvas) {
            tCanvas.style.transition = 'none';
            tCanvas.style.transform = 'translateX(0)';
        }

        // Cancel fade loop
        if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
        fadeAnimating = false;

        // Clear speaker meters
        var container = document.getElementById('speaker-levels');
        if (container) container.innerHTML = '';
        speakerMeters = {};
        for (var id in decayTimers) {
            clearTimeout(decayTimers[id]);
        }
        decayTimers = {};
    };

    document.addEventListener('DOMContentLoaded', initCanvas);
})();
