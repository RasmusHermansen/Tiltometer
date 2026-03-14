// Tiltometer Audio Stream Visualization — canvas waveform + per-speaker level meters
(function() {
    'use strict';

    var BUFFER_SIZE = 300; // ~30s at 10Hz
    var buffer = [];
    var canvas = null;
    var ctx = null;
    var animFrameId = null;
    var speakerMeters = {};
    var decayTimers = {};

    function initCanvas() {
        canvas = document.getElementById('audio-canvas');
        if (!canvas) return;
        ctx = canvas.getContext('2d');
        resizeCanvas();

        var ro = new ResizeObserver(function() { resizeCanvas(); });
        ro.observe(canvas.parentElement);

        renderLoop();
    }

    function resizeCanvas() {
        if (!canvas) return;
        var rect = canvas.parentElement.getBoundingClientRect();
        canvas.width = rect.width * (window.devicePixelRatio || 1);
        canvas.height = rect.height * (window.devicePixelRatio || 1);
    }

    function renderLoop() {
        drawWaveform();
        animFrameId = requestAnimationFrame(renderLoop);
    }

    function drawWaveform() {
        if (!ctx || !canvas) return;
        var w = canvas.width;
        var h = canvas.height;
        var dpr = window.devicePixelRatio || 1;

        ctx.clearRect(0, 0, w, h);

        if (buffer.length === 0) {
            // Draw subtle baseline
            ctx.strokeStyle = 'rgba(88, 166, 255, 0.1)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(0, h / 2);
            ctx.lineTo(w, h / 2);
            ctx.stroke();
            return;
        }

        var barWidth = Math.max(1, (w / BUFFER_SIZE));
        var gap = Math.max(0.5, barWidth * 0.15);

        for (var i = 0; i < buffer.length; i++) {
            var sample = buffer[i];
            var x = w - (buffer.length - i) * barWidth;
            if (x + barWidth < 0) continue;

            var level = Math.min(sample.rms * 5, 1); // amplify for visibility
            var barH = Math.max(1 * dpr, level * (h * 0.9));
            var y = (h - barH) / 2;

            if (sample.is_speech) {
                ctx.fillStyle = 'rgba(88, 166, 255, 0.85)';
                // Glow
                ctx.shadowColor = 'rgba(88, 166, 255, 0.4)';
                ctx.shadowBlur = 4 * dpr;
            } else {
                ctx.fillStyle = 'rgba(85, 102, 119, 0.35)';
                ctx.shadowColor = 'transparent';
                ctx.shadowBlur = 0;
            }

            ctx.fillRect(x, y, barWidth - gap, barH);
        }
        ctx.shadowBlur = 0;
    }

    function updateSpeakerMeter(data) {
        var container = document.getElementById('speaker-levels');
        if (!container) return;

        var id = data.speaker_id;
        var el = speakerMeters[id];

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
        var pct = Math.min(data.rms_level * 400, 100); // amplify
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

        // Update per-speaker meter
        updateSpeakerMeter(data);
    };

    document.addEventListener('DOMContentLoaded', initCanvas);
})();
