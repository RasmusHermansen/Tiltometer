// Tiltometer Dashboard — Pipeline Control (Modal)
(function() {
    'use strict';

    var pipelineState = 'idle';
    var devices = [];
    var models = {};
    var modalOpen = false;
    var previousFocus = null;

    function init() {
        fetchState();
        fetchConfig();
        fetchDevices();
        fetchModels();

        // Escape key closes modal
        document.addEventListener('keydown', function(e) {
            if (e.key === 'Escape' && modalOpen) {
                closePipelineModal();
            }
        });
    }

    // === Modal open/close ===

    function getModalFocusableElements() {
        var modal = document.getElementById('pipeline-modal');
        if (!modal) return [];
        return Array.prototype.slice.call(
            modal.querySelectorAll('button, [href], input:not([type="hidden"]), select, textarea, [tabindex]:not([tabindex="-1"])')
        ).filter(function(el) { return !el.disabled && el.offsetParent !== null; });
    }

    function trapFocus(e) {
        if (e.key !== 'Tab') return;
        var focusable = getModalFocusableElements();
        if (focusable.length === 0) return;
        var first = focusable[0];
        var last = focusable[focusable.length - 1];
        if (e.shiftKey) {
            if (document.activeElement === first) {
                e.preventDefault();
                last.focus();
            }
        } else {
            if (document.activeElement === last) {
                e.preventDefault();
                first.focus();
            }
        }
    }

    function openPipelineModal() {
        previousFocus = document.activeElement;
        var backdrop = document.getElementById('pipeline-modal-backdrop');
        var modal = document.getElementById('pipeline-modal');
        if (backdrop) backdrop.classList.add('open');
        if (modal) modal.classList.add('open');
        modalOpen = true;
        document.addEventListener('keydown', trapFocus);
        // Focus first focusable element
        var focusable = getModalFocusableElements();
        if (focusable.length > 0) focusable[0].focus();
    }

    function closePipelineModal() {
        var backdrop = document.getElementById('pipeline-modal-backdrop');
        var modal = document.getElementById('pipeline-modal');
        if (backdrop) backdrop.classList.remove('open');
        if (modal) modal.classList.remove('open');
        modalOpen = false;
        document.removeEventListener('keydown', trapFocus);
        sessionStorage.setItem('tilt_modal_dismissed', '1');
        if (previousFocus && previousFocus.focus) previousFocus.focus();
    }

    function togglePipelineModal() {
        if (modalOpen) {
            closePipelineModal();
        } else {
            openPipelineModal();
        }
    }

    // === Header status helpers ===

    function setHeaderDot(state) {
        var dot = document.getElementById('pipeline-dot');
        if (!dot) return;
        dot.className = 'pipeline-dot';
        if (state === 'running') {
            dot.classList.add('running');
        } else if (state === 'error') {
            dot.classList.add('error');
        }
    }

    function setHeaderStatus(text) {
        var el = document.getElementById('pipeline-header-status');
        if (el) el.textContent = text || '';
    }

    function buildHeaderSummary() {
        var src = document.getElementById('ctl-audio-source');
        var model = document.getElementById('ctl-whisper-model');
        var device = document.getElementById('ctl-whisper-device');
        var parts = [];
        if (src) parts.push(src.value);
        if (model) parts.push(model.value);
        if (device) parts.push(device.value);
        var serCb = document.getElementById('ctl-ser-enabled');
        if (serCb && serCb.checked) parts.push('SER');
        return parts.join(' \u00b7 ');
    }

    // === Data fetching ===

    function fetchState() {
        fetch('/api/pipeline/state')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                updatePipelineUI(data);
                // Auto-open modal on first idle visit (once per browser session)
                if (data.state === 'idle' && !sessionStorage.getItem('tilt_modal_dismissed')) {
                    openPipelineModal();
                }
            })
            .catch(function(err) { tiltLog.warn('control', 'Failed to fetch pipeline state: ' + err); });
    }

    function fetchConfig() {
        fetch('/api/pipeline/config')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                applyConfigToForm(data);
            })
            .catch(function(err) { tiltLog.warn('control', 'Failed to fetch pipeline config: ' + err); });
    }

    function fetchDevices() {
        fetch('/api/devices')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                devices = data;
                populateDeviceSelect(data);
            })
            .catch(function(err) { tiltLog.warn('control', 'Failed to fetch devices: ' + err); });
    }

    function fetchModels() {
        fetch('/api/models')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                models = data;
                populateModelSelects(data);
            })
            .catch(function(err) { tiltLog.warn('control', 'Failed to fetch models: ' + err); });
    }

    function populateDeviceSelect(devs) {
        var sel = document.getElementById('ctl-mic-device');
        if (!sel) return;
        sel.innerHTML = '';
        for (var i = 0; i < devs.length; i++) {
            var opt = document.createElement('option');
            opt.value = devs[i].index;
            opt.textContent = devs[i].name + (devs[i].is_default ? ' (default)' : '');
            sel.appendChild(opt);
        }
    }

    function populateModelSelects(m) {
        populateSelect('ctl-whisper-model', m.whisper_models || []);
        populateSelect('ctl-whisper-device', m.whisper_devices || []);
        populateSelect('ctl-whisper-compute', m.whisper_compute_types || []);
        populateSelect('ctl-sentiment-model', m.sentiment_models || []);
        populateSelect('ctl-ser-model', m.ser_models || []);

        var srcSel = document.getElementById('ctl-audio-source');
        if (srcSel && m.audio_sources) {
            srcSel.innerHTML = '';
            for (var i = 0; i < m.audio_sources.length; i++) {
                var opt = document.createElement('option');
                opt.value = m.audio_sources[i];
                opt.textContent = m.audio_sources[i];
                srcSel.appendChild(opt);
            }
        }
    }

    function populateSelect(id, options) {
        var sel = document.getElementById(id);
        if (!sel) return;
        sel.innerHTML = '';
        for (var i = 0; i < options.length; i++) {
            var opt = document.createElement('option');
            opt.value = options[i];
            opt.textContent = options[i];
            sel.appendChild(opt);
        }
    }

    function applyConfigToForm(cfg) {
        setSelectValue('ctl-audio-source', cfg.audio_source);
        setSelectValue('ctl-mic-device', cfg.microphone_device);
        setSelectValue('ctl-whisper-model', cfg.whisper_model_size);
        setSelectValue('ctl-whisper-device', cfg.whisper_device);
        setSelectValue('ctl-whisper-compute', cfg.whisper_compute_type);
        setInputValue('ctl-whisper-language', cfg.whisper_language || '');
        setInputValue('ctl-whisper-beam-size', cfg.whisper_beam_size);
        setInputValue('ctl-whisper-initial-prompt', cfg.whisper_initial_prompt || '');
        setCheckboxValue('ctl-whisper-condition', cfg.whisper_condition_on_previous_text);
        setCheckboxValue('ctl-whisper-word-ts', cfg.whisper_word_timestamps);
        setInputValue('ctl-whisper-rep-penalty', cfg.whisper_repetition_penalty);
        setSelectValue('ctl-sentiment-model', cfg.sentiment_model_name);
        setCheckboxValue('ctl-ser-enabled', cfg.ser_enabled);
        setSelectValue('ctl-ser-model', cfg.ser_model_name);
        setSelectValue('ctl-ser-device', cfg.ser_device);
        setInputValue('ctl-ser-alpha', cfg.ser_fusion_alpha);
        updateAlphaLabel();
        toggleSERRows();
        toggleMicDeviceRow();
    }

    function setSelectValue(id, val) {
        var sel = document.getElementById(id);
        if (sel && val != null) sel.value = val;
    }

    function setInputValue(id, val) {
        var el = document.getElementById(id);
        if (el && val != null) el.value = val;
    }

    function setCheckboxValue(id, val) {
        var el = document.getElementById(id);
        if (el) el.checked = !!val;
    }

    function toggleMicDeviceRow() {
        var srcSel = document.getElementById('ctl-audio-source');
        var micRow = document.getElementById('ctl-mic-row');
        var micLabel = document.getElementById('ctl-mic-row-label');
        var show = srcSel && srcSel.value === 'microphone';
        if (micRow) micRow.classList.toggle('hidden', !show);
        if (micLabel) micLabel.classList.toggle('hidden', !show);
    }

    function safeInt(value, fallback) {
        var n = parseInt(value, 10);
        return isNaN(n) ? fallback : n;
    }

    function safeFloat(value, fallback) {
        var n = parseFloat(value);
        return isNaN(n) ? fallback : n;
    }

    function getFormConfig() {
        var cfg = {};
        var src = document.getElementById('ctl-audio-source');
        if (src) cfg.audio_source = src.value;
        if (cfg.audio_source === 'microphone') {
            var dev = document.getElementById('ctl-mic-device');
            if (dev && dev.value) cfg.microphone_device = safeInt(dev.value, 0);
        }
        var wm = document.getElementById('ctl-whisper-model');
        if (wm) cfg.whisper_model_size = wm.value;
        var wd = document.getElementById('ctl-whisper-device');
        if (wd) cfg.whisper_device = wd.value;
        var wc = document.getElementById('ctl-whisper-compute');
        if (wc) cfg.whisper_compute_type = wc.value;
        var wl = document.getElementById('ctl-whisper-language');
        if (wl) cfg.whisper_language = wl.value.trim() || null;
        var wb = document.getElementById('ctl-whisper-beam-size');
        if (wb && wb.value) cfg.whisper_beam_size = safeInt(wb.value, 5);
        var wp = document.getElementById('ctl-whisper-initial-prompt');
        if (wp) cfg.whisper_initial_prompt = wp.value.trim() || null;
        var wcond = document.getElementById('ctl-whisper-condition');
        if (wcond) cfg.whisper_condition_on_previous_text = wcond.checked;
        var wwt = document.getElementById('ctl-whisper-word-ts');
        if (wwt) cfg.whisper_word_timestamps = wwt.checked;
        var wrp = document.getElementById('ctl-whisper-rep-penalty');
        if (wrp && wrp.value) cfg.whisper_repetition_penalty = safeFloat(wrp.value, 1.0);
        var sm = document.getElementById('ctl-sentiment-model');
        if (sm) cfg.sentiment_model_name = sm.value;
        var serCb = document.getElementById('ctl-ser-enabled');
        if (serCb) cfg.ser_enabled = serCb.checked;
        if (cfg.ser_enabled) {
            var serM = document.getElementById('ctl-ser-model');
            if (serM) cfg.ser_model_name = serM.value;
            var serD = document.getElementById('ctl-ser-device');
            if (serD) cfg.ser_device = serD.value;
            var serA = document.getElementById('ctl-ser-alpha');
            if (serA) cfg.ser_fusion_alpha = safeFloat(serA.value, 0.6);
        }
        return cfg;
    }

    // === Pipeline start/stop ===

    function startPipeline() {
        if (pipelineState === 'starting' || pipelineState === 'running') return;
        var cfg = getFormConfig();
        var startBtn = document.getElementById('ctl-start');
        var stopBtn = document.getElementById('ctl-stop');
        setStatus('Saving configuration...');
        setFormDisabled(true);
        if (startBtn) startBtn.classList.add('loading');
        if (stopBtn) stopBtn.disabled = true;

        fetch('/api/pipeline/config', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(cfg)
        })
        .then(function(res) {
            if (!res.ok) return res.text().then(function(t) {
                var detail = 'Config update failed';
                try { detail = JSON.parse(t).detail || detail; } catch (_) {}
                throw new Error(detail);
            });
            return res.json();
        })
        .then(function() {
            setStatus('Starting pipeline...');
            return fetch('/api/pipeline/start', { method: 'POST' });
        })
        .then(function(res) {
            if (!res.ok) return res.text().then(function(t) {
                var detail = 'Start failed';
                try { detail = JSON.parse(t).detail || detail; } catch (_) {}
                throw new Error(detail);
            });
            return res.json();
        })
        .then(function(data) {
            setStatus(data.detail || 'Starting...');
            // Auto-close modal — the WebSocket pipeline_state message will update the header
            closePipelineModal();
        })
        .catch(function(err) {
            setStatus('Error: ' + err.message, true);
            setFormDisabled(false);
        })
        .finally(function() {
            if (startBtn) startBtn.classList.remove('loading');
            if (stopBtn) stopBtn.disabled = false;
        });
    }

    function stopPipeline() {
        if (pipelineState === 'stopping' || pipelineState === 'idle') return;
        var startBtn = document.getElementById('ctl-start');
        var stopBtn = document.getElementById('ctl-stop');
        setStatus('Stopping pipeline...');
        if (stopBtn) stopBtn.classList.add('loading');
        if (startBtn) startBtn.disabled = true;

        fetch('/api/pipeline/stop', { method: 'POST' })
            .then(function(res) {
                if (!res.ok) return res.text().then(function(t) {
                    var detail = 'Stop failed';
                    try { detail = JSON.parse(t).detail || detail; } catch (_) {}
                    throw new Error(detail);
                });
                return res.json();
            })
            .then(function(data) {
                setStatus(data.detail || 'Stopping...');
            })
            .catch(function(err) {
                setStatus('Error: ' + err.message, true);
            })
            .finally(function() {
                if (stopBtn) stopBtn.classList.remove('loading');
                if (startBtn) startBtn.disabled = false;
            });
    }

    // === UI state management ===

    function updatePipelineUI(data) {
        pipelineState = data.state;
        var startBtn = document.getElementById('ctl-start');
        var stopBtn = document.getElementById('ctl-stop');

        if (data.state === 'running') {
            // Header indicator
            setHeaderDot('running');
            setHeaderStatus(buildHeaderSummary());
            // Modal: show stop, hide start, disable form
            if (startBtn) startBtn.classList.add('hidden');
            if (stopBtn) stopBtn.classList.remove('hidden');
            setStatus('Pipeline running');
            setFormDisabled(true);
            // Auto-close modal when pipeline starts running
            closePipelineModal();
        } else if (data.state === 'idle') {
            // Header indicator
            setHeaderDot('idle');
            setHeaderStatus('');
            // Modal: show start, hide stop, enable form
            if (startBtn) startBtn.classList.remove('hidden');
            if (stopBtn) stopBtn.classList.add('hidden');
            setStatus('Ready');
            setFormDisabled(false);
        } else if (data.state === 'starting' || data.state === 'stopping') {
            setStatus(data.detail || data.state + '...');
            setFormDisabled(true);
            if (startBtn) startBtn.classList.add('hidden');
        } else if (data.state === 'error') {
            // Header indicator
            setHeaderDot('error');
            setHeaderStatus('');
            // Modal: show start, hide stop, enable form for retry
            if (startBtn) startBtn.classList.remove('hidden');
            if (stopBtn) stopBtn.classList.add('hidden');
            setStatus('Error: ' + (data.error || 'Unknown error'), true);
            setFormDisabled(false);
        }
    }

    function setStatus(msg, isError) {
        var el = document.getElementById('ctl-status');
        if (!el) return;
        el.textContent = msg;
        el.className = 'ctl-status' + (isError ? ' error' : '');
    }

    function setFormDisabled(disabled) {
        var selects = document.querySelectorAll('#ctl-form select');
        for (var i = 0; i < selects.length; i++) {
            selects[i].disabled = disabled;
        }
        var inputs = document.querySelectorAll('#ctl-form input');
        for (var i = 0; i < inputs.length; i++) {
            inputs[i].disabled = disabled;
        }
    }

    // Handle WebSocket pipeline_state messages (called from app.js)
    window.handlePipelineState = function(data) {
        updatePipelineUI(data);
    };

    function toggleSERRows() {
        var cb = document.getElementById('ctl-ser-enabled');
        var details = document.querySelectorAll('.ctl-ser-detail');
        var show = cb && cb.checked;
        for (var i = 0; i < details.length; i++) {
            if (show) {
                details[i].classList.remove('hidden');
            } else {
                details[i].classList.add('hidden');
            }
        }
    }

    function updateAlphaLabel() {
        var slider = document.getElementById('ctl-ser-alpha');
        var label = document.getElementById('ctl-ser-alpha-value');
        if (slider && label) {
            label.textContent = parseFloat(slider.value).toFixed(2);
        }
    }

    // Expose for button onclick handlers
    window.startPipeline = startPipeline;
    window.stopPipeline = stopPipeline;
    window.toggleMicDeviceRow = toggleMicDeviceRow;
    window.toggleSERRows = toggleSERRows;
    window.updateAlphaLabel = updateAlphaLabel;
    window.togglePipelineModal = togglePipelineModal;
    window.closePipelineModal = closePipelineModal;

    // Init on DOM ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
