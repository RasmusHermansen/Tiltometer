// Tiltometer Dashboard — Pipeline Control Panel
(function() {
    'use strict';

    var pipelineState = 'idle';
    var devices = [];
    var models = {};

    function init() {
        fetchState();
        fetchConfig();
        fetchDevices();
        fetchModels();
    }

    function fetchState() {
        fetch('/api/pipeline/state')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                updatePipelineUI(data);
            })
            .catch(function(err) { console.warn('Failed to fetch pipeline state:', err); });
    }

    function fetchConfig() {
        fetch('/api/pipeline/config')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                applyConfigToForm(data);
            })
            .catch(function(err) { console.warn('Failed to fetch pipeline config:', err); });
    }

    function fetchDevices() {
        fetch('/api/devices')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                devices = data;
                populateDeviceSelect(data);
            })
            .catch(function(err) { console.warn('Failed to fetch devices:', err); });
    }

    function fetchModels() {
        fetch('/api/models')
            .then(function(res) { return res.json(); })
            .then(function(data) {
                models = data;
                populateModelSelects(data);
            })
            .catch(function(err) { console.warn('Failed to fetch models:', err); });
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
        if (srcSel && micRow) {
            micRow.style.display = srcSel.value === 'microphone' ? '' : 'none';
        }
    }

    function getFormConfig() {
        var cfg = {};
        var src = document.getElementById('ctl-audio-source');
        if (src) cfg.audio_source = src.value;
        if (cfg.audio_source === 'microphone') {
            var dev = document.getElementById('ctl-mic-device');
            if (dev && dev.value) cfg.microphone_device = parseInt(dev.value, 10);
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
        if (wb && wb.value) cfg.whisper_beam_size = parseInt(wb.value, 10);
        var wp = document.getElementById('ctl-whisper-initial-prompt');
        if (wp) cfg.whisper_initial_prompt = wp.value.trim() || null;
        var wcond = document.getElementById('ctl-whisper-condition');
        if (wcond) cfg.whisper_condition_on_previous_text = wcond.checked;
        var wwt = document.getElementById('ctl-whisper-word-ts');
        if (wwt) cfg.whisper_word_timestamps = wwt.checked;
        var wrp = document.getElementById('ctl-whisper-rep-penalty');
        if (wrp && wrp.value) cfg.whisper_repetition_penalty = parseFloat(wrp.value);
        var sm = document.getElementById('ctl-sentiment-model');
        if (sm) cfg.sentiment_model_name = sm.value;
        return cfg;
    }

    function startPipeline() {
        var cfg = getFormConfig();
        setStatus('Saving configuration...');
        setFormDisabled(true);

        fetch('/api/pipeline/config', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(cfg)
        })
        .then(function(res) {
            if (!res.ok) return res.json().then(function(e) { throw new Error(e.detail || 'Config update failed'); });
            return res.json();
        })
        .then(function() {
            setStatus('Starting pipeline...');
            return fetch('/api/pipeline/start', { method: 'POST' });
        })
        .then(function(res) {
            if (!res.ok) return res.json().then(function(e) { throw new Error(e.detail || 'Start failed'); });
            return res.json();
        })
        .then(function(data) {
            setStatus(data.detail || 'Starting...');
        })
        .catch(function(err) {
            setStatus('Error: ' + err.message, true);
            setFormDisabled(false);
        });
    }

    function stopPipeline() {
        setStatus('Stopping pipeline...');
        fetch('/api/pipeline/stop', { method: 'POST' })
            .then(function(res) {
                if (!res.ok) return res.json().then(function(e) { throw new Error(e.detail || 'Stop failed'); });
                return res.json();
            })
            .then(function(data) {
                setStatus(data.detail || 'Stopping...');
            })
            .catch(function(err) {
                setStatus('Error: ' + err.message, true);
            });
    }

    function updatePipelineUI(data) {
        pipelineState = data.state;
        var panel = document.getElementById('control-panel');
        var form = document.getElementById('ctl-form');
        var startBtn = document.getElementById('ctl-start');
        var stopBtn = document.getElementById('ctl-stop');
        var compactBar = document.getElementById('ctl-compact');

        if (!panel) return;

        if (data.state === 'running') {
            panel.classList.add('compact');
            if (form) form.style.display = 'none';
            if (startBtn) startBtn.style.display = 'none';
            if (stopBtn) stopBtn.style.display = '';
            if (compactBar) compactBar.style.display = '';
            setStatus('Pipeline running');
            setFormDisabled(true);
        } else if (data.state === 'idle') {
            panel.classList.remove('compact');
            if (form) form.style.display = '';
            if (startBtn) startBtn.style.display = '';
            if (stopBtn) stopBtn.style.display = 'none';
            if (compactBar) compactBar.style.display = 'none';
            setStatus('Ready');
            setFormDisabled(false);
        } else if (data.state === 'starting' || data.state === 'stopping') {
            setStatus(data.detail || data.state + '...');
            setFormDisabled(true);
            if (startBtn) startBtn.style.display = 'none';
        } else if (data.state === 'error') {
            panel.classList.remove('compact');
            if (form) form.style.display = '';
            if (startBtn) startBtn.style.display = '';
            if (stopBtn) stopBtn.style.display = 'none';
            if (compactBar) compactBar.style.display = 'none';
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

    // Expose start/stop for button onclick
    window.startPipeline = startPipeline;
    window.stopPipeline = stopPipeline;
    window.toggleMicDeviceRow = toggleMicDeviceRow;

    // Init on DOM ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
