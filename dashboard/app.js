// Tiltometer Dashboard — WebSocket client, DOM reconciliation, animation orchestration
(function() {
    'use strict';

    var state = {
        speakers: {},
        influence: {},
        ws: null,
        hasData: false
    };

    var emotionHistory = {};
    var EMA_ALPHA = 0.35;

    var reconnectDelay = 1000;
    var MAX_RECONNECT_DELAY = 30000;
    var MAX_RECONNECT_ATTEMPTS = 50;
    var reconnectAttempts = 0;
    var heartbeatInterval = null;
    var lastMessageTime = 0;
    var connectTimeoutId = null;
    var previousRanks = {};

    var MAX_TRANSCRIPTIONS = 50;
    var MAX_STREAM_TEXT = 50;
    var SPEAKER_COLORS = null;
    var speakerColorIndex = {};
    var nextColorIdx = 0;

    function getSpeakerColors() {
        if (!SPEAKER_COLORS) {
            SPEAKER_COLORS = [
                themeColor('accent-green'),
                themeColor('accent-blue'),
                themeColor('accent-purple'),
                themeColor('accent-yellow'),
                themeColor('accent-red'),
                themeColorAlpha('accent-purple', 0.75),
                themeColorAlpha('accent-red', 0.85),
                themeColorAlpha('accent-blue', 0.75)
            ];
        }
        return SPEAKER_COLORS;
    }

    function cleanupConnection() {
        if (heartbeatInterval) { clearInterval(heartbeatInterval); heartbeatInterval = null; }
        if (connectTimeoutId) { clearTimeout(connectTimeoutId); connectTimeoutId = null; }
    }

    function setConnectionStatus(className, text, clickable) {
        var statusEl = document.getElementById('status');
        statusEl.className = 'status ' + className;
        var textEl = statusEl.querySelector('.status-text');
        if (textEl) textEl.textContent = text;
        if (clickable) {
            statusEl.style.cursor = 'pointer';
            statusEl.onclick = function() {
                statusEl.style.cursor = '';
                statusEl.onclick = null;
                reconnectAttempts = 0;
                reconnectDelay = 1000;
                connect();
            };
        } else {
            statusEl.style.cursor = '';
            statusEl.onclick = null;
        }
    }

    function connect() {
        var protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        var ws = new WebSocket(protocol + '//' + location.host + '/ws');
        state.ws = ws;

        // Connection timeout — if onopen hasn't fired in 10s, force-close
        connectTimeoutId = setTimeout(function() {
            if (ws.readyState !== WebSocket.OPEN) {
                tiltLog.warn('ws', 'Connection timeout');
                ws.close();
            }
        }, 10000);

        ws.onopen = function() {
            if (connectTimeoutId) { clearTimeout(connectTimeoutId); connectTimeoutId = null; }
            reconnectDelay = 1000;
            reconnectAttempts = 0;
            lastMessageTime = Date.now();
            setConnectionStatus('connected', 'Connected');

            // Client-side heartbeat
            heartbeatInterval = setInterval(function() {
                // Send ping
                if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: 'ping' }));
                }
                // Check for stale connection (no message in 45s)
                if (Date.now() - lastMessageTime > 45000) {
                    tiltLog.warn('ws', 'No messages for 45s, forcing reconnect');
                    ws.close();
                }
            }, 30000);
        };

        ws.onclose = function() {
            cleanupConnection();
            reconnectAttempts++;

            if (reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
                setConnectionStatus('disconnected', 'Connection lost — click to retry', true);
                tiltLog.warn('ws', 'Max reconnect attempts reached (' + MAX_RECONNECT_ATTEMPTS + ')');
                return;
            }

            setConnectionStatus('disconnected', 'Disconnected');
            setTimeout(connect, reconnectDelay);
            reconnectDelay = Math.min(reconnectDelay * 2, MAX_RECONNECT_DELAY);
        };

        ws.onmessage = function(event) {
            lastMessageTime = Date.now();

            var msg;
            try {
                msg = JSON.parse(event.data);
            } catch (e) {
                tiltLog.warn('ws', 'Malformed JSON: ' + e.message);
                return;
            }

            // Validate message shape
            if (!msg || typeof msg.type !== 'string') {
                tiltLog.warn('ws', 'Missing or invalid message type');
                return;
            }
            if (msg.type !== 'ping' && msg.type !== 'pong' && (typeof msg.data !== 'object' || msg.data === null)) {
                tiltLog.warn('ws', 'Missing data for type: ' + msg.type);
                return;
            }

            triggerDataPulse();

            if (msg.type === 'sentiment') handleSentiment(msg.data);
            if (msg.type === 'influence') handleInfluence(msg.data);
            if (msg.type === 'audio_activity' && typeof handleAudioActivity === 'function') {
                handleAudioActivity(msg.data);
            }
            if (msg.type === 'session_started') handleSessionStarted(msg.data);
            if (msg.type === 'session_stopped') handleSessionStopped(msg.data);
            if (msg.type === 'pipeline_state' && typeof handlePipelineState === 'function') {
                handlePipelineState(msg.data);
            }
        };
    }

    function triggerDataPulse() {
        var pulse = document.getElementById('data-pulse');
        if (!pulse) return;

        // Update label on first data
        if (!state.hasData) {
            state.hasData = true;
            var label = pulse.querySelector('.pulse-label');
            if (label) label.textContent = 'Live';
        }

        pulse.classList.remove('active');
        // Force reflow to restart animation
        void pulse.offsetWidth;
        pulse.classList.add('active');
    }

    function smoothEmotions(speakerId, emotions) {
        var newScores = {};
        for (var i = 0; i < emotions.length; i++) {
            newScores[emotions[i].emotion] = emotions[i].score;
        }

        if (!emotionHistory[speakerId]) {
            emotionHistory[speakerId] = newScores;
            return emotions;
        }

        var old = emotionHistory[speakerId];
        var smoothed = {};
        // Blend new scores into running average
        for (var key in newScores) {
            var prev = old.hasOwnProperty(key) ? old[key] : 0;
            smoothed[key] = EMA_ALPHA * newScores[key] + (1 - EMA_ALPHA) * prev;
        }
        // Decay emotions not in new event
        for (var okey in old) {
            if (!newScores.hasOwnProperty(okey)) {
                smoothed[okey] = (1 - EMA_ALPHA) * old[okey];
            }
        }
        emotionHistory[speakerId] = smoothed;

        var result = [];
        for (var sk in smoothed) {
            result.push({ emotion: sk, score: smoothed[sk] });
        }
        return result;
    }

    function buildSmoothedSpeakers() {
        var smoothed = {};
        var ids = Object.keys(state.speakers);
        for (var i = 0; i < ids.length; i++) {
            var id = ids[i];
            var raw = state.speakers[id];
            smoothed[id] = { emotions: smoothEmotions(id, raw.emotions || []) };
        }
        return smoothed;
    }

    function getSpeakerColor(speakerId) {
        if (!speakerColorIndex.hasOwnProperty(speakerId)) {
            var colors = getSpeakerColors();
            speakerColorIndex[speakerId] = colors[nextColorIdx % colors.length];
            nextColorIdx++;
        }
        return speakerColorIndex[speakerId];
    }

    function formatTranscriptTime(timestamp) {
        var d = new Date(timestamp * 1000);
        var h = d.getHours().toString().padStart(2, '0');
        var m = d.getMinutes().toString().padStart(2, '0');
        var s = d.getSeconds().toString().padStart(2, '0');
        return h + ':' + m + ':' + s;
    }

    function truncateText(str, max) {
        if (str.length <= max) return str;
        return str.substring(0, max - 1) + '\u2026';
    }

    function addTranscription(data) {
        if (!data.text || !data.text.trim()) return;

        var color = getSpeakerColor(data.speaker_id);

        // Push to flowing canvas stream
        if (window.transcriptStream) {
            window.transcriptStream.entries.push({
                text: truncateText(data.text.trim(), MAX_STREAM_TEXT),
                speakerLabel: data.speaker_id,
                color: color,
                sampleIndex: window.audioStreamState ? window.audioStreamState.totalSamples : 0,
                cachedWidth: null,
                speakerLabelWidth: null,
                createdAt: performance.now()
            });
        }

        // Also add to the collapsed transcript log (accessibility fallback)
        var container = document.querySelector('.transcription-entries');
        if (!container) return;

        var empty = container.querySelector('.feed-empty');
        if (empty) empty.remove();

        var entry = document.createElement('div');
        entry.className = 'transcription-entry';
        entry.setAttribute('role', 'article');
        entry.setAttribute('aria-label', data.speaker_id + ': ' + data.text);

        var speaker = document.createElement('span');
        speaker.className = 'transcript-speaker';
        speaker.textContent = data.speaker_id;
        speaker.style.color = color;

        var text = document.createElement('span');
        text.className = 'transcript-text';
        text.textContent = data.text;

        var time = document.createElement('span');
        time.className = 'transcript-time';
        time.textContent = formatTranscriptTime(data.timestamp);

        entry.appendChild(speaker);
        entry.appendChild(text);
        entry.appendChild(time);
        container.appendChild(entry);

        // Trim oldest entries
        while (container.children.length > MAX_TRANSCRIPTIONS) {
            container.removeChild(container.firstChild);
        }

        // Auto-scroll only if user is near the bottom
        var feed = document.getElementById('transcription-feed');
        if (feed && feed.scrollHeight - feed.scrollTop - feed.clientHeight < 30) {
            feed.scrollTop = feed.scrollHeight;
        }
    }

    function handleSentiment(data) {
        state.speakers[data.speaker_id] = data;
        addTranscription(data);
        updateSpeakerList();
        if (typeof updateRadarChart === 'function') updateRadarChart(buildSmoothedSpeakers());
        if (typeof addTimelinePoint === 'function') {
            addTimelinePoint(data.timestamp, data.speaker_id, data.valence);
        }
    }

    function handleInfluence(data) {
        state.influence[data.speaker_id] = data;
        updateLeaderboard();
    }

    // === Shared DOM Reconciliation Helpers ===
    function collectExistingElements(container, attr) {
        var map = {};
        var children = container.querySelectorAll('[' + attr + ']');
        for (var i = 0; i < children.length; i++) {
            map[children[i].getAttribute(attr)] = children[i];
        }
        return map;
    }

    function removeStaleElements(existing, currentIds, animClass) {
        for (var id in existing) {
            if (currentIds.indexOf(id) === -1) {
                var el = existing[id];
                if (animClass) {
                    el.classList.add(animClass);
                    el.addEventListener('animationend', function() {
                        if (this.parentNode) this.parentNode.removeChild(this);
                    }, { once: true });
                } else {
                    el.remove();
                }
            }
        }
    }

    // === Keyed DOM Reconciliation for Speaker List ===
    function updateSpeakerList() {
        var el = document.getElementById('speaker-list');

        // Hide empty state
        var emptyState = el.querySelector('.empty-state');
        if (emptyState) emptyState.remove();

        var currentIds = Object.keys(state.speakers);
        var existingEls = collectExistingElements(el, 'data-speaker-id');

        // Remove speakers no longer in state
        removeStaleElements(existingEls, currentIds, 'leaving');

        // Update or add speakers
        for (var j = 0; j < currentIds.length; j++) {
            var id = currentIds[j];
            var data = state.speakers[id];
            var valenceClass = data.valence > 0.1 ? 'positive' : data.valence < -0.1 ? 'negative' : 'neutral';

            if (existingEls[id]) {
                // Update in place
                var row = existingEls[id];
                row.querySelector('.name').textContent = id;
                row.querySelector('.emotion').textContent = data.primary_emotion || 'neutral';
                var vSpan = row.querySelector('.valence');
                vSpan.className = 'valence ' + valenceClass;
                vSpan.textContent = data.valence.toFixed(2);
                var badge = row.querySelector('.model-badge');
                if (badge) {
                    var isFused = data.model_name && data.model_name.indexOf('fused') !== -1;
                    badge.className = 'model-badge' + (isFused ? ' fused' : '');
                    badge.textContent = isFused ? 'Fused' : 'Text';
                }
                row.classList.add('updated');
                row.addEventListener('animationend', function() {
                    this.classList.remove('updated');
                }, { once: true });
            } else {
                // Create new
                var newRow = document.createElement('div');
                newRow.className = 'speaker entering';
                newRow.setAttribute('data-speaker-id', id);
                newRow.setAttribute('role', 'listitem');
                newRow.setAttribute('aria-label', id + ': ' + (data.primary_emotion || 'neutral') + ', valence ' + data.valence.toFixed(2));

                var nameSpan = document.createElement('span');
                nameSpan.className = 'name';
                nameSpan.textContent = id;

                var emotionSpan = document.createElement('span');
                emotionSpan.className = 'emotion';
                emotionSpan.textContent = data.primary_emotion || 'neutral';

                var valenceSpan = document.createElement('span');
                valenceSpan.className = 'valence ' + valenceClass;
                valenceSpan.textContent = data.valence.toFixed(2);

                var modelBadge = document.createElement('span');
                var isFused = data.model_name && data.model_name.indexOf('fused') !== -1;
                modelBadge.className = 'model-badge' + (isFused ? ' fused' : '');
                modelBadge.textContent = isFused ? 'Fused' : 'Text';

                newRow.appendChild(nameSpan);
                newRow.appendChild(emotionSpan);
                newRow.appendChild(valenceSpan);
                newRow.appendChild(modelBadge);
                el.appendChild(newRow);

                newRow.addEventListener('animationend', function() {
                    this.classList.remove('entering');
                }, { once: true });
            }
        }
    }

    // === Leaderboard with FLIP animation ===
    function updateLeaderboard() {
        var el = document.getElementById('leaderboard');

        // Hide empty state
        var emptyState = el.querySelector('.empty-state');
        if (emptyState) emptyState.remove();

        var sorted = Object.entries(state.influence)
            .sort(function(a, b) { return b[1].dominance_score - a[1].dominance_score; });

        // Build new rank map
        var newRanks = {};
        for (var i = 0; i < sorted.length; i++) {
            newRanks[sorted[i][0]] = i;
        }

        // FLIP: record current positions
        var existingEls = collectExistingElements(el, 'data-speaker-id');
        var firstPositions = {};
        for (var sid in existingEls) {
            firstPositions[sid] = existingEls[sid].getBoundingClientRect();
        }

        var currentIds = sorted.map(function(e) { return e[0]; });

        // Remove old entries
        removeStaleElements(existingEls, currentIds);

        // Update or create entries
        for (var s = 0; s < sorted.length; s++) {
            var id = sorted[s][0];
            var data = sorted[s][1];
            var arrow = data.polarity >= 0 ? '\u2191' : '\u2193';
            var rankChange = '';

            if (previousRanks.hasOwnProperty(id)) {
                var diff = previousRanks[id] - newRanks[id];
                if (diff > 0) rankChange = 'up';
                else if (diff < 0) rankChange = 'down';
            }

            if (existingEls[id]) {
                var row = existingEls[id];
                row.querySelector('.rank').textContent = (s + 1);
                row.querySelector('.leader-name').textContent = id + ' ' + arrow;
                var scoreEl = row.querySelector('.score');
                scoreEl.textContent = data.dominance_score.toFixed(3);
                scoreEl.classList.add('counter-pulse');
                scoreEl.addEventListener('animationend', function() {
                    this.classList.remove('counter-pulse');
                }, { once: true });

                // Rank change indicator
                var indicator = row.querySelector('.rank-indicator');
                if (indicator) indicator.remove();
                if (rankChange) {
                    var ri = document.createElement('span');
                    ri.className = 'rank-indicator rank-' + rankChange;
                    ri.textContent = rankChange === 'up' ? '\u25B2' : '\u25BC';
                    row.querySelector('.leader-label').appendChild(ri);
                }

                el.appendChild(row); // reorder
            } else {
                var newRow = document.createElement('div');
                newRow.className = 'leader entering';
                newRow.setAttribute('data-speaker-id', id);
                newRow.setAttribute('role', 'listitem');
                newRow.setAttribute('aria-label', 'Rank ' + (s + 1) + ': ' + id + ', score ' + data.dominance_score.toFixed(3));

                var labelSpan = document.createElement('span');
                labelSpan.className = 'leader-label';

                var rankSpan = document.createElement('span');
                rankSpan.className = 'rank';
                rankSpan.textContent = (s + 1);

                var nameSpan = document.createElement('span');
                nameSpan.className = 'leader-name';
                nameSpan.textContent = id + ' ' + arrow;

                labelSpan.appendChild(rankSpan);
                labelSpan.appendChild(nameSpan);

                var scoreSpan = document.createElement('span');
                scoreSpan.className = 'score';
                scoreSpan.textContent = data.dominance_score.toFixed(3);

                newRow.appendChild(labelSpan);
                newRow.appendChild(scoreSpan);
                el.appendChild(newRow);

                newRow.addEventListener('animationend', function() {
                    this.classList.remove('entering');
                }, { once: true });
            }
        }

        // FLIP: animate position changes
        var updatedChildren = el.querySelectorAll('.leader[data-speaker-id]');
        for (var f = 0; f < updatedChildren.length; f++) {
            var fid = updatedChildren[f].getAttribute('data-speaker-id');
            if (firstPositions[fid]) {
                var last = updatedChildren[f].getBoundingClientRect();
                var deltaY = firstPositions[fid].top - last.top;
                if (Math.abs(deltaY) > 1) {
                    updatedChildren[f].style.transform = 'translateY(' + deltaY + 'px)';
                    updatedChildren[f].style.transition = 'none';
                    // Force reflow
                    void updatedChildren[f].offsetWidth;
                    updatedChildren[f].style.transform = '';
                    updatedChildren[f].style.transition = 'transform 0.35s cubic-bezier(0.16, 1, 0.3, 1)';
                }
            }
        }

        previousRanks = newRanks;
    }

    function createEmptyState(text) {
        var emptyState = document.createElement('div');
        emptyState.className = 'empty-state';
        var eq = document.createElement('div');
        eq.className = 'eq-bars';
        for (var i = 0; i < 3; i++) {
            var bar = document.createElement('div');
            bar.className = 'eq-bar';
            eq.appendChild(bar);
        }
        var label = document.createElement('span');
        label.textContent = text;
        emptyState.appendChild(eq);
        emptyState.appendChild(label);
        return emptyState;
    }

    function handleSessionStarted(data) {
        // Clear all accumulated state
        state.speakers = {};
        state.influence = {};
        emotionHistory = {};
        previousRanks = {};

        // Reset DOM — speaker list
        var speakerList = document.getElementById('speaker-list');
        if (speakerList) {
            speakerList.innerHTML = '';
            speakerList.appendChild(createEmptyState('Waiting for speech\u2026'));
        }

        // Reset DOM — leaderboard
        var leaderboard = document.getElementById('leaderboard');
        if (leaderboard) {
            leaderboard.innerHTML = '';
            leaderboard.appendChild(createEmptyState('Waiting for data\u2026'));
        }

        // Reset DOM — transcript entries
        var entries = document.querySelector('.transcription-entries');
        if (entries) {
            entries.innerHTML = '';
            var feedEmpty = document.createElement('div');
            feedEmpty.className = 'feed-empty';
            feedEmpty.textContent = 'Waiting for speech\u2026';
            entries.appendChild(feedEmpty);
        }

        // Reset charts and audio stream
        if (typeof resetCharts === 'function') resetCharts();
        if (typeof resetAudioStream === 'function') resetAudioStream();

        // Reset data pulse
        state.hasData = false;
        var pulse = document.getElementById('data-pulse');
        if (pulse) {
            pulse.classList.remove('active');
            var pulseLabel = pulse.querySelector('.pulse-label');
            if (pulseLabel) pulseLabel.textContent = 'No data';
        }

        // Toggle buttons — show Stop, hide Start
        var stopBtn = document.getElementById('btn-stop-session');
        var startBtn = document.getElementById('btn-start-session');
        if (stopBtn) stopBtn.classList.remove('hidden');
        if (startBtn) startBtn.classList.add('hidden');
    }

    function handleSessionStopped(data) {
        // Update pulse label
        var pulse = document.getElementById('data-pulse');
        if (pulse) {
            var pulseLabel = pulse.querySelector('.pulse-label');
            if (pulseLabel) pulseLabel.textContent = 'Session ended';
            pulse.classList.remove('active');
        }

        // Toggle buttons — show Start, hide Stop
        var stopBtn = document.getElementById('btn-stop-session');
        var startBtn = document.getElementById('btn-start-session');
        if (stopBtn) stopBtn.classList.add('hidden');
        if (startBtn) startBtn.classList.remove('hidden');
    }

    window.startSession = function() {
        fetch('/api/session/start', { method: 'POST' })
            .then(function(res) {
                if (!res.ok) return res.json().then(function(err) { tiltLog.warn('session', 'Start failed: ' + err.detail); });
            })
            .catch(function(err) { tiltLog.error('session', 'Start error', err); });
    };

    window.stopSession = function() {
        fetch('/api/session/stop', { method: 'POST' })
            .then(function(res) {
                if (!res.ok) return res.json().then(function(err) { tiltLog.warn('session', 'Stop failed: ' + err.detail); });
            })
            .catch(function(err) { tiltLog.error('session', 'Stop error', err); });
    };

    connect();
})();
