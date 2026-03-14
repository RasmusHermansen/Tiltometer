// Tiltometer Dashboard — WebSocket client, DOM reconciliation, animation orchestration
(function() {
    'use strict';

    var state = {
        speakers: {},
        influence: {},
        ws: null,
        hasData: false
    };

    var reconnectDelay = 1000;
    var MAX_RECONNECT_DELAY = 30000;
    var previousRanks = {};

    function connect() {
        var protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        var ws = new WebSocket(protocol + '//' + location.host + '/ws');
        state.ws = ws;

        ws.onopen = function() {
            reconnectDelay = 1000;
            var statusEl = document.getElementById('status');
            statusEl.className = 'status connected';
            var dot = statusEl.querySelector('.status-dot');
            var text = statusEl.querySelector('.status-text');
            if (text) text.textContent = 'Connected';
        };

        ws.onclose = function() {
            var statusEl = document.getElementById('status');
            statusEl.className = 'status disconnected';
            var text = statusEl.querySelector('.status-text');
            if (text) text.textContent = 'Disconnected';
            setTimeout(connect, reconnectDelay);
            reconnectDelay = Math.min(reconnectDelay * 2, MAX_RECONNECT_DELAY);
        };

        ws.onmessage = function(event) {
            // Data pulse
            triggerDataPulse();

            var msg = JSON.parse(event.data);
            if (msg.type === 'sentiment') handleSentiment(msg.data);
            if (msg.type === 'influence') handleInfluence(msg.data);
            if (msg.type === 'audio_activity' && typeof handleAudioActivity === 'function') {
                handleAudioActivity(msg.data);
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

    function handleSentiment(data) {
        state.speakers[data.speaker_id] = data;
        updateSpeakerList();
        if (typeof updateRadarChart === 'function') updateRadarChart(state.speakers);
        if (typeof addTimelinePoint === 'function') {
            addTimelinePoint(data.timestamp, data.speaker_id, data.valence);
        }
    }

    function handleInfluence(data) {
        state.influence[data.speaker_id] = data;
        updateLeaderboard();
    }

    // === Keyed DOM Reconciliation for Speaker List ===
    function updateSpeakerList() {
        var el = document.getElementById('speaker-list');

        // Hide empty state
        var emptyState = el.querySelector('.empty-state');
        if (emptyState) emptyState.remove();

        var currentIds = Object.keys(state.speakers);
        var existingEls = {};
        var children = el.querySelectorAll('.speaker[data-speaker-id]');
        for (var i = 0; i < children.length; i++) {
            existingEls[children[i].getAttribute('data-speaker-id')] = children[i];
        }

        // Remove speakers no longer in state
        for (var existingId in existingEls) {
            if (currentIds.indexOf(existingId) === -1) {
                var leaving = existingEls[existingId];
                leaving.classList.add('leaving');
                leaving.addEventListener('animationend', function() {
                    if (this.parentNode) this.parentNode.removeChild(this);
                }, { once: true });
            }
        }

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
                row.classList.add('updated');
                row.addEventListener('animationend', function() {
                    this.classList.remove('updated');
                }, { once: true });
            } else {
                // Create new
                var newRow = document.createElement('div');
                newRow.className = 'speaker entering';
                newRow.setAttribute('data-speaker-id', id);

                var nameSpan = document.createElement('span');
                nameSpan.className = 'name';
                nameSpan.textContent = id;

                var emotionSpan = document.createElement('span');
                emotionSpan.className = 'emotion';
                emotionSpan.textContent = data.primary_emotion || 'neutral';

                var valenceSpan = document.createElement('span');
                valenceSpan.className = 'valence ' + valenceClass;
                valenceSpan.textContent = data.valence.toFixed(2);

                newRow.appendChild(nameSpan);
                newRow.appendChild(emotionSpan);
                newRow.appendChild(valenceSpan);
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
        var existingEls = {};
        var firstPositions = {};
        var children = el.querySelectorAll('.leader[data-speaker-id]');
        for (var c = 0; c < children.length; c++) {
            var sid = children[c].getAttribute('data-speaker-id');
            existingEls[sid] = children[c];
            firstPositions[sid] = children[c].getBoundingClientRect();
        }

        var currentIds = sorted.map(function(e) { return e[0]; });

        // Remove old entries
        for (var oldId in existingEls) {
            if (currentIds.indexOf(oldId) === -1) {
                existingEls[oldId].remove();
            }
        }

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

    connect();
})();
