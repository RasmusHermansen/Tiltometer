// Tiltometer Dashboard — WebSocket client and DOM updates
(function() {
    'use strict';

    var state = {
        speakers: {},
        influence: {},
        ws: null
    };

    var reconnectDelay = 1000;
    var MAX_RECONNECT_DELAY = 30000;

    function connect() {
        var protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        var ws = new WebSocket(protocol + '//' + location.host + '/ws');
        state.ws = ws;

        ws.onopen = function() {
            reconnectDelay = 1000;
            document.getElementById('status').textContent = 'Connected';
            document.getElementById('status').className = 'status connected';
        };

        ws.onclose = function() {
            document.getElementById('status').textContent = 'Disconnected';
            document.getElementById('status').className = 'status disconnected';
            setTimeout(connect, reconnectDelay);
            reconnectDelay = Math.min(reconnectDelay * 2, MAX_RECONNECT_DELAY);
        };

        ws.onmessage = function(event) {
            var msg = JSON.parse(event.data);
            if (msg.type === 'sentiment') handleSentiment(msg.data);
            if (msg.type === 'influence') handleInfluence(msg.data);
        };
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

    function updateSpeakerList() {
        var el = document.getElementById('speaker-list');
        el.innerHTML = '';
        for (var id in state.speakers) {
            if (!state.speakers.hasOwnProperty(id)) continue;
            var data = state.speakers[id];
            var valenceClass = data.valence > 0.1 ? 'positive' : data.valence < -0.1 ? 'negative' : 'neutral';
            var row = document.createElement('div');
            row.className = 'speaker';
            var nameSpan = document.createElement('span');
            nameSpan.className = 'name';
            nameSpan.textContent = id;
            var emotionSpan = document.createElement('span');
            emotionSpan.className = 'emotion';
            emotionSpan.textContent = data.primary_emotion || 'neutral';
            var valenceSpan = document.createElement('span');
            valenceSpan.className = 'valence ' + valenceClass;
            valenceSpan.textContent = data.valence.toFixed(2);
            row.appendChild(nameSpan);
            row.appendChild(emotionSpan);
            row.appendChild(valenceSpan);
            el.appendChild(row);
        }
    }

    function updateLeaderboard() {
        var el = document.getElementById('leaderboard');
        var sorted = Object.entries(state.influence)
            .sort(function(a, b) { return b[1].dominance_score - a[1].dominance_score; });
        el.innerHTML = '';
        for (var i = 0; i < sorted.length; i++) {
            var id = sorted[i][0];
            var data = sorted[i][1];
            var arrow = data.polarity >= 0 ? '\u2191' : '\u2193';
            var row = document.createElement('div');
            row.className = 'leader';
            var labelSpan = document.createElement('span');
            labelSpan.textContent = id + ' ' + arrow;
            var scoreSpan = document.createElement('span');
            scoreSpan.className = 'score';
            scoreSpan.textContent = data.dominance_score.toFixed(3);
            row.appendChild(labelSpan);
            row.appendChild(scoreSpan);
            el.appendChild(row);
        }
    }

    connect();
})();
