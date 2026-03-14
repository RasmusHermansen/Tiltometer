// Tiltometer Dashboard — WebSocket client and DOM updates
(function() {
    'use strict';

    var state = {
        speakers: {},
        influence: {},
        ws: null
    };

    function connect() {
        var protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        var ws = new WebSocket(protocol + '//' + location.host + '/ws');
        state.ws = ws;

        ws.onopen = function() {
            document.getElementById('status').textContent = 'Connected';
            document.getElementById('status').className = 'status connected';
        };

        ws.onclose = function() {
            document.getElementById('status').textContent = 'Disconnected';
            document.getElementById('status').className = 'status disconnected';
            setTimeout(connect, 3000);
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
            el.innerHTML +=
                '<div class="speaker">' +
                    '<span class="name">' + id + '</span>' +
                    '<span class="emotion">' + (data.primary_emotion || 'neutral') + '</span>' +
                    '<span class="valence ' + valenceClass + '">' + data.valence.toFixed(2) + '</span>' +
                '</div>';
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
            el.innerHTML +=
                '<div class="leader">' +
                    '<span>' + id + ' ' + arrow + '</span>' +
                    '<span class="score">' + data.dominance_score.toFixed(3) + '</span>' +
                '</div>';
        }
    }

    connect();
})();
