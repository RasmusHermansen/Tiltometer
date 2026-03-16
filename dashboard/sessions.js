// Tiltometer Sessions — Session history browser and aggregation visualizer
(function() {
    'use strict';

    var sessionsData = [];
    var aggregationCharts = {};

    function fetchSessions() {
        fetch('/api/sessions')
            .then(function(r) { return r.json(); })
            .then(function(data) {
                sessionsData = data;
                renderSessionList(data);
            })
            .catch(function(err) {
                tiltLog.error('sessions', 'Failed to fetch sessions', err);
            });
    }

    function formatTimestamp(ts) {
        if (!ts) return '--';
        var d = new Date(ts * 1000);
        return d.toLocaleDateString() + ' ' + d.toLocaleTimeString();
    }

    function formatDuration(seconds) {
        if (seconds == null) return 'Active';
        var m = Math.floor(seconds / 60);
        var s = Math.round(seconds % 60);
        if (m > 60) {
            var h = Math.floor(m / 60);
            m = m % 60;
            return h + 'h ' + m + 'm';
        }
        return m + 'm ' + s + 's';
    }

    function renderSessionList(sessions) {
        var container = document.getElementById('session-list');
        if (!container) return;
        container.innerHTML = '';

        if (sessions.length === 0) {
            var empty = document.createElement('div');
            empty.className = 'empty-state';
            empty.innerHTML = '<span>No sessions recorded yet</span>';
            container.appendChild(empty);
            return;
        }

        for (var i = 0; i < sessions.length; i++) {
            var s = sessions[i];
            var row = document.createElement('div');
            row.className = 'session-row';
            row.setAttribute('data-session-id', s.session_id);

            var info = document.createElement('div');
            info.className = 'session-info';

            var idSpan = document.createElement('span');
            idSpan.className = 'session-id';
            idSpan.textContent = s.session_id.substring(0, 8) + '...';

            var timeSpan = document.createElement('span');
            timeSpan.className = 'session-time';
            timeSpan.textContent = formatTimestamp(s.started_at);

            var sourceSpan = document.createElement('span');
            sourceSpan.className = 'session-source';
            sourceSpan.textContent = s.audio_source || 'unknown';

            info.appendChild(idSpan);
            info.appendChild(timeSpan);
            info.appendChild(sourceSpan);

            var durationSpan = document.createElement('span');
            durationSpan.className = 'session-duration';
            durationSpan.textContent = formatDuration(s.duration_s);
            if (!s.ended_at) durationSpan.classList.add('active');

            row.appendChild(info);
            row.appendChild(durationSpan);
            row.addEventListener('click', (function(sessionId) {
                return function() { loadAggregations(sessionId); };
            })(s.session_id));
            container.appendChild(row);
        }
    }

    function loadAggregations(sessionId) {
        // Highlight selected row
        var rows = document.querySelectorAll('.session-row');
        for (var i = 0; i < rows.length; i++) {
            rows[i].classList.toggle('selected', rows[i].getAttribute('data-session-id') === sessionId);
        }

        var detail = document.getElementById('session-detail');
        if (detail) detail.style.display = 'block';

        fetch('/api/sessions/' + sessionId + '/aggregations')
            .then(function(r) { return r.json(); })
            .then(function(data) {
                renderAggregations(data);
            })
            .catch(function(err) {
                tiltLog.error('sessions', 'Failed to fetch aggregations', err);
            });
    }

    function renderAggregations(data) {
        renderWordFrequency(data.word_frequency);
        renderEmotionDistribution(data.emotion_distribution);
        renderSpeakerStatsTable(data.speaker_stats);
        renderInfluenceTable(data.influence_summary);

        var totalEl = document.getElementById('agg-total-utterances');
        if (totalEl) totalEl.textContent = data.total_utterances + ' utterances';
    }

    function renderWordFrequency(words) {
        var canvas = document.getElementById('word-freq-chart');
        if (!canvas) return;

        if (aggregationCharts.wordFreq) aggregationCharts.wordFreq.destroy();

        var top = words.slice(0, 15);
        aggregationCharts.wordFreq = new Chart(canvas, {
            type: 'bar',
            data: {
                labels: top.map(function(w) { return w.word; }),
                datasets: [{
                    label: 'Frequency',
                    data: top.map(function(w) { return w.count; }),
                    backgroundColor: 'rgba(88, 166, 255, 0.6)',
                    borderColor: '#58a6ff',
                    borderWidth: 1
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                animation: { duration: 600 },
                scales: {
                    x: {
                        ticks: { color: '#8899aa' },
                        grid: { color: 'rgba(30, 42, 58, 0.5)' }
                    },
                    y: {
                        ticks: { color: '#e1e8f0', font: { size: 11 } },
                        grid: { display: false }
                    }
                },
                plugins: { legend: { display: false } }
            }
        });
    }

    function renderEmotionDistribution(emotions) {
        var canvas = document.getElementById('emotion-dist-chart');
        if (!canvas) return;

        if (aggregationCharts.emotionDist) aggregationCharts.emotionDist.destroy();

        var EMOTION_COLORS = {
            confidence: '#3fb950', excitement: '#58a6ff', encouragement: '#a371f7',
            relief: '#56d364', anxiety: '#f85149', frustration: '#ff7b72',
            anger: '#da3633', confusion: '#d29922', joy: '#3fb950',
            sadness: '#748ffc', fear: '#a371f7', hope: '#58a6ff',
            neutral: '#8899aa'
        };

        var labels = emotions.map(function(e) { return e.emotion; });
        var values = emotions.map(function(e) { return e.proportion; });
        var colors = labels.map(function(l) { return EMOTION_COLORS[l] || '#8899aa'; });

        aggregationCharts.emotionDist = new Chart(canvas, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: values,
                    backgroundColor: colors.map(function(c) { return c + 'cc'; }),
                    borderColor: colors,
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                animation: { duration: 600 },
                plugins: {
                    legend: {
                        position: 'right',
                        labels: { color: '#e1e8f0', font: { size: 11 }, padding: 8 }
                    }
                }
            }
        });
    }

    function renderSpeakerStatsTable(stats) {
        var tbody = document.getElementById('speaker-stats-body');
        if (!tbody) return;
        tbody.innerHTML = '';

        for (var i = 0; i < stats.length; i++) {
            var s = stats[i];
            var tr = document.createElement('tr');

            var tdId = document.createElement('td');
            tdId.textContent = s.speaker_id;
            var tdCount = document.createElement('td');
            tdCount.textContent = s.utterance_count;
            var tdValence = document.createElement('td');
            tdValence.textContent = s.avg_valence.toFixed(3);
            tdValence.className = s.avg_valence > 0.1 ? 'positive' : s.avg_valence < -0.1 ? 'negative' : '';
            var tdEmotion = document.createElement('td');
            tdEmotion.textContent = s.dominant_emotion || '--';

            tr.appendChild(tdId);
            tr.appendChild(tdCount);
            tr.appendChild(tdValence);
            tr.appendChild(tdEmotion);
            tbody.appendChild(tr);
        }
    }

    function renderInfluenceTable(summary) {
        var tbody = document.getElementById('influence-summary-body');
        if (!tbody) return;
        tbody.innerHTML = '';

        for (var i = 0; i < summary.length; i++) {
            var s = summary[i];
            var tr = document.createElement('tr');

            var tdId = document.createElement('td');
            tdId.textContent = s.speaker_id;
            var tdDom = document.createElement('td');
            tdDom.textContent = s.avg_dominance.toFixed(3);
            var tdShift = document.createElement('td');
            tdShift.textContent = s.avg_mood_shift.toFixed(3);
            var tdCons = document.createElement('td');
            tdCons.textContent = s.avg_consistency.toFixed(3);
            var tdPol = document.createElement('td');
            tdPol.textContent = s.polarity >= 0 ? '+' : '-';
            tdPol.className = s.polarity >= 0 ? 'positive' : 'negative';

            tr.appendChild(tdId);
            tr.appendChild(tdDom);
            tr.appendChild(tdShift);
            tr.appendChild(tdCons);
            tr.appendChild(tdPol);
            tbody.appendChild(tr);
        }
    }

    // Tab switching
    window.switchTab = function(tab) {
        var liveView = document.getElementById('live-view');
        var sessionsView = document.getElementById('sessions-view');
        var tabs = document.querySelectorAll('.tab-btn');

        for (var i = 0; i < tabs.length; i++) {
            tabs[i].classList.toggle('active', tabs[i].getAttribute('data-tab') === tab);
        }

        if (tab === 'live') {
            if (liveView) liveView.style.display = '';
            if (sessionsView) sessionsView.style.display = 'none';
        } else {
            if (liveView) liveView.style.display = 'none';
            if (sessionsView) sessionsView.style.display = '';
            fetchSessions();
        }
    };

    // Initial state: sessions view hidden
    document.addEventListener('DOMContentLoaded', function() {
        var sessionsView = document.getElementById('sessions-view');
        if (sessionsView) sessionsView.style.display = 'none';
    });
})();
