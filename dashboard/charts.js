// Tiltometer Charts — Chart.js wrappers
(function() {
    'use strict';

    var EMOTIONS = ['joy', 'happiness', 'positivity', 'hope', 'negativity', 'fear', 'anger', 'sadness'];
    var COLORS = ['#40c057', '#69db7c', '#a9e34b', '#ffd43b', '#ff8787', '#e599f7', '#f03e3e', '#748ffc'];
    var MAX_TIMELINE = 100;

    var radarChart = null;
    var timelineChart = null;
    var timelineData = {};

    function initRadarChart() {
        var ctx = document.getElementById('radar-chart');
        if (!ctx) return;
        radarChart = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: EMOTIONS,
                datasets: []
            },
            options: {
                responsive: true,
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 1,
                        ticks: { display: false },
                        grid: { color: '#30363d' },
                        pointLabels: { color: '#8b949e', font: { size: 11 } }
                    }
                },
                plugins: { legend: { labels: { color: '#e1e4e8' } } }
            }
        });
    }

    function initTimelineChart() {
        var ctx = document.getElementById('timeline-chart');
        if (!ctx) return;
        timelineChart = new Chart(ctx, {
            type: 'line',
            data: { datasets: [] },
            options: {
                responsive: true,
                scales: {
                    x: {
                        type: 'linear',
                        title: { display: true, text: 'Time', color: '#8b949e' },
                        ticks: { color: '#8b949e' },
                        grid: { color: '#21262d' }
                    },
                    y: {
                        min: -1,
                        max: 1,
                        title: { display: true, text: 'Valence', color: '#8b949e' },
                        ticks: { color: '#8b949e' },
                        grid: { color: '#21262d' }
                    }
                },
                plugins: { legend: { labels: { color: '#e1e4e8' } } }
            }
        });
    }

    window.updateRadarChart = function(speakers) {
        if (!radarChart) return;
        var entries = Object.entries(speakers);
        radarChart.data.datasets = entries.map(function(entry, i) {
            var id = entry[0];
            var data = entry[1];
            var scores = EMOTIONS.map(function(e) {
                var em = (data.emotions || []).find(function(x) { return x.emotion === e; });
                return em ? em.score : 0;
            });
            return {
                label: id,
                data: scores,
                borderColor: COLORS[i % COLORS.length],
                backgroundColor: COLORS[i % COLORS.length] + '33'
            };
        });
        radarChart.update();
    };

    window.addTimelinePoint = function(timestamp, speakerId, valence) {
        if (!timelineChart) return;
        if (!timelineData[speakerId]) timelineData[speakerId] = [];
        timelineData[speakerId].push({ x: timestamp, y: valence });
        if (timelineData[speakerId].length > MAX_TIMELINE) timelineData[speakerId].shift();

        var ids = Object.keys(timelineData);
        timelineChart.data.datasets = ids.map(function(id, i) {
            return {
                label: id,
                data: timelineData[id],
                borderColor: COLORS[i % COLORS.length],
                tension: 0.3,
                pointRadius: 2
            };
        });
        timelineChart.update();
    };

    document.addEventListener('DOMContentLoaded', function() {
        initRadarChart();
        initTimelineChart();
    });
})();
