// Tiltometer Charts — Chart.js wrappers with animation and polish
(function() {
    'use strict';

    var EMOTIONS = ['confidence', 'excitement', 'encouragement', 'relief', 'anxiety', 'frustration', 'anger', 'confusion'];
    var COLORS = null;

    function getColors() {
        if (!COLORS) {
            COLORS = [
                themeColor('accent-green'),
                themeColor('accent-blue'),
                themeColor('accent-purple'),
                themeColor('accent-green'),   // relief maps to green variant
                themeColor('accent-red'),
                themeColorAlpha('accent-red', 0.85),
                themeColorAlpha('accent-red', 0.7),
                themeColor('accent-yellow')
            ];
        }
        return COLORS;
    }
    var MAX_TIMELINE = 100;

    var radarChart = null;
    var timelineChart = null;
    var timelineData = {};
    var cumulativeValence = {};
    var startTime = null;
    var gradientCache = {};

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
                animation: { duration: 800, easing: 'easeInOutQuart' },
                scales: {
                    r: {
                        beginAtZero: true,
                        max: 1,
                        ticks: { display: false },
                        grid: { color: themeColor('chart-grid') },
                        angleLines: { color: themeColor('chart-grid-light') },
                        pointLabels: { color: themeColor('chart-label'), font: { size: 11 } }
                    }
                },
                plugins: { legend: { labels: { color: themeColor('chart-text') } } }
            }
        });
    }

    function createGradient(ctx2d, color) {
        var key = color + '_' + ctx2d.canvas.height;
        if (gradientCache[key]) return gradientCache[key];
        var g = ctx2d.createLinearGradient(0, 0, 0, ctx2d.canvas.height);
        g.addColorStop(0, color + '40');
        g.addColorStop(1, color + '05');
        gradientCache[key] = g;
        return g;
    }

    function initTimelineChart() {
        var ctx = document.getElementById('timeline-chart');
        if (!ctx) return;
        timelineChart = new Chart(ctx, {
            type: 'line',
            data: { datasets: [] },
            options: {
                responsive: true,
                animation: { duration: 800, easing: 'easeInOutQuart' },
                scales: {
                    x: {
                        type: 'linear',
                        title: { display: true, text: 'Time since start', color: themeColor('chart-label') },
                        ticks: {
                            color: themeColor('chart-label'),
                            callback: function(value) {
                                var totalSec = Math.round(value);
                                var min = Math.floor(totalSec / 60);
                                var sec = totalSec % 60;
                                return min + ':' + (sec < 10 ? '0' : '') + sec;
                            }
                        },
                        grid: { color: themeColor('chart-grid-light') }
                    },
                    y: {
                        title: { display: true, text: 'Positivity Score', color: themeColor('chart-label') },
                        ticks: { color: themeColor('chart-label') },
                        grid: {
                            color: function(context) {
                                if (context.tick && context.tick.value === 0) return themeColor('chart-zero-line');
                                return themeColor('chart-grid-light');
                            }
                        }
                    }
                },
                plugins: { legend: { labels: { color: themeColor('chart-text') } } }
            }
        });

        // Invalidate gradient cache on resize
        var ro = new ResizeObserver(function() { gradientCache = {}; });
        ro.observe(ctx);
    }

    window.updateRadarChart = function(speakers) {
        if (!radarChart) return;
        var entries = Object.entries(speakers);

        // Reconcile datasets in place
        var newLabels = entries.map(function(e) { return e[0]; });

        // Remove datasets no longer present
        for (var i = radarChart.data.datasets.length - 1; i >= 0; i--) {
            if (newLabels.indexOf(radarChart.data.datasets[i].label) === -1) {
                radarChart.data.datasets.splice(i, 1);
            }
        }

        // Update or add datasets
        entries.forEach(function(entry, idx) {
            var id = entry[0];
            var data = entry[1];
            var scores = EMOTIONS.map(function(e) {
                var em = (data.emotions || []).find(function(x) { return x.emotion === e; });
                return em ? Math.sqrt(em.score) : 0;
            });
            var color = getColors()[idx % getColors().length];

            var existing = radarChart.data.datasets.find(function(d) { return d.label === id; });
            if (existing) {
                existing.data = scores;
            } else {
                radarChart.data.datasets.push({
                    label: id,
                    data: scores,
                    borderColor: color,
                    backgroundColor: color + '22',
                    borderWidth: 2,
                    pointRadius: 1,
                    pointHoverRadius: 3
                });
            }
        });
        radarChart.update();
    };

    window.addTimelinePoint = function(timestamp, speakerId, valence) {
        if (!timelineChart) return;
        if (startTime === null) startTime = timestamp;
        if (!timelineData[speakerId]) timelineData[speakerId] = [];
        if (!cumulativeValence[speakerId]) cumulativeValence[speakerId] = 0;
        cumulativeValence[speakerId] += valence;
        timelineData[speakerId].push({ x: timestamp - startTime, y: cumulativeValence[speakerId] });
        if (timelineData[speakerId].length > MAX_TIMELINE) timelineData[speakerId].shift();

        var ids = Object.keys(timelineData);

        // Remove datasets no longer present
        for (var i = timelineChart.data.datasets.length - 1; i >= 0; i--) {
            if (ids.indexOf(timelineChart.data.datasets[i].label) === -1) {
                timelineChart.data.datasets.splice(i, 1);
            }
        }

        // Update or add datasets
        ids.forEach(function(id, idx) {
            var color = getColors()[idx % getColors().length];
            var points = timelineData[id];
            var pointRadii = points.map(function(_, pi) {
                return pi === points.length - 1 ? 5 : 2;
            });

            var existing = timelineChart.data.datasets.find(function(d) { return d.label === id; });
            if (existing) {
                existing.data = points;
                existing.pointRadius = pointRadii;
            } else {
                var ctx2d = timelineChart.ctx;
                timelineChart.data.datasets.push({
                    label: id,
                    data: points,
                    borderColor: color,
                    backgroundColor: ctx2d ? createGradient(ctx2d, color) : color + '20',
                    fill: true,
                    tension: 0.3,
                    pointRadius: pointRadii,
                    borderWidth: 2
                });
            }
        });
        timelineChart.update();
    };

    window.resetCharts = function() {
        if (radarChart) {
            radarChart.data.datasets = [];
            radarChart.update();
        }
        if (timelineChart) {
            timelineChart.data.datasets = [];
            timelineChart.update();
        }
        timelineData = {};
        cumulativeValence = {};
        startTime = null;
        gradientCache = {};
    };

    document.addEventListener('DOMContentLoaded', function() {
        initRadarChart();
        initTimelineChart();
    });
})();
