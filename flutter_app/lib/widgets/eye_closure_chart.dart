import 'package:flutter/material.dart';

import '../models/detection_event.dart';
import '../models/eye_sample.dart';

class EyeClosureChart extends StatefulWidget {
  const EyeClosureChart({
    super.key,
    required this.samples,
    required this.events,
    required this.threshold,
  });

  final List<EyeSample> samples;
  final List<DetectionEvent> events;
  final double threshold;

  @override
  State<EyeClosureChart> createState() => _EyeClosureChartState();
}

class _EyeClosureChartState extends State<EyeClosureChart>
    with SingleTickerProviderStateMixin {
  late final AnimationController _clock;

  @override
  void initState() {
    super.initState();
    _clock = AnimationController(vsync: this, duration: const Duration(seconds: 1))
      ..repeat();
  }

  @override
  void dispose() {
    _clock.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
        animation: _clock,
        builder: (context, _) => CustomPaint(
          painter: EyeChartPainter(
            samples: widget.samples,
            events: widget.events,
            threshold: widget.threshold,
            now: DateTime.now(),
            gridColor: Theme.of(context).colorScheme.outlineVariant.withValues(alpha: .35),
            labelColor: Theme.of(context).colorScheme.onSurfaceVariant,
          ),
          child: const SizedBox(height: 220, width: double.infinity),
        ),
      );
}

class EyeChartPainter extends CustomPainter {
  EyeChartPainter({
    required this.samples,
    required this.events,
    required this.threshold,
    required this.now,
    required this.gridColor,
    required this.labelColor,
  });

  final List<EyeSample> samples;
  final List<DetectionEvent> events;
  final double threshold;
  final DateTime now;
  final Color gridColor;
  final Color labelColor;

  static const _maxEar = .45;
  static const _windowSeconds = 60.0;

  @override
  void paint(Canvas canvas, Size size) {
    const left = 38.0;
    const right = 10.0;
    const top = 12.0;
    const bottom = 24.0;
    final plot = Rect.fromLTRB(left, top, size.width - right, size.height - bottom);
    if (plot.width <= 0 || plot.height <= 0) return;

    final gridPaint = Paint()
      ..color = gridColor
      ..strokeWidth = 1;
    final labelStyle = TextStyle(color: labelColor, fontSize: 10);
    for (var i = 0; i <= 3; i++) {
      final y = plot.top + plot.height * i / 3;
      canvas.drawLine(Offset(plot.left, y), Offset(plot.right, y), gridPaint);
      final label = TextPainter(
        text: TextSpan(text: (_maxEar * (1 - i / 3)).toStringAsFixed(2), style: labelStyle),
        textDirection: TextDirection.ltr,
      )..layout();
      label.paint(canvas, Offset(0, y - label.height / 2));
    }
    for (var i = 0; i <= 4; i++) {
      final x = plot.left + plot.width * i / 4;
      canvas.drawLine(Offset(x, plot.top), Offset(x, plot.bottom), gridPaint);
      final label = TextPainter(
        text: TextSpan(text: '${60 - i * 15}s', style: labelStyle),
        textDirection: TextDirection.ltr,
      )..layout();
      label.paint(canvas, Offset(x - label.width / 2, plot.bottom + 5));
    }

    final alarmY = _y(threshold.clamp(0, _maxEar).toDouble(), plot);
    final dashPaint = Paint()
      ..color = const Color(0xFFFFB74D)
      ..strokeWidth = 1.5;
    var dashX = plot.left;
    while (dashX < plot.right) {
      canvas.drawLine(Offset(dashX, alarmY), Offset((dashX + 6).clamp(plot.left, plot.right).toDouble(), alarmY), dashPaint);
      dashX += 11;
    }

    for (final event in events) {
      final age = now.difference(event.timestamp).inMilliseconds / 1000.0;
      if (age < 0 || age > _windowSeconds) continue;
      final x = plot.right - (age / _windowSeconds) * plot.width;
      final isDistraction = event.event.toLowerCase().contains('distraction');
      final eventColor = isDistraction ? const Color(0xFFFFB74D) : const Color(0xFFFF5252);

      final markerPaint = Paint()
        ..color = eventColor.withValues(alpha: 0.5)
        ..strokeWidth = 1.5;
      canvas.drawLine(Offset(x, plot.top), Offset(x, plot.bottom), markerPaint);

      final circlePaint = Paint()..color = eventColor;
      canvas.drawCircle(Offset(x, plot.top + 4), 3.5, circlePaint);
    }

    final sorted = samples.toList()..sort((a, b) => a.time.compareTo(b.time));
    Offset? previous;
    EyeSample? previousSample;
    for (final sample in sorted) {
      final age = now.difference(sample.time).inMilliseconds / 1000.0;
      if (age < 0 || age > _windowSeconds || sample.ear == null) {
        previous = null;
        previousSample = null;
        continue;
      }
      final x = plot.right - (age / _windowSeconds) * plot.width;
      final point = Offset(x, _y(sample.ear!.clamp(0, _maxEar).toDouble(), plot));
      if (previous != null && previousSample != null) {
        final below = sample.ear! < sample.threshold ||
            previousSample.ear! < previousSample.threshold;
        final linePaint = Paint()
          ..color = below ? const Color(0xFFFF5252) : const Color(0xFF4DD0A8)
          ..strokeWidth = 2.5
          ..strokeCap = StrokeCap.round
          ..style = PaintingStyle.stroke;
        canvas.drawLine(previous, point, linePaint);
      }
      previous = point;
      previousSample = sample;
    }

    final thresholdLabel = TextPainter(
      text: TextSpan(
        text: 'THRESHOLD ${threshold.toStringAsFixed(2)}',
        style: const TextStyle(color: Color(0xFFFFB74D), fontSize: 9, fontWeight: FontWeight.w600),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    thresholdLabel.paint(canvas, Offset(plot.right - thresholdLabel.width, alarmY - 14));
  }

  double _y(double value, Rect plot) => plot.bottom - (value / _maxEar) * plot.height;

  @override
  bool shouldRepaint(covariant EyeChartPainter oldDelegate) =>
      oldDelegate.samples != samples ||
      oldDelegate.events != events ||
      oldDelegate.threshold != threshold ||
      oldDelegate.now != now ||
      oldDelegate.gridColor != gridColor;
}
