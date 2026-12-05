import 'package:flutter/material.dart';

class AppIconImage extends StatelessWidget {
  const AppIconImage({
    super.key,
    this.size = 34.0,
    this.color = const Color(0xFF4DD0A8),
    this.backgroundColor,
    this.borderRadius = 11.0,
  });

  final double size;
  final Color color;
  final Color? backgroundColor;
  final double borderRadius;

  @override
  Widget build(BuildContext context) {
    final bgColor = backgroundColor ?? color.withValues(alpha: 0.15);
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: bgColor,
        borderRadius: BorderRadius.circular(borderRadius),
        border: Border.all(color: color.withValues(alpha: 0.35), width: 1.2),
        boxShadow: [
          BoxShadow(
            color: color.withValues(alpha: 0.15),
            blurRadius: 6,
            spreadRadius: 0,
            offset: const Offset(0, 2),
          ),
        ],
      ),
      child: Center(
        child: CustomPaint(
          size: Size(size * 0.62, size * 0.62),
          painter: _AppIconPainter(color: color),
        ),
      ),
    );
  }
}

class _AppIconPainter extends CustomPainter {
  const _AppIconPainter({required this.color});
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = size.width * 0.085
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    final fillPaint = Paint()
      ..color = color
      ..style = PaintingStyle.fill;

    final w = size.width;
    final h = size.height;

    // Draw Shield contour
    final shieldPath = Path()
      ..moveTo(w * 0.5, h * 0.05)
      ..cubicTo(w * 0.85, h * 0.05, w * 0.95, h * 0.25, w * 0.95, h * 0.5)
      ..cubicTo(w * 0.95, h * 0.8, w * 0.5, h * 0.98, w * 0.5, h * 0.98)
      ..cubicTo(w * 0.5, h * 0.98, w * 0.05, h * 0.8, w * 0.05, h * 0.5)
      ..cubicTo(w * 0.05, h * 0.25, w * 0.15, h * 0.05, w * 0.5, h * 0.05)
      ..close();
    canvas.drawPath(shieldPath, paint);

    // Draw Eye shape in center of shield
    final eyePath = Path()
      ..moveTo(w * 0.25, h * 0.5)
      ..quadraticBezierTo(w * 0.5, h * 0.32, w * 0.75, h * 0.5)
      ..quadraticBezierTo(w * 0.5, h * 0.68, w * 0.25, h * 0.5)
      ..close();
    canvas.drawPath(eyePath, paint);

    // Draw Pupil dot inside eye
    canvas.drawCircle(Offset(w * 0.5, h * 0.5), size.width * 0.09, fillPaint);
  }

  @override
  bool shouldRepaint(covariant _AppIconPainter oldDelegate) => oldDelegate.color != color;
}
