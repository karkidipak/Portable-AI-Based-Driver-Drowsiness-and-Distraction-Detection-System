import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../models/detection_event.dart';
import '../providers/dashboard_provider.dart';
import '../widgets/app_icon_image.dart';
import '../widgets/eye_closure_chart.dart';

class DashboardScreen extends ConsumerWidget {
  const DashboardScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final state = ref.watch(dashboardProvider);
    final status = state.serverStatus;

    final connectionColor = switch (state.connection) {
      ConnectionStatus.connected => const Color(0xFF4DD0A8),
      ConnectionStatus.searching => const Color(0xFF64B5F6),
      ConnectionStatus.reconnecting => const Color(0xFFFFB74D),
      ConnectionStatus.offline => const Color(0xFFFF6B6B),
    };

    final connectionLabel = switch (state.connection) {
      ConnectionStatus.connected => 'Connected',
      ConnectionStatus.searching => 'Searching mDNS',
      ConnectionStatus.reconnecting => 'Reconnecting',
      ConnectionStatus.offline => 'Offline',
    };

    final isDrowsy = state.currentState == 'Drowsy';
    final isPhoneDetected = state.currentState == 'Phone Detected';
    final isDistracted = state.currentState == 'Distracted';
    final isWarning = state.currentState == 'Warning';

    final stateColor = isDrowsy
        ? const Color(0xFFFF5252)
        : isPhoneDetected || isDistracted || isWarning
            ? const Color(0xFFFFB74D)
            : const Color(0xFF4DD0A8);

    final String statusText = isDrowsy
        ? 'Drowsiness event detected! Driver appears sleepy.'
        : isPhoneDetected
            ? 'YOLO detected a phone object; this does not confirm phone use.'
            : isDistracted
                ? 'Distraction detected! Driver is looking away.'
                : isWarning
                    ? 'Eye closure is below configured EAR threshold.'
                    : !state.faceDetected
                        ? 'Face Not Detected. No driver monitoring measurements are available.'
                        : !state.eyeLandmarksAvailable
                            ? 'Face detected, but eyes are not tracked.'
                            : !state.eyeSignalActive
                                ? 'Eye signal is inactive; no valid EAR measurement is available.'
                                : 'Eyes open & face detected. Monitoring is active.';

    return RefreshIndicator(
      onRefresh: () async {
        await ref.read(dashboardProvider.notifier).refresh();
      },
      child: ListView(
        padding: const EdgeInsets.fromLTRB(16, 8, 16, 28),
        children: [
          Row(
            children: [
              _StatusChip(label: connectionLabel, color: connectionColor),
              const Spacer(),
              Text('REAL-TIME MONITOR',
                  style: Theme.of(context)
                      .textTheme
                      .labelSmall
                      ?.copyWith(letterSpacing: 1.2)),
            ],
          ),
          const SizedBox(height: 14),

          // 1. LIVE EVENT COUNTERS
          Row(
            children: [
              Expanded(
                child: _CounterCard(
                  title: 'Drowsiness Events',
                  count: state.drowsinessCount,
                  color: const Color(0xFFFF5252),
                  icon: Icons.hotel_rounded,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _CounterCard(
                  title: 'Distraction Events',
                  count: state.distractionCount,
                  color: const Color(0xFFFFB74D),
                  icon: Icons.visibility_off_rounded,
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),

          // 2. DRIVER STATE BANNER
          Container(
            padding: const EdgeInsets.all(20),
            decoration: BoxDecoration(
              borderRadius: BorderRadius.circular(24),
              gradient: LinearGradient(
                colors: [
                  stateColor.withValues(alpha: .22),
                  Theme.of(context).colorScheme.surfaceContainerHighest
                ],
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
              ),
              border: Border.all(color: stateColor.withValues(alpha: .55)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    AppIconImage(size: 32, color: stateColor),
                    const SizedBox(width: 10),
                    Text('DRIVER STATE',
                        style: Theme.of(context)
                            .textTheme
                            .labelLarge
                            ?.copyWith(letterSpacing: 1.3)),
                  ],
                ),
                const SizedBox(height: 12),
                Text(
                  state.currentState,
                  style: Theme.of(context).textTheme.headlineLarge?.copyWith(
                        fontWeight: FontWeight.w800,
                        color: stateColor,
                      ),
                ),
                const SizedBox(height: 5),
                Text(
                  statusText,
                  style: Theme.of(context).textTheme.bodyMedium,
                ),
                const SizedBox(height: 16),
                Row(
                  children: [
                    _Metric(
                        label: 'EAR',
                        value: state.latestEar?.toStringAsFixed(3) ?? '--'),
                    const SizedBox(width: 20),
                    _Metric(
                        label: 'THRESHOLD',
                        value: state.latestThreshold.toStringAsFixed(3)),
                    const SizedBox(width: 20),
                    _Metric(
                      label: 'FACE',
                      value: state.faceDetected ? 'Detected' : 'Not Detected',
                      color: state.faceDetected
                          ? const Color(0xFF4DD0A8)
                          : const Color(0xFFFFB74D),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                _Metric(
                  label: 'EYE LANDMARKS',
                  value: state.eyeLandmarksAvailable
                      ? 'Tracked'
                      : 'Eyes Not Tracked',
                ),
              ],
            ),
          ),
          const SizedBox(height: 14),

          // 3. SYSTEM & DETECTION STATUS GRID
          Row(
            children: [
              Expanded(
                child: _InfoCard(
                  title: 'Camera',
                  value: status?.camera ?? '—',
                  icon: Icons.camera_alt_outlined,
                  good: status?.camera.toLowerCase() == 'online',
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _InfoCard(
                  title: 'AI Engine',
                  value: status?.aiEngine ?? '—',
                  icon: Icons.memory,
                  good: status?.aiEngine.toLowerCase() == 'ready',
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: _InfoCard(
                  title: 'FPS',
                  value: status == null
                      ? '—'
                      : '${status.fps.toStringAsFixed(1)} FPS',
                  icon: Icons.speed,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _InfoCard(
                  title: 'Eye Signal',
                  value: state.eyeSignalActive ? 'Active' : 'Inactive',
                  icon: Icons.graphic_eq,
                  good: state.eyeSignalActive,
                ),
              ),
            ],
          ),
          if (state.statusError.isNotEmpty) ...[
            const SizedBox(height: 10),
            _InlineMessage(
                text: state.statusError,
                icon: Icons.cloud_off,
                color: const Color(0xFFFFB74D)),
          ],
          const SizedBox(height: 22.0),

          // 4. LIVE LINE GRAPH WITH DETECTION EVENTS
          Row(
            children: [
              Expanded(
                child: Text(
                  'Eye closure & Event timeline · 60s',
                  style: Theme.of(context)
                      .textTheme
                      .titleMedium
                      ?.copyWith(fontWeight: FontWeight.w700),
                ),
              ),
              const Text('2 Hz',
                  style:
                      TextStyle(color: Color(0xFF9AA5B5), fontSize: 12)),
            ],
          ),
          const SizedBox(height: 10),
          Container(
            padding: const EdgeInsets.fromLTRB(8, 12, 8, 8),
            decoration: BoxDecoration(
                color: Theme.of(context).colorScheme.surfaceContainer,
                borderRadius: BorderRadius.circular(20)),
            child: EyeClosureChart(
              samples: state.samples,
              events: state.history,
              threshold: state.latestThreshold,
            ),
          ),
          const SizedBox(height: 10),
          const Row(
            children: [
              _LegendDot(color: Color(0xFF4DD0A8), label: 'Normal EAR'),
              SizedBox(width: 12),
              _LegendDot(color: Color(0xFFFF5252), label: 'Low EAR'),
              SizedBox(width: 12),
              _LegendDot(color: Color(0xFFFF5252), label: 'Drowsiness'),
              SizedBox(width: 12),
              _LegendDot(color: Color(0xFFFFB74D), label: 'Distraction'),
            ],
          ),
          const SizedBox(height: 22),

          // 5. RECENT DETECTION EVENTS
          Row(
            children: [
              Expanded(
                child: Text(
                  'Recent Detection Events',
                  style: Theme.of(context).textTheme.titleMedium,
                ),
              ),
              if (state.history.isNotEmpty)
                TextButton(
                  onPressed: () => ref.read(dashboardProvider.notifier).resetCounters(),
                  child: const Text('Reset Session'),
                ),
            ],
          ),
          const SizedBox(height: 8),
          if (state.history.isEmpty)
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: Theme.of(context).colorScheme.surfaceContainer,
                borderRadius: BorderRadius.circular(16),
              ),
              child: Text(
                'No detection events in this session. Monitoring active...',
                style: Theme.of(context)
                    .textTheme
                    .bodySmall
                    ?.copyWith(color: const Color(0xFF9AA5B5)),
              ),
            )
          else
            ...state.history.take(5).map((e) => Padding(
                  padding: EdgeInsets.only(bottom: 8),
                  child: _EventItem(event: e),
                )),
          const SizedBox(height: 14),

          // BACKEND INFO FOOTER
          Row(
            children: [
              Expanded(
                  child: Text('Backend host',
                      style: Theme.of(context)
                          .textTheme
                          .titleSmall
                          ?.copyWith(fontWeight: FontWeight.w700))),
              Text(state.host,
                  style: Theme.of(context)
                      .textTheme
                      .bodySmall
                      ?.copyWith(color: const Color(0xFF9AA5B5))),
            ],
          ),
        ],
      ),
    );
  }
}

class _CounterCard extends StatelessWidget {
  const _CounterCard({
    required this.title,
    required this.count,
    required this.color,
    required this.icon,
  });

  final String title;
  final int count;
  final Color color;
  final IconData icon;

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: Theme.of(context).colorScheme.surfaceContainer,
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: color.withValues(alpha: 0.3)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(icon, color: color, size: 20),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    title,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: Theme.of(context)
                        .textTheme
                        .labelMedium
                        ?.copyWith(color: const Color(0xFF9AA5B5)),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Text(
              '$count',
              style: Theme.of(context).textTheme.headlineMedium?.copyWith(
                    fontWeight: FontWeight.w800,
                    color: color,
                  ),
            ),
          ],
        ),
      );
}

class _StatusChip extends StatelessWidget {
  const _StatusChip({required this.label, required this.color});
  final String label;
  final Color color;
  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
        decoration: BoxDecoration(
            color: color.withValues(alpha: 0.13),
            borderRadius: BorderRadius.circular(30),
            border: Border.all(color: color.withValues(alpha: 0.4))),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          Container(
              width: 7,
              height: 7,
              decoration: BoxDecoration(color: color, shape: BoxShape.circle)),
          const SizedBox(width: 7),
          Text(label,
              style: TextStyle(
                  color: color, fontSize: 12, fontWeight: FontWeight.w700)),
        ]),
      );
}

class _Metric extends StatelessWidget {
  const _Metric({required this.label, required this.value, this.color});
  final String label;
  final String value;
  final Color? color;
  @override
  Widget build(BuildContext context) =>
      Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text(label,
            style: Theme.of(context)
                .textTheme
                .labelSmall
                ?.copyWith(color: const Color(0xFF9AA5B5))),
        const SizedBox(height: 3),
        Text(value,
            style: Theme.of(context)
                .textTheme
                .titleSmall
                ?.copyWith(fontWeight: FontWeight.w700, color: color)),
      ]);
}

class _InfoCard extends StatelessWidget {
  const _InfoCard(
      {required this.title,
      required this.value,
      required this.icon,
      this.good});
  final String title;
  final String value;
  final IconData icon;
  final bool? good;
  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
            color: Theme.of(context).colorScheme.surfaceContainer,
            borderRadius: BorderRadius.circular(17)),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Icon(icon, size: 17, color: const Color(0xFF9AA5B5)),
            const SizedBox(width: 7),
            Text(title, style: Theme.of(context).textTheme.labelMedium)
          ]),
          const SizedBox(height: 9),
          Text(value,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.titleLarge?.copyWith(
                  fontWeight: FontWeight.w700,
                  color: good == null
                      ? null
                      : good!
                          ? const Color(0xFF4DD0A8)
                          : const Color(0xFFFFB74D))),
        ]),
      );
}

class _EventItem extends StatelessWidget {
  const _EventItem({required this.event});
  final DetectionEvent event;

  @override
  Widget build(BuildContext context) {
    final isDistraction = event.event.toLowerCase().contains('distraction');
    final color =
        isDistraction ? const Color(0xFFFFB74D) : const Color(0xFFFF5252);
    final timeStr =
        '${event.timestamp.hour.toString().padLeft(2, '0')}:${event.timestamp.minute.toString().padLeft(2, '0')}:${event.timestamp.second.toString().padLeft(2, '0')}';

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: Theme.of(context).colorScheme.surfaceContainer,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        children: [
          Icon(isDistraction ? Icons.visibility_off : Icons.warning_rounded,
              color: color, size: 20),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(event.event,
                    style: const TextStyle(
                        fontWeight: FontWeight.w700, fontSize: 13)),
                Text(timeStr,
                    style: const TextStyle(
                        color: Color(0xFF9AA5B5), fontSize: 11)),
              ],
            ),
          ),
          Text('${event.duration.toStringAsFixed(1)}s',
              style: TextStyle(
                  color: color, fontWeight: FontWeight.w700, fontSize: 13)),
        ],
      ),
    );
  }
}

class _LegendDot extends StatelessWidget {
  const _LegendDot({required this.color, required this.label});
  final Color color;
  final String label;
  @override
  Widget build(BuildContext context) =>
      Row(mainAxisSize: MainAxisSize.min, children: [
        Container(
            width: 7,
            height: 7,
            decoration: BoxDecoration(color: color, shape: BoxShape.circle)),
        const SizedBox(width: 5),
        Text(label, style: Theme.of(context).textTheme.labelSmall),
      ]);
}

class _InlineMessage extends StatelessWidget {
  const _InlineMessage(
      {required this.text, required this.icon, required this.color});
  final String text;
  final IconData icon;
  final Color color;
  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
            color: color.withValues(alpha: .10),
            borderRadius: BorderRadius.circular(12)),
        child: Row(children: [
          Icon(icon, color: color, size: 18),
          const SizedBox(width: 9),
          Expanded(
              child: Text(text, style: TextStyle(color: color, fontSize: 12)))
        ]),
      );
}
