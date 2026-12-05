import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../models/detection_event.dart';
import '../providers/dashboard_provider.dart';

class HistoryScreen extends ConsumerWidget {
  const HistoryScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final history =
        ref.watch(dashboardProvider.select((state) => state.history));
    return Column(children: [
      Padding(
        padding: const EdgeInsets.fromLTRB(16, 10, 16, 12),
        child: Row(children: [
          Expanded(
              child: Text('${history.length} saved events',
                  style: Theme.of(context)
                      .textTheme
                      .bodyMedium
                      ?.copyWith(color: const Color(0xFF9AA5B5)))),
          IconButton(
            tooltip: 'Refresh saved history',
            onPressed: () =>
                ref.read(dashboardProvider.notifier).refreshHistory(),
            icon: const Icon(Icons.refresh),
          ),
        ]),
      ),
      Expanded(
        child: history.isEmpty
            ? const _EmptyHistory()
            : ListView.separated(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
                itemCount: history.length,
                separatorBuilder: (_, __) => const SizedBox(height: 9),
                itemBuilder: (context, index) =>
                    _EventTile(event: history[index]),
              ),
      ),
    ]);
  }
}

class _EmptyHistory extends StatelessWidget {
  const _EmptyHistory();
  @override
  Widget build(BuildContext context) => Center(
          child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          Icon(Icons.history,
              size: 48, color: Theme.of(context).colorScheme.outline),
          const SizedBox(height: 12),
          Text('No detection events yet',
              style: Theme.of(context).textTheme.titleMedium),
          const SizedBox(height: 5),
          Text('Persisted drowsiness events from the backend will appear here.',
              textAlign: TextAlign.center,
              style: Theme.of(context)
                  .textTheme
                  .bodySmall
                  ?.copyWith(color: const Color(0xFF9AA5B5))),
        ]),
      ));
}

class _EventTile extends StatelessWidget {
  const _EventTile({required this.event});
  final DetectionEvent event;

  @override
  Widget build(BuildContext context) {
    final color =
        event.confirmed ? const Color(0xFFFF5252) : const Color(0xFFFFB74D);
    final time =
        '${_two(event.timestamp.hour)}:${_two(event.timestamp.minute)}  ${_two(event.timestamp.day)}/${_two(event.timestamp.month)}/${event.timestamp.year}';
    return Material(
      color: Theme.of(context).colorScheme.surfaceContainer,
      borderRadius: BorderRadius.circular(16),
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: () => showModalBottomSheet<void>(
          context: context,
          showDragHandle: true,
          isScrollControlled: true,
          builder: (context) => _EventDetails(event: event),
        ),
        child: Padding(
          padding: const EdgeInsets.all(15),
          child: Row(children: [
            Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(
                    color: color.withValues(alpha: .14),
                    borderRadius: BorderRadius.circular(13)),
                child: Icon(
                    event.confirmed
                        ? Icons.warning_rounded
                        : Icons.visibility_off,
                    color: color)),
            const SizedBox(width: 12),
            Expanded(
                child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                  Text(event.event,
                      style: Theme.of(context)
                          .textTheme
                          .titleSmall
                          ?.copyWith(fontWeight: FontWeight.w700)),
                  const SizedBox(height: 4),
                  Text(time,
                      style: Theme.of(context)
                          .textTheme
                          .bodySmall
                          ?.copyWith(color: const Color(0xFF9AA5B5))),
                  if (event.severity.isNotEmpty)
                    Text(
                      '${event.severity[0].toUpperCase()}${event.severity.substring(1)} severity',
                      style: Theme.of(context).textTheme.bodySmall?.copyWith(
                            color: color,
                            fontSize: 11,
                          ),
                    ),
                ])),
            Column(crossAxisAlignment: CrossAxisAlignment.end, children: [
              Text('${event.duration.toStringAsFixed(1)}s',
                  style: Theme.of(context)
                      .textTheme
                      .titleSmall
                      ?.copyWith(fontWeight: FontWeight.w700)),
              Text(event.confirmed ? 'Confirmed' : 'Alert',
                  style: TextStyle(color: color, fontSize: 11)),
            ]),
          ]),
        ),
      ),
    );
  }
}

class _EventDetails extends StatelessWidget {
  const _EventDetails({required this.event});
  final DetectionEvent event;
  @override
  Widget build(BuildContext context) => SafeArea(
          child: Padding(
        padding: const EdgeInsets.fromLTRB(22, 8, 22, 28),
        child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(event.event,
                  style: Theme.of(context)
                      .textTheme
                      .headlineSmall
                      ?.copyWith(fontWeight: FontWeight.w700)),
              const SizedBox(height: 16),
              _DetailRow(label: 'Message type', value: event.type),
              _DetailRow(
                  label: 'Date and time',
                  value: event.timestamp.toLocal().toString()),
              _DetailRow(
                  label: 'Duration',
                  value: '${event.duration.toStringAsFixed(2)} seconds'),
              if (event.severity.isNotEmpty)
                _DetailRow(label: 'Severity', value: event.severity),
              _DetailRow(
                  label: 'Status',
                  value: event.status.isNotEmpty
                      ? event.status
                      : (event.confirmed ? 'confirmed' : 'alert')),
              if (event.details.isNotEmpty)
                _DetailRow(label: 'Details', value: event.details),
            ]),
      ));
}

class _DetailRow extends StatelessWidget {
  const _DetailRow({required this.label, required this.value});
  final String label;
  final String value;
  @override
  Widget build(BuildContext context) => Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
        SizedBox(
            width: 112,
            child: Text(label,
                style: Theme.of(context)
                    .textTheme
                    .bodySmall
                    ?.copyWith(color: const Color(0xFF9AA5B5)))),
        Expanded(
            child: Text(value, style: Theme.of(context).textTheme.bodyMedium)),
      ]));
}

String _two(int value) => value.toString().padLeft(2, '0');
