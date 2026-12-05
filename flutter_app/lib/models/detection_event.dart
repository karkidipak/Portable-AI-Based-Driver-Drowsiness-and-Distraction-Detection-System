class DetectionEvent {
  const DetectionEvent({
    required this.type,
    required this.event,
    required this.duration,
    required this.confirmed,
    required this.timestamp,
    this.details = '',
    this.eventId,
    this.severity = '',
    this.status = '',
  });

  final String type;
  final String event;
  final double duration;
  final bool confirmed;
  final DateTime timestamp;
  final String details;
  final String? eventId;
  final String severity;
  final String status;

  factory DetectionEvent.fromJson(Map<String, dynamic> json) => DetectionEvent(
        type: '${json['type'] ?? 'detection_event'}',
        event: '${json['event'] ?? json['event_type'] ?? 'Unknown event'}',
        duration: (json['duration'] as num?)?.toDouble() ??
            (json['eye_closure_duration'] as num?)?.toDouble() ??
            0,
        confirmed: json['confirmed'] == true || json['status'] == 'confirmed',
        timestamp: DateTime.tryParse('${json['timestamp'] ?? ''}')?.toLocal() ??
            DateTime.now(),
        details: '${json['details'] ?? json['event_description'] ?? ''}',
        eventId: json['event_id']?.toString(),
        severity: '${json['severity'] ?? ''}',
        status: '${json['status'] ?? ''}',
      );

  Map<String, dynamic> toJson() => {
        'type': type,
        'event': event,
        'duration': duration,
        'confirmed': confirmed,
        'timestamp': timestamp.toUtc().toIso8601String(),
        'details': details,
        'event_id': eventId,
        'severity': severity,
        'status': status,
      };
}
