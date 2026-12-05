import 'package:driver_drowsiness_dashboard/models/detection_event.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('parses persisted backend history records', () {
    final event = DetectionEvent.fromJson({
      'event_id': 'event-123',
      'event_type': 'Drowsiness',
      'event_description': 'Eyes remained closed for 2.10 seconds.',
      'timestamp': '2026-01-01T00:00:02Z',
      'eye_closure_duration': 2.1,
      'severity': 'moderate',
      'status': 'confirmed',
    });

    expect(event.eventId, 'event-123');
    expect(event.event, 'Drowsiness');
    expect(event.duration, 2.1);
    expect(event.severity, 'moderate');
    expect(event.status, 'confirmed');
    expect(event.confirmed, isTrue);
    expect(event.details, 'Eyes remained closed for 2.10 seconds.');
  });
}
