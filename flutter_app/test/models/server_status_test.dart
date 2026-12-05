import 'package:flutter_test/flutter_test.dart';

import 'package:driver_drowsiness_dashboard/models/server_status.dart';

void main() {
  group('ServerStatus monitoring values', () {
    test('preserves backend face loss and null EAR without old measurements',
        () {
      final previous = ServerStatus.fromJson({
        'timestamp': '2026-01-01T00:00:00Z',
        'face_detected': true,
        'eye_landmarks_available': true,
        'eye_signal': 0.139,
        'ear': 0.139,
        'drowsiness_count': 57,
        'distraction_count': 9,
      });

      final status = ServerStatus.fromMonitoringJson(
        {
          'timestamp': '2026-01-01T00:00:01Z',
          'face_detected': false,
          'eye_landmarks_available': false,
          'eye_signal': null,
          'ear': null,
        },
        previous: previous,
        timestamp: DateTime.parse('2026-01-01T00:00:01Z'),
      );

      expect(status.faceDetected, isFalse);
      expect(status.eyeLandmarksAvailable, isFalse);
      expect(status.ear, isNull);
      expect(status.eyeSignal, isNull);
      expect(status.eyeSignalActive, isFalse);
      expect(status.drowsinessCount, 57);
      expect(status.distractionCount, 9);
    });

    test('reports real detected face and numeric EAR as active eye signal', () {
      final status = ServerStatus.fromJson({
        'timestamp': '2026-01-01T00:00:02Z',
        'face_detected': true,
        'eye_landmarks_available': true,
        'eye_signal': 0.251,
        'ear': 0.251,
        'left_ear': 0.249,
        'right_ear': 0.253,
        'drowsiness_count': 57,
        'distraction_count': 9,
      });

      expect(status.faceDetected, isTrue);
      expect(status.eyeLandmarksAvailable, isTrue);
      expect(status.ear, 0.251);
      expect(status.eyeSignalActive, isTrue);
      expect(status.drowsinessCount, 57);
      expect(status.distractionCount, 9);
    });

    test('parses live phone detection state from the backend', () {
      final status = ServerStatus.fromJson({
        'timestamp': '2026-01-01T00:00:03Z',
        'phone_detected': true,
        'phone_confidence': 0.87,
      });

      expect(status.phoneDetected, isTrue);
      expect(status.phoneConfidence, 0.87);
    });
  });
}
