class ServerStatus {
  const ServerStatus({
    required this.status,
    required this.camera,
    required this.aiEngine,
    required this.source,
    required this.detail,
    required this.fps,
    required this.websocketClients,
    required this.latestEvent,
    required this.emergencyContactConfigured,
    required this.timestamp,
    this.faceDetected = false,
    this.eyeLandmarksAvailable = false,
    this.eyeSignal,
    this.ear,
    this.leftEar,
    this.rightEar,
    this.eyeClosureDuration = 0,
    this.eyeThreshold = 0.18,
    this.drowsinessDetected = false,
    this.drowsinessCount = 0,
    this.distractionDetected = false,
    this.distractionCount = 0,
    this.phoneDetected = false,
    this.phoneConfidence,
    this.headPose,
    this.detectionStatus = 'starting',
  });

  final String status;
  final String camera;
  final String aiEngine;
  final String source;
  final String detail;
  final double fps;
  final int websocketClients;
  final Map<String, dynamic>? latestEvent;
  final bool emergencyContactConfigured;
  final DateTime? timestamp;
  final bool faceDetected;
  final bool eyeLandmarksAvailable;
  final double? eyeSignal;
  final double? ear;
  final double? leftEar;
  final double? rightEar;
  final double eyeClosureDuration;
  final double eyeThreshold;
  final bool drowsinessDetected;
  final int drowsinessCount;
  final bool distractionDetected;
  final int distractionCount;
  final bool phoneDetected;
  final double? phoneConfidence;
  final Map<String, dynamic>? headPose;
  final String detectionStatus;

  bool get eyeSignalActive =>
      faceDetected && eyeLandmarksAvailable && ear != null;

  factory ServerStatus.fromJson(Map<String, dynamic> json) =>
      ServerStatus.fromMonitoringJson(
        json,
        timestamp: _dateTime(json['timestamp']),
      );

  factory ServerStatus.fromMonitoringJson(
    Map<String, dynamic> json, {
    ServerStatus? previous,
    required DateTime? timestamp,
  }) {
    final ear = json.containsKey('ear')
        ? _number(json['ear'])
        : json.containsKey('eye_signal')
            ? _number(json['eye_signal'])
            : previous?.ear;
    final eyeSignal = json.containsKey('eye_signal')
        ? _number(json['eye_signal'])
        : json.containsKey('ear')
            ? ear
            : previous?.eyeSignal;
    final headPose = json.containsKey('head_pose')
        ? _map(json['head_pose'])
        : previous?.headPose;

    return ServerStatus(
      status: _string(json['status'], previous?.status ?? 'unknown'),
      camera: json.containsKey('camera')
          ? _string(json['camera'], 'unknown')
          : json.containsKey('camera_active')
              ? (json['camera_active'] == true ? 'online' : 'offline')
              : previous?.camera ?? 'unknown',
      aiEngine: _string(json['ai_engine'], previous?.aiEngine ?? 'unknown'),
      source: _string(json['source'], previous?.source ?? '—'),
      detail: _string(json['detail'], previous?.detail ?? ''),
      fps: _number(json['fps']) ?? previous?.fps ?? 0,
      websocketClients: _integer(json['websocket_clients']) ??
          previous?.websocketClients ??
          0,
      latestEvent: json.containsKey('latest_event')
          ? _map(json['latest_event'])
          : previous?.latestEvent,
      emergencyContactConfigured:
          json['emergency_contact_configured'] == true ||
              (!json.containsKey('emergency_contact_configured') &&
                  (previous?.emergencyContactConfigured ?? false)),
      timestamp: timestamp,
      faceDetected: json.containsKey('face_detected')
          ? json['face_detected'] == true
          : previous?.faceDetected ?? false,
      eyeLandmarksAvailable: json.containsKey('eye_landmarks_available')
          ? json['eye_landmarks_available'] == true
          : previous?.eyeLandmarksAvailable ?? false,
      eyeSignal: eyeSignal,
      ear: ear,
      leftEar: json.containsKey('left_ear')
          ? _number(json['left_ear'])
          : previous?.leftEar,
      rightEar: json.containsKey('right_ear')
          ? _number(json['right_ear'])
          : previous?.rightEar,
      eyeClosureDuration: _number(json['eye_closure_duration']) ??
          previous?.eyeClosureDuration ??
          0,
      eyeThreshold: _number(json['eye_threshold']) ??
          _number(json['threshold']) ??
          previous?.eyeThreshold ??
          0.18,
      drowsinessDetected: json.containsKey('drowsiness_detected')
          ? json['drowsiness_detected'] == true
          : previous?.drowsinessDetected ?? false,
      drowsinessCount:
          _integer(json['drowsiness_count']) ?? previous?.drowsinessCount ?? 0,
      distractionDetected: json.containsKey('distraction_detected')
          ? json['distraction_detected'] == true
          : previous?.distractionDetected ?? false,
      distractionCount: _integer(json['distraction_count']) ??
          previous?.distractionCount ??
          0,
      phoneDetected: json.containsKey('phone_detected')
          ? json['phone_detected'] == true
          : previous?.phoneDetected ?? false,
      phoneConfidence: json.containsKey('phone_confidence')
          ? _number(json['phone_confidence'])
          : previous?.phoneConfidence,
      headPose: headPose,
      detectionStatus: _string(
        json['detection_status'],
        previous?.detectionStatus ?? 'starting',
      ),
    );
  }

  static DateTime? _dateTime(dynamic value) {
    if (value is! String || value.isEmpty) return null;
    return DateTime.tryParse(value);
  }

  static double? _number(dynamic value) =>
      value is num && value.isFinite ? value.toDouble() : null;

  static int? _integer(dynamic value) =>
      value is num && value.isFinite ? value.toInt() : null;

  static String _string(dynamic value, String fallback) =>
      value is String ? value : fallback;

  static Map<String, dynamic>? _map(dynamic value) =>
      value is Map ? Map<String, dynamic>.from(value) : null;
}
