import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import '../models/detection_event.dart';
import '../models/eye_sample.dart';
import '../models/server_status.dart';
import '../services/api_service.dart';
import '../services/discovery_service.dart';
import '../services/local_storage_service.dart';
import '../services/websocket_service.dart';

enum ConnectionStatus { connected, searching, reconnecting, offline }

class DashboardState {
  const DashboardState({
    this.host = '172.30.1.68:8000',
    this.autoDiscovery = true,
    this.isSearching = false,
    this.discoveredHost,
    this.connection = ConnectionStatus.offline,
    this.serverStatus,
    this.statusError = '',
    this.history = const [],
    this.samples = const [],
    this.phoneNumber = '',
    this.emergencyEnabled = false,
    this.savingContact = false,
    this.contactMessage = '',
    this.loading = true,
  });

  final String host;
  final bool autoDiscovery;
  final bool isSearching;
  final String? discoveredHost;
  final ConnectionStatus connection;
  final ServerStatus? serverStatus;
  final String statusError;
  final List<DetectionEvent> history;
  final List<EyeSample> samples;
  final String phoneNumber;
  final bool emergencyEnabled;
  final bool savingContact;
  final String contactMessage;
  final bool loading;

  String get currentState {
    final monitoring = serverStatus;
    if (monitoring?.drowsinessDetected == true) return 'Drowsy';
    if (monitoring?.phoneDetected == true) return 'Phone Detected';
    if (monitoring?.distractionDetected == true) return 'Distracted';
    if (monitoring?.detectionStatus == 'eyes_unavailable') return 'Warning';
    return 'Alert';
  }

  double? get latestEar => serverStatus?.ear;
  double get latestThreshold => serverStatus?.eyeThreshold ?? 0.18;
  bool get faceDetected => serverStatus?.faceDetected ?? false;
  bool get eyeLandmarksAvailable =>
      serverStatus?.eyeLandmarksAvailable ?? false;
  bool get eyeSignalActive => serverStatus?.eyeSignalActive ?? false;
  int get drowsinessCount => serverStatus?.drowsinessCount ?? 0;
  int get distractionCount => serverStatus?.distractionCount ?? 0;
  bool get phoneDetected => serverStatus?.phoneDetected ?? false;

  DashboardState copyWith({
    String? host,
    bool? autoDiscovery,
    bool? isSearching,
    String? discoveredHost,
    bool clearDiscoveredHost = false,
    ConnectionStatus? connection,
    ServerStatus? serverStatus,
    String? statusError,
    bool clearStatusError = false,
    bool clearServerStatus = false,
    List<DetectionEvent>? history,
    List<EyeSample>? samples,
    String? phoneNumber,
    bool? emergencyEnabled,
    bool? savingContact,
    String? contactMessage,
    bool? loading,
  }) =>
      DashboardState(
        host: host ?? this.host,
        autoDiscovery: autoDiscovery ?? this.autoDiscovery,
        isSearching: isSearching ?? this.isSearching,
        discoveredHost: clearDiscoveredHost
            ? null
            : (discoveredHost ?? this.discoveredHost),
        connection: connection ?? this.connection,
        serverStatus:
            clearServerStatus ? null : (serverStatus ?? this.serverStatus),
        statusError: clearStatusError ? '' : (statusError ?? this.statusError),
        history: history ?? this.history,
        samples: samples ?? this.samples,
        phoneNumber: phoneNumber ?? this.phoneNumber,
        emergencyEnabled: emergencyEnabled ?? this.emergencyEnabled,
        savingContact: savingContact ?? this.savingContact,
        contactMessage: contactMessage ?? this.contactMessage,
        loading: loading ?? this.loading,
      );
}

final dashboardProvider =
    StateNotifierProvider<DashboardController, DashboardState>((ref) {
  final controller = DashboardController();
  ref.onDispose(controller.dispose);
  return controller;
});

class DashboardController extends StateNotifier<DashboardState> {
  DashboardController()
      : super(DashboardState(
          host: LocalStorageService.defaultHost,
          autoDiscovery: !kIsWeb,
        )) {
    _initialize();
  }

  final _storage = LocalStorageService();
  final _socketService = WebSocketService();
  final _discoveryService = DiscoveryService();
  Timer? _pollTimer;
  Timer? _reconnectTimer;
  WebSocketChannel? _channel;
  StreamSubscription<dynamic>? _socketSubscription;
  bool _disposed = false;
  int _retrySeconds = 1;

  Future<void> _initialize() async {
    try {
      final values = await Future.wait([
        _storage.loadHost(),
        _storage.loadAutoDiscovery(),
      ]);
      if (_disposed) return;
      final host = values[0] as String;
      final autoDiscovery = values[1] as bool;

      debugPrint(
          '[DashboardController] Initializing (kIsWeb=$kIsWeb, host=$host, autoDiscovery=$autoDiscovery)');

      state = state.copyWith(
        host: host,
        autoDiscovery: autoDiscovery,
        loading: false,
      );

      _pollTimer =
          Timer.periodic(const Duration(seconds: 2), (_) => _pollStatus());

      if (kIsWeb) {
        debugPrint(
            '[DashboardController] Running on Web (Chrome). Bypassing mDNS discovery and connecting to $host');
        await _connectToHost(host);
      } else if (autoDiscovery) {
        await _performDiscoveryAndConnect();
      } else {
        await _connectToHost(host);
      }
    } catch (error) {
      if (_disposed) return;
      debugPrint('[DashboardController] Initialization error: $error');
      state =
          state.copyWith(loading: false, statusError: _friendlyError(error));
      _connectSocket();
    }
  }

  ApiService get _api => ApiService(state.host);

  Future<void> _performDiscoveryAndConnect() async {
    if (kIsWeb) {
      debugPrint(
          '[DashboardController] Bypassing discovery on Web. Connecting to ${state.host}');
      await _connectToHost(state.host);
      return;
    }

    state = state.copyWith(
      connection: ConnectionStatus.searching,
      isSearching: true,
      clearStatusError: true,
    );
    debugPrint('[DashboardController] Performing mDNS discovery...');
    final discovered = await _discoveryService.discoverServer();
    if (_disposed) return;

    if (discovered != null) {
      debugPrint(
          '[DashboardController] mDNS Discovered backend at $discovered');
      await _storage.saveHost(discovered);
      state = state.copyWith(
        host: discovered,
        discoveredHost: discovered,
        isSearching: false,
      );
    } else {
      debugPrint(
          '[DashboardController] mDNS discovery failed/timed out. Using fallback host: ${state.host}');
      state = state.copyWith(
        isSearching: false,
        statusError:
            'mDNS discovery timed out. Using fallback address ${state.host}.',
      );
    }
    await _connectToHost(state.host);
  }

  Future<bool> discoverServerOnDemand() async {
    if (kIsWeb) {
      debugPrint(
          '[DashboardController] On-demand discovery requested on Web (disabled).');
      state = state.copyWith(
        statusError:
            'mDNS discovery is not supported on Flutter Web. Connected to ${state.host}.',
      );
      return false;
    }

    _reconnectTimer?.cancel();
    await _socketSubscription?.cancel();
    _socketSubscription = null;
    await _channel?.sink.close();
    _channel = null;

    state = state.copyWith(
      connection: ConnectionStatus.searching,
      isSearching: true,
      clearStatusError: true,
    );

    final discovered = await _discoveryService.discoverServer(
        timeout: const Duration(seconds: 5));
    if (_disposed) return false;

    if (discovered != null) {
      debugPrint(
          '[DashboardController] On-demand discovery found server: $discovered');
      await _storage.saveHost(discovered);
      state = state.copyWith(
        host: discovered,
        discoveredHost: discovered,
        isSearching: false,
      );
      await _connectToHost(discovered);
      return true;
    } else {
      debugPrint(
          '[DashboardController] On-demand discovery failed. Using ${state.host}');
      state = state.copyWith(
        isSearching: false,
        statusError: 'mDNS backend discovery failed. Using ${state.host}.',
      );
      await _connectToHost(state.host);
      return false;
    }
  }

  Future<void> setAutoDiscovery(bool enabled) async {
    if (kIsWeb) return;
    await _storage.saveAutoDiscovery(enabled);
    if (_disposed) return;
    state = state.copyWith(autoDiscovery: enabled);
    if (enabled) {
      await discoverServerOnDemand();
    }
  }

  Future<void> _connectToHost(String targetHost) async {
    debugPrint('[DashboardController] Connecting to host: $targetHost');
    _reconnectTimer?.cancel();
    await _socketSubscription?.cancel();
    _socketSubscription = null;
    await _channel?.sink.close();
    _channel = null;

    state = state.copyWith(
      host: targetHost,
      connection: ConnectionStatus.reconnecting,
      clearServerStatus: true,
      clearStatusError: true,
      samples: [],
      history: [],
    );
    _retrySeconds = 1;
    await _pollStatus();
    await _loadMonitoringHistory();
    await _loadContact();
    _connectSocket();
  }

  Future<void> _pollStatus() async {
    try {
      final result = await _api.fetchStatus();
      if (_disposed) return;
      if (!_isNewer(result.timestamp, state.serverStatus?.timestamp)) return;
      state = state.copyWith(serverStatus: result, clearStatusError: true);
      _appendSample(result, result.timestamp);
    } catch (error) {
      if (_disposed) return;
      if (state.connection != ConnectionStatus.searching) {
        state = state.copyWith(statusError: _friendlyError(error));
      }
    }
  }

  Future<void> _loadContact() async {
    try {
      final contact = await _api.fetchEmergencyContact();
      if (_disposed) return;
      state = state.copyWith(
        phoneNumber: '${contact['phone_number'] ?? ''}',
        emergencyEnabled: contact['enabled'] == true,
      );
    } catch (_) {
      // Contact settings remain editable even if the server is temporarily offline.
    }
  }

  Future<void> _loadMonitoringHistory() async {
    try {
      final records = await _api.fetchHistory();
      final savedEvents = await _api.fetchSavedEvents();
      if (_disposed) return;
      final cutoff =
          DateTime.now().toUtc().subtract(const Duration(seconds: 60));
      final samples = <EyeSample>[];
      final events = <DetectionEvent>[];
      for (final record in records) {
        final timestamp = _parseTimestamp(record['timestamp']);
        if (timestamp == null) continue;
        if (record['type'] == 'detection_alert' ||
            record['type'] == 'detection_confirmed') {
          events.add(DetectionEvent.fromJson(record));
        } else if (record['type'] == 'eye_signal' ||
            record['type'] == 'monitoring_update') {
          if (timestamp.isBefore(cutoff)) continue;
          samples.add(EyeSample(
            time: timestamp.toLocal(),
            ear: _finiteNumber(record['ear'] ?? record['eye_signal']),
            threshold:
                _finiteNumber(record['eye_threshold'] ?? record['threshold']) ??
                    state.serverStatus?.eyeThreshold ??
                    0.18,
          ));
        }
      }
      events.addAll(savedEvents.map(DetectionEvent.fromJson));
      samples.sort((a, b) => a.time.compareTo(b.time));
      events.sort((a, b) => a.timestamp.compareTo(b.timestamp));
      final mergedSamples = <int, EyeSample>{
        for (final sample in samples)
          sample.time.millisecondsSinceEpoch: sample,
        for (final sample in state.samples)
          sample.time.millisecondsSinceEpoch: sample,
      }.values.toList()
        ..sort((a, b) => a.time.compareTo(b.time));
      final mergedEvents = <String, DetectionEvent>{
        for (final event in events)
          (event.eventId ??
                  '${event.timestamp.millisecondsSinceEpoch}:${event.event}'):
              event,
        for (final event in state.history)
          (event.eventId ??
                  '${event.timestamp.millisecondsSinceEpoch}:${event.event}'):
              event,
      }.values.toList()
        ..sort((a, b) => b.timestamp.compareTo(a.timestamp));
      state = state.copyWith(
        samples: mergedSamples,
        history: mergedEvents.take(100).toList(),
      );
    } catch (error) {
      if (_disposed) return;
      debugPrint(
          '[DashboardController] Monitoring history load failed: $error');
      state = state.copyWith(statusError: _friendlyError(error));
    }
  }

  Future<void> refresh() async {
    if (!kIsWeb && state.autoDiscovery) {
      await discoverServerOnDemand();
    } else {
      await _pollStatus();
      await _loadMonitoringHistory();
      await _loadContact();
    }
  }

  Future<void> refreshHistory() => _loadMonitoringHistory();

  void setEmergencyEnabled(bool enabled) {
    state = state.copyWith(emergencyEnabled: enabled, contactMessage: '');
  }

  Future<void> updateHost(String value) async {
    final host = value.trim();
    if (host.isEmpty) return;
    await _storage.saveHost(host);
    if (_disposed) return;
    state = state.copyWith(clearDiscoveredHost: true);
    await _connectToHost(host);
  }

  Future<void> saveEmergencyContact(String phone, bool enabled) async {
    state = state.copyWith(savingContact: true, contactMessage: '');
    try {
      await _api.saveEmergencyContact(
          phoneNumber: phone.trim(), enabled: enabled);
      if (_disposed) return;
      state = state.copyWith(
        phoneNumber: phone.trim(),
        emergencyEnabled: enabled,
        savingContact: false,
        contactMessage: 'Emergency contact saved on the server.',
      );
    } catch (error) {
      if (_disposed) return;
      state = state.copyWith(
        savingContact: false,
        contactMessage: _friendlyError(error),
      );
    }
  }

  Future<void> clearHistory() async {
    state = state.copyWith(history: []);
  }

  void resetCounters() {
    state = state.copyWith(history: []);
  }

  void _connectSocket() {
    if (_disposed) return;
    _reconnectTimer?.cancel();

    _socketSubscription?.cancel();
    _socketSubscription = null;
    _channel?.sink.close();
    _channel = null;

    if (state.connection != ConnectionStatus.searching) {
      state = state.copyWith(connection: ConnectionStatus.reconnecting);
    }

    final wsUrl = _socketService.buildUrl(state.host);
    debugPrint('[DashboardController] Opening WebSocket connection to $wsUrl');

    try {
      final channel = _socketService.connect(state.host);
      _channel = channel;
      channel.ready.timeout(const Duration(seconds: 5)).then((_) {
        if (_disposed || _channel != channel) return;
        debugPrint(
            '[DashboardController] WebSocket connected to ${state.host}');
        _retrySeconds = 1;
        state = state.copyWith(connection: ConnectionStatus.connected);
      }).catchError((Object error) {
        debugPrint(
            '[DashboardController] WebSocket connection ready error: $error');
        if (!_disposed && _channel == channel) _scheduleReconnect();
      });

      _socketSubscription = channel.stream.listen(
        _handleSocketMessage,
        onError: (Object error) {
          debugPrint('[DashboardController] WebSocket stream error: $error');
          _scheduleReconnect();
        },
        onDone: () {
          debugPrint(
              '[DashboardController] WebSocket stream done/disconnected.');
          _scheduleReconnect();
        },
        cancelOnError: true,
      );
    } catch (e) {
      debugPrint(
          '[DashboardController] Exception initializing WebSocket channel: $e');
      _scheduleReconnect();
    }
  }

  void _scheduleReconnect() {
    if (_disposed || _reconnectTimer?.isActive == true) return;
    final status = _retrySeconds >= 8
        ? ConnectionStatus.offline
        : ConnectionStatus.reconnecting;
    state = state.copyWith(connection: status);

    _socketSubscription?.cancel();
    _socketSubscription = null;
    _channel?.sink.close();
    _channel = null;

    final wait = _retrySeconds;
    debugPrint(
        '[DashboardController] Scheduling reconnect in ${wait}s (ConnectionStatus: $status)');
    _retrySeconds = (_retrySeconds * 2).clamp(1, 30).toInt();
    _reconnectTimer = Timer(Duration(seconds: wait), _connectSocket);
  }

  void _handleSocketMessage(dynamic raw) {
    if (raw is! String) return;
    try {
      final message = jsonDecode(raw) as Map<String, dynamic>;
      final type = '${message['type'] ?? ''}';
      if (type == 'ping') {
        debugPrint('[WebSocket] Received ping');
        return;
      }

      if (type == 'detection_alert' || type == 'detection_confirmed') {
        debugPrint(
            '[WebSocket] Received detection event ($type): ${message['event']}');
        final event = DetectionEvent.fromJson(message);
        final isDuplicate = state.history.any((item) {
          if (event.eventId != null) return item.eventId == event.eventId;
          return item.timestamp.millisecondsSinceEpoch ==
                  event.timestamp.millisecondsSinceEpoch &&
              item.event == event.event;
        });
        if (!isDuplicate) {
          state = state.copyWith(
              history: [event, ...state.history].take(100).toList());
        }
      }

      if (type != 'eye_signal' &&
          type != 'monitoring_update' &&
          !message.containsKey('face_detected')) {
        return;
      }
      final timestamp = _parseTimestamp(message['timestamp']);
      if (timestamp == null ||
          !_isNewer(timestamp, state.serverStatus?.timestamp)) {
        return;
      }

      final monitoring = ServerStatus.fromMonitoringJson(
        message,
        previous: state.serverStatus,
        timestamp: timestamp,
      );
      state = state.copyWith(serverStatus: monitoring, clearStatusError: true);
      _appendSample(monitoring, timestamp);
    } catch (e) {
      debugPrint('[WebSocket] Error parsing message: $e');
    }
  }

  void _appendSample(ServerStatus monitoring, DateTime? timestamp) {
    if (timestamp == null) return;
    final now = timestamp.toLocal();
    if (state.samples.any((sample) =>
        sample.time.millisecondsSinceEpoch == now.millisecondsSinceEpoch)) {
      return;
    }
    final samples = [
      ...state.samples,
      EyeSample(
        time: now,
        ear: monitoring.ear,
        threshold: monitoring.eyeThreshold,
      ),
    ]..removeWhere(
        (sample) => now.difference(sample.time) > const Duration(seconds: 60));
    state = state.copyWith(samples: samples);
  }

  bool _isNewer(DateTime? candidate, DateTime? current) {
    if (candidate == null) return current == null;
    return current == null || candidate.isAfter(current);
  }

  DateTime? _parseTimestamp(dynamic value) {
    if (value is! String || value.isEmpty) return null;
    return DateTime.tryParse(value)?.toUtc();
  }

  double? _finiteNumber(dynamic value) {
    if (value is! num || !value.isFinite) return null;
    return value.toDouble();
  }

  String _friendlyError(Object error) {
    final text = error.toString().replaceFirst('Exception: ', '');
    if (text.contains('SocketException') ||
        text.contains('Connection refused') ||
        text.contains('Failed to fetch')) {
      return 'Cannot reach the server at ${state.host}. Check the backend and network.';
    }
    return text;
  }

  @override
  void dispose() {
    _disposed = true;
    _pollTimer?.cancel();
    _reconnectTimer?.cancel();
    _socketSubscription?.cancel();
    _channel?.sink.close();
    super.dispose();
  }
}
