import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

import '../models/server_status.dart';

class ApiService {
  ApiService(this.host);

  final String host;

  String get _baseUrl {
    var value = host.trim();
    if (!value.startsWith('http://') && !value.startsWith('https://')) {
      value = 'http://$value';
    }
    final uri = Uri.parse(value);
    final port = uri.hasPort ? ':${uri.port}' : ':8000';
    return '${uri.scheme}://${uri.host}$port';
  }

  Uri _uri(String path) => Uri.parse('$_baseUrl$path');

  Future<ServerStatus> fetchStatus() async {
    final url = _uri('/status');
    debugPrint('[ApiService] GET $url');
    final response = await http.get(url).timeout(const Duration(seconds: 5));
    if (response.statusCode != 200) {
      debugPrint(
          '[ApiService] GET $url failed with HTTP ${response.statusCode}');
      throw Exception('Server returned HTTP ${response.statusCode}.');
    }
    debugPrint('[ApiService] GET $url status ok (200)');
    return ServerStatus.fromJson(
        jsonDecode(response.body) as Map<String, dynamic>);
  }

  Future<List<Map<String, dynamic>>> fetchHistory() async {
    final url = _uri('/history?limit=3600');
    debugPrint('[ApiService] GET $url');
    final response = await http.get(url).timeout(const Duration(seconds: 5));
    if (response.statusCode != 200) {
      debugPrint(
          '[ApiService] GET $url failed with HTTP ${response.statusCode}');
      throw Exception(
          'Could not load monitoring history (HTTP ${response.statusCode}).');
    }

    final body = jsonDecode(response.body) as Map<String, dynamic>;
    final data = body['data'];
    if (data is! List) {
      throw const FormatException(
          'History response did not contain a data list.');
    }
    return data
        .whereType<Map>()
        .map((item) => Map<String, dynamic>.from(item))
        .toList();
  }

  Future<List<Map<String, dynamic>>> fetchSavedEvents() async {
    final url = _uri('/history?limit=3600');
    debugPrint('[ApiService] GET $url (saved events)');
    final response = await http.get(url).timeout(const Duration(seconds: 5));
    if (response.statusCode != 200) {
      throw Exception(
          'Could not load saved events (HTTP ${response.statusCode}).');
    }

    final body = jsonDecode(response.body) as Map<String, dynamic>;
    final events = body['events'];
    if (events is! List) {
      throw const FormatException(
          'History response did not contain a saved events list.');
    }
    return events
        .whereType<Map>()
        .map((item) => Map<String, dynamic>.from(item))
        .toList();
  }

  Future<Map<String, dynamic>> fetchEmergencyContact() async {
    final url = _uri('/emergency-contact');
    debugPrint('[ApiService] GET $url');
    final response = await http.get(url).timeout(const Duration(seconds: 5));
    if (response.statusCode != 200) {
      debugPrint(
          '[ApiService] GET $url failed with HTTP ${response.statusCode}');
      throw Exception(
          'Could not load emergency contact (HTTP ${response.statusCode}).');
    }
    return Map<String, dynamic>.from(jsonDecode(response.body) as Map);
  }

  Future<Map<String, dynamic>> saveEmergencyContact({
    required String phoneNumber,
    required bool enabled,
  }) async {
    final url = _uri('/emergency-contact');
    debugPrint('[ApiService] POST $url');
    final response = await http
        .post(
          url,
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'phone_number': phoneNumber, 'enabled': enabled}),
        )
        .timeout(const Duration(seconds: 8));
    if (response.statusCode < 200 || response.statusCode >= 300) {
      var message =
          'Could not save emergency contact (HTTP ${response.statusCode}).';
      try {
        final body = jsonDecode(response.body) as Map<String, dynamic>;
        message = '${body['detail'] ?? message}';
      } catch (_) {}
      debugPrint('[ApiService] POST $url failed: $message');
      throw Exception(message);
    }
    return Map<String, dynamic>.from(jsonDecode(response.body) as Map);
  }
}
