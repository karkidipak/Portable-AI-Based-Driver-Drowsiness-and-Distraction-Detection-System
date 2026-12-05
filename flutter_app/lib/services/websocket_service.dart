import 'package:flutter/foundation.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

class WebSocketService {
  String buildUrl(String host) {
    var value = host.trim();
    if (value.startsWith('https://')) {
      value = 'wss://${value.substring(8)}';
    } else if (value.startsWith('http://')) {
      value = 'ws://${value.substring(7)}';
    } else if (!value.startsWith('ws://') && !value.startsWith('wss://')) {
      value = 'ws://$value';
    }
    final uri = Uri.parse(value);
    final port = uri.hasPort ? ':${uri.port}' : ':8000';
    return '${uri.scheme}://${uri.host}$port/ws/events';
  }

  WebSocketChannel connect(String host) {
    final url = buildUrl(host);
    debugPrint('[WebSocketService] Connecting to $url');
    return WebSocketChannel.connect(Uri.parse(url));
  }
}
