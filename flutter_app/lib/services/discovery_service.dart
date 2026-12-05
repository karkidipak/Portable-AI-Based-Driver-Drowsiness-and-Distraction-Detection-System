import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:multicast_dns/multicast_dns.dart';

class DiscoveryService {
  static const String serviceType = '_drowsiness._tcp.local';

  /// Discovers the backend FastAPI server on the local network via mDNS.
  /// Bypasses completely on Flutter Web (kIsWeb=true).
  /// Returns "IP:Port" (e.g., "172.30.1.68:8000") if found, or null on timeout/failure.
  Future<String?> discoverServer({Duration timeout = const Duration(seconds: 4)}) async {
    if (kIsWeb) {
      debugPrint('[mDNS Discovery] Flutter Web platform detected (kIsWeb=true). Bypassing mDNS discovery.');
      return null;
    }

    debugPrint('[mDNS Discovery] Starting mDNS query for service: $serviceType');
    MDnsClient? client;
    try {
      client = MDnsClient();
      await client.start();

      String? discoveredHost;

      await for (final PtrResourceRecord ptr in client
          .lookup<PtrResourceRecord>(ResourceRecordQuery.serverPointer(serviceType))
          .timeout(timeout, onTimeout: (sink) => sink.close())) {
        debugPrint('[mDNS Discovery] Found PTR record: ${ptr.domainName}');
        await for (final SrvResourceRecord srv in client
            .lookup<SrvResourceRecord>(ResourceRecordQuery.service(ptr.domainName))
            .timeout(const Duration(seconds: 2), onTimeout: (sink) => sink.close())) {
          debugPrint('[mDNS Discovery] Found SRV record: target=${srv.target}, port=${srv.port}');
          await for (final IPAddressResourceRecord ip in client
              .lookup<IPAddressResourceRecord>(ResourceRecordQuery.addressIPv4(srv.target))
              .timeout(const Duration(seconds: 2), onTimeout: (sink) => sink.close())) {
            discoveredHost = '${ip.address.address}:${srv.port}';
            debugPrint('[mDNS Discovery] Resolved IPv4 address: $discoveredHost');
            break;
          }
          if (discoveredHost != null) break;
        }
        if (discoveredHost != null) break;
      }

      if (discoveredHost != null) {
        debugPrint('[mDNS Discovery] Successfully discovered backend at $discoveredHost');
      } else {
        debugPrint('[mDNS Discovery] mDNS lookup completed without discovering backend.');
      }
      return discoveredHost;
    } catch (e) {
      debugPrint('[mDNS Discovery] Error during mDNS discovery: $e');
      return null;
    } finally {
      client?.stop();
    }
  }
}
