import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';

class BackendSupervisor with WidgetsBindingObserver {
  BackendSupervisor._();

  static final BackendSupervisor instance = BackendSupervisor._();
  static Process? _process;
  static bool _started = false;

  Future<void> startIfAvailable() async {
    if (kIsWeb ||
        (!Platform.isWindows && !Platform.isLinux && !Platform.isMacOS) ||
        _started) {
      return;
    }
    _started = true;

    try {
      final status = await _fetchLocalStatus();
      if (status?['camera_owner'] == 'external_monitor' &&
          status?['camera'] == 'online') {
        return;
      }

      final root = await _findBackendRoot();
      if (root == null) {
        debugPrint(
          '[BackendSupervisor] Backend project not found. '
          'Set AUTONOMOUS_PROJECT_ROOT to enable desktop auto-start.',
        );
        return;
      }

      final executable = _pythonExecutable(root);
      debugPrint(
        '[BackendSupervisor] Starting ${root.path}\\src\\main.py with $executable',
      );
      final process = await Process.start(
        executable,
        const ['src/main.py'],
        workingDirectory: root.path,
        runInShell: false,
      );
      _process = process;
      process.stdout
          .transform(utf8.decoder)
          .transform(const LineSplitter())
          .listen((line) => debugPrint('[Backend] $line'));
      process.stderr
          .transform(utf8.decoder)
          .transform(const LineSplitter())
          .listen((line) => debugPrint('[Backend] $line'));
      var processExited = false;
      process.exitCode.then((code) {
        processExited = true;
        if (code != 0) {
          debugPrint(
              '[BackendSupervisor] Python process exited with code $code.');
        }
        if (identical(_process, process)) _process = null;
      });

      final deadline = DateTime.now().add(const Duration(seconds: 30));
      while (DateTime.now().isBefore(deadline)) {
        if (processExited) {
          throw StateError(
              'Python monitor exited before FastAPI became ready.');
        }
        if (await _fetchLocalStatus() != null) {
          debugPrint('[BackendSupervisor] Local FastAPI backend is ready.');
          WidgetsBinding.instance.addObserver(instance);
          return;
        }
        await Future<void>.delayed(const Duration(milliseconds: 300));
      }
      throw TimeoutException('Local FastAPI backend did not become ready.');
    } catch (error) {
      debugPrint('[BackendSupervisor] Auto-start failed: $error');
      final process = _process;
      _process = null;
      process?.kill();
    }
  }

  static Future<Map<String, dynamic>?> _fetchLocalStatus() async {
    final client = HttpClient()..connectionTimeout = const Duration(seconds: 1);
    try {
      final request = await client
          .getUrl(Uri.parse('http://127.0.0.1:8000/status'))
          .timeout(const Duration(seconds: 1));
      final response =
          await request.close().timeout(const Duration(seconds: 1));
      if (response.statusCode != HttpStatus.ok) return null;
      final body = await response.transform(utf8.decoder).join();
      return jsonDecode(body) as Map<String, dynamic>;
    } on SocketException {
      return null;
    } on TimeoutException {
      return null;
    } on FormatException catch (error) {
      debugPrint('[BackendSupervisor] Invalid local status response: $error');
      return null;
    } finally {
      client.close(force: true);
    }
  }

  static Future<Directory?> _findBackendRoot() async {
    final configured = Platform.environment['AUTONOMOUS_PROJECT_ROOT'];
    if (configured != null && await _isBackendRoot(Directory(configured))) {
      return Directory(configured);
    }

    var current = Directory.current;
    for (var depth = 0; depth < 6; depth++) {
      if (await _isBackendRoot(current)) return current;
      final backendChild =
          Directory('${current.path}${Platform.pathSeparator}backend');
      if (await _isBackendRoot(backendChild)) return backendChild;
      final parent = current.parent;
      if (parent.path == current.path) break;
      current = parent;
    }

    current = Directory.current;
    while (current.path != current.parent.path) {
      if (current.uri.pathSegments
          .any((segment) => segment.toLowerCase() == 'downloads')) {
        final aiApp =
            Directory('${current.path}${Platform.pathSeparator}ai app');
        if (await aiApp.exists()) {
          await for (final entity in aiApp.list(followLinks: false)) {
            if (entity is! Directory) continue;
            if (await _isBackendRoot(entity)) return entity;
            final nestedBackend = Directory(
              '${entity.path}${Platform.pathSeparator}backend',
            );
            if (await _isBackendRoot(nestedBackend)) return nestedBackend;
          }
        }
        break;
      }
      current = current.parent;
    }
    return null;
  }

  static Future<bool> _isBackendRoot(Directory directory) async =>
      await File('${directory.path}${Platform.pathSeparator}api_server.py')
          .exists() &&
      await File(
        '${directory.path}${Platform.pathSeparator}src'
        '${Platform.pathSeparator}main.py',
      ).exists();

  static String _pythonExecutable(Directory root) {
    for (final environmentRoot in [root, root.parent]) {
      final virtualEnvironment = File(
        '${environmentRoot.path}${Platform.pathSeparator}.venv'
        '${Platform.pathSeparator}${Platform.isWindows ? 'Scripts' : 'bin'}'
        '${Platform.pathSeparator}${Platform.isWindows ? 'python.exe' : 'python'}',
      );
      if (virtualEnvironment.existsSync()) return virtualEnvironment.path;
    }
    return Platform.isWindows ? 'python' : 'python3';
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.detached) return;
    final process = _process;
    _process = null;
    process?.kill();
  }
}
