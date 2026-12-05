import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'screens/dashboard_screen.dart';
import 'screens/history_screen.dart';
import 'screens/settings_screen.dart';
import 'services/backend_supervisor.dart';
import 'widgets/app_icon_image.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await BackendSupervisor.instance.startIfAvailable();
  runApp(const ProviderScope(child: DriverDashboardApp()));
}

class DriverDashboardApp extends StatelessWidget {
  const DriverDashboardApp({super.key});

  @override
  Widget build(BuildContext context) {
    const seed = Color(0xFF4DD0A8);
    final scheme = ColorScheme.fromSeed(
      seedColor: seed,
      brightness: Brightness.dark,
      surface: const Color(0xFF111923),
    );
    return MaterialApp(
      title: 'Driver Safety Dashboard',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        colorScheme: scheme,
        scaffoldBackgroundColor: const Color(0xFF0A1018),
        appBarTheme: const AppBarTheme(
          backgroundColor: Color(0xFF0A1018),
          surfaceTintColor: Colors.transparent,
          centerTitle: false,
          elevation: 0,
        ),
        inputDecorationTheme: InputDecorationTheme(
          filled: true,
          fillColor: const Color(0xFF111923),
          border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(14),
              borderSide: BorderSide.none),
          enabledBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(14),
              borderSide: const BorderSide(color: Color(0xFF273443))),
          focusedBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(14),
              borderSide: const BorderSide(color: seed, width: 1.5)),
        ),
        navigationBarTheme: NavigationBarThemeData(
          backgroundColor: const Color(0xFF111923),
          indicatorColor: seed.withValues(alpha: .16),
          labelTextStyle: WidgetStateProperty.all(
              const TextStyle(fontSize: 11, fontWeight: FontWeight.w600)),
        ),
      ),
      home: const DashboardShell(),
    );
  }
}

class DashboardShell extends StatefulWidget {
  const DashboardShell({super.key});

  @override
  State<DashboardShell> createState() => _DashboardShellState();
}

class _DashboardShellState extends State<DashboardShell> {
  int _index = 0;
  static const _pages = [DashboardScreen(), HistoryScreen(), SettingsScreen()];
  static const _titles = ['Driver monitor', 'Detection history', 'Settings'];

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(
          title: Row(children: [
            const AppIconImage(size: 34, color: Color(0xFF4DD0A8)),
            const SizedBox(width: 11),
            Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(_titles[_index],
                  style: const TextStyle(
                      fontSize: 17, fontWeight: FontWeight.w700)),
              const Text('AUTONOMOUS · DRIVER SAFETY',
                  style: TextStyle(
                      fontSize: 9,
                      letterSpacing: 1.05,
                      color: Color(0xFF9AA5B5))),
            ]),
          ]),
        ),
        body: IndexedStack(index: _index, children: _pages),
        bottomNavigationBar: NavigationBar(
          selectedIndex: _index,
          onDestinationSelected: (value) => setState(() => _index = value),
          destinations: const [
            NavigationDestination(
                icon: Icon(Icons.space_dashboard_outlined),
                selectedIcon: Icon(Icons.space_dashboard),
                label: 'Dashboard'),
            NavigationDestination(
                icon: Icon(Icons.history),
                selectedIcon: Icon(Icons.manage_history),
                label: 'History'),
            NavigationDestination(
                icon: Icon(Icons.settings_outlined),
                selectedIcon: Icon(Icons.settings),
                label: 'Settings'),
          ],
        ),
      );
}
