import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../providers/dashboard_provider.dart';

class SettingsScreen extends ConsumerStatefulWidget {
  const SettingsScreen({super.key});

  @override
  ConsumerState<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends ConsumerState<SettingsScreen> {
  late final TextEditingController _hostController;
  late final TextEditingController _phoneController;
  String _syncedHost = '';
  String _syncedPhone = '';

  @override
  void initState() {
    super.initState();
    _hostController = TextEditingController();
    _phoneController = TextEditingController();
  }

  @override
  void dispose() {
    _hostController.dispose();
    _phoneController.dispose();
    super.dispose();
  }

  Future<void> _triggerDiscover() async {
    final success = await ref.read(dashboardProvider.notifier).discoverServerOnDemand();
    if (!mounted) return;
    final message = success
        ? 'Discovered server at ${ref.read(dashboardProvider).host}'
        : 'Could not discover server via mDNS. Using fallback address.';
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(message)));
  }

  Future<void> _saveHost() async {
    final host = _hostController.text.trim();
    if (host.isEmpty) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Enter a server host first.')));
      return;
    }
    await ref.read(dashboardProvider.notifier).updateHost(host);
    if (mounted) ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Server address saved. Reconnecting…')));
  }

  Future<void> _saveEmergencyContact(DashboardState state) async {
    final phone = _phoneController.text.trim();
    if (state.emergencyEnabled && !RegExp(r'^\+[1-9]\d{6,14}$').hasMatch(phone)) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Enter a valid international phone number, for example +821012345678.')));
      return;
    }
    await ref.read(dashboardProvider.notifier).saveEmergencyContact(phone, state.emergencyEnabled);
  }

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(dashboardProvider);
    if (_syncedHost != state.host) {
      _hostController.text = state.host;
      _syncedHost = state.host;
    }
    if (_syncedPhone != state.phoneNumber) {
      _phoneController.text = state.phoneNumber;
      _syncedPhone = state.phoneNumber;
    }

    return ListView(padding: const EdgeInsets.fromLTRB(16, 10, 16, 32), children: [
      Text('Backend discovery & Connection', style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700)),
      const SizedBox(height: 7),
      Text('Automatically locate your FastAPI backend on the local network using mDNS (_drowsiness._tcp.local), or specify a host manually.', style: Theme.of(context).textTheme.bodySmall?.copyWith(color: const Color(0xFF9AA5B5))),
      const SizedBox(height: 14),
      SwitchListTile.adaptive(
        contentPadding: EdgeInsets.zero,
        title: const Text('Automatic mDNS discovery'),
        subtitle: const Text('Searches for _drowsiness._tcp.local on your network.'),
        value: state.autoDiscovery,
        onChanged: (value) => ref.read(dashboardProvider.notifier).setAutoDiscovery(value),
      ),
      const SizedBox(height: 8),
      SizedBox(width: double.infinity, child: OutlinedButton.icon(
        onPressed: state.isSearching ? null : _triggerDiscover,
        icon: state.isSearching
            ? const SizedBox(width: 17, height: 17, child: CircularProgressIndicator(strokeWidth: 2))
            : const Icon(Icons.search),
        label: Text(state.isSearching ? 'Searching mDNS…' : 'Discover Server'),
      )),
      if (state.discoveredHost != null) ...[
        const SizedBox(height: 10),
        _Hint(text: 'mDNS Discovered Server: ${state.discoveredHost}', warning: false),
      ],
      const SizedBox(height: 20),
      Text('Manual Server Host (Fallback)', style: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600)),
      const SizedBox(height: 8),
      TextField(
        controller: _hostController,
        keyboardType: TextInputType.url,
        autocorrect: false,
        decoration: const InputDecoration(labelText: 'Server host', hintText: '192.168.1.25:8000', prefixIcon: Icon(Icons.dns_outlined)),
      ),
      const SizedBox(height: 10),
      SizedBox(width: double.infinity, child: FilledButton.icon(
        onPressed: _saveHost,
        icon: const Icon(Icons.sync),
        label: const Text('Save and reconnect'),
      )),
      const SizedBox(height: 8),
      const _Hint(text: 'Use your PC’s LAN IPv4 address when the phone and backend computer are on the same Wi-Fi. Android emulator: use 10.0.2.2:8000. Do not use 127.0.0.1 from a physical phone.'),
      const SizedBox(height: 28),
      const Divider(),
      const SizedBox(height: 16),
      Text('Emergency contact', style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700)),
      const SizedBox(height: 7),
      Text('This is saved by the backend and used for its configured emergency notifications.', style: Theme.of(context).textTheme.bodySmall?.copyWith(color: const Color(0xFF9AA5B5))),
      const SizedBox(height: 14),
      TextField(
        controller: _phoneController,
        keyboardType: TextInputType.phone,
        decoration: const InputDecoration(labelText: 'Phone number', hintText: '+821012345678', prefixIcon: Icon(Icons.phone_outlined)),
      ),
      const SizedBox(height: 8),
      SwitchListTile.adaptive(
        contentPadding: EdgeInsets.zero,
        title: const Text('Enable emergency contact'),
        subtitle: const Text('The backend decides when to send an alert.'),
        value: state.emergencyEnabled,
        onChanged: (value) => ref.read(dashboardProvider.notifier).setEmergencyEnabled(value),
      ),
      const SizedBox(height: 8),
      SizedBox(width: double.infinity, child: FilledButton.icon(
        onPressed: state.savingContact ? null : () => _saveEmergencyContact(state),
        icon: state.savingContact ? const SizedBox(width: 17, height: 17, child: CircularProgressIndicator(strokeWidth: 2)) : const Icon(Icons.save_outlined),
        label: Text(state.savingContact ? 'Saving…' : 'Save emergency contact'),
      )),
      if (state.contactMessage.isNotEmpty) ...[
        const SizedBox(height: 10),
        _Hint(text: state.contactMessage, warning: !state.contactMessage.startsWith('Emergency contact saved')),
      ],
      const SizedBox(height: 28),
      const Divider(),
      const SizedBox(height: 16),
      Text('About this dashboard', style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700)),
      const SizedBox(height: 8),
      const _Hint(text: 'The app displays status and detection events from your FastAPI backend via automatic mDNS discovery (_drowsiness._tcp.local). It does not access or stream the camera feed directly.'),
    ]);
  }
}

class _Hint extends StatelessWidget {
  const _Hint({required this.text, this.warning = false});
  final String text;
  final bool warning;
  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: (warning ? const Color(0xFFFFB74D) : Theme.of(context).colorScheme.primary).withValues(alpha: .09),
          borderRadius: BorderRadius.circular(12),
        ),
        child: Text(text, style: Theme.of(context).textTheme.bodySmall?.copyWith(height: 1.45)),
      );
}
