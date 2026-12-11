import 'dart:async';
import 'dart:io';
import 'dart:math';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_webrtc/flutter_webrtc.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

import 'paired_pc.dart';
import 'pairing_client.dart';
import 'pairing_link.dart';

void main() {
  runApp(const PrivarcyCompanionApp());
}

/// Colours shared with the PrivARcy desktop app.
class Brand {
  const Brand._();

  static const Color violet = Color(0xFF6C47FF);
  static const Color violetDeep = Color(0xFF5E3DF2);
  static const Color violetSoft = Color(0xFFEFEAFF);
  static const Color lilac = Color(0xFFB8AEFF);
  static const Color ink = Color(0xFF141420);
  static const Color muted = Color(0xFF6B6B80);
  static const Color faint = Color(0xFF8A8AA0);
  static const Color border = Color(0xFFE9E7F3);
  static const Color page = Color(0xFFFAFAFC);
  static const Color headerTop = Color(0xFF241C52);
  static const Color headerBottom = Color(0xFF0E0F17);
  static const Color ok = Color(0xFF12A150);
  static const Color okSoft = Color(0xFFE6F6EC);
  static const Color danger = Color(0xFFD92D20);
  static const Color rec = Color(0xFFFF3B4E);
  static const Color screen = Color(0xFF0C0C14);
}

/// Dark violet header with the PrivARcy mark, used by every screen.
AppBar brandAppBar({
  required String title,
  required String subtitle,
  List<Widget>? actions,
  bool showLogo = true,
}) {
  return AppBar(
    toolbarHeight: 68,
    titleSpacing: 16,
    flexibleSpace: const DecoratedBox(
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Brand.headerTop, Brand.headerBottom],
        ),
      ),
    ),
    title: Row(
      children: [
        if (showLogo)
          Container(
            width: 40,
            height: 40,
            margin: const EdgeInsets.only(right: 12),
            padding: const EdgeInsets.all(6),
            decoration: BoxDecoration(
              color: Colors.white.withValues(alpha: 0.07),
              borderRadius: BorderRadius.circular(13),
              border: Border.all(color: Brand.lilac.withValues(alpha: 0.35)),
            ),
            child: Image.asset('assets/privarcy-logo.png', fit: BoxFit.contain),
          ),
        Flexible(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Text(
                title,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  fontSize: 19,
                  fontWeight: FontWeight.w800,
                  color: Colors.white,
                  letterSpacing: -0.2,
                ),
              ),
              Text(
                subtitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: Brand.lilac,
                ),
              ),
            ],
          ),
        ),
      ],
    ),
    actions: actions,
  );
}

class PrivarcyCompanionApp extends StatelessWidget {
  const PrivarcyCompanionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'PrivARcy Companion',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        fontFamily: 'Avenir Next',
        colorScheme: ColorScheme.fromSeed(seedColor: Brand.violet).copyWith(
          primary: Brand.violet,
          onPrimary: Colors.white,
          secondary: Brand.violetDeep,
        ),
        scaffoldBackgroundColor: Brand.page,
        appBarTheme: const AppBarTheme(
          backgroundColor: Brand.headerTop,
          foregroundColor: Colors.white,
          centerTitle: false,
          elevation: 0,
          scrolledUnderElevation: 0,
        ),
        filledButtonTheme: FilledButtonThemeData(
          style: FilledButton.styleFrom(
            backgroundColor: Brand.violet,
            foregroundColor: Colors.white,
            minimumSize: const Size(88, 54),
            elevation: 3,
            shadowColor: Brand.violet,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(16),
            ),
            textStyle: const TextStyle(
              fontSize: 15,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
        outlinedButtonTheme: OutlinedButtonThemeData(
          style: OutlinedButton.styleFrom(
            foregroundColor: const Color(0xFF3A22B8),
            minimumSize: const Size(88, 52),
            side: const BorderSide(color: Color(0xFFD9D3F5), width: 1.5),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(16),
            ),
            textStyle: const TextStyle(
              fontSize: 14.5,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
      ),
      home: const SplashGate(),
    );
  }
}

/// Short animated start-up screen, then a fade into the app.
class SplashGate extends StatefulWidget {
  const SplashGate({super.key});

  @override
  State<SplashGate> createState() => _SplashGateState();
}

class _SplashGateState extends State<SplashGate>
    with SingleTickerProviderStateMixin {
  late final AnimationController _clock = AnimationController(
    vsync: this,
    duration: const Duration(seconds: 8),
  )..forward();
  Timer? _timer;

  @override
  void initState() {
    super.initState();
    _timer = Timer(const Duration(milliseconds: 8000), _enter);
  }

  void _enter() {
    if (!mounted) {
      return;
    }
    Navigator.of(context).pushReplacement(
      PageRouteBuilder<void>(
        transitionDuration: const Duration(milliseconds: 500),
        pageBuilder: (context, animation, secondaryAnimation) =>
            const CompanionHomePage(),
        transitionsBuilder: (context, animation, secondaryAnimation, child) =>
            FadeTransition(opacity: animation, child: child),
      ),
    );
  }

  @override
  void dispose() {
    _timer?.cancel();
    _clock.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF07070D),
      body: AnimatedBuilder(
        animation: _clock,
        builder: (context, _) => _SplashScene(t: _clock.value * 8.0),
      ),
    );
  }
}

double _clamp01(double x) => x < 0 ? 0 : (x > 1 ? 1 : x);

double _easeOut(double x) => 1 - pow(1 - _clamp01(x), 3).toDouble();

class _SplashScene extends StatelessWidget {
  const _SplashScene({required this.t});

  final double t;

  @override
  Widget build(BuildContext context) {
    final reveal = _easeOut((t - 0.2) / 0.7);
    final redact = _easeOut((t - 2.0) / 0.6);
    final segment = Alignment(-1 + 2 * (0.5 + 0.5 * sin(t * 3)), 0);
    return Container(
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [Color(0xFF17122E), Color(0xFF05050A)],
        ),
      ),
      child: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            final availableWidth = max(0.0, constraints.maxWidth - 32);
            final availableHeight = max(0.0, constraints.maxHeight - 24);
            final scale = min(
              1.0,
              min(availableWidth / 360, availableHeight / 540),
            ).clamp(0.1, 1.0).toDouble();
            return Center(
              child: SizedBox(
                key: const ValueKey('splash-content'),
                width: 360 * scale,
                height: 540 * scale,
                child: FittedBox(
                  fit: BoxFit.contain,
                  child: SizedBox(
                    width: 360,
                    height: 540,
                    child: Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        SizedBox(
                          width: 280,
                          height: 310,
                          child: Stack(
                            children: [
                              Positioned.fill(
                                child: DecoratedBox(
                                  decoration: BoxDecoration(
                                    color: const Color(0x06FFFFFF),
                                    borderRadius: BorderRadius.circular(22),
                                    border: Border.all(
                                      color: const Color(0x1AFFFFFF),
                                    ),
                                  ),
                                ),
                              ),
                              Positioned(
                                left: 35,
                                top: 41,
                                width: 210,
                                height: 228,
                                child: Opacity(
                                  opacity: reveal,
                                  child: Stack(
                                    fit: StackFit.expand,
                                    children: [
                                      Image.asset(
                                        'assets/privarcy-logo.png',
                                        fit: BoxFit.contain,
                                      ),
                                      Opacity(
                                        opacity: redact,
                                        child: Image.asset(
                                          'assets/privarcy-logo-redacted.png',
                                          fit: BoxFit.contain,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                              Positioned.fill(
                                child: CustomPaint(
                                  painter: _ViewfinderPainter(t),
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 34),
                        const Text(
                          'PrivARcy',
                          style: TextStyle(
                            fontSize: 38,
                            fontWeight: FontWeight.w800,
                            letterSpacing: 3,
                            color: Colors.white,
                          ),
                        ),
                        const SizedBox(height: 6),
                        const Text(
                          'COMPANION',
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            letterSpacing: 6,
                            color: Brand.lilac,
                          ),
                        ),
                        const SizedBox(height: 12),
                        const Text(
                          'Redacting what matters.',
                          style: TextStyle(
                            fontSize: 14,
                            color: Color(0xFF9A95B8),
                          ),
                        ),
                        const SizedBox(height: 34),
                        SizedBox(
                          width: 150,
                          height: 3,
                          child: Stack(
                            children: [
                              const Positioned.fill(
                                child: DecoratedBox(
                                  decoration: BoxDecoration(
                                    color: Color(0x1FFFFFFF),
                                    borderRadius: BorderRadius.all(
                                      Radius.circular(2),
                                    ),
                                  ),
                                ),
                              ),
                              Align(
                                alignment: segment,
                                child: Container(
                                  width: 60,
                                  height: 3,
                                  decoration: const BoxDecoration(
                                    gradient: LinearGradient(
                                      colors: [
                                        Color(0x007B5CFF),
                                        Color(0xFFB8AEFF),
                                        Color(0x004F8BFF),
                                      ],
                                    ),
                                    borderRadius: BorderRadius.all(
                                      Radius.circular(2),
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 14),
                        const Text(
                          'Starting camera…',
                          style: TextStyle(
                            fontSize: 12,
                            color: Brand.lilac,
                            fontFamily: 'monospace',
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}

/// The camera-style overlay of the splash: corners, red REC light, scan beam,
/// and a face box that goes amber (detecting) -> green (locked) -> white (redacted).
class _ViewfinderPainter extends CustomPainter {
  _ViewfinderPainter(this.t);

  final double t;

  static void _text(
    Canvas canvas,
    String text,
    Offset at, {
    Color color = Colors.white,
    double size = 10,
  }) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          fontSize: size,
          color: color,
          fontWeight: FontWeight.w700,
          fontFamily: 'monospace',
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, at);
  }

  static void _chip(Canvas canvas, String text, Offset at, Color color) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          fontSize: 9,
          color: color,
          fontWeight: FontWeight.w700,
          fontFamily: 'monospace',
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    final rect = Rect.fromLTWH(at.dx, at.dy, tp.width + 12, 16);
    canvas.drawRRect(
      RRect.fromRectAndRadius(rect, const Radius.circular(4)),
      Paint()..color = const Color(0xE607060F),
    );
    tp.paint(canvas, Offset(at.dx + 6, at.dy + (16 - tp.height) / 2));
  }

  @override
  void paint(Canvas canvas, Size size) {
    final bracket = Paint()
      ..color = const Color(0xB3FFFFFF)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round;
    void corner(double x, double y, double dx, double dy) {
      canvas.drawLine(Offset(x, y), Offset(x + dx * 24, y), bracket);
      canvas.drawLine(Offset(x, y), Offset(x, y + dy * 24), bracket);
    }

    corner(10, 10, 1, 1);
    corner(size.width - 10, 10, -1, 1);
    corner(10, size.height - 10, 1, -1);
    corner(size.width - 10, size.height - 10, -1, -1);

    // Recording: pulsing red border and a glowing REC light.
    final pulse = 0.5 + 0.5 * sin(t * 5);
    if (t > 0.6) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(Offset.zero & size, const Radius.circular(22)),
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.6
          ..color = Brand.rec.withValues(alpha: 0.25 + 0.4 * pulse),
      );
    }
    final blink = 0.45 + 0.55 * pulse;
    const dot = Offset(26, 24);
    canvas.drawCircle(
      dot,
      14,
      Paint()
        ..shader = RadialGradient(
          colors: [
            Brand.rec.withValues(alpha: 0.65 * blink),
            Brand.rec.withValues(alpha: 0),
          ],
        ).createShader(Rect.fromCircle(center: dot, radius: 14)),
    );
    canvas.drawCircle(
      dot,
      4.4,
      Paint()..color = Brand.rec.withValues(alpha: 0.55 + 0.45 * blink),
    );
    _text(canvas, 'REC', const Offset(36, 18), color: Brand.rec);
    _text(
      canvas,
      'CAM 01',
      const Offset(68, 18),
      color: const Color(0xCCFFFFFF),
    );

    // Scan beam (blue).
    final s = (t - 0.4) / 1.0;
    if (s >= 0 && s <= 1) {
      final y = 12 + (size.height - 24) * s;
      final beam = Paint()
        ..strokeWidth = 3
        ..shader = const LinearGradient(
          colors: [Color(0x004F8BFF), Color(0xFFBFD6FF), Color(0x004F8BFF)],
        ).createShader(Rect.fromLTWH(0, y, size.width, 3));
      canvas.drawLine(Offset(14, y), Offset(size.width - 14, y), beam);
    }

    // Face detection box.
    if (t > 1.1) {
      final a = _easeOut((t - 1.1) / 0.35);
      final locked = t >= 1.55;
      final redacted = t >= 2.3;
      final color = redacted
          ? Colors.white
          : (locked ? const Color(0xFF3DDC84) : const Color(0xFFFFB020));
      var face = Rect.fromLTWH(
        35 + 210 * 0.335,
        41 + 228 * 0.04,
        210 * 0.33,
        228 * 0.335,
      );
      face = face.inflate((1 - a) * 18);
      final box = Paint()
        ..color = color.withValues(alpha: a)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2
        ..strokeCap = StrokeCap.round;
      final len = face.shortestSide * 0.24;
      void fc(double x, double y, double dx, double dy) {
        canvas.drawLine(Offset(x, y), Offset(x + dx * len, y), box);
        canvas.drawLine(Offset(x, y), Offset(x, y + dy * len), box);
      }

      fc(face.left, face.top, 1, 1);
      fc(face.right, face.top, -1, 1);
      fc(face.left, face.bottom, 1, -1);
      fc(face.right, face.bottom, -1, -1);
      _chip(
        canvas,
        redacted ? 'FACE  REDACTED' : (locked ? 'FACE  98%' : 'DETECTING…'),
        Offset(face.left, face.top - 20),
        color,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _ViewfinderPainter old) => old.t != t;
}

class CompanionHomePage extends StatefulWidget {
  const CompanionHomePage({super.key});

  @override
  State<CompanionHomePage> createState() => _CompanionHomePageState();
}

class _CompanionHomePageState extends State<CompanionHomePage>
    with WidgetsBindingObserver {
  final RTCVideoRenderer _renderer = RTCVideoRenderer();
  final PairedPcStore _pairingStore = PairedPcStore();
  late final Future<void> _rendererInitialization;
  PairingLink? _link;
  List<PairedPc> _pairedPcs = [];
  String? _selectedPcId;
  PairingClient? _client;
  MediaStream? _camera;
  String _status = 'Scan the QR code shown in PrivARcy on your PC.';
  bool _rendererReady = false;
  bool _starting = false;
  bool _streaming = false;
  bool _connecting = false;
  bool _fullScreenPreview = false;
  bool _useFrontCamera = false;
  bool _cancelRetry = false;
  int _attemptId = 0;
  final Random _retryRandom = Random.secure();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _rendererInitialization = _initializeRenderer();
    unawaited(_loadPairings());
  }

  Future<void> _loadPairings() async {
    try {
      final pairings = await _pairingStore.load();
      if (!mounted) return;
      setState(() {
        _pairedPcs = pairings;
        _selectedPcId = pairings.isEmpty ? null : pairings.first.pcId;
        if (pairings.isNotEmpty) {
          _status = 'Choose a saved PrivARcy PC and connect when ready.';
        }
      });
    } catch (error) {
      if (mounted) {
        setState(
          () => _status =
              _secureStorageRecoveryMessage(error) ??
              'Could not read saved device pairings: $error',
        );
      }
    }
  }

  Future<void> _initializeRenderer() async {
    try {
      await _renderer.initialize();
      if (mounted) {
        setState(() => _rendererReady = true);
      }
    } catch (error) {
      if (mounted) {
        setState(() => _status = 'Camera preview could not start: $error');
      }
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused && (_starting || _streaming)) {
      unawaited(
        _stopCamera(
          status:
              'Streaming stopped because the app went into the background. '
              'Return to the app and reconnect to the saved PC when ready.',
        ),
      );
    }
  }

  Future<void> _scanQrCode() async {
    final value = await Navigator.of(context).push<String>(
      MaterialPageRoute(builder: (_) => const PairingScannerPage()),
    );
    if (!mounted || value == null) {
      return;
    }
    final attemptId = ++_attemptId;
    final PairingLink link;
    try {
      link = PairingLink.parse(value);
    } on FormatException catch (error) {
      if (mounted && attemptId == _attemptId) {
        setState(() => _status = error.message);
      }
      return;
    }

    try {
      await _client?.stop();
      _client = null;
      _cancelRetry = false;
      setState(() {
        _link = link;
        _selectedPcId = null;
        _connecting = true;
        _status = 'QR code scanned. Connecting securely to your PC…';
      });
      await _connectSelectedPc(attemptId);
    } catch (error) {
      await _client?.stop();
      _client = null;
      if (mounted && attemptId == _attemptId) {
        setState(() => _status = _friendlyError(error));
      }
    } finally {
      if (mounted && attemptId == _attemptId) {
        setState(() => _connecting = false);
      }
    }
  }

  Future<void> _startCamera() async {
    if (!_rendererReady || _starting || _streaming) {
      return;
    }
    final attemptId = ++_attemptId;
    _cancelRetry = false;
    setState(() {
      _starting = true;
      _status = 'Connecting securely before requesting camera access…';
    });

    MediaStream? camera;
    try {
      final client = await _connectSelectedPc(attemptId);
      if (!mounted || attemptId != _attemptId) return;
      setState(() => _status = 'Requesting camera permission…');
      camera = await navigator.mediaDevices.getUserMedia({
        'audio': false,
        'video': {
          'facingMode': _useFrontCamera ? 'user' : 'environment',
          'width': {'ideal': 1280, 'max': 1920},
          'height': {'ideal': 720, 'max': 1080},
          'frameRate': {'ideal': 24, 'max': 30},
        },
      });
      if (!mounted || attemptId != _attemptId) {
        await _stopTracks(camera);
        return;
      }
      _camera = camera;
      await _renderer.setSrcObject(stream: camera);
      if (!mounted || attemptId != _attemptId) return;
      await client.startStreaming(camera);
      if (!mounted || attemptId != _attemptId) {
        return;
      }
      setState(() {
        _streaming = true;
        _status = 'Connected. Video is being sent directly to PrivARcy for redaction.';
      });
    } catch (error) {
      if (camera != null && attemptId == _attemptId) {
        await _stopTracks(camera);
        await _client?.stop();
        _client = null;
      }
      if (_client?.connected != true) {
        await _client?.stop();
        _client = null;
      }
      if (attemptId == _attemptId) {
        _camera = null;
        _client = null;
        await _renderer.setSrcObject(stream: null);
      }
      if (mounted && attemptId == _attemptId) {
        setState(() {
          _streaming = false;
          _status = _friendlyError(error);
        });
      }
    } finally {
      if (mounted && attemptId == _attemptId) {
        setState(() => _starting = false);
      }
    }
  }

  Future<void> _connectSavedPc() async {
    if (_connecting) {
      _cancelRetry = true;
      ++_attemptId;
      await _client?.stop();
      _client = null;
      if (mounted) {
        setState(() {
          _connecting = false;
          _status = 'Connection attempt cancelled.';
        });
      }
      return;
    }
    if (_selectedPcId == null || _starting || _streaming) return;
    final attemptId = ++_attemptId;
    _cancelRetry = false;
    setState(() => _connecting = true);
    try {
      await _connectSelectedPc(attemptId);
    } catch (error) {
      if (mounted && attemptId == _attemptId) {
        setState(() => _status = _friendlyError(error));
      }
    } finally {
      if (mounted && attemptId == _attemptId) {
        setState(() => _connecting = false);
      }
    }
  }

  Future<PairingClient> _connectSelectedPc(int attemptId) async {
    if (_client?.connected == true) return _client!;
    final link = _link;
    if (link != null) {
      final client = PairingClient.forQr(
        link: link,
        deviceId: await _pairingStore.deviceId(),
        deviceName: Platform.isIOS ? 'iPhone or iPad' : 'Android phone',
        pairingSecret: PairedPcStore.randomSecret(),
        onStatus: _handleClientStatus,
        onPaired: _savePairedPc,
      );
      _client = client;
      await client.connect();
      if (attemptId != _attemptId || _cancelRetry) {
        await client.stop();
        throw StateError('Connection attempt cancelled.');
      }
      _link = null;
      return client;
    }

    final selectedIndex = _pairedPcs.indexWhere(
      (pc) => pc.pcId == _selectedPcId,
    );
    if (selectedIndex == -1) {
      throw const FormatException('Scan a new QR code or choose a saved PC.');
    }
    final savedPc = _pairedPcs[selectedIndex];
    Object? lastError;
    for (var attempt = 0; attempt < 5; attempt++) {
      if (attemptId != _attemptId || _cancelRetry) {
        throw StateError('Connection attempt cancelled.');
      }
      final client = PairingClient.forSaved(
        savedPc: savedPc,
        onStatus: _handleClientStatus,
        onPaired: _savePairedPc,
      );
      _client = client;
      try {
        await client.connect();
        return client;
      } catch (error) {
        await client.stop();
        _client = null;
        lastError = error;
        if (error is FormatException || attempt == 4) rethrow;
        final baseDelay = 1 << attempt;
        final jitter = 0.75 + _retryRandom.nextDouble() * 0.5;
        _setStatus(
          'PC not reachable. Retrying (${attempt + 1}/5); you can cancel.',
        );
        await Future<void>.delayed(
          Duration(milliseconds: (baseDelay * jitter * 1000).round()),
        );
      }
    }
    throw lastError ?? const SocketException('Could not reach the paired PC.');
  }

  Future<void> _savePairedPc(PairedPc pc) async {
    await _pairingStore.save(pc);
    if (!mounted) return;
    setState(() {
      _pairedPcs = [
        pc,
        ..._pairedPcs.where((existing) => existing.pcId != pc.pcId),
      ];
      _selectedPcId = pc.pcId;
    });
  }

  Future<void> _forgetSelectedPc() async {
    if (_selectedPcId == null || _starting || _streaming || _connecting) return;
    final pcId = _selectedPcId!;
    final index = _pairedPcs.indexWhere((pc) => pc.pcId == pcId);
    if (index == -1) return;
    final savedPc = _pairedPcs[index];
    PairingClient? client = _client?.connected == true ? _client : null;
    try {
      client ??= PairingClient.forSaved(
        savedPc: savedPc,
        onStatus: _handleClientStatus,
        onPaired: _savePairedPc,
      );
      if (!client.connected) await client.connect();
      await client.revoke();
      await _pairingStore.remove(pcId);
      if (mounted) {
        setState(() {
          _client = null;
          _pairedPcs.removeWhere((pc) => pc.pcId == pcId);
          _selectedPcId = _pairedPcs.isEmpty ? null : _pairedPcs.first.pcId;
          _status = 'The PC pairing was revoked on both devices.';
        });
      }
    } catch (error) {
      if (client != _client) await client?.stop();
      if (mounted) {
        setState(() {
          _status =
              'Could not revoke this pairing. Keep it saved and check that the PC is available. ${_friendlyError(error)}';
        });
      }
    }
  }

  void _setStatus(String status) {
    if (mounted) setState(() => _status = status);
  }

  void _handleClientStatus(String status) {
    _setStatus(status);
    if (status.startsWith('Connection lost') && (_streaming || _starting)) {
      unawaited(
        _stopCamera(
          status: 'Connection lost. Camera stopped; reconnect and tap Start Camera.',
        ),
      );
    }
  }

  String _friendlyError(Object error) {
    final secureStorageMessage = _secureStorageRecoveryMessage(error);
    if (secureStorageMessage != null) return secureStorageMessage;

    final message = error.toString();
    if (message.toLowerCase().contains('video frame') ||
        message.toLowerCase().contains('video connection')) {
      return 'The phone camera opened, but video did not reach the PC. Check that both devices are on the same Wi-Fi. On a trusted home network, allow PrivARcy through Windows Firewall on Private networks; guest Wi-Fi can block device-to-device video.';
    }
    if (message.contains('NotAllowedError') ||
        message.contains('PermissionDenied') ||
        message.contains('permission')) {
      return 'Camera permission was denied. Allow camera access in phone settings, then try again.';
    }
    if (message.contains('timed out') || message.contains('TimeoutException')) {
      return 'PrivARcy did not respond. Check Wi-Fi and Windows Firewall, then retry or scan a fresh QR code.';
    }
    if (message.contains('certificate') || message.contains('TLS')) {
      return 'The secure certificate could not be verified. Do not continue; generate a new QR code in PrivARcy.';
    }
    if (message.contains('not currently discoverable')) {
      return 'The saved PC is not on this local network. Check that PrivARcy is open, or use QR re-pairing.';
    }
    if (message.contains('SocketException') ||
        message.contains('WebSocketException')) {
      return 'Could not reach PrivARcy. Check that both devices are on the same Wi-Fi and allow Private network access.';
    }
    return 'Could not start the phone camera: $message';
  }

  String? _secureStorageRecoveryMessage(Object error) {
    final message = error.toString().toLowerCase();
    if (message.contains('badpaddingexception') ||
        message.contains('bad padding')) {
      return 'Android cannot decrypt this phone’s saved PrivARcy pairing. '
          'Clear PrivARcy Companion’s app storage in Android settings, then '
          'reopen it and scan a fresh QR code to pair again. This removes saved pairings.';
    }
    return null;
  }

  Future<void> _stopCamera({String? status}) async {
    ++_attemptId;
    if (_fullScreenPreview) {
      _fullScreenPreview = false;
      unawaited(SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge));
    }
    final client = _client;
    final camera = _camera;
    _client = null;
    _camera = null;
    await client?.stop();
    if (camera != null) {
      await _stopTracks(camera);
    }
    if (_rendererReady) {
      await _renderer.setSrcObject(stream: null);
    }
    if (mounted) {
      setState(() {
        _starting = false;
        _connecting = false;
        _streaming = false;
        _status =
            status ??
            'Camera stopped. Reconnect to the saved PC when you are ready.';
      });
    }
  }

  Future<void> _stopTracks(MediaStream stream) async {
    for (final track in stream.getTracks()) {
      await track.stop();
    }
    await stream.dispose();
  }

  Future<void> _switchCamera() async {
    _useFrontCamera = !_useFrontCamera;
    if (_camera != null) {
      try {
        final tracks = _camera!.getVideoTracks();
        if (tracks.isEmpty || !await Helper.switchCamera(tracks.first)) {
          throw StateError('The selected camera is unavailable.');
        }
      } catch (error) {
        _useFrontCamera = !_useFrontCamera;
        if (mounted) {
          setState(() => _status = 'Could not switch camera: $error');
        }
        return;
      }
    }
    if (mounted) {
      setState(() {
        _status = _useFrontCamera
            ? 'Front camera selected.'
            : 'Rear camera selected.';
      });
    }
  }

  Future<void> _setFullScreenPreview(bool enabled) async {
    if (!mounted || _fullScreenPreview == enabled) return;
    setState(() => _fullScreenPreview = enabled);
    await SystemChrome.setEnabledSystemUIMode(
      enabled ? SystemUiMode.immersiveSticky : SystemUiMode.edgeToEdge,
    );
  }

  Widget _buildFullScreenPreview() {
    return Scaffold(
      backgroundColor: Brand.screen,
      body: Stack(
        fit: StackFit.expand,
        children: [
          if (_camera != null && _rendererReady)
            RTCVideoView(
              _renderer,
              mirror: _useFrontCamera,
              objectFit: RTCVideoViewObjectFit.RTCVideoViewObjectFitCover,
            )
          else
            const _CameraOff(),
          const Positioned(top: 16, left: 16, child: _LiveChip()),
          const Positioned(
            left: 16,
            right: 16,
            bottom: 88,
            child: _PrivacyNote(),
          ),
          Positioned(
            left: 16,
            right: 16,
            bottom: 16,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                IconButton.filledTonal(
                  tooltip: 'Switch camera',
                  onPressed: _switchCamera,
                  icon: const Icon(Icons.cameraswitch),
                ),
                FilledButton.tonalIcon(
                  onPressed: () => _setFullScreenPreview(false),
                  icon: const Icon(Icons.fullscreen_exit),
                  label: const Text('Exit full screen'),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_disposeResources());
    super.dispose();
  }

  Future<void> _disposeResources() async {
    await _stopCamera();
    await _rendererInitialization;
    await _renderer.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final active = _streaming || _starting;
    if (_fullScreenPreview) {
      return _buildFullScreenPreview();
    }
    return Scaffold(
      appBar: brandAppBar(
        title: 'PrivARcy',
        subtitle: 'Companion',
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 10),
            child: IconButton(
              tooltip: 'Scan QR Code',
              style: IconButton.styleFrom(
                backgroundColor: Colors.white.withValues(alpha: 0.12),
                foregroundColor: Colors.white,
              ),
              onPressed: active || _connecting ? null : _scanQrCode,
              icon: const Icon(Icons.qr_code_scanner),
            ),
          ),
        ],
      ),
      body: SafeArea(
        child: DecoratedBox(
          decoration: const BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [Color(0xFFEEE9FF), Brand.page],
              stops: [0.0, 0.35],
            ),
          ),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(16, 14, 16, 12),
            child: Column(
              children: [
                _StatusCard(
                  status: _status,
                  paired: _pairedPcs.isNotEmpty || _link != null,
                  connecting: _connecting,
                  streaming: _streaming,
                ),
                if (_pairedPcs.isEmpty && _link == null) ...[
                  const SizedBox(height: 10),
                  _PairingGuide(onScan: _scanQrCode),
                ],
                if (_pairedPcs.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  _SavedPcCard(
                    child: Column(
                      children: [
                        DropdownButtonFormField<String>(
                          initialValue: _selectedPcId,
                          decoration: InputDecoration(
                            labelText: 'Saved PrivARcy PC',
                            isDense: true,
                            filled: true,
                            fillColor: Colors.white,
                            prefixIcon: const Icon(Icons.computer, size: 20),
                            border: OutlineInputBorder(
                              borderRadius: BorderRadius.circular(14),
                              borderSide: const BorderSide(
                                color: Color(0xFFD9D3F5),
                              ),
                            ),
                            enabledBorder: OutlineInputBorder(
                              borderRadius: BorderRadius.circular(14),
                              borderSide: const BorderSide(
                                color: Color(0xFFD9D3F5),
                              ),
                            ),
                            focusedBorder: OutlineInputBorder(
                              borderRadius: BorderRadius.circular(14),
                              borderSide: const BorderSide(
                                color: Brand.violet,
                                width: 1.6,
                              ),
                            ),
                          ),
                          items: [
                            for (final pc in _pairedPcs)
                              DropdownMenuItem<String>(
                                value: pc.pcId,
                                child: Text(
                                  pc.name,
                                  overflow: TextOverflow.ellipsis,
                                ),
                              ),
                          ],
                          onChanged: active || _connecting
                              ? null
                              : (pcId) async {
                                  if (_client != null) {
                                    await _client!.stop();
                                    _client = null;
                                  }
                                  if (mounted) {
                                    setState(() {
                                      _selectedPcId = pcId;
                                      _link = null;
                                    });
                                  }
                                },
                        ),
                        const SizedBox(height: 10),
                        Row(
                          children: [
                            Expanded(
                              child: OutlinedButton.icon(
                                onPressed:
                                    active ||
                                        _starting ||
                                        _client?.connected == true
                                    ? null
                                    : _connectSavedPc,
                                icon: Icon(
                                  _connecting
                                      ? Icons.cancel_outlined
                                      : _client?.connected == true
                                      ? Icons.check_circle_outline
                                      : Icons.link,
                                ),
                                label: Text(
                                  _connecting
                                      ? 'Cancel'
                                      : _client?.connected == true
                                      ? 'Connected'
                                      : 'Connect to PC',
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            TextButton(
                              style: TextButton.styleFrom(
                                foregroundColor: Brand.danger,
                              ),
                              onPressed: active || _connecting
                                  ? null
                                  : _forgetSelectedPc,
                              child: const Text('Revoke'),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ],
                if (_link != null)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(
                      'Pairing with PC ${_link!.pcId.substring(0, 6)}. Camera access is not requested until you tap Start Camera.',
                      style: const TextStyle(color: Brand.muted, fontSize: 12),
                    ),
                  ),
                const SizedBox(height: 12),
                const Align(
                  alignment: Alignment.centerLeft,
                  child: Text(
                    'Phone camera preview · redacted output appears in PrivARcy on your PC',
                    style: TextStyle(color: Brand.faint, fontSize: 12),
                  ),
                ),
                const SizedBox(height: 6),
                Expanded(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(22),
                    child: ColoredBox(
                      color: Brand.screen,
                      child: _camera != null && _rendererReady
                          ? Stack(
                              fit: StackFit.expand,
                              children: [
                                RTCVideoView(
                                  _renderer,
                                  mirror: _useFrontCamera,
                                  objectFit: RTCVideoViewObjectFit
                                      .RTCVideoViewObjectFitCover,
                                ),
                                const Positioned(
                                  left: 14,
                                  top: 14,
                                  child: _LiveChip(),
                                ),
                                const Positioned(
                                  left: 14,
                                  right: 14,
                                  bottom: 14,
                                  child: _PrivacyNote(),
                                ),
                                Positioned(
                                  top: 10,
                                  right: 10,
                                  child: IconButton.filledTonal(
                                    tooltip: 'Show full-screen preview',
                                    style: IconButton.styleFrom(
                                      backgroundColor: const Color(0xB3141420),
                                      foregroundColor: Colors.white,
                                    ),
                                    onPressed: () =>
                                        _setFullScreenPreview(true),
                                    icon: const Icon(Icons.fullscreen),
                                  ),
                                ),
                              ],
                            )
                          : const _CameraOff(),
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    Expanded(
                      child: OutlinedButton.icon(
                        onPressed: active || _connecting ? null : _scanQrCode,
                        icon: const Icon(Icons.qr_code_scanner),
                        label: const Text('Scan QR Code'),
                      ),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: OutlinedButton.icon(
                        onPressed: _link == null && _selectedPcId == null
                            ? null
                            : _switchCamera,
                        icon: const Icon(Icons.cameraswitch),
                        label: Text(
                          _useFrontCamera ? 'Front camera' : 'Rear camera',
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    style: active
                        ? FilledButton.styleFrom(
                            backgroundColor: const Color(0xFFE5484D),
                            shadowColor: const Color(0xFFE5484D),
                          )
                        : null,
                    onPressed: _streaming || _starting
                        ? () => _stopCamera()
                        : (_link == null && _selectedPcId == null ||
                                  !_rendererReady ||
                                  _connecting
                              ? null
                              : _startCamera),
                    icon: Icon(active ? Icons.stop : Icons.videocam),
                    label: Text(active ? 'Stop Camera' : 'Start Camera'),
                  ),
                ),
                const SizedBox(height: 10),
                const Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Padding(
                      padding: EdgeInsets.only(top: 1, right: 6),
                      child: Icon(
                        Icons.lock_outline,
                        size: 14,
                        color: Brand.faint,
                      ),
                    ),
                    Flexible(
                      child: Text(
                        'Keep PrivARcy open on your PC. Video is sent over your local Wi-Fi; '
                        'redaction happens on the PC.',
                        textAlign: TextAlign.center,
                        style: TextStyle(color: Brand.faint, fontSize: 11.5),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _StatusCard extends StatelessWidget {
  const _StatusCard({
    required this.status,
    required this.paired,
    this.connecting = false,
    this.streaming = false,
  });

  final String status;
  final bool paired;
  final bool connecting;
  final bool streaming;

  @override
  Widget build(BuildContext context) {
    String title;
    String pill;
    Color tint;
    Color soft;
    IconData icon;
    if (streaming) {
      title = 'Streaming live';
      pill = 'Live';
      tint = Brand.ok;
      soft = Brand.okSoft;
      icon = Icons.link;
    } else if (connecting) {
      title = 'Connecting…';
      pill = 'Connecting';
      tint = Brand.violet;
      soft = Brand.violetSoft;
      icon = Icons.link;
    } else if (paired) {
      title = 'Ready';
      pill = 'Trusted';
      tint = Brand.ok;
      soft = Brand.okSoft;
      icon = Icons.link;
    } else {
      title = 'Not paired yet';
      pill = 'Not paired';
      tint = Brand.faint;
      soft = const Color(0xFFEFEFF5);
      icon = Icons.link_off;
    }
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: Brand.border),
        boxShadow: const [
          BoxShadow(
            color: Color(0x146C47FF),
            blurRadius: 14,
            offset: Offset(0, 4),
          ),
        ],
      ),
      child: Row(
        children: [
          Container(
            width: 44,
            height: 44,
            decoration: BoxDecoration(
              color: soft,
              borderRadius: BorderRadius.circular(14),
            ),
            child: Icon(icon, color: tint),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: const TextStyle(
                    fontSize: 15,
                    fontWeight: FontWeight.w700,
                    color: Brand.ink,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  status,
                  style: const TextStyle(
                    fontSize: 12.5,
                    color: Brand.muted,
                    height: 1.25,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
            decoration: BoxDecoration(
              color: soft,
              borderRadius: BorderRadius.circular(12),
            ),
            child: Text(
              pill,
              style: TextStyle(
                fontSize: 11.5,
                fontWeight: FontWeight.w700,
                color: tint,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _SavedPcCard extends StatelessWidget {
  const _SavedPcCard({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Colors.white, Color(0xFFF7F4FF)],
        ),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFFDCD4FA)),
        boxShadow: const [
          BoxShadow(
            color: Color(0x106C47FF),
            blurRadius: 12,
            offset: Offset(0, 4),
          ),
        ],
      ),
      child: child,
    );
  }
}

class _PairingGuide extends StatelessWidget {
  const _PairingGuide({required this.onScan});

  final VoidCallback onScan;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.fromLTRB(14, 11, 12, 11),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [Color(0xFFFFFFFF), Color(0xFFF4F0FF)],
        ),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFFDCD4FA)),
        boxShadow: const [
          BoxShadow(
            color: Color(0x0D6C47FF),
            blurRadius: 12,
            offset: Offset(0, 4),
          ),
        ],
      ),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Pair with your PC',
                  style: TextStyle(
                    color: Brand.ink,
                    fontSize: 14,
                    fontWeight: FontWeight.w800,
                    letterSpacing: -0.2,
                  ),
                ),
                const SizedBox(height: 6),
                for (final step in const [
                  'Open PrivARcy on your computer',
                  'Choose Live Camera and show its QR code',
                  'Scan the code here to link securely',
                ])
                  Padding(
                    padding: const EdgeInsets.only(bottom: 3),
                    child: Text(
                      step,
                      style: const TextStyle(
                        color: Brand.muted,
                        fontSize: 11,
                        height: 1.15,
                      ),
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          Material(
            color: Brand.violetSoft,
            borderRadius: BorderRadius.circular(14),
            child: InkWell(
              onTap: onScan,
              borderRadius: BorderRadius.circular(14),
              child: const Padding(
                padding: EdgeInsets.all(12),
                child: Icon(
                  Icons.qr_code_scanner_rounded,
                  color: Brand.violet,
                  size: 23,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _CameraOff extends StatelessWidget {
  const _CameraOff();

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 72,
            height: 72,
            decoration: BoxDecoration(
              color: const Color(0x1FA996FF),
              borderRadius: BorderRadius.circular(24),
              border: Border.all(color: const Color(0x4DA996FF)),
            ),
            child: const Icon(
              Icons.videocam_outlined,
              color: Brand.lilac,
              size: 34,
            ),
          ),
          const SizedBox(height: 14),
          const Text(
            'Camera is off',
            style: TextStyle(
              color: Color(0xFFE8E4FF),
              fontSize: 14,
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: 4),
          const Text(
            'Preview appears here.',
            style: TextStyle(color: Color(0xFF8C86AD), fontSize: 12),
          ),
        ],
      ),
    );
  }
}

class _LiveChip extends StatelessWidget {
  const _LiveChip();

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: const Color(0x9E0A0A12),
        borderRadius: BorderRadius.circular(14),
      ),
      child: const Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          DecoratedBox(
            decoration: BoxDecoration(
              color: Brand.rec,
              shape: BoxShape.circle,
              boxShadow: [BoxShadow(color: Brand.rec, blurRadius: 6)],
            ),
            child: SizedBox(width: 8, height: 8),
          ),
          SizedBox(width: 6),
          Text(
            'LIVE',
            style: TextStyle(
              color: Colors.white,
              fontSize: 11.5,
              fontWeight: FontWeight.w700,
              letterSpacing: 0.4,
            ),
          ),
        ],
      ),
    );
  }
}

class _PrivacyNote extends StatelessWidget {
  const _PrivacyNote();

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
      decoration: BoxDecoration(
        color: const Color(0x9E0A0A12),
        borderRadius: BorderRadius.circular(14),
      ),
      child: const Row(
        children: [
          Icon(Icons.lock_outline, size: 16, color: Brand.lilac),
          SizedBox(width: 8),
          Expanded(
            child: Text(
              'Redacted on your PC · video stays on your Wi-Fi',
              style: TextStyle(color: Color(0xFFEDE9FF), fontSize: 12),
            ),
          ),
        ],
      ),
    );
  }
}

class PairingScannerPage extends StatefulWidget {
  const PairingScannerPage({super.key});

  @override
  State<PairingScannerPage> createState() => _PairingScannerPageState();
}

class _PairingScannerPageState extends State<PairingScannerPage> {
  final MobileScannerController _scanner = MobileScannerController(
    autoStart: true,
    formats: const [BarcodeFormat.qrCode],
    detectionSpeed: DetectionSpeed.noDuplicates,
  );
  bool _handled = false;

  void _onDetect(BarcodeCapture capture) {
    if (_handled || capture.barcodes.isEmpty) {
      return;
    }
    final value = capture.barcodes.first.rawValue;
    if (value == null) {
      return;
    }
    _handled = true;
    unawaited(_scanner.stop());
    Navigator.of(context).pop(value);
  }

  @override
  void dispose() {
    unawaited(_scanner.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: brandAppBar(
        title: 'Scan PrivARcy QR',
        subtitle: 'Pair this phone with your PC',
        showLogo: false,
      ),
      body: Stack(
        fit: StackFit.expand,
        children: [
          MobileScanner(controller: _scanner, onDetect: _onDetect),
          const IgnorePointer(child: _ScanOverlay()),
          Positioned(
            left: 24,
            right: 24,
            bottom: 36,
            child: Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: const Color(0xC7100E20),
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: const Color(0x59A996FF)),
              ),
              child: const Text(
                'Point your phone at the QR code shown in PrivARcy on your PC.',
                textAlign: TextAlign.center,
                style: TextStyle(
                  color: Colors.white,
                  fontWeight: FontWeight.w600,
                  height: 1.3,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Dimmed camera with a violet scan window and a moving scan line.
class _ScanOverlay extends StatefulWidget {
  const _ScanOverlay();

  @override
  State<_ScanOverlay> createState() => _ScanOverlayState();
}

class _ScanOverlayState extends State<_ScanOverlay>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 2200),
  )..repeat(reverse: true);

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _controller,
      builder: (context, _) => CustomPaint(
        painter: _ScanOverlayPainter(_controller.value),
        size: Size.infinite,
      ),
    );
  }
}

class _ScanOverlayPainter extends CustomPainter {
  _ScanOverlayPainter(this.t);

  final double t;

  @override
  void paint(Canvas canvas, Size size) {
    const side = 260.0;
    final center = Offset(size.width / 2, size.height / 2 - 30);
    final window = RRect.fromRectAndRadius(
      Rect.fromCenter(center: center, width: side, height: side),
      const Radius.circular(26),
    );
    final dim = Path()
      ..addRect(Offset.zero & size)
      ..addRRect(window)
      ..fillType = PathFillType.evenOdd;
    canvas.drawPath(dim, Paint()..color = const Color(0x8C06060C));

    final corner = Paint()
      ..color = const Color(0xFFA996FF)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4
      ..strokeCap = StrokeCap.round;
    const len = 44.0;
    void bracket(double x, double y, double dx, double dy) {
      canvas.drawLine(Offset(x, y), Offset(x + dx * len, y), corner);
      canvas.drawLine(Offset(x, y), Offset(x, y + dy * len), corner);
    }

    bracket(window.left, window.top, 1, 1);
    bracket(window.right, window.top, -1, 1);
    bracket(window.left, window.bottom, 1, -1);
    bracket(window.right, window.bottom, -1, -1);

    final y = window.top + 14 + (side - 28) * t;
    final beam = Paint()
      ..strokeWidth = 3
      ..shader = const LinearGradient(
        colors: [Color(0x00A996FF), Color(0xFFC4B8FF), Color(0x00A996FF)],
      ).createShader(Rect.fromLTWH(window.left, y, side, 3));
    canvas.drawLine(
      Offset(window.left + 14, y),
      Offset(window.right - 14, y),
      beam,
    );
  }

  @override
  bool shouldRepaint(covariant _ScanOverlayPainter old) => old.t != t;
}
