import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:privarcy_companion/main.dart';

void main() {
  testWidgets('intro stays centered and fits portrait and landscape screens', (
    tester,
  ) async {
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    for (final size in [
      const Size(320, 568),
      const Size(390, 844),
      const Size(844, 390),
      const Size(280, 400),
    ]) {
      tester.view.physicalSize = size;
      await tester.pumpWidget(const MaterialApp(home: SplashGate()));

      final contentRect = tester.getRect(
        find.byKey(const ValueKey('splash-content')),
      );
      final statusRect = tester.getRect(find.text('Starting camera…'));
      expect(contentRect.center.dx, closeTo(size.width / 2, 1));
      expect(contentRect.center.dy, closeTo(size.height / 2, 1));
      expect(contentRect.left, greaterThanOrEqualTo(0));
      expect(contentRect.right, lessThanOrEqualTo(size.width));
      expect(statusRect.top, greaterThanOrEqualTo(0));
      expect(statusRect.bottom, lessThanOrEqualTo(size.height));
      expect(tester.takeException(), isNull);
    }

    await tester.pumpWidget(const SizedBox.shrink());
  });
}
