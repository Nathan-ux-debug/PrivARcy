"""Application shell: big SaaS sidebar (with hover menus) + page stack + loading / error states."""

from __future__ import annotations

import json
import os
import time

from PyQt5.QtCore import QEasingCurve, QEvent, QSettings, QSize, Qt, QTimer, QUrl, QVariantAnimation
from PyQt5.QtGui import QDesktopServices, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import privarcy
from privarcy import paths

from . import fx, theme
from .flyout import FlyoutMenu, HoverController
from .icons import make_icon
from .sound_feedback import saved_sound_volume
from .splash import SplashScene
from .widgets import button, label
from .workers import BackendLoader

NAV = [
    ("Dashboard", "dashboard"), ("Video Processing", "video"), ("Live Camera", "camera"), ("Review Queue", "review"),
    ("Correction Log", "log"), ("History & Outputs", "history"),
]
SIDEBAR_WIDTH = theme.SIDEBAR_WIDTH
SPLASH_MIN_SECONDS = 1.8        # brief intro hold (click splash or set PRIVARCY_SKIP_SPLASH=1 to skip)
ICON = 22
SETTINGS_MENU = [("redaction", "settings", "Redaction Defaults"), ("classes", "target", "Detection Classes"),
                 ("thresholds", "settings", "Confidence Thresholds"), ("camera", "camera", "Camera Defaults"),
                 ("storage", "folder", "Output & Storage"), ("engines", "cpu", "Models & Engines"), ("privacy", "lock", "Privacy")]


class MainWindow(QMainWindow):
    def __init__(self, logo_path: str = "", autoload: bool = True, settings: QSettings | None = None) -> None:
        super().__init__()
        self.setWindowTitle("PrivARcy")
        self.resize(1360, 820)
        self.setMinimumSize(980, 640)
        self.logo_path = logo_path
        if logo_path:
            pm = QPixmap(logo_path)
            if not pm.isNull():
                self.setWindowIcon(QIcon(pm))
        self.settings = settings or QSettings("PrivARcy", "Dashboard2")
        self.sound_feedback = getattr(QApplication.instance(), "_sound_feedback", None)
        if self.sound_feedback is not None:
            self.sound_feedback.set_hover_volume(
                saved_sound_volume(self.settings, "hover_sound_volume", "hover_sound_enabled", "hover_sounds", 12)
            )
            self.sound_feedback.set_click_volume(
                saved_sound_volume(self.settings, "click_sound_volume", "click_sound_enabled", "click_sounds", 16)
            )
        self.service = None
        self.pages: dict = {}
        self.nav_buttons: dict = {}
        self.current = "Dashboard"
        self._busy = 0
        self._loader = None
        self._splash_t0 = time.monotonic()

        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        self.top_stack = QStackedWidget()
        outer.addWidget(self.top_stack)
        self.top_stack.addWidget(self._build_loading())   # 0
        self.top_stack.addWidget(self._build_error())     # 1
        self.top_stack.addWidget(self._build_app())       # 2
        if autoload:
            self.start_loading()

    # ------------------------------------------------------------ load states
    def _build_loading(self) -> QWidget:
        self.splash = SplashScene(self.logo_path)
        self.loading_text = self.splash            # same setText() API as the old label
        self.splash.setText("Preparing the workspace…")
        return self.splash

    def _build_error(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(12)
        t = label("PrivARcy could not start", "PageTitle")
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)
        self.error_text = label("", "Muted", wrap=True)
        self.error_text.setMaximumWidth(720)
        self.error_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.error_text, alignment=Qt.AlignHCenter)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(button("Try again", "Primary", callback=self.start_loading))
        row.addWidget(button("Quit", "", callback=self.close))
        row.addStretch()
        lay.addLayout(row)
        return w

    def start_loading(self) -> None:
        self._splash_t0 = time.monotonic()
        self.splash.restart()
        self.top_stack.setCurrentIndex(0)
        self._loader = BackendLoader()
        self._loader.loaded.connect(self._on_loaded)
        self._loader.failed.connect(self._on_failed)
        self._loader.start()

    def _on_failed(self, message: str) -> None:
        self.error_text.setText(message)
        self.top_stack.setCurrentIndex(1)

    def _on_loaded(self, service) -> None:
        """Hold the start-up scene briefly so its animation can play, then reveal the app."""
        skip = os.environ.get("PRIVARCY_SKIP_SPLASH", "").strip().lower() in ("1", "true", "yes")
        remaining = 0.0 if skip else (SPLASH_MIN_SECONDS - (time.monotonic() - self._splash_t0) if fx.enabled() else 0.0)
        if remaining > 0.05 and self.top_stack.currentIndex() == 0 and self.isVisible():
            self._pending_service = service
            self._splash_timer = QTimer(self)
            self._splash_timer.setSingleShot(True)
            self._splash_timer.timeout.connect(self._reveal_pending)
            self._splash_timer.start(int(remaining * 1000))
            self.splash.installEventFilter(self)
        else:
            self._reveal(service)

    def _reveal_pending(self) -> None:
        service = getattr(self, "_pending_service", None)
        if service is None:
            return
        self._pending_service = None
        timer = getattr(self, "_splash_timer", None)
        if timer is not None:
            timer.stop()
        self._reveal(service)

    def _reveal(self, service) -> None:
        self.service = service
        self._restore_settings()
        stored_face_mode = str(self.settings.value("default_face_mode", "auto"))
        self.default_face_mode = stored_face_mode if stored_face_mode in ("auto", "selected") else "auto"
        if self.default_face_mode != stored_face_mode:
            self.settings.setValue("default_face_mode", self.default_face_mode)
        from .pages.corrections import CorrectionsPage
        from .pages.dashboard import DashboardPage
        from .pages.history import HistoryPage
        from .pages.live import LivePage
        from .pages.review import ReviewPage
        from .pages.settings import SettingsPage
        from .pages.video import VideoPage

        classes = {"Dashboard": DashboardPage, "Video Processing": VideoPage, "Live Camera": LivePage, "Review Queue": ReviewPage,
                   "Correction Log": CorrectionsPage, "History & Outputs": HistoryPage, "Settings": SettingsPage}
        for name, cls in classes.items():
            page = cls(self)
            self.pages[name] = page
            self.page_stack.addWidget(page)
        fx.stagger(self.pages["Dashboard"].body)
        self.top_stack.setCurrentIndex(2)
        fx.fade_in(self.app_widget, 520)
        if self.settings.value("sidebar_collapsed", False) in (True, "true"):
            self.set_collapsed(True)
        self.navigate("Dashboard")
        self.refresh_badges()
        self.refresh_status()

    # ------------------------------------------------------------------ layout
    def _build_app(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.sidebar = sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(SIDEBAR_WIDTH)
        sidebar.installEventFilter(self)
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(14, 16, 14, 14)
        sl.setSpacing(5)

        self.brand = brand = QFrame()
        brand.setObjectName("SidebarBrand")
        bl = QHBoxLayout(brand)
        bl.setContentsMargins(12, 10, 12, 10)
        bl.setSpacing(12)
        self.brand_layout = bl
        mark = QLabel()
        mark.setFixedSize(34, 34)
        mark.setAlignment(Qt.AlignCenter)
        pm = QPixmap(self.logo_path) if self.logo_path else QPixmap()
        if not pm.isNull():
            mark.setPixmap(pm.scaled(34, 34, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            mark.setPixmap(make_icon("shield", "#FFFFFF", 22).pixmap(22, 22))
            mark.setStyleSheet("background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #8A6CFF, stop:1 #5B3DF5); border-radius: 10px;")
        bl.addWidget(mark)
        self.brand_name = QLabel("PrivARcy")
        self.brand_name.setObjectName("BrandName")
        bl.addWidget(self.brand_name, 1)
        sl.addWidget(brand)
        sl.addSpacing(12)

        for text, icon in NAV:
            sl.addWidget(self._nav_button(text, icon))
        sl.addStretch(1)

        self.status_pill = QPushButton("  Checking models…")
        self.status_pill.setObjectName("SidebarPill")
        self.status_pill.setCursor(Qt.PointingHandCursor)
        self.status_pill.setIcon(make_icon("warn", "#FBBF24", 20))
        self.status_pill.clicked.connect(lambda: self.open_settings("engines"))
        sl.addWidget(self.status_pill)
        self.new_job_btn = QPushButton("  New job")
        self.new_job_btn.setObjectName("SidebarPrimary")
        self.new_job_btn.setIcon(make_icon("plus", "#FFFFFF", 20))
        self.new_job_btn.setCursor(Qt.PointingHandCursor)
        self.new_job_btn.clicked.connect(lambda: self.navigate("Dashboard"))
        fx.glow(self.new_job_btn)
        sl.addWidget(self.new_job_btn)
        self.activity_btn = self._plain_nav("Activity", "bell", lambda: self.navigate("History & Outputs"), checkable=False)
        sl.addWidget(self.activity_btn)
        self.settings_btn = self._plain_nav("Settings", "settings", lambda: self.navigate("Settings"))
        self.nav_buttons["Settings"] = self.settings_btn
        self.settings_btn.setProperty("page", "Settings")
        sl.addWidget(self.settings_btn)
        self.profile_btn = QPushButton("  Local workspace")
        self.profile_btn.setObjectName("SidebarProfile")
        self.profile_btn.setIcon(make_icon("user", "#B8B8D0", 24))
        self.profile_btn.setCursor(Qt.PointingHandCursor)
        sl.addWidget(self.profile_btn)
        self.busy_label = QLabel("Local processing")
        self.busy_label.setObjectName("SidebarMeta")
        self.busy_label.setContentsMargins(12, 2, 0, 0)
        sl.addWidget(self.busy_label)

        self.nav_indicator = fx.SlidingHighlight(sidebar)
        self.nav_indicator.lower()
        self._pulse = fx.Pulse(lambda a: self.busy_label.setStyleSheet(f"color: rgba(140, 116, 255, {a:.2f});"))
        self._collapse_anim = None
        self.page_stack = QStackedWidget()
        lay.addWidget(sidebar)
        lay.addWidget(self.page_stack, 1)
        self.page_stack.setObjectName("PageStack")
        self.page_stack.setStyleSheet("QStackedWidget#PageStack { background: qradialgradient(cx:0.82, cy:0, radius:0.75, fx:0.82, fy:0, stop:0 #EAE3FF, stop:0.45 #F6F3FF, stop:1 #FAFAFC); }")
        self.app_widget = w
        self._build_flyouts(w)
        self.collapse_btn = QPushButton(w)
        self.collapse_btn.setObjectName("Collapse")
        self.collapse_btn.setCursor(Qt.PointingHandCursor)
        self.collapse_btn.setToolTip("Collapse or expand the sidebar")
        self.collapse_btn.clicked.connect(lambda: self.set_collapsed(not self.collapsed))
        self.collapsed = False
        self.review_badge = QLabel("", self.nav_buttons["Review Queue"])
        self.review_badge.setObjectName("ReviewBadge")
        self.review_badge.setAlignment(Qt.AlignCenter)
        self.review_badge.setFixedSize(20, 20)
        self.review_badge.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.review_badge.hide()
        self._place_collapse()
        return w

    # ------------------------------------------------------------------ hover menus
    def _build_flyouts(self, host: QWidget) -> None:
        settings_menu = FlyoutMenu(host, "App Settings")
        for key, icon, text in SETTINGS_MENU:
            settings_menu.add_item(key, icon, text, lambda k=key: self.open_settings(k))
        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(8, 8, 8, 8)
        hl.setSpacing(12)
        avatar = QLabel()
        avatar.setFixedSize(44, 44)
        avatar.setAlignment(Qt.AlignCenter)
        avatar.setStyleSheet("background:#2B2B3F;border-radius:22px;")
        avatar.setPixmap(make_icon("user", "#B8B8D0", 26).pixmap(26, 26))
        hl.addWidget(avatar)
        who = QVBoxLayout()
        who.setSpacing(1)
        name = QLabel("Local workspace")
        name.setObjectName("FlyoutName")
        sub = QLabel("Everything stays on this device")
        sub.setStyleSheet("font-size:12px;color:#8A8AA3;background:transparent;")
        who.addWidget(name)
        who.addWidget(sub)
        hl.addLayout(who, 1)
        profile_menu = FlyoutMenu(host, header=header)
        profile_menu.add_item("prefs", "user", "Preferences", lambda: self.open_settings("redaction"))
        profile_menu.add_item("about", "shield", "About PrivARcy", self.show_about)
        profile_menu.section("Resources")
        profile_menu.add_item("docs", "doc", "Documentation", lambda: self._open_project_file("docs"))
        profile_menu.add_item("changelog", "log", "Changelog", lambda: self._open_project_file("CHANGELOG.md"))
        profile_menu.section("Get help")
        profile_menu.add_item("diag", "bug", "Copy diagnostics for a bug report", self.copy_diagnostics)
        self.settings_menu, self.profile_menu = settings_menu, profile_menu
        self.settings_hover = HoverController(self.settings_btn, settings_menu, host)
        self.profile_hover = HoverController(self.profile_btn, profile_menu, host)

    def _plain_nav(self, text: str, icon: str, callback, checkable: bool = True) -> QPushButton:
        b = QPushButton("  " + text)
        b.setObjectName("NavButton")
        b.setCheckable(checkable)
        b.setCursor(Qt.PointingHandCursor)
        b.setIcon(make_icon(icon, theme.SIDEBAR_TEXT, ICON))
        b.setIconSize(QSize(ICON, ICON))
        b.setProperty("icon_name", icon)
        b.setProperty("label", text)
        b.clicked.connect(lambda _=False: callback())
        return b

    def open_settings(self, section: str = "") -> None:
        self.navigate("Settings")
        page = self.pages.get("Settings")
        if page is not None and hasattr(page, "focus_section"):
            page.focus_section(section)

    def show_about(self) -> None:
        QMessageBox.information(self, "About PrivARcy", f"PrivARcy {privarcy.__version__}\n\nLocal-first privacy redaction.\n"
                                f"Data folder: {paths.data_dir()}\nModels folder: {paths.models_dir()}")

    def _open_project_file(self, name: str) -> None:
        root = paths.project_root()
        target = (root / name) if root else None
        if target is not None and target.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        else:
            QMessageBox.information(self, "Not found", f"{name} is not available in this installation.")

    def copy_diagnostics(self) -> None:
        if self.service is None:
            return
        info = self.service.diagnostics()
        info["version"] = privarcy.__version__
        QApplication.clipboard().setText(json.dumps(info, indent=2, default=str))
        QMessageBox.information(self, "Copied", "Diagnostics were copied to the clipboard. They contain no video content or camera passwords.")

    # ------------------------------------------------------------------ collapse
    def eventFilter(self, obj, event) -> bool:
        if obj is getattr(self, "splash", None) and event.type() == QEvent.MouseButtonRelease:
            self._reveal_pending()
            return True
        if obj is getattr(self, "sidebar", None):
            if event.type() == QEvent.Enter and self.collapsed:
                self.set_collapsed(False)
            elif event.type() == QEvent.Leave and not self.collapsed:
                self.set_collapsed(True)
        return super().eventFilter(obj, event)

    def _place_collapse(self) -> None:
        if hasattr(self, "collapse_btn"):
            self.collapse_btn.move(self.sidebar.width() - 13, 78)
            self.collapse_btn.setIcon(make_icon("chevron-right" if self.collapsed else "chevron-left", "#B8B8CE", 14))
            self.collapse_btn.raise_()

    def _apply_collapsed_texts(self, collapsed: bool) -> None:
        self.brand_name.setVisible(not collapsed)
        self.brand_layout.setContentsMargins(0 if collapsed else 12, 0 if collapsed else 10,
                                             0 if collapsed else 12, 0 if collapsed else 10)
        self.brand_layout.setAlignment(Qt.AlignCenter if collapsed else Qt.AlignVCenter)
        self.busy_label.setVisible(not collapsed)
        for btn, text in [(b, b.property("label") or b.property("page")) for b in self.nav_buttons.values()] + [(self.activity_btn, "Activity")]:
            btn.setText("" if collapsed else "  " + str(text).replace("&", "&&"))
            btn.setToolTip(str(text) if collapsed else "")
            btn.setFixedWidth(50 if collapsed else SIDEBAR_WIDTH - 28)
            btn.setStyleSheet("text-align: center; padding-left: 0; padding-right: 0;" if collapsed else "")
        self._position_review_badge()
        self.new_job_btn.setText("" if collapsed else "  New job")
        self.profile_btn.setText("" if collapsed else "  Local workspace")
        self.status_pill.setText("" if collapsed else self._pill_text)
        for btn in (self.new_job_btn, self.profile_btn, self.status_pill):
            btn.setFixedWidth(50 if collapsed else SIDEBAR_WIDTH - 28)
            btn.setStyleSheet("text-align: center; padding-left: 0; padding-right: 0;" if collapsed else "")
        self.refresh_badges()

    def set_collapsed(self, collapsed: bool, animate: bool | None = None) -> None:
        """Collapse to an icon rail or expand. Animated (width glides, labels hide/show at the right moment) unless disabled."""
        target = theme.SIDEBAR_COLLAPSED if collapsed else SIDEBAR_WIDTH
        animate = (fx.enabled() and self.isVisible()) if animate is None else animate
        self.collapsed = collapsed
        self.settings.setValue("sidebar_collapsed", collapsed)
        if self._collapse_anim is not None:
            self._collapse_anim.stop()
        if not animate or self.sidebar.width() == target:
            self.sidebar.setFixedWidth(target)
            self._apply_collapsed_texts(collapsed)
            self._place_collapse()
            self.nav_indicator.sync(False)
            return
        if collapsed:
            self._apply_collapsed_texts(True)             # labels go first, then the rail narrows
        anim = QVariantAnimation(self)
        anim.setDuration(320)
        anim.setEasingCurve(QEasingCurve.InOutCubic)
        anim.setStartValue(self.sidebar.width())
        anim.setEndValue(target)
        restored = {"done": collapsed}

        def step(value) -> None:
            self.sidebar.setFixedWidth(int(value))
            self._place_collapse()
            self.nav_indicator.sync(False)
            if not restored["done"] and int(value) >= SIDEBAR_WIDTH - 24:      # wide enough for the labels again
                restored["done"] = True
                self._apply_collapsed_texts(False)
                fx.fade_in(self.brand_name, 200)

        anim.valueChanged.connect(step)

        def finish() -> None:
            if not restored["done"]:
                self._apply_collapsed_texts(self.collapsed)
            self.nav_indicator.sync(False)

        anim.finished.connect(finish)
        self._collapse_anim = anim
        anim.start()

    def set_focus_window(self, on: bool) -> None:
        """Real full screen for the live picture: hide the sidebar and fill the display; restore on exit."""
        if on:
            self._was_maximized = self.isMaximized()
            self.sidebar.hide()
            self.collapse_btn.hide()
            self.showFullScreen()
        elif self.isFullScreen() or not self.sidebar.isVisible():
            self.sidebar.show()
            self.collapse_btn.show()
            self._place_collapse()
            if getattr(self, "_was_maximized", True):
                self.showMaximized()
            else:
                self.showNormal()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_collapse()
        self._position_review_badge()

    def _position_review_badge(self) -> None:
        badge = getattr(self, "review_badge", None)
        button = self.nav_buttons.get("Review Queue")
        if badge is not None and button is not None:
            badge.move(button.width() - badge.width() - 3, 2)
            badge.raise_()

    # ------------------------------------------------------------------ status pill
    _pill_text = "  Checking models…"

    def refresh_status(self) -> None:
        if self.service is None:
            return
        diag = self.service.diagnostics()
        ocr_ok = diag["ocr"]["available"]
        offline_ready = diag["models"]["offline"]["loaded"]
        realtime_ready = diag["models"]["realtime"]["loaded"]
        if not offline_ready and not realtime_ready:
            text, ok, icon = "  Models load on use", True, "check"
        elif not ocr_ok:
            text, ok, icon = "  OCR unavailable", False, "warn"
        elif offline_ready and realtime_ready:
            text, ok, icon = "  Models ready", True, "check"
        elif offline_ready:
            text, ok, icon = "  Offline model ready", True, "check"
        else:
            text, ok, icon = "  Real-time model ready", True, "check"
        self._pill_text = text
        self.status_pill.setText("" if self.collapsed else text)
        self.status_pill.setProperty("ok", ok)
        self.status_pill.setIcon(make_icon(icon, "#5BD28C" if ok else "#FBBF24", 20))
        self.status_pill.setToolTip("" if ocr_ok else diag["ocr"]["reason"])
        self.status_pill.style().unpolish(self.status_pill)
        self.status_pill.style().polish(self.status_pill)

    def _nav_button(self, text: str, icon: str) -> QPushButton:
        b = QPushButton("  " + text.replace("&", "&&"))
        b.setObjectName("NavButton")
        b.setCheckable(True)
        b.setCursor(Qt.PointingHandCursor)
        b.setIcon(make_icon(icon, theme.SIDEBAR_TEXT, ICON))
        b.setIconSize(QSize(ICON, ICON))
        b.setProperty("icon_name", icon)
        b.setProperty("page", text)
        b.setProperty("label", text)
        b.clicked.connect(lambda _=False, t=text: self.navigate(t))
        self.nav_buttons[text] = b
        return b

    # -------------------------------------------------------------- navigation
    def navigate(self, name: str) -> None:
        if self.service is None or name not in self.pages:
            return
        old = self.pages.get(self.current)
        if old is not None and self.current != name:
            old.on_hide()
        self.current = name
        page = self.pages[name]
        if self.page_stack.currentWidget() is not page:
            fx.stagger(page.body)                         # cascade the new page in (set up before it is shown)
        self.page_stack.setCurrentWidget(page)
        for text, b in self.nav_buttons.items():
            active = text == name
            b.setChecked(active)
            b.setIcon(make_icon(b.property("icon_name"), "#FFFFFF" if active else theme.SIDEBAR_TEXT, ICON))
        if name in self.nav_buttons:
            self.nav_indicator.follow(self.nav_buttons[name])
        self.pages[name].on_show()
        for menu in (getattr(self, "settings_menu", None), getattr(self, "profile_menu", None)):
            if menu is not None:
                menu.hide()

    def open_video(self, path: str) -> None:
        self.navigate("Video Processing")
        self.pages["Video Processing"].set_video(path)

    def set_busy(self, busy: bool) -> None:
        self._busy += 1 if busy else -1
        self._busy = max(0, self._busy)
        self.busy_label.setText("● Working…" if self._busy else "Local processing")
        if self._busy:
            self.busy_label.setStyleSheet("color: #8C74FF;")
            self._pulse.start()
        else:
            self._pulse.stop()
            self.busy_label.setStyleSheet("")

    def refresh_badges(self) -> None:
        if self.service is None:
            return
        n = self.service.overview()["pending_review"]
        self.review_badge.setText(str(n) if n < 100 else "99+")
        self.review_badge.setVisible(n > 0)
        self.nav_buttons["Review Queue"].setToolTip(f"Review Queue ({n} pending)" if n else "Review Queue")
        self._position_review_badge()

    def settings_changed(self) -> None:
        settings_page = self.pages.get("Settings")
        if settings_page is not None and self.current != "Settings":
            settings_page._load()

    # -------------------------------------------------------------- persistence
    _KEYS = ("redaction_method", "screen_policy", "hold_missed_detections", "temporal_smoothing",
             "ocr_enabled", "detection_interval", "live_ocr_enabled")

    def persist_settings(self) -> None:
        c = self.service.config
        for k in self._KEYS:
            self.settings.setValue(k, getattr(c, k))
        self.settings.setValue("enabled_classes", sorted(c.enabled_classes))

    def _restore_settings(self) -> None:
        def b(v): return v if isinstance(v, bool) else str(v).lower() == "true"
        s, values = self.settings, {}
        casts = {"hold_missed_detections": b, "ocr_enabled": b, "live_ocr_enabled": b, "temporal_smoothing": int, "detection_interval": int}
        for k in self._KEYS:
            if s.contains(k):
                try:
                    v = s.value(k)
                    values[k] = casts.get(k, str)(v)
                except (TypeError, ValueError):
                    pass
        if s.contains("enabled_classes"):
            v = s.value("enabled_classes")
            values["enabled_classes"] = set(v if isinstance(v, list) else [v])
        if values:
            self.service.update_settings(**values)
        default_offline_model = str(self.service.model_paths["offline"])
        default_realtime_model = str(self.service.model_paths["realtime"])
        self.service.configure_models(
            str(s.value("offline_model_path", default_offline_model)),
            str(s.value("realtime_model_path", default_realtime_model)),
        )

    # ------------------------------------------------------------------- close
    def closeEvent(self, event) -> None:
        if self._busy:
            ans = QMessageBox.question(self, "Quit PrivARcy", "Work is still running. Stop it and quit?")
            if ans != QMessageBox.Yes:
                event.ignore()
                return
        for page in self.pages.values():
            try:
                page.shutdown()
            except Exception:
                pass
        if self.service is not None:
            self.service.shutdown()
        super().closeEvent(event)
