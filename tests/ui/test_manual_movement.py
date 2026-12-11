import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from privarcy.app.canvas import FrameCanvas
from privarcy.app.manual_blur import ManualBlurPanel
from privarcy.pipeline.plan import EditPlan


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def _panel():
    info = {"width": 300, "height": 200, "duration": 3.0}
    panel = ManualBlurPanel(lambda: info, lambda: 0.0)
    panel.bind_plan(EditPlan())
    return panel


def test_right_drag_moves_manual_region_on_preview(qapp):
    panel = _panel()
    panel.add_box(50, 50, 100, 100)
    region = panel.plan.manual[0]

    canvas = FrameCanvas()
    canvas.resize(600, 400)
    canvas.set_frame(np.zeros((200, 300, 3), dtype=np.uint8))
    panel.mode_changed.connect(canvas.set_mode)
    panel.changed.connect(lambda: canvas.set_marks(panel.marks(0.0)))
    move_started = []
    canvas.mark_move_started.connect(lambda: move_started.append(True))
    canvas.mark_selected.connect(panel.select_region)
    canvas.mark_moved.connect(panel.move_region)
    panel.activate(True)
    canvas.set_marks(panel.marks(0.0))
    canvas.show()
    qapp.processEvents()

    assert len(canvas.marks) == 1
    drawn = canvas.to_widget(region.box(300, 200))
    start = QPoint(round(drawn.center().x()), round(drawn.center().y()))
    assert canvas.mark_at(*canvas.to_image(start)) is not None
    finish = start + QPoint(40, 20)
    QTest.mousePress(canvas, Qt.RightButton, pos=start)
    assert canvas._mark_drag is not None
    QApplication.sendEvent(
        canvas,
        QMouseEvent(QEvent.MouseMove, QPointF(finish), Qt.NoButton, Qt.RightButton, Qt.NoModifier),
    )
    assert canvas._mark_drag["current"] != canvas._mark_drag["origin"]
    QTest.mouseRelease(canvas, Qt.RightButton, pos=finish)

    assert move_started == [True]
    assert panel._selected_region is region
    assert np.allclose(region.box(300, 200), (70, 60, 120, 110), atol=1)
    canvas.close()
    panel.close()


def test_moving_freehand_region_keeps_shape_and_clamps_to_frame(qapp):
    panel = _panel()
    panel.tiles["brush"].setChecked(True)
    panel.add_stroke([(100, 80), (140, 90), (170, 100)])
    region = panel.plan.manual[0]
    original_points = list(region.points)
    original_box = region.box(300, 200)
    region._masks[(300, 200)] = np.ones((200, 300), dtype=np.uint8)
    dx_fraction = (300 - original_box[2]) / 300
    dy_fraction = -original_box[1] / 200

    panel.move_region(region, 1000, -1000)

    assert region.points == [(x + dx_fraction, y + dy_fraction) for x, y in original_points]
    assert region.box(300, 200)[1] == 0 and region.box(300, 200)[2] == 300
    assert not region._masks
    panel.close()


def test_long_drawings_list_scrolls_and_preview_click_selects_matching_drawing(qapp):
    panel = _panel()
    panel.resize(1000, 1200)
    panel.show()
    for index in range(18):
        x = 5 + (index % 8) * 32
        y = 5 + (index // 8) * 45
        panel.add_box(x, y, x + 24, y + 24)

    qapp.processEvents()
    scrollbar = panel.list_scroll.verticalScrollBar()
    assert panel.list_scroll.maximumHeight() == 390
    assert scrollbar.maximum() > 0
    assert scrollbar.value() == scrollbar.maximum()

    canvas = FrameCanvas()
    canvas.resize(600, 400)
    canvas.set_frame(np.zeros((200, 300, 3), dtype=np.uint8))
    panel.changed.connect(lambda: canvas.set_marks(panel.marks(0.0)))
    canvas.mark_selected.connect(panel.select_region)
    panel.activate(True)
    canvas.set_marks(panel.marks(0.0))
    canvas.show()
    qapp.processEvents()

    selected = panel.plan.manual[5]
    target = canvas.to_widget(selected.box(300, 200))
    click = QPoint(round(target.center().x()), round(target.center().y()))
    QTest.mouseClick(canvas, Qt.LeftButton, pos=click)
    qapp.processEvents()

    assert panel._selected_region is selected
    assert panel._drawing_rows[id(selected)].property("selected") is True
    assert 0 < scrollbar.value() < scrollbar.maximum()
    canvas.close()
    panel.close()
