from types import SimpleNamespace

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from privarcy.app.pages.review import ReviewPage


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def test_empty_review_queue_cards_keep_a_consistent_height(qapp):
    page = ReviewPage(SimpleNamespace())

    assert page.list.count() == 0
    assert page.list_card.minimumHeight() == 600
    assert page.list_card.maximumHeight() == 600
    assert page.detail.minimumHeight() == 600
    assert page.list.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded

    page.close()


def test_many_review_items_scroll_inside_the_fixed_list_card(qapp):
    page = ReviewPage(SimpleNamespace())
    page.items = [
        {
            "id": f"review-{index}", "job_id": "job-1", "job_name": "clip.mp4",
            "label": "id_card", "frame": index, "time": "00:00:01", "bbox": (1, 2, 30, 40),
            "confidence": 0.7, "image_path": "",
        }
        for index in range(20)
    ]
    page._populate()
    page.show()
    qapp.processEvents()

    assert page.list_card.height() == 600
    assert page.list.verticalScrollBar().maximum() > 0

    page.close()
