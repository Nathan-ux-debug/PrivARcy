"""Instant preview (no second inference) and manual region preview."""
import cv2
import numpy as np

from privarcy.faces import FaceBook, FaceMode, FacePolicy
from privarcy.pipeline.config import PipelineConfig
from privarcy.pipeline.plan import EditPlan, ManualRegion
from privarcy.pipeline.preview import PreviewEngine
from tests.support.fakes import ColorEmbedder, FakeYolo, face_frame, gradient_frame

A, B = (20, 20, 80, 80), (120, 20, 180, 80)
SCREEN = (200, 120, 300, 200)


def cfg(**kw):
    c = PipelineConfig(redaction_method="Solid Mask", box_padding={}, cover_raw_box=False, ocr_enabled=False)
    c.update(**kw)
    return c


def make(script, mode=FaceMode.AUTO):
    policy = FacePolicy(FaceBook(ColorEmbedder()), mode)
    model = FakeYolo(script)
    c = cfg()
    return PreviewEngine(model, c, face_policy=policy), policy, model, c


def solid_changed(a, b, box):
    x1, y1, x2, y2 = box
    return not np.array_equal(a[y1:y2, x1:x2], b[y1:y2, x1:x2])


def test_toggling_options_re_renders_without_running_the_model_again():
    pv, policy, model, c = make([[("face", 0.9, A), ("face", 0.9, B), ("screen", 0.95, SCREEN)]] * 5)
    frame = face_frame([(A, 50), (B, 100)])
    analysis = pv.analyze(frame, 0)
    assert model.calls == 1 and len(analysis.objects) == 3
    r1 = pv.render(analysis)
    assert not np.array_equal(r1.image[20:80, 20:80], frame[20:80, 20:80]) and r1.redactions == 3
    c.enabled_classes.discard("screen")                                   # chip off
    r2 = pv.render(analysis)
    assert np.array_equal(r2.image[120:200, 200:300], frame[120:200, 200:300]) and r2.redactions == 2
    policy.set_keep_visible({analysis.objects[0].face_id})                # keep Face 01 visible
    r3 = pv.render(analysis)
    assert np.array_equal(r3.image[20:80, 20:80], frame[20:80, 20:80]) and r3.redactions == 1
    policy.set_mode("every")
    assert pv.render(analysis).redactions == 2
    assert model.calls == 1                                               # never re-detected


def test_preview_matches_processing_decision_rules_review_band_is_not_blurred():
    pv, *_ = make([[("credit_card", 0.65, SCREEN)]])
    analysis = pv.analyze(gradient_frame(), 0)
    r = pv.render(analysis)
    assert r.redactions == 0 and r.overlays[0].state == "review"


def test_overlays_carry_face_ids_and_state_for_click_selection():
    pv, policy, *_ = make([[("face", 0.9, A), ("face", 0.9, B)]], FaceMode.SELECTED)
    analysis = pv.analyze(face_frame([(A, 50), (B, 100)]), 0)
    policy.set_selected({analysis.objects[1].face_id})
    states = {o.label: o.state for o in pv.render(analysis).overlays}
    assert states == {"Face 01": "visible", "Face 02": "blurred"}


def test_object_at_prefers_the_smallest_box():
    pv, *_ = make([[("screen", 0.95, (0, 0, 300, 220)), ("face", 0.9, A)]])
    a = pv.analyze(face_frame([(A, 50)]), 0)
    assert a.object_at(40, 40).name == "face" and a.object_at(250, 200).name == "screen" and a.object_at(5, 235) is None


def test_manual_region_appears_in_preview():
    pv, *_ = make([[("screen", 0.95, SCREEN)]])
    frame = gradient_frame()
    analysis = pv.analyze(frame, 0)
    plan = EditPlan(manual=[ManualRegion(0.05, 0.6, 0.3, 0.9)])
    r = pv.render(analysis, plan)
    assert solid_changed(frame, r.image, (205, 125, 295, 195)) and solid_changed(frame, r.image, (20, 150, 90, 210))
