"""Thread-safety and CRUD tests for CorrectionLogDB and StorageManager (pure stdlib)."""

import json
import tempfile
import threading
import unittest
from pathlib import Path

from privarcy.storage import CorrectionLogDB, StorageManager


class TestCorrectionLogCRUDAndConcurrency(unittest.TestCase):
    def test_crud_filter_update_note_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = CorrectionLogDB(Path(tmp) / "correction_log.db")
            try:
                id1 = db.record_decision(
                    "vid.mp4:10:0", [1, 2, 3, 4], "accepted", "id_card", 0.72,
                    context=json.dumps({"source": "vid.mp4", "frame": 10, "note": "initial"}),
                )
                id2 = db.record_decision(
                    "vid.mp4:20:1", [5, 6, 7, 8], "rejected", "face", 0.55,
                    context=json.dumps({"source": "vid.mp4", "frame": 20, "note": "false positive"}),
                )
                self.assertEqual(db.count(), 2)
                self.assertEqual(len(db.get_decisions(decision="accepted")), 1)
                self.assertEqual(len(db.get_decisions(detected_class="face")), 1)
                self.assertEqual(len(db.get_decisions(search="false positive")), 1)

                self.assertTrue(db.update_note(id1, "verified real ID"))
                self.assertFalse(db.update_note(999999, "missing"))
                rec = db.get_decisions(frame_id="vid.mp4:10:0")[0]
                self.assertEqual(json.loads(rec.context)["note"], "verified real ID")

                deleted = db.delete_decisions([id2])
                self.assertEqual(deleted, 1)
                self.assertEqual(db.count(), 1)
            finally:
                db.close()

    def test_concurrent_reads_and_writes_are_thread_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = CorrectionLogDB(Path(tmp) / "concurrent.db")
            errors = []

            def writer(worker_id: int) -> None:
                try:
                    for i in range(25):
                        db.record_decision(f"w{worker_id}:{i}", [0, 0, 10, 10], "accepted", "credit_card", 0.7)
                except Exception as exc:
                    errors.append(exc)

            def reader() -> None:
                try:
                    for _ in range(30):
                        _ = db.count()
                        _ = db.get_decisions(limit=20)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
            threads.extend(threading.Thread(target=reader) for _ in range(2))
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            try:
                self.assertEqual(errors, [])
                self.assertEqual(db.count(), 100)
            finally:
                db.close()

    def test_storage_atomic_review_items_and_list_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = StorageManager(Path(tmp) / "data")
            job = st.create_job(Path(__file__))
            items = [{"id": "item-1", "status": "pending", "label": "id_card"}]
            st.save_review_items(job.job_id, items)
            loaded = st.load_review_items(job.job_id)
            self.assertEqual(loaded, items)
            self.assertEqual(st.set_review_status(job.job_id, "item-1", "confirmed"), 0)
            self.assertEqual(len(st.list_jobs(10)), 1)


if __name__ == "__main__":
    unittest.main()
