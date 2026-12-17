import json
from pathlib import Path
import tempfile
import unittest

from scripts.adaptive_experiment import arguments, PARENT
from scripts.dashboard import progress, render, checked


class DashboardTests(unittest.TestCase):
    def test_matched_budget_and_parent(self):
        for resume in (None, "checkpoint-500"):
            a, b = arguments("replay", resume), arguments("adaptive", resume)
            b[b.index("--out")+1] = a[a.index("--out")+1]
            self.assertEqual(a + ["--adaptive-fusion", "--small-head"], b)
            if resume:
                self.assertNotIn("--init-from", b)
            else:
                self.assertEqual(b[b.index("--init-from")+1], str(PARENT))

    def test_partial_progress_and_unverified_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertEqual(progress(p, "adaptive")["step"], 0)
            (p/"adaptive").mkdir()
            (p/"adaptive.state").write_text("train\n")
            (p/"adaptive/logging.jsonl").write_text('{"global_step/max_steps":"25/3245"}\n{"loss":')
            self.assertEqual(progress(p, "adaptive")["step"], 25)
            (p/"result.json").write_text("{}")
            self.assertIsNone(checked(p, "legacy", ""))
            (p/"checked.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unverified scores"):
                checked(p, "legacy", "")

    def test_aggregate_html_is_offline_and_escapes_script_end(self):
        data = {"done": True, "test": "</script><b>water</b>"}
        page = render(data)
        self.assertNotIn(data["test"], page)
        self.assertNotIn('src="http', page)
        self.assertIn('data-status="done"', page)
        block = page.split('id="data" type="application/json">')[1].split('</script>')[0]
        self.assertEqual(json.loads(block), data)
