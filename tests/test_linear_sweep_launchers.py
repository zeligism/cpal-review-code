import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class LinearSweepLauncherTest(unittest.TestCase):
    def test_sweeps_forward_overrides_without_resplitting(self):
        sweeps = {
            "compare_methods_linear_deterministic": 55,
            "compare_methods_linear_stochastic": 60,
            "compare_momentum_rank_linear_stochastic": 50,
        }
        overrides = ["identifier=release smoke", "num_epochs=1"]
        with TemporaryDirectory() as temp:
            stub = Path(temp, "python")
            stub.write_text(
                "#!/bin/sh\nprintf '%s\\000' \"$@\" '' >> \"$PSILORA_TEST_ARGV\"\n",
                encoding="utf-8",
            )
            stub.chmod(0o700)
            for experiment, count in sweeps.items():
                with self.subTest(experiment=experiment):
                    capture = Path(temp, experiment)
                    subprocess.run(
                        ["bash", f"scripts/run_{experiment}.sh", *overrides],
                        cwd=ROOT,
                        env={
                            **os.environ,
                            "PATH": f"{temp}{os.pathsep}{os.environ['PATH']}",
                            "PSILORA_TEST_ARGV": str(capture),
                        },
                        capture_output=True,
                        check=True,
                    )
                    runs = capture.read_text(encoding="utf-8").split("\0\0")
                    self.assertEqual(len(runs) - 1, count)
                    for run in runs[:-1]:
                        args = run.split("\0")
                        self.assertEqual(args[:2], ["-m", "src.run"])
                        self.assertIn(f"experiment={experiment}", args)
                        self.assertEqual(args[-3:], [*overrides, "continue_training=true"])
