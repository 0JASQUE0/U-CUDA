"""Result previews without a running U-CUDA or a GPU."""
import asyncio
import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from matplotlib.figure import Figure
import numpy as np

from live import Client
from result_image import PRECISION, native_plot, precision_plot, render
from server import build_server


class ImageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        root = patch("live.ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.client = Client.__new__(Client)
        self.path = self.root / "result.csv"
        self.ax = Figure().subplots()

    def test_tl_inline_without_select_or_capture(self):
        job = "12-2-1"
        folder = self.root / "2-3" / "exports" / "Precision" / job
        folder.mkdir(parents=True)
        files = dict(csv=folder/"result.csv", job=folder/"job.txt", meta=folder/"meta.json")
        files["csv"].write_text(PRECISION + "\n0,0,0,0,1,0,0,0\n1,0,1,0,2,0,0,0\n")
        files["job"].touch()
        files["meta"].touch()
        status = dict(id=job, state="done", method="trajectory", mode="double", rows=2, directory=folder)
        with patch.object(self.client, "request", side_effect=[status, files]) as request:
            server = build_server(self.client)
            image, = asyncio.run(server.call_tool("result_image", dict(instance="2-3", id=job)))
            self.assertEqual((image.type, image.mimeType), ("image", "image/png"))
            self.assertTrue(base64.b64decode(image.data).startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(request.call_args_list, [call("2-3", "tl_status", id=job),
                                                       call("2-3", "tl_export", id=job)])

    def test_invalid_source_and_unfinished_job(self):
        with patch.object(self.client, "request", return_value=dict(id="12-2-1", state="running")) as request:
            for job, method in ((None, None), ("12-2-1", "lle"), ("../run", None), ("native-3-4-1", None)):
                with self.assertRaises(ValueError):
                    self.client.result_image("2-3", job, method, "auto")
            request.assert_not_called()
            with self.assertRaisesRegex(ValueError, "completed"):
                self.client.result_image("2-3", "12-2-1", None, "auto")
            request.assert_called_once_with("2-3", "tl_status", id="12-2-1")

    def test_native_legacy_export_and_path_boundary(self):
        job = "native-2-3-4"
        folder = self.root / "2-3" / "exports" / job / "export-5"
        folder.mkdir(parents=True)
        (folder.parent / "run.json").write_text('{"method":"lle","settings":{"curves":[{"mode_2d":true}]}}')
        path = folder / "result.csv"
        path.write_text("0,1\n2,3\n")
        export = dict(directory=folder, files=[path])
        with patch.object(self.client, "request", return_value=export):
            png = self.client.result_image("2-3", job, None, "auto")
            self.assertEqual(png, render({"result.csv": path}, "lle", grid=True))
            self.path.write_bytes(path.read_bytes())
            export["files"] = [self.path]
            with self.assertRaisesRegex(ValueError, "export file"):
                self.client.result_image("2-3", job, None, "auto")
            with self.assertRaisesRegex(ValueError, "directory"):
                self.client.result_image("2-3", None, "lle", "auto")

    def test_grid_orientation_classes_and_layers(self):
        self.path.write_text(PRECISION + "\n0,0,2,4,10,20,-1,30\n1,0,3,4,11,21,0,31\n"
                             "0,1,2,5,12,22,1,32\n1,1,3,5,13,23,1,33\n")
        for mode, labels in [("double", ["Left", "Undetermined", "Right"]),
                             ("compare", ["Undetermined", "Same", "Different"])]:
            ax = Figure().subplots()
            precision_plot(ax, self.path, "basins", mode, False, "auto", 4)
            plot = ax.images[0]
            self.assertEqual(plot.origin, "lower")
            np.testing.assert_array_equal(plot.get_array(), [[0, 1], [2, 2]])
            self.assertEqual([t.get_text() for t in plot.colorbar.ax.get_yticklabels()], labels)
        for view, first in [("value", 10), ("aux", 20), ("third", 30)]:
            ax = Figure().subplots()
            precision_plot(ax, self.path, "basins", "double", False, view, 4)
            np.testing.assert_array_equal(ax.images[0].get_array(), np.arange(first, first+4).reshape(2, 2))
        with self.assertRaisesRegex(ValueError, "shape"):
            precision_plot(self.ax, self.path, "basins", "double", False, "auto", 5)
        self.path.write_text(self.path.read_text().replace("1,1,3,5", "0,1,3,5"))
        with self.assertRaisesRegex(ValueError, "indices"):
            precision_plot(self.ax, self.path, "basins", "double", False, "auto", 4)

    def test_phase_comparison_uses_differences(self):
        self.path.write_text(PRECISION + "\n0,0,12,13,1,2,0,3\n1,0,14,15,4,5,0,6\n")
        precision_plot(self.ax, self.path, "phase", "compare", False, "auto", 2)
        np.testing.assert_array_equal(self.ax.lines[0].get_xydata(), [[1, 2], [4, 5]])

    def test_native_dft_combines_and_transposes_components(self):
        a = self.root / "result_AkCOS.csv"
        b = self.root / "result_BkSIN.csv"
        a.write_text("0,1\n0,2\n3,0,0\n0,0,5\n")
        b.write_text("0,1\n0,2\n4,1,2\n3,4,12\n")
        native_plot(self.ax, {a.name: a, b.name: b}, "dft", True, "", "auto")
        np.testing.assert_array_equal(self.ax.images[0].get_array(), [[5, 3], [1, 4], [2, 13]])

    def test_bifurcation_status_rows_are_not_peaks(self):
        self.path.write_text("1,0,0\n2,0,-1\n3,0,0.5\n4,9,0.2\n")
        native_plot(self.ax, {self.path.name: self.path}, "bifurcation", False, "", "auto")
        np.testing.assert_array_equal(self.ax.collections[0].get_offsets(), [[3, 0], [4, 9]])

    def test_vector_node_map_preserves_selected_ids(self):
        header = "i,j,x,y,v0,v1"
        self.path.write_text(header + "\n0,2,0,0,1,9\n0,4,0,0,2,9\n1,2,1,0,3,9\n1,4,1,0,4,9\n")
        native_plot(self.ax, {self.path.name: self.path}, "neural", False, header, "auto")
        np.testing.assert_array_equal(self.ax.images[0].get_array(), [[1, 3], [2, 4]])
        self.assertEqual([t.get_text() for t in self.ax.get_yticklabels()], ["2", "4"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
