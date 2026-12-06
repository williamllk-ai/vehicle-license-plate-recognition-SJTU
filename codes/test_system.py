"""Regression checks for the normal inference, export and image-loading entry points."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from plate_system import ROOT, PlateSystem, read_image, export_results, normalize_char, char_feature
from evaluate import edit_distance, iou


class SystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = PlateSystem()

    def test_multiple_plates(self):
        image = read_image(ROOT / 'samples/special/single_blue.jpg')
        plates, _ = self.system.process(image)
        self.assertEqual({p.text for p in plates}, {'辽DU4356', '浙B2V9L7'})
        self.assertTrue(all(p.color == '蓝色' and len(p.characters) == 7 for p in plates))

    def test_green_and_character_retrieval(self):
        plates, _ = self.system.process(read_image(ROOT / 'samples/special/single_green.jpg'))
        self.assertEqual(len(plates), 1)
        plate = plates[0]
        self.assertEqual((plate.text, plate.color), ('沪AF71017', '绿色'))
        self.assertEqual(len(plate.characters), 8)
        self.assertTrue(all(len(match) == 3 for match in plate.matches))
        self.assertTrue(all(len(set(m['char'] for m in match)) == 3 for match in plate.matches))

    def test_double_layer(self):
        plates, _ = self.system.process(read_image(ROOT / 'samples/special/double_yellow.jpg'))
        self.assertEqual((plates[0].text, plates[0].color, plates[0].double), ('京EA5331', '黄色', True))
        self.assertEqual(len(plates[0].characters), 7)

    def test_negative_and_empty_export(self):
        image = read_image(ROOT / 'samples/ccpd/ccpd_np/112.jpg')
        plates, timings = self.system.process(image)
        self.assertEqual(plates, [])
        with tempfile.TemporaryDirectory() as folder:
            export_results(folder, image, plates, timings)
            payload = json.loads((Path(folder) / 'results.json').read_text('utf-8'))
            self.assertEqual(payload['plate_count'], 0)
            self.assertTrue((Path(folder) / 'annotated.png').is_file())

    def test_export_intermediates(self):
        image = read_image(ROOT / 'samples/special/single_green.jpg')
        plates, timings = self.system.process(image)
        with tempfile.TemporaryDirectory() as folder:
            export_results(folder, image, plates, timings)
            self.assertEqual(len(list(Path(folder).glob('plate_01_char_*.png'))), 8)
            payload = json.loads((Path(folder) / 'results.json').read_text('utf-8'))
            self.assertEqual(payload['plates'][0]['text'], '沪AF71017')

    def test_invalid_files(self):
        for name in ['corrupt.jpg', 'unsupported.txt', 'missing.png', 'tiny.png']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_image(ROOT / 'samples/functional' / name)

    def test_unicode_path(self):
        image = read_image(ROOT / 'samples/functional/中文路径_样例.png')
        self.assertEqual(image.shape[2], 3)

    def test_feature_empty_and_metrics(self):
        normalized = normalize_char(np.zeros((40, 25), np.uint8))
        self.assertTrue(np.isfinite(char_feature(normalized)).all())
        self.assertEqual(edit_distance('沪AF71017', '沪AF7J017'), 1)
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertEqual(iou([0, 0, 10, 10], [11, 11, 20, 20]), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
