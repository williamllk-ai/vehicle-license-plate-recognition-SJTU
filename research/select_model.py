"""Lock configuration from validation results before using the test split."""
import json
from modules import ROOT

if __name__ == '__main__':
    validation = json.loads((ROOT/'results/val/summary.json').read_text('utf-8'))['pipeline']
    def rank(name):
        m = validation[name]['overall']
        return m['exact'], -m['fp'], -m['cer'], name == 'hyperlpr-hyperlpr', -m['median_ms']
    winner = max(validation, key=rank)
    detector, ocr = winner.split('-')
    (ROOT/'results/selected.json').write_text(json.dumps(
        dict(detector=detector, ocr=ocr, validation=validation[winner]['overall']), indent=2), 'utf-8')
    print(winner)
