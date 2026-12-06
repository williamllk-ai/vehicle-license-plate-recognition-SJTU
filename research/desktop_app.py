"""Windows desktop entry point and packaged GUI verification."""
import argparse
import json
from pathlib import Path
import sys
import traceback
from desktop_runtime import profiles
from gui import QApplication, MainWindow, QFont, QTimer, ROOT


def verify(app, window, directory, blue):
    directory.mkdir(parents=True, exist_ok=True)
    cases = [
        (0,blue,'皖AWW446'), (1,blue,'闽AW446'), (2,blue,'皖AWW446'),
        (0,ROOT/'samples/special/single_green.jpg','沪AF71017'),
        (0,ROOT/'samples/negative/112.jpg',None),
    ]
    records = []
    current = -1

    def next_case():
        nonlocal current
        current += 1
        if current == len(cases):
            (directory/'checks.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf-8')
            app.exit(0)
            return
        mode,path,_ = cases[current]
        if path == window.path and mode != window.mode.currentIndex():
            # Changing the combo re-runs the actual loaded image.
            window.mode.setCurrentIndex(mode)
        else:
            window.path = None
            window.mode.setCurrentIndex(mode)
            window.open_path(path)

    def finished():
        try:
            mode,path,expected = cases[current]
            actual = [p.text for p in window.plates]
            assert not window.last_error and actual == ([expected] if expected else []), (path,actual,window.last_error)
            assert window.export_button.isEnabled() and window.mode.isEnabled()
            name = f'{current+1}_{mode}'
            window.save_output(directory/name)
            data = json.loads((directory/name/'results.json').read_text('utf-8'))
            assert data['timings']['profile'] == window.mode.currentText()
            if expected:
                assert data['plates'][0]['text'] == expected
                assert (directory/name/'plate_01_char_01.png').is_file()
            assert (directory/name/'annotated.png').is_file()
            window.grab().save(str(directory/f'{name}.png'))
            records.append(dict(mode=window.mode.currentText(),file=path.name,prediction=actual,export=True))
            QTimer.singleShot(0,next_case)
        except Exception:
            (directory/'error.txt').write_text(traceback.format_exc(),'utf-8')
            app.exit(1)

    window.run_finished.connect(finished)
    QTimer.singleShot(0,next_case)
    QTimer.singleShot(90_000,lambda:app.exit(2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image',type=Path)
    parser.add_argument('--self-test',type=Path)
    args = parser.parse_args()
    if args.self_test and not args.image:
        parser.error('--self-test requires --image with the verification sample')
    app = QApplication.instance() or QApplication([])
    app.setFont(QFont('Microsoft YaHei',10))
    window = MainWindow(profiles())
    window.show()
    if args.self_test:
        verify(app,window,args.self_test,args.image)
    elif args.image:
        QTimer.singleShot(0,lambda:window.open_path(args.image))
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
