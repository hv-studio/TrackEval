from pathlib import Path


if not (Path(__file__).resolve().parents[1] / 'data' / 'tests').is_dir():
    collect_ignore = ['test_all_quick.py', 'test_davis.py', 'test_mot17.py', 'test_mots.py']
