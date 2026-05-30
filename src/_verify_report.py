import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

content = open('artifacts/model_comparison_report.md', encoding='utf-8').read()
checks = {
    'No unicode escapes':     '\\u' not in content,
    'No 5151 landsize':       '5151' not in content,
    'No "confirms"':          'confirms' not in content,
    'No "align precisely"':   'align precisely' not in content,
    'No "two dominant"':      'two dominant market segments' not in content,
    'DBSCAN note updated':    'Negative silhouette' in content,
    'RF trade-off noted':     'preferred model for deployment' in content,
}
for check, result in checks.items():
    status = 'PASS' if result else 'FAIL'
    print(f"{status} {check}")
