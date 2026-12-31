"""Exercise the setup.py data command without modifying the source tree."""

import ast
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip('setuptools', reason='the data command is part of setup.py')

ROOT = Path(__file__).resolve().parents[2]
CONSTANTS = ROOT / 'quantities' / 'constants'

# Column spacing and numerical examples from the 2022 NIST table:
# https://physics.nist.gov/cuu/Constants/Table/allascii.txt
HEADER = f"{'  Quantity':65}{'Value':22}{'Uncertainty':22}Unit"


def generate(tmp_path, text, *, check=True):
    shutil.copyfile(ROOT / 'setup.py', tmp_path / 'setup.py')
    target = tmp_path / 'quantities' / 'constants'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'NIST_codata.txt').write_text(text, encoding='ascii')
    result = subprocess.run(
        [sys.executable, 'setup.py', 'data'], cwd=tmp_path,
        capture_output=True, text=True, check=check,
    )
    return result, target / '_codata.py'


def test_bundled_table_without_final_newline(tmp_path):
    text = (CONSTANTS / 'NIST_codata.txt').read_text(encoding='ascii')
    _, output = generate(tmp_path, text.rstrip('\n'))
    assert output.read_text(encoding='ascii') == (CONSTANTS / '_codata.py').read_text(encoding='ascii')


def test_codata_2022(tmp_path):
    rows = [
        ('alpha particle molar mass', '4.001 506 1833 e-3', '0.000 000 0012 e-3', 'kg mol^-1'),
        ('atomic mass constant', '1.660 539 068 92 e-27', '0.000 000 000 52 e-27', 'kg'),
        ('Planck constant', '6.626 070 15 e-34', '(exact)', 'J Hz^-1'),
        ('atomic unit of action', '1.054 571 817... e-34', '(exact)', 'J s'),
        ('test mag. mom. ratio', '-0.125', '0.001', ''),
    ]
    table = '\n'.join(f'{name:60}{value:25}{precision:25}{unit}'.rstrip()
                      for name, value, precision, unit in rows)
    text = '\n'.join(['2022 CODATA adjustment', '', 'variable preamble', '', HEADER, '-' * 125, table])
    _, output = generate(tmp_path, text)
    generated = output.read_text(encoding='ascii')
    assert '# Source: CODATA 2022 recommended values' in generated
    assignments = ast.parse(generated).body[1:]
    constants = {ast.literal_eval(stmt.targets[0].slice): ast.literal_eval(stmt.value) for stmt in assignments}
    assert constants == {
        'alpha particle molar mass': {'value': 4.0015061833e-3, 'precision': 1.2e-12, 'units': 'kg*mol**-1'},
        'atomic mass constant': {'value': 1.66053906892e-27, 'precision': 5.2e-37, 'units': 'kg'},
        'Planck constant': {'value': 6.62607015e-34, 'precision': 0, 'units': 'J*Hz**-1'},
        'atomic unit of action': {'value': 1.054571817e-34, 'precision': 0, 'units': 'J*s'},
        'test magnetic moment ratio': {'value': -0.125, 'precision': 0.001, 'units': ''},
    }


GOOD_ROW = f"{'test constant':60}{'3.14':25}{'0.01':25}kg"
PREFIX = f"2022 CODATA adjustment\n{HEADER}\n-----\n"


@pytest.mark.parametrize('bad_input', [
    pytest.param('2022 CODATA adjustment\n' + HEADER + '\n', id='missing-separator'),
    pytest.param('2022 CODATA adjustment\nQuantity  Value  Uncertainty  Unit\n-----\n' + GOOD_ROW, id='unknown-layout'),
    pytest.param(PREFIX, id='empty-table'),
    pytest.param(PREFIX + GOOD_ROW + '\ntruncated row', id='bad-second-row'),
    pytest.param(PREFIX + f"{'sample':60}{'1':25}1(exact)", id='bad-exact-marker'),
    pytest.param(PREFIX + f"{'sample':60}{'1':25}-0.1", id='negative-uncertainty'),
])
def test_invalid_table_preserves_existing_output(tmp_path, bad_input):
    output = tmp_path / 'quantities' / 'constants' / '_codata.py'
    output.parent.mkdir(parents=True)
    output.write_text('# existing data\n', encoding='ascii')
    result, _ = generate(tmp_path, bad_input, check=False)
    assert result.returncode != 0
    assert 'ValueError' in result.stderr
    assert output.read_text(encoding='ascii') == '# existing data\n'
