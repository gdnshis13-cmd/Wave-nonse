
from pathlib import Path
import argparse,os,subprocess,sys,tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',required=True,help='Folder containing main.tex and figures/')
p.add_argument('--out',required=True,help='New output directory')
a=p.parse_args()
source=Path(a.source).resolve();out=Path(a.out).resolve()
if not (source/'main.tex').is_file():raise SystemExit('main.tex missing from source folder')
if out.exists() and any(out.iterdir()):raise SystemExit('Use an empty output directory to avoid overwriting edited data.')
here=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='wave-data-') as work:
    env=os.environ.copy();env.update(WAVE_SOURCE=str(source),WAVE_DATA_OUTPUT=str(out),WAVE_WORK=work)
    for name in ['extract.py','extract_extra.py','build_data.py']:
        subprocess.run([sys.executable,str(here/name)],env=env,check=True,stdout=subprocess.DEVNULL)
print('Created',out)
