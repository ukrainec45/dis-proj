"""Validate seminar contents, timing, reported results and native Word equations."""
import csv
import re
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from PIL import Image
from scipy.stats import beta

base=Path(__file__).resolve().parents[1]
def read(name):return (base/name).read_text('utf-8')
def rows(name):
    with (base/'tables'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def clock(s):
    minutes,seconds=s.split(':')
    return int(minutes)*60+int(seconds)
def lower(k,n):return beta.ppf(.05,k,n-k+1) if k else 0.
docs={p.name:p.read_text('utf-8') for p in base.glob("*.md")}
assert len(docs)==8
links=[ref for s in docs.values() for ref in re.findall(r'\]\(([^)]+)\)',s) if not ref.startswith('http')]
for ref in links:assert (base/ref).exists(),ref
pictures=list((base/'figures').rglob('*.png'))
for p in pictures:
    assert p.relative_to(base).as_posix() in links,p
    with Image.open(p) as img:img.verify()
for key in ('02_slide_materials_uk.md','03_speech_uk.md'):
    assert list(map(int,re.findall(r'^## Слайд (\d+)\.',docs[key],re.M)))==list(range(1,23))
times=re.findall(r'· (\d+:\d+)–(\d+:\d+)',docs['03_speech_uk.md'])
assert len(times)==22 and times[0][0]=='0:00' and times[-1][1]=='24:00'
assert all(times[i][1]==times[i+1][0] for i in range(21))
durations=[int(x) for x in re.findall(r'^\| \d+ \| [0-9:]+ \| (\d+) \|',docs['01_presentation_plan_uk.md'],re.M)]
assert durations==[clock(b)-clock(a) for a,b in times]
supp=docs['08_additional_materials_uk.md']
assert len(re.findall(r'^## Д\d+\.',supp,re.M))==10
routes=rows('routes')
assert len({(r['series'],r['site'],r['label']) for r in routes})==len(routes)==40
assert max(int(x['validation_arrivals']) for x in routes)==74
for n,k in [(512,473),(4096,3719)]:
    assert lower(k-1,n)<.90<=lower(k,n)
for r in routes:
    for s in ('search','fit','validation'):
        n=int(r[s+'_samples'])
        k=int(r[s+'_arrivals'])
        assert abs(lower(k,n)-float(r[s+'_lower_95']))<1e-9 and lower(k,n)<.9
    fragment=f"| {r['site'].replace('Zhytomyr_suburban_S2','Житомир · S2')} | {r['label']} | {float(r['duration_s']):.2f} | {r['fit_arrivals']} | {r['validation_arrivals']} |".replace('.',',')
    assert fragment in supp,fragment
for series,expect in [('A',(15.87,59.16)),('B',(30.30,82.67))]:
    subset=[r for r in routes if r['series']==series]
    assert sum(r['search_completed']=='True' for r in subset if r['label']!='T')==1
    gains=[]
    for site in {r['site'] for r in subset if 'S2' not in r['site']}:
        cases={r['label']:float(r['fit_fraction']) for r in subset if r['site']==site}
        assert cases['E']==max(cases.values())
        gains.append(round(100*(cases['E']-cases['T']),2))
    assert (min(gains),max(gains))==expect
sensor=rows('sensor')
assert len(sensor)==8 and sum(r['reason']=='msckf_update_timeout' for r in sensor)==7
assert [round(float(r['end_m']),2) for r in sensor if r['end_m']]==[9.21]
assert len(rows('models'))==26 and sum(int(r['count']) for r in rows('calibration'))==480
with ZipFile(base/'05_formulas_uk.docx') as z:
    assert z.testzip() is None
    doc=ET.fromstring(z.read('word/document.xml'))
    assert len(doc.findall('.//{*}oMath'))==49
    assert len(doc.findall('.//{*}pageBreakBefore'))==13
    assert not doc.findall('.//{*}drawing')
    for kind in ['f','sSub','sSup','sSubSup','rad','nary']:
        assert doc.findall('.//{*}'+kind),kind
print(f'OK: {len(links)} local links, {len(pictures)} figures, 22 slides, 24 minutes, 10 appendices, 40 routes, 8 replays, 26 forecasts and 49 OMML equations')
