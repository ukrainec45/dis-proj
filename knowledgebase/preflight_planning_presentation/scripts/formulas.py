"""Build native Office Math equations with no external packages."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape as esc
from xml.etree import ElementTree as ET
import re

D=Path(__file__).resolve().parents[1]
W="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M="http://schemas.openxmlformats.org/officeDocument/2006/math"
REL="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
def math(s):
    """Braced indices, fractions, radicals and sums become structured OMML nodes."""
    i=0
    def group():
        nonlocal i
        assert s[i]=='{',s[i:]
        i+=1
        res=sequence()
        assert s[i]=='}'
        i+=1
        return res
    def seq(tag,t):return f'<m:{tag}>{t}</m:{tag}>'
    def run(t):
        return '<m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t xml:space="preserve">'+esc(t)+'</m:t></m:r>'
    def sequence():
        nonlocal i
        out=''
        while i<len(s) and s[i]!='}':
            c=s[i];i+=1
            if c=='@': item=seq('f',seq('num',group())+seq('den',group()))
            elif c=='#': item=seq('rad','<m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/>'+seq('e',group()))
            elif c=='&':
                lo,hi,body=group(),group(),group()
                item=seq('nary','<m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>'+
                    ('' if hi else '<m:supHide m:val="1"/>')+'</m:naryPr>'+seq('sub',lo)+seq('sup',hi)+seq('e',body))
            elif c=='{': i-=1;item=group()
            else:
                assert c not in '^_',s
                item=run(c)
            indices={}
            while i<len(s) and s[i] in '_^':
                k=s[i];i+=1
                indices[k]=group()
            if indices:
                tag='sSubSup' if len(indices)==2 else 'sSub' if '_' in indices else 'sSup'
                item=seq(tag,seq('e',item)+(seq('sub',indices['_']) if '_' in indices else '')+
                         (seq('sup',indices['^']) if '^' in indices else ''))
            out+=item
        return out
    result=sequence()
    assert i==len(s),s
    return '<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr><m:oMath>'+result+'</m:oMath></m:oMathPara>'

def p(t,size=22,color='21354A',bold=False,before=0,after=50,page=False):
    return ('<w:p><w:pPr>'+('<w:pageBreakBefore/>' if page else '')+
        f'<w:spacing w:before="{before}" w:after="{after}" w:line="265" w:lineRule="auto"/></w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/>'+('<w:b/>' if bold else '')+
        f'<w:color w:val="{color}"/><w:sz w:val="{size}"/><w:lang w:val="uk-UA"/></w:rPr><w:t xml:space="preserve">{esc(t)}</w:t></w:r></w:p>')
body=''
n=0
count=0
for row in (D/'scripts/equations.txt').read_text('utf-8').splitlines():
    if not row.strip():continue
    if row.startswith('!'):
        n+=1
        title,source=row[1:].split('|')
        body+=p(f'М. О. УКРАЇНЕЦЬ     /     ПЕРЕДПОЛЬОТНЕ ПЛАНУВАННЯ БПС                          {n:02d}    /    14',19,'116B72',True,page=n>1)
        body+=p(title,32,'183550',True,100,100)+p(source,19,'48647A',False,30,90)
        j=0
    else:
        j+=1;count+=1
        slide,label,expr,note,example=row.split('|')
        code=f'{n}.{j}'
        body+=p(f'{code}    {label}     ·     '+('СЛАЙД '+slide if slide!='-' else 'ДОДАТКОВО'),23,'0B656A',True,175,65)
        body+='<w:p><w:pPr><w:spacing w:before="55" w:after="90"/></w:pPr>'+math(expr)+'</w:p>'
        body+=p(note)+p(example,21,'805120',False,25,50)
body+='<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1000" w:bottom="950" w:left="1110" w:right="1110" w:header="400" w:footer="400" w:gutter="0"/></w:sectPr>'
doc=f'<w:document xmlns:w="{W}" xmlns:m="{M}"><w:body>{body}</w:body></w:document>'
assert n==14
out=D/'05_formulas_uk.docx'
with ZipFile(out,'w',compression=ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    z.writestr('_rels/.rels',f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{REL}/officeDocument" Target="word/document.xml"/></Relationships>')
    z.writestr('word/document.xml','<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+doc)
with ZipFile(out) as z:
    assert z.testzip() is None
    for item in z.namelist():ET.fromstring(z.read(item))
    assert len(ET.fromstring(doc).findall('.//{'+M+'}oMath'))==count
print(count,'native OMML equations in',n,'sections')
