"""Draw the report figure from the final paired tests and domain means."""
import csv
from PIL import Image, ImageDraw, ImageFont
from .inputs import OUT, ROOT

def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

im = Image.new('RGB',(1660,860),'white')
draw = ImageDraw.Draw(im)
ink,sub,teal,orange,rule = '#112f43','#506575','#067568','#b34221','#d7e1e8'
def label(x,y,s,size=24,color=ink,bold=False,anchor='lm'):
    font = ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
    draw.text((x,y),s,font=font,fill=color,anchor=anchor)

label(54,59,'候选间的文本关系能改善排序，但收益随领域变化',44,ink,True)
label(54,124,'RETECO  Track 1a    /    dev 519 条查询    /    nDCG@10 绝对差值（百分点）',25,sub)
draw.line((55,167,1605,167),fill=rule,width=3)
draw.line((827,207,827,810),fill=rule,width=2)
label(55,217,'主系统相对三项对照的提升',30,ink,True)
label(55,266,'圆点为 13 域等权均值，线段为 95% 配对置信区间',23,sub)
pairs = {r['control']:r for r in rows('dev_pairs.csv')}
for i,(name,desc) in enumerate([('Source','ReasonIR 原排序'),('R3','固定权重融合 R3'),('NoContext','移除候选间联系后重训')]):
    y=344+i*135
    r=pairs[name]
    delta,lo,hi=[100*float(r[k]) for k in ('delta','low','high')]
    label(55,y,desc,25,ink,True)
    label(770,y,f'+{delta:.2f}   [{lo:.2f}, {hi:.2f}]',25,teal,True,'rm')
    draw.line((58,y+50,768,y+50),fill=rule,width=3)
    draw.line((58+lo*47,y+50,58+hi*47,y+50),fill=teal,width=7)
    x=58+delta*47
    draw.ellipse((x-12,y+38,x+12,y+62),fill=teal)
for tick in (0,5,10,15):
    label(58+tick*47,712,str(tick),22,sub,False,'mm')
label(55,789,'固定每条查询的 100 篇候选，三项比较的 Holm p 均 < 0.001。',22,sub)
label(878,217,'主系统相对 R3 的逐域变化',30,ink,True)
label(878,264,'领域',22,sub)
label(1090,264,'查询数',22,sub,False,'rm')
label(1595,264,'差值',22,sub,False,'rm')
draw.line((1168,290,1168,807),fill=ink,width=2)
for i,r in enumerate(sorted(rows('dev_domains.csv'),key=lambda r: float(r['R3'])-float(r['Main']))):
    y = 306 + i*40
    value = 100*(float(r['Main'])-float(r['R3']))
    color = teal if value>=0 else orange
    label(878,y,r['domain'],22)
    label(1090,y,r['queries'],22,sub,False,'rm')
    a,b = sorted([1168,1168+value*18])
    draw.rectangle((a,y-9,b,y+9),fill=color)
    label(1595,y,f'{value:+.2f}',23,color,True,'rm')
im.save(ROOT/'rerank/effects.png')
