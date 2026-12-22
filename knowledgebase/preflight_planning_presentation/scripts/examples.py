"""Illustrative definitions, not flight records."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle,Rectangle
D=Path(__file__).resolve().parents[1]/'figures/diagrams'
D.mkdir(exist_ok=True,parents=True)
blue,orange,ink='#146396','#C54412','#183550'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,'axes.titlecolor':ink,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(D/(name+'.png'),bbox_inches='tight',dpi=170,pad_inches=.15)
    plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4))
ax.add_patch(Circle((0,0),5,fc='#e0f2ef',ec='#178477',lw=1.5))
ax.plot([-11,0],[0,0],'--',color=blue)
ax.plot([-11,-8,-6,-3,3],[0,.2,2,3,4],color=orange,lw=2)
ax.plot([0,3],[0,4],color=ink,ls=':')
ax.plot([3,1],[4,2],color=ink)
for (x,y,t,c) in [(0,0,'Ціль g',blue),(3,4,'Фактичне x',orange),(1,2,'Оцінене x̂',ink)]:
    ax.scatter(x,y,s=50,color=c,zorder=4);ax.text(x+.45,y-.5,t,color=c)
ax.text(-10,-1,'План',color=blue)
ax.text(-10,1.4,'Траєкторія',color=orange)
ax.text(-2.6,-3,'R = 5 м')
ax.set(xlim=(-11,9),ylim=(-5.2,5.3),aspect='equal')
ax.axis('off')
ax.set_title('Умовний приклад   ·   похибка прибуття ‖x − g‖ та похибка навігації ‖x̂ − x‖',fontsize=12)
save(fig,'goal')
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.7),gridspec_kw={'width_ratios':[1,1.6]})
for x in range(-1,2):
    for y in range(-1,2):
        a.add_patch(Rectangle((x-.5,y-.5),1,1,fc='white',ec='#b5c8ce'))
        if x or y:a.annotate('',(x,y),(0,0),arrowprops=dict(arrowstyle='-|>',lw=1.6,color=blue))
a.set(xlim=(-1.55,1.55),ylim=(-1.55,1.55),aspect='equal',title='Сусідство на сітці')
a.axis('off')
x=np.linspace(0,50,101)
z=100+5*x/50+8*np.sin(x*np.pi/50)
b.plot(x,z,color=orange,label='Поверхня')
b.fill_between(x,90,z,color='#f7e4d8')
b.plot(x,160+5*x/50,color=blue,label='Перехід')
b.plot([25,25],[110.5,162.5],'--',color=ink)
b.text(27,132,'Запас висоти')
b.set(xlim=(0,50),ylim=(90,180),xlabel='Горизонтальна відстань, м',ylabel='Висота, м',title='Приклад перевірки профілю')
b.legend(loc='lower center',ncol=2,bbox_to_anchor=(.5,-.45),frameon=False)
fig.subplots_adjust(wspace=.33)
save(fig,'edge')
fig,ax=plt.subplots(figsize=(7,3.75))
for x,y,t,c in [(10,7,'a',blue),(11,8,'b',orange),(12,6,'c',blue)]:
    ax.scatter(x,y,s=85,color=c);ax.text(x+.08,y+.04,t,weight='bold')
ax.step([10,12],[7,6],where='post',ls=':',color=blue)
ax.set(xlim=(9.5,12.6),ylim=(5.5,8.6),xlabel='Тривалість, с',ylabel='Втрати видимості, с',title='Умовний приклад за однакового другого критерію')
ax.grid(alpha=.18)
fig.text(.5,-.12,'Маршрут a домінує над b. Маршрути a та c є недомінованими в цій трійці.',ha='center',fontsize=11)
save(fig,'pareto')
fig,ax=plt.subplots(figsize=(9,3.4))
ax.plot([0,10,10,20],[0,10,1,11],color=orange,lw=2.5,label='Похибка оцінки положення')
ax.plot([0,10,12,14,16,18,20],[0,5,5,4,3,2,1],color=blue,lw=2.5,label='Відхилення від плану')
ax.axvline(10,ls=':',color=ink)
ax.annotate('Корекція оцінки',xy=(10,7),xytext=(11.3,8.3),arrowprops={'arrowstyle':'->','color':ink})
ax.set(xlim=(0,20),ylim=(0,12),xticks=range(0,21,2),ylabel='Відстань, м',xlabel='Час, с',title='Умовний приклад   ·   миттєва зміна оцінки й поступова реакція руху')
ax.grid(alpha=.18)
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.45),ncol=2,frameon=False,fontsize=11)
save(fig,'drift')
def box(ax,center,txt,c=blue):
    ax.text(*center,txt,ha='center',va='center',fontsize=12,color=c,weight='bold',linespacing=1.5,
            bbox=dict(boxstyle='round,pad=.62',fc='#f3f8fa',ec=c,lw=1.25))
def arrow(ax,a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.55,color=ink))
fig,ax=plt.subplots(figsize=(11,3.6))
ax.set(xlim=(0,11),ylim=(0,3.6)); ax.axis('off')
box(ax,(1.5,2.7),'Запланований\nмаршрут')
box(ax,(5.5,2.7),'Керування\nза відхиленням',ink)
box(ax,(9.5,2.7),'Фактичний рух\nу моделі')
box(ax,(9.5,.9),'Камера та інерціальні\nвимірювання')
box(ax,(5.5,.9),'Оцінювання\nположення',orange)
box(ax,(1.5,.9),'Корекція\nза картою')
for a,b in [((2.5,2.7),(4.27,2.7)),((6.73,2.7),(8.4,2.7)),((9.5,2.22),(9.5,1.38)),((7.95,.9),(6.5,.9)),((2.4,.9),(4.5,.9)),((5.5,1.38),(5.5,2.22))]:
    arrow(ax,a,b)
ax.text(3.4,2.92,'завдання',ha='center',fontsize=10)
ax.text(7.58,2.92,'команда',ha='center',fontsize=10)
ax.text(7.32,1.12,'дані',ha='center',fontsize=10)
ax.text(3.4,1.12,'поправка',ha='center',fontsize=10)
save(fig,'navigation')
fig,ax=plt.subplots(figsize=(11,3.4))
ax.set(xlim=(0,11),ylim=(0,3.4)); ax.axis('off')
for x,t in [(1.3,'16 груп сцен\nпо 10 кадрів'),(4.05,'4 рівні σ\n5, 20, 50, 100 м'),(6.95,'3 умови\nкадр, туман, дим'),(9.8,'1920 спроб\nна 160 кадрах')]:
    box(ax,(x,2.6),t)
for x,t in [(2.61,'×'),(5.45,'×'),(8.42,'=')]:
    ax.text(x,2.6,t,ha='center',va='center',size=18)
for x,t in [(1.3,'Навчання'),(4.05,'Калібрування'),(6.95,'Вибір моделі'),(9.8,'Тест')]:
    ax.text(x,1.55,t,ha='center',weight='bold',color=ink)
for x,t in [(1.3,'8 груп  ·  960 спроб'),(4.05,'2 групи  ·  240 спроб'),(6.95,'2 групи  ·  240 спроб'),(9.8,'4 групи  ·  480 спроб')]:
    ax.text(x,1.13,t,ha='center',color=ink)
ax.text(5.5,.42,'Один кадр породжує 12 пов’язаних спроб. Усі спроби однієї групи залишаються в тій самій частині вибірки.',ha='center',color='#80431e',fontsize=11)
save(fig,'sampling')
